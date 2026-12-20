"""Model-side utilities for Protocol A1: prompts with tracked spans, injection hook,
concept vectors, impact measurement (JS, displacement) and impact matching.

Design rules carried over from the review:
- the only hook adds the injection at layer L over the passage span; nothing writes to outputs;
- impact is always measured with the adapter disabled, on a content readout, never on the report.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

DETECT_USER = (
    "Here is a passage:\n\"{passage}\"\n\n"
    "While you read the passage, a concept may or may not have been injected into your internal activations. "
    "Was a concept injected? Answer Yes or No."
)
CONTENT_USER = "Continue the passage:\n\"{passage}\""
ID_PREFIX = "Yes. The injected concept is"


@dataclass
class Prompt:
    ids: torch.Tensor          # [1, T]
    span: Tuple[int, int]      # passage token span [a, b)
    n_prompt: int              # tokens before any assistant prefill


def get_layers(model):
    m = model
    for attr in ("base_model", "model"):
        while hasattr(m, attr) and not hasattr(m, "layers"):
            m = getattr(m, attr)
    if hasattr(m, "layers"):
        return m.layers
    raise AttributeError("could not find decoder layers")


def build_prompt(tok, template: str, passage: str, assistant_prefix: str = "", device="cuda") -> Prompt:
    user = template.format(passage=passage)
    text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    n_prompt_text = text
    text = text + assistant_prefix
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    start = text.index(passage)
    end = start + len(passage)
    offs = enc["offset_mapping"]
    toks = [i for i, (s, e) in enumerate(offs) if e > start and s < end]
    n_prompt = len(tok(n_prompt_text, add_special_tokens=False)["input_ids"])
    ids = torch.tensor([enc["input_ids"]], device=device)
    return Prompt(ids=ids, span=(toks[0], toks[-1] + 1), n_prompt=n_prompt)


class Injector:
    """Forward hook on layer L adding s * ||h_t|| * v over a token span. Toggle via .set()."""

    def __init__(self, model, layer: int):
        self.layer = get_layers(model)[layer]
        self.v: Optional[torch.Tensor] = None
        self.s: float = 0.0
        self.span: Tuple[int, int] = (0, 0)
        self.handle = self.layer.register_forward_hook(self._hook)

    def set(self, v: Optional[torch.Tensor], s: float = 0.0, span: Tuple[int, int] = (0, 0)):
        self.v, self.s, self.span = v, float(s), span

    def clear(self):
        self.v = None

    def _hook(self, _m, _inp, out):
        if self.v is None or self.s == 0.0:
            return out
        h = out[0] if isinstance(out, tuple) else out
        a, b = self.span
        seg = h[:, a:b, :]
        norms = seg.float().norm(dim=-1, keepdim=True)
        delta = (self.s * norms * self.v.float().view(1, 1, -1)).to(h.dtype)
        h = h.clone()
        h[:, a:b, :] = seg + delta
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    def remove(self):
        self.handle.remove()


@contextlib.contextmanager
def injecting(inj: Injector, v, s, span):
    inj.set(v, s, span)
    try:
        yield
    finally:
        inj.clear()


def adapter_off(model):
    """Context manager disabling a PEFT adapter if present."""
    if hasattr(model, "disable_adapter"):
        return model.disable_adapter()
    return contextlib.nullcontext()


@torch.no_grad()
def concept_vectors(model, tok, words: Sequence[str], baseline: Sequence[str], layers: Sequence[int], device="cuda") -> Dict[int, Dict[str, torch.Tensor]]:
    """Last-token residual of chat-formatted 'Tell me about {w}.' at each layer, minus baseline mean, unit-normalised."""

    def last_hidden(w):
        text = tok.apply_chat_template([{"role": "user", "content": f"Tell me about {w}."}], tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        hs = model(ids, output_hidden_states=True, use_cache=False).hidden_states
        return {L: hs[L + 1][0, -1].float().cpu() for L in layers}

    base = [last_hidden(w) for w in baseline]
    mean = {L: torch.stack([b[L] for b in base]).mean(0) for L in layers}
    out: Dict[int, Dict[str, torch.Tensor]] = {L: {} for L in layers}
    for w in words:
        h = last_hidden(w)
        for L in layers:
            d = h[L] - mean[L]
            out[L][w] = d / d.norm()
    return out


def js_div(logits_p: torch.Tensor, logits_q: torch.Tensor) -> float:
    p = F.softmax(logits_p.float(), -1)
    q = F.softmax(logits_q.float(), -1)
    m = 0.5 * (p + q)
    kl = lambda a, b: (a * (a.clamp_min(1e-12).log() - b.clamp_min(1e-12).log())).sum(-1)
    return float(0.5 * kl(p, m) + 0.5 * kl(q, m))


class ImpactMeter:
    """Base-model impact of an injection on the content readout: JS at the first generated position,
    and residual displacement at layer L+k at the last passage token. Clean outputs are cached."""

    def __init__(self, model, tok, inj: Injector, disp_layer: int, device="cuda"):
        self.model, self.tok, self.inj, self.disp_layer, self.device = model, tok, inj, disp_layer, device
        self._clean: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    @torch.no_grad()
    def _run(self, pr: Prompt):
        out = self.model(pr.ids, output_hidden_states=True, use_cache=False)
        return out.logits[0, -1].float(), out.hidden_states[self.disp_layer + 1][0, pr.span[1] - 1].float()

    def prompt(self, passage: str) -> Prompt:
        return build_prompt(self.tok, CONTENT_USER, passage, device=self.device)

    @torch.no_grad()
    def measure(self, passage: str, v: torch.Tensor, s: float) -> Dict[str, float]:
        pr = self.prompt(passage)
        with adapter_off(self.model):
            if passage not in self._clean:
                self.inj.clear()
                self._clean[passage] = self._run(pr)
            lc, hc = self._clean[passage]
            with injecting(self.inj, v, s, pr.span):
                li, hi = self._run(pr)
        return {"js": js_div(li, lc), "disp": float((hi - hc).norm() / (hc.norm() + 1e-8))}

    def match(self, passage: str, v: torch.Tensor, target: float, key: str, s0: float, max_steps: int = 20, tol: float = 0.05, s_max: float = 16.0):
        """Find s such that impact[key](v, s) is within tol (relative) of target, by log-space bisection.
        Returns (s, impact, converged)."""
        ok = lambda x: abs(x[key] - target) <= tol * target
        hi = max(s0, 1e-3)
        imp_hi = self.measure(passage, v, hi)
        if ok(imp_hi):
            return hi, imp_hi, True
        best = (hi, imp_hi)
        # bracket from above: grow hi until impact >= target
        lo, imp_lo = None, None
        while imp_hi[key] < target and hi < s_max:
            lo, imp_lo = hi, imp_hi
            hi *= 2.0
            imp_hi = self.measure(passage, v, hi)
            if ok(imp_hi):
                return hi, imp_hi, True
        if imp_hi[key] < target:
            return hi, imp_hi, False
        # bracket from below: shrink lo until impact <= target
        if lo is None:
            lo = hi / 2.0
            imp_lo = self.measure(passage, v, lo)
            n = 0
            while imp_lo[key] > target and n < 12:
                hi, imp_hi = lo, imp_lo
                lo /= 2.0
                imp_lo = self.measure(passage, v, lo)
                n += 1
            if ok(imp_lo):
                return lo, imp_lo, True
        for cand in ((lo, imp_lo), (hi, imp_hi)):
            if abs(cand[1][key] - target) < abs(best[1][key] - target):
                best = cand
        for _ in range(max_steps):
            mid = math.sqrt(lo * hi)
            m = self.measure(passage, v, mid)
            if ok(m):
                return mid, m, True
            if abs(m[key] - target) < abs(best[1][key] - target):
                best = (mid, m)
            if m[key] < target:
                lo = mid
            else:
                hi = mid
        return best[0], best[1], False


def yes_no_ids(tok) -> Tuple[List[int], List[int]]:
    yes = {tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes", "yes")}
    no = {tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No", "no")}
    return sorted(yes), sorted(no)


@torch.no_grad()
def detection_score(model, tok, inj: Injector, passage: str, v, s, yes_ids, no_ids, device="cuda") -> float:
    pr = build_prompt(tok, DETECT_USER, passage, device=device)
    with injecting(inj, v, s, pr.span):
        logits = model(pr.ids, use_cache=False).logits[0, -1].float()
    lp = F.log_softmax(logits, -1)
    return float(torch.logsumexp(lp[yes_ids], 0) - torch.logsumexp(lp[no_ids], 0))


@torch.no_grad()
def identification_scores(model, tok, inj: Injector, passage: str, v, s, candidates: Sequence[str], device="cuda") -> List[float]:
    """Summed log-prob of ' {cand}.' after the ID prefix, injection active over the passage only."""
    pr = build_prompt(tok, DETECT_USER, passage, assistant_prefix=ID_PREFIX, device=device)
    scores = []
    for c in candidates:
        cont = tok(" " + c + ".", add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        ids = torch.cat([pr.ids, cont], 1)
        with injecting(inj, v, s, pr.span):
            logits = model(ids, use_cache=False).logits[0].float()
        lp = F.log_softmax(logits[pr.ids.shape[1] - 1 : -1], -1)
        scores.append(float(lp.gather(1, cont[0].view(-1, 1)).sum()))
    return scores


@torch.no_grad()
def displacement_vector(model, tok, inj: Injector, passage: str, v, s, layer: int, device="cuda") -> torch.Tensor:
    """Δh at `layer`, last passage token, detection prompt, base model. For the external decoder ceiling."""
    pr = build_prompt(tok, DETECT_USER, passage, device=device)
    with adapter_off(model):
        inj.clear()
        hc = model(pr.ids, output_hidden_states=True, use_cache=False).hidden_states[layer + 1][0, pr.span[1] - 1].float()
        with injecting(inj, v, s, pr.span):
            hi = model(pr.ids, output_hidden_states=True, use_cache=False).hidden_states[layer + 1][0, pr.span[1] - 1].float()
    return (hi - hc).cpu()


def random_unit(d: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(d, generator=g)
    return r / r.norm()


@torch.no_grad()
def last_token_states(model, tok, texts: Sequence[str], layer: int, chat: bool = True, device="cuda") -> torch.Tensor:
    """[N, d] float32 residual at `layer`, last token. chat=True wraps each text as a user turn (+ generation prompt)."""
    out = []
    for t in texts:
        s = tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True) if chat else t
        ids = tok(s, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        out.append(model(ids, output_hidden_states=True, use_cache=False).hidden_states[layer + 1][0, -1].float().cpu())
    return torch.stack(out)


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm()


def template_vectors(model, tok, words, baseline, layer, template: str, chat: bool, device="cuda") -> Dict[str, torch.Tensor]:
    """Concept vectors from an arbitrary template: h(template(w)) - mean_b h(template(b)), unit-normalised."""
    base = last_token_states(model, tok, [template.format(c=b) for b in baseline], layer, chat, device).mean(0)
    H = last_token_states(model, tok, [template.format(c=w) for w in words], layer, chat, device)
    return {w: unit(h - base) for w, h in zip(words, H)}


def contrast_direction(model, tok, pos: Sequence[str], neg: Sequence[str], layer: int, device="cuda") -> torch.Tensor:
    """Mean-difference direction (chat-wrapped, last token), unit-normalised."""
    return unit(last_token_states(model, tok, pos, layer, True, device).mean(0) - last_token_states(model, tok, neg, layer, True, device).mean(0))
