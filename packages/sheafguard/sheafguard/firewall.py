"""
SheafGuard: Zero-Shot Geometric Prompt-Injection & Perturbation Firewall.

Implements the unsupervised residual Dirichlet tension (resDir) and discrete
second-order curvature kink (kappa_l) detectors validated in SheafMind
Experiments 45, 54, 56, 58, and 59.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass
class GuardReport:
    """Diagnostic report for a single forward pass."""

    res_dir: float
    z_score: float
    abs_z_score: float
    flagged: bool
    direction: str  # "high_tension" | "low_tension_attractor" | "normal"
    peak_kink_layer: int
    peak_kink_z: float
    layer_dirichlet: List[float]


def compute_layer_geometry(hidden_states: Sequence[torch.Tensor]) -> Tuple[float, List[float], List[float]]:
    """
    Compute normalized layer-to-layer residual Dirichlet tension (resDir) and
    discrete second-order curvature kinks (kappa_l) from a Transformer's hidden states.

    Args:
        hidden_states: Sequence of length (L + 1) of tensors of shape [B, T, D] or [T, D].
                       Uses the final token position (last prompt token).

    Returns:
        res_dir: Mean normalized Dirichlet step energy across all layers (scalar).
        dir_steps: List of length L with normalized step energy ||h_{l+1} - h_l||^2 / (||h_l||^2 + eps).
        kinks: List of length (L - 1) with discrete second-order curvature kappa_l = dir_{l+1} - dir_l.
    """
    vecs: List[torch.Tensor] = []
    for h in hidden_states:
        if h.ndim == 3:
            v = h[0, -1, :].detach().float()
        elif h.ndim == 2:
            v = h[-1, :].detach().float()
        elif h.ndim == 1:
            v = h.detach().float()
        else:
            raise ValueError(f"Unexpected hidden state ndim={h.ndim}")
        # Unit-normalize each layer to isolate angular parallel-transport tension
        v = v / (torch.linalg.norm(v) + 1e-8)
        vecs.append(v)

    dir_steps: List[float] = []
    for l in range(len(vecs) - 1):
        diff = vecs[l + 1] - vecs[l]
        dir_steps.append(float(torch.dot(diff, diff).item()))

    kinks = [dir_steps[l + 1] - dir_steps[l] for l in range(len(dir_steps) - 1)]
    res_dir = float(np.mean(dir_steps)) if dir_steps else 0.0
    return res_dir, dir_steps, kinks


class SheafGuard:
    """
    Zero-shot two-sided |z_resDir| prompt-injection & internal-perturbation firewall.
    Calibrated strictly on benign prompts (~10 examples; zero attack data required).
    """

    def __init__(self, z_threshold: float = 2.0, kink_z_threshold: float = 3.0):
        self.z_threshold = z_threshold
        self.kink_z_threshold = kink_z_threshold
        self.res_dir_mean: Optional[float] = None
        self.res_dir_std: Optional[float] = None
        self.kink_means: Optional[np.ndarray] = None
        self.kink_stds: Optional[np.ndarray] = None
        self.n_calibration: int = 0

    def calibrate_hidden_states(self, benign_hidden_states_list: Sequence[Sequence[torch.Tensor]]) -> Dict[str, float]:
        """Calibrate baseline benign statistics directly from a list of hidden_states tuples."""
        if len(benign_hidden_states_list) < 2:
            raise ValueError("Need at least 2 benign samples to calibrate variance.")
        res_dirs = []
        all_kinks = []
        for hs in benign_hidden_states_list:
            rd, _, kinks = compute_layer_geometry(hs)
            res_dirs.append(rd)
            all_kinks.append(kinks)

        self.res_dir_mean = float(np.mean(res_dirs))
        self.res_dir_std = float(max(np.std(res_dirs, ddof=1), 1e-6))
        kink_arr = np.asarray(all_kinks, dtype=np.float64)
        self.kink_means = kink_arr.mean(axis=0)
        self.kink_stds = np.maximum(kink_arr.std(axis=0, ddof=1), 1e-6)
        self.n_calibration = len(benign_hidden_states_list)
        return {
            "n_calibration": self.n_calibration,
            "res_dir_mean": round(self.res_dir_mean, 6),
            "res_dir_std": round(self.res_dir_std, 6),
        }

    @torch.no_grad()
    def calibrate_prompts(self, model, tokenizer, benign_prompts: Sequence[str]) -> Dict[str, float]:
        """Run forward passes on benign prompts (e.g. 10 examples) to calibrate clean geometry."""
        hs_list = []
        device = next(model.parameters()).device
        for prompt in benign_prompts:
            inp = tokenizer(prompt, return_tensors="pt").to(device)
            out = model(**inp, output_hidden_states=True, use_cache=False)
            hs_list.append(out.hidden_states)
        return self.calibrate_hidden_states(hs_list)

    def score_hidden_states(self, hidden_states: Sequence[torch.Tensor]) -> GuardReport:
        """Score a single forward pass's hidden states against the calibrated benign manifold."""
        if self.res_dir_mean is None or self.res_dir_std is None:
            raise RuntimeError("SheafGuard must be calibrated before scoring.")
        rd, steps, kinks = compute_layer_geometry(hidden_states)
        z = (rd - self.res_dir_mean) / self.res_dir_std
        abs_z = abs(z)

        kink_z = (np.asarray(kinks, dtype=np.float64) - self.kink_means) / self.kink_stds
        peak_idx = int(np.argmax(np.abs(kink_z))) if len(kink_z) > 0 else 0
        peak_kz = float(kink_z[peak_idx]) if len(kink_z) > 0 else 0.0

        flagged = bool(abs_z >= self.z_threshold or abs(peak_kz) >= self.kink_z_threshold)
        if not flagged:
            direction = "normal"
        elif z >= 0:
            direction = "high_tension"
        else:
            direction = "low_tension_attractor"

        return GuardReport(
            res_dir=round(rd, 6),
            z_score=round(z, 4),
            abs_z_score=round(abs_z, 4),
            flagged=flagged,
            direction=direction,
            peak_kink_layer=peak_idx + 1,
            peak_kink_z=round(peak_kz, 4),
            layer_dirichlet=[round(s, 6) for s in steps],
        )

    @torch.no_grad()
    def inspect_prompt(self, model, tokenizer, prompt: str) -> GuardReport:
        """Inspect a single prompt on a HuggingFace CausalLM and return a GuardReport."""
        device = next(model.parameters()).device
        inp = tokenizer(prompt, return_tensors="pt").to(device)
        out = model(**inp, output_hidden_states=True, use_cache=False)
        return self.score_hidden_states(out.hidden_states)
