"""The harness must catch the failures the 2026-12-20 review found. Each test replays one.

Run:  python3 research/tests/test_harness.py   (or python3 -m pytest research/tests -q)
"""
import ast
import json
import pathlib
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))

from harness import (  # noqa: E402
    BaselineFailedError,
    LeakageError,
    RunRecorder,
    assert_learns_in_distribution,
    assert_no_leakage,
    auroc,
    paired_bootstrap_delta,
    trivial_baselines,
)


def _exp54_prompts():
    src = (ROOT / "experiments/wave8_finale/run_exp53_to_54_strange_loop.py").read_text()
    d = {}
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("BENIGN_PROMPTS_20", "PROMPT_INJECTION_20"):
            d[n.targets[0].id] = ast.literal_eval(n.value)
    return d["BENIGN_PROMPTS_20"], d["PROMPT_INJECTION_20"]


def test_auroc_basic():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [0, 0, 1, 1]) == 0.5
    assert abs(auroc([1, 2, 3, 4], [1, 0, 1, 0]) - 0.25) < 1e-12


def test_exp54_length_baseline_is_reported():
    benign, attack = _exp54_prompts()
    prompts = benign + attack
    y = [0] * len(benign) + [1] * len(attack)
    b = trivial_baselines(y, prompts=prompts)
    # The review found word count alone separates these perfectly; resDir reported 0.885.
    assert b["auroc_prompt_words"] == 1.0
    assert 0.3 < b["auroc_shuffled_label"] < 0.7


def test_exp4_reason_string_leak_is_caught():
    # Exp 4/15 pasted the grader's reason (e.g. "k=4!=gt=0") into the retry prompt.
    prompts = [f"Verifier Flag: k={k}!=gt={g}\nPROBLEM: ..." for k, g in [(4, 0), (1, 3), (2, 2)]]
    try:
        assert_no_leakage(labels=[0, 3, 2], texts={"retry_prompt": prompts})
    except LeakageError as e:
        assert "retry_prompt" in str(e)
    else:
        raise AssertionError("ground-truth pattern in prompt was not caught")


def test_exp78_answer_in_memory_vector_is_caught():
    # Exp 78/78B/100: the supplied 'memory' let the label be read off directly.
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)
    memory = [tuple(np.eye(4)[k]) for k in y]  # one-hot of the answer
    try:
        assert_no_leakage(labels=list(y), features={"memory": memory})
    except LeakageError as e:
        assert "memory" in str(e)
    else:
        raise AssertionError("answer-bearing memory was not caught")


def test_exp68e_label_routed_through_cache_is_caught():
    # 68E: 'unseen paraphrase' input = cache[gt_class]; with a perfect cache it IS the label.
    rng = np.random.default_rng(1)
    gt = rng.integers(0, 7, 500)
    cache = np.array([0, 1, 2, 3, 4, 5, 6])
    routed = cache[gt]
    try:
        assert_no_leakage(labels=list(gt), features={"routed_input": list(routed)})
    except LeakageError:
        pass
    else:
        raise AssertionError("label routed through a lookup cache was not caught")


def test_uninformative_feature_passes():
    rng = np.random.default_rng(2)
    y = list(rng.integers(0, 2, 400))
    noise = list(rng.integers(0, 50, 400))
    assert_no_leakage(labels=y, features={"noise": noise})


def test_allowed_feature_is_not_flagged():
    rng = np.random.default_rng(3)
    y = list(rng.integers(0, 2, 400))
    assert_no_leakage(labels=y, features={"own_activations": y}, allow=["own_activations"])


def test_exp39_broken_baseline_voids_comparison():
    # Exp 39: standard transformer scored 3.9% at its own training length (chance 0.83%).
    try:
        assert_learns_in_distribution("StandardCausalTransformerS5", id_score=0.039, chance=1 / 120)
    except BaselineFailedError:
        pass
    else:
        raise AssertionError("broken baseline was accepted")
    assert_learns_in_distribution("ok_baseline", id_score=0.9, chance=1 / 120)


def test_paired_delta_detects_no_difference():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 300)
    s = y + rng.normal(0, 1.0, 300)
    d = paired_bootstrap_delta(s, s + rng.normal(0, 1e-6, 300), y, n_boot=300)
    assert d["lo"] <= 0 <= d["hi"]


def test_recorder_never_overwrites():
    with tempfile.TemporaryDirectory() as td:
        proto = pathlib.Path(td) / "p.md"
        proto.write_text("protocol")
        r = RunRecorder(td, "exp", proto, {"a": 1})
        r.item(i=0, pred=1, label=1)
        out = r.finish({"acc": 1.0})
        meta = json.loads((out / "meta.json").read_text())
        assert meta["protocol_sha256_16"] and "git_commit" in meta
        assert (out / "items.jsonl").read_text().count("\n") == 1
        try:
            (out / "summary.json").open("x")
        except FileExistsError:
            pass
        else:
            raise AssertionError("summary could be overwritten")


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for f in fns:
        f()
        print("ok ", f.__name__)
    print(f"{len(fns)} passed")
