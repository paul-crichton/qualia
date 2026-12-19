#!/usr/bin/env python3
"""
Exact numerical grader for experiments/benchmarks/sheaf_gauge_bench_v1.jsonl.
Zero external dependencies (Python 3 stdlib only).

Usage:
  # Self-test against ground truth (must score 120/120 = 100.0%)
  python3 experiments/benchmarks/evaluate_bench.py --self-test

  # Grade an LLM prediction file (JSONL with {"id": "...", "prediction": {...}})
  python3 experiments/benchmarks/evaluate_bench.py --predictions path/to/preds.jsonl
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple


DEFAULT_BENCH = Path(__file__).parent / "sheaf_gauge_bench_v1.jsonl"


def angle_close(a: float, b: float, tol: float = 1e-2) -> bool:
    diff = math.atan2(math.sin(a - b), math.cos(a - b))
    return abs(diff) <= tol


def num_close(a: Any, b: float, abs_tol: float = 1e-2, rel_tol: float = 1e-2) -> bool:
    try:
        af = float(a)
    except (TypeError, ValueError):
        return False
    if math.isnan(af) or math.isinf(af):
        return False
    return abs(af - b) <= max(abs_tol, rel_tol * abs(b))


def grade_item(item: Dict[str, Any], pred: Dict[str, Any]) -> Tuple[bool, str]:
    cat = item["category"]
    gt = item["ground_truth"]

    if cat == "frustrated_cycle_floor":
        ok_c = num_close(pred.get("curvature"), gt["curvature"])
        ok_l = num_close(pred.get("lambda0"), gt["lambda0"])
        if ok_c and ok_l:
            return True, "ok"
        return False, f"curvature_ok={ok_c}, lambda0_ok={ok_l}"

    if cat == "gauge_invariance_transform":
        ok_c = num_close(pred.get("curvature"), gt["curvature"])
        p_phases = pred.get("transformedPhases")
        gt_phases = gt["transformedPhases"]
        ok_p = (
            isinstance(p_phases, list)
            and len(p_phases) == len(gt_phases)
            and all(
                isinstance(x, (int, float)) and angle_close(float(x), float(g))
                for x, g in zip(p_phases, gt_phases)
            )
        )
        if ok_c and ok_p:
            return True, "ok"
        return False, f"curvature_ok={ok_c}, phases_ok={ok_p}"

    if cat == "dirichlet_energy":
        ok_e = num_close(pred.get("dirichletEnergy"), gt["dirichletEnergy"])
        return (ok_e, "ok" if ok_e else "dirichletEnergy_mismatch")

    if cat == "spectral_fission_threshold":
        ok_r = num_close(pred.get("isolationRatio"), gt["isolationRatio"], abs_tol=5e-2, rel_tol=2e-2)
        p_cls = str(pred.get("classification", "")).strip().upper()
        ok_cls = p_cls == gt["classification"]
        if ok_r and ok_cls:
            return True, "ok"
        return False, f"ratio_ok={ok_r}, class_ok={ok_cls}"

    # Calibrated 7B-sweet-spot benchmark categories
    if cat == "gauge_phase_single":
        try:
            pk = int(round(float(pred.get("k"))))
        except (TypeError, ValueError):
            return False, "invalid_k"
        ok = pk == int(gt["k"])
        return (ok, "ok" if ok else f"k={pk}!=gt={gt['k']}")

    if cat == "holonomy_exact":
        try:
            pc = int(round(float(pred.get("curvature"))))
        except (TypeError, ValueError):
            return False, "invalid_curvature"
        ok = pc == int(gt["curvature"])
        return (ok, "ok" if ok else f"curv={pc}!=gt={gt['curvature']}")

    if cat == "topology_flatness":
        try:
            pb = int(round(float(pred.get("betti1"))))
        except (TypeError, ValueError):
            return False, "invalid_betti1"
        pf = pred.get("always_flat")
        if isinstance(pf, str):
            pf = pf.strip().lower() == "true"
        ok_b = pb == int(gt["betti1"])
        ok_f = bool(pf) == bool(gt["always_flat"])
        return (ok_b and ok_f, "ok" if (ok_b and ok_f) else f"betti1_ok={ok_b}, flat_ok={ok_f}")

    if cat == "fission_binary":
        p_cls = str(pred.get("classification", "")).strip().upper()
        ok = p_cls == gt["classification"]
        return (ok, "ok" if ok else f"cls={p_cls}!=gt={gt['classification']}")

    return False, f"unknown_category:{cat}"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Grade SheafMind Gauge Benchmark predictions.")
    parser.add_argument("--bench", type=Path, default=DEFAULT_BENCH)
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    bench = load_jsonl(args.bench)
    if args.self_test:
        preds = {row["id"]: row["ground_truth"] for row in bench}
    elif args.predictions:
        pred_rows = load_jsonl(args.predictions)
        preds = {row["id"]: row.get("prediction", {}) for row in pred_rows}
    else:
        raise SystemExit("Provide --predictions <file.jsonl> or --self-test")

    per_cat: Dict[str, List[bool]] = {}
    total_ok = 0
    for item in bench:
        cat = item["category"]
        per_cat.setdefault(cat, [])
        ok, _ = grade_item(item, preds.get(item["id"], {}))
        per_cat[cat].append(ok)
        if ok:
            total_ok += 1

    print(f"SheafMind Benchmark Evaluation ({args.bench.name})")
    print("-" * 56)
    for cat, flags in sorted(per_cat.items()):
        passed = sum(flags)
        print(f"  {cat:<30} {passed:>3}/{len(flags):<3} ({100.0 * passed / len(flags):5.1f}%)")
    print("-" * 56)
    print(f"  {'OVERALL':<30} {total_ok:>3}/{len(bench):<3} ({100.0 * total_ok / len(bench):5.1f}%)")

    if args.self_test and total_ok != len(bench):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
