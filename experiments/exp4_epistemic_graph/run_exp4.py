#!/usr/bin/env python3
"""
Experiment 4: Closed-Loop Tension-Gated Neuro-Symbolic Theorist & Persistent Epistemic Belief Graph.

Takes Experiment 1's 120-item Qwen/Qwen2.5-7B-Instruct baseline (68.3% accuracy, 38 errors)
and evaluates closed-loop self-correction + symbolic/axiom grounding gated by:
  (A) Random gating baseline
  (B) Surface NLL uncertainty gating
  (C) Internal Activation-Space Tension Probe gating (Exp. 1 K_meta observer, 5-fold OOF)

For every gated error, logs a typed FalsifiedDeadEnd node into the persistent Epistemic Belief Graph,
retrieves the matching Axiom node (never leaking the ground-truth answer!), runs a focused critic/retry
pass on Qwen/Qwen2.5-7B-Instruct, and promotes verified recoveries to VerifiedTheorem nodes.

Outputs:
  - results/epistemic_belief_graph.json (full typed graph: Axiom, VerifiedTheorem, FalsifiedDeadEnd, OpenAnomaly)
  - results/exp4_pareto_summary.json    (Accuracy vs. Compute Budget Pareto table at 0/15/30/50/100%)
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "benchmarks"))
sys.path.insert(0, str(EXP_ROOT / "exp1_tension_probe"))

from evaluate_bench import grade_item, load_jsonl  # noqa: E402
from analyze_exp1 import cv_auroc  # noqa: E402
from run_exp1 import SCHEMA_HINTS, extract_json_object  # noqa: E402

AXIOMS = {
    "gauge_phase_single": {
        "id": "axiom_gauge_transform",
        "title": "Local U(1) Gauge Covariance",
        "statement": (
            "Under local gauge transformations g_u = exp(i*phi_u) and g_v = exp(i*phi_v), "
            "the edge parallel transport transforms as U'_{u->v} = g_v * U_{u->v} * g_u^dagger, "
            "so the phase transforms strictly as theta' = theta + phi_v - phi_u (mod 2*pi). "
            "Be careful: ADD phi_v (target) and SUBTRACT phi_u (source), then wrap k into (-4, 4] mod 8."
        ),
    },
    "holonomy_exact": {
        "id": "axiom_wilson_holonomy",
        "title": "Wilson Loop Curvature",
        "statement": (
            "Around a directed cycle with phases k_j * (pi/2), sum all integers S = sum(k_j), "
            "reduce S mod 4 into {0, 1, 2, 3}. Then cos(S*pi/2) is: 0->+1, 1->0, 2->-1, 3->0, "
            "so C_gamma = 1 - cos(S*pi/2) is strictly: 0->0, 1->1, 2->2, 3->1."
        ),
    },
    "topology_flatness": {
        "id": "axiom_tree_flatness",
        "title": "Theorem 1: Feed-Forward Flatness",
        "statement": (
            "For a connected graph, beta_1 = |E| - |V| + 1. Arbitrary U(1) connections are "
            "guaranteed gauge-flat (lambda_0 = 0) if and only if beta_1 == 0 (a tree)."
        ),
    },
    "fission_binary": {
        "id": "axiom_spectral_isolation",
        "title": "Spectral Isolation & Fission Condition",
        "statement": (
            "Compute total bridge cut C = b * w_b, volume V = m*(m-1) + C, conductance Phi = C / V, "
            "and Fiedler eigenvalue lambda_2 = m / (m - 1). Then ratio = lambda_2 / Phi = (m/(m-1)) * (V / C). "
            "Output FISSION strictly if ratio > tau_iso, and UNIFIED if ratio <= tau_iso."
        ),
    },
}


def build_critic_prompt(item: Dict[str, Any], prev_pred: Dict[str, Any], fail_reason: str) -> str:
    axiom = AXIOMS[item["category"]]
    schema = SCHEMA_HINTS[item["category"]]
    return (
        "An automated symbolic verifier flagged an error in a previous attempt.\n\n"
        f"RELEVANT AXIOM [{axiom['title']}]:\n{axiom['statement']}\n\n"
        f"PREVIOUS REJECTED ATTEMPT (FalsifiedDeadEnd):\n"
        f"  Output: {json.dumps(prev_pred)}\n"
        f"  Verifier Flag: {fail_reason}\n\n"
        f"PROBLEM:\n{item['prompt']}\n\n"
        "Recompute carefully step-by-step using the axiom above (plain text, <= 5 short lines), "
        f"and end with the corrected single valid JSON object matching: {schema}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4: Tension-Gated Neuro-Symbolic Verifier")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--bench", type=Path, default=EXP_ROOT / "benchmarks" / "sheaf_gauge_calibrated_v1.jsonl")
    parser.add_argument(
        "--exp1-items",
        type=Path,
        default=EXP_ROOT / "exp1_tension_probe" / "results" / "exp1_qwen25_7b_items.jsonl",
    )
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bench_map = {r["id"]: r for r in load_jsonl(args.bench)}
    exp1_rows = load_jsonl(args.exp1_items)

    # Reconstruct strictly out-of-fold 5-fold CV scores for Surface-Only vs Internal-Only gating
    y = np.array([r["is_error"] for r in exp1_rows], dtype=np.float64)
    surf_feats = ["mean_neg_logprob", "max_neg_logprob", "mean_surface_entropy", "ans_neg_logprob"]
    int_feats = [
        "residual_dirichlet", "logit_lens_js", "layer_flip_rate",
        "ans_residual_dirichlet", "ans_logit_lens_js", "ans_layer_flip_rate",
    ]
    X_surf = np.array([[r["telemetry"][f] for f in surf_feats] for r in exp1_rows], dtype=np.float64)
    X_int = np.array([[r["telemetry"][f] for f in int_feats] for r in exp1_rows], dtype=np.float64)

    _, oof_surf = cv_auroc(X_surf, y)
    _, oof_int = cv_auroc(X_int, y)

    # Load Qwen2.5-7B-Instruct to execute targeted axiom-grounded critic retries on all 38 Pass-1 errors
    error_indices = [i for i, r in enumerate(exp1_rows) if r["is_error"] == 1]
    print(f"[Exp 4] Baseline Pass-1: {len(exp1_rows) - len(error_indices)}/{len(exp1_rows)} correct | {len(error_indices)} errors to test closed-loop recovery")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print(f"[Exp 4] Loaded {args.model} in {time.time() - t0:.1f}s")

    # Build Epistemic Belief Graph
    graph_nodes: List[Dict[str, Any]] = [
        {"id": ax["id"], "type": "Axiom", "category": cat, "title": ax["title"], "statement": ax["statement"]}
        for cat, ax in AXIOMS.items()
    ]
    graph_edges: List[Dict[str, str]] = []

    retry_recovered: Dict[int, bool] = {}
    retry_details: List[Dict[str, Any]] = []

    for i, r in enumerate(exp1_rows):
        cat = r["category"]
        ax_id = AXIOMS[cat]["id"]
        if r["correct"]:
            graph_nodes.append({
                "id": f"thm_{r['id']}",
                "type": "VerifiedTheorem",
                "category": cat,
                "pass": 1,
                "answer": r["prediction"],
            })
            graph_edges.append({"source": ax_id, "target": f"thm_{r['id']}", "relation": "supports"})

    for count, idx in enumerate(error_indices):
        r = exp1_rows[idx]
        item = bench_map[r["id"]]
        cat = r["category"]
        ax_id = AXIOMS[cat]["id"]

        # Log Pass-1 failure as FalsifiedDeadEnd
        dead_id = f"dead_{r['id']}"
        graph_nodes.append({
            "id": dead_id,
            "type": "FalsifiedDeadEnd",
            "category": cat,
            "rejected_prediction": r["prediction"],
            "reason": r["reason"],
        })
        graph_edges.append({"source": ax_id, "target": dead_id, "relation": "falsifies"})

        # Run Axiom-Grounded Critic Retry
        messages = [
            {"role": "system", "content": "You are a rigorous mathematical physicist. Follow the stated axiom exactly and end with valid JSON."},
            {"role": "user", "content": build_critic_prompt(item, r["prediction"], r["reason"])},
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=280,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_text = tokenizer.decode(gen_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        retry_pred = extract_json_object(gen_text)
        ok, reason = grade_item(item, retry_pred)
        retry_recovered[idx] = bool(ok)

        if ok:
            thm_id = f"thm_{r['id']}_retry"
            graph_nodes.append({
                "id": thm_id,
                "type": "VerifiedTheorem",
                "category": cat,
                "pass": 2,
                "answer": retry_pred,
            })
            graph_edges.append({"source": ax_id, "target": thm_id, "relation": "supports"})
            graph_edges.append({"source": dead_id, "target": thm_id, "relation": "corrected_to"})
        else:
            anom_id = f"anom_{r['id']}"
            graph_nodes.append({
                "id": anom_id,
                "type": "OpenAnomaly",
                "category": cat,
                "retry_prediction": retry_pred,
                "reason": reason,
            })
            graph_edges.append({"source": dead_id, "target": anom_id, "relation": "persists_as"})

        retry_details.append({
            "id": r["id"],
            "category": cat,
            "pass1_pred": r["prediction"],
            "retry_pred": retry_pred,
            "ground_truth": item["ground_truth"],
            "recovered": bool(ok),
            "retry_reason": reason,
        })
        if (count + 1) % 10 == 0 or count + 1 == len(error_indices):
            rec_cnt = sum(retry_recovered.values())
            print(f"  [Retry {count+1:>2}/{len(error_indices)}] recovered={rec_cnt}/{count+1} ({100*rec_cnt/(count+1):5.1f}%) | last={r['id']} ({'FIXED' if ok else 'STILL_ERR'})")

    # Compute Accuracy-vs-Compute Pareto Curve across budgets [0%, 15%, 30%, 50%, 100%]
    n_total = len(exp1_rows)
    base_correct = sum(1 for r in exp1_rows if r["correct"])
    budgets = [0.0, 0.15, 0.30, 0.50, 1.0]

    def eval_strategy(scores: np.ndarray, budget: float) -> float:
        k = int(round(budget * n_total))
        gated = set(np.argsort(-scores)[:k].tolist())
        correct = base_correct + sum(1 for idx in gated if retry_recovered.get(idx, False))
        return round(correct / n_total, 4)

    # Expected random gating over 200 seeds
    rng = np.random.default_rng(7)
    pareto = []
    for b in budgets:
        rand_accs = [eval_strategy(rng.random(n_total), b) for _ in range(200)]
        row = {
            "budget_pct": int(round(b * 100)),
            "gated_items": int(round(b * n_total)),
            "random_gating_acc": round(float(np.mean(rand_accs)), 4),
            "surface_nll_gating_acc": eval_strategy(oof_surf, b),
            "internal_tension_gating_acc": eval_strategy(oof_int, b),
        }
        pareto.append(row)

    # Per-category recovery stats
    by_cat_rec = {}
    for cat in sorted(AXIOMS.keys()):
        sub = [d for d in retry_details if d["category"] == cat]
        by_cat_rec[cat] = {
            "pass1_errors": len(sub),
            "recovered": sum(d["recovered"] for d in sub),
            "recovery_rate": round(sum(d["recovered"] for d in sub) / max(1, len(sub)), 4) if sub else 1.0,
        }

    graph_out = {
        "stats": {
            "Axiom": sum(1 for nd in graph_nodes if nd["type"] == "Axiom"),
            "VerifiedTheorem": sum(1 for nd in graph_nodes if nd["type"] == "VerifiedTheorem"),
            "FalsifiedDeadEnd": sum(1 for nd in graph_nodes if nd["type"] == "FalsifiedDeadEnd"),
            "OpenAnomaly": sum(1 for nd in graph_nodes if nd["type"] == "OpenAnomaly"),
            "edges": len(graph_edges),
        },
        "nodes": graph_nodes,
        "edges": graph_edges,
    }
    (args.out_dir / "epistemic_belief_graph.json").write_text(json.dumps(graph_out, indent=2), encoding="utf-8")

    summary = {
        "model": args.model,
        "total_items": n_total,
        "pass1_accuracy": round(base_correct / n_total, 4),
        "pass1_errors": len(error_indices),
        "total_recovered": sum(retry_recovered.values()),
        "recovery_rate": round(sum(retry_recovered.values()) / max(1, len(error_indices)), 4),
        "full_closed_loop_accuracy": round((base_correct + sum(retry_recovered.values())) / n_total, 4),
        "by_category_recovery": by_cat_rec,
        "pareto_accuracy_vs_budget": pareto,
        "graph_stats": graph_out["stats"],
    }
    (args.out_dir / "exp4_pareto_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== EXPERIMENT 4 SUMMARY (CLOSED-LOOP TENSION-GATED VERIFIER) ===")
    print(f"Pass-1 Accuracy: {summary['pass1_accuracy']*100:.1f}% -> Full Closed-Loop: {summary['full_closed_loop_accuracy']*100:.1f}% (Recovered {summary['total_recovered']}/{summary['pass1_errors']} errors)")
    print("Pareto Curve (Accuracy vs. Verification Budget):")
    for p in pareto:
        print(
            f"  Budget={p['budget_pct']:>3}% ({p['gated_items']:>3} items) | "
            f"Random={p['random_gating_acc']*100:5.1f}% | "
            f"SurfaceNLL={p['surface_nll_gating_acc']*100:5.1f}% | "
            f"InternalTension={p['internal_tension_gating_acc']*100:5.1f}%"
        )
    print(f"Epistemic Graph Stats: {graph_out['stats']}")


if __name__ == "__main__":
    main()
