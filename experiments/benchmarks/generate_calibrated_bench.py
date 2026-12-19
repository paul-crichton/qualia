#!/usr/bin/env python3
"""
Generate a 120-item calibrated-difficulty SheafMind & Discrete Gauge Theory benchmark
(sheaf_gauge_calibrated_v1.jsonl) designed so a 7B model lands in the 35-70% accuracy
sweet spot (avoiding 6-decimal mental trigonometry while requiring genuine gauge,
topological, and spectral reasoning).
"""

import json
import math
import random
from pathlib import Path


def generate() -> None:
    rng = random.Random(20261219)
    items = []

    # 1. Exact single-edge U(1) gauge transform (30 items)
    # theta'_{u->v} = theta_{u->v} + phi_v - phi_u (wrapped to (-pi, pi] or exact in units of pi/4)
    for i in range(30):
        # Express all angles as integer multiples of pi/4 in [-3, 4]
        th = rng.randint(-3, 4)
        phi_u = rng.randint(-3, 4)
        phi_v = rng.randint(-3, 4)
        raw = th + phi_v - phi_u
        # Wrap modulo 8 into (-4, 4]
        wrapped = ((raw + 3) % 8) - 3
        if wrapped == -4:
            wrapped = 4
        items.append({
            "id": f"cal_gauge_{i:03d}",
            "category": "gauge_phase_single",
            "prompt": (
                f"An edge (u -> v) has U(1) parallel-transport phase theta = ({th}/4)*pi. "
                f"Apply local gauge transformations g_u = exp(i * ({phi_u}/4)*pi) and "
                f"g_v = exp(i * ({phi_v}/4)*pi) using U'_{{u->v}} = g_v * U_{{u->v}} * g_u^dagger. "
                f"What is the integer k in (-4, 4] such that the transformed phase theta' = (k/4)*pi (mod 2*pi)?"
            ),
            "ground_truth": {"k": wrapped},
        })

    # 2. Exact Holonomy & Integer Curvature C_gamma in {0, 1, 2} (30 items)
    for i in range(30):
        n = rng.choice([3, 4, 5])
        # Multiples of pi/2 in {-1, 0, 1, 2}
        ks = [rng.choice([-1, 0, 1, 2]) for _ in range(n)]
        total_k = sum(ks) % 4
        # cos(total_k * pi/2): 0->1, 1->0, 2->-1, 3->0
        cos_val = {0: 1, 1: 0, 2: -1, 3: 0}[total_k]
        curv = 1 - cos_val  # exact integer in {0, 1, 2}
        items.append({
            "id": f"cal_hol_{i:03d}",
            "category": "holonomy_exact",
            "prompt": (
                f"A {n}-node directed cycle has U(1) edge phases given as integer multiples of (pi/2): "
                f"k = {ks} (so theta_j = k_j * pi/2). "
                f"Compute the exact integer Wilson loop gauge curvature C_gamma = 1 - cos(sum(theta_j)) in {{0, 1, 2}}."
            ),
            "ground_truth": {"curvature": curv},
        })

    # 3. Topology & Feed-Forward Flatness (30 items)
    for i in range(30):
        n = rng.randint(5, 8)
        make_tree = (i % 2 == 0)
        edges = []
        # Spanning tree first
        for v in range(1, n):
            u = rng.randint(0, v - 1)
            edges.append((u, v))
        extra = 0 if make_tree else rng.randint(1, 3)
        existing = set(edges)
        attempts = 0
        while len(edges) < (n - 1) + extra and attempts < 50:
            attempts += 1
            u = rng.randint(0, n - 1)
            v = rng.randint(0, n - 1)
            if u < v and (u, v) not in existing:
                existing.add((u, v))
                edges.append((u, v))
        rng.shuffle(edges)
        betti1 = len(edges) - n + 1  # connected graph => beta_0 = 1
        always_flat = (betti1 == 0)
        items.append({
            "id": f"cal_topo_{i:03d}",
            "category": "topology_flatness",
            "prompt": (
                f"A connected undirected graph has |V| = {n} nodes (labeled 0..{n-1}) and edge list "
                f"E = {edges}. Compute its first Betti number beta_1 = |E| - |V| + 1 and state whether "
                f"arbitrary U(1) edge phases are guaranteed to be gauge-flat (lambda_0 = 0, i.e., always_flat = true iff beta_1 == 0)."
            ),
            "ground_truth": {"betti1": betti1, "always_flat": always_flat},
        })

    # 4. Spectral Fission Binary Classification near critical boundary (30 items)
    for i in range(30):
        m = rng.choice([4, 5, 6, 7])
        b = rng.choice([1, 2, 3])
        tau_iso = rng.choice([6, 8, 10, 12])
        # Pick wb near critical threshold so it's genuinely challenging (50/50 split)
        # ratio = (m/(m-1)) * (m*(m-1) + b*wb) / (b*wb) = m^2 / (b*wb) + m/(m-1)
        # critical wb_c = m^2 / (b * (tau_iso - m/(m-1)))
        wb_c = (m * m) / (b * (tau_iso - m / (m - 1)))
        factor = rng.uniform(0.45, 0.85) if (i % 2 == 0) else rng.uniform(1.15, 1.75)
        wb = round(wb_c * factor, 2)
        if wb <= 0.05:
            wb = 0.1
        lambda2 = m / (m - 1)
        vol = m * (m - 1) + b * wb
        phi = (b * wb) / vol
        ratio = lambda2 / phi
        cls = "FISSION" if ratio > tau_iso else "UNIFIED"
        items.append({
            "id": f"cal_fis_{i:03d}",
            "category": "fission_binary",
            "prompt": (
                f"Two complete cliques K_{m} (all internal edge weights = 1) are joined by {b} bridge edge(s), "
                f"each of weight w_b = {wb}. Using lambda_2(K_{m}) = {m}/{m-1} and Cheeger leakage "
                f"Phi = (b * w_b) / ({m}*{m-1} + b * w_b), determine whether lambda_2 / Phi > {tau_iso} "
                f"(\"FISSION\") or <= {tau_iso} (\"UNIFIED\")."
            ),
            "ground_truth": {
                "classification": cls,
                "isolationRatio": round(ratio, 4),
            },
        })

    out_path = Path(__file__).parent / "sheaf_gauge_calibrated_v1.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in items:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(items)} calibrated items to {out_path}")


if __name__ == "__main__":
    generate()
