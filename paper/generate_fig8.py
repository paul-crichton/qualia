#!/usr/bin/env python3
"""Generate Figure 8: Extreme-Horizon Scaling Ladder (N=8 -> 8,192) & 5-Seed Polish Ablation."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "figures" / "fig8_extreme_horizon_and_ablation.pdf"

exp64 = json.loads((ROOT / "experiments/wave12_exact_horizon/results/exp64_to_66_wave12.json").read_text())
exp69 = json.loads((ROOT / "experiments/wave14_simple_groups/results/exp69_a5_a6_s6_8192.json").read_text())
exp70 = json.loads((ROOT / "experiments/wave15_barrington_ablation/results/exp70_barrington_and_ablation.json").read_text())

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

# --- Panel (a): Extreme-Horizon Scaling (N = 8 -> 8,192) ---
Ns_full = [8, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
Ns_ab = [8, 64, 512, 2048, 8192]

# Flat 100% champions (SO(3), A_5, S_5 Polish ON, A_6)
ax1.plot(Ns_full, [100.0] * len(Ns_full), "-o", color="#0d9488", lw=2.4, ms=5.5,
         label=r"$SO(3)$ (24st), $A_5$ (60st), $S_5$ (120st, 5/5), $A_6$ (360st): 100.0%")

# S_5 Polish OFF (5 seeds mean +/- std)
ab = exp70["exp70b_s5_5seed_polish_ablation"]
off_mean = [ab["polish_off_summary"][f"acc_{n}_mean"] * 100 for n in Ns_ab]
off_std = [ab["polish_off_summary"][f"acc_{n}_std"] * 100 for n in Ns_ab]
ax1.plot(Ns_ab, off_mean, "--s", color="#ea580c", lw=2.0, ms=5.5,
         label=r"$S_5$ MatrixExp Polish OFF (Pure CE, 5 seeds)")
ax1.fill_between(Ns_ab,
                 np.clip(np.array(off_mean) - np.array(off_std), 0, 100),
                 np.clip(np.array(off_mean) + np.array(off_std), 0, 100),
                 color="#ea580c", alpha=0.16)

# Dual-Reg D4xD4 (Exp. 64)
dr = exp64["exp64_exact_od_1024x"]["models"][0]["acc_by_N"]
ax1.plot(Ns_full, [dr[str(n)] * 100 for n in Ns_full], "-^", color="#2563eb", lw=1.8, ms=5,
         label=r"Dual-Reg $D_4\times D_4$ + 20% NOOP (Exp. 64)")

# S_6 (720 states, pre-grokking boundary)
s6 = exp69["groups"][2]["acc_by_N"]
ax1.plot(Ns_full, [s6[str(n)] * 100 for n in Ns_full], ":d", color="#7c3aed", lw=1.7, ms=5,
         label=r"$S_6$ (720st, pre-grokking RMS=0.34, Exp. 69)")

# Standard-MiniGPT baseline on SO(3) / A_5
ax1.plot([8, 16, 32, 64, 128], [58.5, 4.0, 3.5, 4.0, 6.0], "-x", color="#dc2626", lw=1.8, ms=6,
         label=r"Standard-MiniGPT ($594\mathrm{K}$p, $SO(3)$)")

ax1.set_xscale("log", base=2)
ax1.set_xticks([8, 32, 128, 512, 2048, 8192])
ax1.set_xticklabels(["8\n(1×)", "32\n(4×)", "128\n(16×)", "512\n(64×)", "2048\n(256×)", "8192\n(1024×)"])
ax1.set_ylim(-4, 107)
ax1.set_xlabel("Evaluation Sequence Length $N$ (OOD Factor vs. $N_{\\mathrm{train}} \\leq 8$)")
ax1.set_ylabel("Exact Final-State Accuracy (%)")
ax1.set_title("(a) Extreme-Horizon OOD Scaling ($N = 8 \\to 8{,}192$)")
ax1.grid(True, linestyle="--", alpha=0.25)
ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

# --- Panel (b): 5-Seed Polish Ablation + Barrington NC^1 & Qwen7B CoProc ---
cats = [
    "S5 Polish ON\n(N=8192, 5/5)",
    "S5 Polish OFF\n(N=8192, 5 seeds)",
    "Barrington NC1\n(Depth 5, 7012t)",
    "Qwen7B+SO(6)\n(Unseen 65Kw)",
    "Qwen7B Zero-Shot\n(6 steps)",
]
vals = [100.0, ab["polish_off_summary"]["acc_8192_mean"] * 100, 100.0, 100.0, 20.0]
errs = [0.0, ab["polish_off_summary"]["acc_8192_std"] * 100, 0.0, 0.0, 0.0]
colors = ["#0d9488", "#ea580c", "#2563eb", "#059669", "#dc2626"]

x = np.arange(len(cats))
bars = ax2.bar(x, vals, yerr=errs, capsize=4, color=colors, width=0.58, alpha=0.9, edgecolor="#1e293b", linewidth=0.6)
for b, v in zip(bars, vals):
    ax2.text(b.get_x() + b.get_width() / 2, min(v + 3.0, 102.5), f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

ax2.set_xticks(x)
ax2.set_xticklabels(cats, fontsize=7.6)
ax2.set_ylim(0, 116)
ax2.set_ylabel("Accuracy (%)")
ax2.set_title("(b) Polish Ablation, $\\mathrm{NC}^1$ Circuits & 7B Co-Processor")
ax2.grid(True, axis="y", linestyle="--", alpha=0.25)

plt.tight_layout()
fig.savefig(OUT, bbox_inches="tight")
print(f"Saved {OUT} ({OUT.stat().st_size} bytes)")
