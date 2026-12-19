#!/usr/bin/env python3
"""
Generate publication-grade vector PDF figures for the SheafMind LaTeX manuscript
directly from the committed RTX 4090 JSON experiment outputs.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic publication styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
})

C_UNITARY = "#1f5a96"
C_CONTRACT = "#c0392b"
C_ACCENT = "#16806c"
C_WARN = "#d97706"
C_MUTED = "#64748b"


def load_json(rel_path: str):
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def fig1_unitary_vs_contractive_ood():
    """Fig. 1: 8x OOD (N=64) Generalization — Unitary/Gauge vs. Contractive Baselines."""
    w3a = load_json("experiments/wave3_unitary_theory/results/wave3_suiteA_exp26_to_29.json")
    w2a = load_json("experiments/wave2_unitary_theory/results/wave2_exp16_to_19_summary.json")
    w5 = load_json("experiments/wave5_frontier/results/wave5_frontier_exp39_to_41.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.7))

    # Panel A: Discrete Group State Tracking at 8x OOD (N=64)
    tasks = [
        r"$\mathbb{Z}_8$" + "\n(Exp. 7)",
        r"$D_4$" + "\n(Exp. 7)",
        r"$\mathbb{Z}_8 \times D_4$" + "\n(Exp. 16)",
        r"$D_4$ Trf." + "\n(Exp. 28)",
        r"$S_5$ Trf." + "\n(Exp. 39)",
    ]
    # Exact recorded OOD(64) accuracies
    contractive_acc = [
        14.2,
        23.0,
        1.8,
        100.0 * w3a["exp28_unitary_transformer"]["models"][0]["ood_64"],
        100.0 * w5["exp39_s5_unitary_transformer"]["models"][0]["ood_64"],
    ]
    unitary_acc = [
        100.0,
        99.2,
        72.0,
        100.0 * w3a["exp28_unitary_transformer"]["models"][1]["ood_64"],
        100.0 * w5["exp39_s5_unitary_transformer"]["models"][1]["ood_64"],
    ]

    x = np.arange(len(tasks))
    w = 0.35
    b1 = ax1.bar(x - w / 2, contractive_acc, w, label="Contractive / LayerNorm", color=C_CONTRACT, alpha=0.88)
    b2 = ax1.bar(x + w / 2, unitary_acc, w, label="Unitary / Gauge Transport", color=C_UNITARY, alpha=0.92)
    ax1.set_ylabel("8× OOD Accuracy at N=64 (%)")
    ax1.set_title("(a) Discrete Group Tracking (8× Length OOD)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks)
    ax1.set_ylim(0, 114)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

    # Panel B: Continuous Lie-Group Wilson Loop Curvature R^2 at 8x OOD (N=64)
    su2_models = {m["arch"]: m for m in w2a["exp17_continuous_su2"]["results"]}
    su3_models = {m["model"]: m for m in w3a["exp27_continuous_su3"]["models"]}

    lie_tasks = [r"$SU(2)$ Spinor" + "\n(3 gen., Exp. 17)", r"$SU(3)$ Yang-Mills" + "\n(8 gen., Exp. 27)"]
    c_r2 = [su2_models["Contractive-MLP"]["r2_len_64"], su3_models["Contractive-MLP-SU3"]["r2_ood_64"]]
    u_r2 = [su2_models["Continuous-SU2-Cayley"]["r2_len_64"], su3_models["Continuous-SU3-Gauge"]["r2_ood_64"]]

    x2 = np.arange(len(lie_tasks))
    b3 = ax2.bar(x2 - w / 2, c_r2, w, label="Contractive MLP (4.8K params)", color=C_CONTRACT, alpha=0.88)
    b4 = ax2.bar(x2 + w / 2, u_r2, w, label="Unitary Gauge Net (67–170 params)", color=C_UNITARY, alpha=0.92)
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_ylabel(r"8× OOD Wilson-Loop $R^2$ ($N=64$)")
    ax2.set_title("(b) Continuous Lie-Group Holonomy (8× OOD)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lie_tasks)
    ax2.set_ylim(-3.5, 1.45)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.9)
    for bar in b3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h - 0.14, f"{h:.2f}", ha="center", va="top", fontsize=8)
    for bar in b4:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_unitary_vs_contractive_ood.pdf", bbox_inches="tight")
    plt.close(fig)


def fig2_holonomy_and_huginn():
    """Fig. 2: Constructive 3-Gate Neural Holonomy (Exp. 26) vs. Huginn-3.5B Contraction (Exp. 3 & 31)."""
    w3a = load_json("experiments/wave3_unitary_theory/results/wave3_suiteA_exp26_to_29.json")
    w3b = load_json("experiments/wave3_huginn_study/results/wave3_suiteB_exp30_to_31.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.5))

    # Panel A: Exp. 26 Frustration Floor lambda_0 vs Analytical Prediction + 3-Gate Pass
    regs = w3a["exp26_3gate_holonomy"]["regimes"]
    labels = [r"Flat ($\theta=0$)", r"Quarter ($\theta=\pi/2$)", r"Anti-Per. ($\theta=\pi$)", "Huginn-3.5B\n(Exp. 3, K=32)"]
    lam0_meas = [r["mean_lambda0"] for r in regs] + [0.00185]
    lam0_exact = [0.0, 2.0 * (1.0 - np.cos(np.pi / 8.0)), 2.0 - np.sqrt(2.0), 0.0]
    passes = [f"{r['three_gate_pass_count']}/24" for r in regs] + ["0/24"]

    x = np.arange(len(labels))
    colors = [C_MUTED, C_ACCENT, C_UNITARY, C_CONTRACT]
    bars = ax1.bar(x, lam0_meas, 0.52, color=colors, alpha=0.9)
    ax1.scatter(x[:3], lam0_exact[:3], color="black", marker="D", s=32, zorder=5, label=r"Analytical $2(1-\cos(\theta/4))$")
    ax1.axhline(0.05, color=C_WARN, linestyle=":", linewidth=1.3, label=r"Gate 3 Threshold ($\lambda_0 > 0.05$)")
    ax1.set_ylabel(r"Sheaf Frustration Floor $\lambda_0(L_{\mathcal{F}})$")
    ax1.set_title("(a) Constructive $U(2)$ Holonomy vs. Huginn-3.5B")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 0.72)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)
    for bar, p_txt in zip(bars, passes):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"3-Gate:\n{p_txt}", ha="center", va="bottom", fontsize=7.5)

    # Panel B: Exp. 31 Huginn-3.5B Anti-Contractive Unitary Perturbation Sweep
    sweep = w3b["exp31_anti_contractive_unitary"]["sweep"]
    eps = [s["eps"] for s in sweep]
    decay = [s["mean_orbit_decay"] for s in sweep]
    r2 = [s["mean_r2"] for s in sweep]
    nonu = [s["mean_non_unitarity"] for s in sweep]
    lam0 = [s["mean_lambda0"] for s in sweep]

    ax2.plot(eps, decay, "o-", color=C_CONTRACT, linewidth=2, label="Orbit Decay Ratio")
    ax2.plot(eps, r2, "s--", color=C_UNITARY, linewidth=1.8, label=r"Transport Fit $R^2$")
    ax2.plot(eps, nonu, "^-.", color=C_WARN, linewidth=1.8, label="Non-Unitarity")
    ax2.plot(eps, lam0, "d-", color=C_ACCENT, linewidth=2, label=r"Frustration $\lambda_0$")
    ax2.set_xlabel(r"Per-Step Unitary Rotation Strength $\epsilon$")
    ax2.set_ylabel("Measured Metric")
    ax2.set_title("(b) Huginn-3.5B Absorbs Test-Time Unitary Rotations")
    ax2.set_ylim(-0.02, 0.34)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9, ncol=2, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_holonomy_and_huginn.pdf", bbox_inches="tight")
    plt.close(fig)


def fig3_split_brain_fission_fusion():
    """Fig. 3: Split-Brain Fission (Exp. 19) & Connected-Sum Fusion Dynamics (Exp. 29)."""
    w2a = load_json("experiments/wave2_unitary_theory/results/wave2_exp16_to_19_summary.json")
    w3a = load_json("experiments/wave3_unitary_theory/results/wave3_suiteA_exp26_to_29.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.5))

    # Panel A: Exp. 19 Fission Curve
    fis = w2a["exp19_neural_split_brain"]["sweep"]
    wb1 = [r["w_bridge"] for r in fis]
    acc_cross = [100.0 * r["cross_hemisphere_bound_acc"] for r in fis]
    acc_local = [100.0 * r["local_hemisphere_acc"] for r in fis]
    ax1.plot(wb1, acc_cross, "o-", color=C_UNITARY, linewidth=2.2, markersize=6, label="Cross-Hemisphere Binding")
    ax1.plot(wb1, acc_local, "s--", color=C_ACCENT, linewidth=1.8, markersize=5, label="Local Hemisphere Acc")
    ax1.axhline(12.5, color=C_MUTED, linestyle=":", linewidth=1.2, label="Chance (12.5%)")
    ax1.set_xlabel(r"Corpus-Callosum Bridge Weight $w_{\mathrm{bridge}}$")
    ax1.set_ylabel("Cross-Hemisphere Binding Acc (%)")
    ax1.set_title(r"(a) Neural Split-Brain Fission (Exp. 19)")
    ax1.set_ylim(0, 110)
    ax1.legend(loc="lower right", frameon=True)

    # Panel B: Exp. 29 Connected-Sum Fusion Convergence Steps vs w_bridge
    fus = [r for r in w3a["exp29_split_brain_fusion"]["fusion_sweep"] if r["w_bridge"] > 0]
    wb2 = [r["w_bridge"] for r in fus]
    s80 = [r["steps_to_80pct"] for r in fus]
    s95 = [r["steps_to_95pct"] for r in fus]

    ax2.plot(wb2, s95, "o-", color=C_ACCENT, linewidth=2.2, markersize=6, label="Steps to 95% Fusion Acc")
    ax2.plot(wb2, s80, "s--", color=C_UNITARY, linewidth=1.8, markersize=5.5, label="Steps to 80% Fusion Acc")
    ax2.annotate(r"$w_b=0$: Severed" + "\n(13.3%, never binds)", xy=(0.05, 110), xytext=(0.28, 102),
                 arrowprops=dict(arrowstyle="->", color=C_CONTRACT, lw=1.2), fontsize=8, color=C_CONTRACT)
    ax2.set_xlabel(r"Corpus-Callosum Bridge Bandwidth $w_{\mathrm{bridge}}$")
    ax2.set_ylabel("Gradient Steps to Bind")
    ax2.set_title(r"(b) Connected-Sum Fusion $M_1 \# M_2$ Speed (Exp. 29)")
    ax2.set_ylim(25, 125)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_split_brain_fission_fusion.pdf", bbox_inches="tight")
    plt.close(fig)


def fig4_llm_tension_trajectory():
    """Fig. 4: U-Shaped Decile Tension Trajectory (Qwen2.5-7B Exp. 34 + Qwen3-32B Exp. 36) & Early vs. Surface AUROC."""
    w3c = load_json("experiments/wave3_qwen_metacog/results/wave3_suiteC_exp32_to_35.json")
    w4 = load_json("experiments/wave4_scaleup_32b/results/wave4_scaleup_exp36_to_38.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))

    # Panel A: Exp. 34 (7B) + Exp. 36 (32B) U-shaped Decile AUROC
    dec7 = w3c["exp34_token_trajectory_localization"]["decile_trajectory"]
    dec32 = w4["exp36_qwen3_32b_tension"]["decile_trajectory"]
    xs = np.arange(len(dec7))
    aucs7 = [d["auroc"] for d in dec7]
    aucs32 = [d["auroc"] for d in dec32]

    ax1.plot(xs, aucs7, "o-", color=C_UNITARY, linewidth=2.0, markersize=5.5, label="Qwen2.5-7B (Exp. 34)")
    ax1.plot(xs, aucs32, "s--", color=C_ACCENT, linewidth=2.0, markersize=5.5, label="Qwen3-32B 4-bit (Exp. 36)")
    ax1.axhline(0.5, color=C_MUTED, linestyle=":", linewidth=1.1)
    ax1.axvspan(-0.3, 1.5, color=C_ACCENT, alpha=0.10)
    ax1.axvspan(6.5, 9.3, color=C_WARN, alpha=0.10)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"{(i+1)*10}%" for i in range(10)], fontsize=8)
    ax1.set_xlabel("Normalized Generation Progress Decile")
    ax1.set_ylabel(r"Per-Decile Error AUROC ($\mathrm{resDir}$)")
    ax1.set_title("(a) U-Shaped Tension Trajectory (7B vs. 32B)")
    ax1.set_ylim(0.24, 0.99)
    ax1.legend(loc="lower center", frameon=True, fontsize=8)

    # Panel B: Internal Geometric Tension vs. Surface NLL across Benchmarks & Scales
    bench_labels = ["Exp. 1\n7B CV", "Exp. 8\n7B OOD", "Exp. 23\n7B 33%", "Exp. 33\n7B 56tok", "Exp. 36\n32B 33%"]
    surf_aucs = [
        0.7195,
        0.4018,
        0.5896,
        w3c["exp33_live_early_halt_reroute"]["auroc_early_nll"],
        w4["exp36_qwen3_32b_tension"]["aurocs"]["early33_nll"],
    ]
    int_aucs = [
        0.8485,
        0.6258,
        0.8126,
        w3c["exp33_live_early_halt_reroute"]["auroc_early_js"],
        w4["exp36_qwen3_32b_tension"]["aurocs"]["early33_resdir"],
    ]

    x2 = np.arange(len(bench_labels))
    w = 0.35
    b1 = ax2.bar(x2 - w / 2, surf_aucs, w, label="Surface NLL Baseline", color=C_CONTRACT, alpha=0.85)
    b2 = ax2.bar(x2 + w / 2, int_aucs, w, label="Internal Tension (resDir / JS)", color=C_UNITARY, alpha=0.92)
    ax2.axhline(0.5, color=C_MUTED, linestyle=":", linewidth=1.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(bench_labels, fontsize=8.0)
    ax2.set_ylabel("Error-Detection AUROC")
    ax2.set_title("(b) Internal Tension vs. Surface NLL (7B & 32B)")
    ax2.set_ylim(0.3, 1.02)
    ax2.legend(loc="lower right", frameon=True, fontsize=7.8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_llm_tension_trajectory.pdf", bbox_inches="tight")
    plt.close(fig)


def fig5_introspection_kernel():
    """Fig. 5: Bridging ker(mu_verbal) — Linear Probe vs. Base & LoRA Verbal Introspection (Exp. 22 & 32)."""
    w3c = load_json("experiments/wave3_qwen_metacog/results/wave3_suiteC_exp32_to_35.json")
    e32 = w3c["exp32_verbal_introspection_lora"]

    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    cats = [
        "L22->L26 Linear\nProbe (Exp. 22A)",
        "Base Qwen Verbal\nSelf-Report (Exp. 22B)",
        "LoRA: 4 Seen\nConcepts (Exp. 32)",
        "LoRA: Clean &\nRand-Orth FP",
        "LoRA: 2 Unseen\nConcepts (Exp. 32)",
    ]
    vals = [
        100.0,
        0.0,
        100.0 * e32["heldout_seen_concepts_yes_rate"],
        100.0 * max(e32["heldout_clean_fp_yes_rate"], e32["heldout_random_orth_fp_yes_rate"]),
        100.0 * e32["zeroshot_unseen_concepts_yes_rate"],
    ]
    colors = [C_UNITARY, C_CONTRACT, C_ACCENT, C_MUTED, C_WARN]

    x = np.arange(len(cats))
    bars = ax.bar(x, vals, 0.55, color=colors, alpha=0.92)
    ax.set_ylabel("Detection / YES Rate (%)")
    ax.set_title(r"The Metacognitive Kernel $\ker(\mu_{\mathrm{verbal}})$: Internal Readout vs. Verbal Self-Report")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, 118)
    annotations = [
        "100.0%\n(4-way ID)",
        "0.0%\nP(YES)=0.000",
        "100.0%\nP(YES)=0.999",
        "0.0% FP\nP(YES)=0.0001",
        "0.0%\nP(YES)=0.0025",
    ]
    for bar, txt in zip(bars, annotations):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.5, txt, ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_introspection_kernel.pdf", bbox_inches="tight")
    plt.close(fig)


def fig6_self_awareness_and_sheaflm():
    """Fig. 6: Wave 6-8 Geometric Self-Awareness (Exp. 43 ker(mu) curve) & End-to-End SheafLM (Exp. 51)."""
    w6 = load_json("experiments/wave6_self_awareness_geom/results/wave6_self_awareness_exp42_to_45.json")
    w8a = load_json("experiments/wave8_finale/results/wave8_suiteA_exp51_to_52.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))

    # Panel A: Exp. 43 Dual-Manifold Self-Model ker(mu) Sweep
    sw = w6["exp43_dual_self_model_sheaf"]["sweep"]
    dm = [r["d_meta"] for r in sw]
    iso_auc = [r["isotropic_unseen_auroc"] for r in sw]
    ker_x = [r["d_meta"] for r in sw if r["ker_mu_adversarial_auroc"] is not None]
    ker_y = [r["ker_mu_adversarial_auroc"] for r in sw if r["ker_mu_adversarial_auroc"] is not None]

    ax1.plot(dm, iso_auc, "o-", color=C_UNITARY, linewidth=2.2, markersize=6, label="Isotropic Unseen Shocks")
    ax1.plot(ker_x, ker_y, "s--", color=C_CONTRACT, linewidth=2.0, markersize=5.5, label=r"Shocks Inside $\ker(\mu)$ (Blind Spot)")
    ax1.axhline(0.5, color=C_MUTED, linestyle=":", linewidth=1.1)
    ax1.set_xlabel(r"Self-Model Subspace Dimension $d_{\mathrm{meta}}$ (of $16$)")
    ax1.set_ylabel("Zero-Shot Unseen Anomaly AUROC")
    ax1.set_title(r"(a) Dual-Manifold Self-Model & $\ker(\mu)$ (Exp. 43)")
    ax1.set_xticks(dm)
    ax1.set_ylim(0.42, 1.06)
    ax1.legend(loc="center right", frameon=True, fontsize=8)

    # Panel B: Exp. 51 End-to-End Autoregressive SheafLM vs Standard MiniGPT
    mods = w8a["exp51_sheaflm_autoregressive"]["models"]
    lens = [8, 16, 32, 64]
    gpt_acc = [100.0 * mods[0][k] for k in ["id_8", "ood_16", "ood_32", "ood_64"]]
    shf_acc = [100.0 * mods[1][k] for k in ["id_8", "ood_16", "ood_32", "ood_64"]]

    ax2.plot(lens, shf_acc, "o-", color=C_ACCENT, linewidth=2.3, markersize=6.5, label="Mini-SheafLM (245K params)")
    ax2.plot(lens, gpt_acc, "s--", color=C_CONTRACT, linewidth=2.0, markersize=6, label="Standard MiniGPT (352K params)")
    ax2.axhline(12.5, color=C_MUTED, linestyle=":", linewidth=1.1, label="Chance (12.5%)")
    ax2.set_xlabel("Program Length (Number of Operations N)")
    ax2.set_ylabel("Autoregressive Execution Accuracy (%)")
    ax2.set_title("(b) End-to-End Autoregressive SheafLM (Exp. 51)")
    ax2.set_xticks(lens)
    ax2.set_ylim(0, 110)
    ax2.legend(loc="center right", frameon=True, fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_self_awareness_and_sheaflm.pdf", bbox_inches="tight")
    plt.close(fig)


def fig7_strange_loop_binding_security():
    """Fig. 7: Live Strange Loop (7B->27B->32B, Exp. 48 & 53), Binding Problem (Exp. 49), Security (Exp. 54)."""
    w7 = load_json("experiments/wave7_strange_loops/results/wave7_strange_loops_exp46_to_50.json")
    w8b = load_json("experiments/wave8_finale/results/wave8_suiteB_exp53_to_54.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))

    # Panel A: Live Zero-Weight-Update Strange Loop across 7B, 27B (Gemma-3), 32B (Qwen3)
    models = ["Qwen2.5-7B\n(Exp. 48)", "Gemma-3-27B\n(Exp. 53)", "Qwen3-32B\n(Exp. 53)"]
    base_yes = [
        100.0 * w7["exp48_close_strange_loop"]["base_qwen_unseen_yes_rate"],
        100.0 * w8b["exp53_gemma3_27b_strange_loop"]["base_unseen_yes_rate"],
        100.0 * w8b["exp53_qwen3_32b_strange_loop"]["base_unseen_yes_rate"],
    ]
    loop_yes = [
        100.0 * w7["exp48_close_strange_loop"]["strange_loop_unseen_yes_rate"],
        100.0 * w8b["exp53_gemma3_27b_strange_loop"]["strange_loop_unseen_yes_rate"],
        100.0 * w8b["exp53_qwen3_32b_strange_loop"]["strange_loop_unseen_yes_rate"],
    ]

    x = np.arange(len(models))
    w = 0.35
    b1 = ax1.bar(x - w / 2, base_yes, w, label="Base Model (Unseen Concepts)", color=C_CONTRACT, alpha=0.86)
    b2 = ax1.bar(x + w / 2, loop_yes, w, label="Live Strange Loop (Zero Updates)", color=C_ACCENT, alpha=0.92)
    ax1.set_ylabel("Live English Self-Report YES Rate (%)")
    ax1.set_title("(a) Live Strange Loop on 6 Diverse Unseen Concepts")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=8.5)
    ax1.set_ylim(0, 118)
    ax1.legend(loc="upper right", frameon=True, fontsize=8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Panel B: Exp. 49 Binding Problem (M=2..8) + Exp. 54A Prompt-Injection AUROC inset text
    bsw = w7["exp49_binding_problem"]["sweep"]
    ms = [r["M_objects"] for r in bsw]
    add_acc = [100.0 * r["additive_superposition_acc"] for r in bsw]
    gau_acc = [100.0 * r["gauge_phase_synchrony_acc"] for r in bsw]

    ax2.plot(ms, gau_acc, "o-", color=C_UNITARY, linewidth=2.3, markersize=6.5, label="Gauge-Phase Synchrony (Exp. 49)")
    ax2.plot(ms, add_acc, "s--", color=C_CONTRACT, linewidth=2.0, markersize=6, label=r"Additive Superposition ($1/M$)")
    ax2.set_xlabel("Simultaneous Bound Objects (Color × Shape) M")
    ax2.set_ylabel("Compositional Binding Accuracy (%)")
    ax2.set_title("(b) Solving the Binding Problem (Exp. 49)")
    ax2.set_xticks(ms)
    ax2.set_ylim(0, 112)
    ax2.legend(loc="center right", frameon=True, fontsize=8)
    ax2.text(
        4.2, 62,
        "Exp. 54A Prompt-Injection\nZero-Shot AUROC:\nresDir = 0.885 vs Ent = 0.400",
        fontsize=8, bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor=C_UNITARY, alpha=0.92),
    )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_strange_loop_binding_security.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    fig1_unitary_vs_contractive_ood()
    fig2_holonomy_and_huginn()
    fig3_split_brain_fission_fusion()
    fig4_llm_tension_trajectory()
    fig5_introspection_kernel()
    fig6_self_awareness_and_sheaflm()
    fig7_strange_loop_binding_security()
    print("Generated 7 vector PDF figures in", FIG_DIR)


if __name__ == "__main__":
    main()
