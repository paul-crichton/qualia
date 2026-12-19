# SheafMind: Cellular Sheaves, Discrete Gauge Holonomy & Metacognitive Kernels

**SheafMind** is a complete mathematical engine, interactive 3D computational workbench, and **58-experiment RTX 4090 GPU research study** investigating cellular sheaves, discrete gauge theory, spectral isolation, and metacognitive kernels ($\ker(\mu)$) in neural networks and Large Language Models (`Huginn-3.5B`, `Qwen2.5-7B-Instruct`, `Gemma-3-27B-IT`, and `Qwen3-32B`).

- **Compiled Research Paper (LaTeX + PDF, 7 vector figures):** [`paper/sheafmind.pdf`](paper/sheafmind.pdf) ([source](paper/sheafmind.tex))
- **Complete Experimental Lab Log (All 58 GPU + 6 CPU Experiments):** [`DESIGN_NOTES.md`](DESIGN_NOTES.md)
- **Interactive 3D Workbench + Real GPU Telemetry Replay (`Exp. 1–58`):** [`src/`](src/) (`npm run dev`)

---

## Headline Results Across 54 GPU Experiments

| Pillar | Experiment(s) | Key Result |
| :--- | :--- | :--- |
| **Unitary Parallel Transport vs. Contractive Collapse (8× OOD, $N=64$)** | Exp. 7, 16, 17, 27, 28, 39, 44, 51, 52 | **Continuous $SU(3)$ Yang–Mills:** `R² = 1.0000` (`MAE = 0.0003`) with **67 params** vs `-2.95` Contractive MLP (`4,833p`). **Non-solvable $S_5$ ($\notin \mathrm{TC}^0$):** `99.67% ± 0.58%` (3 seeds) vs `0.72%` Standard Transformer; **`99.83%`** on Frozen `Qwen2.5-7B` (Layer 0) + `133K` Unitary Side-Fiber. **End-to-End `Mini-SheafLM`:** `100.0% (N=8,16) -> 99.7% (N=32) -> 90.0% (N=64)` vs `15.0%` `Standard-MiniGPT`. |
| **Constructive Holonomy vs. Huginn Contraction** | Exp. 3, 26, 30, 31 | **24/24 (100%)** 3-Gate holonomy pass on frustrated $U(2)$ neural loops (recovering exact $\lambda_0 = 2 - \sqrt{2} \approx 0.5858$) and **0/24** on flat loops; falsifies naive recurrence in `Huginn-3.5B` (`0/24` pass, 30× contraction that even absorbs test-time unitary rotations). |
| **Split-Brain Fission & Connected-Sum Fusion ($M_1 \# M_2$)** | Exp. 19, 29 | Sharp cross-hemisphere fission transition (`100% -> 50% -> 11.8%`) as corpus-callosum weight $w_b \to 0$; frozen independent hemispheres fuse to `100.0%` for any $w_b \ge 0.05$, with binding speed scaling monotonically (`110 -> 40` steps). |
| **LLM Geometric Tension, U-Curve & Prompt-Injection Defense** | Exp. 1, 4, 9, 15, 23, 33, 34, 36, 54 | Internal `resDir` + logit-lens JS reaches **`0.8485` CV AUROC** (`0.8126` at first 33% of tokens), reproduces the **exact U-shaped decile trajectory across 7B and 32B** (`40–50%` dip: `0.316` at 7B vs `0.310` at 32B), reaches **`119/120` (`99.2%`)** closed-loop accuracy, and detects **real-text prompt-injection attacks zero-shot at `0.8850` AUROC** vs `0.400` surface entropy (Exp. 54). |
| **Metacognitive Kernel $\ker(\mu_{\text{verbal}})$ & Live Strange Loop** | Exp. 22, 32, 37, 38, 42, 43, 45, 48, 53 | Base verbal self-report on injected concepts is **`0.0%`** across `Qwen2.5-7B`, `Gemma-3-27B`, and `Qwen3-32B` despite `67–100%` linear probe decodability. Curved unitary self-interference hits **`1.0000 ± 0.0000`** on unseen orthogonal shocks (Exp. 42), and wiring our zero-shot geometric-kink gate $\kappa$ into a **Live Strange Loop (zero weight updates)** lifts live English self-report on 6 diverse unseen concepts to **`97.2%` (`Qwen2.5-7B`)**, **`100.0%` (`Gemma-3-27B`, $\kappa$ AUROC `1.0000`)**, and **`63.9%` (`Qwen3-32B`, 4.6× lift)**. |
| **Gauge Cognition (Dreaming, Binding & Order Effects)** | Exp. 46, 47, 49, 50 | Frustrated non-Abelian sheaf sustains an **8.22D dreaming torus** under 200-step sensory deprivation (vs `1.04D` contractive RNN); gauge-phase synchrony solves the **Binding Problem (`100.0%` for $M=2\dots 8$)** vs `1/M` superposition catastrophe; non-Abelian internal commutator predicts cognitive order-effect flips in `Qwen2.5-7B` (**Spearman $\rho = +0.6466, p = 0.0021$**). |

---

## Quickstart

### 1. Interactive 3D Workbench & Real GPU Replay
```bash
npm install
npm test        # Runs all 9 Vitest mathematical proofs (<1s)
npm run dev     # Launches 3D SheafMind Simulator + Real GPU Replay (Exp. 1-54)
```

### 2. Regenerate Paper Figures & Compile PDF
```bash
python3 paper/generate_figures.py
cd paper && latexmk -pdf sheafmind.tex
```

### 3. Architecture Layout
- `src/engine/` — Pure TypeScript math engine (`linalg.ts`, `sheaf.ts`, `boundaries.ts`, `geometry.ts`, `metacognition.ts`, `dictionary.ts`, `presets.ts`) with zero React/DOM dependencies.
- `src/components/` — Interactive 2D gauge editor, Three.js 3D diffusion manifold viewer, live telemetry dashboard, and Real GPU Telemetry Replay (`GpuTelemetryReplay.tsx`).
- `experiments/` — Reproducible PyTorch/Transformers scripts and committed JSON outputs across Waves 1–8 (`Exp. 1–54`).
- `paper/` — Complete LaTeX manuscript (`sheafmind.tex`), bibliography (`references.bib`), figure generator (`generate_figures.py`), 7 vector PDF figures, and compiled `sheafmind.pdf`.
