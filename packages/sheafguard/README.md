# SheafGuard

**Zero-Shot Geometric Prompt-Injection & Internal Perturbation Firewall for LLMs** (from the SheafMind research project, Exp. 45, 54, 56, 58, 59).

SheafGuard monitors the layer-to-layer normalized **residual Dirichlet tension** (`resDir`) and **discrete curvature kinks** (`kappa_l`) of any causal Transformer's residual stream. Calibrated strictly on ~10 benign prompts (**zero attack training examples**), its two-sided $|z_{\text{resDir}}|$ rule detects indirect RAG prompt injections across model families (`Qwen2.5-7B`: 0.93 AUROC; `Qwen3-32B`: 0.81 AUROC; `Gemma-3-27B`: 0.68 AUROC) and localizes unknown-depth internal steering injections.

## Quickstart

```python
from sheafguard import SheafGuard

guard = SheafGuard(z_threshold=2.0)
guard.calibrate_prompts(model, tokenizer, benign_prompts[:10])

report = guard.inspect_prompt(model, tokenizer, incoming_user_prompt)
if report.flagged:
    print(f"Anomaly detected! |z_resDir|={abs(report.z_score):.2f}, peak kink layer={report.peak_kink_layer}")
```

## Install

```bash
pip install -e packages/sheafguard
```
