# SheafCoProc (`sheaf-coproc`)

**Exact-$SO(d)$ Geometric State & 3D Spatial Co-Processor for LLMs** (from the SheafMind research project, Exp. 64–70).

Provides norm-preserving Lie-group parallel-transport fibers (`MatrixExpSOFiber`, `CayleySOFiber`), a streaming $O(1)$-memory `SheafCoProcessor` capable of **1,024× OOD (`N = 8,192`)** exact non-Abelian composition, a zero-OOD-data **Holonomy Grokking certificate** (`measure_rms_spread`), and a zero-dependency `OpenAICompatibleRouter` that connects directly to **LM Studio (`http://localhost:1234/v1`)**, Ollama, vLLM, or OpenAI.

## Quickstart

```python
from sheaf_coproc import SheafCoProcessor, OpenAICompatibleRouter

# 1. Instant exact 3D SO(3) rigid-body orientation co-processor
coproc = SheafCoProcessor.exact_so3_cube()
coproc.step_label("PITCH_UP")
coproc.step_label("ROLL_RIGHT")
coproc.step_label("YAW_CW")
print("Current 3D orientation:", coproc.current_state_name())

# 2. Connect to local LM Studio (e.g. Qwen-35B) to track plain-English 3D navigation!
router = OpenAICompatibleRouter(
    base_url="http://localhost:1234/v1",
    model="qwen",
    labels=coproc.op_names,
)
op = router.classify("Pull the nose upward ninety degrees.")
coproc.step_label(op)
```

## Install

```bash
pip install -e packages/sheaf_coproc
```
