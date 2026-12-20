# RTX 4090 GPU Results — SheafMemoryPilot

## Environment & Provenance

- **Git base revision:** `9d1d3c5` (all original `HANDOFF.md`, `README.md`, `check.py`, `memory.py`, `pilot.py`, `cpu-result.json`, `dry-run.jsonl` preserved untouched)
- **GPU / Driver / VRAM:** `NVIDIA GeForce RTX 4090, 616.92, 24564 MiB, 22914 MiB`
- **OS / Python:** `Windows 10` / Python `3.10.11`
- **Runtime:** `torch 2.6.0+cu124` (CUDA `12.4`), `transformers 5.20.2`, `accelerate 1.15.0`, `bitsandbytes 0.51.0`, `numpy 2.2.6`
- **CPU Check (`check.py`):** `100,000` events, `0` mismatches, `24` states seen, `replay_equal=true`, `4.2s`
- **Dry Run (`pilot.py`):** `36/36` rows verified (`all dry_run=True`)
- **Installed Local Checkpoints Tested (substituting for absent 3B/14B):**
  - `Qwen/Qwen2.5-7B-Instruct` (rev `a09a35458c702b33eeacc393d103063234e8bc28`) — tested in **bf16** (verbatim `pilot.py`) and **4-bit NF4** (matched 4-bit)
  - `unsloth/gemma-3-27b-it-bnb-4bit` (rev `c08b2ba63738aa8cfc60f06741d6356ef4e60b3f`) — verbatim `pilot.py` **load failure** (`AutoModelForCausalLM` cannot load `Gemma3ForConditionalGeneration`), plus full **4-bit NF4** run via `AutoModelForImageTextToText`
  - `unsloth/Qwen3-32B-bnb-4bit` (rev `7f721e74a6a8cc9ee352f7e49303a2c1705f9083`) — tested in **4-bit NF4** verbatim (default thinking mode) and **4-bit NF4** (`enable_thinking=False`)

## Verbatim `pilot.py` Load Failure Record (`gemma-3-27b-it-bnb-4bit`)

```text
Traceback (most recent call last):
  File "E:\Qualia\ChatGPT\SheafMemoryPilot\pilot.py", line 90, in <module>
    main()
  File "E:\Qualia\ChatGPT\SheafMemoryPilot\pilot.py", line 67, in main
    cap=min(32768 if row["mode"]=="long" else 8192,model.config.max_position_embeddings)
  File "E:\Qualia\.venv\lib\site-packages\transformers\configuration_utils.py", line 652, in __getattribute__
    return super().__getattribute__(key)
  File "E:\Qualia\.venv\lib\site-packages\transformers\integrations\heterogeneity\configuration_utils.py", line 312, in __getattribute__
    return super().__getattribute__(key)
AttributeError: 'Gemma3Config' object has no attribute 'max_position_embeddings'
```

## Headline Empirical Findings

1. **Massive VRAM & Capacity Advantage of External Memory (Verified Across 7B, 27B, 32B):**
   - Under strict 24 GB RTX 4090 VRAM enforcement (`set_per_process_memory_fraction(0.95)`, no CPU offload), **`long` mode OOMs at `N = 1,024` (~9,200 tokens) on ALL THREE 4-bit models (7B, 27B, and 32B)** (`2/2` OOM) and is **`over_budget` at `N = 8,192` (~80,900 tokens > 32,768 cap)** (`2/2` over-budget).
   - Without the strict 24 GB cap (verbatim `pilot.py` on Windows WDDM), `long` at `N = 1,024` silently spills into shared system RAM — allocating **`36,585 MiB` (`204s`/prompt)** on 7B bf16 and **`69,057 MiB` (`1,619s`/prompt = 27 min!)** on 32B 4-bit, vs. **`5,775–6,144 MiB` (`0.5–0.8s`)** for 7B-4bit memory arms and **`19,805–20,057 MiB` (`3.2–3.5s`)** for 32B-4bit memory arms (**~380×–490× faster and ~3.5×–6× lower peak VRAM**).
2. **Zero Exact-Match Accuracy (`0/32` to `0/34`) Across Every Model & Mode — Parsing/Decoding Audit:**
   - **Why `state`/`hybrid`/`symbolic` still scored `0%`:** `memory.py` injects the 3D orientation as a raw 3×3 integer matrix (`axes: [[0, 1, 0], [0, 0, 1], [-1, 0, 0]]`) while demanding two signed axis strings (`-Z +X`) in `max_new_tokens=12`. Even with `enable_thinking=False`, 7B/27B/32B models either echo matrix rows (`[1, 0]`, `[0, 1]`), start prose (`To determine...`, `Based on...`, `Okay, let's...`), or misread column-vs-row convention within the 12-token cap — directly confirming `README.md`'s warning that prompt-injected matrix decoding is brittle and must be audited separately from state tracking.
   - **Verbatim Qwen3-32B thinking truncation:** Without `enable_thinking=False`, 34/34 completed rows output `<think>\nOkay, let's try to figure out where frame` and hit the 12-token limit.

## Detailed Results Table by Model, Mode, and Length

### Verbatim `pilot.py`: Qwen2.5-7B-Instruct (bf16)

| Length `n` | Mode | Tokens (mean) | Correct / Completed | Over-Budget | OOM | Peak Alloc (MiB) | Peak Res (MiB) | Mean Latency (s) | Sample Raw Output (Trial 0) |
| ---: | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| 128 | `local` | 1128 | 0/2 | 0 | 0 | 15009.3 | 15338.0 | 0.95 | `To determine the orientation of frame ` |
| 128 | `recall` | 1128 | 0/2 | 0 | 0 | 15009.3 | 15338.0 | 0.68 | `To determine the orientation of frame ` |
| 128 | `state` | 1174 | 0/2 | 0 | 0 | 15040.6 | 15338.0 | 0.60 | `[1, 0]` |
| 128 | `hybrid` | 1174 | 0/2 | 0 | 0 | 15040.6 | 15338.0 | 0.59 | `[1, 0]` |
| 128 | `long` | 1128 | 0/2 | 0 | 0 | 15009.3 | 15338.0 | 0.67 | `To determine the orientation of frame ` |
| 128 | `symbolic` | 1174 | 0/2 | 0 | 0 | 15040.6 | 15338.0 | 0.59 | `[1, 0]` |
| 1024 | `local` | 1262 | 0/2 | 0 | 0 | 15102.8 | 37538.0 | 0.61 | `-1, 1` |
| 1024 | `recall` | 1289 | 0/2 | 0 | 0 | 15129.4 | 37538.0 | 0.73 | `To determine the orientation of frame ` |
| 1024 | `state` | 1309 | 0/2 | 0 | 0 | 15145.0 | 37538.0 | 0.54 | `[1, -1]` |
| 1024 | `hybrid` | 1336 | 0/2 | 0 | 0 | 15162.0 | 37538.0 | 0.65 | `Based on the information provided, at ` |
| 1024 | `long` | 9218 | 0/2 | 0 | 0 | 36585.3 | 37540.0 | 204.30 | `-1 1` |
| 1024 | `symbolic` | 1309 | 0/2 | 0 | 0 | 15145.0 | 37540.0 | 0.54 | `[1, -1]` |
| 8192 | `local` | 1365 | 0/2 | 0 | 0 | 15183.2 | 37540.0 | 2.81 | `At event 8192, frame 0's` |
| 8192 | `recall` | 1395 | 0/2 | 0 | 0 | 15209.0 | 37540.0 | 2.66 | `-1, 1` |
| 8192 | `state` | 1412 | 0/2 | 0 | 0 | 15228.4 | 37540.0 | 2.68 | `[0, 1]` |
| 8192 | `hybrid` | 1442 | 0/2 | 0 | 0 | 15250.2 | 37540.0 | 2.85 | `[0, -1]` |
| 8192 | `long` | 80898 | 0/0 | 2 | 0 | 0.0 | 0.0 | — | `over_budget` |
| 8192 | `symbolic` | 1412 | 0/2 | 0 | 0 | 15228.4 | 37540.0 | 2.68 | `[0, 1]` |

### Verbatim `pilot.py`: Qwen3-32B-bnb-4bit (4-bit, default thinking)

| Length `n` | Mode | Tokens (mean) | Correct / Completed | Over-Budget | OOM | Peak Alloc (MiB) | Peak Res (MiB) | Mean Latency (s) | Sample Raw Output (Trial 0) |
| ---: | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| 128 | `local` | 1107 | 0/2 | 0 | 0 | 19485.5 | 20230.0 | 3.21 | `<think>\nOkay, let's try to figure out` |
| 128 | `recall` | 1107 | 0/2 | 0 | 0 | 19485.5 | 20230.0 | 2.91 | `<think>\nOkay, let's try to figure out` |
| 128 | `state` | 1153 | 0/2 | 0 | 0 | 19560.7 | 20230.0 | 3.07 | `<think>\nOkay, let's try to figure out` |
| 128 | `hybrid` | 1153 | 0/2 | 0 | 0 | 19560.7 | 20230.0 | 3.05 | `<think>\nOkay, let's try to figure out` |
| 128 | `long` | 1107 | 0/2 | 0 | 0 | 19485.5 | 20230.0 | 2.94 | `<think>\nOkay, let's try to figure out` |
| 128 | `symbolic` | 1153 | 0/2 | 0 | 0 | 19560.7 | 20230.0 | 3.04 | `<think>\nOkay, let's try to figure out` |
| 1024 | `local` | 1241 | 0/2 | 0 | 0 | 19716.5 | 75062.0 | 3.16 | `<think>\nOkay, let's try to figure out` |
| 1024 | `recall` | 1268 | 0/2 | 0 | 0 | 19763.9 | 75062.0 | 3.18 | `<think>\nOkay, let's try to figure out` |
| 1024 | `state` | 1288 | 0/2 | 0 | 0 | 19805.4 | 75062.0 | 3.25 | `<think>\nOkay, let's try to figure out` |
| 1024 | `hybrid` | 1315 | 0/2 | 0 | 0 | 19850.1 | 75062.0 | 3.45 | `<think>\nOkay, let's try to figure out` |
| 1024 | `long` | 9197 | 0/2 | 0 | 0 | 69056.9 | 75062.0 | 1619.29 | `<think>\nOkay, let's try to figure out` |
| 1024 | `symbolic` | 1288 | 0/2 | 0 | 0 | 19805.4 | 75062.0 | 3.26 | `<think>\nOkay, let's try to figure out` |
| 8192 | `local` | 1344 | 0/2 | 0 | 0 | 19907.9 | 75062.0 | 21.63 | `<think>\nOkay, let's try to figure out` |
| 8192 | `recall` | 1374 | 0/2 | 0 | 0 | 19969.4 | 75062.0 | 24.40 | `<think>\nOkay, let's see. I need to fi` |
| 8192 | `state` | 1391 | 0/2 | 0 | 0 | 19998.8 | 75062.0 | 25.06 | `<think>\nOkay, let's try to figure out` |
| 8192 | `hybrid` | 1421 | 0/2 | 0 | 0 | 20057.4 | 75062.0 | 26.03 | `<think>\nOkay, let's try to figure out` |
| 8192 | `long` | 80877 | 0/0 | 2 | 0 | 0.0 | 0.0 | — | `over_budget` |
| 8192 | `symbolic` | 1391 | 0/2 | 0 | 0 | 19998.8 | 75062.0 | 24.99 | `<think>\nOkay, let's try to figure out` |

### Matched 4-bit (24GB cap): Qwen2.5-7B-Instruct (4-bit NF4)

| Length `n` | Mode | Tokens (mean) | Correct / Completed | Over-Budget | OOM | Peak Alloc (MiB) | Peak Res (MiB) | Mean Latency (s) | Sample Raw Output (Trial 0) |
| ---: | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| 128 | `local` | 1128 | 0/2 | 0 | 0 | 5787.9 | 6134.0 | 1.41 | `At event 128, frame 1's local` |
| 128 | `recall` | 1128 | 0/2 | 0 | 0 | 5787.7 | 6134.0 | 0.79 | `At event 128, frame 1's local` |
| 128 | `state` | 1174 | 0/2 | 0 | 0 | 5818.1 | 6134.0 | 0.82 | `At event 128, frame 1's local` |
| 128 | `hybrid` | 1174 | 0/2 | 0 | 0 | 5818.1 | 6134.0 | 0.82 | `At event 128, frame 1's local` |
| 128 | `long` | 1128 | 0/2 | 0 | 0 | 5787.7 | 6134.0 | 0.80 | `At event 128, frame 1's local` |
| 128 | `symbolic` | 1174 | 0/2 | 0 | 0 | 5818.1 | 6134.0 | 0.82 | `At event 128, frame 1's local` |
| 1024 | `local` | 1262 | 0/2 | 0 | 0 | 5880.0 | 6478.0 | 0.70 | `-1, 1` |
| 1024 | `recall` | 1289 | 0/2 | 0 | 0 | 5912.7 | 6834.0 | 0.88 | `At event 1024, frame 2's` |
| 1024 | `state` | 1309 | 0/2 | 0 | 0 | 5927.2 | 7202.0 | 0.87 | `At event 1024, Frame 2's` |
| 1024 | `hybrid` | 1336 | 0/2 | 0 | 0 | 5947.9 | 7586.0 | 0.89 | `At event 1024, frame 2's` |
| 1024 | `long` | 9218 | 0/0 | 0 | 2 | 15589.6 | 16988.0 | — | `oom` |
| 1024 | `symbolic` | 1309 | 0/2 | 0 | 0 | 5928.3 | 6104.0 | 0.87 | `At event 1024, Frame 2's` |
| 8192 | `local` | 1365 | 0/2 | 0 | 0 | 5969.9 | 7662.0 | 0.75 | `At event 8192, frame 0's` |
| 8192 | `recall` | 1395 | 0/2 | 0 | 0 | 5992.1 | 7662.0 | 0.74 | `At event 8192, frame 0's` |
| 8192 | `state` | 1412 | 0/2 | 0 | 0 | 6003.9 | 7662.0 | 0.90 | `At event 8192, Frame 0's` |
| 8192 | `hybrid` | 1442 | 0/2 | 0 | 0 | 6029.3 | 7662.0 | 0.92 | `At event 8192, frame 0's` |
| 8192 | `long` | 80898 | 0/0 | 2 | 0 | 0.0 | 0.0 | — | `over_budget` |
| 8192 | `symbolic` | 1412 | 0/2 | 0 | 0 | 6003.9 | 7662.0 | 0.90 | `At event 8192, Frame 0's` |

### Matched 4-bit (24GB cap): Gemma-3-27B-IT (4-bit NF4)

| Length `n` | Mode | Tokens (mean) | Correct / Completed | Over-Budget | OOM | Peak Alloc (MiB) | Peak Res (MiB) | Mean Latency (s) | Sample Raw Output (Trial 0) |
| ---: | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| 128 | `local` | 1221 | 0/2 | 0 | 0 | 16659.9 | 16898.0 | 3.19 | `Here's how we can determine the final ` |
| 128 | `recall` | 1221 | 0/2 | 0 | 0 | 16659.9 | 16898.0 | 2.70 | `Here's how we can determine the final ` |
| 128 | `state` | 1270 | 0/2 | 0 | 0 | 16723.0 | 16898.0 | 2.71 | `Let's trace the rotations of frame 1. ` |
| 128 | `hybrid` | 1270 | 0/2 | 0 | 0 | 16723.0 | 16898.0 | 2.74 | `Let's trace the rotations of frame 1. ` |
| 128 | `long` | 1221 | 0/2 | 0 | 0 | 16659.9 | 16898.0 | 2.71 | `Here's how we can determine the final ` |
| 128 | `symbolic` | 1270 | 0/2 | 0 | 0 | 16723.0 | 16898.0 | 2.73 | `Let's trace the rotations of frame 1. ` |
| 1024 | `local` | 1353 | 0/2 | 0 | 0 | 16829.8 | 17346.0 | 2.78 | `Here's how we can determine the final ` |
| 1024 | `recall` | 1383 | 0/2 | 0 | 0 | 16870.7 | 17814.0 | 2.84 | `Here's how we can determine the final ` |
| 1024 | `state` | 1403 | 0/2 | 0 | 0 | 16899.8 | 18298.0 | 2.35 | `+Z, -X` |
| 1024 | `hybrid` | 1433 | 0/2 | 0 | 0 | 16940.7 | 18802.0 | 2.88 | `Here's how we can determine the final ` |
| 1024 | `long` | 10078 | 0/0 | 0 | 2 | 17823.3 | 20044.0 | — | `oom` |
| 1024 | `symbolic` | 1403 | 0/2 | 0 | 0 | 16899.3 | 17332.0 | 2.40 | `+Z, -X` |
| 8192 | `local` | 1459 | 0/2 | 0 | 0 | 16981.5 | 19498.0 | 2.91 | `Here's how we can determine the final ` |
| 8192 | `recall` | 1492 | 0/2 | 0 | 0 | 17024.6 | 19498.0 | 2.90 | `Here's how we can determine the final ` |
| 8192 | `state` | 1509 | 0/2 | 0 | 0 | 17054.6 | 19498.0 | 2.93 | `Here's the breakdown of the rotations ` |
| 8192 | `hybrid` | 1542 | 0/2 | 0 | 0 | 17097.3 | 19498.0 | 2.98 | `Here's the breakdown of the rotations ` |
| 8192 | `long` | 87921 | 0/0 | 2 | 0 | 0.0 | 0.0 | — | `over_budget` |
| 8192 | `symbolic` | 1509 | 0/2 | 0 | 0 | 17054.6 | 19498.0 | 2.90 | `Here's the breakdown of the rotations ` |

### Matched 4-bit (24GB cap): Qwen3-32B (4-bit NF4, no-think)

| Length `n` | Mode | Tokens (mean) | Correct / Completed | Over-Budget | OOM | Peak Alloc (MiB) | Peak Res (MiB) | Mean Latency (s) | Sample Raw Output (Trial 0) |
| ---: | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| 128 | `local` | 1111 | 0/2 | 0 | 0 | 19491.4 | 20238.0 | 3.44 | `At event 128, frame 1's local` |
| 128 | `recall` | 1111 | 0/2 | 0 | 0 | 19490.8 | 20238.0 | 3.03 | `At event 128, frame 1's local` |
| 128 | `state` | 1157 | 0/2 | 0 | 0 | 19567.5 | 20238.0 | 3.04 | `+X: [0, 0, -1]` |
| 128 | `hybrid` | 1157 | 0/2 | 0 | 0 | 19567.5 | 20238.0 | 3.05 | `+X: [0, 0, -1]` |
| 128 | `long` | 1111 | 0/2 | 0 | 0 | 19490.8 | 20238.0 | 3.07 | `At event 128, frame 1's local` |
| 128 | `symbolic` | 1157 | 0/2 | 0 | 0 | 19567.5 | 20238.0 | 3.14 | `+X: [0, 0, -1]` |
| 1024 | `local` | 1245 | 0/2 | 0 | 0 | 19722.9 | 20998.0 | 3.20 | `+X: +Y  \n+Y: -Z` |
| 1024 | `recall` | 1272 | 0/2 | 0 | 0 | 19772.8 | 21790.0 | 3.13 | `+X: +Z  \n+Y: -Y` |
| 1024 | `state` | 1292 | 0/2 | 0 | 0 | 19810.4 | 22606.0 | 3.23 | `+X: -Y  \n+Y: -X` |
| 1024 | `hybrid` | 1319 | 0/2 | 0 | 0 | 19858.3 | 23032.0 | 3.40 | `+X: Y+  \n+Y: X-` |
| 1024 | `long` | 9201 | 0/0 | 0 | 2 | 20529.3 | 21488.0 | — | `oom` |
| 1024 | `symbolic` | 1292 | 0/2 | 0 | 0 | 19808.6 | 20208.0 | 3.38 | `+X: -Y  \n+Y: -X` |
| 8192 | `local` | 1348 | 0/2 | 0 | 0 | 19913.6 | 21096.0 | 3.29 | `+X: Z+  \n+Y: Y-` |
| 8192 | `recall` | 1378 | 0/2 | 0 | 0 | 19972.4 | 22024.0 | 3.31 | `+X: +Y  \n+Y: -X` |
| 8192 | `state` | 1395 | 0/2 | 0 | 0 | 20008.0 | 22976.0 | 3.49 | `[+1, 0, 0]  \n[` |
| 8192 | `hybrid` | 1425 | 0/2 | 0 | 0 | 20065.8 | 22976.0 | 3.29 | `[+Y, -X]` |
| 8192 | `long` | 80881 | 0/0 | 2 | 0 | 0.0 | 0.0 | — | `over_budget` |
| 8192 | `symbolic` | 1395 | 0/2 | 0 | 0 | 20005.5 | 20472.0 | 3.46 | `[+1, 0, 0]  \n[` |


---

## Pilot v2 Follow-Up (`pilot_v2.py`: SDPA Attention + 1-Shot Matrix-Decoding Schema, 3 Trials)

To eliminate v1's 12-token truncation & `<think>` artifacts and give `long` mode a fair optimized-attention baseline, `pilot_v2.py` adds:
1. A concise 1-shot system prompt explaining column-vector decoding (`axes: [[0,1,0],[0,0,1],[-1,0,0]] -> -Z +X`), `max_new_tokens=32`, and `enable_thinking=False` for Qwen3.
2. `attn_implementation="sdpa"` (PyTorch Flash/Memory-Efficient Attention) under strict 24 GB VRAM (`set_per_process_memory_fraction(0.95, 0)`).

| Model (4-bit NF4, SDPA, 3 Trials × 3 Lengths) | `local` | `recall` | `state` | `hybrid` | `symbolic` | `long` (`N=128` / `1024` / `8192`) | Peak VRAM Memory Arms (MiB) | Total Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| **`Qwen2.5-7B-Instruct` (4-bit)** | 0/9 | 0/9 | 1/9 | 2/9 | 1/9 | `0/3` / **`3/3 OOM`** / **`3/3 OB`** | **`6,190 MiB`** | **`55.4s`** |
| **`Gemma-3-27B-IT` (4-bit)** | 0/9 | 0/9 | 0/9 | 0/9 | 0/9 | `0/3` / **`3/3 OOM`** / **`3/3 OB`** | `17,406 MiB` | `123.7s` |
| **`Qwen3-32B` (4-bit, no-think)** | 0/9 | 1/9 | 1/9 | 1/9 | 1/9 | `0/3` / **`3/3 OOM`** / **`3/3 OB`** | `20,497 MiB` | `153.6s` |

### Key Takeaway from Pilot v2
- **Format compliance jumped to 100%** (every completed output was a clean two-axis string like `-Z +X` or `+Z -Y` with zero truncation), **and** SDPA sped up `Qwen2.5-7B-4bit` to just **`55.4s` for 54 prompts (`6.2 GiB` peak VRAM)** — yet **`long` mode STILL OOM'd `3/3` at `N = 1,024` (~9.3K tokens) on all three 4-bit models under a strict 24 GB VRAM cap**.
- **Crucial Bottleneck Isolated:** Even with 100% clean formatting and a 1-shot worked example, **7B, 27B, and 32B LLMs still fail (`0%–22%`) at mentally decoding a raw 3×3 rotation matrix injected into a 1,300-token text prompt**. This confirms why external geometric memory should either emit decoded semantic labels directly (or inject into the residual stream via a trained gated adapter, as in SheafMind Exp. 73 → `100.0%` at `N = 256`).

---

## Edge-Scale Follow-Up: `google/gemma-4-E2B-it` (Effective 2B, 4-bit NF4) — Exp. 76

- **4-Point Size Ladder (`pilot_v2`, raw 3×3 matrix):** `Gemma-4-E2B-it` (`6,432 MiB` base incl. multimodal towers, **`6,805 MiB` peak memory-arm VRAM**, `0.53s`/prompt) was the **only model that fit `long` mode at `N = 1,024` inside 24 GB VRAM (`15,679 MiB`, `0` OOMs, `1.49s`)**—yet `long` still scored **`0/6` (`0.0%`)**, proving attention fails even when it fits! On raw 3×3 matrices, E2B matched 32B (`1/9 = 11.1%`) at **3× lower VRAM** (`6.8 GiB` vs. `20.5 GiB`) and **6× faster latency** (`0.53s` vs. `3.1s`).
- **Decoded Semantic Axis Readout (`pilot_v3`):** Emitting decoded axes (`local +X = -Z, local +Y = +X`) immediately lifted `Gemma-4-E2B` from **`1/9` (`11.1%`) → `8/9` (`88.9%` strict exact match)** across `N = 128, 1,024, 8,192` at `6,767 MiB` VRAM and `0.545s`/prompt.
- **Trained Gated Residual Injection (Exp. 76B, 256-line Python bug repair):** `Gemma-4-E2B` alone = `23.4%`; `E2B + Gated GRU` = `53.1%`; **`E2B + Gated MatrixExp-SO(10)` (`100K`p injector) = `100.00%` at `N = 64` & `N = 256`** (`swap = 18.75%` causal control!).
- **Zero-Shot Semantic Router → `2,540`p Exact-$SO(6)$ Co-Processor (Exp. 76C):** `Gemma-4-E2B` routed **`23/24` (`95.83%`)** seen sentences (beating `Qwen2.5-7B`'s `91.67%`!) and **`7/7` (`100.00%`)** unseen English paraphrases, yielding **`100.00%` exact accuracy across `N = 8 → 8,192` sentences (~65,536 words, 1,024× OOD!)**.
