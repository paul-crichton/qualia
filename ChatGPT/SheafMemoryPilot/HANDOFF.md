# RTX 4090 handoff

Read the [experiment plan](README.md) before running. This directory is self-contained. Use the existing authorized GPU environment. The host address and credentials belong outside Git. No GPU inference results are included here. The objective is to compare small models using external memory with larger models reading the full transcript.

## First run

1. Record the Git revision, OS, Python, GPU, driver, available VRAM, and package versions. Check for active jobs and leave them alone. Confirm the installed model paths and quantization from local configuration. Use one model per process. The program loads local weights and does not quantize a full-precision checkpoint for you.
2. From this directory run the following in the existing CUDA environment. The example uses a Linux or WSL shell. Choose a fresh output directory outside the checkout and set MODEL_DIR to an installed 4-bit Qwen2.5 Instruct checkpoint, starting with 3B if available.

```bash
set -eu
nvidia-smi
python -c "import torch, transformers, numpy, accelerate; print(torch.__version__, torch.version.cuda, transformers.__version__, numpy.__version__, accelerate.__version__); print(torch.cuda.get_device_name(0))"
OUT=$(mktemp -d "$HOME/sheaf-pilot.XXXXXXXX")
echo "$OUT"
python check.py > "$OUT/cpu.json"
python pilot.py > "$OUT/dry.jsonl"
python -c "import json,sys; rows=[json.loads(x) for x in open(sys.argv[1])]; assert len(rows)==36 and all(r['dry_run'] for r in rows)" "$OUT/dry.jsonl"
: "${MODEL_DIR:?Set MODEL_DIR to a local checkpoint directory}"
python -u pilot.py --model-dir "$MODEL_DIR" --trials 1 --lengths 128 > "$OUT/smoke.jsonl"
cat "$OUT/smoke.jsonl"
```

3. Inspect all six rows. Check format errors, actual tokens, peak memory, and whether generation completed. Short prompts may be identical across several arms. A dry run only exercises prompt construction. If the smoke test passes, run the paired pilot below, then repeat in fresh directories for 7B and 14B with matched quantization. Record absent models and loading failures explicitly.

```bash
python -u pilot.py --model-dir "$MODEL_DIR" --trials 2 --lengths 128 1024 8192 > "$OUT/pilot.jsonl"
```

4. Return the raw logs, checkpoint IDs, environment details and a table by model, mode and length with correct/completed, over-budget, OOM, peak allocated and reserved MiB, and latency. The 8,192 events can exceed 32K tokens. Compare paired rows at the same seed and length. Do not pool nested prefixes as independent trials. Keep private paths and host identifiers out of published logs.

## What to build after the smoke test

The current oracle supplies correct operations, and the readout gives the model an orientation matrix. A symbolic updater produces the identical prompt by construction. This tests decoding and context cost. To test learned memory, add a predicted router, a learned operator bank, matched symbolic and no-memory controls, a truly sliding 8K baseline, and a separate recall task. Count all preprocessing and routing costs. Use both randomly mixed moves and long runs of repeated or cancelling moves.

## Why sequence pattern matters

- [Experiment 69](../../experiments/wave14_simple_groups/results/exp69_a5_a6_s6_8192.json) reports 160/160 correct final states at 8,192 for the 360 even permutations of six objects and 0/160 for the full 720-state task. The models and move sets differ. Repeat the full task across seeds and compare training coverage before drawing conclusions.
- [Experiment 70](../../experiments/wave15_barrington_ablation/results/exp70_barrington_and_ablation.json) reports five polished five-object runs at 100% at 8,192. [Experiment 71](../../experiments/wave16_million_and_code_memory/results/exp71_72_wave16.json) tested two seeds at 1,048,576. Each got 32/32 random endpoints correct in both precisions using matched inputs. Both failed the repeated cycle and cancelling-loop tests at that length after passing at 65,536. Repeated rows share patterns. Treat these as stress cases, not independent random samples.
- These experiments concern a learned permutation tracker. This pilot uses a separate hand-coded 3D rotation task. Neither the permutation scores nor the CPU checks establish a language-model VRAM advantage.
