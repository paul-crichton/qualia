# Gemma 4 E2B on the Mac CPU, 20 December 2026

## Scope

This is a text inference pilot on a five-position circle. It contains 48 tasks, each with three conditions. Full gives all moves. Exact computes the state before the final two moves in Python. Wrong offsets that state by one modulo five. Wrong tests sensitivity to a changed prompt. A reader cannot infer the missing true state. Each answer is scored against both the original target and the target implied by the visible text. The exact condition is an external calculator. No learned memory is attached to Gemma.

The original plan called for MLX generation with up to eight tokens. Metal was unavailable here. The CPU fallback uses the text stack of the same quantized checkpoint, unpacks affine 4-bit groups of 64 to float32, looks up per-layer embeddings on demand, and selects greedy tokens over the entire vocabulary. The initial check scores the first token only. A separate pass generates up to eight tokens, stopping on end of turn or EOS. Each first token must agree between passes. The main score requires the stripped response to match the digit exactly. Greedy selection uses raw logits since the final soft cap is monotone. This implementation has not been cross-checked for numerical parity with MLX. A copy control passed for all five digits using the standard user and model turn markers. An initial test with an extra channel marker failed and was excluded before any task scoring.

## Reproduction

Use Python 3.11, torch 2.9.0, transformers 5.22.1, tokenizers 0.23.3 and safetensors 0.8.0. The existing Mac runtime was available via source env.sh on this particular machine. Otherwise use a Python environment with these dependencies. Place the three files from [the MLX repository](https://huggingface.co/mlx-community/gemma-4-e2b-it-4bit/tree/238767527555cb75a05732a84dff5d6ba0dd6809) in ~/Downloads. Run in a fresh directory to avoid overwriting logs.

```sh
python3.11 run_cpu.py
python3.11 report.py
python3.11 balanced.py
python3.11 bias.py
python3.11 greedy.py
python3.11 evaluate.py
```

Weights and tokenizer were checked by SHA-256. The config hash is recorded for reproducibility.

- model.safetensors 038e39a37a7667373d2c3991375446b10c96ae1d717a68674870343db376b76e
- tokenizer.json cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f
- config.json 6397cb6eca41b911d1dcab74e17941351057bd759284052a2331918ff6f9246c

## Reading the results

Identical prompts share predictions. The 144 rows reuse 60 unique prompts and should not be treated as independent trials. In the initial first-token report each four-entry list gives count, correct for the original goal, correct for the visible goal, and answer histogram. The post hoc first-token balanced check reuses all 20 possible two-move inputs once each. Gemma copied the starting position 18 times. It answered all ten cancelling pairs correctly and just one of ten pairs that required a change. Simply echoing the start would score 10/20. A follow-up should establish successful one-step transitions and use balanced states before interpreting a memory effect.

## Separate trained controls

Run cpu.py, polish.py and summarize.py in that order to regenerate the small models. They read parsed symbols, bypassing language. Five training seeds use lengths one through four. The 27-parameter rotation model gets additional supervision during polishing from all ten one-step transitions. Its 100% performance through 1,024 tested moves survives casting back to float32. Double precision alone leaves the unpolished model at 20% on 1,024 mixed moves. The 1,125-parameter GRU scored 34.69% on that set without extra polishing. These are different training objectives. Results do not establish general reasoning, consciousness, or a reduction in LLM memory usage. In polish_trials.jsonl the same class name appears for three passes per seed, in order DoubleOnly, Polished, PolishedFloat, 144 rows each.

## Eight-token outcome

Across 48 tasks, full prompts yielded three correct digits, 13 wrong digits and 32 unfinished explanations. The latter cover every 16- and 64-move full prompt. With exact checkpoints, 17 answers matched the target and 45 repeated the checkpoint. Echoing it blindly would score 15/48. With offset checkpoints, four answers matched the hidden original goal and 18 matched the visible task. For the balanced 20-prompt analysis only the visible goal is meaningful. No advantage of learned memory follows from this pilot. Next compare constrained digit scoring with a longer generation budget and test one-step moves before increasing length.
