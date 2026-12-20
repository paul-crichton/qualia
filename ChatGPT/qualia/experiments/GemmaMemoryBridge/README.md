# Five-position memory and Gemma 4 E2B | Mac CPU

## What was connected

A small supervised model reads structured left and right moves and emits one digit. Gemma receives only that digit plus a shuffled position-to-letter key. The desired answer is a letter. The move tracker does not see the key. The language model does not see the history in this condition. This is an external text interface, with no change to Gemma's hidden states or weights.

The frozen Gemma readout was evaluated once for every possible state under each of five fixed, randomly selected keys. We joined the cached outputs to tracker predictions by exact prompt equality. With deterministic first-token decoding this lets us evaluate any of the trackers without pretending that repeated identical prompts are independent evidence. Of 55 distinct prompts, 25 test the digit interface, five omit the digit, and 25 use full 16-move histories. Keys and moves are synthetic. A five-entry lookup could perform the readout exactly.

## Methods

Each length has 25 random paths conditioned on balanced starts and endings overall, one per key and final state. Paths repeat across five training seeds. For each key each final state occurs once. Start and finish are related by design within key. The 125 predictions per length represent only 25 distinct paths. Each network trains on 600 minibatches of lengths one through four. Polishing adds supervision from the complete ten-transition table, aligning normalized state vectors using LBFGS, then returning to float32. Ordinary GRU and raw rotation do not receive this extra training. A correct exact tracker, a one-position offset, a missing value and an unchanged start are controls.

The additional reset test was designed after observing tracker scores. After a chunk, take the model's most likely digit and feed it back as the next starting position. Interval one precomputes the ten predictions of each trained model, then uses that table. Labels are used for evaluation only during this step. No new training objective or geometric polishing is applied.

The CPU adapter unpacks the MLX community 4-bit weights to PyTorch float32, with per-layer embeddings unpacked on demand. No Metal or RTX GPU inference. Checkpoint [Gemma 4 E2B IT](https://huggingface.co/mlx-community/gemma-4-e2b-it-4bit/tree/238767527555cb75a05732a84dff5d6ba0dd6809). Top token is the first unrestricted token and forced letter is the highest raw logit among A through E. Neither gives credit for later reasoning. CPU output has not been checked for numerical agreement with native MLX. Direct prompts include a rule explanation, so the comparison changes prompt format and work required. There is no full-history measurement at 8,192.

## Reproduce

Use the three checkpoint files in ~/Downloads, Python 3.11, PyTorch 2.9.0, Transformers 5.22.1, tokenizers 0.23.3 and safetensors 0.8.0. On the original Mac run source env.sh to use the existing runtime. Run in a copy since scripts overwrite local logs.

```sh
python3.11 readout.py
python3.11 train.py
python3.11 score.py
python3.11 reset.py
python3.11 reset_score.py
```

The original helper files cpu.py, gem.py and pilot.py supply classes, model loading and imports. The previous pilot is not run. Only text prompts and model outputs are saved here. See tasks.py for deterministic path reconstruction and reset.log for learned one-step tables.

## Findings and limits

Gemma translated all 25 clean state/key pairs on its first token. Changing the digit by one made every target wrong. With no position, forcing a letter produced chance accuracy (20%). Given the full 16-move history Gemma started all 25 replies with “The” and selected the right forced letter 5/25 times. We did not assess complete free-form answers.

At 8,192 moves the polished tracker scored 125/125, the GRU 46/125 and the raw rotation 0/125. Both unpolished models scored 125/125 with a reset interval of four. This is a practical alternative when the complete state is observable and discrete. The polished system can carry the state continuously without that intervention.

Run python3.11 exhaustive.py for the post hoc exhaustive check. Columns are seed, architecture, length, errors and cases. Each of ten trained instances got all 150 short transitions right across lengths one through four. These are training-domain checks. If a deterministic chunk predictor is correct for every start and every chunk of up to four moves, restarting from its decoded position gives the correct state after each chunk by induction. This applies to arbitrary lengths for that fixed transition function, assuming unchanged numerical decisions. It does not prove the continuous model never drifts.

Next test an order-sensitive, partially observed task. Use two independent registers, reveal only one at a time and compare carrying both states against resetting from the visible answer. Include a hand-coded exact baseline. This tests whether useful information survives when the output alone cannot reconstruct the state.
