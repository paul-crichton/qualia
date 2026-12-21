# Protocol M1i-r: Replication of M1i (contrastive interventional training) with fresh seeds and fresh test noise

**Status:** LOCKED 2026-12-21, before any M1i-r data. **Hardware:** RTX 4090.
**Identical to `protocols/M1i_contrastive_training.md`** (design, training mix, test conditions, rules I1–I3 and their thresholds, validity check, collapse rule, statistics), except for:
- **LoRA seeds 3, 4, 5** (M1i used 0, 1, 2), which also changes the training data order and training noise draws;
- **test noise seeds** offset to 7,500,000 + 10,000·k + item (M1i: 500,000 + …), giving fresh noise draws for every test condition.

Script: `programmes/M_metacog/m1ir_contrastive_replication.py`.

**Why:** M1i's primary rule I1 passed narrowly (upper bound 0.491 against 0.5). A replication with independent seeds and draws is needed before relying on it.
**Replicates** if I1, I2 and I3 all pass again.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
