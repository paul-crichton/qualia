# N1t results: the impossible triangle doesn't detect a viewpoint the way N1 assumed

2026-12-22, Mac, 432 tiny networks. Predictions: `research/protocols/N1t_toy_triangle.md`, committed before the run (97dbe2a).

## In plain words
N1 planned to teach E2B three links that can't all be true, and to call it "one viewpoint" if it bent all three to fit. **Nearly every tiny network does that at first, and nearly every one then stops.** Bending early is how these networks learn, not a sign of a mind with one viewpoint. Under the draft's rule, plenty of toy networks would have passed.

## Results
Bend: 1 = one viewpoint, 0 = links learned separately. Means of 6 seeds.

| Network | Start | Size k | Bend at N1's checkpoint | Bend at the end |
|---|---|---|---|---|
| Linear | small | 2 | 1.01 | **0.78** |
| Linear | small | 4 | 0.92 | 0.00 |
| Linear | small | 64 | 0.93 | 0.00 |
| Linear | large | 4 | 0.64 | 0.00 |
| Linear | large | 64 | 0.24 | 0.00 |
| One hidden layer | small | 2 | 1.07 | 0.00 |
| One hidden layer | small | 4 | 1.03 | 0.00 |
| One hidden layer | small | 64 | 0.40 | 0.00 |
| One hidden layer | large | 4 | 0.87 | 0.00 |
| One hidden layer | large | 64 | −0.04 | 0.00 |

- **Only the linear network with k = 2 stays bent,** and it has no room for anything else. That is a shortage, not a viewpoint.
- **The loop closes in every network:** all 144 LINKED runs (24 settings × 6 seeds), from either start, with C→A accuracy averaging 0.98–1.00 and 0° left over.
- **How long the bend lasts** varies widely: from not at all to 37 times the time needed to learn a consistent triangle.

## Predictions
| | Prediction | Result |
|---|---|---|
| 1 | k = 2 bends 0.9–1.1 throughout (95%) | **Wrong.** Linear ends at 0.78; with a hidden layer it ends at 0.00 |
| 2 | k ≥ 4 ends below 0.25 (85%) | Right, 0.00 everywhere |
| 3a | k ≥ 4, small start: above 0.5 at the checkpoint, then falls (75%) | Right in 7 of 8 settings (0.40 in the eighth) |
| 3b | Bend lower from a large start (75%) | Right in 8 of 8 |
| 4a | Loop closes from a small start (80%) | Right |
| 4b | Closes less well from a large start (70%) | **Wrong.** It always closes |

**Where my mathematics was incomplete.** It covered linear maps. With a hidden layer, two dimensions are enough for a perfect answer to the "impossible" triangle (checked with a separate calculation: 1.00 on all three links). The map can be warped so that the direction it points *from* differs from the direction it is matched *by*. So these networks never had to have one viewpoint, even at the smallest size.

## What this means for N1
1. **An early bend is worthless as evidence.** The checkpoint rule goes.
2. **Only a bend that lasts counts,** in a model shown to have room for three separate links.
3. **A closed loop is not evidence of a viewpoint.** Here it comes free with giving each sense one internal map. *(Later the same day: a general network without such maps does not close it, see `N1w_toy_who_moved.md`.)* It can still fail in E2B, which could treat each pair separately, and a failure would be informative.
4. More weight falls on "who moved?", which has not been tested on toy networks. That should happen before locking.

## Limits
The toys have one map per sense and no way to treat a pair of senses specially. A language model can. The toys show what a pass *can't* prove; they don't predict what E2B will do.
