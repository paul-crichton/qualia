# Can confidence guide memory resets under a fixed budget?

The earlier [HiddenMemoryPilot](../HiddenMemoryPilot/) matched the number of resets after seeing how many the confidence controller had used. Here the budget is known before a sequence starts. The task is to name the final position after 8,192 steps. Resetting means restarting the GRU from the digit it currently predicts. It receives no corrective label. A reset can lock in an error.

## Initial test

Accuracy on 100 paths per task, shared across ten separately trained GRUs (seeds 10–19). Percentages average the ten seed scores. These are repeated measurements on the same paths within a task. The reflection task uses separately trained weights and tests transfer of the policy design only.

| Policy | Circle | Rotation and reflection |
|---|---:|---:|
| No intervention | 44.6% | 27.7% |
| 511 evenly spaced resets | 49.4% | 56.6% |
| 511 random resets | 46.4% | 38.7% |
| 511 triggered by a specific digit | 45.2% | 30.2% |
| 511 triggered by hidden-state distance | 44.4% | 34.7% |
| 511 triggered by confidence | 54.3% | 62.7% |
| One confidence reset per eligible window | 56.1% | 69.0% |
| Unrestricted confidence resets | 76.7% | 100% |

All fixed policies spend exactly 511 resets. With a global budget, use the trigger until exhausted and force resets if remaining opportunities equal remaining credits. Even spacing resets at steps 16, 32, through 8,176. The exploratory window rule, added after inspecting early global-budget results, allows one reset in each of the first 511 blocks of 16 steps, at the first trigger or the block's last step. No policy resets in the final block under this window rule. With unlimited resets, mean usage was 490.635 on the circle and 570.734 on the reflection task. An average below 511 can still hide individual paths that need more. No timing or energy advantage was measured.

## Controls and scope

- The circle uses plus or minus one modulo five. The other task uses plus one or negation modulo five. Reversing the commands changed 0 and 36 of the respective 100 answers. An independent five-state transition table reproduced every target. That table alone solves these tasks exactly.
- Each task uses a 16-unit GRU trained on lengths 1–4. Each initial model correctly decoded all 150 calibration cases. The confidence trigger is a maximum softmax probability below the minimum on these cases. The digit trigger uses the predicted digit on the lowest-confidence case. The distance trigger uses squared distance from the predicted class's centroid above the largest short-case distance. These are specific baselines, not exhaustive alternatives.
- This is externally programmed regulation on a finite-state problem. Gemma and the 4090 were not used. No measurement here establishes awareness or a general memory advantage.

## Fresh-seed check of the window rule

After choosing the window rule, we changed both the 100 paths per task and the model seeds (20–29). Every method below spends exactly 511 resets. The even schedule waits until each window's deadline. Results come from [the paired predictions](confirmation.csv) and [seed scores](confirmation.txt).

| Task | Even | Digit | Distance | Confidence | Confidence wins / ties / losses vs even |
|---|---:|---:|---:|---:|---:|
| Circle | 35.1% | 35.0% | 34.9% | 34.7% | 2 / 2 / 6 |
| Rotation and reflection | 67.0% | 60.5% | 72.8% | 82.0% | 6 / 4 / 0 |

**The benefit replicated on the order-sensitive task only.** The circle difference of −0.4 percentage points gives little reason to prefer this trigger there. On the reflection task the confidence rule gained 15 points over even spacing and 9.2 over distance. The four ties with even spacing were all at 100%. The small number of seeds and shared paths limit generalization. The tasks differ in more than order sensitivity, so this comparison cannot isolate the cause. Test an intermediate range of budgets and additional tasks before choosing a deployment policy.

## Reproduction

Run in a fresh copy on CPU with Python 3.11 and PyTorch 2.9.0. No downloaded model weights are needed. Scripts overwrite their own result files.

```sh
python3.11 budget.py
python3.11 paced.py
python3.11 analyze.py
python3.11 oracle.py
python3.11 confirm.py
python3.11 check.py
```

[Initial summary](summary.csv) combines [global policies](runs.csv) and [window policies](paced.csv). The raw trial files identify paths by task, training seed and path number, with commands reproducible from the fixed generators. The summary stores seed accuracies in seed order. The confirmation check verifies goals independently, equal reset counts and coverage. The exact control uses [these initial checks](oracle.txt).
