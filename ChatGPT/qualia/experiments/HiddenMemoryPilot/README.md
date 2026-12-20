# Two-register tracking and error monitoring on the Mac CPU

## What was tested

Each tick may swap two five-position registers before moving each one independently left or right. Order matters. The router follows the swaps explicitly and applies two copies of one trained update rule with shared weights. A separate simulator applies swaps and moves directly to check the targets. The router is supplied, not learned. Both starting positions and all commands are available to the tracker. Only register A is designated visible during the run. Neither register receives ground-truth feedback. At a probe the experimenter scores A, B and the pair before resetting.

We tested 20 independent command streams at all 25 starting pairs with five training seeds. The same streams are used at all lengths and across seeds and policies. Thus 2,500 outcomes at a length do not represent 2,500 independent random histories. Because swaps only move tracks, five starting values for each track suffice to reconstruct all 25 starting pairs. For each tested prefix we verified the reconstruction using the independent simulator. A simultaneous swap and move in the wrong order is a negative control.

## Results at 8,192 ticks

| Update policy | Pair accuracy |
|---|---:|
| Continuous polished rotation | 100% |
| Continuous ordinary rotation | 0% |
| Continuous GRU | 23.2% |
| Refresh both every four ticks, any of the three models | 100% |
| Refresh A and erase B every four ticks, any model | 4% |

Each refresh restarts from a predicted digit. Refreshing A while preserving B internally also gave the polished model 100%. With repeated erasure, swaps eventually spread the loss to A. If A is known perfectly at the final query and B is guessed from A, pair accuracy is 20%. When both are lost the uniform baseline is 4%. GRU continuous accuracy ranged from 4% to 100% across seeds. The rotation has 27 shared parameters, versus 1,125 for the GRU. Polishing adds explicit supervision from all ten one-step transitions. The compact exact alternative is to store two digits and use modular arithmetic.

The Gemma readout reuses the earlier 25 deterministic state-to-letter predictions in responses.jsonl. No new LLM inference was needed. All 25 predictions were correct and each key is one-to-one, so letter accuracy equals B accuracy. Gemma never tracked the moves or observed the latent state. Gemma weights were unchanged. The result concerns external memory.

## Monitoring natural errors

The next two tests isolate one GRU track because the router only permutes the tracks. For each of five trained instances, monitor.py follows 200 fresh random paths at five prefix lengths. It asks whether an error is detectable before the answer is reported. Risk is one minus the maximum softmax probability, either at the end or at its worst point. A third monitor counts disagreements with the same network's cached one-step transition from its previous decoded state. This last check already contains a full transition table. No missed errors are expected when that table is exact. A later correction can cause a false alarm.

At 64 moves the mean within-seed AUROC was 0.549 for final risk, 0.887 for worst risk and 0.932 for disagreement count. At 8,192 these were 0.538, 0.489 and 0.492. Four seeds had errors and correct cases. The fifth made no errors and has undefined AUROC. All 800 paths from the other four seeds raised a disagreement alarm by 8,192 moves. Detecting an earlier mistake does not establish that the final answer is wrong.

## Does acting on uncertainty help?

For each trained GRU, set the confidence threshold to its lowest maximum softmax probability on any of the 150 one-to-four-move inputs. At inference, if confidence falls strictly below the threshold, read the predicted digit and restart from its embedding. The answer is never supplied. Resetting an incorrect digit can preserve a mistake. This test uses fresh paths after inspecting the monitoring results. Calibration does not use the long-path labels.

The controls are no reset and exactly the same count of resets per path spaced as evenly as possible. The replication also reflects each reset time i to 8192 minus i, preserving the interval lengths in reverse order. Matched schedules use hindsight and are experimental controls. The adaptive rule runs online. The comparison matches number of resets only. It does not match runtime or establish a speed benefit. Each set contains five independently trained GRUs on a common set of 100 fresh sequences, each 8,192 moves long. Paths and seeds both change between sets. These tests concern a fully observable finite-state task. A hand-coded counter can solve it exactly. This is functional monitoring by an external controller. There is no test of subjective experience.

## Reproduction

Run in a copy. Scripts overwrite local result files. Use Python 3.11, torch 2.9.0 and NumPy 2.1.3. On the original Mac the installed Python packages can be selected with source env.sh. The previous pilot.py supplies imports and is not executed. CPU only. No weights or network access are required. The trained models are regenerated from the seeds.

```sh
python3.11 dual.py
python3.11 summarize.py
python3.11 monitor.py
python3.11 analysis.py
python3.11 intervention.py
python3.11 replicate.py
python3.11 validate.py
```

The main output tables are dual.csv, monitor.csv, intervention.csv and replication.csv. Raw monitor rows are in probe_rows.csv. The last two CSVs contain predictions and reset counts. The script validate.py prints correct counts out of 100 per seed, then the mean percentage.

## Intervention results

| Accuracy at 8,192 | Initial | Replication |
|---|---:|---:|
| No reset | 35.2% | 32.4% |
| Even spacing | 36.2% | 34.8% |
| Reversed timing | untested | 33.0% |
| Confidence trigger | 94.0% | 84.6% |

Average reset counts were 429.216 and 451.488 respectively, versus 2,047 intermediate resets for a four-move schedule. Seed 9 is an important failure. The trigger scored 23/100 versus 24/100 without intervention despite 658.55 resets on average. The result is not universal. A useful next test would compare against simpler state-based triggers and check whether the confidence signal precedes or follows the first corrupted digit.
