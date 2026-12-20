# research/

New work, kept separate from the `experiments/` waves until it has passed review.
Background: [the full experiment review](../reviews/2026-12-20-experiment-review/README.md) and [the research agenda](2026-12-20-research-agenda.md).

## Rules (every run)

1. **Protocol first.** Copy `protocols/TEMPLATE.md`, fill it in, and commit it *before* the run. Changes after locking go in its Amendments table with the reason and whether results had been seen.
2. **Use the harness.** `harness/` provides:
   - leakage checks (`assert_no_leakage`)
   - trivial baselines (`trivial_baselines`)
   - a guard against broken baselines (`assert_learns_in_distribution`)
   - bootstrap and paired statistics
   - `RunRecorder`, which writes per-item outputs to a new timestamped directory and refuses to overwrite.
3. **Report every pre-registered number,** including the ones that go against the hypothesis.
4. **Red-team before logging.** An independent reviewer tries to break the result before it enters any write-up.
5. **Plain description first.** Geometric or consciousness vocabulary only when it predicts something the plain description doesn't.

## Layout

| Path | What |
|---|---|
| `2026-12-20-research-agenda.md` | Ranked programmes A–D and the reasoning |
| `protocols/` | One protocol per experiment; `TEMPLATE.md` to start |
| `harness/` | Shared evaluation code (numpy only) |
| `tests/` | `python3 research/tests/test_harness.py`: replays the review's failure cases; `test_fit_complex_transport.py`: regression test for the Exp 3 fitter bug |
| `programmes/A_introspection/` | Protocol A1: trained introspection vs impact-matched controls |
| `runs/` | Run outputs (on `paulpc`: `E:\Qualia\research\runs`) |

## Running on paulpc

```bash
scp -r research puhau@paulpc:E:/Qualia/
```

```bash
ssh puhau@paulpc "cd /d E:\Qualia\research\programmes\A_introspection && set HF_HOME=E:\Qualia\hf_cache&& set HF_HUB_OFFLINE=1&& E:\Qualia\.venv\Scripts\python.exe -u a1_run.py --pilot --arm R --seed 0 --out E:\Qualia\research\runs"
```

`E:\Qualia` on paulpc isn't a git checkout, so `meta.json` there records `git_commit: null`. Note the Mac-side commit in the run log when a run starts.
