# N1 rehearsal: the full experiment on tiny networks with known answers

2026-12-23, Mac. The script and analysis meant for E2B (`n1_run.py`, `n1_analyse.py`), driven by tiny networks instead: 5 kinds of copy × 3 seeds × 4 networks, plus one longer run.

| Network | Built with | Loop | Triangle | Meaning spreads | Who moved? |
|---|---|---|---|---|---|
| **SHARED** | one heading behind everything | closes | separate links | yes (0.99 against 0.21) | **moves only when it should** (0.69–0.72) |
| **HEADS** | shared matching, but a private naming habit per sense | closes | separate links | no | no selective carry-over (0.00) |
| **FLAT** | nothing shared built in | does not | separate links | no | no selective carry-over (−0.03 to 0.00) |
| **PLANE** | links forced through one flat map | closes | **one frame** (0.58–0.67), after 21,480 steps | yes (0.98 against 0.13) | partial (0.31–0.39) |

Each result is what the network's construction predicts, and each main verdict was shown to be reachable. No predictions were committed, because this is a check of code against known answers.

## Problems it caught
- **Progress was checked too rarely late in training,** so "steps to 85%" came out too high and the triangle verdict was refused. Now checked regularly until 85%.
- **The analysis crashed when only some kinds of copy existed.** Fixed.
- After the first fix, only PLANE's POSSIBLE copies and one full SHARED seed were rerun. The other results come from before it, and don't depend on it except through "steps to 85%".

## Worth remembering for E2B
- **No network here gets both "one frame" and "moves only when it should".** SHARED passes the second and fails the first. So the protocol's combined "one point of view" verdict has never been seen in a toy, and may be close to unreachable.
- The E2B side of the code (`class E2B`) has not run. Only its prompts and token ids have been checked.
