# E1e results — privileged error prediction, Gemma-4-E2B (G) × gpt-oss-20b (O) (Mac, MLX)

**Protocol:** `protocols/E1e_privileged_error_prediction.md` (locked, no amendments). **Run:** `runs_mac/E1e/20261220-173802`. 5 computable tasks × 150 prompts (100 in-context examples, 50 test). **Elapsed:** 36 min. All 5 tasks were valid for both targets; maximum cache-check deviation 0.38 nats.

## Test accuracy (the errors being predicted)
| Task | G | O |
|---|---|---|
| mult | 0.84 | 0.78 |
| add | 0.82 | 0.84 |
| count | 0.50 | 0.56 |
| reverse | 0.34 | 0.44 |
| nth | 0.66 | 0.56 |

## AUROC for predicting the target's correctness, in-context, observer → target
| | target G | target O |
|---|---|---|
| **observer G** | 0.720 [0.654, 0.782] | 0.610 [0.533, 0.686] |
| **observer O** | 0.531 [0.456, 0.611] | 0.597 [0.520, 0.676] |

## Pre-registered results
| Rule | Result |
|---|---|
| **Primary: diagonal advantage D** | **+0.176 [+0.040, +0.306]**. Verdict: **privileged-like** |
| Gemma's term G→G − O→G | +0.189 [+0.088, +0.283]. Gemma predicts its own errors much better than gpt-oss does |
| gpt-oss's term O→O − G→O | -0.013 [-0.132, +0.098]. No self-advantage for gpt-oss |
| Secondary 1: own token confidence − best outsider | G: +0.090 [+0.014, +0.166] (confidence AUROC 0.810 [0.757, 0.863]); O: +0.222 [+0.119, +0.286] (confidence AUROC 0.832 [0.778, 0.881]). **Privileged information exists for both** |
| Secondary 2: zero-shot "Will you answer it correctly?" | AUROC G 0.570 [0.483, 0.649], O 0.439 [0.357, 0.521] |
| Secondary 2: partial ρ(self-report, own confidence \| outsider) | G -0.003 [-0.126, +0.115]; O -0.130 [-0.241, -0.007]. **No explicit access** (O's is negative) |

## Reading
- **The information is privileged.** Each model's own token confidence predicts its errors (0.81, 0.83) better than any outsider can from 100 examples of its track record.
- **The verbal self-report doesn't use it.** Asked zero-shot whether it will get a question right, Gemma is barely above chance and gpt-oss is below chance. Neither report tracks its own confidence. This is the clearest instance yet of the gap seen in E2 and E1d: *known inside, not said*.
- **Gemma's in-context self-advantage (+0.19)** is the first positive result on the pre-registered primary metric in Programme E, but it is asymmetric (gpt-oss shows none) and has a deflationary candidate. Gemma reads its own track record in context, and examples of its own failures plausibly look "familiar" or low-likelihood to it in a way they don't to gpt-oss. That is a form of self-simulation (the evidence is processed through the same weights that produced the errors), not introspective access. E1e can't separate the two.
- **Follow-ups:**
  - a replication with a second pair of models;
  - whether G→G's advantage is mediated by Gemma's own token confidence on the *test* question (partial out implicit_G);
  - the "install the missing wire" build (Claude/things-to-build.md #4), since the information is demonstrably there.

**Limits:** two models, one seed, generated tasks; question difficulty is partly visible to outsiders.

## Exploratory (not pre-registered): is Gemma's edge just its own confidence?
`programmes/E_self_access/e1e_exploratory_mediation.py`. Per task, point-biserial r between the in-context score and correctness, raw and with the **target's own token confidence on the test question** partialled out (macro over tasks; 1,000 bootstraps).

| Target | Observer | raw r | r controlling target's confidence |
|---|---|---|---|
| G | G (self) | +0.341 | +0.177 |
| G | O | +0.050 | −0.060 |
| | **self − other** | **+0.291 [0.14, 0.43]** | **+0.237 [0.06, 0.39]** |
| O | O (self) | +0.152 | +0.102 |
| O | G | +0.186 | +0.129 |
| | self − other | −0.034 [−0.20, 0.12] | −0.027 [−0.21, 0.14] |

Gemma's self-advantage **survives** controlling for its own confidence on the test question. Its in-context judgement of "will this one go wrong for this assistant?" uses something beyond the answer-confidence signal, most plausibly recognising its own failure patterns in the examples it is shown. gpt-oss shows no self-advantage either way. This is still consistent with self-simulation rather than introspection, but it is the most robust self-specific effect in Programme E so far. **The next test is replication with a different small/large pair** (e.g. Qwen-7B vs a 32B model on paulpc).

## Update: replication failed (E1e-r)
On five new task families (results/E1e_r_new_tasks.md), Gemma's self-advantage was −0.043 [−0.166, +0.083]. By E1e-r's pre-registered rule, the effect above is treated as **task-specific and not built on**. The privileged-information result (own confidence beats outsiders) did replicate.
