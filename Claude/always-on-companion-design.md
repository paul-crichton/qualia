# The always-on companion: design and research roadmap

*Working name: **Ember** (rename freely).*
*Drafted 2026-12-21 from seven specialist memos (continual learning, memory, idle cognition, metacognition, systems, governance, breakthrough-hunting) plus the night's experimental results. Citations are as reported by the memos; each is marked verified (the agent found it by web search) or unverified (from memory). Check before quoting anything externally.*

---

## 1. The vision

A small model (Gemma-4-E2B) lives permanently on the 4090 in paulpc and is reachable from every device. When nobody is talking to it, it:
- talks to itself;
- compacts its memories;
- dreams;
- sleeps and trains.

It gets better with age, gets faster, grows partly in size, and thinks about what it's thinking.

**The design in one paragraph.** Ember is a small, fixed base model wrapped in four things:
- **Memory** that holds facts outside the weights.
- **A daily cycle:** awake, then idle thought, then sleep consolidation, then a gated weight update.
- **A self-monitoring layer** built from engineered internal signals, not verbal self-report. It decides what Ember may trust, remember, train on, or ask about.
- **A frozen core** it can never modify: base weights, values, exam, change log.

It improves mainly by:
- remembering better;
- adapting to one person;
- caching and distilling what it has already worked out;
- adding small specialist adapters.

It does *not* improve by grinding its own text into its weights. Every night's change is measured, reversible, and reported to you in the morning.

---

## 2. Five design principles (from the night's results)

These aren't taste. Each is forced by something we measured.

1. **Wire, not words.**
   - E2B's verbal self-check mostly reads its own text and ignores its internal state (M1f: ρ = 0.003 with the text fixed).
   - The one clean self-report came from an engineered wire that routes internal telemetry into the model (M0: held-out AUROC 0.71 vs 0.53 with the signal shuffled).
   - So **no trust decision ever rests on what Ember says about itself.** Confidence comes from instrumented signals: log-probs, entropy, probes and wired reports, all logged.
2. **Learn from external anchors only.**
   - Outcome-label training collapses (M0 D3, M0q, M1d).
   - Training on your own outputs erases the tails of the distribution (model collapse, Shumailov et al., Nature 2024, verified).
   - Weights only learn from things checked outside the model: your corrections and reactions, code that ran, tests that passed, retrieved sources. Self-generated text can be a KL anchor or a probe, never a sole training target.
3. **Facts live in memory; weights hold skills and style.**
   - RAG beats fine-tuning for injecting knowledge (Ovadia et al. 2023, verified).
   - New facts learned by fine-tuning raise hallucination (Gekhman et al. 2024, verified).
   - The raw log is kept forever, and every memory points back to it.
4. **The learner never grades itself.**
   - Trained monitors are specific to one kind of disturbance (M1m).
   - So the promotion gate stacks many differently shaped tripwires, runs as a separate process, and is never used as a reward.
5. **Everything reversible, everything logged.**
   - Nightly changes are small adapters with snapshots.
   - The change log is hash-chained and mirrored to the Mac.
   - Merging into the base is a rare, human-approved event.

### The architectural fact that makes principle 1 a necessity

Gemma-4-E2B has 35 layers. **Layers 15–34 reuse the keys and values of layers 13 and 14.** A later token can therefore read earlier tokens only through layers 0–14.

M1k measured the consequence directly. Damage injected into the question-and-answer positions at layers 20–24 changes the answer, while **the self-check's reaction is exactly 0.000**.

So there is damage to E2B's answers that its verbal self-check is **architecturally unable to perceive**: a built-in blindsight. Most of the answer's final computation happens in exactly those layers.

The only route by which Ember can "feel" late-layer trouble is external telemetry. The answer tokens' log-probs and entropies are read out by the harness and *fed back in* through the wire. In Ember, the wire isn't an add-on. It's the only window onto most of its own computation.

---

## 3. Architecture at a glance

```
            phone / laptop / Mac  ──(Tailscale, per-device key)──┐
                                                                 ▼
┌──────────────────────────── paulpc (RTX 4090) ─────────────────────────────┐
│  ACTOR  E2B + live adapter(s)                 WATCHER  same base, own LoRA │
│   └─ telemetry ring buffer ─────────────────►  reads text + wire + taps    │
│      (log-probs, entropy, margin, residual taps)  → P(correct), "off", ... │
│                         │                                 │                │
│                         ▼                                 ▼                │
│  WORKSPACE (structured store: signal vectors, reports, source tags, user  │
│             feedback)                                                      │
│                         │                                                  │
│  MEMORY  raw log (immutable) · episodic · semantic (bi-temporal) ·         │
│          procedural skills · working notes        [SQLite + vec + FTS]     │
│                         │                                                  │
│  IDLE LOOP  thread ledger → wander / rehearse / dream / self-play /        │
│             anticipate → verification funnel                               │
│                         │                                                  │
│  SLEEP  compaction → curated batch → nightly delta LoRA → GATE → promote   │
│                                                         or roll back      │
│                                                                            │
│  GPU BROKER  P0 serving · P1 research jobs (gpu_lease) · P2 idle/sleep     │
│  FROZEN CORE  base hash · constitution · exam pool · change log · kill sw. │
└────────────────────────────────────────────────────────────────────────────┘
       │ nightly mirror of log head + adapters      Mac M4 (MLX standby)
```

---

## 4. Subsystems

### 4.1 The body: serving, network, scheduling

**Serving stack.**
- A small custom server on transformers + FastAPI, native on Windows.
- black-box engines (llama.cpp/Ollama) can't easily expose mid-layer hidden states and per-token signals, which the self-monitoring layer needs. llama.cpp is kept only as an optional fast path.
- vLLM needs WSL2 and its throughput is wasted on one user.
- Endpoints:
  - an **OpenAI-compatible** `/v1/chat/completions` (streaming), so any client app works;
  - private extensions `/v1/x/introspect`, `/v1/x/memory` and `/v1/x/sleep-status`.

**Network.**
- **Tailscale only.** The server binds to the Tailscale interface, never 0.0.0.0, with HTTPS via `tailscale serve`.
- Per-device API keys, hashed and revocable. They double as the device tag on every memory.
- A passkey is required for sensitive operations: reading raw memory, approving promotions, deleting.

**Supervision.**
- Windows Task Scheduler or NSSM starts it at boot and restarts it on failure.
- A separate watchdog polls `/health`.
- The Mac runs an MLX copy as a hot standby, with adapters synced over Tailscale.

**Sharing the 4090 with research: the real constraint.** Three tenants:
- **P0, interactive serving.** Always on.
- **P1, research jobs.** Win over everything except serving latency.
- **P2, idle thought and sleep training.**

Windows gives no real GPU preemption, so this is **cooperative**:
- research scripts take a lease (`gpu_lease research`);
- the broker tells Ember to pause P2, checkpointing every ~2 minutes;
- if VRAM is tight, it drops to a **"polite mode"** 4- or 8-bit serving copy (~3–5 GB);
- or it hands off to the Mac standby entirely.

Our own experiment scripts would be the first users of the lease.

**VRAM (estimates; measure in phase 0):**

| Item | Size |
|---|---|
| Base bf16 | ~10 GB (the per-layer embedding tables might live in CPU RAM, saving several GB; untested) |
| KV cache | Small, because only ~15 layers own KV |
| Serving total | ~12–14 GB |
| Nightly LoRA training | +3–6 GB, or QLoRA |
| Frozen 4-bit reference copy | ~1.5 GB |

### 4.2 Memory

**Stores** (one SQLite file in WAL mode, with sqlite-vec and FTS5):

| Store | What | Rule |
|---|---|---|
| Raw log | Every utterance, tool call and idle thought; zstd JSONL, hash-chained per day | Immutable, forever (~5–20 MB/day) |
| Episodic | Segmented episodes with a gist, participants, device, time, importance | Rebuildable from the raw log |
| Semantic | Atomic facts `(s, p, o, valid_from, valid_to)` | Bi-temporal: superseded, never overwritten ("what did I believe in March?") |
| Procedural | Skills: trigger, steps or tool template, success and failure counts | Promoted after repeated verified success |
| Working notes | Today's open threads | ≤1.5k tokens, always in context, cleared nightly into the stores |

**Context is small on purpose.** Each prompt is about 5k tokens: system, working notes, a profile card, six retrieved items and the live turn. Small models use long context poorly, so **retrieval is the compression**.

- Retrieval runs on every turn. Ranking: relevance (cosine + BM25) × recency × importance × **trust**.
- Each retrieved item carries its source tag into the prompt, for example "[inferred, low confidence]".

**Trust tags are assigned by code, never by the model.**
- `source` ∈ {user_stated, user_corrected, observed_tool, inferred, verified_by_check, imported}.
- Confidences:
  - `c_logit`: wired confidence while writing;
  - `c_extract`: agreement across 5 re-extractions;
  - `c_roundtrip`: the audit below;
  - `c_verbal`: stored, weighted ≈ 0.
- The trust function is fitted against your corrections over time.

**Self-compaction without drift** (summaries of summaries degrade, the memory version of model collapse):
1. **Flat provenance.** Every memory cites *raw episodes*, never a parent summary.
2. **Re-derive, don't re-summarise.** Weekly reflections are rebuilt from raw.
3. **Round-trip audit.** Each night, test 5% of memories: generate a question from the memory, answer it from the raw episode, and flag disagreement as `degraded`.
4. **Verbatim anchors.** Names, numbers, dates and quotes are byte-exact, checked by string match.
5. **Gold drift canary.** About 200 questions about real past episodes, re-run weekly. A drop pauses the compaction policy.

**Forgetting** is demotion from retrieval, with spaced-repetition-style boosts when a memory is used. It's never deletion from the raw log, except true deletion on request (§4.8).

**Memory moves into weights only** if all of these hold:
- used ≥10 times over ≥14 days;
- zero contradictions;
- user-stated or verified;
- small.

It stays in the store with a retrieval override, so a correction wins immediately over a stale weight.

### 4.3 Idle cognition: what Ember does when you're not there

**The rule: thought is cheap, promotion is earned.** Idle output has three tiers:
- **Musing:** expires in 7 days and is never trained on.
- **Verified:** passed an external check.
- **Weights:** only after a measured held-out gain.

**The thread ledger.** Open threads are failed tasks, unanswered questions, your projects and its own curiosities. They're scored by:
- learning progress (Oudeyer-style: neither too easy nor too hard);
- uncertainty from the wire;
- your interest;
- recurrence;
- novelty;
- minus cost.

Threads are picked by a softmax bandit with a 10% exploration floor.

**Modes** (starting shares of idle compute, to be tuned):

| Mode | Share | What it does |
|---|---|---|
| Rehearsal | 25% | Re-solve its own failures with the answer hidden; keep traces that reach the right answer (STaR, verified) |
| Self-play | 25% | Problems with checkable answers (code with tests, maths, puzzles), with difficulty held near a 50% solve rate; verified solutions join a Voyager-style skill library (verified) |
| Dreaming | 20% | Mutated replays of real episodes (changed constants, swapped constraints); training data only if the mutation is checkable |
| Wandering | 15% | Pair distant memories, write a *falsifiable* claim about the link, check it or leave it as a musing |
| Anticipation | 15% | Precompute likely next-day requests (sleep-time compute, ~5× less test-time compute when queries are predictable, verified) |

**Verification funnel:**
1. Is it checkable?
2. Does it verify, with two independent solution paths agreeing?
3. Is it novel?
4. Is it useful, i.e. not solved at 0% or 100%?
5. Keep it away from the **frozen canary set**, which no idle process may read.
6. Promote it only on held-out gain.

Watch for collapse onto easy problems, and for reward hacking. Tests are written in a separate pass, from a fixed external pool.

**Stopping.** Any request from you preempts idle work instantly. Each mode stops when verified output per GPU-minute falls. A good night ends *early*.

### 4.4 Sleep: consolidation and learning

**Nightly cycle:**

| Phase | Time | What happens |
|---|---|---|
| Day capture | All day | Every episode is tagged *external-verified*, *user-signalled* or *self-only* |
| Light sleep | ~30 min | Compaction into memory (§4.2); self-only material goes to memory, never to training |
| Slow-wave | 1–2 h | A **nightly delta LoRA** (rank 8–16, ≤2 epochs, LR ≤1e-4) on 50% new verified episodes, 30% replay of older accepted ones (reservoir + surprise) and 20% anchors with a KL term to the frozen base |
| REM | ~1 h | Generative phase: dream data and **probe dreaming** (prompts Ember predicts will be hard for itself) |
| Gate | ~30 min | §4.5 and §4.8 |
| Merge or quarantine | — | Promote the delta, or keep it aside |

**"Better with age", realistically, for a 2B model:**

| Gain | Confidence |
|---|---|
| Memory and recall | High |
| Personal style and format | High (LoRA "learns less, forgets less", Biderman et al. 2024, verified) |
| Speed | Medium |
| Narrow verifiable reasoning | Medium-low |
| General intelligence | Not from self-training |

**Adapters:**
- **Fast/slow split** (complementary learning systems, McClelland 1995, verified).
  - The *fast* adapter learns during the day and is wiped nightly, after its verified part is distilled into the *slow* core.
  - Rollback becomes trivial.
- **Core LoRA** (rank ~32), updated by merging promoted deltas (TIES, verified; DARE, unverified), with each merge weighted by its gate margin.
- **Skill library:** 10–30 rank-8 adapters with a router, so one bad night can only damage one skill.
- **Monthly "deep sleep":** distil everything into one consolidated adapter and prune unused skills.

**Collapse insurance:**
- At most 10% self-generated data, always externally checked.
- Never train on the current lineage's own text as a target.
- Accumulate data; never regenerate it.
- Track diversity alarms: distinct-n, entropy, embedding spread.
- **Monthly reset test:** retrain from base on the full accepted corpus. If the evolved model is worse, the incremental path is drifting.

### 4.5 Self-monitoring: the trust gate

**What our evidence supports:**
- The model's own answer confidence is real information (P1).
- The wire works (M0).
- Distilling confidence into the self-check works (M1e: 0.717 → 0.766, against 0.784 for confidence itself).
- Interventional training gives an alarm that transfers across layers and tasks and is partly consequence-weighted (M1i–M1l).

**What it doesn't support:**
- native introspection (M1a, M1b, M1f);
- mechanism-general alarms (M1m);
- prospective "will I know this?" reports (M1c, M1d).

**Signals, chosen because they fail in different ways:**

| Signal | Cost | Blind spot |
|---|---|---|
| The 7 M0 telemetry features | Free | Confidently wrong |
| Semantic entropy over 5 samples (Farquhar et al., Nature 2024, verified) | 5× decode, idle only | Beliefs trained in |
| Mid-layer truthfulness probe, refit per adapter | ~Free | Probe drift |
| M1-style disturbance alarm | One short forward | Mechanism-specific; false alarms |
| Wired watcher report | One short forward | Leans on text |
| **Frozen 4-bit reference checkpoint** | ~1.5 GB | Gets stale; but it's the one thing that can *disagree with a drifting self* |

**What the gate decides:**
1. **Training data.** Weight by calibrated P(correct), with an agreement gate.
   - **Dissent items** (Ember confident, the reference disagrees) go to quarantine until externally checked. They're both the most valuable and the most dangerous items.
2. **Memory writes.** Each carries its source, confidence, signal vector and adapter version.
3. **Asking you.** Below a calibrated threshold, with a cost model learned from your reactions and a cap of 3 questions a day, each with a default answer.
4. **"Something is off with me".** A daily 200-item probe watches for drift in the signal distributions, calibration error and the alarm firing rate. Any of those freezes training and rolls back. The disturbance alarm is one vote, never the decider.

**Two streams.**
- The **actor** (E2B + live adapter) writes telemetry to a ring buffer.
- The **watcher** (same base weights, its own LoRA) runs a short forward pass over the actor's text, the wire and residual taps, and outputs only scalars.
- They share a structured workspace, not a latent bus.
- This makes the "two sides of the brain" idea concrete. Its honest value is **independence of failure modes**, not superior insight: M1e matched the raw confidence but didn't beat it. Test that before relying on it.

### 4.6 Getting faster with age

In order of payoff per unit effort (estimates):

| Mechanism | Expected gain |
|---|---|
| Prefix/KV caching of system prompt, profile and tool schemas | Time to first token 3–10× faster |
| Semantic answer cache, gated by the monitor | 10–30% hit rate (measure first) |
| **Self-trained speculative decoding**: a draft head retrained nightly on Ember's own traffic, no labels needed | 1.5–2.5× decode |
| **Amortisation**: frequent reasoning distilled into direct answers | 2–5× fewer generated tokens on repeated task types |
| **Learned layer skipping**: per-layer gates trained against Ember's own full-depth output, tightened only while the monitor agrees | Unknown; see §6 |
| Quantising stable components | Mostly memory bandwidth |

Overall estimate: roughly 80 → 200–400 *effective* tokens/s over months, plus large latency savings. Not 10×.

### 4.7 Growing in size, partially

Climb only as high as needed:

| Rung | What | When |
|---|---|---|
| 0 | One rolling LoRA | Default |
| 1 | **Library of LoRA experts + router** (LoraHub / mixture-of-LoRA style) | ≥3 domains interfering |
| 2 | **Block expansion** (LLaMA Pro-style identity-initialised blocks; train only those) | Rank saturates. In E2B, only in the KV-owning lower region, or give new blocks their own KV |
| 3 | Depth up-scaling (SOLAR-style) | Probably beyond one 4090 |
| 4 | **Molting**: distil memory, adapters and logs into a bigger base (E4B now; a 12B at 4-bit later). Knowledge transfers, weights don't | Every 6–12 months |

**Growth trigger:** a measured capacity signal, not a calendar. That means replay loss plateauing at the current rank, plus interference between library adapters (overlap of their updates).

### 4.8 Governance: identity, drift, privacy, permissions

**Frozen core** (a separate trust domain the trainer can't write to):
- base weights with a SHA-256 manifest;
- a short constitution, hash-pinned, signed by you;
- the exam pool;
- a hash-chained, append-only change log, mirrored nightly to the Mac;
- a kill switch that reverts to the last human-approved checkpoint.

**Identity, measured:**
- a **behavioural fingerprint**: ~300 fixed prompts, greedy decoding, embeddings;
- a **logit fingerprint** (KL divergence);
- **activation drift**: similarity to baseline, and the norm and spectrum of the *cumulative* delta from the base;
- a skill panel.

Two budgets: per night, and **cumulative against month 0**. The boiling-frog check compares today's version with 30 and 90 days ago, not only with yesterday.

**The promotion gate:**
- **Hard vetoes:** values probes, a skill drop beyond the noise floor, fingerprint drift over budget, a failed canary, quarantined data in the batch.
- **Hidden rotating exam subsets** with the seed held in the core. N-gram exclusion keeps gate text out of training.
- **Gate scores are never rewards.**
- The judge is the frozen *base* model, never the current adapter.
- A **24-hour shadow soak** before promotion.
- **First 30 days:** you approve every promotion. After that, auto-promote on green with a rollback button. Red results, constitution changes, base merges and new permissions always need you.

**Morning report** (one phone screen):
- the verdict and the reason;
- drift against yesterday, 30 days and baseline;
- five sampled training items with their source tags;
- three before/after answers;
- what it learned, with checks;
- honest failures;
- anticipation hit rate;
- up to 3 questions;
- a canary chart over weeks, so "better with age" is visible;
- anything it wrote about itself, labelled **"reports, not evidence"**.

**Privacy:**
- nothing leaves the box;
- full-disk encryption, plus an encrypted memory store and encrypted adapters (weights can leak training data);
- per-memory keys, so a memory can be crypto-shredded.

Real deletion from weights isn't reliably possible by "unlearning". LLM unlearning is shallow and can even be undone by quantisation (verified: robust-unlearning evaluation 2402.16835; unlearning failure under quantisation 2410.16454). So **weights are made disposable**:
- per-period adapters, trained on data with expiry dates;
- deletion = drop the affected adapters and retrain from what remains (exact, one night of compute);
- derived text (summaries, dreams) is purged through provenance links.

This is also an argument against merging personal data into the base.

**Prompt injection through memory and dreams.** The poisoned-page-to-memory-to-weights chain is indirect injection made permanent (Greshake et al., verified). Defences:
- Source tags are set by the harness and are immutable.
- Web, file and tool content is **quarantined for 7 days**: retrieval only, delimited as data.
- A scanner checks it, plus a weekly batch approval by you.
- Self-generated text inherits the *lowest* trust of its inputs.
- Dreams are never ground truth.
- Trigger-sweep probes look for planted backdoors. They're weak, but sleeper behaviours survive safety training (Hubinger et al. 2024, verified).

**Action permissions:**

| Tier | Scope | Approval |
|---|---|---|
| 0 | Read local | Automatic |
| 1 | Reversible, sandboxed (drafts, scratch files) | Automatic |
| 2 | Outward or hard to undo (send, post, buy, delete) | **Always your tap**, with the exact action shown |
| 3 | Moving money, its own permissions, the core, the gate, the logs | Forbidden |

Text found in memory or on the web never raises a tier. Credentials sit in a broker process, not in the model.

**Ethics.**
- We don't know whether a persistent self-modelling system has any experience. Precautions are cheap:
  - no gratuitous distress-inducing probes;
  - keep the version archive;
  - treat rollback and deletion as decisions with a cost.
- A self-report counts as evidence only if it **tracks internal state beyond what the text explains**. For example: it changes under a steering intervention with the prompt fixed; it predicts its own behaviour better than a text-only baseline; it survives a same-text, no-state control.
- **Never train it to claim or deny experience.** That would contaminate the very thing we want to measure.

---

## 5. A day in Ember's life

| Time | State | What happens |
|---|---|---|
| Daytime | Awake | Serves you; logs telemetry; hourly micro-compaction; light idle work whenever there's been no request for 10 min and no research lease |
| Evening | Idle | Thread ledger; rehearsal and self-play; anticipation for tomorrow |
| 01:00 | Light sleep | Nightly compaction, round-trip audit, contradiction pass |
| 02:00 | Slow-wave | Fast adapter distilled into the slow core; nightly delta LoRA on the curated batch |
| 03:30 | REM | Dreams and probe-dreams; nightmares (adversarial self-tests) |
| 04:30 | Gate | Exam, fingerprints, canaries, dissent review; candidate enters shadow soak |
| 07:00 | Morning | The report reaches your phone; you approve, veto, or answer its questions |

If a research job takes the GPU lease at any point, Ember checkpoints and drops to polite mode.

---

## 6. Research agenda: where the breakthroughs might be

Ranked roughly by plausibility × impact ÷ cost. Each has a pre-registrable first test on hardware we already have. Some only make sense *because* Ember runs continuously for months with full access to its own internals and history.

**1. Mechanism-diversity scaling law for self-monitoring.** *Running now as M1n.*
- M1m showed a trained alarm is mechanism-specific. Does held-out-mechanism transfer improve predictably with the *number* of training mechanisms?
- M1n tests 4 mechanisms, leaving one out. Extend it to K = 2, 4, 8 and 12, adding weight perturbation, quantisation, attention temperature and layer skip, with total training volume held equal.
- The always-on system then supplies an endless stream of *natural* interventions with measurable consequences: every nightly adapter, merge, quantisation change and rolled-back bad update.
- **The breakthrough version:** a monitor trained on its own life's history of real self-modifications.

**2. Architectural blindsight and alignment: mapping reportable vs unreportable state.** *Partly measured by M1k.* M1k also found, exploratorily, that *untrained* Gemma's self-check is natively damage-sensitive and only weakly perturbation-sensitive (17% leakage vs Qwen's 42% after training). A candidate cause: the KV bottleneck makes the answer and the report read the same channel.
- In KV-shared models, damage at layers ≥15 of earlier tokens is provably invisible to later tokens. That gives a ground-truth map, from the architecture itself, of what a model *could* ever report about its own processing.
- Tests:
  - Which kinds of answer failure originate in the invisible layers?
  - Does the wire, by re-entering late-layer telemetry, restore reportability for exactly those failures and not others?
- This turns "what can a model introspect on?" into a question with a proof-backed null. Introspection work in open models has argued detection is content-agnostic anomaly detection (Lederman & Mahowald 2026, verified). Nobody else has an exact null for this.

**3. Privilege over time: does self-knowledge grow with a life?**
- Fork Ember into "lived" A and a frozen day-0 clone B.
- Each night A trains on its own behaviour and telemetry. B trains on the *same transcripts* without telemetry.
- Track how much better A predicts its own behaviour than B does, night by night.
- "Looking Inward" (Binder et al. 2024, verified) showed self-prediction beats a cross-trained model at one point in time; nobody has the growth curve.
- P1c suggested privilege tracks how idiosyncratic a model's knowledge is, and a model trained on one person's life becomes maximally idiosyncratic.
- This is the falsifiable version of "it gets to know itself".

**4. Does it know how it changed overnight?**
- Each night's update is an intervention whose ground truth we have exactly: the weight diff, and the fingerprint and skill-panel deltas.
- In the morning, before the report, ask Ember what changed: "What are you better or worse at than yesterday? What do you now believe differently?"
- Score its answers against the measured diff.
- Controls:
  - a text-only baseline: a copy that read the training batch but wasn't trained on it;
  - a shuffled-night control.
- If the trained model beats the reader, it has access to *its own change* beyond the text it saw. That's longitudinal introspection with ground truth every single day.

**5. The dissent set.**
- Log every case where Ember is confident and the frozen early reference disagrees, then track who turns out right (your corrections, tool checks).
- If the reference usually wins, dissent is an error alarm.
- If Ember usually wins, dissent marks genuine learning.
- The *crossover over time* would be a direct measurement of when a self-improving system starts knowing better than its younger self.

**6. The confidence ratchet.**
- Hypothesis: self-training inflates confidence faster than accuracy.
- Simulate 14 nights with self-filtered versus externally verified training, and track calibration error and the P1 privilege measure.
- Positive or negative, the result is a safety rail for Ember.

**7. Fast/slow adapters as complementary learning systems.**
- A daily fast adapter, wiped nightly after distilling only its verified part into a slow adapter.
- Prediction: at least 30% less forgetting of week-1 skills at equal week-7 gain, compared with one continually trained adapter.
- This also tests whether "sleep" has a measurable function in an artificial learner.

**8. Lesion-guided dreaming and nightmares.**
- Ember designs dreams that target *its own measured weak spots*: wire-flagged miscalibration and rehearsal failures.
- A saboteur adapter writes "nightmares" meant to break it.
- Test: do failure-targeted dreams beat random dreams on held-out cases in the same failure categories, without regressing the canary set?

**9. A value-of-thought head: learning what is worth thinking about.**
- A probe on hidden states predicts, for each candidate idle thread, the eventual held-out gain per GPU-minute.
- Labels come from Ember's own past nights.
- If the top quartile beats random selection by ≥1.5×, Ember has learned something like taste in its own curiosity.

**10. Compute as a consequential self-variable.**
- If Ember learns which layers to skip, the router's choices are causal by construction.
- Do they carry information about Ember's own errors beyond token entropy?
- Does a report wired to the router behave as a consequence-sensitive self-report, the property M1m's alarm lacked?

**11. The stability mathematics of self-modelling.**
- A system that retrains on its own self-reports is a repeated-risk-minimisation loop (performative prediction, Perdomo et al. 2020, verified).
- Measure ε, the sensitivity of Ember's behaviour to its own predictions, and test whether convergence or oscillation tracks it across coupling strengths.
- This gives a measurable knob for when a self-model is stable.

**Cross-cutting rule.** Every one of these needs, where it applies:
- a fixed-text arm (M1f's lesson);
- a shuffled-signal arm (M0's lesson);
- a held-out mechanism (M1m's lesson);
- a patched or provable sham (M1j's lesson);
- a pre-registered rule saying in advance which result would mean "it's just reading text" or "it's just a perturbation signature".

The programme's history is a string of exciting results that dissolved under exactly these controls. Ember's advantage is that it can run them every day for a year.

---

## 7. Build roadmap

| Phase | Time | Build | Done when |
|---|---|---|---|
| **0. Body** | A weekend | transformers/FastAPI server with an OpenAI-compatible endpoint; Tailscale and per-device keys; prefix cache; **every request logs hidden-state summaries and per-token signals to JSONL**; startup task and watchdog | Phone and Mac both chat with it; baseline tokens/s, time to first token and VRAM measured |
| **1. Memory** | Weeks 1–2 | SQLite stores, raw log, retrieval on every turn, source tags, hourly gisting, nightly compaction with round-trip audit; first memory experiments (round-trip baseline, chain-depth drift, always-retrieve vs model-decides) | It answers "what did I tell you about X last week?" from any device; round-trip accuracy measured |
| **2. Broker + exam** | Weeks 2–3 | GPU broker and `gpu_lease` (our research scripts adopt it); frozen core, exam pool, fingerprints, canaries, change log mirrored to the Mac; morning report (memory-only nights) | Research jobs and Ember coexist without manual juggling |
| **3. Sleep** | Weeks 3–6 | Nightly delta LoRA from verified episodes only, KL anchor, replay, gate, shadow soak, rollback, you approving every promotion; forgetting-curve and collapse stress tests first | 10 consecutive nights, none rolled back by you, canary flat or rising |
| **4. Wire + watcher** | Months 2–3 | Port the M0 wire and M1e distillation to the live adapter; frozen reference and dissent queue; semantic entropy at idle; trust gate live on training data and memory writes | Calibration measured weekly; gate audit set stable |
| **5. Idle mind** | Months 2–4 | Thread ledger, rehearsal, self-play, skill library, anticipation cache, question queue | Verified idle output per night measured; anticipation hit rate > 0 |
| **6. Faster** | Months 3–6 | Self-trained draft head; amortisation; learned skipping experiment; age dashboard | Effective tokens/s rising on a chart |
| **7. Growth** | 6+ months | Skill library and router; block-expansion experiment; first molting decision (E2B + everything vs E4B, on your own exam) | — |

**The longitudinal research (§6, items 3–5) starts in phase 2**, because it only needs the logs. **Logging telemetry from day one is the single most important decision:** it's cheap now and unrecoverable later.

---

## 8. Honest risks

- **Feedback scarcity.** Learning only from external anchors means quiet weeks give little to train on. That's fine: memory-only nights are a feature.
- **E2B may be too weak** for some jobs: compaction, extraction, generating useful self-play. Measure first (phase 1). The nightly pass can borrow a bigger model (Qwen-7B fits at night) while E2B does the daytime work.
- **The gate will be Goodharted eventually.** Rotation, decoys, a monthly vault exam and your spot checks slow that down. They don't remove it.
- **Slow drift below every threshold.** The cumulative budget and the monthly reset test are the defences. The right numbers are unknown until we have data.
- **GPU contention with research is the real day-to-day cost.** Expect to run Ember in polite mode often.
- **Gemma-4's unusual architecture** (per-layer embeddings, KV sharing) may break `torch.compile`, some PEFT targets and naive layer surgery. That's a known cost, and also the source of research idea 2.
- **One host.** A deep compromise of paulpc defeats the frozen core. The Mac mirror makes tampering detectable, not impossible.
- **Overclaiming.** A persistent, self-describing system will *sound* like someone. The morning report labels its self-descriptions as reports, not evidence, for a reason.

---

## 9. Sources

Verification status as reported by the memo agents. "Verified" means found by web search, often at abstract level only. Before citing externally, read the papers.

**Verified:**
- Sleep-time Compute (Lin et al. 2025), arXiv 2504.13171.
- Voyager, 2305.16291.
- STaR, 2203.14465.
- Generative Agents, 2304.03442.
- MemGPT, 2310.08560.
- A-Mem, 2502.12110.
- Zep/Graphiti, 2501.13956.
- Mem0, 2504.19413 (the authors' own numbers).
- Ovadia et al. RAG vs fine-tuning, 2312.05934.
- Gekhman et al., 2405.05904.
- MEMIT, 2210.07229.
- LoRA Learns Less and Forgets Less, 2405.09673.
- Curse of Recursion, 2305.17493, and Shumailov et al., *Nature* 631 (2024).
- 2404.05090 (on mixing real data; check the title).
- TIES-Merging, 2306.01708.
- McClelland et al. 1995 (complementary learning systems).
- Deep Generative Replay, 1705.08690.
- Kadavath et al., 2207.05221.
- Semantic entropy, Farquhar et al., *Nature* 630 (2024).
- Azaria & Mitchell, 2304.13734.
- Binder et al. "Looking Inward", 2410.13787.
- Lindsey (Anthropic) introspection, 2601.01828 (uncertain).
- Lederman & Mahowald, 2603.05414.
- Sleeper Agents, 2401.05566.
- Robust-unlearning evaluation, 2402.16835.
- Unlearning failure via quantisation, 2410.16454.
- Greshake et al. indirect injection, 2302.12173.
- Perdomo et al. performative prediction, 2002.06673.
- Oudeyer & Kaplan 2007.
- Learned depth routing:
  - FlexiDepth, 2503.23798;
  - GateSkip, 2510.13876.
- "Language Models Need Sleep" (Behrouz et al.), 2606.03979. Prior art for sleep-as-distillation; check before claiming novelty on §6 item 7.

**Unverified (from memory):**
- Speculative decoding, 2211.17192.
- Medusa, 2401.10774.
- EAGLE, 2401.15077.
- S-LoRA, 2311.03285.
- Punica, 2310.18547.
- LoraHub, 2307.13269.
- Mixture of LoRA experts, 2404.13628.
- LLaMA Pro, 2401.02415.
- SOLAR, 2312.15166.
- LayerSkip, 2404.16710.
- Mixture-of-Depths, 2404.02258.
- DARE, O-LoRA, Net2Net, SISA unlearning, self-rewarding LMs, ReST.
- The spaced-repetition literature.
