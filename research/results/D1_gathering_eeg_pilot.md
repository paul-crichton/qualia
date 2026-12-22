# D1 pilot: can gathering time be measured from scalp EEG?

2026-12-22. **Answer: not with the three measures I built.** All failed on simulated signals where the right answer was known. **None was applied to a real person.** This is a pilot, not a locked protocol.

## In plain words
[Dawn](../../Claude/dawn.md) says a mind acts as one only after a "gathering time". I wanted to see whether that lengthens under sedation. Before looking at any real brain, I made fake brain signals with a known gathering time and asked whether my ruler could read it. It couldn't.

## What was tried
62 simulated electrodes, 5 minutes, with skull blur and a shared reference signal.

| Measure | Result |
|---|---|
| **1. Phase of the 8–12 Hz rhythm** (`d1_measure.py`) | Raw electrodes said "one" at 0.05 s when the truth was 5 s: that is blur and the reference. Removing the blur also removed the signal, and coupling became invisible |
| **2. Strength of the rhythm, after local subtraction** (`d1_envelope.py`) | Some sharing visible, but blur alone gave 0.10, and strong coupling (0.15–0.17) wasn't above medium-strong (0.19–0.22). One simulation per case |
| **3. Same, far-apart electrodes only** (`d1_far.py`), pass rules set first, 10 simulated people per case | (a) no false sharing: **failed**; slowed rhythms with no coupling drifted up. (b) told from no coupling: medium 7/10 (**failed**, needed 9), strong 10/10. (c) timing: **failed**, 0/10 |

Measure 3 can detect that strong sharing *exists*. It can't say *how long it takes*, which is the whole question. It also reads slowing as a little sharing, and sedation slows rhythms, so it would lean toward the answer I was hoping for.

## Why
- Scalp electrodes see blurred mixtures. Blur looks like instant togetherness.
- Subtracting neighbours removes blur, and with it whatever neighbours truly share.
- The strength of a rhythm can only be estimated noisily over short windows, which is where the timing information sits.
- Even a perfect measure couldn't separate parts that pull each other together from parts pushed by one common source, such as drowsiness.

## What this does and doesn't show
- It says nothing about brains, sedation or Dawn.
- It doesn't show that scalp EEG can never do this. Fitting a full model of the sources might. I'd want that to pass the same simulated test first.
- A real test needs electrodes *in or on* the brain, or a system whose insides we can read exactly.

## Data
Six recordings from OpenNeuro ds005620 (CC-BY-4.0; Bajwa et al. 2025): awake and first sedated run for sub-1010, 1016 and 1017. Kept at 250 Hz in `research/runs/D1_gathering/` (not in git). **They have not been analysed**, so they are still clean for a later test. 62 of the 65 channels are scalp electrodes; the others record eyes and muscle.
