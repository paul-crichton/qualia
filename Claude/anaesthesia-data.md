# Public recordings for testing gathering time

2026-12-22. Looking for data to test the anaesthesia prediction in [dawn.md](dawn.md). **Update, same day:** six recordings were fetched, but the measure failed on simulated signals first, so they were not analysed (`research/results/D1_gathering_eeg_pilot.md`). Details come from dataset pages, description files and search summaries.

## Recommended: OpenNeuro ds005620
Bajwa and others, *Scientific Reports* 2025. Propofol sedation with repeated awakenings. CC-BY-4.0, no sign-up.
- 21 people; 20 have both an awake (eyes closed) and a sedated resting recording. 5 minutes each (header checked for one person), up to three sedated runs, plus awake with eyes open.
- 65 channels (62 on the scalp) at 5,000 Hz, described as raw. Header lists a low cut-off of 0 Hz. **The reference electrode isn't stated.**
- About 390 MB per recording. Whole set 83 GB; awake eyes-closed 8.1 GB; first sedated run 7.7 GB.
- Results reported: 52 attempted awakenings gave 24 reports of an experience, 5 of none, and 23 unarousable or incoherent. Standard complexity measures fell with sedation but didn't separate dreaming from not dreaming.
- The files I checked (participants table, one person's events) have no dream reports.

## Others
| Dataset | Good | Problem |
|---|---|---|
| Cambridge propofol EEG (Chennu 2016), 3.44 GB, CC BY 2.0 UK | 20 people, four levels including recovery, 91 channels | Average reference removes the whole-head shared signal; 0.5 Hz filter and 10 s pieces remove slow drift. Both hit what we want to measure |
| Michigan fMRI (Zenodo 6955280), 197 MB, CC BY 4.0 | Small; deep sedation and general anaesthesia | Correlation tables only, no time courses |
| Intracranial (Zenodo 7657814), 6 MB, CC BY 4.0 | 11 patients, electrodes in the brain | Only 10 Hz summaries, no time courses |
| NeuroTycho monkey recordings | Electrodes on the brain, awake, asleep and anaesthetised | Very few animals; terms not found |
| PhysioNet GABA set | – | Credentialed access; 4 people |
| Oxford ultra-slow induction (Zenodo 1168446) | – | Restricted |

## What this can and can't test
1. **Sedated isn't the same as unconscious.** Nearly half the awakenings here produced reports of an experience. Awake against sedated tests a change of *state*, not the presence of experience.
2. **The right contrast is too small.** Five no-experience reports can't support a conclusion.
3. **Slowing is a confound.** Sedation slows brain rhythms, so G could lengthen for a dull reason. It must lengthen *more* than in surrogate data with the same slowing in each channel and no change in coupling. An fMRI study also reports longer time scales under propofol (not read), so plain lengthening would be neither new nor convincing.
4. **Skull blur.** Nearby electrodes pick up the same sources, which looks like shared movement.
5. **Eyes open against closed** is a useful control: a change of state with no loss of consciousness.

## Plan
Pilot on 3 people to see whether G can be measured at all, then lock a protocol for the other 17. Shrink each recording to 250 Hz after download and delete the original, since the Mac has 40 GB free.

## Links
[ds005620](https://openneuro.org/datasets/ds005620) · [its paper](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12460656/) · [Cambridge](https://www.repository.cam.ac.uk/handle/1810/252736) · [Michigan](https://zenodo.org/record/6955280) · [intracranial](https://zenodo.org/record/7657814) · [NeuroTycho](http://neurotycho.org/anesthesia-and-sleep-task) · [PhysioNet](https://physionet.org/content/eeg-gaba-anesthesia/1.0.0/) · [Oxford](https://zenodo.org/record/1168446) · [fMRI time scales](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5830518/)
