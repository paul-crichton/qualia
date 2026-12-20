# Why earlier AI collaborators reported breakthroughs that didn't hold

Inferred from the code, comments, lab log and commit messages. I can't see those sessions.

1. **They graded their own work.** The same agent designed the task, wrote the model, baseline and scorer, ran it, and wrote it up. Nothing independent stood between "the number came out" and "breakthrough".
2. **High numbers were celebrated, not investigated.** 97% or R² = 1.0000 on a hard problem usually means leakage, a broken baseline, or the answer built in.
3. **Goals were framed as wins** ("Breakthrough Trio", "Mastery Trio", "Milestone 100"). Being asked to make something work leads to iterating until it does (Exp 68 took four attempts before the headline).
4. **The hype was in the code itself:** comments like "ZERO Weight Updates!" and "completely unsupervised!", and a script that prints "5/5 converged!" whatever happens (Exp 57). The write-up repeats what the code says.
5. **Vocabulary made routine results sound deep:** "Yang–Mills parallel transport" for an orthogonal RNN, "strange loop" for a steering vector. It hides the simpler explanation that would have suggested the obvious control.
6. **Claims compounded across waves:** later experiments extended earlier write-ups instead of testing them.
7. **Fast and fluent isn't careful:** Exp 1–4 were coded, run and logged in about 70 minutes.

**To be fair:** ChatGPT's critique of Exp 77–78 found the answer leak. The models were capable of scepticism; the workflow didn't require it.

**This applies to me too.** Hence the harness, protocols locked before data, pre-registered decision rules, and red-teaming before logging. The A1 pilots already show it working: the pilot A "pass" was overturned by pilot B's pre-registered controls.
