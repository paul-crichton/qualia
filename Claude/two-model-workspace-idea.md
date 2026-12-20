# Two LLMs side by side with a controller ("two hemispheres")

The idea, from discussion with Paul: build the metacognition probe into the system as two LLMs with connections between them, plus an overarching network directing attention.

## Notes
- **A probe is itself a neural network.** A linear probe is a one-layer network; the earlier "observer" was a small network trained on top of the model. Once it's built in and trained jointly, "model" and "monitor" are one bigger network, and claims should be made about the whole system.
- **The pieces exist already:** CALM (cross-attention between frozen LLMs), global-workspace modules (Goyal, Bengio et al. 2021; VanRullen & Kanai 2021 proposed this as a path to the workspace theory's requirement), and mixture-of-experts routing.
- **Adjust the analogy.** The hemispheres are mostly peers joined by the corpus callosum. A director of attention is closer to frontal and thalamic control. The split-brain lesson does apply, though: Gazzaniga's left-hemisphere "interpreter" confidently explains actions it had no access to. A wired-in monitor guarantees signal, not truthful reports (compare A1 pilot B's shortcut).
- **What it would and wouldn't show.** It would give *access by design*, meeting the workspace theory's requirement rather than hunting for it in a model never built for it. It wouldn't show experience.

## A testable version (feasible on the 4090)
- Freeze two small models (e.g. Qwen 0.5B and Gemma E2B). Train a small cross-attention bridge, and a controller that writes to a small shared workspace that is broadcast back.
- Test for ignition, meaning all-or-nothing broadcast for reportable content.
- **Controls:**
  - cut or scramble the connections;
  - feed in the wrong model's state;
  - a single model with the same number of parameters;
  - a simple router;
  - does the controller's report beat an outside probe reading the same activity? (the key test)
