# The mathematics of a metacognition adapter

*Written 2026-12-20 by a maths subagent for the adapter plan (`Claude/metacognition-adapter-plan.md`). Lightly edited. Speculative sections are marked.*

## A. What the "access gap" is, formally

**Variables:** input $X$; public transcript $T$ (input plus committed answer); hidden states $H$; self-signal $z=f(H)$ (e.g. mean log-prob); correctness $y$; report $r$.

**A1. Privilege is computational, not Shannon.** In a deterministic model $H$ is a function of $T$ and the weights. An outsider with the weights and unlimited compute therefore has $I(H;y\mid T)=0$. What we measure is information that is *cheap for the model and expensive for an outsider*. The tool for that is usable ($\mathcal V$-)information (Xu et al. 2020):
$$I_{\mathcal V}(A\to y)=H_{\mathcal V}(y\mid\varnothing)-H_{\mathcal V}(y\mid A),$$
estimated as the drop in cross-fitted log-loss.

- **Privileged Access Index:** $\mathrm{PAI}(S)=H_{\mathcal V}(y\mid \phi_{\mathcal O}(T))-H_{\mathcal V}(y\mid \phi_{\mathcal O}(T),S)$ in nats, for an outsider class $\mathcal O$ that reads only $T$. AUROC version: $\Delta\mathrm{AUC}$.
- **Crossed design** (cancels capability): $\Delta_{\text{self}}=\tfrac12[(\mathrm{PAI}_{A\to y_A}-\mathrm{PAI}_{B\to y_A})+(\mathrm{PAI}_{B\to y_B}-\mathrm{PAI}_{A\to y_B})]$.

**A2. The gap.**
- Report access $\mathrm{RAI}=\mathrm{PAI}(r)$.
- Gap $G=\mathrm{PAI}(z)-\mathrm{PAI}(r)$.
- Efficiency $\eta=\mathrm{PAI}(r)/\mathrm{PAI}(H)$.

Today's data give $\eta\approx 0$. E1f says $r$ is close to $\sigma(T)$-measurable: the report is a *public* statistic.

**A3. A faithful report is causal.** Intervene on the carrier of $z$ at report time only (answer committed, so $T$ and $y$ are fixed). Define:
- $\beta_{\text{obs}}=\mathrm{Cov}(r,z)/\mathrm{Var}(z)$;
- $\beta_{\text{do}}=\partial_{z'}\mathbb E[r\mid\mathrm{do}(z{=}z'),T]$;
- specificity $s=1-\mathbb E|r(\mathrm{do}(u))-r|/\mathbb E|r(\mathrm{do}(v))-r|$, for a nuisance direction $u$ of matched norm.

**Faithfulness Index** $\mathrm{FI}=\min(\kappa,1/\kappa)\cdot s$, with $\kappa=\beta_{\text{do}}/\beta_{\text{obs}}$.
- Shortcut reporter: FI ≈ 0 (κ ≈ 0).
- Confabulator: FI ≈ 0 (s ≈ 0).
- Faithful reporter: FI → 1.

FI must be measured on **intervention mechanisms held out of training** (e.g. patching when training used steering).

**A4. Beyond-$z$.** $\mathrm{PAI}(c\mid z)$. An adapter that only re-derives mean log-prob is useful but scientifically trivial.

## B. Objectives and limits

- **B1. Residual boosting on a frozen outsider.** $\mathcal L_{\text{RB}}=\mathrm{BCE}(y,\sigma(g_{\mathcal O}(T)+a_\theta(c)))$. The gradient comes only from the outsider's residual, so the adapter maximises $I(c;y\mid g_{\mathcal O}(T))$. This blocks difficulty-cue learning, and it is only as good as the outsider is strong.
- **B2. Information bottleneck.** $c=Wh\in\mathbb R^k$, $k\le4$, with a VIB penalty.
  - It does **not** kill single-direction shortcuts.
  - It makes the channel small enough to intervene on exhaustively, which makes FI cheap.
- **B3. Interventional training.**
$$\mathcal L_{\text{do}}=\sum_\alpha\ell(r(h+\alpha v),\hat p(h+\alpha v))+\lambda\sum_u\Vert r(h+\alpha u)-r(h)\Vert^2,$$
  with the ground truth $\hat p$ *re-measured* under each intervention. The nuisance set includes the class-mean direction $\mu_+-\mu_-$, which is exactly A1's failure. Add LEACE erasure (Belrose et al. 2023) of the shortcut direction.
- **B4. Invariance** (V-REx/IRM) across task families, plus a task-identity probe on $c$.
  - Invariance penalties often don't beat ERM (Gulrajani & Lopez-Paz 2021), so leave-family-out evaluation is the real test.
- **B5. Limits on any self-report.**
  1. **Data processing:** $\mathrm{PAI}(r)\le\mathrm{PAI}(H)$. The adapter closes the gap; it can't exceed the states.
  2. **Lawvere's fixed-point theorem:** no exact, total, deterministic self-predictor exists over behaviour that depends on the prediction (the contrarian diagonal).
     - Retrospective reports about committed answers are unaffected.
     - Prospective ones must be fixed points $r^*=P(y\mid x,r^*)$. These exist for probabilistic reports (Kakutani; reflective oracles, Fallenstein–Taylor–Christiano 2015): probability escapes the diagonal.
     - Measurable: the reflective consistency gap $|r-P(y\mid x,r)|$.
  3. **Kleene and Rice:** self-access is possible; total semantic self-knowledge isn't. The adapter is bounded to finite-horizon statistical self-properties.
  4. **Rank–nullity** (SheafMind's ker μ ≠ 0): any $k$-dimensional self-model leaves causally active state unreported. Measurable: $\mathrm{PAI}(H\mid c)$.
  5. **Conant–Ashby good regulator:** train through a *control* objective (abstain or escalate at a fixed checking cost). The optimum forces $c$ to be a sufficient statistic of the error process.

## C. Dynamics: where a monitor lives in Huginn

- **C1. Linear regime.** Near the fixed point, $\delta_k\approx J^k\delta_0$ with $\rho\approx0.87$: half-life about 5 steps, $\rho^{64}\approx10^{-4}$. Linear-mode information is gone by about 50 steps at bf16.
- **C2. Monitor coordinates.** Modal amplitudes $a_{j,k}=w_j^\top\delta_k=\lambda_j^k a_{j,0}$ give:
  - **a clock:** $\log|a_1/a_2|$ is linear in $k$, and a complex pair's phase advances θ per step;
  - **parity:** negative-real modes give k mod 2 (test K = 8, 9, 64, 65);
  - **unfinishedness:** $m_k=\log\Vert x_{k+1}-x_k\Vert$ has slope $\log\rho$, and departure from it means still deciding.

  Prediction: C2's effort report is faithful only if it depends on these.
- **C3. Self-model as a joint fixed point.** $u_{k+1}=F(u_k,e,m_k)$, $m_{k+1}=(1-\varepsilon)m_k+\varepsilon g(u_k)$. The monitor is a slow mode (singular perturbation). It is unique if the joint spectral radius is below 1.
- **C4. Precision weighting.** $u_{k+1}=u_k-\eta\Pi(m)\epsilon_k$ with $\Pi^*=\mathbb E[\epsilon\epsilon^\top]^{-1}$. A monitor that sets precision *is* a self-model of its own error variance, so confidence becomes a variable the dynamics use.

## D. The big picture (SPECULATIVE)

| Theory | What it says about the adapter | One computable quantity |
|---|---|---|
| IIT 4.0 / Kleiner–Tull | Nothing changes: Φ belongs to the hardware's causal structure | Gaussian geometric Φ of linearised Huginn vs its unrolled twin (a software proxy) |
| Unfolding argument (Doerig et al. 2019) | All our measures (FI, PAI) are invariant under unrolling. We test functionalist theories, not causal-structure ones | Verify invariance numerically on Huginn and its twin |
| Higher-order theories | The adapter *builds* higher-order states. It counts only if they are *about* the first-order state | FI is that criterion |
| Global workspace (low-rank broadcast) | Feeding $c$ back makes a mini-workspace. Ignition needs a self-exciting loop | Availability spectrum (held-out tasks that $c$ improves); hysteresis on ramped injection |
| Yoneda / category theory | A faithful report is a faithful functor, injective on hom-sets | Fraction of probe-distinguishable pairs that reports distinguish; Gromov–Wasserstein between similarity structures |
| Sheaves / cohomology | Faithfulness bounded by how far layerwise self-estimates glue; $H^1\neq0$ means dissociation | Sheaf-Laplacian energy of layerwise confidence probes vs FI (a fresh prediction; the old SheafMind evidence was invalid) |
| Information geometry | A faithful report depends on reparameterisation-invariant quantities | Temperature-rescale logits at report time; AUROC should not change |

**What a physics-integrated theory would need (most speculative).**
1. An intrinsic coarse-graining (the grain problem: causal emergence, Markov blankets).
2. A role for **computational cost**. Conjecture: consciousness-relevant access is information cheap for the system's own control loop and expensive for any outside system.
   - Computable now: **privilege in FLOPs**, the outsider compute needed to match the self-signal.

## E. Five adapters

1. **E1. Residual-boosted bottleneck reporter** (build first).
   - Loss: BCE on $\sigma(g_{\mathcal O}(T)+a(c))$ + VIB with $k=2$, then a LoRA verbaliser.
   - Falsifier: run on model B's states, where it must fall to outsider level; and beat shuffles within difficulty bins.
   - Success: held-out family ΔAUC ≥ 0.05, CI > 0; $\rho(r,z\mid T)\ge0.3$; report $\mathrm{PAI}(c\mid z)$.
2. **E2. Intervention-trained reporter.**
   - Loss: $\mathcal L_{\text{do}}$, with re-measured resampled accuracy as the target.
   - Falsifier: FI on a held-out mechanism.
   - Success: κ ∈ [0.7, 1.3] and s ≥ 0.8.
3. **E3. Invariant readout.**
   - Loss: V-REx over ≥ 4 families, plus gradient reversal on task identity.
   - Success: leave-one-family-out ≥ 70% of in-distribution.
4. **E4. Content-naming with erasure.**
   - Loss: InfoNCE over a 1,000-word vocabulary, trained on LEACE-erased inputs.
   - Falsifiers: the shared direction alone must give "nothing" ≥ 90% of the time, and the adapter must beat a logit-lens baseline.
   - Success: top-5 ≥ 30% on unseen concepts.
5. **E5. Huginn modal monitor plus halting.**
   - Inputs: projections onto the left eigenvectors of $J$ and the trajectory of $m_k$.
   - Success: $R^2\ge0.5$ for $K\le32$; parity above chance; verbal effort vs K Spearman ≥ 0.3 at matched answers; halting saves ≥ 30% of steps.

**Order:** E1 → E2 → E5 → E4 → E3. Write any positive result as "meets indicator X under theory Y", never as a consciousness claim.
