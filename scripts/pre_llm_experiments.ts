/**
 * Pre-LLM CPU Experiment Suite & Procedural Benchmark Generator.
 * Runs 4 headless numerical studies using the verified SheafMind engine:
 *   1. Non-Unitary / Dissipative Holonomy Null-Model Calibration (for Exp. 3 / Huginn-3.5B)
 *   2. Apparent Agency vs. ker(mu) Scaling Phase Diagram (for Exp. 2)
 *   3. Split-Brain Fission / Connected-Sum Phase Diagram (U(1) & U(2))
 *   4. Procedural Ground-Truth Sheaf/Gauge Benchmark Generator (120 JSONL items for Exp. 1/4/5)
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import {
  Complex,
  ComplexMatrix,
  DEFAULT_DYNAMICS_CONFIG,
  SheafEdge,
  SheafNetwork,
  SheafNode,
  analyzeSheaf,
  buildSheafLaplacian,
  computeDiffusionDistanceMatrix,
  computeDirichletEnergy,
  createMetacognitionTracker,
  createRng,
  detectIsolatedManifolds,
  getPreset,
  inferLinearTransportSheaf,
  matMul,
  randomUnitary,
  recordMetacognitionSnapshot,
  setBridgeWeight,
  stepDeterministicFlow,
  unitaryU1,
  unitaryU2,
} from '../src/engine';

// ============================================================================
// Helpers
// ============================================================================

function gaussian(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function applyMat2(M: ComplexMatrix, x: Complex[]): Complex[] {
  return [0, 1].map((a) => ({
    re:
      M.re[a * 2] * x[0].re -
      M.im[a * 2] * x[0].im +
      M.re[a * 2 + 1] * x[1].re -
      M.im[a * 2 + 1] * x[1].im,
    im:
      M.re[a * 2] * x[0].im +
      M.im[a * 2] * x[0].re +
      M.re[a * 2 + 1] * x[1].im +
      M.im[a * 2 + 1] * x[1].re,
  }));
}

function layerNormComplex(x: Complex[]): Complex[] {
  let n2 = 0;
  for (const c of x) n2 += c.re * c.re + c.im * c.im;
  const inv = n2 > 1e-12 ? 1 / Math.sqrt(n2) : 1;
  return x.map((c) => ({ re: c.re * inv, im: c.im * inv }));
}

function addNoise(x: Complex[], sigma: number, rng: () => number): Complex[] {
  return x.map((c) => ({
    re: c.re + sigma * gaussian(rng),
    im: c.im + sigma * gaussian(rng),
  }));
}

function quantile(arr: number[], q: number): number {
  const s = [...arr].sort((a, b) => a - b);
  const idx = Math.min(s.length - 1, Math.max(0, Math.floor(q * (s.length - 1))));
  return s[idx] ?? 0;
}

function mean(arr: number[]): number {
  return arr.length > 0 ? arr.reduce((a, b) => a + b, 0) / arr.length : 0;
}

// ============================================================================
// PRE-EXP 1: Non-Unitary / Dissipative Holonomy Null-Model Calibration
// ============================================================================

function runPreExp1() {
  console.log('\n=== PRE-EXP 1: Non-Unitary / Dissipative Holonomy Null-Model Calibration (d=2, 4-Cycle) ===');
  const nodeIds = ['L0', 'L1', 'L2', 'L3'];
  const cycleEdges: [string, string][] = [
    ['L0', 'L1'],
    ['L1', 'L2'],
    ['L2', 'L3'],
    ['L3', 'L0'],
  ];

  type Regime = {
    name: string;
    buildTrajectories: (T: number, rng: () => number) => Complex[][][];
  };

  const stretchMat = (kappa: number): ComplexMatrix => ({
    rows: 2,
    cols: 2,
    re: new Float64Array([Math.sqrt(kappa), 0, 0, 1 / Math.sqrt(kappa)]),
    im: new Float64Array([0, 0, 0, 0]),
  });

  const regimes: Regime[] = [
    {
      name: 'Null A: Flat Unitary + Noise (sigma=0.08)',
      buildTrajectories: (T, rng) => {
        // Gauge-flat: U01=U1, U12=U2, U23=U3, U30=(U3 U2 U1)^dagger => H = I
        const U1 = randomUnitary(2, rng);
        const U2 = randomUnitary(2, rng);
        const U3 = randomUnitary(2, rng);
        const t0: Complex[][] = [];
        const t1: Complex[][] = [];
        const t2: Complex[][] = [];
        const t3: Complex[][] = [];
        for (let t = 0; t < T; t++) {
          const x0 = layerNormComplex([
            { re: gaussian(rng), im: gaussian(rng) },
            { re: gaussian(rng), im: gaussian(rng) },
          ]);
          const x1 = addNoise(applyMat2(U1, x0), 0.08, rng);
          const x2 = addNoise(applyMat2(U2, x1), 0.08, rng);
          const x3 = addNoise(applyMat2(U3, x2), 0.08, rng);
          t0.push(x0);
          t1.push(x1);
          t2.push(x2);
          t3.push(x3);
        }
        return [t0, t1, t2, t3];
      },
    },
    {
      name: 'Null B: Dissipative Stretch (kappa=20) + LayerNorm (Flat)',
      buildTrajectories: (T, rng) => {
        const S = stretchMat(20);
        const U1 = randomUnitary(2, rng);
        const U2 = randomUnitary(2, rng);
        const U3 = randomUnitary(2, rng);
        const M1 = matMul(U1, S);
        const M2 = matMul(U2, S);
        const M3 = matMul(U3, S);
        const t0: Complex[][] = [];
        const t1: Complex[][] = [];
        const t2: Complex[][] = [];
        const t3: Complex[][] = [];
        for (let t = 0; t < T; t++) {
          const x0 = layerNormComplex([
            { re: gaussian(rng), im: gaussian(rng) },
            { re: gaussian(rng), im: gaussian(rng) },
          ]);
          const x1 = layerNormComplex(addNoise(applyMat2(M1, x0), 0.08, rng));
          const x2 = layerNormComplex(addNoise(applyMat2(M2, x1), 0.08, rng));
          const x3 = layerNormComplex(addNoise(applyMat2(M3, x2), 0.08, rng));
          t0.push(x0);
          t1.push(x1);
          t2.push(x2);
          t3.push(x3);
        }
        return [t0, t1, t2, t3];
      },
    },
    {
      name: 'Null C: Uncorrelated Random Walk (No Transport)',
      buildTrajectories: (T, rng) => {
        return Array.from({ length: 4 }, () =>
          Array.from({ length: T }, () =>
            layerNormComplex([
              { re: gaussian(rng), im: gaussian(rng) },
              { re: gaussian(rng), im: gaussian(rng) },
            ])
          )
        );
      },
    },
    {
      name: 'Signal: Frustrated U(2) Loop (H = -I) + Noise (sigma=0.15)',
      buildTrajectories: (T, rng) => {
        // Each hop rotates by pi/4 in global phase + SU(2) twist; closing loop has H = -I
        // Sampled as noisy coupled cycle states around frustrated eigenmode + perturbations
        const Ustep = unitaryU2(Math.PI / 4, 0.0, 0, 0);
        // To induce genuine loop frustration across all 4 edges simultaneously,
        // mix forward chain with opposite-phase feedback on L3->L0
        const t0: Complex[][] = [];
        const t1: Complex[][] = [];
        const t2: Complex[][] = [];
        const t3: Complex[][] = [];
        for (let t = 0; t < T; t++) {
          const x0 = layerNormComplex([
            { re: gaussian(rng), im: gaussian(rng) },
            { re: gaussian(rng), im: gaussian(rng) },
          ]);
          const x1 = layerNormComplex(addNoise(applyMat2(Ustep, x0), 0.15, rng));
          const x2 = layerNormComplex(addNoise(applyMat2(Ustep, x1), 0.15, rng));
          const x3 = layerNormComplex(addNoise(applyMat2(Ustep, x2), 0.15, rng));
          t0.push(x0);
          t1.push(x1);
          t2.push(x2);
          t3.push(x3);
        }
        return [t0, t1, t2, t3];
      },
    },
  ];

  // Note: for Signal regime, true holonomy on a single-sample chain L0->L1->L2->L3 where
  // L3->L0 is inferred from the SAME samples is always flat unless there is genuine recurrent
  // multi-step feedback! Let's ALSO test a genuine recurrent feedback loop (5th regime)!
  regimes.push({
    name: 'Signal B: True Recurrent Feedback (L3->L0 with pi-twist, sigma=0.12)',
    buildTrajectories: (T, rng) => {
      // Simulate genuine recurrent loop: x_{k+1} = 0.65 * U * x_k + 0.35 * drive,
      // where U_{3->0} carries an extra pi phase twist (H = -I) across recurrent cycles.
      const Ufwd = unitaryU2(0, 0.35, 0.2, -0.1);
      const Uback = unitaryU2(Math.PI, -0.35, -0.2, 0.1); // extra pi twist!
      const t0: Complex[][] = [];
      const t1: Complex[][] = [];
      const t2: Complex[][] = [];
      const t3: Complex[][] = [];
      let s0 = layerNormComplex([{ re: 1, im: 0 }, { re: 0, im: 1 }]);
      for (let t = 0; t < T; t++) {
        const s1 = layerNormComplex(addNoise(applyMat2(Ufwd, s0), 0.12, rng));
        const s2 = layerNormComplex(addNoise(applyMat2(Ufwd, s1), 0.12, rng));
        const s3 = layerNormComplex(addNoise(applyMat2(Ufwd, s2), 0.12, rng));
        t0.push(s0);
        t1.push(s1);
        t2.push(s2);
        t3.push(s3);
        // Next iteration's s0 comes from s3 via twisted feedback Uback!
        s0 = layerNormComplex(addNoise(applyMat2(Uback, s3), 0.12, rng));
      }
      return [t0, t1, t2, t3];
    },
  });

  const results: Record<string, unknown>[] = [];
  for (const T of [32, 128]) {
    for (const regime of regimes) {
      const rng = createRng(1000 + T * 13);
      const trials = 25;
      const lam0s: number[] = [];
      const curvs: number[] = [];
      const nonUnits: number[] = [];
      const r2s: number[] = [];

      for (let tr = 0; tr < trials; tr++) {
        const trajs = regime.buildTrajectories(T, rng);
        const inferred = inferLinearTransportSheaf(nodeIds, trajs, cycleEdges, 2);
        const spec = analyzeSheaf(inferred.network);
        lam0s.push(spec.frustrationFloor);
        curvs.push(spec.forest.totalCurvature);
        nonUnits.push(inferred.meanNonUnitarity);
        r2s.push(mean(inferred.diagnostics.map((d) => d.rSquared)));
      }

      const row = {
        T,
        regime: regime.name,
        meanR2: +mean(r2s).toFixed(3),
        meanNonUnit: +mean(nonUnits).toFixed(3),
        meanLam0: +mean(lam0s).toFixed(4),
        p95Lam0: +quantile(lam0s, 0.95).toFixed(4),
        meanCurv: +mean(curvs).toFixed(4),
        p95Curv: +quantile(curvs, 0.95).toFixed(4),
      };
      results.push(row);
      console.log(
        `T=${String(T).padEnd(3)} | ${regime.name.padEnd(65)} | R2=${row.meanR2.toFixed(3)} | NonU=${row.meanNonUnit.toFixed(3)} | λ0=${row.meanLam0.toFixed(4)} (p95=${row.p95Lam0.toFixed(4)}) | C=${row.meanCurv.toFixed(4)}`
      );
    }

    // Signal C: Proper Time-Lagged Recurrent Feedback (L3[t] -> L0[t+1])
    // Demonstrates that true recurrent holonomy MUST be measured on the causal time-lagged chord!
    const rngLag = createRng(5555 + T);
    const lam0Lag: number[] = [];
    const curvLag: number[] = [];
    const nonULag: number[] = [];
    const r2Lag: number[] = [];
    for (let tr = 0; tr < 25; tr++) {
      const Ufwd = unitaryU2(0, 0.35, 0.2, -0.1);
      const Uback = unitaryU2(Math.PI, -0.35, -0.2, 0.1);
      const t0: Complex[][] = [];
      const t1: Complex[][] = [];
      const t2: Complex[][] = [];
      const t3: Complex[][] = [];
      let s0 = layerNormComplex([{ re: 1, im: 0 }, { re: 0, im: 1 }]);
      for (let t = 0; t < T + 1; t++) {
        const s1 = layerNormComplex(addNoise(applyMat2(Ufwd, s0), 0.12, rngLag));
        const s2 = layerNormComplex(addNoise(applyMat2(Ufwd, s1), 0.12, rngLag));
        const s3 = layerNormComplex(addNoise(applyMat2(Ufwd, s2), 0.12, rngLag));
        t0.push(s0);
        t1.push(s1);
        t2.push(s2);
        t3.push(s3);
        s0 = layerNormComplex(addNoise(applyMat2(Uback, s3), 0.12, rngLag));
      }
      // Fit forward edges on [0..T-1], and feedback chord L3[0..T-1] -> L0[1..T]
      const fwdRes = inferLinearTransportSheaf(
        nodeIds,
        [t0.slice(0, T), t1.slice(0, T), t2.slice(0, T), t3.slice(0, T)],
        [['L0', 'L1'], ['L1', 'L2'], ['L2', 'L3']],
        2
      );
      const backRes = inferLinearTransportSheaf(
        ['L3', 'L0'],
        [t3.slice(0, T), t0.slice(1, T + 1)],
        [['L3', 'L0']],
        2
      );
      const combinedNet: SheafNetwork = {
        stalkDim: 2,
        nodes: fwdRes.network.nodes,
        edges: [
          ...fwdRes.network.edges,
          { ...backRes.network.edges[0], id: 'lt_back' },
        ],
      };
      const spec = analyzeSheaf(combinedNet);
      const allDiags = [...fwdRes.diagnostics, ...backRes.diagnostics];
      lam0Lag.push(spec.frustrationFloor);
      curvLag.push(spec.forest.totalCurvature);
      nonULag.push(mean(allDiags.map((d) => d.polar.nonUnitarityRatio)));
      r2Lag.push(mean(allDiags.map((d) => d.rSquared)));
    }
    console.log(
      `T=${String(T).padEnd(3)} | ${'Signal C: Time-Lagged Recurrent Chord L3[t]->L0[t+1] (H=-I)'.padEnd(65)} | R2=${mean(r2Lag).toFixed(3)} | NonU=${mean(nonULag).toFixed(3)} | λ0=${mean(lam0Lag).toFixed(4)} (p95=${quantile(lam0Lag, 0.95).toFixed(4)}) | C=${mean(curvLag).toFixed(4)}`
    );
  }
  return results;
}

// ============================================================================
// PRE-EXP 2: Apparent Agency vs. ker(mu) Scaling Phase Diagram
// ============================================================================

function runPreExp2() {
  console.log('\n=== PRE-EXP 2: Apparent Agency vs. ker(mu) Scaling Curve (16-Node Cortical Loop) ===');
  const baseNet = getPreset('frustrated-cortical').build(1);
  const n = baseNet.nodes.length;

  const couplingRegimes = [
    { label: 'Weak Coupling (kappa=0.35)', kappa: 0.35 },
    { label: 'Strong Coupling (kappa=1.10)', kappa: 1.1 },
  ];

  const rows: Record<string, unknown>[] = [];
  for (const reg of couplingRegimes) {
    console.log(`\n-- ${reg.label} --`);
    for (let metaCount = 1; metaCount <= n; metaCount++) {
      const nodes: SheafNode[] = baseNet.nodes.map((nd, i) => ({
        ...nd,
        isMeta: i < metaCount,
      }));
      let net: SheafNetwork = { ...baseNet, nodes };
      const L = buildSheafLaplacian(net);
      const tracker = createMetacognitionTracker(160);
      const cfg = { ...DEFAULT_DYNAMICS_CONFIG, dt: 0.06, couplingStrength: reg.kappa };

      const tailIneff: number[] = [];
      const tailAgency: number[] = [];
      for (let step = 0; step < 190; step++) {
        const t = step * cfg.dt;
        net = stepDeterministicFlow(net, t, cfg, L);
        const pt = recordMetacognitionSnapshot(tracker, net, t);
        if (step >= 160) {
          tailIneff.push(pt.ineffability);
          tailAgency.push(pt.apparentAgency);
        }
      }

      const frac = +(metaCount / n).toFixed(3);
      const ineff = +mean(tailIneff).toFixed(4);
      const agency = +mean(tailAgency).toFixed(4);
      rows.push({ regime: reg.label, metaCount, frac, ineff, agency });
      if (metaCount === 1 || metaCount % 2 === 0 || metaCount === n) {
        console.log(
          `|S_meta|=${String(metaCount).padStart(2)}/${n} (${(frac * 100).toFixed(0).padStart(3)}%) | ker(mu)=${ineff.toFixed(4)} | ApparentAgency=${agency.toFixed(4)}`
        );
      }
    }
  }
  return rows;
}

// ============================================================================
// PRE-EXP 3: Split-Brain Fission / Connected-Sum Phase Diagram
// ============================================================================

function runPreExp3() {
  console.log('\n=== PRE-EXP 3: Split-Brain Fission Phase Diagram (U(1) & U(2)) ===');
  const tauIso = 8.0;
  const tauDiff = 0.55;
  const allRows: Record<string, unknown>[] = [];

  for (const stalkDim of [1, 2] as const) {
    console.log(`\n-- Stalk Dimension d=${stalkDim} U(${stalkDim}) --`);
    const baseNet = getPreset('split-brain').build(stalkDim);
    const leftIdx: number[] = [];
    const rightIdx: number[] = [];
    baseNet.nodes.forEach((nd, i) => {
      if (nd.group === 0) leftIdx.push(i);
      else rightIdx.push(i);
    });

    const weights = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 2.0];
    for (const wb of weights) {
      const net = setBridgeWeight(baseNet, wb);
      const spec = analyzeSheaf(net);
      const bounds = detectIsolatedManifolds(net, tauIso);
      const { dist } = computeDiffusionDistanceMatrix(
        net.nodes.length,
        stalkDim,
        spec.eigen,
        tauDiff
      );
      const n = net.nodes.length;

      let interSum = 0, interCnt = 0;
      for (const i of leftIdx) {
        for (const j of rightIdx) {
          interSum += dist[i * n + j];
          interCnt++;
        }
      }
      let intraSum = 0, intraCnt = 0;
      for (const grp of [leftIdx, rightIdx]) {
        for (let a = 0; a < grp.length; a++) {
          for (let b = a + 1; b < grp.length; b++) {
            intraSum += dist[grp[a] * n + grp[b]];
            intraCnt++;
          }
        }
      }

      const interDist = interSum / Math.max(1, interCnt);
      const intraDist = intraSum / Math.max(1, intraCnt);
      const sepRatio = interDist / Math.max(1e-9, intraDist);
      const minIso = Math.min(...bounds.manifolds.map((m) => m.isolationRatio));
      const gap = spec.eigen.eigenvalues.length > 1
        ? spec.eigen.eigenvalues[1] - spec.eigen.eigenvalues[0]
        : 0;

      const row = {
        d: stalkDim,
        wBridge: wb,
        manifolds: bounds.manifoldCount,
        minIsoRatio: Number.isFinite(minIso) ? +minIso.toFixed(2) : 'Inf',
        lambda0: +spec.frustrationFloor.toFixed(4),
        gap: +gap.toFixed(4),
        curvature: +spec.forest.totalCurvature.toFixed(3),
        interDist: +interDist.toFixed(4),
        intraDist: +intraDist.toFixed(4),
        sepRatio: +sepRatio.toFixed(3),
      };
      allRows.push(row);
      console.log(
        `w=${wb.toFixed(2)} | β0=${bounds.manifoldCount} | λ2/Φ=${String(row.minIsoRatio).padStart(6)} | λ0=${row.lambda0.toFixed(4)} | d_inter/d_intra=${row.sepRatio.toFixed(3)} (d_inter=${row.interDist.toFixed(3)})`
      );
    }
  }
  return allRows;
}

// ============================================================================
// PRE-EXP 4: Procedural Ground-Truth Sheaf/Gauge Benchmark Generator (120 items)
// ============================================================================

function runPreExp4() {
  console.log('\n=== PRE-EXP 4: Generating 120-Item Ground-Truth Sheaf/Gauge Benchmark ===');
  const rng = createRng(20261218);
  const items: Record<string, unknown>[] = [];

  // Category A: 30 Frustrated U(1) Cycle Frustration Floor & Curvature problems
  for (let i = 0; i < 30; i++) {
    const n = 3 + (i % 5); // 3 to 7 node cycle
    const w = +(0.5 + Math.floor(rng() * 6) * 0.5).toFixed(1);
    const phases: number[] = Array.from({ length: n }, () =>
      +((Math.floor(rng() * 12) - 6) * (Math.PI / 6)).toFixed(4)
    );
    const nodes: SheafNode[] = Array.from({ length: n }, (_, k) => ({
      id: `v${k}`,
      x: 0,
      y: 0,
      state: [{ re: 1, im: 0 }],
      isMeta: false,
    }));
    const edges: SheafEdge[] = phases.map((th, k) => ({
      id: `e${k}`,
      source: `v${k}`,
      target: `v${(k + 1) % n}`,
      weight: w,
      transport: unitaryU1(th),
    }));
    const spec = analyzeSheaf({ stalkDim: 1, nodes, edges });
    const totalPhi = phases.reduce((a, b) => a + b, 0);
    items.push({
      id: `cycle_${String(i).padStart(3, '0')}`,
      category: 'frustrated_cycle_floor',
      prompt: `Consider a ${n}-node directed cycle graph with uniform edge coupling weight w = ${w} and U(1) parallel-transport phases theta = [${phases.map((p) => p.toFixed(4)).join(', ')}] rad around the loop. Compute (1) the gauge curvature C_gamma = 1 - cos(sum(theta)) and (2) the smallest Sheaf Laplacian eigenvalue (frustration floor) lambda_0.`,
      params: { n, w, phases, totalPhase: +totalPhi.toFixed(6) },
      ground_truth: {
        curvature: +spec.forest.totalCurvature.toFixed(6),
        lambda0: +spec.frustrationFloor.toFixed(6),
      },
    });
  }

  // Category B: 30 Gauge Transformation & Wilson Loop Invariance problems
  for (let i = 0; i < 30; i++) {
    const n = 4;
    const edgePhases = Array.from({ length: n }, () =>
      +((Math.floor(rng() * 12) - 6) * 0.25).toFixed(4)
    );
    const gaugeAngles = Array.from({ length: n }, () =>
      +((Math.floor(rng() * 12) - 6) * 0.25).toFixed(4)
    );
    const transformed = edgePhases.map((th, k) => {
      const raw = th + gaugeAngles[(k + 1) % n] - gaugeAngles[k];
      return +Math.atan2(Math.sin(raw), Math.cos(raw)).toFixed(6);
    });
    const sumOrig = edgePhases.reduce((a, b) => a + b, 0);
    const curv = +(1 - Math.cos(sumOrig)).toFixed(6);
    items.push({
      id: `gauge_${String(i).padStart(3, '0')}`,
      category: 'gauge_invariance_transform',
      prompt: `A 4-cycle has U(1) edge phases theta_{k -> k+1} = [${edgePhases.join(', ')}] rad. Apply local U(1) gauge transformations g_k = exp(i * phi_k) with phi = [${gaugeAngles.join(', ')}] rad using U'_{u->v} = g_v U_{u->v} g_u^dagger. Compute the transformed edge phases wrapped to (-pi, pi] and the gauge-invariant Wilson loop curvature C_gamma = 1 - Re(Tr(H_gamma)).`,
      params: { edgePhases, gaugeAngles },
      ground_truth: {
        transformedPhases: transformed,
        curvature: curv,
      },
    });
  }

  // Category C: 30 Dirichlet Energy (Experiential Tension) problems
  for (let i = 0; i < 30; i++) {
    const n = 4;
    const nodes: SheafNode[] = Array.from({ length: n }, (_, k) => {
      const ang = +(Math.floor(rng() * 8) * (Math.PI / 4)).toFixed(4);
      return {
        id: `v${k}`,
        x: 0,
        y: 0,
        state: [{ re: +Math.cos(ang).toFixed(4), im: +Math.sin(ang).toFixed(4) }],
        isMeta: false,
      };
    });
    const edgeSpecs: { u: number; v: number; w: number; theta: number }[] = [
      { u: 0, v: 1, w: +(0.5 + Math.floor(rng() * 4) * 0.5).toFixed(1), theta: +((Math.floor(rng() * 8) - 4) * 0.5).toFixed(2) },
      { u: 1, v: 2, w: +(0.5 + Math.floor(rng() * 4) * 0.5).toFixed(1), theta: +((Math.floor(rng() * 8) - 4) * 0.5).toFixed(2) },
      { u: 2, v: 3, w: +(0.5 + Math.floor(rng() * 4) * 0.5).toFixed(1), theta: +((Math.floor(rng() * 8) - 4) * 0.5).toFixed(2) },
      { u: 3, v: 0, w: +(0.5 + Math.floor(rng() * 4) * 0.5).toFixed(1), theta: +((Math.floor(rng() * 8) - 4) * 0.5).toFixed(2) },
    ];
    const edges: SheafEdge[] = edgeSpecs.map((e, k) => ({
      id: `e${k}`,
      source: `v${e.u}`,
      target: `v${e.v}`,
      weight: e.w,
      transport: unitaryU1(e.theta),
    }));
    const dir = computeDirichletEnergy({ stalkDim: 1, nodes, edges });
    items.push({
      id: `dirichlet_${String(i).padStart(3, '0')}`,
      category: 'dirichlet_energy',
      prompt: `Given 4 nodes with U(1) stalk states x = [${nodes.map((nd) => `(${nd.state[0].re.toFixed(4)} + ${nd.state[0].im.toFixed(4)}i)`).join(', ')}] and edges ${JSON.stringify(edgeSpecs)}, compute the total Sheaf Dirichlet energy E(x) = sum_e w_e |exp(i*theta_e)*x_u - x_v|^2.`,
      params: { states: nodes.map((nd) => nd.state[0]), edges: edgeSpecs },
      ground_truth: {
        dirichletEnergy: +dir.total.toFixed(6),
      },
    });
  }

  // Category D: 30 Spectral Fission Threshold problems (Two K_m cliques + bridges)
  for (let i = 0; i < 30; i++) {
    const m = 4 + (i % 4); // K_4 to K_7
    const b = 1 + (i % 3); // 1 to 3 bridge edges
    const wb = +(0.1 + Math.floor(rng() * 25) * 0.1).toFixed(2);
    const tauIso = 8.0;
    // Exact analytical formula for two K_m cliques (internal weight 1) joined by b bridge edges of weight wb:
    // lambda_2(K_m) = m / (m - 1)
    // vol(K_m) = m * (m - 1) + b * wb, cut = b * wb => Phi = (b * wb) / (m*(m-1) + b*wb)
    const lambda2 = m / (m - 1);
    const totalBridge = b * wb;
    const vol = m * (m - 1) + totalBridge;
    const phi = totalBridge / vol;
    const ratio = lambda2 / phi;
    const classification = ratio > tauIso ? 'FISSION' : 'UNIFIED';

    items.push({
      id: `fission_${String(i).padStart(3, '0')}`,
      category: 'spectral_fission_threshold',
      prompt: `Two complete cliques K_${m} (all internal edge weights w = 1) are linked by ${b} inter-clique bridge edge(s), each of weight w_bridge = ${wb}. Using the normalized scalar Laplacian Fiedler eigenvalue lambda_2(K_${m}) = ${m}/${m - 1} and Cheeger leakage Phi = cut / vol, compute the spectral isolation ratio lambda_2 / Phi and classify whether the system is UNIFIED or undergoes FISSION at threshold tau_iso = ${tauIso}.`,
      params: { cliqueSize: m, bridgeCount: b, bridgeWeight: wb, tauIso },
      ground_truth: {
        lambda2: +lambda2.toFixed(6),
        conductance: +phi.toFixed(6),
        isolationRatio: +ratio.toFixed(6),
        classification,
      },
    });
  }

  const outDir = path.resolve(process.cwd(), 'experiments/benchmarks');
  fs.mkdirSync(outDir, { recursive: true });
  const outPath = path.join(outDir, 'sheaf_gauge_bench_v1.jsonl');
  fs.writeFileSync(
    outPath,
    items.map((it) => JSON.stringify(it)).join('\n') + '\n',
    'utf-8'
  );
  console.log(`Wrote ${items.length} ground-truth benchmark items to ${outPath}`);
  return { count: items.length, outPath };
}

// ============================================================================
// Main Runner
// ============================================================================

runPreExp1();
runPreExp2();
runPreExp3();
runPreExp4();
