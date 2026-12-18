/**
 * Pre-LLM CPU Experiments Part 2:
 *   - Pre-Exp 5: High-D (R^64 -> C^2) PCA Projection Holonomy Survival & Diamond Skip-Connection Holonomy
 *   - Pre-Exp 6: Linear vs. Nonlinear (Cubic-Feature) Self-Model Decomposition of Apparent Agency
 */

import {
  Complex,
  DEFAULT_DYNAMICS_CONFIG,
  SheafNetwork,
  SheafNode,
  analyzeSheaf,
  buildSheafLaplacian,
  createRng,
  getPreset,
  inferLinearTransportSheaf,
  realSymmetricEigen,
  stepDeterministicFlow,
  unitaryU2,
} from '../src/engine';

function gaussian(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function mean(arr: number[]): number {
  return arr.length > 0 ? arr.reduce((a, b) => a + b, 0) / arr.length : 0;
}

/** Generate a random D x 4 orthonormal embedding matrix Q (stored row-major D x 4) via Gram-Schmidt */
function randomOrthonormalBasis(D: number, k: number, rng: () => number): Float64Array {
  const Q = new Float64Array(D * k);
  for (let col = 0; col < k; col++) {
    for (let r = 0; r < D; r++) Q[r * k + col] = gaussian(rng);
    // Orthogonalize against previous columns
    for (let prev = 0; prev < col; prev++) {
      let dot = 0;
      for (let r = 0; r < D; r++) dot += Q[r * k + col] * Q[r * k + prev];
      for (let r = 0; r < D; r++) Q[r * k + col] -= dot * Q[r * k + prev];
    }
    let norm2 = 0;
    for (let r = 0; r < D; r++) norm2 += Q[r * k + col] * Q[r * k + col];
    const inv = 1 / Math.sqrt(norm2);
    for (let r = 0; r < D; r++) Q[r * k + col] *= inv;
  }
  return Q;
}

/** Project stacked real trajectories X (totalSamples x D) onto top-4 PCA components -> paired C^2 */
function pcaProjectToC2(samples: Float64Array[], D: number): {
  basis: Float64Array; // D x 4
  explainedVarRatio: number;
} {
  const N = samples.length;
  const mu = new Float64Array(D);
  for (const s of samples) {
    for (let i = 0; i < D; i++) mu[i] += s[i];
  }
  for (let i = 0; i < D; i++) mu[i] /= N;

  // Covariance matrix D x D
  const cov = new Float64Array(D * D);
  for (const s of samples) {
    for (let i = 0; i < D; i++) {
      const ci = s[i] - mu[i];
      for (let j = i; j < D; j++) {
        cov[i * D + j] += ci * (s[j] - mu[j]);
      }
    }
  }
  let totalVar = 0;
  for (let i = 0; i < D; i++) {
    cov[i * D + i] /= N;
    totalVar += cov[i * D + i];
    for (let j = i + 1; j < D; j++) {
      cov[i * D + j] /= N;
      cov[j * D + i] = cov[i * D + j];
    }
  }

  const eig = realSymmetricEigen(cov, D);
  // Top 4 eigenvectors are at indices D-1, D-2, D-3, D-4
  const basis = new Float64Array(D * 4);
  let top4Var = 0;
  for (let c = 0; c < 4; c++) {
    const idx = D - 1 - c;
    top4Var += Math.max(0, eig.eigenvalues[idx]);
    const vec = eig.eigenvectors[idx];
    for (let r = 0; r < D; r++) {
      basis[r * 4 + c] = vec[r];
    }
  }
  return { basis, explainedVarRatio: totalVar > 0 ? top4Var / totalVar : 0 };
}

function projectSample(x: Float64Array, basis: Float64Array, D: number): Complex[] {
  const p = [0, 0, 0, 0];
  for (let r = 0; r < D; r++) {
    const xr = x[r];
    const row = r * 4;
    p[0] += xr * basis[row];
    p[1] += xr * basis[row + 1];
    p[2] += xr * basis[row + 2];
    p[3] += xr * basis[row + 3];
  }
  return [
    { re: p[0], im: p[1] },
    { re: p[2], im: p[3] },
  ];
}

function applyU2ToC2(U: ReturnType<typeof unitaryU2>, z: Complex[]): Complex[] {
  return [0, 1].map((a) => ({
    re:
      U.re[a * 2] * z[0].re - U.im[a * 2] * z[0].im +
      U.re[a * 2 + 1] * z[1].re - U.im[a * 2 + 1] * z[1].im,
    im:
      U.re[a * 2] * z[0].im + U.im[a * 2] * z[0].re +
      U.re[a * 2 + 1] * z[1].im + U.im[a * 2 + 1] * z[1].re,
  }));
}

// ============================================================================
// PRE-EXP 5: High-D (R^64 -> C^2) PCA Holonomy Survival & Diamond Skip Holonomy
// ============================================================================

function runPreExp5() {
  console.log('\n=== PRE-EXP 5: High-D (R^64 -> C^2) PCA Holonomy Survival (Time-Lagged Loop) ===');
  const D = 64;
  const T = 96;
  const Ufwd = unitaryU2(0, 0.35, 0.2, -0.1);
  const Uback = unitaryU2(Math.PI, -0.35, -0.2, 0.1); // H = -I_2

  for (const bgNoise of [0.0, 0.1, 0.25, 0.5, 0.85]) {
    const lam0s: number[] = [];
    const curvs: number[] = [];
    const nonUs: number[] = [];
    const r2s: number[] = [];
    const varRatios: number[] = [];

    for (let trial = 0; trial < 10; trial++) {
      const rng = createRng(9000 + Math.round(bgNoise * 100) * 31 + trial);
      const Q = randomOrthonormalBasis(D, 4, rng);

      const embed = (z: Complex[]): Float64Array => {
        const coords = [z[0].re, z[0].im, z[1].re, z[1].im];
        const out = new Float64Array(D);
        for (let r = 0; r < D; r++) {
          let s = bgNoise * gaussian(rng) / Math.sqrt(D / 4);
          for (let c = 0; c < 4; c++) s += Q[r * 4 + c] * coords[c];
          out[r] = s;
        }
        return out;
      };

      // Generate recurrent trajectory in C^2, lift to R^64 + 60D background noise
      const h0: Float64Array[] = [];
      const h1: Float64Array[] = [];
      const h2: Float64Array[] = [];
      const h3: Float64Array[] = [];
      let s0: Complex[] = [{ re: 0.7071, im: 0 }, { re: 0, im: 0.7071 }];

      for (let t = 0; t < T + 1; t++) {
        const s1 = applyU2ToC2(Ufwd, s0);
        const s2 = applyU2ToC2(Ufwd, s1);
        const s3 = applyU2ToC2(Ufwd, s2);
        h0.push(embed(s0));
        h1.push(embed(s1));
        h2.push(embed(s2));
        h3.push(embed(s3));
        // Slight perturbation so trajectory explores full C^2 sphere
        const next = applyU2ToC2(Uback, s3);
        const p0 = { re: next[0].re + 0.08 * gaussian(rng), im: next[0].im + 0.08 * gaussian(rng) };
        const p1 = { re: next[1].re + 0.08 * gaussian(rng), im: next[1].im + 0.08 * gaussian(rng) };
        const nrm = Math.hypot(p0.re, p0.im, p1.re, p1.im) || 1;
        s0 = [
          { re: p0.re / nrm, im: p0.im / nrm },
          { re: p1.re / nrm, im: p1.im / nrm },
        ];
      }

      // Unsupervised PCA on pooled R^64 activations -> C^2
      const pooled = [...h0.slice(0, T), ...h1.slice(0, T), ...h2.slice(0, T), ...h3.slice(0, T)];
      const { basis, explainedVarRatio } = pcaProjectToC2(pooled, D);
      varRatios.push(explainedVarRatio);

      const p0 = h0.map((x) => projectSample(x, basis, D));
      const p1 = h1.map((x) => projectSample(x, basis, D));
      const p2 = h2.map((x) => projectSample(x, basis, D));
      const p3 = h3.map((x) => projectSample(x, basis, D));

      const fwd = inferLinearTransportSheaf(
        ['L0', 'L1', 'L2', 'L3'],
        [p0.slice(0, T), p1.slice(0, T), p2.slice(0, T), p3.slice(0, T)],
        [['L0', 'L1'], ['L1', 'L2'], ['L2', 'L3']],
        2
      );
      const back = inferLinearTransportSheaf(
        ['L3', 'L0'],
        [p3.slice(0, T), p0.slice(1, T + 1)],
        [['L3', 'L0']],
        2
      );
      const net: SheafNetwork = {
        stalkDim: 2,
        nodes: fwd.network.nodes,
        edges: [...fwd.network.edges, { ...back.network.edges[0], id: 'lt_back' }],
      };
      const spec = analyzeSheaf(net);
      const diags = [...fwd.diagnostics, ...back.diagnostics];
      lam0s.push(spec.frustrationFloor);
      curvs.push(spec.forest.totalCurvature);
      nonUs.push(mean(diags.map((d) => d.polar.nonUnitarityRatio)));
      r2s.push(mean(diags.map((d) => d.rSquared)));
    }

    const snr = bgNoise > 0 ? (1 / (bgNoise * bgNoise)).toFixed(2) : 'Inf';
    console.log(
      `bgNoise=${bgNoise.toFixed(2)} (SNR=${String(snr).padStart(5)}) | Top4Var=${(mean(varRatios) * 100).toFixed(1)}% | R2=${mean(r2s).toFixed(3)} | NonU=${mean(nonUs).toFixed(3)} | λ0=${mean(lam0s).toFixed(4)} | C=${mean(curvs).toFixed(4)}`
    );
  }
}

// ============================================================================
// PRE-EXP 6: Linear vs. Nonlinear (Cubic) Self-Model Decomposition of Agency
// ============================================================================

function solveRidge(X: Float64Array[], Y: Float64Array[], ridgeScale = 1e-3): Float64Array {
  const N = X.length;
  const p = X[0].length;
  const q = Y[0].length;
  const XtX = new Float64Array(p * p);
  const XtY = new Float64Array(p * q);
  for (let t = 0; t < N; t++) {
    const xr = X[t];
    const yr = Y[t];
    for (let i = 0; i < p; i++) {
      const xi = xr[i];
      for (let j = i; j < p; j++) XtX[i * p + j] += xi * xr[j];
      for (let j = 0; j < q; j++) XtY[i * q + j] += xi * yr[j];
    }
  }
  let tr = 0;
  for (let i = 0; i < p; i++) {
    tr += XtX[i * p + i];
    for (let j = 0; j < i; j++) XtX[i * p + j] = XtX[j * p + i];
  }
  const alpha = Math.max(1e-6, (tr / p) * ridgeScale);
  for (let i = 0; i < p; i++) XtX[i * p + i] += alpha;

  // Gaussian elimination with partial pivoting
  for (let col = 0; col < p; col++) {
    let piv = col;
    let maxA = Math.abs(XtX[col * p + col]);
    for (let r = col + 1; r < p; r++) {
      const v = Math.abs(XtX[r * p + col]);
      if (v > maxA) { maxA = v; piv = r; }
    }
    if (piv !== col) {
      for (let c = col; c < p; c++) {
        const tmp = XtX[col * p + c]; XtX[col * p + c] = XtX[piv * p + c]; XtX[piv * p + c] = tmp;
      }
      for (let c = 0; c < q; c++) {
        const tmp = XtY[col * q + c]; XtY[col * q + c] = XtY[piv * q + c]; XtY[piv * q + c] = tmp;
      }
    }
    const diag = XtX[col * p + col];
    if (Math.abs(diag) < 1e-14) continue;
    const inv = 1 / diag;
    for (let r = col + 1; r < p; r++) {
      const f = XtX[r * p + col] * inv;
      for (let c = col; c < p; c++) XtX[r * p + c] -= f * XtX[col * p + c];
      for (let c = 0; c < q; c++) XtY[r * q + c] -= f * XtY[col * q + c];
    }
  }
  const W = new Float64Array(p * q);
  for (let r = p - 1; r >= 0; r--) {
    const diag = XtX[r * p + r];
    if (Math.abs(diag) < 1e-14) continue;
    const inv = 1 / diag;
    for (let c = 0; c < q; c++) {
      let s = XtY[r * q + c];
      for (let k = r + 1; k < p; k++) s -= XtX[r * p + k] * W[k * q + c];
      W[r * q + c] = s * inv;
    }
  }
  return W;
}

function evalAgency(metaStates: Float64Array[], nonlinearFeatures: boolean): number {
  const T = metaStates.length;
  const pRaw = metaStates[0].length;
  const buildFeat = (m: Float64Array): Float64Array => {
    if (!nonlinearFeatures) {
      const f = new Float64Array(pRaw + 1);
      f.set(m);
      f[pRaw] = 1;
      return f;
    }
    // Include Stuart-Landau / Kerr cubic features: ||x_v||^2 * x_v (re and im) for each meta node!
    const f = new Float64Array(pRaw * 2 + 1);
    f.set(m);
    for (let i = 0; i < pRaw; i += 2) {
      const n2 = m[i] * m[i] + m[i + 1] * m[i + 1];
      f[pRaw + i] = n2 * m[i];
      f[pRaw + i + 1] = n2 * m[i + 1];
    }
    f[pRaw * 2] = 1;
    return f;
  };

  const Xtrain: Float64Array[] = [];
  const Ytrain: Float64Array[] = [];
  const split = Math.floor(T * 0.75);
  for (let t = 0; t < split - 1; t++) {
    Xtrain.push(buildFeat(metaStates[t]));
    const dy = new Float64Array(pRaw);
    for (let j = 0; j < pRaw; j++) dy[j] = metaStates[t + 1][j] - metaStates[t][j];
    Ytrain.push(dy);
  }
  const W = solveRidge(Xtrain, Ytrain, 1e-4);
  const fDim = Xtrain[0].length;

  // Evaluate out-of-sample on [split .. T-2]
  const errs: number[] = [];
  for (let t = split; t < T - 1; t++) {
    const feat = buildFeat(metaStates[t]);
    let e2 = 0, a2 = 0;
    for (let j = 0; j < pRaw; j++) {
      let pred = 0;
      for (let i = 0; i < fDim; i++) pred += feat[i] * W[i * pRaw + j];
      const act = metaStates[t + 1][j] - metaStates[t][j];
      e2 += (act - pred) * (act - pred);
      a2 += act * act;
    }
    errs.push(Math.min(1, Math.sqrt(e2) / (Math.sqrt(a2) + 1e-9)));
  }
  return mean(errs);
}

function runPreExp6() {
  console.log('\n=== PRE-EXP 6: Linear vs. Cubic-Nonlinear Self-Model Agency Decomposition ===');
  const baseNet = getPreset('frustrated-cortical').build(1);
  const n = baseNet.nodes.length;
  // Zero external sensory drive so 100% meta should theoretically achieve ~0 surprise with nonlinear model!
  const cfg = { ...DEFAULT_DYNAMICS_CONFIG, dt: 0.05, couplingStrength: 1.0, sensoryDrive: 0.0 };

  for (const metaCount of [1, 2, 4, 8, 12, 16]) {
    const nodes: SheafNode[] = baseNet.nodes.map((nd, i) => ({
      ...nd,
      isMeta: i < metaCount,
    }));
    let net: SheafNetwork = { ...baseNet, nodes };
    const L = buildSheafLaplacian(net);
    const history: Float64Array[] = [];
    for (let step = 0; step < 260; step++) {
      net = stepDeterministicFlow(net, step * cfg.dt, cfg, L);
      const m = new Float64Array(metaCount * 2);
      for (let i = 0; i < metaCount; i++) {
        m[i * 2] = net.nodes[i].state[0].re;
        m[i * 2 + 1] = net.nodes[i].state[0].im;
      }
      history.push(m);
    }
    const linAgency = evalAgency(history, false);
    const nonlinAgency = evalAgency(history, true);
    const modelMismatch = Math.max(0, linAgency - nonlinAgency);
    console.log(
      `|S_meta|=${String(metaCount).padStart(2)}/${n} | LinearAgency=${linAgency.toFixed(4)} | CubicAgency(True ker(μ))=${nonlinAgency.toFixed(4)} | ModelMismatch=${modelMismatch.toFixed(4)}`
    );
  }
}

runPreExp5();
runPreExp6();
