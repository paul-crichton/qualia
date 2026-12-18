/**
 * Deterministic Physical Flow, Metacognitive Projection ker(mu),
 * Ineffability Index, and Apparent Agency / Free-Will Residual.
 *
 * Strictly zero back-reaction from experiential invariants to physical dynamics.
 * Zero React/DOM dependencies.
 */

import { Complex, ComplexMatrix, ComplexVector, matVecMul, vecZero } from './linalg';
import { SheafNetwork, buildSheafLaplacian, computeDirichletEnergy, packNetworkState, unpackNetworkState } from './sheaf';

export interface DynamicsConfig {
  dt: number;
  /** Gauge-covariant coupling strength kappa */
  couplingStrength: number;
  /** Stuart-Landau amplitude relaxation gamma (keeps ||x_v|| ~ 1) */
  relaxation: number;
  /** Kerr nonlinear phase shift beta */
  nonlinearity: number;
  /** External deterministic sensory drive amplitude */
  sensoryDrive: number;
}

export const DEFAULT_DYNAMICS_CONFIG: DynamicsConfig = {
  dt: 0.04,
  couplingStrength: 0.85,
  relaxation: 1.4,
  nonlinearity: 0.75,
  sensoryDrive: 0.35,
};

export interface MetacognitionTelemetryPoint {
  time: number;
  dirichletEnergy: number;
  /** Fraction of global experiential variance strictly inside ker(mu), in [0, 1] */
  ineffability: number;
  /** Normalized unconditioned surprise / felt agency residual, in [0, 1] */
  apparentAgency: number;
  /** Deterministic ground-truth external free-will force (always strictly 0) */
  freeWillForce: 0;
  metaNodeCount: number;
  globalNodeCount: number;
}

export interface MetacognitionTracker {
  time: number;
  maxWindow: number;
  /** Rolling buffer of real-unpacked global state vectors (length 2 * |V| * d) */
  globalHistory: Float64Array[];
  /** Rolling buffer of real-unpacked meta state vectors (length 2 * |S_meta| * d) */
  metaHistory: Float64Array[];
  /** Rolling telemetry points for strip chart */
  telemetry: MetacognitionTelemetryPoint[];
  lastNodeSignature: string;
}

export function createMetacognitionTracker(maxWindow = 140): MetacognitionTracker {
  return {
    time: 0,
    maxWindow,
    globalHistory: [],
    metaHistory: [],
    telemetry: [],
    lastNodeSignature: '',
  };
}

/** Deterministic intrinsic frequency omega_v for each node index (no randomness needed) */
function nodeIntrinsicFrequency(index: number, total: number): number {
  // Broadly spaced incommensurate frequencies so independent stalks decohere over short windows
  const phi = 1.618033988749895;
  return 1.6 + 7.2 * ((index * phi) % 1) + 0.45 * Math.sin(index * 2.7 + total * 0.13);
}

/**
 * Compute RHS of strictly deterministic gauge-covariant nonlinear dynamics:
 *   dx_v/dt = -i * omega_v * x_v - i * kappa * (L_F x)_v
 *             + gamma * (1 - ||x_v||^2) * x_v - i * beta * ||x_v||^2 * x_v
 *             + drive_v(t)
 */
function computeFlowDerivative(
  x: ComplexVector,
  L: ComplexMatrix,
  n: number,
  d: 1 | 2,
  t: number,
  isMetaFlags: boolean[],
  cfg: DynamicsConfig
): ComplexVector {
  const Lx = matVecMul(L, x);
  const dx = vecZero(x.length);

  for (let i = 0; i < n; i++) {
    const off = i * d;
    const omega = nodeIntrinsicFrequency(i, n);

    // Compute local stalk norm squared ||x_v||^2
    let norm2 = 0;
    for (let k = 0; k < d; k++) {
      const re = x.re[off + k];
      const im = x.im[off + k];
      norm2 += re * re + im * im;
    }

    const radial = cfg.relaxation * (1 - norm2);
    const freqShift = omega + cfg.nonlinearity * norm2;

    // External sensory drive applies only to non-meta sensory nodes (deterministic multi-tone)
    const driveAmp = !isMetaFlags[i] && cfg.sensoryDrive > 0 ? cfg.sensoryDrive : 0;
    const drivePhase = (1.1 + 0.37 * (i % 7)) * t + i * 0.91;

    for (let k = 0; k < d; k++) {
      const xRe = x.re[off + k];
      const xIm = x.im[off + k];
      const lxRe = Lx.re[off + k];
      const lxIm = Lx.im[off + k];

      // -i * freqShift * x = (freqShift * xIm) + i * (-freqShift * xRe)
      // -i * kappa * Lx    = (kappa * lxIm)    + i * (-kappa * lxRe)
      let dRe = radial * xRe + freqShift * xIm + cfg.couplingStrength * lxIm;
      let dIm = radial * xIm - freqShift * xRe - cfg.couplingStrength * lxRe;

      if (driveAmp > 0) {
        const subPhase = drivePhase + k * 1.5707963;
        dRe += driveAmp * Math.cos(subPhase);
        dIm += driveAmp * Math.sin(subPhase);
      }

      dx.re[off + k] = dRe;
      dx.im[off + k] = dIm;
    }
  }

  return dx;
}

/** Advance network state by one strictly deterministic RK4 step. */
export function stepDeterministicFlow(
  network: SheafNetwork,
  time: number,
  config: DynamicsConfig = DEFAULT_DYNAMICS_CONFIG,
  precomputedLaplacian?: ComplexMatrix
): SheafNetwork {
  const n = network.nodes.length;
  if (n === 0) return network;

  const d = network.stalkDim;
  const L = precomputedLaplacian ?? buildSheafLaplacian(network);
  const isMetaFlags = network.nodes.map((nd) => nd.isMeta);
  const x0 = packNetworkState(network);
  const dt = config.dt;

  const k1 = computeFlowDerivative(x0, L, n, d, time, isMetaFlags, config);

  const x1 = vecZero(x0.length);
  for (let i = 0; i < x0.length; i++) {
    x1.re[i] = x0.re[i] + 0.5 * dt * k1.re[i];
    x1.im[i] = x0.im[i] + 0.5 * dt * k1.im[i];
  }
  const k2 = computeFlowDerivative(x1, L, n, d, time + 0.5 * dt, isMetaFlags, config);

  const x2 = vecZero(x0.length);
  for (let i = 0; i < x0.length; i++) {
    x2.re[i] = x0.re[i] + 0.5 * dt * k2.re[i];
    x2.im[i] = x0.im[i] + 0.5 * dt * k2.im[i];
  }
  const k3 = computeFlowDerivative(x2, L, n, d, time + 0.5 * dt, isMetaFlags, config);

  const x3 = vecZero(x0.length);
  for (let i = 0; i < x0.length; i++) {
    x3.re[i] = x0.re[i] + dt * k3.re[i];
    x3.im[i] = x0.im[i] + dt * k3.im[i];
  }
  const k4 = computeFlowDerivative(x3, L, n, d, time + dt, isMetaFlags, config);

  const xNext = vecZero(x0.length);
  const dt6 = dt / 6;
  for (let i = 0; i < x0.length; i++) {
    xNext.re[i] = x0.re[i] + dt6 * (k1.re[i] + 2 * k2.re[i] + 2 * k3.re[i] + k4.re[i]);
    xNext.im[i] = x0.im[i] + dt6 * (k1.im[i] + 2 * k2.im[i] + 2 * k3.im[i] + k4.im[i]);
  }

  return unpackNetworkState(network, xNext);
}

/** Pack Complex[] states of selected nodes into a flat real Float64Array of length 2 * count * d. */
function packRealState(network: SheafNetwork, onlyMeta: boolean): Float64Array {
  const d = network.stalkDim;
  const selected = onlyMeta ? network.nodes.filter((nd) => nd.isMeta) : network.nodes;
  const out = new Float64Array(selected.length * d * 2);
  let ptr = 0;
  for (const node of selected) {
    for (let k = 0; k < d; k++) {
      const cVal: Complex = node.state[k] ?? { re: 0, im: 0 };
      out[ptr++] = cVal.re;
      out[ptr++] = cVal.im;
    }
  }
  return out;
}

/**
 * Solve symmetric positive definite linear system A X = B via Gaussian elimination
 * with partial pivoting. A is p x p, B is p x q (row-major). Returns X (p x q).
 */
function solveMultiRHS(
  A: Float64Array,
  B: Float64Array,
  p: number,
  q: number
): Float64Array {
  const M = new Float64Array(A);
  const R = new Float64Array(B);

  for (let col = 0; col < p; col++) {
    // Partial pivot
    let pivotRow = col;
    let maxAbs = Math.abs(M[col * p + col]);
    for (let r = col + 1; r < p; r++) {
      const val = Math.abs(M[r * p + col]);
      if (val > maxAbs) {
        maxAbs = val;
        pivotRow = r;
      }
    }

    if (pivotRow !== col) {
      for (let c = col; c < p; c++) {
        const tmp = M[col * p + c];
        M[col * p + c] = M[pivotRow * p + c];
        M[pivotRow * p + c] = tmp;
      }
      for (let c = 0; c < q; c++) {
        const tmp = R[col * q + c];
        R[col * q + c] = R[pivotRow * q + c];
        R[pivotRow * q + c] = tmp;
      }
    }

    const diag = M[col * p + col];
    if (Math.abs(diag) < 1e-14) continue;
    const invDiag = 1 / diag;

    for (let r = col + 1; r < p; r++) {
      const factor = M[r * p + col] * invDiag;
      if (factor === 0) continue;
      for (let c = col; c < p; c++) {
        M[r * p + c] -= factor * M[col * p + c];
      }
      for (let c = 0; c < q; c++) {
        R[r * q + c] -= factor * R[col * q + c];
      }
    }
  }

  // Back substitution
  const X = new Float64Array(p * q);
  for (let r = p - 1; r >= 0; r--) {
    const diag = M[r * p + r];
    if (Math.abs(diag) < 1e-14) continue;
    const invDiag = 1 / diag;
    for (let c = 0; c < q; c++) {
      let sum = R[r * q + c];
      for (let k = r + 1; k < p; k++) {
        sum -= M[r * p + k] * X[k * q + c];
      }
      X[r * q + c] = sum * invDiag;
    }
  }

  return X;
}

/**
 * Compute Ineffability Ratio (fraction of global variance in ker(mu))
 * via ridge-regularized orthogonal projection of centered Z onto centered M:
 *   W* = (M^T M + alpha I)^{-1} M^T Z
 *   ineffability = || Z - M W* ||_F^2 / || Z ||_F^2
 */
export function computeIneffabilityRatio(
  globalHistory: Float64Array[],
  metaHistory: Float64Array[],
  globalNodeCount: number,
  metaNodeCount: number
): number {
  if (globalNodeCount === 0) return 0;
  if (metaNodeCount === 0) return 1;
  if (metaNodeCount >= globalNodeCount) return 0;

  const T = Math.min(globalHistory.length, metaHistory.length);
  const p = metaHistory[0]?.length ?? 0;
  const q = globalHistory[0]?.length ?? 0;
  if (p === 0 || q === 0) return 1;

  // Theoretical dimensional lower bound when buffer is still warming up
  const dimRatio = 1 - metaNodeCount / globalNodeCount;
  if (T < Math.max(16, p + 8)) {
    return dimRatio;
  }

  // Compute means across the rolling window
  const meanM = new Float64Array(p);
  const meanZ = new Float64Array(q);
  for (let t = 0; t < T; t++) {
    const m = metaHistory[t];
    const z = globalHistory[t];
    for (let i = 0; i < p; i++) meanM[i] += m[i];
    for (let j = 0; j < q; j++) meanZ[j] += z[j];
  }
  const invT = 1 / T;
  for (let i = 0; i < p; i++) meanM[i] *= invT;
  for (let j = 0; j < q; j++) meanZ[j] *= invT;

  // Build M^T M (p x p), M^T Z (p x q), and ||Z_c||_F^2
  const MtM = new Float64Array(p * p);
  const MtZ = new Float64Array(p * q);
  let totalZVar = 0;

  const mc = new Float64Array(p);
  const zc = new Float64Array(q);

  for (let t = 0; t < T; t++) {
    const m = metaHistory[t];
    const z = globalHistory[t];
    for (let i = 0; i < p; i++) mc[i] = m[i] - meanM[i];
    for (let j = 0; j < q; j++) {
      const v = z[j] - meanZ[j];
      zc[j] = v;
      totalZVar += v * v;
    }

    for (let i = 0; i < p; i++) {
      const mi = mc[i];
      const rowMtM = i * p;
      for (let j = i; j < p; j++) {
        MtM[rowMtM + j] += mi * mc[j];
      }
      const rowMtZ = i * q;
      for (let j = 0; j < q; j++) {
        MtZ[rowMtZ + j] += mi * zc[j];
      }
    }
  }

  if (totalZVar < 1e-12) return dimRatio;

  // Symmetrize MtM and add mild ridge regularization for numerical stability
  let traceMtM = 0;
  for (let i = 0; i < p; i++) {
    traceMtM += MtM[i * p + i];
    for (let j = 0; j < i; j++) {
      MtM[i * p + j] = MtM[j * p + i];
    }
  }
  const alpha = Math.max(1e-6, (traceMtM / p) * 2e-2);
  for (let i = 0; i < p; i++) {
    MtM[i * p + i] += alpha;
  }

  const W = solveMultiRHS(MtM, MtZ, p, q);

  // Orthogonal complement residual || (I - P_M) Z_c ||_F^2 / || Z_c ||_F^2
  let residSum = 0;
  for (let t = 0; t < T; t++) {
    const m = metaHistory[t];
    const z = globalHistory[t];
    for (let i = 0; i < p; i++) mc[i] = m[i] - meanM[i];

    for (let j = 0; j < q; j++) {
      let pred = 0;
      for (let i = 0; i < p; i++) {
        pred += mc[i] * W[i * q + j];
      }
      const err = z[j] - meanZ[j] - pred;
      residSum += err * err;
    }
  }

  return Math.min(1, Math.max(0, residSum / totalZVar));
}

/**
 * Compute Apparent Agency / Free-Will Residual:
 * Compares S_meta's best self-contained linear one-step prediction
 *   m_hat(t) = f(m(t-1))
 * against the actual deterministic transition m(t) driven by the full global state
 * (including ker(mu)).
 */
export function computeApparentAgencyResidual(
  metaHistory: Float64Array[],
  globalNodeCount: number,
  metaNodeCount: number
): number {
  if (metaNodeCount === 0 || globalNodeCount === 0) return 0;
  const T = metaHistory.length;
  const p = metaHistory[0]?.length ?? 0;
  if (p === 0 || T < Math.max(10, p + 4)) return 0;

  // Fit A on transitions 0..T-3 -> 1..T-2 (strictly causal, excluding latest step T-1)
  const trainCount = T - 2;
  // Predict step delta: delta_m(t) = m(t+1) - m(t) from [m(t), 1]
  const featDim = p + 1;
  const XtX = new Float64Array(featDim * featDim);
  const XtY = new Float64Array(featDim * p);

  const xRow = new Float64Array(featDim);
  const yRow = new Float64Array(p);

  for (let t = 0; t < trainCount; t++) {
    const mCurr = metaHistory[t];
    const mNext = metaHistory[t + 1];
    for (let i = 0; i < p; i++) {
      xRow[i] = mCurr[i];
      yRow[i] = mNext[i] - mCurr[i];
    }
    xRow[p] = 1;

    for (let i = 0; i < featDim; i++) {
      const xi = xRow[i];
      for (let j = i; j < featDim; j++) {
        XtX[i * featDim + j] += xi * xRow[j];
      }
      for (let j = 0; j < p; j++) {
        XtY[i * p + j] += xi * yRow[j];
      }
    }
  }

  let tr = 0;
  for (let i = 0; i < featDim; i++) {
    tr += XtX[i * featDim + i];
    for (let j = 0; j < i; j++) {
      XtX[i * featDim + j] = XtX[j * featDim + i];
    }
  }
  const alpha = Math.max(1e-6, (tr / featDim) * 1e-3);
  for (let i = 0; i < featDim; i++) {
    XtX[i * featDim + i] += alpha;
  }

  const A = solveMultiRHS(XtX, XtY, featDim, p);

  // Evaluate out-of-sample prediction on latest transition (T-2 -> T-1)
  const mPrev = metaHistory[T - 2];
  const mActual = metaHistory[T - 1];
  let err2 = 0;
  let actualDelta2 = 0;
  for (let j = 0; j < p; j++) {
    let predDelta = A[p * p + j]; // bias term
    for (let i = 0; i < p; i++) {
      predDelta += mPrev[i] * A[i * p + j];
    }
    const actualDelta = mActual[j] - mPrev[j];
    const diff = actualDelta - predDelta;
    err2 += diff * diff;
    actualDelta2 += actualDelta * actualDelta;
  }

  const normErr = Math.sqrt(err2);
  const normDelta = Math.sqrt(actualDelta2);
  if (normDelta < 1e-9) return 0;

  return Math.min(1, normErr / (normDelta + 1e-6));
}

/**
 * Record a network snapshot into the rolling metacognition tracker and return
 * the latest telemetry point. Automatically resets rolling buffers if topology/S_meta changes.
 */
export function recordMetacognitionSnapshot(
  tracker: MetacognitionTracker,
  network: SheafNetwork,
  time: number
): MetacognitionTelemetryPoint {
  const sig = `${network.stalkDim}|${network.nodes.map((n) => `${n.id}:${n.isMeta ? 1 : 0}`).join(',')}`;
  if (sig !== tracker.lastNodeSignature) {
    tracker.globalHistory = [];
    tracker.metaHistory = [];
    tracker.lastNodeSignature = sig;
  }

  tracker.time = time;
  const globalVec = packRealState(network, false);
  const metaVec = packRealState(network, true);

  tracker.globalHistory.push(globalVec);
  tracker.metaHistory.push(metaVec);
  if (tracker.globalHistory.length > tracker.maxWindow) {
    tracker.globalHistory.shift();
    tracker.metaHistory.shift();
  }

  const globalNodeCount = network.nodes.length;
  const metaNodeCount = network.nodes.filter((n) => n.isMeta).length;
  const { total: dirichletEnergy } = computeDirichletEnergy(network);
  const ineffability = computeIneffabilityRatio(
    tracker.globalHistory,
    tracker.metaHistory,
    globalNodeCount,
    metaNodeCount
  );
  const apparentAgency = computeApparentAgencyResidual(
    tracker.metaHistory,
    globalNodeCount,
    metaNodeCount
  );

  const point: MetacognitionTelemetryPoint = {
    time,
    dirichletEnergy,
    ineffability,
    apparentAgency,
    freeWillForce: 0,
    metaNodeCount,
    globalNodeCount,
  };

  tracker.telemetry.push(point);
  if (tracker.telemetry.length > 160) {
    tracker.telemetry.shift();
  }

  return point;
}
