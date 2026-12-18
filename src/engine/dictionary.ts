/**
 * Physical-to-Gauge Dictionaries & Non-Unitary Transport Diagnostics.
 *
 * Bridges empirical time-series / neural hidden-state trajectories to Cellular Sheaves:
 *  1. Polar Decomposition T = U P with non-unitarity (dissipative stretch) diagnostics.
 *  2. Oscillatory Phase-Locking Value (PLV) Dictionary for cortical / Kuramoto ensembles.
 *  3. Linear-Transport Polar Dictionary for LLM residual streams & recurrent-depth trajectories.
 *
 * Pure TypeScript, zero React/DOM dependencies.
 */

import {
  Complex,
  ComplexMatrix,
  hermitianEigen,
  matDagger,
  matFrobeniusNorm,
  matIdentity,
  matMul,
  matScale,
  matSub,
  matZero,
  unitaryU1,
} from './linalg';
import { SheafEdge, SheafNetwork, SheafNode } from './sheaf';

export interface PolarDecompositionResult {
  /** Closest unitary transport matrix U in U(d) minimizing ||T - U||_F */
  unitary: ComplexMatrix;
  /** Positive semi-definite stretch factor P = sqrt(T^dagger T) */
  stretch: ComplexMatrix;
  /** Singular values sorted descending */
  singularValues: number[];
  /** RMS singular value scale sqrt(||T||_F^2 / d) */
  rmsScale: number;
  /**
   * Scale-invariant non-unitarity ratio in [0, 1]:
   *   || T / rmsScale - U ||_F / sqrt(d)
   * Equals 0 iff T is a scaled unitary rotation (pure parallel transport).
   * Large values indicate anisotropic stretch or rank collapse (dissipative dynamics).
   */
  nonUnitarityRatio: number;
  /** Condition number sigma_max / sigma_min */
  conditionNumber: number;
}

/**
 * Exact Polar Decomposition T = U P for d x d complex matrices (d in {1, 2}).
 */
export function polarDecomposeUnitary(T: ComplexMatrix): PolarDecompositionResult {
  const d = T.rows;
  const frob = matFrobeniusNorm(T);
  const rmsScale = frob / Math.sqrt(d);

  if (frob < 1e-12) {
    return {
      unitary: matIdentity(d),
      stretch: matZero(d, d),
      singularValues: new Array(d).fill(0),
      rmsScale: 0,
      nonUnitarityRatio: 1,
      conditionNumber: Infinity,
    };
  }

  if (d === 1) {
    const angle = Math.atan2(T.im[0], T.re[0]);
    const U = unitaryU1(angle);
    const P = matZero(1, 1);
    P.re[0] = frob;
    return {
      unitary: U,
      stretch: P,
      singularValues: [frob],
      rmsScale: frob,
      nonUnitarityRatio: 0,
      conditionNumber: 1,
    };
  }

  // d >= 2: Hermitian eigendecomposition of T^dagger T = V Sigma^2 V^dagger
  const TdT = matMul(matDagger(T), T);
  const eig = hermitianEigen(TdT);

  // Build V, Sigma, Sigma^{-1}
  const V = matZero(d, d);
  const Sigma = matZero(d, d);
  const SigmaInv = matZero(d, d);
  const singularValues: number[] = [];

  for (let k = 0; k < d; k++) {
    const s = Math.sqrt(Math.max(0, eig.eigenvalues[k]));
    singularValues.push(s);
    Sigma.re[k * d + k] = s;
    SigmaInv.re[k * d + k] = s > 1e-10 ? 1 / s : 0;
    const vec = eig.eigenvectors[k];
    for (let r = 0; r < d; r++) {
      V.re[r * d + k] = vec.re[r];
      V.im[r * d + k] = vec.im[r];
    }
  }
  singularValues.sort((a, b) => b - a);

  const Vdag = matDagger(V);
  const P = matMul(matMul(V, Sigma), Vdag);
  let U = matMul(matMul(T, V), matMul(SigmaInv, Vdag));

  // Handle rank-deficient 2x2 case cleanly so U is always strictly unitary
  if (d === 2 && singularValues[1] <= 1e-10) {
    // Column 0 of U from dominant singular vector, column 1 orthogonal complement
    const c0Re = U.re[0], c0Im = U.im[0];
    const c1Re = U.re[2], c1Im = U.im[2];
    const n0 = Math.hypot(c0Re, c0Im, c1Re, c1Im);
    if (n0 > 1e-10) {
      const aRe = c0Re / n0, aIm = c0Im / n0;
      const bRe = c1Re / n0, bIm = c1Im / n0;
      U = matZero(2, 2);
      U.re[0] = aRe; U.im[0] = aIm;
      U.re[2] = bRe; U.im[2] = bIm;
      // Orthogonal unit column: [-conj(b), conj(a)]^T
      U.re[1] = -bRe; U.im[1] = bIm;
      U.re[3] = aRe; U.im[3] = -aIm;
    } else {
      U = matIdentity(2);
    }
  }

  const Tnorm = matScale(T, 1 / rmsScale);
  const nonUnitarityRatio = Math.min(1, matFrobeniusNorm(matSub(Tnorm, U)) / Math.sqrt(d));
  const conditionNumber =
    singularValues[singularValues.length - 1] > 1e-12
      ? singularValues[0] / singularValues[singularValues.length - 1]
      : Infinity;

  return {
    unitary: U,
    stretch: P,
    singularValues,
    rmsScale,
    nonUnitarityRatio: nonUnitarityRatio < 1e-13 ? 0 : nonUnitarityRatio,
    conditionNumber,
  };
}

/**
 * Dictionary 1: Oscillatory Phase-Locking Value (PLV) Dictionary.
 * Maps multi-channel complex analytic signals z_u(t) -> U(1) Cellular Sheaf:
 *   PLV_{u->v} = (1/T) sum_t (z_v(t) * conj(z_u(t))) / (|z_v(t)| |z_u(t)|) = r_{uv} * exp(i * theta_{uv})
 *   w_{uv} = r_{uv},   U_{u->v} = exp(i * theta_{uv}).
 * Manifestly gauge-covariant under local phase shifts z_u(t) -> exp(i * phi_u) z_u(t).
 */
export function inferPhaseLockingSheaf(
  nodeIds: string[],
  signals: Complex[][],
  minPlvThreshold = 0.15
): SheafNetwork {
  const n = nodeIds.length;
  const nodes: SheafNode[] = nodeIds.map((id, i) => {
    const ang = (i / Math.max(1, n)) * Math.PI * 2;
    const sig = signals[i] ?? [];
    const last = sig.length > 0 ? sig[sig.length - 1] : { re: 1, im: 0 };
    return {
      id,
      label: id,
      x: 280 + Math.cos(ang) * 160,
      y: 240 + Math.sin(ang) * 160,
      state: [last],
      isMeta: false,
    };
  });

  const edges: SheafEdge[] = [];
  let eid = 0;

  for (let u = 0; u < n; u++) {
    const su = signals[u];
    if (!su || su.length === 0) continue;
    for (let v = u + 1; v < n; v++) {
      const sv = signals[v];
      if (!sv || sv.length === 0) continue;
      const T = Math.min(su.length, sv.length);
      let reSum = 0;
      let imSum = 0;
      let valid = 0;

      for (let t = 0; t < T; t++) {
        const au = Math.hypot(su[t].re, su[t].im);
        const av = Math.hypot(sv[t].re, sv[t].im);
        if (au < 1e-12 || av < 1e-12) continue;
        // z_v * conj(z_u) / (|z_v| |z_u|)
        const inv = 1 / (au * av);
        reSum += (sv[t].re * su[t].re + sv[t].im * su[t].im) * inv;
        imSum += (sv[t].im * su[t].re - sv[t].re * su[t].im) * inv;
        valid++;
      }

      if (valid === 0) continue;
      const plvRe = reSum / valid;
      const plvIm = imSum / valid;
      const r = Math.hypot(plvRe, plvIm);
      if (r >= minPlvThreshold) {
        const theta = Math.atan2(plvIm, plvRe);
        edges.push({
          id: `plv_${eid++}`,
          source: nodeIds[u],
          target: nodeIds[v],
          weight: r,
          transport: unitaryU1(theta),
        });
      }
    }
  }

  return { stalkDim: 1, nodes, edges };
}

export interface EdgeTransportDiagnostic {
  edgeId: string;
  source: string;
  target: string;
  rSquared: number;
  polar: PolarDecompositionResult;
}

export interface LinearTransportSheafResult {
  network: SheafNetwork;
  diagnostics: EdgeTransportDiagnostic[];
  /** Mean non-unitarity across all inferred edges (0 = purely unitary, 1 = collapsed/dissipative) */
  meanNonUnitarity: number;
}

/**
 * Solve small d x d Hermitian ridge regression (X^H X + alpha I) W = X^H Y
 * for d in {1, 2}, returning T = W^H (so T x_u ≈ x_v).
 */
function fitComplexLinearMap(
  xu: Complex[][],
  xv: Complex[][],
  d: 1 | 2,
  ridge = 1e-6
): ComplexMatrix {
  const Tcount = Math.min(xu.length, xv.length);
  if (Tcount === 0) return matIdentity(d);

  // Gram G = sum_t x_u(t) x_u(t)^dagger + ridge * I  (d x d Hermitian)
  // Cross C = sum_t x_v(t) x_u(t)^dagger             (d x d)
  // Optimal T = C * G^{-1}
  const G = matZero(d, d);
  const C = matZero(d, d);

  for (let t = 0; t < Tcount; t++) {
    const u = xu[t];
    const v = xv[t];
    for (let a = 0; a < d; a++) {
      for (let b = 0; b < d; b++) {
        const uaRe = u[a]?.re ?? 0, uaIm = u[a]?.im ?? 0;
        const ubRe = u[b]?.re ?? 0, ubIm = u[b]?.im ?? 0;
        const vaRe = v[a]?.re ?? 0, vaIm = v[a]?.im ?? 0;
        // G[a,b] += u[a] * conj(u[b])
        G.re[a * d + b] += uaRe * ubRe + uaIm * ubIm;
        G.im[a * d + b] += uaIm * ubRe - uaRe * ubIm;
        // C[a,b] += v[a] * conj(u[b])
        C.re[a * d + b] += vaRe * ubRe + vaIm * ubIm;
        C.im[a * d + b] += vaIm * ubRe - vaRe * ubIm;
      }
    }
  }

  for (let i = 0; i < d; i++) G.re[i * d + i] += ridge;

  if (d === 1) {
    const g = G.re[0];
    const out = matZero(1, 1);
    out.re[0] = C.re[0] / g;
    out.im[0] = C.im[0] / g;
    return out;
  }

  // Exact 2x2 complex inverse of Hermitian G = [[a, b], [conj(b), c]]
  const a = G.re[0];
  const cVal = G.re[3];
  const bRe = G.re[1], bIm = G.im[1];
  const det = a * cVal - (bRe * bRe + bIm * bIm);
  if (Math.abs(det) < 1e-14) return matIdentity(2);

  const Ginv = matZero(2, 2);
  const invDet = 1 / det;
  Ginv.re[0] = cVal * invDet;
  Ginv.re[3] = a * invDet;
  Ginv.re[1] = -bRe * invDet;
  Ginv.im[1] = -bIm * invDet;
  Ginv.re[2] = -bRe * invDet;
  Ginv.im[2] = bIm * invDet;

  return matMul(C, Ginv);
}

/**
 * Dictionary 2: Linear-Transport Polar Dictionary for LLM Residual Streams / Recurrent-Depth States.
 * For each candidate edge (u, v), fits T_{u->v} x_u(t) ≈ x_v(t), extracts its closest unitary
 * U_{u->v} via polar decomposition, weights the edge by explained variance R^2, and reports
 * the dissipative non-unitarity ratio so non-unitary collapse is explicitly measured.
 */
export function inferLinearTransportSheaf(
  nodeIds: string[],
  trajectories: Complex[][][], // [nodeIdx][timeIdx][stalkComp]
  candidateEdges: [string, string][],
  stalkDim: 1 | 2
): LinearTransportSheafResult {
  const n = nodeIds.length;
  const idxOf = new Map<string, number>();
  nodeIds.forEach((id, i) => idxOf.set(id, i));

  const nodes: SheafNode[] = nodeIds.map((id, i) => {
    const ang = (i / Math.max(1, n)) * Math.PI * 2;
    const traj = trajectories[i] ?? [];
    const last =
      traj.length > 0
        ? traj[traj.length - 1]
        : Array.from({ length: stalkDim }, () => ({ re: 1, im: 0 }));
    return {
      id,
      label: id,
      x: 280 + Math.cos(ang) * 160,
      y: 240 + Math.sin(ang) * 160,
      state: last,
      isMeta: false,
    };
  });

  const edges: SheafEdge[] = [];
  const diagnostics: EdgeTransportDiagnostic[] = [];
  let nonUnitSum = 0;

  candidateEdges.forEach(([src, dst], idx) => {
    const u = idxOf.get(src);
    const v = idxOf.get(dst);
    if (u === undefined || v === undefined || u === v) return;

    const xu = trajectories[u];
    const xv = trajectories[v];
    if (!xu || !xv || xu.length === 0 || xv.length === 0) return;

    const Tmat = fitComplexLinearMap(xu, xv, stalkDim);
    const polar = polarDecomposeUnitary(Tmat);

    // Compute variance explained R^2 of Tmat on (xu -> xv)
    const Tlen = Math.min(xu.length, xv.length);
    let ssRes = 0;
    let ssTot = 0;
    for (let t = 0; t < Tlen; t++) {
      for (let a = 0; a < stalkDim; a++) {
        let predRe = 0;
        let predIm = 0;
        for (let b = 0; b < stalkDim; b++) {
          const tRe = Tmat.re[a * stalkDim + b];
          const tIm = Tmat.im[a * stalkDim + b];
          const xRe = xu[t][b]?.re ?? 0;
          const xIm = xu[t][b]?.im ?? 0;
          predRe += tRe * xRe - tIm * xIm;
          predIm += tRe * xIm + tIm * xRe;
        }
        const yRe = xv[t][a]?.re ?? 0;
        const yIm = xv[t][a]?.im ?? 0;
        const eRe = yRe - predRe;
        const eIm = yIm - predIm;
        ssRes += eRe * eRe + eIm * eIm;
        ssTot += yRe * yRe + yIm * yIm;
      }
    }

    const rSquared = ssTot > 1e-12 ? Math.max(0, Math.min(1, 1 - ssRes / ssTot)) : 0;
    const edgeId = `lt_${idx}`;

    edges.push({
      id: edgeId,
      source: src,
      target: dst,
      weight: rSquared,
      transport: polar.unitary,
    });
    diagnostics.push({
      edgeId,
      source: src,
      target: dst,
      rSquared,
      polar,
    });
    nonUnitSum += polar.nonUnitarityRatio;
  });

  const meanNonUnitarity = diagnostics.length > 0 ? nonUnitSum / diagnostics.length : 0;

  return {
    network: { stalkDim, nodes, edges },
    diagnostics,
    meanNonUnitarity,
  };
}
