/**
 * Emergent Diffusion Metric, Classical MDS 3D Embedding, and Procrustes Temporal Alignment.
 * Zero React/DOM dependencies.
 */

import { HermitianEigenResult, realSymmetricEigen } from './linalg';
import { SheafNetwork, computeDirichletEnergy } from './sheaf';

export type Vec3 = [number, number, number];

export interface DiffusionGeometryResult {
  /** Pairwise spectral diffusion distance matrix D_tau(u, v) (n x n flat Float64Array) */
  distanceMatrix: Float64Array;
  /** Pairwise squared diffusion distance matrix D_tau^2(u, v) */
  distanceSquaredMatrix: Float64Array;
  /** 3D MDS coordinates keyed by nodeId */
  positions: Map<string, Vec3>;
  /** Per-node local frustration (incident Dirichlet energy) */
  nodeFrustrations: Map<string, number>;
  /** Maximum local frustration across all nodes (for color normalization) */
  maxFrustration: number;
  /** Bounding radius of the 3D point cloud */
  boundingRadius: number;
}

/**
 * Compute pairwise spectral diffusion distances:
 *   d_tau^2(u, v) = sum_k exp(-2 * tau * lambda_k) * || psi_k(u) - psi_k(v) ||^2
 * where psi_k(u) in C^d is the stalk slice of eigenvector k at node u.
 */
export function computeDiffusionDistanceMatrix(
  nodeCount: number,
  stalkDim: 1 | 2,
  eigen: HermitianEigenResult,
  tau: number
): { dist: Float64Array; distSq: Float64Array } {
  const n = nodeCount;
  const d = stalkDim;
  const N = eigen.eigenvalues.length;
  const distSq = new Float64Array(n * n);
  const dist = new Float64Array(n * n);

  if (n <= 1 || N === 0) {
    return { dist, distSq };
  }

  // Precompute decay weights exp(-2 * tau * lambda_k)
  const weights = new Float64Array(N);
  for (let k = 0; k < N; k++) {
    const lam = Math.max(0, eigen.eigenvalues[k]);
    weights[k] = Math.exp(-2 * tau * lam);
  }

  for (let u = 0; u < n; u++) {
    const uOff = u * d;
    for (let v = u + 1; v < n; v++) {
      const vOff = v * d;
      let sum = 0;
      for (let k = 0; k < N; k++) {
        const w = weights[k];
        if (w < 1e-15) continue;
        const psi = eigen.eigenvectors[k];
        let diff2 = 0;
        for (let a = 0; a < d; a++) {
          const dRe = psi.re[uOff + a] - psi.re[vOff + a];
          const dIm = psi.im[uOff + a] - psi.im[vOff + a];
          diff2 += dRe * dRe + dIm * dIm;
        }
        sum += w * diff2;
      }
      distSq[u * n + v] = sum;
      distSq[v * n + u] = sum;
      const dVal = Math.sqrt(Math.max(0, sum));
      dist[u * n + v] = dVal;
      dist[v * n + u] = dVal;
    }
  }

  return { dist, distSq };
}

/**
 * Classical Multidimensional Scaling (MDS) from squared distance matrix D^2 into R^3.
 */
export function classicalMDS3D(distSq: Float64Array, n: number): Vec3[] {
  if (n === 0) return [];
  if (n === 1) return [[0, 0, 0]];

  // Row means, col means, grand mean of D^2
  const rowMean = new Float64Array(n);
  let grandSum = 0;
  for (let i = 0; i < n; i++) {
    let s = 0;
    const rowOff = i * n;
    for (let j = 0; j < n; j++) {
      s += distSq[rowOff + j];
    }
    rowMean[i] = s / n;
    grandSum += s;
  }
  const grandMean = grandSum / (n * n);

  // Double-centered Gram matrix B = -0.5 * J * D^2 * J
  const B = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    const rowOff = i * n;
    for (let j = 0; j < n; j++) {
      B[rowOff + j] = -0.5 * (distSq[rowOff + j] - rowMean[i] - rowMean[j] + grandMean);
    }
  }

  const eig = realSymmetricEigen(B, n);
  // Eigenvalues are sorted ascending; take top 3 from the end
  const coords: Vec3[] = Array.from({ length: n }, () => [0, 0, 0]);

  for (let axis = 0; axis < 3; axis++) {
    const eigIdx = n - 1 - axis;
    if (eigIdx < 0) break;
    const val = eig.eigenvalues[eigIdx];
    if (val <= 1e-12) continue;
    const scale = Math.sqrt(val);
    const vec = eig.eigenvectors[eigIdx];
    for (let i = 0; i < n; i++) {
      coords[i][axis] = vec[i] * scale;
    }
  }

  return coords;
}

/**
 * Compute 3x3 orthogonal Procrustes matrix R in O(3) minimizing || Q R - P ||_F
 * where P and Q are centered m x 3 point matrices.
 * Allowing R in O(3) (rotations + reflections) smoothly cancels MDS eigenvector sign flips.
 */
function orthogonalProcrustes3x3(P: Vec3[], Q: Vec3[]): Float64Array {
  const m = P.length;
  // H = Q^T * P (3 x 3)
  const H = new Float64Array(9);
  for (let i = 0; i < m; i++) {
    const q = Q[i];
    const p = P[i];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        H[r * 3 + c] += q[r] * p[c];
      }
    }
  }

  // Compute H^T * H (3 x 3 symmetric)
  const HtH = new Float64Array(9);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      let s = 0;
      for (let k = 0; k < 3; k++) {
        s += H[k * 3 + r] * H[k * 3 + c];
      }
      HtH[r * 3 + c] = s;
    }
  }

  const eig = realSymmetricEigen(HtH, 3);
  // Order descending: indices 2, 1, 0
  const Vcols: Vec3[] = [
    [eig.eigenvectors[2][0], eig.eigenvectors[2][1], eig.eigenvectors[2][2]],
    [eig.eigenvectors[1][0], eig.eigenvectors[1][1], eig.eigenvectors[1][2]],
    [eig.eigenvectors[0][0], eig.eigenvectors[0][1], eig.eigenvectors[0][2]],
  ];
  const sigmas = [
    Math.sqrt(Math.max(0, eig.eigenvalues[2])),
    Math.sqrt(Math.max(0, eig.eigenvalues[1])),
    Math.sqrt(Math.max(0, eig.eigenvalues[0])),
  ];

  // Compute U columns u_k = (H * v_k) / sigma_k
  const Ucols: Vec3[] = [];
  for (let k = 0; k < 3; k++) {
    if (sigmas[k] > 1e-8) {
      const v = Vcols[k];
      const invS = 1 / sigmas[k];
      const u: Vec3 = [
        (H[0] * v[0] + H[1] * v[1] + H[2] * v[2]) * invS,
        (H[3] * v[0] + H[4] * v[1] + H[5] * v[2]) * invS,
        (H[6] * v[0] + H[7] * v[1] + H[8] * v[2]) * invS,
      ];
      // Normalize for safety
      const norm = Math.hypot(u[0], u[1], u[2]) || 1;
      Ucols.push([u[0] / norm, u[1] / norm, u[2] / norm]);
    }
  }

  // Complete orthonormal basis for U if rank < 3
  const basisCandidates: Vec3[] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  while (Ucols.length < 3) {
    if (Ucols.length === 2) {
      const a = Ucols[0];
      const b = Ucols[1];
      const cr: Vec3 = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
      ];
      const nrm = Math.hypot(cr[0], cr[1], cr[2]);
      if (nrm > 1e-8) {
        Ucols.push([cr[0] / nrm, cr[1] / nrm, cr[2] / nrm]);
        continue;
      }
    }
    // Gram-Schmidt with standard basis
    let added = false;
    for (const cand of basisCandidates) {
      const v: Vec3 = [cand[0], cand[1], cand[2]];
      for (const u of Ucols) {
        const dot = v[0] * u[0] + v[1] * u[1] + v[2] * u[2];
        v[0] -= dot * u[0];
        v[1] -= dot * u[1];
        v[2] -= dot * u[2];
      }
      const nrm = Math.hypot(v[0], v[1], v[2]);
      if (nrm > 1e-6) {
        Ucols.push([v[0] / nrm, v[1] / nrm, v[2] / nrm]);
        added = true;
        break;
      }
    }
    if (!added) break;
  }

  // R = U * V^T (row r, col c = sum_k Ucols[k][r] * Vcols[k][c])
  const R = new Float64Array(9);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      let s = 0;
      for (let k = 0; k < 3; k++) {
        s += Ucols[k][r] * Vcols[k][c];
      }
      R[r * 3 + c] = s;
    }
  }
  return R;
}

/**
 * Align current 3D positions to previous frame's positions via orthogonal Procrustes
 * so the 3D manifold never randomly flips or jumps while sliders move.
 */
export function alignProcrustes3D(
  current: Map<string, Vec3>,
  previous?: Map<string, Vec3>
): Map<string, Vec3> {
  if (!previous || previous.size < 2 || current.size < 2) {
    return current;
  }

  const commonIds: string[] = [];
  for (const id of current.keys()) {
    if (previous.has(id)) commonIds.push(id);
  }
  if (commonIds.length < 2) return current;

  // Compute centroids of common points
  const meanP: Vec3 = [0, 0, 0];
  const meanQ: Vec3 = [0, 0, 0];
  for (const id of commonIds) {
    const p = previous.get(id)!;
    const q = current.get(id)!;
    meanP[0] += p[0];
    meanP[1] += p[1];
    meanP[2] += p[2];
    meanQ[0] += q[0];
    meanQ[1] += q[1];
    meanQ[2] += q[2];
  }
  const invM = 1 / commonIds.length;
  meanP[0] *= invM;
  meanP[1] *= invM;
  meanP[2] *= invM;
  meanQ[0] *= invM;
  meanQ[1] *= invM;
  meanQ[2] *= invM;

  const P: Vec3[] = commonIds.map((id) => {
    const p = previous.get(id)!;
    return [p[0] - meanP[0], p[1] - meanP[1], p[2] - meanP[2]];
  });
  const Q: Vec3[] = commonIds.map((id) => {
    const q = current.get(id)!;
    return [q[0] - meanQ[0], q[1] - meanQ[1], q[2] - meanQ[2]];
  });

  const R = orthogonalProcrustes3x3(P, Q);

  // Apply q' = (q - meanQ) * R + meanP
  const aligned = new Map<string, Vec3>();
  for (const [id, q] of current.entries()) {
    const dx = q[0] - meanQ[0];
    const dy = q[1] - meanQ[1];
    const dz = q[2] - meanQ[2];
    aligned.set(id, [
      dx * R[0] + dy * R[3] + dz * R[6],
      dx * R[1] + dy * R[4] + dz * R[7],
      dx * R[2] + dy * R[5] + dz * R[8],
    ]);
  }
  return aligned;
}

/**
 * Full emergent diffusion geometry pipeline:
 * 1. Pairwise diffusion distances D_tau
 * 2. Classical MDS into R^3
 * 3. Smooth Procrustes alignment against previous frame
 * 4. Per-node local frustration
 */
export function computeDiffusionGeometry(
  network: SheafNetwork,
  eigen: HermitianEigenResult,
  tau: number,
  previousPositions?: Map<string, Vec3>
): DiffusionGeometryResult {
  const n = network.nodes.length;
  const { dist, distSq } = computeDiffusionDistanceMatrix(n, network.stalkDim, eigen, tau);
  const rawCoords = classicalMDS3D(distSq, n);

  const rawMap = new Map<string, Vec3>();
  for (let i = 0; i < n; i++) {
    rawMap.set(network.nodes[i].id, rawCoords[i]);
  }

  const positions = alignProcrustes3D(rawMap, previousPositions);

  let boundingRadius = 0;
  for (const pos of positions.values()) {
    const r = Math.hypot(pos[0], pos[1], pos[2]);
    if (r > boundingRadius) boundingRadius = r;
  }

  const { nodeFrustrations } = computeDirichletEnergy(network);
  let maxFrustration = 0;
  for (const val of nodeFrustrations.values()) {
    if (val > maxFrustration) maxFrustration = val;
  }

  return {
    distanceMatrix: dist,
    distanceSquaredMatrix: distSq,
    positions,
    nodeFrustrations,
    maxFrustration,
    boundingRadius,
  };
}
