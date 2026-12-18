/**
 * Pure TypeScript Complex Linear Algebra & Hermitian Eigensolver.
 * Zero React/DOM dependencies.
 */

export interface Complex {
  re: number;
  im: number;
}

export const C_ZERO: Complex = { re: 0, im: 0 };
export const C_ONE: Complex = { re: 1, im: 0 };
export const C_I: Complex = { re: 0, im: 1 };

export function c(re: number, im = 0): Complex {
  return { re, im };
}

export function cAdd(a: Complex, b: Complex): Complex {
  return { re: a.re + b.re, im: a.im + b.im };
}

export function cSub(a: Complex, b: Complex): Complex {
  return { re: a.re - b.re, im: a.im - b.im };
}

export function cMul(a: Complex, b: Complex): Complex {
  return {
    re: a.re * b.re - a.im * b.im,
    im: a.re * b.im + a.im * b.re,
  };
}

export function cDiv(a: Complex, b: Complex): Complex {
  const denom = b.re * b.re + b.im * b.im;
  if (denom === 0) return { re: 0, im: 0 };
  return {
    re: (a.re * b.re + a.im * b.im) / denom,
    im: (a.im * b.re - a.re * b.im) / denom,
  };
}

export function cConj(a: Complex): Complex {
  return { re: a.re, im: -a.im };
}

export function cScale(a: Complex, s: number): Complex {
  return { re: a.re * s, im: a.im * s };
}

export function cAbs2(a: Complex): number {
  return a.re * a.re + a.im * a.im;
}

export function cAbs(a: Complex): number {
  return Math.hypot(a.re, a.im);
}

export function cArg(a: Complex): number {
  return Math.atan2(a.im, a.re);
}

export function cExp(theta: number): Complex {
  return { re: Math.cos(theta), im: Math.sin(theta) };
}

export interface ComplexVector {
  length: number;
  re: Float64Array;
  im: Float64Array;
}

export function vecZero(length: number): ComplexVector {
  return {
    length,
    re: new Float64Array(length),
    im: new Float64Array(length),
  };
}

export function vecClone(v: ComplexVector): ComplexVector {
  return {
    length: v.length,
    re: new Float64Array(v.re),
    im: new Float64Array(v.im),
  };
}

export function vecFromComplex(arr: Complex[]): ComplexVector {
  const re = new Float64Array(arr.length);
  const im = new Float64Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    re[i] = arr[i].re;
    im[i] = arr[i].im;
  }
  return { length: arr.length, re, im };
}

export function vecAdd(a: ComplexVector, b: ComplexVector): ComplexVector {
  const out = vecZero(a.length);
  for (let i = 0; i < a.length; i++) {
    out.re[i] = a.re[i] + b.re[i];
    out.im[i] = a.im[i] + b.im[i];
  }
  return out;
}

export function vecSub(a: ComplexVector, b: ComplexVector): ComplexVector {
  const out = vecZero(a.length);
  for (let i = 0; i < a.length; i++) {
    out.re[i] = a.re[i] - b.re[i];
    out.im[i] = a.im[i] - b.im[i];
  }
  return out;
}

export function vecScale(v: ComplexVector, s: number): ComplexVector {
  const out = vecZero(v.length);
  for (let i = 0; i < v.length; i++) {
    out.re[i] = v.re[i] * s;
    out.im[i] = v.im[i] * s;
  }
  return out;
}

export function vecNorm2(v: ComplexVector): number {
  let sum = 0;
  for (let i = 0; i < v.length; i++) {
    sum += v.re[i] * v.re[i] + v.im[i] * v.im[i];
  }
  return sum;
}

export function vecNorm(v: ComplexVector): number {
  return Math.sqrt(vecNorm2(v));
}

/** Hermitian inner product <u, v> = u^dagger * v */
export function vecInnerProduct(u: ComplexVector, v: ComplexVector): Complex {
  let re = 0;
  let im = 0;
  for (let i = 0; i < u.length; i++) {
    // conj(u[i]) * v[i] = (u.re - i u.im)(v.re + i v.im)
    re += u.re[i] * v.re[i] + u.im[i] * v.im[i];
    im += u.re[i] * v.im[i] - u.im[i] * v.re[i];
  }
  return { re, im };
}

export interface ComplexMatrix {
  rows: number;
  cols: number;
  re: Float64Array;
  im: Float64Array;
}

export function matZero(rows: number, cols = rows): ComplexMatrix {
  return {
    rows,
    cols,
    re: new Float64Array(rows * cols),
    im: new Float64Array(rows * cols),
  };
}

export function matIdentity(n: number): ComplexMatrix {
  const m = matZero(n, n);
  for (let i = 0; i < n; i++) {
    m.re[i * n + i] = 1;
  }
  return m;
}

export function matClone(a: ComplexMatrix): ComplexMatrix {
  return {
    rows: a.rows,
    cols: a.cols,
    re: new Float64Array(a.re),
    im: new Float64Array(a.im),
  };
}

export function matGet(a: ComplexMatrix, r: number, col: number): Complex {
  const idx = r * a.cols + col;
  return { re: a.re[idx], im: a.im[idx] };
}

export function matSet(a: ComplexMatrix, r: number, col: number, val: Complex): void {
  const idx = r * a.cols + col;
  a.re[idx] = val.re;
  a.im[idx] = val.im;
}

export function matAdd(a: ComplexMatrix, b: ComplexMatrix): ComplexMatrix {
  const out = matZero(a.rows, a.cols);
  const len = a.re.length;
  for (let i = 0; i < len; i++) {
    out.re[i] = a.re[i] + b.re[i];
    out.im[i] = a.im[i] + b.im[i];
  }
  return out;
}

export function matSub(a: ComplexMatrix, b: ComplexMatrix): ComplexMatrix {
  const out = matZero(a.rows, a.cols);
  const len = a.re.length;
  for (let i = 0; i < len; i++) {
    out.re[i] = a.re[i] - b.re[i];
    out.im[i] = a.im[i] - b.im[i];
  }
  return out;
}

export function matScale(a: ComplexMatrix, s: number): ComplexMatrix {
  const out = matZero(a.rows, a.cols);
  const len = a.re.length;
  for (let i = 0; i < len; i++) {
    out.re[i] = a.re[i] * s;
    out.im[i] = a.im[i] * s;
  }
  return out;
}

export function matMul(a: ComplexMatrix, b: ComplexMatrix): ComplexMatrix {
  const m = a.rows;
  const k = a.cols;
  const n = b.cols;
  const out = matZero(m, n);
  for (let i = 0; i < m; i++) {
    const iRowA = i * k;
    const iRowOut = i * n;
    for (let p = 0; p < k; p++) {
      const aRe = a.re[iRowA + p];
      const aIm = a.im[iRowA + p];
      if (aRe === 0 && aIm === 0) continue;
      const pRowB = p * n;
      for (let j = 0; j < n; j++) {
        const bRe = b.re[pRowB + j];
        const bIm = b.im[pRowB + j];
        out.re[iRowOut + j] += aRe * bRe - aIm * bIm;
        out.im[iRowOut + j] += aRe * bIm + aIm * bRe;
      }
    }
  }
  return out;
}

export function matDagger(a: ComplexMatrix): ComplexMatrix {
  const out = matZero(a.cols, a.rows);
  for (let i = 0; i < a.rows; i++) {
    for (let j = 0; j < a.cols; j++) {
      const src = i * a.cols + j;
      const dst = j * a.rows + i;
      out.re[dst] = a.re[src];
      out.im[dst] = -a.im[src];
    }
  }
  return out;
}

export function matTrace(a: ComplexMatrix): Complex {
  const n = Math.min(a.rows, a.cols);
  let re = 0;
  let im = 0;
  for (let i = 0; i < n; i++) {
    const idx = i * a.cols + i;
    re += a.re[idx];
    im += a.im[idx];
  }
  return { re, im };
}

export function matFrobeniusNorm(a: ComplexMatrix): number {
  let sum = 0;
  for (let i = 0; i < a.re.length; i++) {
    sum += a.re[i] * a.re[i] + a.im[i] * a.im[i];
  }
  return Math.sqrt(sum);
}

export function matVecMul(a: ComplexMatrix, v: ComplexVector): ComplexVector {
  const out = vecZero(a.rows);
  for (let i = 0; i < a.rows; i++) {
    let re = 0;
    let im = 0;
    const rowOff = i * a.cols;
    for (let j = 0; j < a.cols; j++) {
      const aRe = a.re[rowOff + j];
      const aIm = a.im[rowOff + j];
      const vRe = v.re[j];
      const vIm = v.im[j];
      re += aRe * vRe - aIm * vIm;
      im += aRe * vIm + aIm * vRe;
    }
    out.re[i] = re;
    out.im[i] = im;
  }
  return out;
}

/** Deterministic seeded PRNG (Mulberry32) */
export function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** U(1) unitary generator: [exp(i * theta)] */
export function unitaryU1(theta: number): ComplexMatrix {
  const m = matZero(1, 1);
  m.re[0] = Math.cos(theta);
  m.im[0] = Math.sin(theta);
  return m;
}

/**
 * U(2) unitary generator parameterized by global phase alpha and SU(2) Euler angles (theta, phi, lambda):
 * U = e^(i*alpha) * [[ e^(i*phi)*cos(theta/2),  e^(i*lambda)*sin(theta/2)],
 *                    [-e^(-i*lambda)*sin(theta/2), e^(-i*phi)*cos(theta/2)]]
 */
export function unitaryU2(
  alpha: number,
  theta: number,
  phi: number,
  lambda: number
): ComplexMatrix {
  const m = matZero(2, 2);
  const ct = Math.cos(theta * 0.5);
  const st = Math.sin(theta * 0.5);

  // (0,0): exp(i*(alpha + phi)) * cos(theta/2)
  m.re[0] = Math.cos(alpha + phi) * ct;
  m.im[0] = Math.sin(alpha + phi) * ct;

  // (0,1): exp(i*(alpha + lambda)) * sin(theta/2)
  m.re[1] = Math.cos(alpha + lambda) * st;
  m.im[1] = Math.sin(alpha + lambda) * st;

  // (1,0): -exp(i*(alpha - lambda)) * sin(theta/2)
  m.re[2] = -Math.cos(alpha - lambda) * st;
  m.im[2] = -Math.sin(alpha - lambda) * st;

  // (1,1): exp(i*(alpha - phi)) * cos(theta/2)
  m.re[3] = Math.cos(alpha - phi) * ct;
  m.im[3] = Math.sin(alpha - phi) * ct;

  return m;
}

export interface U2Params {
  alpha: number;
  theta: number;
  phi: number;
  lambda: number;
}

/** Extract approximate U(2) Euler parameters from a 2x2 unitary matrix. */
export function extractU2Params(U: ComplexMatrix): U2Params {
  // det(U) = e^(i*2*alpha)
  const u00 = { re: U.re[0], im: U.im[0] };
  const u01 = { re: U.re[1], im: U.im[1] };
  const u10 = { re: U.re[2], im: U.im[2] };
  const u11 = { re: U.re[3], im: U.im[3] };
  const det = cSub(cMul(u00, u11), cMul(u01, u10));
  const alpha = 0.5 * cArg(det);

  const eMinusAlpha = cExp(-alpha);
  const s00 = cMul(u00, eMinusAlpha);
  const s01 = cMul(u01, eMinusAlpha);

  const ct = Math.min(1, Math.max(0, cAbs(s00)));
  const st = Math.min(1, Math.max(0, cAbs(s01)));
  const theta = 2 * Math.atan2(st, ct);
  const phi = ct > 1e-9 ? cArg(s00) : 0;
  const lambda = st > 1e-9 ? cArg(s01) : 0;

  return { alpha, theta, phi, lambda };
}

/** Generate a random unitary matrix in U(d) (d in {1, 2}). */
export function randomUnitary(d: 1 | 2, rng: () => number = Math.random): ComplexMatrix {
  if (d === 1) {
    return unitaryU1((rng() * 2 - 1) * Math.PI);
  }
  const alpha = (rng() * 2 - 1) * Math.PI;
  // Haar measure on SU(2): cos^2(theta/2) uniform on [0, 1] => theta = 2 * acos(sqrt(u))
  const theta = 2 * Math.acos(Math.sqrt(rng()));
  const phi = (rng() * 2 - 1) * Math.PI;
  const lambda = (rng() * 2 - 1) * Math.PI;
  return unitaryU2(alpha, theta, phi, lambda);
}

export interface HermitianEigenResult {
  eigenvalues: Float64Array; // sorted ascending
  eigenvectors: ComplexVector[]; // orthonormal columns psi_k
}

/**
 * Deterministic Complex Jacobi Eigenvalue Algorithm for N x N Hermitian matrices.
 * Handles up to 128 x 128 in real time to near machine precision (~1e-13).
 */
export function hermitianEigen(matrix: ComplexMatrix, maxSweeps = 60): HermitianEigenResult {
  const n = matrix.rows;
  if (n === 0) {
    return { eigenvalues: new Float64Array(0), eigenvectors: [] };
  }
  if (n === 1) {
    const v = vecZero(1);
    v.re[0] = 1;
    return {
      eigenvalues: new Float64Array([matrix.re[0]]),
      eigenvectors: [v],
    };
  }

  // Symmetrize input into working Hermitian copy A = (M + M^dagger) / 2
  const aRe = new Float64Array(n * n);
  const aIm = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    aRe[i * n + i] = matrix.re[i * n + i];
    aIm[i * n + i] = 0;
    for (let j = i + 1; j < n; j++) {
      const ij = i * n + j;
      const ji = j * n + i;
      const re = 0.5 * (matrix.re[ij] + matrix.re[ji]);
      const im = 0.5 * (matrix.im[ij] - matrix.im[ji]);
      aRe[ij] = re;
      aIm[ij] = im;
      aRe[ji] = re;
      aIm[ji] = -im;
    }
  }

  // Eigenvector matrix V initialized to I
  const vRe = new Float64Array(n * n);
  const vIm = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    vRe[i * n + i] = 1;
  }

  // Scale reference for convergence tolerance
  let frob2 = 0;
  for (let i = 0; i < n * n; i++) {
    frob2 += aRe[i] * aRe[i] + aIm[i] * aIm[i];
  }
  const scale = Math.sqrt(frob2 / n) || 1;
  const eps = 1e-14 * scale;

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let offNorm2 = 0;
    for (let p = 0; p < n - 1; p++) {
      const pOff = p * n;
      for (let q = p + 1; q < n; q++) {
        const re = aRe[pOff + q];
        const im = aIm[pOff + q];
        offNorm2 += re * re + im * im;
      }
    }
    const offNorm = Math.sqrt(2 * offNorm2);
    if (offNorm <= eps) break;

    // Dynamic threshold for first 3 sweeps to accelerate convergence
    const threshold = sweep < 3 ? (0.2 * offNorm) / (n * n) : 0;

    for (let p = 0; p < n - 1; p++) {
      const pRow = p * n;
      for (let q = p + 1; q < n; q++) {
        const pq = pRow + q;
        const apqRe = aRe[pq];
        const apqIm = aIm[pq];
        const r = Math.hypot(apqRe, apqIm);
        if (r <= threshold || r <= 1e-16 * scale) continue;

        const app = aRe[pRow + p];
        const aqq = aRe[q * n + q];

        // Phase unit vector w = A_pq / |A_pq| = wRe + i wIm
        const invR = 1 / r;
        const wRe = apqRe * invR;
        const wIm = apqIm * invR;

        // Compute real Jacobi rotation parameters (c, s)
        const tau = (app - aqq) / (2 * r);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const cos = 1 / Math.sqrt(1 + t * t);
        const sin = t * cos;

        // Update diagonal elements
        aRe[pRow + p] = app + t * r;
        aIm[pRow + p] = 0;
        aRe[q * n + q] = aqq - t * r;
        aIm[q * n + q] = 0;
        aRe[pq] = 0;
        aIm[pq] = 0;
        aRe[q * n + p] = 0;
        aIm[q * n + p] = 0;

        // Complex rotation coefficients:
        // sw = sin * w, swConj = sin * conj(w)
        const swRe = sin * wRe;
        const swIm = sin * wIm;
        const swcRe = sin * wRe;
        const swcIm = -sin * wIm;

        // Update rows/cols k != p, q
        for (let k = 0; k < n; k++) {
          if (k === p || k === q) continue;
          const kRow = k * n;
          const kp = kRow + p;
          const kq = kRow + q;

          const akpRe = aRe[kp];
          const akpIm = aIm[kp];
          const akqRe = aRe[kq];
          const akqIm = aIm[kq];

          // A'_kp = cos * A_kp + (sin * conj(w)) * A_kq
          const newKpRe = cos * akpRe + (swcRe * akqRe - swcIm * akqIm);
          const newKpIm = cos * akpIm + (swcRe * akqIm + swcIm * akqRe);

          // A'_kq = -(sin * w) * A_kp + cos * A_kq
          const newKqRe = -(swRe * akpRe - swIm * akpIm) + cos * akqRe;
          const newKqIm = -(swRe * akpIm + swIm * akpRe) + cos * akqIm;

          aRe[kp] = newKpRe;
          aIm[kp] = newKpIm;
          aRe[kq] = newKqRe;
          aIm[kq] = newKqIm;

          // Maintain exact Hermiticity: A'_pk = conj(A'_kp), A'_qk = conj(A'_kq)
          aRe[pRow + k] = newKpRe;
          aIm[pRow + k] = -newKpIm;
          aRe[q * n + k] = newKqRe;
          aIm[q * n + k] = -newKqIm;
        }

        // Accumulate eigenvectors V = V * U
        for (let k = 0; k < n; k++) {
          const kRow = k * n;
          const kp = kRow + p;
          const kq = kRow + q;

          const vkpRe = vRe[kp];
          const vkpIm = vIm[kp];
          const vkqRe = vRe[kq];
          const vkqIm = vIm[kq];

          vRe[kp] = cos * vkpRe + (swcRe * vkqRe - swcIm * vkqIm);
          vIm[kp] = cos * vkpIm + (swcRe * vkqIm + swcIm * vkqRe);

          vRe[kq] = -(swRe * vkpRe - swIm * vkpIm) + cos * vkqRe;
          vIm[kq] = -(swRe * vkpIm + swIm * vkpRe) + cos * vkqIm;
        }
      }
    }
  }

  // Extract eigenvalues and sort ascending
  const order = Array.from({ length: n }, (_, i) => i);
  order.sort((i, j) => aRe[i * n + i] - aRe[j * n + j]);

  const eigenvalues = new Float64Array(n);
  const eigenvectors: ComplexVector[] = new Array(n);
  for (let colIdx = 0; colIdx < n; colIdx++) {
    const srcCol = order[colIdx];
    const val = aRe[srcCol * n + srcCol];
    eigenvalues[colIdx] = Math.abs(val) < 1e-14 ? 0 : val;
    const vec = vecZero(n);
    for (let r = 0; r < n; r++) {
      vec.re[r] = vRe[r * n + srcCol];
      vec.im[r] = vIm[r * n + srcCol];
    }
    eigenvectors[colIdx] = vec;
  }

  return { eigenvalues, eigenvectors };
}

export interface RealSymmetricEigenResult {
  eigenvalues: Float64Array; // sorted ascending
  eigenvectors: Float64Array[]; // orthonormal columns
}

/**
 * Fast Real Symmetric Jacobi Eigensolver for scalar graph Laplacians & MDS.
 */
export function realSymmetricEigen(
  matrix: Float64Array,
  n: number,
  maxSweeps = 60
): RealSymmetricEigenResult {
  if (n === 0) {
    return { eigenvalues: new Float64Array(0), eigenvectors: [] };
  }
  if (n === 1) {
    return {
      eigenvalues: new Float64Array([matrix[0]]),
      eigenvectors: [new Float64Array([1])],
    };
  }

  const A = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    A[i * n + i] = matrix[i * n + i];
    for (let j = i + 1; j < n; j++) {
      const avg = 0.5 * (matrix[i * n + j] + matrix[j * n + i]);
      A[i * n + j] = avg;
      A[j * n + i] = avg;
    }
  }

  const V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) V[i * n + i] = 1;

  let frob2 = 0;
  for (let i = 0; i < n * n; i++) frob2 += A[i] * A[i];
  const scale = Math.sqrt(frob2 / n) || 1;
  const eps = 1e-14 * scale;

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let off2 = 0;
    for (let p = 0; p < n - 1; p++) {
      const pRow = p * n;
      for (let q = p + 1; q < n; q++) {
        const val = A[pRow + q];
        off2 += val * val;
      }
    }
    const offNorm = Math.sqrt(2 * off2);
    if (offNorm <= eps) break;

    const threshold = sweep < 3 ? (0.2 * offNorm) / (n * n) : 0;

    for (let p = 0; p < n - 1; p++) {
      const pRow = p * n;
      for (let q = p + 1; q < n; q++) {
        const apq = A[pRow + q];
        const absApq = Math.abs(apq);
        if (absApq <= threshold || absApq <= 1e-16 * scale) continue;

        const app = A[pRow + p];
        const aqq = A[q * n + q];
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const cos = 1 / Math.sqrt(1 + t * t);
        const sin = t * cos;

        A[pRow + p] = app - t * apq;
        A[q * n + q] = aqq + t * apq;
        A[pRow + q] = 0;
        A[q * n + p] = 0;

        for (let k = 0; k < n; k++) {
          if (k === p || k === q) continue;
          const akp = A[k * n + p];
          const akq = A[k * n + q];
          const newKp = cos * akp - sin * akq;
          const newKq = sin * akp + cos * akq;
          A[k * n + p] = newKp;
          A[pRow + k] = newKp;
          A[k * n + q] = newKq;
          A[q * n + k] = newKq;
        }

        for (let k = 0; k < n; k++) {
          const vkp = V[k * n + p];
          const vkq = V[k * n + q];
          V[k * n + p] = cos * vkp - sin * vkq;
          V[k * n + q] = sin * vkp + cos * vkq;
        }
      }
    }
  }

  const order = Array.from({ length: n }, (_, i) => i);
  order.sort((i, j) => A[i * n + i] - A[j * n + j]);

  const eigenvalues = new Float64Array(n);
  const eigenvectors: Float64Array[] = new Array(n);
  for (let col = 0; col < n; col++) {
    const src = order[col];
    const val = A[src * n + src];
    eigenvalues[col] = Math.abs(val) < 1e-14 ? 0 : val;
    const vec = new Float64Array(n);
    for (let r = 0; r < n; r++) {
      vec[r] = V[r * n + src];
    }
    eigenvectors[col] = vec;
  }

  return { eigenvalues, eigenvectors };
}
