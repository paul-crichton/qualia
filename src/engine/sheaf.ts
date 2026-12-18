/**
 * Cellular Sheaf, Sheaf Laplacian, Fundamental Cycle Holonomy & Gauge Invariance.
 * Zero React/DOM dependencies.
 */

import {
  Complex,
  ComplexMatrix,
  ComplexVector,
  HermitianEigenResult,
  hermitianEigen,
  matDagger,
  matIdentity,
  matMul,
  matTrace,
  matVecMul,
  matZero,
  randomUnitary,
  vecFromComplex,
  vecZero,
} from './linalg';

export interface SheafNode {
  id: string;
  label?: string;
  x: number;
  y: number;
  /** Local stalk state x_v in C^d */
  state: Complex[];
  /** Whether node belongs to the metacognitive sub-network S_meta */
  isMeta: boolean;
  /** Optional structural group/hemisphere tag */
  group?: number;
}

export interface SheafEdge {
  id: string;
  source: string;
  target: string;
  /** Physical coupling weight w_e >= 0 */
  weight: number;
  /** Unitary parallel transport U_{source -> target} in U(d) */
  transport: ComplexMatrix;
  /** Optional flag for corpus callosum / bridge edges */
  isBridge?: boolean;
}

export interface SheafNetwork {
  stalkDim: 1 | 2;
  nodes: SheafNode[];
  edges: SheafEdge[];
}

export interface WilsonLoop {
  id: string;
  chordEdgeId: string;
  nodeIds: string[];
  edgeIds: string[];
  holonomy: ComplexMatrix;
  trace: Complex;
  /** Gauge curvature C_gamma = Re(Tr(I - H_gamma)) */
  curvature: number;
}

export interface SpanningForestResult {
  treeEdgeIds: Set<string>;
  chordEdgeIds: Set<string>;
  components: number;
  cycles: WilsonLoop[];
  totalCurvature: number;
  betti0: number;
  betti1: number;
}

export interface SheafSpectralAnalysis {
  laplacian: ComplexMatrix;
  normalizedLaplacian: ComplexMatrix;
  eigen: HermitianEigenResult;
  frustrationFloor: number;
  dirichletEnergy: number;
  edgeEnergies: Map<string, number>;
  nodeFrustrations: Map<string, number>;
  forest: SpanningForestResult;
}

/** Flatten all node states into a single ComplexVector of length |V| * d */
export function packNetworkState(network: SheafNetwork): ComplexVector {
  const d = network.stalkDim;
  const v = vecZero(network.nodes.length * d);
  for (let i = 0; i < network.nodes.length; i++) {
    const st = network.nodes[i].state;
    for (let k = 0; k < d; k++) {
      const cVal = st[k] ?? { re: 0, im: 0 };
      v.re[i * d + k] = cVal.re;
      v.im[i * d + k] = cVal.im;
    }
  }
  return v;
}

/** Unpack a ComplexVector of length |V| * d back into per-node stalk states (returns cloned network) */
export function unpackNetworkState(network: SheafNetwork, stateVec: ComplexVector): SheafNetwork {
  const d = network.stalkDim;
  const nodes = network.nodes.map((node, i) => {
    const state: Complex[] = new Array(d);
    for (let k = 0; k < d; k++) {
      state[k] = {
        re: stateVec.re[i * d + k],
        im: stateVec.im[i * d + k],
      };
    }
    return { ...node, state };
  });
  return { ...network, nodes };
}

/**
 * Assemble the (|V|*d) x (|V|*d) unnormalized Sheaf Laplacian L_F = delta^dagger * delta
 * where (delta x)_e = sqrt(w_e) * (U_{u->v} x_u - x_v).
 */
export function buildSheafLaplacian(network: SheafNetwork): ComplexMatrix {
  const n = network.nodes.length;
  const d = network.stalkDim;
  const N = n * d;
  const L = matZero(N, N);

  const indexOf = new Map<string, number>();
  for (let i = 0; i < n; i++) indexOf.set(network.nodes[i].id, i);

  for (const edge of network.edges) {
    const w = edge.weight;
    if (w <= 0) continue;
    const u = indexOf.get(edge.source);
    const v = indexOf.get(edge.target);
    if (u === undefined || v === undefined || u === v) continue;

    const U = edge.transport; // d x d, U_{u -> v}
    const uOff = u * d;
    const vOff = v * d;

    // Diagonal blocks: L_uu += w * I_d (since U^dagger U = I_d), L_vv += w * I_d
    for (let a = 0; a < d; a++) {
      const uuIdx = (uOff + a) * N + (uOff + a);
      const vvIdx = (vOff + a) * N + (vOff + a);
      L.re[uuIdx] += w;
      L.re[vvIdx] += w;
    }

    // Off-diagonal blocks: L_vu -= w * U, L_uv -= w * U^dagger
    for (let a = 0; a < d; a++) {
      for (let b = 0; b < d; b++) {
        const uRe = U.re[a * d + b];
        const uIm = U.im[a * d + b];

        // L[vOff + a, uOff + b] -= w * U[a, b]
        const vuIdx = (vOff + a) * N + (uOff + b);
        L.re[vuIdx] -= w * uRe;
        L.im[vuIdx] -= w * uIm;

        // L[uOff + b, vOff + a] -= w * conj(U[a, b])
        const uvIdx = (uOff + b) * N + (vOff + a);
        L.re[uvIdx] -= w * uRe;
        L.im[uvIdx] += w * uIm;
      }
    }
  }

  return L;
}

/**
 * Assemble the normalized Sheaf Laplacian D^{-1/2} L_F D^{-1/2}.
 */
export function buildNormalizedSheafLaplacian(
  network: SheafNetwork,
  unnormalized?: ComplexMatrix
): ComplexMatrix {
  const L = unnormalized ?? buildSheafLaplacian(network);
  const n = network.nodes.length;
  const d = network.stalkDim;
  const N = n * d;
  const invSqrtDeg = new Float64Array(n);

  const indexOf = new Map<string, number>();
  for (let i = 0; i < n; i++) indexOf.set(network.nodes[i].id, i);

  const deg = new Float64Array(n);
  for (const edge of network.edges) {
    if (edge.weight <= 0) continue;
    const u = indexOf.get(edge.source);
    const v = indexOf.get(edge.target);
    if (u === undefined || v === undefined || u === v) continue;
    deg[u] += edge.weight;
    deg[v] += edge.weight;
  }

  for (let i = 0; i < n; i++) {
    invSqrtDeg[i] = deg[i] > 1e-12 ? 1 / Math.sqrt(deg[i]) : 0;
  }

  const Lnorm = matZero(N, N);
  for (let r = 0; r < N; r++) {
    const sr = invSqrtDeg[Math.floor(r / d)];
    if (sr === 0) continue;
    const rowOff = r * N;
    for (let cIdx = 0; cIdx < N; cIdx++) {
      const sc = invSqrtDeg[Math.floor(cIdx / d)];
      if (sc === 0) continue;
      const s = sr * sc;
      Lnorm.re[rowOff + cIdx] = L.re[rowOff + cIdx] * s;
      Lnorm.im[rowOff + cIdx] = L.im[rowOff + cIdx] * s;
    }
  }

  return Lnorm;
}

/**
 * Compute Dirichlet Energy E(x) = x^dagger L_F x = sum_e w_e || U_{u->v} x_u - x_v ||^2,
 * plus per-edge energies and per-node local frustration.
 */
export function computeDirichletEnergy(network: SheafNetwork): {
  total: number;
  edgeEnergies: Map<string, number>;
  nodeFrustrations: Map<string, number>;
} {
  const d = network.stalkDim;
  const nodeMap = new Map<string, SheafNode>();
  const nodeFrustrations = new Map<string, number>();
  for (const node of network.nodes) {
    nodeMap.set(node.id, node);
    nodeFrustrations.set(node.id, 0);
  }

  const edgeEnergies = new Map<string, number>();
  let total = 0;

  for (const edge of network.edges) {
    if (edge.weight <= 0) {
      edgeEnergies.set(edge.id, 0);
      continue;
    }
    const u = nodeMap.get(edge.source);
    const v = nodeMap.get(edge.target);
    if (!u || !v) {
      edgeEnergies.set(edge.id, 0);
      continue;
    }

    const U = edge.transport;
    let diffNorm2 = 0;
    for (let a = 0; a < d; a++) {
      // (U x_u)_a - (x_v)_a
      let uxRe = 0;
      let uxIm = 0;
      for (let b = 0; b < d; b++) {
        const uRe = U.re[a * d + b];
        const uIm = U.im[a * d + b];
        const xRe = u.state[b]?.re ?? 0;
        const xIm = u.state[b]?.im ?? 0;
        uxRe += uRe * xRe - uIm * xIm;
        uxIm += uRe * xIm + uIm * xRe;
      }
      const dRe = uxRe - (v.state[a]?.re ?? 0);
      const dIm = uxIm - (v.state[a]?.im ?? 0);
      diffNorm2 += dRe * dRe + dIm * dIm;
    }

    const eEnergy = edge.weight * diffNorm2;
    edgeEnergies.set(edge.id, eEnergy);
    total += eEnergy;
    nodeFrustrations.set(u.id, (nodeFrustrations.get(u.id) ?? 0) + eEnergy);
    nodeFrustrations.set(v.id, (nodeFrustrations.get(v.id) ?? 0) + eEnergy);
  }

  return { total, edgeEnergies, nodeFrustrations };
}

interface AdjEntry {
  to: string;
  edge: SheafEdge;
  /** Transport matrix oriented from current node -> to */
  transport: ComplexMatrix;
}

/**
 * Find a maximum-weight spanning forest, extract the fundamental cycle basis,
 * and compute Wilson loop holonomy H_gamma and gauge curvature C_gamma = Re(Tr(I - H_gamma)).
 */
export function computeSpanningForestAndHolonomy(network: SheafNetwork): SpanningForestResult {
  const d = network.stalkDim;
  const activeEdges = network.edges.filter((e) => e.weight > 1e-12 && e.source !== e.target);

  // Kruskal maximum-weight spanning forest so strongest couplings form the tree
  const sortedEdges = [...activeEdges].sort((a, b) => b.weight - a.weight);

  const parentUF = new Map<string, string>();
  for (const node of network.nodes) parentUF.set(node.id, node.id);

  function find(x: string): string {
    let r = x;
    while (parentUF.get(r) !== r) r = parentUF.get(r)!;
    let curr = x;
    while (curr !== r) {
      const next = parentUF.get(curr)!;
      parentUF.set(curr, r);
      curr = next;
    }
    return r;
  }

  const treeEdgeIds = new Set<string>();
  const chordEdges: SheafEdge[] = [];
  const treeAdj = new Map<string, AdjEntry[]>();
  for (const node of network.nodes) treeAdj.set(node.id, []);

  for (const edge of sortedEdges) {
    const ru = find(edge.source);
    const rv = find(edge.target);
    if (ru !== rv) {
      parentUF.set(ru, rv);
      treeEdgeIds.add(edge.id);
      treeAdj.get(edge.source)!.push({
        to: edge.target,
        edge,
        transport: edge.transport,
      });
      treeAdj.get(edge.target)!.push({
        to: edge.source,
        edge,
        transport: matDagger(edge.transport),
      });
    } else {
      chordEdges.push(edge);
    }
  }

  const roots = new Set<string>();
  for (const node of network.nodes) roots.add(find(node.id));
  const components = roots.size;

  const chordEdgeIds = new Set<string>(chordEdges.map((e) => e.id));
  const cycles: WilsonLoop[] = [];
  let totalCurvature = 0;

  // For each chord edge e = (u -> v), find unique tree path from v back to u
  for (let idx = 0; idx < chordEdges.length; idx++) {
    const chord = chordEdges[idx];
    const start = chord.target;
    const goal = chord.source;

    // BFS in treeAdj from start to goal
    const visited = new Set<string>([start]);
    const prev = new Map<string, { from: string; entry: AdjEntry }>();
    const queue: string[] = [start];
    let head = 0;

    while (head < queue.length) {
      const curr = queue[head++];
      if (curr === goal) break;
      const neighbors = treeAdj.get(curr) ?? [];
      for (const entry of neighbors) {
        if (!visited.has(entry.to)) {
          visited.add(entry.to);
          prev.set(entry.to, { from: curr, entry });
          queue.push(entry.to);
        }
      }
    }

    if (!visited.has(goal)) continue;

    // Reconstruct path from start (v) to goal (u)
    const pathEntries: AdjEntry[] = [];
    const pathNodes: string[] = [goal];
    let cur = goal;
    while (cur !== start) {
      const step = prev.get(cur)!;
      pathEntries.push(step.entry);
      cur = step.from;
      pathNodes.push(cur);
    }
    pathEntries.reverse();
    pathNodes.reverse();

    // Full loop starts at u, takes chord u -> v, then tree path v -> ... -> u
    // Transport acts on the left: H = U_{last} * ... * U_{v->w1} * U_{u->v}
    let H = chord.transport;
    const edgeIds = [chord.id];
    for (const step of pathEntries) {
      H = matMul(step.transport, H);
      edgeIds.push(step.edge.id);
    }

    const tr = matTrace(H);
    const curvature = d - tr.re; // Re(Tr(I_d - H_gamma))
    totalCurvature += curvature;

    cycles.push({
      id: `gamma_${idx}`,
      chordEdgeId: chord.id,
      nodeIds: [chord.source, ...pathNodes],
      edgeIds,
      holonomy: H,
      trace: tr,
      curvature: Math.abs(curvature) < 1e-12 ? 0 : curvature,
    });
  }

  const betti0 = components;
  const betti1 = activeEdges.length - network.nodes.length + betti0;

  return {
    treeEdgeIds,
    chordEdgeIds,
    components,
    cycles,
    totalCurvature: Math.abs(totalCurvature) < 1e-12 ? 0 : totalCurvature,
    betti0,
    betti1: Math.max(0, betti1),
  };
}

/**
 * Local Gauge Transformation Action:
 *   x_v -> g_v x_v
 *   U_{u -> v} -> g_v U_{u -> v} g_u^dagger
 * Preserves the full Sheaf Laplacian spectrum, Dirichlet energy, and Wilson loop traces.
 */
export function applyGaugeTransform(
  network: SheafNetwork,
  gaugeMap: Map<string, ComplexMatrix>
): SheafNetwork {
  const d = network.stalkDim;
  const I = matIdentity(d);

  const getG = (nodeId: string): ComplexMatrix => gaugeMap.get(nodeId) ?? I;

  const nodes = network.nodes.map((node) => {
    const g = getG(node.id);
    const xVec = vecFromComplex(node.state);
    const gx = matVecMul(g, xVec);
    const newState: Complex[] = new Array(d);
    for (let k = 0; k < d; k++) {
      newState[k] = { re: gx.re[k], im: gx.im[k] };
    }
    return { ...node, state: newState };
  });

  const edges = network.edges.map((edge) => {
    const gu = getG(edge.source);
    const gv = getG(edge.target);
    // U'_{u -> v} = g_v * U_{u -> v} * g_u^dagger
    const newTransport = matMul(matMul(gv, edge.transport), matDagger(gu));
    return { ...edge, transport: newTransport };
  });

  return {
    ...network,
    nodes,
    edges,
  };
}

/** Apply a random local gauge transformation g_v in U(d) at every node. */
export function applyRandomGaugeTransform(
  network: SheafNetwork,
  rng: () => number = Math.random
): SheafNetwork {
  const gaugeMap = new Map<string, ComplexMatrix>();
  for (const node of network.nodes) {
    gaugeMap.set(node.id, randomUnitary(network.stalkDim, rng));
  }
  return applyGaugeTransform(network, gaugeMap);
}

/**
 * Flatten Spanning Forest (Gauge-Fix Spanning Tree):
 * Computes a local gauge transformation g_v in U(d) that maps EVERY spanning-tree edge
 * transport matrix to I_d, isolating all irreducible curvature onto the chord edges.
 */
export function flattenSpanningForest(network: SheafNetwork): SheafNetwork {
  const d = network.stalkDim;
  const forest = computeSpanningForestAndHolonomy(network);

  // Build adjacency of tree edges only
  const treeAdj = new Map<string, { to: string; transport: ComplexMatrix }[]>();
  for (const node of network.nodes) treeAdj.set(node.id, []);

  for (const edge of network.edges) {
    if (!forest.treeEdgeIds.has(edge.id)) continue;
    treeAdj.get(edge.source)!.push({ to: edge.target, transport: edge.transport });
    treeAdj.get(edge.target)!.push({ to: edge.source, transport: matDagger(edge.transport) });
  }

  const gaugeMap = new Map<string, ComplexMatrix>();
  const I = matIdentity(d);

  for (const node of network.nodes) {
    if (gaugeMap.has(node.id)) continue;
    gaugeMap.set(node.id, I);
    const queue: string[] = [node.id];
    let head = 0;

    while (head < queue.length) {
      const p = queue[head++];
      const gp = gaugeMap.get(p)!;
      const neighbors = treeAdj.get(p) ?? [];
      for (const { to: c, transport: U_p_to_c } of neighbors) {
        if (gaugeMap.has(c)) continue;
        // We require U'_{p -> c} = g_c * U_{p -> c} * g_p^dagger = I_d
        // => g_c = g_p * U_{p -> c}^dagger
        const gc = matMul(gp, matDagger(U_p_to_c));
        gaugeMap.set(c, gc);
        queue.push(c);
      }
    }
  }

  return applyGaugeTransform(network, gaugeMap);
}

/** Run full spectral, Dirichlet, and holonomy analysis on a SheafNetwork. */
export function analyzeSheaf(network: SheafNetwork): SheafSpectralAnalysis {
  const laplacian = buildSheafLaplacian(network);
  const normalizedLaplacian = buildNormalizedSheafLaplacian(network, laplacian);
  const eigen = hermitianEigen(laplacian);
  const frustrationFloor = eigen.eigenvalues.length > 0 ? Math.max(0, eigen.eigenvalues[0]) : 0;
  const dirichlet = computeDirichletEnergy(network);
  const forest = computeSpanningForestAndHolonomy(network);

  return {
    laplacian,
    normalizedLaplacian,
    eigen,
    frustrationFloor,
    dirichletEnergy: dirichlet.total,
    edgeEnergies: dirichlet.edgeEnergies,
    nodeFrustrations: dirichlet.nodeFrustrations,
    forest,
  };
}
