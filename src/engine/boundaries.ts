/**
 * Spectral Isolation & Topological Fission (Boundary Detection).
 * Partitions the physical coupling graph G into maximal spectrally isolated
 * sub-manifolds S* satisfying lambda_2(S*) / Phi(S*) > tau_iso.
 * Zero React/DOM dependencies.
 */

import { realSymmetricEigen } from './linalg';
import { SheafEdge, SheafNetwork } from './sheaf';

export interface IsolatedManifold {
  id: string;
  nodeIds: string[];
  /** Internal Fiedler eigenvalue lambda_2(S*) of normalized scalar Laplacian */
  lambda2: number;
  /** External Cheeger leakage conductance Phi(S*) = cut(S*, G\S*) / vol(S*) */
  conductance: number;
  /** Spectral isolation ratio lambda_2(S*) / Phi(S*) */
  isolationRatio: number;
  /** Topological Betti numbers of the induced subgraph S* */
  betti0: number;
  betti1: number;
  internalEdgeCount: number;
  externalCutWeight: number;
  volume: number;
  /** Whether S* strictly satisfies lambda_2 / Phi > tau_iso */
  isIsolated: boolean;
}

export interface BoundaryAnalysis {
  manifolds: IsolatedManifold[];
  /** Map from nodeId -> manifold index (0, 1, ...) */
  nodeToManifold: Map<string, number>;
  /** Number of detected spectrally isolated manifolds (effective beta_0 of experience) */
  manifoldCount: number;
  /** Global scalar Fiedler eigenvalue */
  globalLambda2: number;
  /** Scalar graph Laplacian eigenvalues */
  scalarEigenvalues: Float64Array;
}

interface ScalarGraph {
  nodeIds: string[];
  indexOf: Map<string, number>;
  adj: { to: number; weight: number }[][];
  degree: Float64Array;
  edges: { u: number; v: number; weight: number }[];
}

function buildScalarGraph(network: SheafNetwork): ScalarGraph {
  const n = network.nodes.length;
  const nodeIds = network.nodes.map((nd) => nd.id);
  const indexOf = new Map<string, number>();
  for (let i = 0; i < n; i++) indexOf.set(nodeIds[i], i);

  const adj: { to: number; weight: number }[][] = Array.from({ length: n }, () => []);
  const degree = new Float64Array(n);
  const edges: { u: number; v: number; weight: number }[] = [];

  for (const e of network.edges) {
    if (e.weight <= 1e-12) continue;
    const u = indexOf.get(e.source);
    const v = indexOf.get(e.target);
    if (u === undefined || v === undefined || u === v) continue;
    adj[u].push({ to: v, weight: e.weight });
    adj[v].push({ to: u, weight: e.weight });
    degree[u] += e.weight;
    degree[v] += e.weight;
    edges.push({ u, v, weight: e.weight });
  }

  return { nodeIds, indexOf, adj, degree, edges };
}

/** Build the unnormalized scalar graph Laplacian L_G (n x n Float64Array). */
export function buildScalarLaplacian(network: SheafNetwork): Float64Array {
  const g = buildScalarGraph(network);
  const n = g.nodeIds.length;
  const L = new Float64Array(n * n);
  for (const e of g.edges) {
    L[e.u * n + e.u] += e.weight;
    L[e.v * n + e.v] += e.weight;
    L[e.u * n + e.v] -= e.weight;
    L[e.v * n + e.u] -= e.weight;
  }
  return L;
}

/**
 * Compute the normalized scalar Laplacian of an induced subgraph on `subset` indices,
 * returning its eigenvalues and Fiedler vector (in unnormalized Shi-Malik coordinates D^{-1/2} v_2).
 */
function analyzeSubgraphSpectrum(
  graph: ScalarGraph,
  subset: number[]
): {
  lambda2: number;
  fiedler: Float64Array;
  eigenvalues: Float64Array;
  components: number[][];
  internalEdgeCount: number;
} {
  const m = subset.length;
  if (m === 0) {
    return {
      lambda2: 0,
      fiedler: new Float64Array(0),
      eigenvalues: new Float64Array(0),
      components: [],
      internalEdgeCount: 0,
    };
  }
  if (m === 1) {
    return {
      lambda2: 0,
      fiedler: new Float64Array([1]),
      eigenvalues: new Float64Array([0]),
      components: [[subset[0]]],
      internalEdgeCount: 0,
    };
  }

  const localIdx = new Map<number, number>();
  for (let i = 0; i < m; i++) localIdx.set(subset[i], i);

  // Connected components & internal degrees
  const subDeg = new Float64Array(m);
  const subAdj: { to: number; weight: number }[][] = Array.from({ length: m }, () => []);
  let internalEdgeCount = 0;

  for (let i = 0; i < m; i++) {
    const uGlobal = subset[i];
    for (const nbr of graph.adj[uGlobal]) {
      const j = localIdx.get(nbr.to);
      if (j !== undefined) {
        subAdj[i].push({ to: j, weight: nbr.weight });
        subDeg[i] += nbr.weight;
        if (i < j) internalEdgeCount++;
      }
    }
  }

  // BFS for connected components
  const visited = new Uint8Array(m);
  const components: number[][] = [];
  for (let i = 0; i < m; i++) {
    if (visited[i]) continue;
    const comp: number[] = [];
    const queue: number[] = [i];
    visited[i] = 1;
    let head = 0;
    while (head < queue.length) {
      const curr = queue[head++];
      comp.push(subset[curr]);
      for (const nbr of subAdj[curr]) {
        if (!visited[nbr.to]) {
          visited[nbr.to] = 1;
          queue.push(nbr.to);
        }
      }
    }
    components.push(comp);
  }

  // Normalized Laplacian L_norm = I - D^{-1/2} A D^{-1/2}
  const Lnorm = new Float64Array(m * m);
  for (let i = 0; i < m; i++) {
    if (subDeg[i] > 1e-12) {
      Lnorm[i * m + i] = 1;
      const invSqrtI = 1 / Math.sqrt(subDeg[i]);
      for (const nbr of subAdj[i]) {
        if (subDeg[nbr.to] > 1e-12) {
          Lnorm[i * m + nbr.to] -= nbr.weight * invSqrtI / Math.sqrt(subDeg[nbr.to]);
        }
      }
    }
  }

  const eig = realSymmetricEigen(Lnorm, m);
  const lambda2 = m >= 2 ? Math.max(0, eig.eigenvalues[1]) : 0;

  // Fiedler vector in Shi-Malik generalized coordinates: u = D^{-1/2} v_2
  const fiedler = new Float64Array(m);
  if (m >= 2) {
    const v2 = eig.eigenvectors[1];
    for (let i = 0; i < m; i++) {
      fiedler[i] = subDeg[i] > 1e-12 ? v2[i] / Math.sqrt(subDeg[i]) : v2[i];
    }
  }

  return {
    lambda2,
    fiedler,
    eigenvalues: eig.eigenvalues,
    components,
    internalEdgeCount,
  };
}

/** Compute external cut weight and total volume of a subset S within the full graph G. */
function computeCutAndVolume(
  graph: ScalarGraph,
  subset: number[]
): { cutWeight: number; volume: number; conductance: number } {
  const inS = new Uint8Array(graph.nodeIds.length);
  for (const u of subset) inS[u] = 1;

  let cutWeight = 0;
  let volume = 0;
  for (const u of subset) {
    volume += graph.degree[u];
    for (const nbr of graph.adj[u]) {
      if (!inS[nbr.to]) {
        cutWeight += nbr.weight;
      }
    }
  }

  const conductance = volume > 1e-12 ? cutWeight / volume : 0;
  return { cutWeight, volume, conductance };
}

/**
 * Recursive Spectral Bipartitioning to detect maximal spectrally isolated manifolds S*
 * satisfying lambda_2(S*) / Phi(S*) > tau_iso.
 */
export function detectIsolatedManifolds(
  network: SheafNetwork,
  tauIso = 8.0
): BoundaryAnalysis {
  const n = network.nodes.length;
  if (n === 0) {
    return {
      manifolds: [],
      nodeToManifold: new Map(),
      manifoldCount: 0,
      globalLambda2: 0,
      scalarEigenvalues: new Float64Array(0),
    };
  }

  const graph = buildScalarGraph(network);
  const allIndices = Array.from({ length: n }, (_, i) => i);
  const globalSpec = analyzeSubgraphSpectrum(graph, allIndices);

  const finalSubsets: number[][] = [];

  function partitionRecursive(subset: number[]): void {
    if (subset.length <= 1) {
      finalSubsets.push(subset);
      return;
    }

    const spec = analyzeSubgraphSpectrum(graph, subset);

    // If disconnected, split into connected components immediately
    if (spec.components.length > 1) {
      for (const comp of spec.components) {
        partitionRecursive(comp);
      }
      return;
    }

    // Need at least 4 nodes to form two non-trivial (>= 2 node) sub-manifolds
    if (subset.length < 4) {
      finalSubsets.push(subset);
      return;
    }

    // Sort local vertices by Fiedler vector for Cheeger sweep cut
    const m = subset.length;
    const order = Array.from({ length: m }, (_, i) => i);
    order.sort((a, b) => spec.fiedler[a] - spec.fiedler[b]);

    // Precompute local membership and sweep all splits k = 2 .. m-2
    let bestConductance = Infinity;
    let bestSplitK = -1;

    const subsetSet = new Set(subset);
    let totalSubVol = 0;
    const subDeg = new Float64Array(m);
    for (let i = 0; i < m; i++) {
      const u = subset[i];
      for (const nbr of graph.adj[u]) {
        if (subsetSet.has(nbr.to)) {
          subDeg[i] += nbr.weight;
        }
      }
      totalSubVol += subDeg[i];
    }

    const inPrefix = new Uint8Array(graph.nodeIds.length);
    let prefixVol = 0;
    let cutBetween = 0;

    for (let k = 0; k < m - 1; k++) {
      const localU = order[k];
      const u = subset[localU];
      inPrefix[u] = 1;
      prefixVol += subDeg[localU];

      for (const nbr of graph.adj[u]) {
        if (!subsetSet.has(nbr.to)) continue;
        if (inPrefix[nbr.to]) {
          // Edge now strictly inside prefix
          cutBetween -= nbr.weight;
        } else {
          // Edge now crosses cut
          cutBetween += nbr.weight;
        }
      }

      const sizeA = k + 1;
      const sizeB = m - sizeA;
      if (sizeA < 2 || sizeB < 2) continue;

      const minVol = Math.min(prefixVol, totalSubVol - prefixVol);
      if (minVol <= 1e-12) continue;

      const phi = Math.max(0, cutBetween) / minVol;
      if (phi < bestConductance) {
        bestConductance = phi;
        bestSplitK = sizeA;
      }
    }

    if (bestSplitK === -1) {
      finalSubsets.push(subset);
      return;
    }

    const partA = order.slice(0, bestSplitK).map((idx) => subset[idx]);
    const partB = order.slice(bestSplitK).map((idx) => subset[idx]);

    // Evaluate Spectral Isolation Condition on both candidate halves
    const specA = analyzeSubgraphSpectrum(graph, partA);
    const specB = analyzeSubgraphSpectrum(graph, partB);
    const cutA = computeCutAndVolume(graph, partA);
    const cutB = computeCutAndVolume(graph, partB);

    const ratioA =
      cutA.conductance > 1e-12
        ? specA.lambda2 / cutA.conductance
        : specA.lambda2 > 1e-12
          ? Infinity
          : 0;
    const ratioB =
      cutB.conductance > 1e-12
        ? specB.lambda2 / cutB.conductance
        : specB.lambda2 > 1e-12
          ? Infinity
          : 0;

    // Fission occurs if both resulting sub-manifolds strictly satisfy spectral isolation
    if (ratioA > tauIso && ratioB > tauIso) {
      partitionRecursive(partA);
      partitionRecursive(partB);
    } else {
      finalSubsets.push(subset);
    }
  }

  partitionRecursive(allIndices);

  // Sort manifolds deterministically by size descending, then lowest node index
  finalSubsets.sort((a, b) => b.length - a.length || Math.min(...a) - Math.min(...b));

  const nodeToManifold = new Map<string, number>();
  const manifolds: IsolatedManifold[] = finalSubsets.map((subset, idx) => {
    const spec = analyzeSubgraphSpectrum(graph, subset);
    const { cutWeight, volume, conductance } = computeCutAndVolume(graph, subset);
    const isolationRatio =
      conductance > 1e-12
        ? spec.lambda2 / conductance
        : spec.lambda2 > 1e-12
          ? Infinity
          : 0;

    const betti0 = spec.components.length;
    const betti1 = Math.max(0, spec.internalEdgeCount - subset.length + betti0);
    const nodeIds = subset.map((u) => graph.nodeIds[u]);
    for (const nid of nodeIds) nodeToManifold.set(nid, idx);

    return {
      id: `M${idx}`,
      nodeIds,
      lambda2: spec.lambda2,
      conductance,
      isolationRatio,
      betti0,
      betti1,
      internalEdgeCount: spec.internalEdgeCount,
      externalCutWeight: cutWeight,
      volume,
      isIsolated: isolationRatio > tauIso,
    };
  });

  return {
    manifolds,
    nodeToManifold,
    manifoldCount: manifolds.length,
    globalLambda2: globalSpec.lambda2,
    scalarEigenvalues: globalSpec.eigenvalues,
  };
}

/** Helper to update weights of all bridge edges (for Split-Brain slider). */
export function setBridgeWeight(network: SheafNetwork, weight: number): SheafNetwork {
  const edges: SheafEdge[] = network.edges.map((e) =>
    e.isBridge ? { ...e, weight: Math.max(0, weight) } : e
  );
  return { ...network, edges };
}
