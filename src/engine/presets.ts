/**
 * Built-in Experimental Presets for SheafMind.
 * Pure TypeScript, zero React/DOM dependencies.
 */

import {
  Complex,
  createRng,
  randomUnitary,
  unitaryU1,
  unitaryU2,
} from './linalg';
import { SheafEdge, SheafNetwork, SheafNode } from './sheaf';

export type PresetId =
  | 'thermal-rock'
  | 'feed-forward-tree'
  | 'frustrated-cortical'
  | 'split-brain'
  | 'metacognitive-loop';

export interface PresetDefinition {
  id: PresetId;
  name: string;
  shortName: string;
  subtitle: string;
  defaultTauIso: number;
  defaultDiffusionTau: number;
  thermalJitter: boolean;
  hasBridgeSlider: boolean;
  defaultBridgeWeight: number;
  build: (stalkDim: 1 | 2) => SheafNetwork;
}

function makeUnitState(d: 1 | 2, rng: () => number): Complex[] {
  if (d === 1) {
    const a = rng() * Math.PI * 2;
    return [{ re: Math.cos(a), im: Math.sin(a) }];
  }
  const a1 = rng() * Math.PI * 2;
  const a2 = rng() * Math.PI * 2;
  const th = rng() * Math.PI * 0.5;
  return [
    { re: Math.cos(th) * Math.cos(a1), im: Math.cos(th) * Math.sin(a1) },
    { re: Math.sin(th) * Math.cos(a2), im: Math.sin(th) * Math.sin(a2) },
  ];
}

function makeGauge(d: 1 | 2, angle: number, rng: () => number) {
  if (d === 1) return unitaryU1(angle);
  return unitaryU2(
    angle * 0.5,
    angle,
    (rng() - 0.5) * 1.4,
    (rng() - 0.5) * 1.4
  );
}

/** 1. Thermal Rock (Incoherent Dust): 16 nodes, weak jittering couplings */
function buildThermalRock(stalkDim: 1 | 2): SheafNetwork {
  const rng = createRng(101);
  const nodes: SheafNode[] = [];
  for (let i = 0; i < 16; i++) {
    const row = Math.floor(i / 4);
    const col = i % 4;
    nodes.push({
      id: `r${i}`,
      label: `R${i}`,
      x: 110 + col * 115 + (rng() - 0.5) * 32,
      y: 95 + row * 100 + (rng() - 0.5) * 32,
      state: makeUnitState(stalkDim, rng),
      isMeta: false,
    });
  }

  const edges: SheafEdge[] = [];
  let eid = 0;
  // Sparse weak local couplings — fragmented dust
  const pairs: [number, number][] = [
    [0, 1], [2, 3], [4, 5], [6, 7],
    [8, 9], [10, 11], [12, 13], [14, 15],
    [1, 5], [6, 10], [9, 13], [3, 7],
  ];
  for (const [u, v] of pairs) {
    edges.push({
      id: `re${eid++}`,
      source: `r${u}`,
      target: `r${v}`,
      weight: 0.03 + rng() * 0.1,
      transport: randomUnitary(stalkDim, rng),
    });
  }

  return { stalkDim, nodes, edges };
}

/** 2. Feed-Forward Tree (Cerebellum): 15-node hierarchical binary tree with random gauge phases */
function buildFeedForwardTree(stalkDim: 1 | 2): SheafNetwork {
  const rng = createRng(202);
  const nodes: SheafNode[] = [];
  const edges: SheafEdge[] = [];

  // 4 levels: 1, 2, 4, 8 nodes
  const levels = [
    [0],
    [1, 2],
    [3, 4, 5, 6],
    [7, 8, 9, 10, 11, 12, 13, 14],
  ];

  levels.forEach((lvl, depth) => {
    const count = lvl.length;
    const y = 75 + depth * 110;
    lvl.forEach((idx, pos) => {
      const x = 60 + ((pos + 0.5) / count) * 440;
      nodes.push({
        id: `t${idx}`,
        label: `T${idx}`,
        x,
        y,
        state: makeUnitState(stalkDim, rng),
        isMeta: depth === 0,
      });
    });
  });

  let eid = 0;
  for (let i = 0; i < 7; i++) {
    const left = 2 * i + 1;
    const right = 2 * i + 2;
    edges.push({
      id: `te${eid++}`,
      source: `t${i}`,
      target: `t${left}`,
      weight: 1.0,
      transport: randomUnitary(stalkDim, rng),
    });
    edges.push({
      id: `te${eid++}`,
      source: `t${i}`,
      target: `t${right}`,
      weight: 1.0,
      transport: randomUnitary(stalkDim, rng),
    });
  }

  return { stalkDim, nodes, edges };
}

/** 3. Frustrated Cortical Loop: 16-node recurrent small-world network with non-trivial holonomies */
function buildFrustratedCortical(stalkDim: 1 | 2): SheafNetwork {
  const rng = createRng(303);
  const n = 16;
  const cx = 280;
  const cy = 240;
  const rOuter = 175;
  const rInner = 95;

  const nodes: SheafNode[] = [];
  for (let i = 0; i < n; i++) {
    const isInner = i % 2 === 1;
    const angle = (i / n) * Math.PI * 2 - Math.PI / 2;
    const r = isInner ? rInner : rOuter;
    nodes.push({
      id: `c${i}`,
      label: `C${i}`,
      x: cx + Math.cos(angle) * r,
      y: cy + Math.sin(angle) * r,
      state: makeUnitState(stalkDim, rng),
      isMeta: i < 4,
    });
  }

  const edges: SheafEdge[] = [];
  let eid = 0;
  const added = new Set<string>();
  const addEdge = (u: number, v: number, weight: number, angle: number) => {
    const key = u < v ? `${u}-${v}` : `${v}-${u}`;
    if (added.has(key)) return;
    added.add(key);
    edges.push({
      id: `ce${eid++}`,
      source: `c${u}`,
      target: `c${v}`,
      weight,
      transport: makeGauge(stalkDim, angle, rng),
    });
  };

  // Ring + next-nearest neighbors with non-trivial frustration phases
  for (let i = 0; i < n; i++) {
    addEdge(i, (i + 1) % n, 1.15, (i % 4 === 0 ? 1.35 : 0.42));
    addEdge(i, (i + 2) % n, 0.75, -0.85);
  }
  // Small-world frustrated long-range chords
  const chords: [number, number, number][] = [
    [0, 7, 2.3],
    [3, 11, -1.9],
    [5, 13, 2.7],
    [1, 9, 1.8],
  ];
  for (const [u, v, ang] of chords) {
    addEdge(u, v, 0.9, ang);
  }

  return { stalkDim, nodes, edges };
}

/** 4. Split-Brain Fission / Connected-Sum Fusion: two 10-node hemispheres + adjustable corpus callosum */
function buildSplitBrain(stalkDim: 1 | 2): SheafNetwork {
  const rng = createRng(404);
  const nodes: SheafNode[] = [];
  const edges: SheafEdge[] = [];
  let eid = 0;

  // Left hemisphere (0..9) around (150, 240), Right hemisphere (10..19) around (410, 240)
  for (let h = 0; h < 2; h++) {
    const cx = h === 0 ? 145 : 415;
    const cy = 240;
    for (let i = 0; i < 10; i++) {
      const ring = i < 3 ? 48 : 102;
      const idxInRing = i < 3 ? i : i - 3;
      const ringCount = i < 3 ? 3 : 7;
      const ang = (idxInRing / ringCount) * Math.PI * 2 + (h === 0 ? 0.3 : -0.3);
      const id = h === 0 ? `L${i}` : `R${i}`;
      nodes.push({
        id,
        label: id,
        x: cx + Math.cos(ang) * ring,
        y: cy + Math.sin(ang) * ring,
        state: makeUnitState(stalkDim, rng),
        isMeta: h === 0 && i < 3,
        group: h,
      });
    }

    const prefix = h === 0 ? 'L' : 'R';
    const added = new Set<string>();
    const addInternal = (a: number, b: number, w: number, ang: number) => {
      const k = a < b ? `${a}-${b}` : `${b}-${a}`;
      if (added.has(k)) return;
      added.add(k);
      edges.push({
        id: `sb_${prefix}_${eid++}`,
        source: `${prefix}${a}`,
        target: `${prefix}${b}`,
        weight: w,
        transport: makeGauge(stalkDim, ang, rng),
      });
    };

    // Dense recurrent hemisphere (inner triangle + outer 7-cycle + spokes + cross-chords)
    addInternal(0, 1, 1.2, 0.9);
    addInternal(1, 2, 1.2, 0.9);
    addInternal(2, 0, 1.2, -1.2);
    for (let i = 0; i < 7; i++) {
      const u = 3 + i;
      const v = 3 + ((i + 1) % 7);
      const v2 = 3 + ((i + 2) % 7);
      addInternal(u, v, 1.1, 0.55);
      addInternal(u, v2, 0.85, -0.7);
      addInternal(i % 3, u, 1.0, 0.4 * (i % 3 - 1));
    }
  }

  // 4 Corpus Callosum bridge edges between L and R
  const bridges: [string, string, number][] = [
    ['L3', 'R6', 0.35],
    ['L4', 'R5', -0.45],
    ['L0', 'R0', 0.6],
    ['L9', 'R7', -0.25],
  ];
  for (const [src, dst, ang] of bridges) {
    edges.push({
      id: `bridge_${eid++}`,
      source: src,
      target: dst,
      weight: 1.5,
      transport: makeGauge(stalkDim, ang, rng),
      isBridge: true,
    });
  }

  return { stalkDim, nodes, edges };
}

/** 5. Metacognitive Strange Loop: 14-node sensory manifold + 4-node coupled associative S_meta */
function buildMetacognitiveLoop(stalkDim: 1 | 2): SheafNetwork {
  const rng = createRng(505);
  const nodes: SheafNode[] = [];
  const edges: SheafEdge[] = [];
  let eid = 0;

  // 14 sensory nodes in an outer recurrent torus-like ring
  const cx = 280;
  const cy = 240;
  for (let i = 0; i < 14; i++) {
    const ang = (i / 14) * Math.PI * 2 - Math.PI / 2;
    const rad = i % 2 === 0 ? 180 : 148;
    nodes.push({
      id: `s${i}`,
      label: `S${i}`,
      x: cx + Math.cos(ang) * rad,
      y: cy + Math.sin(ang) * rad,
      state: makeUnitState(stalkDim, rng),
      isMeta: false,
      group: 0,
    });
  }

  // 4 metacognitive associative hub nodes in the center
  for (let m = 0; m < 4; m++) {
    const ang = (m / 4) * Math.PI * 2 + Math.PI / 4;
    nodes.push({
      id: `m${m}`,
      label: `M${m}`,
      x: cx + Math.cos(ang) * 62,
      y: cy + Math.sin(ang) * 62,
      state: makeUnitState(stalkDim, rng),
      isMeta: true,
      group: 1,
    });
  }

  // Sensory recurrent couplings
  for (let i = 0; i < 14; i++) {
    edges.push({
      id: `ml_e${eid++}`,
      source: `s${i}`,
      target: `s${(i + 1) % 14}`,
      weight: 1.0,
      transport: makeGauge(stalkDim, 0.55, rng),
    });
    edges.push({
      id: `ml_e${eid++}`,
      source: `s${i}`,
      target: `s${(i + 3) % 14}`,
      weight: 0.6,
      transport: makeGauge(stalkDim, -0.95, rng),
    });
  }

  // Internal S_meta clique (associative strange loop)
  for (let i = 0; i < 4; i++) {
    for (let j = i + 1; j < 4; j++) {
      edges.push({
        id: `ml_m${eid++}`,
        source: `m${i}`,
        target: `m${j}`,
        weight: 1.3,
        transport: makeGauge(stalkDim, 0.8 * (i + j), rng),
      });
    }
  }

  // Bidirectional sensory <-> S_meta projections (each M node samples ~3-4 sensory nodes)
  const links: [number, number][] = [
    [0, 0], [0, 1], [0, 2], [0, 3],
    [1, 3], [1, 4], [1, 5], [1, 6],
    [2, 7], [2, 8], [2, 9], [2, 10],
    [3, 10], [3, 11], [3, 12], [3, 13],
  ];
  for (const [mIdx, sIdx] of links) {
    edges.push({
      id: `ml_p${eid++}`,
      source: `s${sIdx}`,
      target: `m${mIdx}`,
      weight: 0.85,
      transport: makeGauge(stalkDim, 0.45 * (mIdx - 1.5), rng),
    });
  }

  return { stalkDim, nodes, edges };
}

export const PRESETS: PresetDefinition[] = [
  {
    id: 'frustrated-cortical',
    name: 'Frustrated Cortical Loop',
    shortName: 'Cortical Loop',
    subtitle: '16-node small-world recurrent sheaf with non-trivial holonomy (lambda_0 > 0)',
    defaultTauIso: 8.0,
    defaultDiffusionTau: 0.45,
    thermalJitter: false,
    hasBridgeSlider: false,
    defaultBridgeWeight: 1.5,
    build: buildFrustratedCortical,
  },
  {
    id: 'split-brain',
    name: 'Split-Brain Fission / Fusion',
    shortName: 'Split-Brain',
    subtitle: 'Two 10-node hemispheres linked by adjustable Corpus Callosum coupling',
    defaultTauIso: 8.0,
    defaultDiffusionTau: 0.55,
    thermalJitter: false,
    hasBridgeSlider: true,
    defaultBridgeWeight: 1.5,
    build: buildSplitBrain,
  },
  {
    id: 'metacognitive-loop',
    name: 'Metacognitive Strange Loop',
    shortName: 'Metacognition',
    subtitle: '14-node sensory manifold + 4-node S_meta sub-network tracking ker(mu) & agency',
    defaultTauIso: 8.0,
    defaultDiffusionTau: 0.45,
    thermalJitter: false,
    hasBridgeSlider: false,
    defaultBridgeWeight: 1.5,
    build: buildMetacognitiveLoop,
  },
  {
    id: 'feed-forward-tree',
    name: 'Feed-Forward Tree (Cerebellum)',
    shortName: 'FF Tree',
    subtitle: '15-node hierarchical tree (beta_1 = 0): Flatten Tree proves zero curvature',
    defaultTauIso: 8.0,
    defaultDiffusionTau: 0.5,
    thermalJitter: false,
    hasBridgeSlider: false,
    defaultBridgeWeight: 1.5,
    build: buildFeedForwardTree,
  },
  {
    id: 'thermal-rock',
    name: 'Thermal Rock (Incoherent Dust)',
    shortName: 'Thermal Rock',
    subtitle: '16 nodes, weak rapidly jittering couplings — fragmented, unstable geometry',
    defaultTauIso: 8.0,
    defaultDiffusionTau: 0.4,
    thermalJitter: true,
    hasBridgeSlider: false,
    defaultBridgeWeight: 1.5,
    build: buildThermalRock,
  },
];

export function getPreset(id: PresetId): PresetDefinition {
  return PRESETS.find((p) => p.id === id) ?? PRESETS[0];
}

/**
 * Convert an existing network between stalk dimensions d=1 (U(1)) and d=2 (U(2))
 * while preserving node positions, edges, weights, and S_meta flags.
 */
export function convertStalkDimension(network: SheafNetwork, targetDim: 1 | 2): SheafNetwork {
  if (network.stalkDim === targetDim) return network;
  const rng = createRng(targetDim === 2 ? 2048 : 1024);

  const nodes: SheafNode[] = network.nodes.map((node) => {
    if (targetDim === 2) {
      const c0 = node.state[0] ?? { re: 1, im: 0 };
      const ang = rng() * Math.PI * 2;
      return {
        ...node,
        state: [
          { re: c0.re * 0.8, im: c0.im * 0.8 },
          { re: 0.6 * Math.cos(ang), im: 0.6 * Math.sin(ang) },
        ],
      };
    }
    const c0 = node.state[0] ?? { re: 1, im: 0 };
    const norm = Math.hypot(c0.re, c0.im) || 1;
    return {
      ...node,
      state: [{ re: c0.re / norm, im: c0.im / norm }],
    };
  });

  const edges: SheafEdge[] = network.edges.map((edge) => {
    if (targetDim === 2) {
      const angle = Math.atan2(edge.transport.im[0], edge.transport.re[0]);
      return {
        ...edge,
        transport: unitaryU2(
          angle * 0.5,
          angle,
          (rng() - 0.5) * 1.1,
          (rng() - 0.5) * 1.1
        ),
      };
    }
    // Project U(2) back to U(1) using half the phase of det(U)
    const u00re = edge.transport.re[0];
    const u00im = edge.transport.im[0];
    const angle = Math.atan2(u00im, u00re);
    return {
      ...edge,
      transport: unitaryU1(angle),
    };
  });

  return {
    stalkDim: targetDim,
    nodes,
    edges,
  };
}

/** Apply physical thermal jitter to weak couplings and phases (for Thermal Rock preset). */
export function applyThermalJitter(network: SheafNetwork, seed: number): SheafNetwork {
  const rng = createRng(seed);
  const edges = network.edges.map((e) => ({
    ...e,
    weight: Math.max(0.01, Math.min(0.18, e.weight + (rng() - 0.5) * 0.06)),
    transport: randomUnitary(network.stalkDim, rng),
  }));
  const nodes = network.nodes.map((nd) => ({
    ...nd,
    state: makeUnitState(network.stalkDim, rng),
  }));
  return { ...network, nodes, edges };
}
