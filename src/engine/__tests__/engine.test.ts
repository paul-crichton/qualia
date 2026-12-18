import { describe, expect, it } from 'vitest';
import {
  Complex,
  createRng,
  hermitianEigen,
  matDagger,
  matFrobeniusNorm,
  matIdentity,
  matMul,
  matSub,
  matVecMul,
  randomUnitary,
  unitaryU1,
  vecInnerProduct,
  vecNorm,
  vecScale,
  vecSub,
} from '../linalg';
import {
  SheafEdge,
  SheafNetwork,
  SheafNode,
  analyzeSheaf,
  applyRandomGaugeTransform,
  buildSheafLaplacian,
  computeDirichletEnergy,
  computeSpanningForestAndHolonomy,
  flattenSpanningForest,
} from '../sheaf';
import { detectIsolatedManifolds } from '../boundaries';
import { computeDiffusionGeometry } from '../geometry';
import {
  inferLinearTransportSheaf,
  inferPhaseLockingSheaf,
  polarDecomposeUnitary,
} from '../dictionary';
import {
  DEFAULT_DYNAMICS_CONFIG,
  createMetacognitionTracker,
  recordMetacognitionSnapshot,
  stepDeterministicFlow,
} from '../metacognition';

function randomState(d: 1 | 2, rng: () => number): Complex[] {
  const st: Complex[] = [];
  for (let i = 0; i < d; i++) {
    const theta = rng() * Math.PI * 2;
    const r = 0.5 + 0.5 * rng();
    st.push({ re: r * Math.cos(theta), im: r * Math.sin(theta) });
  }
  return st;
}

describe('SheafMind Mathematical Verification Suite', () => {
  it('Hermitian Eigensolver accuracy and orthonormality (up to 64x64)', () => {
    const rng = createRng(42);
    const n = 64;
    // Construct a random Hermitian matrix A = B + B^dagger
    const L = buildSheafLaplacian({
      stalkDim: 2,
      nodes: Array.from({ length: n / 2 }, (_, i) => ({
        id: `n${i}`,
        x: 0,
        y: 0,
        state: randomState(2, rng),
        isMeta: false,
      })),
      edges: Array.from({ length: 48 }, (_, idx) => {
        const u = idx % (n / 2);
        const v = (u + 1 + Math.floor(rng() * 5)) % (n / 2);
        return {
          id: `e${idx}`,
          source: `n${u}`,
          target: `n${v === u ? (u + 1) % (n / 2) : v}`,
          weight: 0.5 + rng(),
          transport: randomUnitary(2, rng),
        };
      }),
    });

    const res = hermitianEigen(L);
    expect(res.eigenvalues.length).toBe(n);

    // Check sorted ascending
    for (let i = 1; i < n; i++) {
      expect(res.eigenvalues[i]).toBeGreaterThanOrEqual(res.eigenvalues[i - 1] - 1e-12);
    }

    // Check A psi_k = lambda_k psi_k and orthonormality on a representative sample
    for (const k of [0, 1, 15, 31, 63]) {
      const psi = res.eigenvectors[k];
      const Apsi = matVecMul(L, psi);
      const lpsi = vecScale(psi, res.eigenvalues[k]);
      const residual = vecNorm(vecSub(Apsi, lpsi));
      expect(residual).toBeLessThan(1e-10);
      expect(Math.abs(vecNorm(psi) - 1)).toBeLessThan(1e-12);
    }
    const ip = vecInnerProduct(res.eigenvectors[0], res.eigenvectors[1]);
    expect(Math.hypot(ip.re, ip.im)).toBeLessThan(1e-11);
  });

  it('Theorem 1 (Feed-Forward Flatness): Random trees in U(1) and U(2) have lambda_0 = 0 and flatten to I', () => {
    for (const stalkDim of [1, 2] as const) {
      const rng = createRng(100 + stalkDim);
      const nodeCount = 15;
      const nodes: SheafNode[] = Array.from({ length: nodeCount }, (_, i) => ({
        id: `v${i}`,
        x: i * 10,
        y: 0,
        state: randomState(stalkDim, rng),
        isMeta: false,
      }));

      // Build a random tree (beta_1 = 0)
      const edges: SheafEdge[] = [];
      for (let i = 1; i < nodeCount; i++) {
        const parent = Math.floor(rng() * i);
        edges.push({
          id: `e${i}`,
          source: `v${parent}`,
          target: `v${i}`,
          weight: 0.4 + 1.6 * rng(),
          transport: randomUnitary(stalkDim, rng),
        });
      }

      const tree: SheafNetwork = { stalkDim, nodes, edges };
      const analysis = analyzeSheaf(tree);

      expect(analysis.forest.betti1).toBe(0);
      expect(analysis.frustrationFloor).toBeLessThan(1e-10);
      // Multiplicity of zero eigenvalue equals stalkDim for a connected flat tree
      for (let k = 0; k < stalkDim; k++) {
        expect(analysis.eigen.eigenvalues[k]).toBeLessThan(1e-10);
      }

      // Flatten spanning tree: every single edge transport must become I_d
      const flattened = flattenSpanningForest(tree);
      const I = matIdentity(stalkDim);
      for (const edge of flattened.edges) {
        const diff = matFrobeniusNorm(matSub(edge.transport, I));
        expect(diff).toBeLessThan(1e-12);
      }
    }
  });

  it('Theorem 2 (Frustrated Loop Curvature): 4-node cycle with H_gamma = -1 yields lambda_0 = 2 - sqrt(2) and C_gamma = 2', () => {
    // 4-node cycle, w = 1, three edges with U = 1, one edge with U = e^{i*pi} = -1
    const nodes: SheafNode[] = [0, 1, 2, 3].map((i) => ({
      id: `n${i}`,
      x: i,
      y: 0,
      state: [{ re: 1, im: 0 }],
      isMeta: false,
    }));

    const edges: SheafEdge[] = [
      { id: 'e01', source: 'n0', target: 'n1', weight: 1, transport: unitaryU1(0) },
      { id: 'e12', source: 'n1', target: 'n2', weight: 1, transport: unitaryU1(0) },
      { id: 'e23', source: 'n2', target: 'n3', weight: 1, transport: unitaryU1(0) },
      { id: 'e30', source: 'n3', target: 'n0', weight: 1, transport: unitaryU1(Math.PI) },
    ];

    const cycleNet: SheafNetwork = { stalkDim: 1, nodes, edges };
    const analysis = analyzeSheaf(cycleNet);

    const expectedLambda0 = 2 - Math.SQRT2; // ~0.5857864376269049
    expect(analysis.frustrationFloor).toBeCloseTo(expectedLambda0, 10);
    expect(analysis.forest.betti1).toBe(1);
    expect(analysis.forest.cycles.length).toBe(1);
    expect(analysis.forest.cycles[0].curvature).toBeCloseTo(2, 10);
    expect(analysis.forest.totalCurvature).toBeCloseTo(2, 10);
  });

  it('Theorem 3 (Exact Gauge Invariance): Random local U(d) gauge transforms preserve spectrum, Dirichlet energy, and Wilson loop traces', () => {
    for (const stalkDim of [1, 2] as const) {
      const rng = createRng(300 + stalkDim);
      const nodeCount = 10;
      const nodes: SheafNode[] = Array.from({ length: nodeCount }, (_, i) => ({
        id: `n${i}`,
        x: 0,
        y: 0,
        state: randomState(stalkDim, rng),
        isMeta: i < 3,
      }));

      // Dense frustrated graph
      const edges: SheafEdge[] = [];
      let edgeId = 0;
      for (let i = 0; i < nodeCount; i++) {
        for (let j = i + 1; j < nodeCount; j++) {
          if ((i + j) % 2 === 0 || j === i + 1) {
            edges.push({
              id: `e${edgeId++}`,
              source: `n${i}`,
              target: `n${j}`,
              weight: 0.5 + 1.5 * rng(),
              transport: randomUnitary(stalkDim, rng),
            });
          }
        }
      }

      const original: SheafNetwork = { stalkDim, nodes, edges };
      const transformed = applyRandomGaugeTransform(original, rng);

      // Verify unitarity of all transformed edges
      for (const e of transformed.edges) {
        const UdU = matMul(matDagger(e.transport), e.transport);
        expect(matFrobeniusNorm(matSub(UdU, matIdentity(stalkDim)))).toBeLessThan(1e-12);
      }

      const specOrig = analyzeSheaf(original);
      const specTrans = analyzeSheaf(transformed);

      // 1. Full eigenspectrum invariant within 1e-9
      expect(specTrans.eigen.eigenvalues.length).toBe(specOrig.eigen.eigenvalues.length);
      for (let k = 0; k < specOrig.eigen.eigenvalues.length; k++) {
        expect(Math.abs(specTrans.eigen.eigenvalues[k] - specOrig.eigen.eigenvalues[k])).toBeLessThan(1e-9);
      }

      // 2. Dirichlet energy invariant within 1e-9
      const dirOrig = computeDirichletEnergy(original);
      const dirTrans = computeDirichletEnergy(transformed);
      expect(Math.abs(dirTrans.total - dirOrig.total)).toBeLessThan(1e-9);

      // 3. Wilson loop traces and curvatures invariant within 1e-9
      const fOrig = computeSpanningForestAndHolonomy(original);
      const fTrans = computeSpanningForestAndHolonomy(transformed);
      expect(fTrans.cycles.length).toBe(fOrig.cycles.length);
      for (let i = 0; i < fOrig.cycles.length; i++) {
        const c1 = fOrig.cycles[i];
        const c2 = fTrans.cycles[i];
        expect(Math.abs(c1.trace.re - c2.trace.re)).toBeLessThan(1e-9);
        expect(Math.abs(c1.trace.im - c2.trace.im)).toBeLessThan(1e-9);
        expect(Math.abs(c1.curvature - c2.curvature)).toBeLessThan(1e-9);
      }
    }
  });

  it('Theorem 4 (Split-Brain Fission): Two K6 cliques joined by a bridge split from 1 manifold to 2 manifolds as w_bridge drops', () => {
    function buildTwoK6(bridgeWeight: number): SheafNetwork {
      const nodes: SheafNode[] = [];
      for (let i = 0; i < 12; i++) {
        nodes.push({
          id: `n${i}`,
          x: i < 6 ? 0 : 10,
          y: i % 6,
          state: [{ re: 1, im: 0 }],
          isMeta: false,
          group: i < 6 ? 0 : 1,
        });
      }
      const edges: SheafEdge[] = [];
      let eid = 0;
      // Left K6 (0..5) and Right K6 (6..11)
      for (const offset of [0, 6]) {
        for (let i = 0; i < 6; i++) {
          for (let j = i + 1; j < 6; j++) {
            edges.push({
              id: `e${eid++}`,
              source: `n${offset + i}`,
              target: `n${offset + j}`,
              weight: 1.0,
              transport: unitaryU1(0.3),
            });
          }
        }
      }
      // Bridge edges connecting the two cliques
      edges.push({
        id: 'bridge0',
        source: 'n0',
        target: 'n6',
        weight: bridgeWeight,
        transport: unitaryU1(0.1),
        isBridge: true,
      });
      edges.push({
        id: 'bridge1',
        source: 'n1',
        target: 'n7',
        weight: bridgeWeight,
        transport: unitaryU1(-0.1),
        isBridge: true,
      });
      edges.push({
        id: 'bridge2',
        source: 'n2',
        target: 'n8',
        weight: bridgeWeight,
        transport: unitaryU1(0.2),
        isBridge: true,
      });
      return { stalkDim: 1, nodes, edges };
    }

    const tauIso = 8.0;

    // High bridge coupling -> 1 unified manifold
    const fusedNet = buildTwoK6(2.5);
    const fusedBounds = detectIsolatedManifolds(fusedNet, tauIso);
    expect(fusedBounds.manifoldCount).toBe(1);
    expect(fusedBounds.manifolds[0].nodeIds.length).toBe(12);

    // Low bridge coupling -> fission into 2 isolated manifolds
    const splitNet = buildTwoK6(0.15);
    const splitBounds = detectIsolatedManifolds(splitNet, tauIso);
    expect(splitBounds.manifoldCount).toBe(2);
    expect(splitBounds.manifolds[0].nodeIds.length).toBe(6);
    expect(splitBounds.manifolds[1].nodeIds.length).toBe(6);
    expect(splitBounds.manifolds[0].isolationRatio).toBeGreaterThan(tauIso);
    expect(splitBounds.manifolds[1].isolationRatio).toBeGreaterThan(tauIso);
  });

  it('Theorem 5 (Ineffability Compression Bound): ker(mu) collapses to ~0 when S_meta = S* and scales inversely with |S_meta|/|S*|', () => {
    function runIneffabilityTrial(metaCount: number): number {
      const rng = createRng(777);
      const n = 12;
      const nodes: SheafNode[] = Array.from({ length: n }, (_, i) => ({
        id: `n${i}`,
        x: i,
        y: 0,
        state: randomState(1, rng),
        isMeta: i < metaCount,
      }));
      const edges: SheafEdge[] = [];
      let eid = 0;
      for (let i = 0; i < n; i++) {
        edges.push({
          id: `e${eid++}`,
          source: `n${i}`,
          target: `n${(i + 1) % n}`,
          weight: 0.7,
          transport: unitaryU1(0.4 * ((i % 3) - 1)),
        });
        if (i % 2 === 0) {
          edges.push({
            id: `e${eid++}`,
            source: `n${i}`,
            target: `n${(i + 4) % n}`,
            weight: 0.45,
            transport: unitaryU1(0.8),
          });
        }
      }

      let net: SheafNetwork = { stalkDim: 1, nodes, edges };
      const L = buildSheafLaplacian(net);
      const tracker = createMetacognitionTracker(160);
      const cfg = { ...DEFAULT_DYNAMICS_CONFIG, dt: 0.08 };
      let lastIneff = 1;

      for (let step = 0; step < 160; step++) {
        const t = step * cfg.dt;
        net = stepDeterministicFlow(net, t, cfg, L);
        const point = recordMetacognitionSnapshot(tracker, net, t);
        lastIneff = point.ineffability;
      }
      return lastIneff;
    }

    const ineffFull = runIneffabilityTrial(12); // S_meta = S*
    const ineff9 = runIneffabilityTrial(9);
    const ineff6 = runIneffabilityTrial(6);
    const ineff3 = runIneffabilityTrial(3);

    expect(ineffFull).toBeLessThan(1e-4);
    expect(ineff9).toBeGreaterThan(0.05);
    expect(ineff6).toBeGreaterThan(ineff9);
    expect(ineff3).toBeGreaterThan(ineff6);
  });

  it('Diffusion Geometry & Procrustes Alignment produces stable 3D embeddings', () => {
    const rng = createRng(999);
    const nodes: SheafNode[] = Array.from({ length: 8 }, (_, i) => ({
      id: `n${i}`,
      x: i,
      y: 0,
      state: randomState(1, rng),
      isMeta: false,
    }));
    const edges: SheafEdge[] = Array.from({ length: 8 }, (_, i) => ({
      id: `e${i}`,
      source: `n${i}`,
      target: `n${(i + 1) % 8}`,
      weight: 1.0,
      transport: unitaryU1(0.25),
    }));
    const net: SheafNetwork = { stalkDim: 1, nodes, edges };
    const spec = analyzeSheaf(net);
    const geom1 = computeDiffusionGeometry(net, spec.eigen, 0.5);
    const geom2 = computeDiffusionGeometry(net, spec.eigen, 0.52, geom1.positions);

    expect(geom1.positions.size).toBe(8);
    expect(geom2.positions.size).toBe(8);
    // Small change in tau should produce small smooth shift in aligned 3D coordinates
    let maxShift = 0;
    for (const [id, p1] of geom1.positions) {
      const p2 = geom2.positions.get(id)!;
      const dist = Math.hypot(p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2]);
      if (dist > maxShift) maxShift = dist;
    }
    expect(maxShift).toBeLessThan(0.25);
  });

  it('Theorem 6 (Gauge-Invariant Emergent 3D Geometry): Diffusion distances & 3D MDS stay invariant under random local U(d) gauge transforms', () => {
    for (const stalkDim of [1, 2] as const) {
      const rng = createRng(600 + stalkDim);
      const n = 9;
      const nodes: SheafNode[] = Array.from({ length: n }, (_, i) => ({
        id: `g${i}`,
        x: i,
        y: 0,
        state: randomState(stalkDim, rng),
        isMeta: false,
      }));
      const edges: SheafEdge[] = [];
      let eid = 0;
      for (let i = 0; i < n; i++) {
        edges.push({
          id: `ge${eid++}`,
          source: `g${i}`,
          target: `g${(i + 1) % n}`,
          weight: 0.7 + rng(),
          transport: randomUnitary(stalkDim, rng),
        });
        if (i % 2 === 0) {
          edges.push({
            id: `ge${eid++}`,
            source: `g${i}`,
            target: `g${(i + 3) % n}`,
            weight: 0.5 + rng(),
            transport: randomUnitary(stalkDim, rng),
          });
        }
      }

      const netOrig: SheafNetwork = { stalkDim, nodes, edges };
      const netGauge = applyRandomGaugeTransform(netOrig, rng);

      const specOrig = analyzeSheaf(netOrig);
      const specGauge = analyzeSheaf(netGauge);

      const geomOrig = computeDiffusionGeometry(netOrig, specOrig.eigen, 0.5);
      const geomGauge = computeDiffusionGeometry(
        netGauge,
        specGauge.eigen,
        0.5,
        geomOrig.positions
      );

      // Every pairwise diffusion distance must be strictly gauge-invariant (< 1e-10)
      for (let i = 0; i < geomOrig.distanceMatrix.length; i++) {
        expect(
          Math.abs(geomOrig.distanceMatrix[i] - geomGauge.distanceMatrix[i])
        ).toBeLessThan(1e-10);
      }

      // Procrustes-aligned 3D coordinates must stay frozen (< 1e-8)
      for (const [id, p1] of geomOrig.positions) {
        const p2 = geomGauge.positions.get(id)!;
        const shift = Math.hypot(p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2]);
        expect(shift).toBeLessThan(1e-8);
      }
    }
  });

  it('Physical-to-Gauge Dictionaries: PLV covariance and Polar Decomposition non-unitarity diagnostics', () => {
    // 1. PLV Dictionary: 3 phase-locked oscillators with known phase lags
    const T = 64;
    const lag01 = 0.7;
    const lag12 = -1.1;
    const sig0: Complex[] = [];
    const sig1: Complex[] = [];
    const sig2: Complex[] = [];
    for (let t = 0; t < T; t++) {
      const base = 0.31 * t;
      sig0.push({ re: Math.cos(base), im: Math.sin(base) });
      sig1.push({ re: Math.cos(base + lag01), im: Math.sin(base + lag01) });
      sig2.push({ re: Math.cos(base + lag01 + lag12), im: Math.sin(base + lag01 + lag12) });
    }
    const plvNet = inferPhaseLockingSheaf(['a', 'b', 'c'], [sig0, sig1, sig2], 0.5);
    expect(plvNet.edges.length).toBe(3);
    const e01 = plvNet.edges.find((e) => e.source === 'a' && e.target === 'b')!;
    expect(e01.weight).toBeCloseTo(1.0, 10);
    expect(Math.atan2(e01.transport.im[0], e01.transport.re[0])).toBeCloseTo(lag01, 10);

    // 2. Polar Decomposition: Pure scaled unitary vs dissipative stretch
    const rng = createRng(808);
    const Utrue = randomUnitary(2, rng);
    const scaledU = {
      rows: 2,
      cols: 2,
      re: Float64Array.from(Utrue.re, (x) => x * 2.5),
      im: Float64Array.from(Utrue.im, (x) => x * 2.5),
    };
    const polarClean = polarDecomposeUnitary(scaledU);
    expect(polarClean.nonUnitarityRatio).toBeLessThan(1e-12);
    expect(matFrobeniusNorm(matSub(polarClean.unitary, Utrue))).toBeLessThan(1e-12);

    // Dissipative / anisotropic stretch (singular values 3.0 and 0.15)
    const stretch = {
      rows: 2,
      cols: 2,
      re: new Float64Array([3.0, 0, 0, 0.15]),
      im: new Float64Array([0, 0, 0, 0]),
    };
    const dissipative = matMul(Utrue, stretch);
    const polarDiss = polarDecomposeUnitary(dissipative);
    expect(polarDiss.nonUnitarityRatio).toBeGreaterThan(0.35);
    expect(polarDiss.conditionNumber).toBeCloseTo(20, 6);
    expect(matFrobeniusNorm(matSub(polarDiss.unitary, Utrue))).toBeLessThan(1e-10);

    // 3. Linear-Transport Sheaf recovery on U(2) trajectories
    const trajA: Complex[][] = [];
    const trajB: Complex[][] = [];
    for (let t = 0; t < 40; t++) {
      const x = randomState(2, rng);
      trajA.push(x);
      // y = Utrue * x
      const y: Complex[] = [0, 1].map((a) => ({
        re:
          Utrue.re[a * 2] * x[0].re -
          Utrue.im[a * 2] * x[0].im +
          Utrue.re[a * 2 + 1] * x[1].re -
          Utrue.im[a * 2 + 1] * x[1].im,
        im:
          Utrue.re[a * 2] * x[0].im +
          Utrue.im[a * 2] * x[0].re +
          Utrue.re[a * 2 + 1] * x[1].im +
          Utrue.im[a * 2 + 1] * x[1].re,
      }));
      trajB.push(y);
    }
    const inferred = inferLinearTransportSheaf(
      ['layer0', 'layer1'],
      [trajA, trajB],
      [['layer0', 'layer1']],
      2
    );
    expect(inferred.diagnostics[0].rSquared).toBeGreaterThan(0.999);
    expect(inferred.meanNonUnitarity).toBeLessThan(1e-5);
    expect(
      matFrobeniusNorm(matSub(inferred.network.edges[0].transport, Utrue))
    ).toBeLessThan(1e-5);
  });
});
