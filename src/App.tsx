import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  DEFAULT_DYNAMICS_CONFIG,
  MetacognitionTelemetryPoint,
  PresetId,
  SheafNetwork,
  SheafSpectralAnalysis,
  Vec3,
  analyzeSheaf,
  applyRandomGaugeTransform,
  applyThermalJitter,
  computeDiffusionGeometry,
  computeDirichletEnergy,
  convertStalkDimension,
  createMetacognitionTracker,
  detectIsolatedManifolds,
  flattenSpanningForest,
  getPreset,
  recordMetacognitionSnapshot,
  setBridgeWeight,
  stepDeterministicFlow,
} from './engine';
import { NetworkEditor } from './components/NetworkEditor';
import { ManifoldViewer3D } from './components/ManifoldViewer3D';
import { TelemetryDashboard } from './components/TelemetryDashboard';
import { GpuTelemetryReplay } from './components/GpuTelemetryReplay';

export function App() {
  const [viewMode, setViewMode] = useState<'simulator' | 'gpu-replay'>('simulator');
  const initialPreset = getPreset('frustrated-cortical');
  const [presetId, setPresetId] = useState<PresetId>(initialPreset.id);
  const [network, setNetwork] = useState<SheafNetwork>(() => initialPreset.build(1));
  const [topologyVersion, setTopologyVersion] = useState(0);

  const [tauIso, setTauIso] = useState<number>(initialPreset.defaultTauIso);
  const [diffusionTau, setDiffusionTau] = useState<number>(initialPreset.defaultDiffusionTau);
  const [bridgeWeight, setBridgeWeightState] = useState<number>(initialPreset.defaultBridgeWeight);
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [gaugeFlash, setGaugeFlash] = useState<string | null>(null);
  const [telemetry, setTelemetry] = useState<MetacognitionTelemetryPoint[]>([]);

  const trackerRef = useRef(createMetacognitionTracker(140));
  const simTimeRef = useRef(0);
  const prevPositionsRef = useRef<Map<string, Vec3> | undefined>(undefined);
  const networkRef = useRef(network);
  networkRef.current = network;

  const presetDef = useMemo(() => getPreset(presetId), [presetId]);
  const hasBridge = useMemo(
    () => network.edges.some((e) => e.isBridge),
    [network.edges]
  );

  // Heavy spectral & topological analysis — recomputed ONLY when topology/weights/gauge change
  const baseSpectral = useMemo(() => {
    void topologyVersion;
    return analyzeSheaf(networkRef.current);
  }, [topologyVersion]);

  const boundaries = useMemo(() => {
    void topologyVersion;
    return detectIsolatedManifolds(networkRef.current, tauIso);
  }, [topologyVersion, tauIso]);

  // 3D diffusion geometry — recomputed when spectrum or diffusionTau changes, Procrustes-aligned
  const baseGeometry = useMemo(() => {
    const geom = computeDiffusionGeometry(
      networkRef.current,
      baseSpectral.eigen,
      diffusionTau,
      prevPositionsRef.current
    );
    prevPositionsRef.current = geom.positions;
    return geom;
  }, [baseSpectral, diffusionTau]);

  // Lightweight live Dirichlet energy & frustration update on every state tick
  const liveDirichlet = useMemo(() => computeDirichletEnergy(network), [network]);

  const liveAnalysis: SheafSpectralAnalysis = useMemo(
    () => ({
      ...baseSpectral,
      dirichletEnergy: liveDirichlet.total,
      edgeEnergies: liveDirichlet.edgeEnergies,
      nodeFrustrations: liveDirichlet.nodeFrustrations,
    }),
    [baseSpectral, liveDirichlet]
  );

  const liveGeometry = useMemo(() => {
    let maxFrust = 0;
    for (const v of liveDirichlet.nodeFrustrations.values()) {
      if (v > maxFrust) maxFrust = v;
    }
    return {
      ...baseGeometry,
      nodeFrustrations: liveDirichlet.nodeFrustrations,
      maxFrustration: maxFrust,
    };
  }, [baseGeometry, liveDirichlet]);

  const flashNotice = useCallback((msg: string) => {
    setGaugeFlash(msg);
    window.setTimeout(() => {
      setGaugeFlash((curr) => (curr === msg ? null : curr));
    }, 2400);
  }, []);

  const commitTopologyNetwork = useCallback(
    (next: SheafNetwork, resetProcrustes = false) => {
      if (resetProcrustes) {
        prevPositionsRef.current = undefined;
      }
      networkRef.current = next;
      setNetwork(next);
      setTopologyVersion((v) => v + 1);
    },
    []
  );

  const handleSelectPreset = useCallback(
    (id: PresetId) => {
      const def = getPreset(id);
      setPresetId(id);
      setTauIso(def.defaultTauIso);
      setDiffusionTau(def.defaultDiffusionTau);
      setBridgeWeightState(def.defaultBridgeWeight);
      trackerRef.current = createMetacognitionTracker(140);
      simTimeRef.current = 0;
      setTelemetry([]);
      const built = def.build(networkRef.current.stalkDim);
      commitTopologyNetwork(built, true);
    },
    [commitTopologyNetwork]
  );

  const handleChangeStalkDim = useCallback(
    (dim: 1 | 2) => {
      if (dim === networkRef.current.stalkDim) return;
      const converted = convertStalkDimension(networkRef.current, dim);
      trackerRef.current = createMetacognitionTracker(140);
      setTelemetry([]);
      commitTopologyNetwork(converted, true);
    },
    [commitTopologyNetwork]
  );

  const handleChangeBridgeWeight = useCallback(
    (w: number) => {
      setBridgeWeightState(w);
      const updated = setBridgeWeight(networkRef.current, w);
      commitTopologyNetwork(updated, false);
    },
    [commitTopologyNetwork]
  );

  const handleRandomGauge = useCallback(() => {
    const beforeLam0 = baseSpectral.frustrationFloor;
    const beforeE = liveDirichlet.total;
    const transformed = applyRandomGaugeTransform(networkRef.current);
    const afterE = computeDirichletEnergy(transformed).total;
    commitTopologyNetwork(transformed, false);
    const dE = Math.abs(afterE - beforeE);
    flashNotice(`Gauge Invariant · ΔE=${dE.toExponential(1)} · λ₀=${beforeLam0.toFixed(4)}`);
  }, [baseSpectral.frustrationFloor, liveDirichlet.total, commitTopologyNetwork, flashNotice]);

  const handleFlattenTree = useCallback(() => {
    const flattened = flattenSpanningForest(networkRef.current);
    commitTopologyNetwork(flattened, false);
    flashNotice('Spanning Tree Gauge-Fixed → I_d');
  }, [commitTopologyNetwork, flashNotice]);

  const handleAdjustMetaCount = useCallback(
    (delta: number) => {
      const curr = networkRef.current;
      const nodes = [...curr.nodes];
      if (delta > 0) {
        const idx = nodes.findIndex((n) => !n.isMeta);
        if (idx === -1) return;
        nodes[idx] = { ...nodes[idx], isMeta: true };
      } else if (delta < 0) {
        let idx = -1;
        for (let i = nodes.length - 1; i >= 0; i--) {
          if (nodes[i].isMeta) {
            idx = i;
            break;
          }
        }
        if (idx === -1) return;
        nodes[idx] = { ...nodes[idx], isMeta: false };
      }
      commitTopologyNetwork({ ...curr, nodes }, false);
    },
    [commitTopologyNetwork]
  );

  const stepSimulation = useCallback(() => {
    const dt = DEFAULT_DYNAMICS_CONFIG.dt;
    simTimeRef.current += dt;
    const t = simTimeRef.current;

    if (presetDef.thermalJitter) {
      // Thermal Rock: rapidly jitter weak couplings and phases physically
      const jittered = applyThermalJitter(
        networkRef.current,
        Math.floor(t * 1000) + 17
      );
      networkRef.current = jittered;
      setNetwork(jittered);
      setTopologyVersion((v) => v + 1);
      recordMetacognitionSnapshot(trackerRef.current, jittered, t);
      setTelemetry([...trackerRef.current.telemetry]);
      return;
    }

    const next = stepDeterministicFlow(
      networkRef.current,
      t,
      DEFAULT_DYNAMICS_CONFIG,
      baseSpectral.laplacian
    );
    networkRef.current = next;
    setNetwork(next);
    recordMetacognitionSnapshot(trackerRef.current, next, t);
    setTelemetry([...trackerRef.current.telemetry]);
  }, [baseSpectral.laplacian, presetDef.thermalJitter]);

  // Live deterministic simulation loop
  useEffect(() => {
    if (!isPlaying) return;
    const intervalMs = presetDef.thermalJitter ? 180 : 45;
    const id = window.setInterval(stepSimulation, intervalMs);
    return () => window.clearInterval(id);
  }, [isPlaying, stepSimulation, presetDef.thermalJitter]);

  const handleLaunchPresetFromReplay = useCallback(
    (id: PresetId, customBridge?: number) => {
      handleSelectPreset(id);
      if (customBridge !== undefined) {
        window.setTimeout(() => {
          handleChangeBridgeWeight(customBridge);
        }, 0);
      }
      setViewMode('simulator');
    },
    [handleSelectPreset, handleChangeBridgeWeight]
  );

  return (
    <div className="w-screen h-screen bg-[#080a0f] text-slate-100 flex flex-col overflow-hidden">
      {/* Compact Top Mode Switcher Bar */}
      <div className="h-9 shrink-0 border-b border-slate-800 bg-[#0b0e14] px-3 flex items-center justify-between font-mono text-[11px]">
        <div className="flex items-center gap-2">
          <span className="font-bold tracking-wider text-cyan-400">SHEAFMIND</span>
          <span className="text-slate-600">|</span>
          <span className="text-slate-400 hidden sm:inline">Cellular Sheaf &amp; Discrete Gauge Workbench</span>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => setViewMode('simulator')}
            className={`px-2.5 py-1 border cursor-pointer transition-colors ${
              viewMode === 'simulator'
                ? 'border-cyan-400 bg-cyan-950/60 text-cyan-200'
                : 'border-slate-800 bg-transparent text-slate-400 hover:text-slate-200'
            }`}
          >
            3D SIMULATOR
          </button>
          <button
            onClick={() => setViewMode('gpu-replay')}
            className={`px-2.5 py-1 border cursor-pointer transition-colors ${
              viewMode === 'gpu-replay'
                ? 'border-emerald-400 bg-emerald-950/60 text-emerald-200'
                : 'border-slate-800 bg-transparent text-slate-400 hover:text-slate-200'
            }`}
          >
            REAL GPU REPLAY (EXP. 1–62)
          </button>
        </div>
      </div>

      {viewMode === 'gpu-replay' ? (
        <div className="flex-1 min-h-0">
          <GpuTelemetryReplay onLaunchPresetIn3D={handleLaunchPresetFromReplay} />
        </div>
      ) : (
        <div className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden">
          {/* LEFT PANE: Interactive Network & Gauge Editor */}
          <div className="w-full lg:w-[440px] xl:w-[490px] h-[48vh] lg:h-full shrink-0">
            <NetworkEditor
              network={network}
              presetId={presetId}
              analysis={liveAnalysis}
              boundaries={boundaries}
              tauIso={tauIso}
              diffusionTau={diffusionTau}
              bridgeWeight={bridgeWeight}
              hasBridge={hasBridge}
              isPlaying={isPlaying}
              gaugeFlash={gaugeFlash}
              onSelectPreset={handleSelectPreset}
              onChangeStalkDim={handleChangeStalkDim}
              onChangeTauIso={setTauIso}
              onChangeDiffusionTau={setDiffusionTau}
              onChangeBridgeWeight={handleChangeBridgeWeight}
              onTogglePlay={() => setIsPlaying((p) => !p)}
              onStepOnce={stepSimulation}
              onRandomGauge={handleRandomGauge}
              onFlattenTree={handleFlattenTree}
              onUpdateNetwork={commitTopologyNetwork}
              onAdjustMetaCount={handleAdjustMetaCount}
            />
          </div>

          {/* RIGHT COLUMN: Top 3D Manifold Viewer + Bottom Telemetry Dashboard */}
          <div className="flex-1 flex flex-col min-w-0 min-h-0 h-[52vh] lg:h-full">
            {/* TOP-RIGHT PANE: 3D Experiential Geometry Viewer */}
            <div className="flex-[1.35] min-h-0">
              <ManifoldViewer3D
                network={network}
                analysis={liveAnalysis}
                boundaries={boundaries}
                geometry={liveGeometry}
                diffusionTau={diffusionTau}
              />
            </div>

            {/* BOTTOM-RIGHT PANE: Live Telemetry & Theory Dashboard */}
            <div className="flex-1 min-h-[210px] max-h-[340px]">
              <TelemetryDashboard
                analysis={liveAnalysis}
                boundaries={boundaries}
                tauIso={tauIso}
                telemetry={telemetry}
                stalkDim={network.stalkDim}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
