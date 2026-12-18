import React, { useRef, useState } from 'react';
import {
  GitBranch,
  Layers,
  Minus,
  MousePointer2,
  Pause,
  Play,
  Plus,
  PlusCircle,
  Shuffle,
  SkipForward,
  Sparkles,
  Trash2,
} from 'lucide-react';
import {
  BoundaryAnalysis,
  PRESETS,
  PresetId,
  SheafEdge,
  SheafNetwork,
  SheafNode,
  SheafSpectralAnalysis,
  extractU2Params,
  matFrobeniusNorm,
  matIdentity,
  matSub,
  unitaryU1,
  unitaryU2,
} from '../engine';

export type EditorTool = 'select' | 'add-node' | 'add-edge' | 'toggle-meta';

const MANIFOLD_COLORS = [
  '#22d3ee', // cyan
  '#34d399', // emerald
  '#fbbf24', // amber
  '#a78bfa', // violet
  '#fb7185', // rose
  '#60a5fa', // blue
];

interface NetworkEditorProps {
  network: SheafNetwork;
  presetId: PresetId;
  analysis: SheafSpectralAnalysis;
  boundaries: BoundaryAnalysis;
  tauIso: number;
  diffusionTau: number;
  bridgeWeight: number;
  hasBridge: boolean;
  isPlaying: boolean;
  gaugeFlash: string | null;
  onSelectPreset: (id: PresetId) => void;
  onChangeStalkDim: (dim: 1 | 2) => void;
  onChangeTauIso: (val: number) => void;
  onChangeDiffusionTau: (val: number) => void;
  onChangeBridgeWeight: (val: number) => void;
  onTogglePlay: () => void;
  onStepOnce: () => void;
  onRandomGauge: () => void;
  onFlattenTree: () => void;
  onUpdateNetwork: (next: SheafNetwork, resetLayout?: boolean) => void;
  onAdjustMetaCount: (delta: number) => void;
}

export const NetworkEditor: React.FC<NetworkEditorProps> = ({
  network,
  presetId,
  analysis,
  boundaries,
  tauIso,
  diffusionTau,
  bridgeWeight,
  hasBridge,
  isPlaying,
  gaugeFlash,
  onSelectPreset,
  onChangeStalkDim,
  onChangeTauIso,
  onChangeDiffusionTau,
  onChangeBridgeWeight,
  onTogglePlay,
  onStepOnce,
  onRandomGauge,
  onFlattenTree,
  onUpdateNetwork,
  onAdjustMetaCount,
}) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [tool, setTool] = useState<EditorTool>('select');
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [draggingNodeId, setDraggingNodeId] = useState<string | null>(null);
  const [edgeDraftSource, setEdgeDraftSource] = useState<string | null>(null);
  const [cursorSvg, setCursorSvg] = useState<{ x: number; y: number } | null>(null);

  const selectedEdge = network.edges.find((e) => e.id === selectedEdgeId) ?? null;
  const selectedNode = network.nodes.find((n) => n.id === selectedNodeId) ?? null;
  const metaCount = network.nodes.filter((n) => n.isMeta).length;

  const getSvgCoords = (e: React.MouseEvent<SVGSVGElement>): { x: number; y: number } => {
    const svg = svgRef.current;
    if (!svg) return { x: 280, y: 240 };
    const rect = svg.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * 560;
    const y = ((e.clientY - rect.top) / rect.height) * 480;
    return {
      x: Math.max(24, Math.min(536, x)),
      y: Math.max(24, Math.min(456, y)),
    };
  };

  const handleSvgMouseDown = (e: React.MouseEvent<SVGSVGElement>) => {
    if (e.button !== 0) return;
    if (tool === 'add-node') {
      const pt = getSvgCoords(e);
      const id = `v${Date.now().toString(36).slice(-4)}`;
      const newNode: SheafNode = {
        id,
        label: `N${network.nodes.length}`,
        x: pt.x,
        y: pt.y,
        state:
          network.stalkDim === 1
            ? [{ re: 1, im: 0 }]
            : [
                { re: 0.8, im: 0 },
                { re: 0, im: 0.6 },
              ],
        isMeta: false,
      };
      onUpdateNetwork({ ...network, nodes: [...network.nodes, newNode] });
      setSelectedNodeId(id);
      setSelectedEdgeId(null);
    } else if (tool === 'select') {
      setSelectedNodeId(null);
      setSelectedEdgeId(null);
    } else if (tool === 'add-edge') {
      setEdgeDraftSource(null);
    }
  };

  const handleSvgMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const pt = getSvgCoords(e);
    setCursorSvg(pt);
    if (draggingNodeId && tool === 'select') {
      const nodes = network.nodes.map((nd) =>
        nd.id === draggingNodeId ? { ...nd, x: pt.x, y: pt.y } : nd
      );
      onUpdateNetwork({ ...network, nodes });
    }
  };

  const handleSvgMouseUp = () => {
    setDraggingNodeId(null);
  };

  const handleNodeMouseDown = (e: React.MouseEvent, node: SheafNode) => {
    e.stopPropagation();
    if (e.button !== 0) return;

    if (tool === 'toggle-meta') {
      const nodes = network.nodes.map((nd) =>
        nd.id === node.id ? { ...nd, isMeta: !nd.isMeta } : nd
      );
      onUpdateNetwork({ ...network, nodes });
      return;
    }

    if (tool === 'add-edge') {
      if (!edgeDraftSource) {
        setEdgeDraftSource(node.id);
      } else if (edgeDraftSource !== node.id) {
        const exists = network.edges.some(
          (ed) =>
            (ed.source === edgeDraftSource && ed.target === node.id) ||
            (ed.source === node.id && ed.target === edgeDraftSource)
        );
        if (!exists) {
          const newEdge: SheafEdge = {
            id: `e_${Date.now().toString(36).slice(-4)}`,
            source: edgeDraftSource,
            target: node.id,
            weight: 1.0,
            transport:
              network.stalkDim === 1 ? unitaryU1(0.6) : unitaryU2(0.2, 0.7, 0.3, -0.2),
          };
          onUpdateNetwork({ ...network, edges: [...network.edges, newEdge] });
          setSelectedEdgeId(newEdge.id);
          setSelectedNodeId(null);
        }
        setEdgeDraftSource(null);
      }
      return;
    }

    // Select / Drag
    setSelectedNodeId(node.id);
    setSelectedEdgeId(null);
    setDraggingNodeId(node.id);
  };

  const handleEdgeClick = (e: React.MouseEvent, edge: SheafEdge) => {
    e.stopPropagation();
    setSelectedEdgeId(edge.id);
    setSelectedNodeId(null);
  };

  const handleEdgeRightClick = (e: React.MouseEvent, edge: SheafEdge) => {
    e.preventDefault();
    e.stopPropagation();
    const edges = network.edges.filter((ed) => ed.id !== edge.id);
    onUpdateNetwork({ ...network, edges });
    if (selectedEdgeId === edge.id) setSelectedEdgeId(null);
  };

  const handleDeleteNode = (nodeId: string) => {
    const nodes = network.nodes.filter((n) => n.id !== nodeId);
    const edges = network.edges.filter((e) => e.source !== nodeId && e.target !== nodeId);
    onUpdateNetwork({ ...network, nodes, edges });
    setSelectedNodeId(null);
  };

  const handleUpdateEdgeWeight = (edgeId: string, weight: number) => {
    const edges = network.edges.map((e) => (e.id === edgeId ? { ...e, weight } : e));
    onUpdateNetwork({ ...network, edges });
  };

  const handleUpdateEdgeU1 = (edgeId: string, theta: number) => {
    const edges = network.edges.map((e) =>
      e.id === edgeId ? { ...e, transport: unitaryU1(theta) } : e
    );
    onUpdateNetwork({ ...network, edges });
  };

  const handleUpdateEdgeU2 = (
    edgeId: string,
    patch: Partial<{ alpha: number; theta: number; phi: number; lambda: number }>
  ) => {
    const edge = network.edges.find((e) => e.id === edgeId);
    if (!edge) return;
    const curr = extractU2Params(edge.transport);
    const next = { ...curr, ...patch };
    const edges = network.edges.map((e) =>
      e.id === edgeId
        ? { ...e, transport: unitaryU2(next.alpha, next.theta, next.phi, next.lambda) }
        : e
    );
    onUpdateNetwork({ ...network, edges });
  };

  const nodeMap = new Map<string, SheafNode>();
  for (const nd of network.nodes) nodeMap.set(nd.id, nd);

  const I_d = matIdentity(network.stalkDim);

  // Edge color helper: neutral slate when U ~ I, vivid cyan/amber/magenta when twisted
  const getEdgeStroke = (edge: SheafEdge): string => {
    if (edge.id === selectedEdgeId) return '#ffffff';
    if (edge.weight <= 1e-4) return '#1e293b';
    const deviation = matFrobeniusNorm(matSub(edge.transport, I_d));
    const isChord = analysis.forest.chordEdgeIds.has(edge.id);
    if (deviation < 1e-3) {
      return isChord ? '#475569' : '#64748b';
    }
    if (edge.isBridge) return '#f59e0b';
    if (isChord) return '#f43f5e'; // irreducible chord curvature
    return '#38bdf8';
  };

  return (
    <div className="flex flex-col h-full bg-[#0b0e14] border-r border-slate-800/90 select-none overflow-hidden">
      {/* Header & Presets */}
      <div className="px-3 py-2.5 border-b border-slate-800/90 bg-[#0d1119]">
        <div className="flex items-center justify-between gap-2 mb-2">
          <div className="flex items-center gap-2">
            <span className="inline-block w-2 h-2 rounded-full bg-cyan-400 shadow-[0_0_8px_#22d3ee]" />
            <h1 className="text-xs font-semibold tracking-widest uppercase text-slate-100">
              SheafMind
            </h1>
            <span className="text-[10px] font-mono-num text-slate-500 border border-slate-800 px-1.5 py-0.5 rounded">
              U({network.stalkDim})
            </span>
          </div>

          {/* Stalk dimension selector */}
          <div className="flex items-center rounded border border-slate-800 bg-[#080a0f] p-0.5 text-[10px] font-mono-num">
            <button
              onClick={() => onChangeStalkDim(1)}
              className={`px-2 py-0.5 rounded transition-colors cursor-pointer ${
                network.stalkDim === 1
                  ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              d=1 U(1)
            </button>
            <button
              onClick={() => onChangeStalkDim(2)}
              className={`px-2 py-0.5 rounded transition-colors cursor-pointer ${
                network.stalkDim === 2
                  ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              d=2 U(2)
            </button>
          </div>
        </div>

        {/* Preset Pills */}
        <div className="grid grid-cols-5 gap-1">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              onClick={() => onSelectPreset(p.id)}
              title={p.subtitle}
              className={`px-1.5 py-1 text-[10px] font-medium rounded border transition-all truncate cursor-pointer ${
                presetId === p.id
                  ? 'bg-cyan-500/15 border-cyan-500/60 text-cyan-200'
                  : 'bg-[#080a0f] border-slate-800 text-slate-400 hover:border-slate-700 hover:text-slate-200'
              }`}
            >
              {p.shortName}
            </button>
          ))}
        </div>
      </div>

      {/* Simulation & Gauge Action Bar */}
      <div className="px-3 py-2 border-b border-slate-800/80 bg-[#090c12] flex flex-wrap items-center gap-1.5">
        <button
          onClick={onTogglePlay}
          className={`flex items-center gap-1 px-2.5 py-1 rounded text-[11px] font-medium border transition-colors cursor-pointer ${
            isPlaying
              ? 'bg-emerald-500/15 border-emerald-500/50 text-emerald-300'
              : 'bg-slate-900 border-slate-700 text-slate-200 hover:border-slate-600'
          }`}
        >
          {isPlaying ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
          {isPlaying ? 'Flowing' : 'Paused'}
        </button>

        <button
          onClick={onStepOnce}
          title="Step deterministic RK4 flow once"
          className="flex items-center gap-1 px-2 py-1 rounded text-[11px] bg-slate-900 border border-slate-800 text-slate-300 hover:border-slate-600 cursor-pointer"
        >
          <SkipForward className="w-3 h-3" />
          Step
        </button>

        <div className="h-4 w-px bg-slate-800 mx-0.5" />

        <button
          onClick={onRandomGauge}
          title="Apply random local unitary gauge transformation g_v in U(d) — spectrum & Wilson loops remain invariant"
          className="flex items-center gap-1 px-2 py-1 rounded text-[11px] bg-violet-500/10 border border-violet-500/40 text-violet-300 hover:bg-violet-500/20 cursor-pointer"
        >
          <Shuffle className="w-3 h-3" />
          Random Gauge
        </button>

        <button
          onClick={onFlattenTree}
          title="Gauge-fix spanning forest edges to I_d, isolating irreducible curvature onto chord edges"
          className="flex items-center gap-1 px-2 py-1 rounded text-[11px] bg-amber-500/10 border border-amber-500/40 text-amber-300 hover:bg-amber-500/20 cursor-pointer"
        >
          <GitBranch className="w-3 h-3" />
          Flatten Tree
        </button>

        {gaugeFlash && (
          <span className="ml-auto text-[10px] font-mono-num text-emerald-400 animate-pulse">
            {gaugeFlash}
          </span>
        )}
      </div>

      {/* Parameter Sliders */}
      <div className="px-3 py-2 border-b border-slate-800/80 bg-[#0b0e14] space-y-2 text-[11px]">
        <div className="grid grid-cols-2 gap-3">
          <div>
            <div className="flex justify-between text-slate-400 mb-0.5">
              <span>Isolation τ_iso</span>
              <span className="font-mono-num text-cyan-300">{tauIso.toFixed(1)}</span>
            </div>
            <input
              type="range"
              min={1}
              max={25}
              step={0.5}
              value={tauIso}
              onChange={(e) => onChangeTauIso(parseFloat(e.target.value))}
              className="w-full h-1.5 bg-slate-800 rounded-lg cursor-pointer"
            />
          </div>

          <div>
            <div className="flex justify-between text-slate-400 mb-0.5">
              <span>Diffusion τ</span>
              <span className="font-mono-num text-cyan-300">{diffusionTau.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.05}
              max={2.5}
              step={0.05}
              value={diffusionTau}
              onChange={(e) => onChangeDiffusionTau(parseFloat(e.target.value))}
              className="w-full h-1.5 bg-slate-800 rounded-lg cursor-pointer"
            />
          </div>
        </div>

        {/* Conditional Corpus Callosum Slider */}
        {hasBridge && (
          <div className="pt-1 border-t border-slate-800/60">
            <div className="flex justify-between text-amber-300 mb-0.5">
              <span className="font-medium">Corpus Callosum Coupling w_bridge</span>
              <span className="font-mono-num">{bridgeWeight.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={2.0}
              step={0.02}
              value={bridgeWeight}
              onChange={(e) => onChangeBridgeWeight(parseFloat(e.target.value))}
              className="w-full h-1.5 bg-slate-800 rounded-lg cursor-pointer"
            />
          </div>
        )}

        {/* Quick S_meta size control + Editor tools */}
        <div className="flex items-center justify-between pt-1 border-t border-slate-800/60 gap-2">
          <div className="flex items-center gap-1">
            {(
              [
                ['select', MousePointer2, 'Drag / Inspect'],
                ['add-node', PlusCircle, 'Add Node'],
                ['add-edge', Layers, 'Draw Edge'],
                ['toggle-meta', Sparkles, 'Toggle S_meta'],
              ] as const
            ).map(([id, Icon, label]) => (
              <button
                key={id}
                onClick={() => {
                  setTool(id);
                  setEdgeDraftSource(null);
                }}
                title={label}
                className={`flex items-center gap-1 px-2 py-1 rounded text-[10px] border transition-colors cursor-pointer ${
                  tool === id
                    ? 'bg-cyan-500/20 border-cyan-500/60 text-cyan-200'
                    : 'bg-[#080a0f] border-slate-800 text-slate-400 hover:text-slate-200'
                }`}
              >
                <Icon className="w-3 h-3" />
                <span className="hidden xl:inline">{label.split(' ')[0]}</span>
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1.5 text-[10px] font-mono-num">
            <span className="text-fuchsia-300">
              |S_meta| {metaCount}/{network.nodes.length}
            </span>
            <button
              onClick={() => onAdjustMetaCount(-1)}
              className="p-0.5 rounded border border-slate-700 bg-slate-900 text-slate-300 hover:border-fuchsia-500/60 cursor-pointer"
              title="Shrink S_meta by 1 node"
            >
              <Minus className="w-3 h-3" />
            </button>
            <button
              onClick={() => onAdjustMetaCount(1)}
              className="p-0.5 rounded border border-slate-700 bg-slate-900 text-slate-300 hover:border-fuchsia-500/60 cursor-pointer"
              title="Expand S_meta by 1 node"
            >
              <Plus className="w-3 h-3" />
            </button>
          </div>
        </div>
      </div>

      {/* 2D Interactive SVG Graph Canvas */}
      <div className="relative flex-1 min-h-0 bg-[#07090e] overflow-hidden">
        <svg
          ref={svgRef}
          viewBox="0 0 560 480"
          className="w-full h-full cursor-crosshair"
          onMouseDown={handleSvgMouseDown}
          onMouseMove={handleSvgMouseMove}
          onMouseUp={handleSvgMouseUp}
          onMouseLeave={handleSvgMouseUp}
        >
          {/* Subtle grid */}
          <defs>
            <pattern id="grid2d" width="40" height="40" patternUnits="userSpaceOnUse">
              <path
                d="M 40 0 L 0 0 0 40"
                fill="none"
                stroke="#111827"
                strokeWidth="0.8"
              />
            </pattern>
          </defs>
          <rect width="560" height="480" fill="url(#grid2d)" />

          {/* Edges */}
          {network.edges.map((edge) => {
            const u = nodeMap.get(edge.source);
            const v = nodeMap.get(edge.target);
            if (!u || !v) return null;
            const isChord = analysis.forest.chordEdgeIds.has(edge.id);
            const isSelected = edge.id === selectedEdgeId;
            const stroke = getEdgeStroke(edge);
            const strokeWidth = Math.max(0.8, Math.min(4.5, 0.7 + edge.weight * 1.4));
            const opacity = edge.weight <= 1e-4 ? 0.15 : isSelected ? 1 : 0.72;

            return (
              <g key={edge.id}>
                {/* Wide invisible hit target */}
                <line
                  x1={u.x}
                  y1={u.y}
                  x2={v.x}
                  y2={v.y}
                  stroke="transparent"
                  strokeWidth={12}
                  className="cursor-pointer"
                  onClick={(e) => handleEdgeClick(e, edge)}
                  onContextMenu={(e) => handleEdgeRightClick(e, edge)}
                />
                <line
                  x1={u.x}
                  y1={u.y}
                  x2={v.x}
                  y2={v.y}
                  stroke={stroke}
                  strokeWidth={isSelected ? strokeWidth + 1.5 : strokeWidth}
                  strokeOpacity={opacity}
                  strokeDasharray={isChord ? '4 3' : undefined}
                  pointerEvents="none"
                />
              </g>
            );
          })}

          {/* Draft edge preview */}
          {edgeDraftSource && cursorSvg && nodeMap.get(edgeDraftSource) && (
            <line
              x1={nodeMap.get(edgeDraftSource)!.x}
              y1={nodeMap.get(edgeDraftSource)!.y}
              x2={cursorSvg.x}
              y2={cursorSvg.y}
              stroke="#22d3ee"
              strokeWidth={1.5}
              strokeDasharray="4 4"
              pointerEvents="none"
            />
          )}

          {/* Nodes */}
          {network.nodes.map((node) => {
            const mIdx = boundaries.nodeToManifold.get(node.id) ?? 0;
            const fill = MANIFOLD_COLORS[mIdx % MANIFOLD_COLORS.length];
            const isSelected = node.id === selectedNodeId;
            const phase = Math.atan2(node.state[0]?.im ?? 0, node.state[0]?.re ?? 1);
            const px = node.x + Math.cos(phase) * 9;
            const py = node.y + Math.sin(phase) * 9;

            return (
              <g
                key={node.id}
                className="cursor-pointer"
                onMouseDown={(e) => handleNodeMouseDown(e, node)}
              >
                {/* S_meta outer halo */}
                {node.isMeta && (
                  <circle
                    cx={node.x}
                    cy={node.y}
                    r={16}
                    fill="none"
                    stroke="#e879f9"
                    strokeWidth={1.6}
                    strokeDasharray="3 2"
                    opacity={0.9}
                  />
                )}
                {/* Selection ring */}
                {isSelected && (
                  <circle
                    cx={node.x}
                    cy={node.y}
                    r={19}
                    fill="none"
                    stroke="#ffffff"
                    strokeWidth={1.2}
                    opacity={0.85}
                  />
                )}
                <circle
                  cx={node.x}
                  cy={node.y}
                  r={11}
                  fill="#0b0e14"
                  stroke={fill}
                  strokeWidth={2}
                />
                {/* Phase vector needle */}
                <line
                  x1={node.x}
                  y1={node.y}
                  x2={px}
                  y2={py}
                  stroke={fill}
                  strokeWidth={1.6}
                  strokeLinecap="round"
                />
                <text
                  x={node.x}
                  y={node.y + 22}
                  textAnchor="middle"
                  className="fill-slate-400 text-[9px] font-mono-num pointer-events-none"
                >
                  {node.label ?? node.id}
                </text>
              </g>
            );
          })}
        </svg>

        {/* Bottom-left legend overlay */}
        <div className="absolute bottom-2 left-2.5 flex items-center gap-3 text-[10px] text-slate-400 bg-[#080a0f]/85 border border-slate-800/80 px-2 py-1 rounded backdrop-blur-sm pointer-events-none">
          <span className="flex items-center gap-1">
            <span className="w-2.5 h-0.5 bg-slate-500 inline-block" /> Tree (U=I)
          </span>
          <span className="flex items-center gap-1">
            <span className="w-2.5 h-0.5 bg-rose-500 inline-block border-b border-dashed" /> Chord
          </span>
          <span className="flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-full border border-fuchsia-400 border-dashed inline-block" />{' '}
            S_meta
          </span>
          <span className="text-slate-500">Right-click edge: sever</span>
        </div>
      </div>

      {/* Inline Selected Edge / Node Inspector */}
      {(selectedEdge || selectedNode) && (
        <div className="px-3 py-2 border-t border-slate-800 bg-[#0d1119] text-[11px]">
          {selectedEdge && (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="font-mono-num text-cyan-300">
                  Edge {selectedEdge.source} → {selectedEdge.target}
                  {analysis.forest.chordEdgeIds.has(selectedEdge.id) ? ' [CHORD]' : ' [TREE]'}
                </span>
                <button
                  onClick={() => {
                    onUpdateNetwork({
                      ...network,
                      edges: network.edges.filter((e) => e.id !== selectedEdge.id),
                    });
                    setSelectedEdgeId(null);
                  }}
                  className="flex items-center gap-1 text-[10px] text-rose-400 hover:text-rose-300 cursor-pointer"
                >
                  <Trash2 className="w-3 h-3" /> Sever
                </button>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <div className="flex justify-between text-slate-400">
                    <span>Coupling w_e</span>
                    <span className="font-mono-num text-slate-200">
                      {selectedEdge.weight.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={3}
                    step={0.05}
                    value={selectedEdge.weight}
                    onChange={(e) =>
                      handleUpdateEdgeWeight(selectedEdge.id, parseFloat(e.target.value))
                    }
                    className="w-full h-1.5 bg-slate-800 rounded cursor-pointer"
                  />
                </div>

                {network.stalkDim === 1 ? (
                  <div>
                    <div className="flex justify-between text-slate-400">
                      <span>Gauge θ (rad)</span>
                      <span className="font-mono-num text-slate-200">
                        {Math.atan2(
                          selectedEdge.transport.im[0],
                          selectedEdge.transport.re[0]
                        ).toFixed(2)}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={-Math.PI}
                      max={Math.PI}
                      step={0.05}
                      value={Math.atan2(
                        selectedEdge.transport.im[0],
                        selectedEdge.transport.re[0]
                      )}
                      onChange={(e) =>
                        handleUpdateEdgeU1(selectedEdge.id, parseFloat(e.target.value))
                      }
                      className="w-full h-1.5 bg-slate-800 rounded cursor-pointer"
                    />
                  </div>
                ) : (
                  (() => {
                    const p = extractU2Params(selectedEdge.transport);
                    return (
                      <div className="grid grid-cols-2 gap-1.5">
                        {(
                          [
                            ['α', 'alpha', p.alpha, -Math.PI, Math.PI],
                            ['θ', 'theta', p.theta, 0, Math.PI],
                            ['φ', 'phi', p.phi, -Math.PI, Math.PI],
                            ['λ', 'lambda', p.lambda, -Math.PI, Math.PI],
                          ] as const
                        ).map(([sym, key, val, mn, mx]) => (
                          <div key={key}>
                            <div className="flex justify-between text-[10px] text-slate-400">
                              <span>{sym}</span>
                              <span className="font-mono-num">{val.toFixed(1)}</span>
                            </div>
                            <input
                              type="range"
                              min={mn}
                              max={mx}
                              step={0.05}
                              value={val}
                              onChange={(e) =>
                                handleUpdateEdgeU2(selectedEdge.id, {
                                  [key]: parseFloat(e.target.value),
                                })
                              }
                              className="w-full h-1 bg-slate-800 rounded cursor-pointer"
                            />
                          </div>
                        ))}
                      </div>
                    );
                  })()
                )}
              </div>
            </div>
          )}

          {selectedNode && (
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-3 font-mono-num">
                <span className="text-cyan-300">Node {selectedNode.label ?? selectedNode.id}</span>
                <span className="text-slate-400">
                  Frustration:{' '}
                  {(analysis.nodeFrustrations.get(selectedNode.id) ?? 0).toFixed(3)}
                </span>
              </div>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => {
                    const nodes = network.nodes.map((nd) =>
                      nd.id === selectedNode.id ? { ...nd, isMeta: !nd.isMeta } : nd
                    );
                    onUpdateNetwork({ ...network, nodes });
                  }}
                  className={`px-2 py-0.5 rounded text-[10px] border cursor-pointer ${
                    selectedNode.isMeta
                      ? 'bg-fuchsia-500/20 border-fuchsia-500/60 text-fuchsia-200'
                      : 'bg-slate-900 border-slate-700 text-slate-300'
                  }`}
                >
                  {selectedNode.isMeta ? 'In S_meta' : 'Add to S_meta'}
                </button>
                <button
                  onClick={() => handleDeleteNode(selectedNode.id)}
                  className="flex items-center gap-1 text-[10px] text-rose-400 hover:text-rose-300 cursor-pointer"
                >
                  <Trash2 className="w-3 h-3" /> Delete
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
