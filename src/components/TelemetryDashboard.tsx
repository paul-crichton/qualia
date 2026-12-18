import React, { useState } from 'react';
import {
  BoundaryAnalysis,
  MetacognitionTelemetryPoint,
  SheafSpectralAnalysis,
} from '../engine';

const MANIFOLD_DOT_COLORS = [
  'bg-cyan-400',
  'bg-emerald-400',
  'bg-amber-400',
  'bg-violet-400',
  'bg-rose-400',
  'bg-blue-400',
];

interface TelemetryDashboardProps {
  analysis: SheafSpectralAnalysis;
  boundaries: BoundaryAnalysis;
  tauIso: number;
  telemetry: MetacognitionTelemetryPoint[];
  stalkDim: 1 | 2;
}

export const TelemetryDashboard: React.FC<TelemetryDashboardProps> = ({
  analysis,
  boundaries,
  tauIso,
  telemetry,
  stalkDim,
}) => {
  const [topoTab, setTopoTab] = useState<'manifolds' | 'wilson'>('manifolds');

  const eigenvalues = Array.from(analysis.eigen.eigenvalues);
  const maxEig = Math.max(0.5, ...eigenvalues);
  const lambda0 = analysis.frustrationFloor;
  const lambda1 = eigenvalues.length > 1 ? eigenvalues[1] : 0;
  const isFlat = lambda0 < 1e-6;

  const latest = telemetry.length > 0 ? telemetry[telemetry.length - 1] : null;

  // Strip chart SVG path builder
  const chartW = 320;
  const chartH = 112;
  const padL = 6;
  const padR = 6;
  const padT = 8;
  const padB = 14;
  const innerW = chartW - padL - padR;
  const innerH = chartH - padT - padB;

  const maxEnergy = Math.max(
    1.0,
    ...telemetry.map((p) => p.dirichletEnergy)
  );

  const buildPath = (extractor: (p: MetacognitionTelemetryPoint) => number): string => {
    if (telemetry.length < 2) return '';
    return telemetry
      .map((pt, i) => {
        const x = padL + (i / Math.max(1, telemetry.length - 1)) * innerW;
        const yNorm = Math.max(0, Math.min(1, extractor(pt)));
        const y = padT + (1 - yNorm) * innerH;
        return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  };

  const energyPath = buildPath((p) => p.dirichletEnergy / maxEnergy);
  const ineffPath = buildPath((p) => p.ineffability);
  const agencyPath = buildPath((p) => p.apparentAgency);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-3 h-full bg-[#090c12] divide-y lg:divide-y-0 lg:divide-x divide-slate-800/90 overflow-hidden">
      {/* MODULE 1: Sheaf Laplacian Eigenspectrum */}
      <div className="flex flex-col p-2.5 min-h-0 overflow-hidden">
        <div className="flex items-center justify-between mb-1.5">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-300">
            Sheaf Eigenspectrum L_F
          </span>
          <span
            className={`text-[10px] font-mono-num px-1.5 py-0.5 rounded border ${
              isFlat
                ? 'bg-emerald-500/10 border-emerald-500/40 text-emerald-300'
                : 'bg-rose-500/10 border-rose-500/40 text-rose-300'
            }`}
          >
            λ₀ = {lambda0.toFixed(4)}
          </span>
        </div>

        {/* KPI strip */}
        <div className="grid grid-cols-3 gap-1.5 mb-2 text-[10px] font-mono-num">
          <div className="bg-[#0d1119] border border-slate-800/80 rounded px-1.5 py-1">
            <div className="text-[9px] text-slate-500">Dirichlet E(x)</div>
            <div className="text-cyan-300 font-medium">{analysis.dirichletEnergy.toFixed(3)}</div>
          </div>
          <div className="bg-[#0d1119] border border-slate-800/80 rounded px-1.5 py-1">
            <div className="text-[9px] text-slate-500">Gap λ₁−λ₀</div>
            <div className="text-slate-200 font-medium">
              {Math.max(0, lambda1 - lambda0).toFixed(3)}
            </div>
          </div>
          <div className="bg-[#0d1119] border border-slate-800/80 rounded px-1.5 py-1">
            <div className="text-[9px] text-slate-500">Modes (|V|·d)</div>
            <div className="text-slate-200 font-medium">
              {eigenvalues.length} (d={stalkDim})
            </div>
          </div>
        </div>

        {/* Live Bar Chart */}
        <div className="flex-1 min-h-0 bg-[#06080d] border border-slate-800/80 rounded p-1.5">
          <svg viewBox="0 0 300 112" className="w-full h-full" preserveAspectRatio="none">
            {/* Horizontal reference lines */}
            {[0.25, 0.5, 0.75, 1].map((frac) => (
              <line
                key={frac}
                x1={0}
                y1={100 - frac * 90}
                x2={300}
                y2={100 - frac * 90}
                stroke="#1e293b"
                strokeWidth="0.6"
                strokeDasharray="2 3"
              />
            ))}

            {eigenvalues.map((lam, idx) => {
              const barW = Math.max(2, 292 / Math.max(1, eigenvalues.length) - 1.5);
              const step = 296 / Math.max(1, eigenvalues.length);
              const x = 2 + idx * step;
              const h = Math.max(2, (Math.max(0, lam) / maxEig) * 90);
              const y = 100 - h;
              const isFloor = idx === 0;
              const fill = isFloor
                ? isFlat
                  ? '#34d399'
                  : '#f43f5e'
                : '#22d3ee';
              return (
                <g key={idx}>
                  <rect
                    x={x}
                    y={y}
                    width={barW}
                    height={h}
                    fill={fill}
                    fillOpacity={isFloor ? 0.95 : 0.72}
                    rx={1}
                  >
                    <title>{`λ_${idx} = ${lam.toFixed(5)}`}</title>
                  </rect>
                </g>
              );
            })}

            {/* Frustration floor horizontal marker */}
            {!isFlat && (
              <line
                x1={0}
                y1={100 - (lambda0 / maxEig) * 90}
                x2={300}
                y2={100 - (lambda0 / maxEig) * 90}
                stroke="#f43f5e"
                strokeWidth="1"
                strokeDasharray="3 2"
                opacity={0.75}
              />
            )}

            <text x={4} y={110} className="fill-slate-500 text-[8px] font-mono-num">
              λ₀
            </text>
            <text x={268} y={110} className="fill-slate-500 text-[8px] font-mono-num">
              λ_{Math.max(0, eigenvalues.length - 1)}
            </text>
          </svg>
        </div>
      </div>

      {/* MODULE 2: Holonomy & Topology Readout */}
      <div className="flex flex-col p-2.5 min-h-0 overflow-hidden">
        <div className="flex items-center justify-between mb-1.5">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-300">
            Holonomy & Topology
          </span>
          <div className="flex items-center rounded border border-slate-800 bg-[#06080d] p-0.5 text-[9px] font-mono-num">
            <button
              onClick={() => setTopoTab('manifolds')}
              className={`px-1.5 py-0.5 rounded cursor-pointer ${
                topoTab === 'manifolds'
                  ? 'bg-cyan-500/20 text-cyan-200'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Manifolds ({boundaries.manifoldCount})
            </button>
            <button
              onClick={() => setTopoTab('wilson')}
              className={`px-1.5 py-0.5 rounded cursor-pointer ${
                topoTab === 'wilson'
                  ? 'bg-amber-500/20 text-amber-200'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Wilson ({analysis.forest.cycles.length})
            </button>
          </div>
        </div>

        {/* Topological Invariants Summary */}
        <div className="grid grid-cols-4 gap-1 mb-2 text-[10px] font-mono-num">
          <div className="bg-[#0d1119] border border-slate-800/80 rounded px-1.5 py-1">
            <div className="text-[9px] text-slate-500">β₀ (Manif)</div>
            <div className="text-cyan-300 font-medium">{boundaries.manifoldCount}</div>
          </div>
          <div className="bg-[#0d1119] border border-slate-800/80 rounded px-1.5 py-1">
            <div className="text-[9px] text-slate-500">β₁ (Loops)</div>
            <div className="text-slate-200 font-medium">{analysis.forest.betti1}</div>
          </div>
          <div className="bg-[#0d1119] border border-slate-800/80 rounded px-1.5 py-1 col-span-2">
            <div className="text-[9px] text-slate-500">Total Curvature C</div>
            <div
              className={`font-medium ${
                analysis.forest.totalCurvature > 1e-6 ? 'text-amber-300' : 'text-emerald-300'
              }`}
            >
              {analysis.forest.totalCurvature.toFixed(4)}
            </div>
          </div>
        </div>

        {/* Scrollable Table */}
        <div className="flex-1 min-h-0 overflow-y-auto bg-[#06080d] border border-slate-800/80 rounded">
          {topoTab === 'manifolds' ? (
            <table className="w-full text-[10px] font-mono-num text-left border-collapse">
              <thead className="sticky top-0 bg-[#0d1119] text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-1 px-1.5">S*</th>
                  <th className="py-1 px-1">|V|</th>
                  <th className="py-1 px-1">λ₂</th>
                  <th className="py-1 px-1">Φ</th>
                  <th className="py-1 px-1">λ₂/Φ</th>
                  <th className="py-1 px-1">β₁</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {boundaries.manifolds.map((m, idx) => (
                  <tr key={m.id} className="hover:bg-slate-900/50">
                    <td className="py-1 px-1.5 flex items-center gap-1.5">
                      <span
                        className={`w-2 h-2 rounded-full ${
                          MANIFOLD_DOT_COLORS[idx % MANIFOLD_DOT_COLORS.length]
                        }`}
                      />
                      <span className="text-slate-200">{m.id}</span>
                    </td>
                    <td className="py-1 px-1 text-slate-300">{m.nodeIds.length}</td>
                    <td className="py-1 px-1 text-slate-300">{m.lambda2.toFixed(2)}</td>
                    <td className="py-1 px-1 text-slate-400">{m.conductance.toFixed(3)}</td>
                    <td
                      className={`py-1 px-1 font-medium ${
                        m.isolationRatio > tauIso ? 'text-emerald-300' : 'text-amber-300'
                      }`}
                    >
                      {Number.isFinite(m.isolationRatio) ? m.isolationRatio.toFixed(1) : '∞'}
                    </td>
                    <td className="py-1 px-1 text-slate-400">{m.betti1}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <table className="w-full text-[10px] font-mono-num text-left border-collapse">
              <thead className="sticky top-0 bg-[#0d1119] text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-1 px-1.5">Cycle</th>
                  <th className="py-1 px-1">Len</th>
                  <th className="py-1 px-1">Re Tr(H)</th>
                  <th className="py-1 px-1">Im Tr(H)</th>
                  <th className="py-1 px-1">C_γ</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {analysis.forest.cycles.length === 0 ? (
                  <tr>
                    <td colSpan={5} className="py-4 text-center text-slate-500">
                      No closed loops (β₁ = 0 · Gauge-Flat Tree)
                    </td>
                  </tr>
                ) : (
                  analysis.forest.cycles.map((cyc, idx) => (
                    <tr key={cyc.id} className="hover:bg-slate-900/50">
                      <td className="py-1 px-1.5 text-slate-300">γ_{idx}</td>
                      <td className="py-1 px-1 text-slate-400">{cyc.edgeIds.length}</td>
                      <td className="py-1 px-1 text-cyan-300">{cyc.trace.re.toFixed(3)}</td>
                      <td className="py-1 px-1 text-slate-400">{cyc.trace.im.toFixed(3)}</td>
                      <td
                        className={`py-1 px-1 font-medium ${
                          cyc.curvature > 1e-4 ? 'text-rose-300' : 'text-emerald-300'
                        }`}
                      >
                        {cyc.curvature.toFixed(3)}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          )}
        </div>
      </div>

      {/* MODULE 3: Metacognition & Apparent Agency Strip Chart */}
      <div className="flex flex-col p-2.5 min-h-0 overflow-hidden">
        <div className="flex items-center justify-between mb-1.5">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-300">
            Metacognition & Agency
          </span>
          <span className="text-[9px] font-mono-num text-emerald-400 border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 rounded">
            F_freewill = 0.000
          </span>
        </div>

        {/* Live KPI Row */}
        <div className="grid grid-cols-3 gap-1.5 mb-2 text-[10px] font-mono-num">
          <div className="bg-[#0d1119] border border-slate-800/80 rounded px-1.5 py-1">
            <div className="text-[9px] text-fuchsia-400">ker(μ) Ineff.</div>
            <div className="text-fuchsia-200 font-medium">
              {latest ? `${(latest.ineffability * 100).toFixed(1)}%` : '—'}
            </div>
          </div>
          <div className="bg-[#0d1119] border border-slate-800/80 rounded px-1.5 py-1">
            <div className="text-[9px] text-amber-400">Felt Agency</div>
            <div className="text-amber-200 font-medium">
              {latest ? `${(latest.apparentAgency * 100).toFixed(1)}%` : '—'}
            </div>
          </div>
          <div className="bg-[#0d1119] border border-slate-800/80 rounded px-1.5 py-1">
            <div className="text-[9px] text-cyan-400">Flow E(t)</div>
            <div className="text-cyan-200 font-medium">
              {latest ? latest.dirichletEnergy.toFixed(2) : '—'}
            </div>
          </div>
        </div>

        {/* Real-time Scrolling Strip Chart */}
        <div className="flex-1 min-h-0 bg-[#06080d] border border-slate-800/80 rounded p-1.5">
          <svg
            viewBox={`0 0 ${chartW} ${chartH}`}
            className="w-full h-full"
            preserveAspectRatio="none"
          >
            {/* Grid lines */}
            {[0, 0.5, 1].map((v) => {
              const y = padT + (1 - v) * innerH;
              return (
                <line
                  key={v}
                  x1={padL}
                  y1={y}
                  x2={chartW - padR}
                  y2={y}
                  stroke="#1e293b"
                  strokeWidth="0.6"
                  strokeDasharray="2 3"
                />
              );
            })}

            {/* Ground truth Free-Will Force = 0 baseline */}
            <line
              x1={padL}
              y1={padT + innerH}
              x2={chartW - padR}
              y2={padT + innerH}
              stroke="#34d399"
              strokeWidth="1"
              strokeDasharray="4 3"
              opacity={0.75}
            />

            {/* Deterministic Flow Energy (cyan) */}
            {energyPath && (
              <path
                d={energyPath}
                fill="none"
                stroke="#22d3ee"
                strokeWidth="1.3"
                opacity={0.75}
              />
            )}

            {/* Apparent Agency Residual (amber) */}
            {agencyPath && (
              <path
                d={agencyPath}
                fill="none"
                stroke="#fbbf24"
                strokeWidth="1.5"
                opacity={0.9}
              />
            )}

            {/* Ineffability ker(mu) Ratio (fuchsia) */}
            {ineffPath && (
              <path
                d={ineffPath}
                fill="none"
                stroke="#e879f9"
                strokeWidth="1.8"
                opacity={0.95}
              />
            )}

            {/* Legend text at bottom */}
            <text x={6} y={chartH - 3} className="fill-fuchsia-400 text-[8px] font-mono-num">
              ■ ker(μ)
            </text>
            <text x={62} y={chartH - 3} className="fill-amber-400 text-[8px] font-mono-num">
              ■ Agency
            </text>
            <text x={122} y={chartH - 3} className="fill-cyan-400 text-[8px] font-mono-num">
              ■ Energy
            </text>
            <text x={182} y={chartH - 3} className="fill-emerald-400 text-[8px] font-mono-num">
              --- F_ext=0
            </text>
          </svg>
        </div>
      </div>
    </div>
  );
};
