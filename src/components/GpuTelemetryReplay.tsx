import { useMemo, useState } from 'react';
import { PresetId } from '../engine';
import {
  EXP19_FISSION_SWEEP,
  EXP29_FUSION_SWEEP,
  HOLONOMY_REGIMES,
  INTROSPECTION_SCALE_ROWS,
  UNITARY_OOD_ROWS,
  U_CURVE_DECILES,
} from '../data/gpuReplayData';

interface GpuTelemetryReplayProps {
  onLaunchPresetIn3D: (presetId: PresetId, bridgeWeight?: number) => void;
}

export function GpuTelemetryReplay({ onLaunchPresetIn3D }: GpuTelemetryReplayProps) {
  const [selectedDecileIdx, setSelectedDecileIdx] = useState<number>(1);
  const [fissionIdx, setFissionIdx] = useState<number>(6); // w_b = 0.50 phase transition

  const decPoint = U_CURVE_DECILES[selectedDecileIdx];
  const fisPoint = EXP19_FISSION_SWEEP[fissionIdx];

  const nearestFusion = useMemo(() => {
    let best = EXP29_FUSION_SWEEP[0];
    let bestDiff = Math.abs(best.wBridge - fisPoint.wBridge);
    for (const p of EXP29_FUSION_SWEEP) {
      const d = Math.abs(p.wBridge - fisPoint.wBridge);
      if (d < bestDiff) {
        best = p;
        bestDiff = d;
      }
    }
    return best;
  }, [fisPoint.wBridge]);

  // SVG coordinates for the 10-decile U-curve chart
  const W = 440;
  const H = 150;
  const padL = 34;
  const padR = 14;
  const padT = 14;
  const padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const xFor = (i: number) => padL + (i / (U_CURVE_DECILES.length - 1)) * plotW;
  const yFor = (v: number) => padT + (1 - (v - 0.2) / 0.8) * plotH;

  const path7b = U_CURVE_DECILES.map((d, i) => `${i === 0 ? 'M' : 'L'} ${xFor(i).toFixed(1)} ${yFor(d.qwen7b).toFixed(1)}`).join(' ');
  const path32b = U_CURVE_DECILES.map((d, i) => `${i === 0 ? 'M' : 'L'} ${xFor(i).toFixed(1)} ${yFor(d.qwen32b).toFixed(1)}`).join(' ');

  return (
    <div className="w-full h-full overflow-y-auto bg-[#080a0f] text-slate-100 p-4 font-mono">
      <div className="max-w-7xl mx-auto space-y-4">
        {/* Header Summary Strip */}
        <div className="border border-slate-800 bg-[#0d1118] px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="text-xs tracking-widest text-cyan-400 uppercase">
              RTX 4090 Empirical Telemetry Replay · Experiments 1–38
            </div>
            <div className="text-[11px] text-slate-400 mt-0.5">
              Verified GPU results across Unitary Gauge Nets, Huginn-3.5B, Qwen2.5-7B, Gemma-3-27B &amp; Qwen3-32B
            </div>
          </div>
          <div className="flex items-center gap-2 text-[11px]">
            <button
              onClick={() => onLaunchPresetIn3D('frustrated-cortical')}
              className="px-2.5 py-1 border border-cyan-500/50 bg-cyan-950/40 text-cyan-300 hover:bg-cyan-900/50 cursor-pointer"
            >
              Load Frustrated Loop in 3D
            </button>
            <button
              onClick={() => onLaunchPresetIn3D('split-brain', fisPoint.wBridge)}
              className="px-2.5 py-1 border border-emerald-500/50 bg-emerald-950/40 text-emerald-300 hover:bg-emerald-900/50 cursor-pointer"
            >
              Load Split-Brain (w={fisPoint.wBridge.toFixed(2)}) in 3D
            </button>
          </div>
        </div>

        {/* Row 1: U-Shaped Token Tension Scrubber + Split-Brain Fission/Fusion Scrubber */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {/* Card 1: U-Shaped Token Tension Trajectory (Exp 34 & 36) */}
          <div className="border border-slate-800 bg-[#0d1118] p-3.5 flex flex-col justify-between">
            <div className="flex items-center justify-between border-b border-slate-800 pb-2 mb-2.5">
              <div>
                <div className="text-xs font-semibold text-slate-100">
                  U-Shaped Token Tension Trajectory (Exp. 34 &amp; 36)
                </div>
                <div className="text-[10px] text-slate-400">
                  Per-decile resDir AUROC: Qwen2.5-7B (solid cyan) vs Qwen3-32B 4-bit (dashed emerald)
                </div>
              </div>
              <div className="text-right text-[11px]">
                <div className="text-cyan-300">7B: {decPoint.qwen7b.toFixed(4)}</div>
                <div className="text-emerald-300">32B: {decPoint.qwen32b.toFixed(4)}</div>
              </div>
            </div>

            <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-40 select-none">
              {/* 0.50 reference line */}
              <line
                x1={padL}
                y1={yFor(0.5)}
                x2={W - padR}
                y2={yFor(0.5)}
                stroke="#475569"
                strokeDasharray="3 3"
                strokeWidth="1"
              />
              <text x={4} y={yFor(0.5) + 3} fill="#64748b" fontSize="9">
                0.50
              </text>
              <text x={4} y={yFor(0.9) + 3} fill="#64748b" fontSize="9">
                0.90
              </text>
              <text x={4} y={yFor(0.3) + 3} fill="#64748b" fontSize="9">
                0.30
              </text>

              {/* Selected decile vertical highlight */}
              <line
                x1={xFor(selectedDecileIdx)}
                y1={padT}
                x2={xFor(selectedDecileIdx)}
                y2={H - padB}
                stroke="#f59e0b"
                strokeWidth="1.2"
                strokeDasharray="2 2"
              />

              {/* Curves */}
              <path d={path7b} fill="none" stroke="#38bdf8" strokeWidth="2.2" />
              <path d={path32b} fill="none" stroke="#34d399" strokeWidth="2.2" strokeDasharray="5 3" />

              {/* Points */}
              {U_CURVE_DECILES.map((d, i) => (
                <g key={d.decile} className="cursor-pointer" onClick={() => setSelectedDecileIdx(i)}>
                  <circle
                    cx={xFor(i)}
                    cy={yFor(d.qwen7b)}
                    r={i === selectedDecileIdx ? 4.5 : 3}
                    fill={i === selectedDecileIdx ? '#f59e0b' : '#38bdf8'}
                  />
                  <circle
                    cx={xFor(i)}
                    cy={yFor(d.qwen32b)}
                    r={i === selectedDecileIdx ? 4.5 : 3}
                    fill={i === selectedDecileIdx ? '#f59e0b' : '#34d399'}
                  />
                  <text
                    x={xFor(i)}
                    y={H - 6}
                    textAnchor="middle"
                    fill={i === selectedDecileIdx ? '#fbbf24' : '#94a3b8'}
                    fontSize="8.5"
                  >
                    {(i + 1) * 10}%
                  </text>
                </g>
              ))}
            </svg>

            <div className="mt-2 pt-2 border-t border-slate-800 flex items-center gap-3">
              <span className="text-[10px] text-slate-400 uppercase whitespace-nowrap">
                Scrub Decile ({decPoint.decile}):
              </span>
              <input
                type="range"
                min={0}
                max={9}
                step={1}
                value={selectedDecileIdx}
                onChange={(e) => setSelectedDecileIdx(Number(e.target.value))}
                className="flex-1 accent-cyan-400"
              />
              <span className="text-[10px] text-amber-300 whitespace-nowrap">
                {selectedDecileIdx <= 1
                  ? 'SETUP PEAK'
                  : selectedDecileIdx >= 4 && selectedDecileIdx <= 6
                  ? 'MID-CHAIN DIP'
                  : selectedDecileIdx >= 7
                  ? 'COMMIT PEAK'
                  : 'TRANSITION'}
              </span>
            </div>
          </div>

          {/* Card 2: Interactive Split-Brain Fission (Exp. 19) & Fusion (Exp. 29) Scrubber */}
          <div className="border border-slate-800 bg-[#0d1118] p-3.5 flex flex-col justify-between">
            <div className="flex items-center justify-between border-b border-slate-800 pb-2 mb-2.5">
              <div>
                <div className="text-xs font-semibold text-slate-100">
                  Split-Brain Fission (Exp. 19) &amp; Fusion M₁#M₂ (Exp. 29)
                </div>
                <div className="text-[10px] text-slate-400">
                  Sweep corpus-callosum weight w_bridge across the spectral isolation phase transition
                </div>
              </div>
              <div className="text-right text-[11px] text-emerald-300">
                w_bridge = {fisPoint.wBridge.toFixed(2)}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 my-1">
              <div className="border border-slate-800 bg-[#080a0f] p-2.5">
                <div className="text-[10px] text-slate-400 uppercase">Exp. 19 Cross-Hemi Binding</div>
                <div className="text-xl font-bold text-cyan-300 mt-1">{fisPoint.crossAcc.toFixed(1)}%</div>
                <div className="w-full h-1.5 bg-slate-800 mt-2">
                  <div className="h-full bg-cyan-400" style={{ width: `${fisPoint.crossAcc}%` }} />
                </div>
                <div className="text-[10px] text-slate-400 mt-1.5">
                  Local Hemi Acc: <span className="text-slate-200">{fisPoint.localAcc.toFixed(1)}%</span> · λ₂/Φ:{' '}
                  <span className="text-amber-300">{fisPoint.isolationRatio}</span>
                </div>
              </div>

              <div className="border border-slate-800 bg-[#080a0f] p-2.5">
                <div className="text-[10px] text-slate-400 uppercase">Exp. 29 Fusion M₁#M₂ (w≈{nearestFusion.wBridge.toFixed(2)})</div>
                <div className="text-xl font-bold text-emerald-300 mt-1">
                  {nearestFusion.stepsTo95 !== null ? `${nearestFusion.stepsTo95} steps` : 'SEVERED'}
                </div>
                <div className="w-full h-1.5 bg-slate-800 mt-2">
                  <div
                    className="h-full bg-emerald-400"
                    style={{
                      width:
                        nearestFusion.stepsTo95 !== null
                          ? `${Math.max(15, 100 - (nearestFusion.stepsTo95 - 40))}%`
                          : '8%',
                    }}
                  />
                </div>
                <div className="text-[10px] text-slate-400 mt-1.5">
                  Final Fused Acc: <span className="text-slate-200">{nearestFusion.finalAcc.toFixed(1)}%</span> (to 95%)
                </div>
              </div>
            </div>

            <div className="mt-2 pt-2 border-t border-slate-800 flex items-center gap-3">
              <span className="text-[10px] text-slate-400 uppercase whitespace-nowrap">Corpus Callosum w_b:</span>
              <input
                type="range"
                min={0}
                max={EXP19_FISSION_SWEEP.length - 1}
                step={1}
                value={fissionIdx}
                onChange={(e) => setFissionIdx(Number(e.target.value))}
                className="flex-1 accent-emerald-400"
              />
              <span className="text-[10px] text-cyan-300 whitespace-nowrap">
                {fisPoint.wBridge === 0
                  ? 'β₀ = 2 (SPLIT)'
                  : fisPoint.wBridge <= 0.5
                  ? 'PHASE TRANSITION'
                  : 'β₀ = 1 (UNIFIED)'}
              </span>
            </div>
          </div>
        </div>

        {/* Row 2: Constructive Holonomy vs Huginn Contraction + Unitary 8x OOD Leaderboard */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="border border-slate-800 bg-[#0d1118] p-3.5">
            <div className="text-xs font-semibold text-slate-100 border-b border-slate-800 pb-2 mb-2.5">
              Constructive 3-Gate Holonomy (Exp. 26) vs. Huginn-3.5B Contraction (Exp. 3 &amp; 31)
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-[11px] text-left border-collapse">
                <thead>
                  <tr className="text-slate-400 border-b border-slate-800">
                    <th className="py-1 pr-2">Regime</th>
                    <th className="py-1 px-1.5 text-right">R²</th>
                    <th className="py-1 px-1.5 text-right">NonU</th>
                    <th className="py-1 px-1.5 text-right">λ₀</th>
                    <th className="py-1 pl-2 text-right">3-Gate</th>
                  </tr>
                </thead>
                <tbody>
                  {HOLONOMY_REGIMES.map((r) => (
                    <tr key={r.name} className="border-b border-slate-900">
                      <td className="py-1.5 pr-2 text-slate-200">{r.name}</td>
                      <td className="py-1.5 px-1.5 text-right text-slate-300">{r.r2.toFixed(3)}</td>
                      <td className="py-1.5 px-1.5 text-right text-slate-300">{r.nonU.toFixed(4)}</td>
                      <td className="py-1.5 px-1.5 text-right text-cyan-300">{r.lambda0.toFixed(4)}</td>
                      <td
                        className={`py-1.5 pl-2 text-right font-semibold ${
                          r.isPass ? 'text-emerald-400' : 'text-rose-400'
                        }`}
                      >
                        {r.passText}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="border border-slate-800 bg-[#0d1118] p-3.5">
            <div className="text-xs font-semibold text-slate-100 border-b border-slate-800 pb-2 mb-2.5">
              Unitary Parallel Transport vs. Contractive 8× OOD Leaderboard (N = 64)
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-[11px] text-left border-collapse">
                <thead>
                  <tr className="text-slate-400 border-b border-slate-800">
                    <th className="py-1 pr-2">Task</th>
                    <th className="py-1 px-1.5 text-right">Params (U / C)</th>
                    <th className="py-1 px-1.5 text-right">Contractive</th>
                    <th className="py-1 pl-2 text-right">Unitary</th>
                  </tr>
                </thead>
                <tbody>
                  {UNITARY_OOD_ROWS.map((r) => (
                    <tr key={`${r.exp}-${r.task}`} className="border-b border-slate-900">
                      <td className="py-1.5 pr-2 text-slate-200">
                        <span className="text-slate-500 mr-1.5">{r.exp}</span>
                        {r.task}
                      </td>
                      <td className="py-1.5 px-1.5 text-right text-slate-400">
                        {r.unitaryParams.toLocaleString()} / {r.contractiveParams.toLocaleString()}
                      </td>
                      <td className="py-1.5 px-1.5 text-right text-rose-400">{r.contractiveOod64}</td>
                      <td className="py-1.5 pl-2 text-right font-semibold text-emerald-400">{r.unitaryOod64}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Row 3: Cross-Scale & Cross-Family Metacognitive Kernel ker(mu_verbal) */}
        <div className="border border-slate-800 bg-[#0d1118] p-3.5">
          <div className="text-xs font-semibold text-slate-100 border-b border-slate-800 pb-2 mb-2.5">
            Cross-Scale &amp; Cross-Family Metacognitive Kernel ker(μ_verbal): 7B → 27B → 32B (Exp. 22, 32, 37, 38)
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-[11px] text-left border-collapse">
              <thead>
                <tr className="text-slate-400 border-b border-slate-800">
                  <th className="py-1 pr-2">Model</th>
                  <th className="py-1 px-2">Quant / Layers</th>
                  <th className="py-1 px-2 text-right">Bench Acc</th>
                  <th className="py-1 px-2 text-right">Linear Probe (k=16)</th>
                  <th className="py-1 px-2 text-right">Base Verbal YES</th>
                  <th className="py-1 px-2 text-right">LoRA Seen Concepts</th>
                  <th className="py-1 pl-2 text-right">LoRA Unseen Concepts</th>
                </tr>
              </thead>
              <tbody>
                {INTROSPECTION_SCALE_ROWS.map((r) => (
                  <tr key={r.model} className="border-b border-slate-900">
                    <td className="py-1.5 pr-2 font-semibold text-slate-100">{r.model}</td>
                    <td className="py-1.5 px-2 text-slate-400">
                      {r.quant} · {r.layers}L
                    </td>
                    <td className="py-1.5 px-2 text-right text-slate-200">{r.benchAcc}</td>
                    <td className="py-1.5 px-2 text-right text-cyan-300">{r.linearProbe.toFixed(1)}%</td>
                    <td className="py-1.5 px-2 text-right text-rose-400">
                      {r.baseVerbalYes.toFixed(1)}% (P={r.basePYes.toFixed(3)})
                    </td>
                    <td className="py-1.5 px-2 text-right text-emerald-400">{r.loraSeenYes}</td>
                    <td className="py-1.5 pl-2 text-right text-amber-300">{r.loraUnseenYes}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
