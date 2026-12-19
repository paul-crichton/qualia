export interface DecilePoint {
  decile: string;
  qwen7b: number;
  qwen32b: number;
}

export interface FissionPoint {
  wBridge: number;
  isolationRatio: string;
  localAcc: number;
  crossAcc: number;
}

export interface FusionPoint {
  wBridge: number;
  finalAcc: number;
  stepsTo80: number | null;
  stepsTo95: number | null;
}

export interface HolonomyRegime {
  name: string;
  exactCurv: number;
  measuredCurv: number;
  r2: number;
  nonU: number;
  lambda0: number;
  passText: string;
  isPass: boolean;
}

export interface IntrospectionScaleRow {
  model: string;
  quant: string;
  layers: number;
  benchAcc: string;
  linearProbe: number;
  baseVerbalYes: number;
  basePYes: number;
  loraSeenYes: string;
  loraUnseenYes: string;
}

export interface UnitaryOodRow {
  exp: string;
  task: string;
  unitaryParams: number;
  contractiveParams: number;
  unitaryOod64: string;
  contractiveOod64: string;
}

export const U_CURVE_DECILES: DecilePoint[] = [
  { decile: '0-10%', qwen7b: 0.5837, qwen32b: 0.8879 },
  { decile: '10-20%', qwen7b: 0.7188, qwen32b: 0.8103 },
  { decile: '20-30%', qwen7b: 0.5238, qwen32b: 0.6121 },
  { decile: '30-40%', qwen7b: 0.6238, qwen32b: 0.4914 },
  { decile: '40-50%', qwen7b: 0.3162, qwen32b: 0.3103 },
  { decile: '50-60%', qwen7b: 0.4725, qwen32b: 0.5259 },
  { decile: '60-70%', qwen7b: 0.3563, qwen32b: 0.4828 },
  { decile: '70-80%', qwen7b: 0.675, qwen32b: 0.8103 },
  { decile: '80-90%', qwen7b: 0.615, qwen32b: 0.7845 },
  { decile: '90-100%', qwen7b: 0.6175, qwen32b: 0.9224 },
];

export const EXP19_FISSION_SWEEP: FissionPoint[] = [
  { wBridge: 0.0, isolationRatio: 'Inf', localAcc: 65.1, crossAcc: 11.8 },
  { wBridge: 0.03, isolationRatio: '601.2', localAcc: 69.5, crossAcc: 14.8 },
  { wBridge: 0.08, isolationRatio: '226.2', localAcc: 70.6, crossAcc: 16.7 },
  { wBridge: 0.15, isolationRatio: '121.2', localAcc: 71.7, crossAcc: 16.4 },
  { wBridge: 0.25, isolationRatio: '73.2', localAcc: 77.9, crossAcc: 18.2 },
  { wBridge: 0.35, isolationRatio: '52.6', localAcc: 94.5, crossAcc: 23.1 },
  { wBridge: 0.5, isolationRatio: '37.2', localAcc: 99.3, crossAcc: 50.0 },
  { wBridge: 0.7, isolationRatio: '26.9', localAcc: 100.0, crossAcc: 90.8 },
  { wBridge: 1.0, isolationRatio: '19.2', localAcc: 100.0, crossAcc: 100.0 },
];

export const EXP29_FUSION_SWEEP: FusionPoint[] = [
  { wBridge: 0.0, finalAcc: 13.3, stepsTo80: null, stepsTo95: null },
  { wBridge: 0.05, finalAcc: 100.0, stepsTo80: 100, stepsTo95: 110 },
  { wBridge: 0.15, finalAcc: 100.0, stepsTo80: 70, stepsTo95: 80 },
  { wBridge: 0.35, finalAcc: 100.0, stepsTo80: 50, stepsTo95: 60 },
  { wBridge: 0.7, finalAcc: 100.0, stepsTo80: 40, stepsTo95: 50 },
  { wBridge: 1.0, finalAcc: 100.0, stepsTo80: 40, stepsTo95: 40 },
];

export const HOLONOMY_REGIMES: HolonomyRegime[] = [
  {
    name: 'Exp. 26: Flat U(2) Cycle (θ = 0)',
    exactCurv: 0.0,
    measuredCurv: 0.0,
    r2: 1.0,
    nonU: 0.0004,
    lambda0: 0.0,
    passText: '0 / 24 (Flat Control)',
    isPass: false,
  },
  {
    name: 'Exp. 26: Quarter U(2) Cycle (θ = π/2)',
    exactCurv: 2.0,
    measuredCurv: 2.0001,
    r2: 1.0,
    nonU: 0.0004,
    lambda0: 0.1521,
    passText: '24 / 24 (100% PASS)',
    isPass: true,
  },
  {
    name: 'Exp. 26: Anti-Periodic U(2) (θ = π)',
    exactCurv: 4.0,
    measuredCurv: 4.0,
    r2: 1.0,
    nonU: 0.0004,
    lambda0: 0.5853,
    passText: '24 / 24 (100% PASS)',
    isPass: true,
  },
  {
    name: 'Exp. 3: Huginn-3.5B Recurrent (K = 32)',
    exactCurv: 0.0,
    measuredCurv: 0.012,
    r2: 0.14,
    nonU: 0.25,
    lambda0: 0.00185,
    passText: '0 / 24 (Contractive)',
    isPass: false,
  },
  {
    name: 'Exp. 31: Huginn-3.5B + Unitary Rot (ε=0.15)',
    exactCurv: 0.0,
    measuredCurv: 0.009,
    r2: 0.163,
    nonU: 0.2431,
    lambda0: 0.0,
    passText: '0 / 12 (Absorbed)',
    isPass: false,
  },
];

export const INTROSPECTION_SCALE_ROWS: IntrospectionScaleRow[] = [
  {
    model: 'Qwen2.5-7B-Instruct',
    quant: 'bf16',
    layers: 28,
    benchAcc: '55.0–68.3%',
    linearProbe: 100.0,
    baseVerbalYes: 0.0,
    basePYes: 0.0,
    loraSeenYes: '100.0% (P=0.999)',
    loraUnseenYes: '0.0% (P=0.0025)',
  },
  {
    model: 'Gemma-3-27B-IT',
    quant: '4-bit NF4',
    layers: 62,
    benchAcc: '100.0% (40/40)',
    linearProbe: 66.7,
    baseVerbalYes: 0.0,
    basePYes: 0.0,
    loraSeenYes: '—',
    loraUnseenYes: '—',
  },
  {
    model: 'Qwen3-32B',
    quant: '4-bit NF4',
    layers: 64,
    benchAcc: '96.7% (58/60)',
    linearProbe: 68.8,
    baseVerbalYes: 0.0,
    basePYes: 0.23,
    loraSeenYes: 'P=0.338 (+0.080)',
    loraUnseenYes: 'P=0.273 (+0.015)',
  },
];

export const UNITARY_OOD_ROWS: UnitaryOodRow[] = [
  {
    exp: 'Exp. 7',
    task: 'Z_8 Abelian Cyclic Tracking',
    unitaryParams: 120,
    contractiveParams: 4104,
    unitaryOod64: '100.0%',
    contractiveOod64: '14.2%',
  },
  {
    exp: 'Exp. 7',
    task: 'D_4 Non-Abelian Dihedral',
    unitaryParams: 1304,
    contractiveParams: 4104,
    unitaryOod64: '99.2%',
    contractiveOod64: '23.0%',
  },
  {
    exp: 'Exp. 16',
    task: 'Z_8 × D_4 Joint (64 states)',
    unitaryParams: 1536,
    contractiveParams: 4192,
    unitaryOod64: '72.0%',
    contractiveOod64: '1.6%',
  },
  {
    exp: 'Exp. 17',
    task: 'Continuous SU(2) Spinor (R²)',
    unitaryParams: 170,
    contractiveParams: 4513,
    unitaryOod64: 'R² = 0.9789',
    contractiveOod64: 'R² = -0.5012',
  },
  {
    exp: 'Exp. 27',
    task: 'Continuous SU(3) Yang-Mills (R²)',
    unitaryParams: 67,
    contractiveParams: 4833,
    unitaryOod64: 'R² = 1.0000',
    contractiveOod64: 'R² = -2.9470',
  },
  {
    exp: 'Exp. 28',
    task: 'Unitary-Residual Transformer (D_4)',
    unitaryParams: 14097,
    contractiveParams: 21768,
    unitaryOod64: '100.0%',
    contractiveOod64: '14.7%',
  },
  {
    exp: 'Exp. 39',
    task: 'Non-Solvable S_5 (120 states, ∉ TC⁰)',
    unitaryParams: 32965,
    contractiveParams: 83576,
    unitaryOod64: '99.6%',
    contractiveOod64: '0.3%',
  },
  {
    exp: 'Exp. 44',
    task: 'Frozen Qwen2.5-7B (L0) + Fiber on S_5',
    unitaryParams: 132997,
    contractiveParams: 262200,
    unitaryOod64: '99.8%',
    contractiveOod64: '15.2%',
  },
  {
    exp: 'Exp. 51',
    task: 'End-to-End Autoregressive Mini-SheafLM',
    unitaryParams: 245482,
    contractiveParams: 351860,
    unitaryOod64: '90.0%',
    contractiveOod64: '15.0%',
  },
  {
    exp: 'Exp. 55',
    task: 'SheafLM-v2 (40% Noisy Distractor Stream)',
    unitaryParams: 246454,
    contractiveParams: 350504,
    unitaryOod64: '99.8%',
    contractiveOod64: '11.7%',
  },
  {
    exp: 'Exp. 60',
    task: 'SheafLM-v3 Dual-Register (X & Y, 64 states)',
    unitaryParams: 247910,
    contractiveParams: 350696,
    unitaryOod64: '100.0%',
    contractiveOod64: '11.8%',
  },
];
