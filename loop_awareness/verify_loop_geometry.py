"""
CPU Numerical Verification of Directed-Awareness Loop Geometry (Propositions 1-3 + PCI).

Verifies:
  1. Proposition 1: Contractive loop (c=0.8) temporal blindness vs Multi-Frequency
     Torus Clock T^4 under readout noise sigma=0.02 across T=400 ticks.
  2. Proposition 2: (gamma, kappa) dynamical phase regimes (Distractor-Thrashing vs
     Obsessive Stall vs Adaptive Directed Awareness) on a 3-stream environment.
  3. Proposition 3: Emergent bistable switching on the Fisher-Rao sphere S^1_+ when
     two equal streams compete under habituation kappa > 0.
  4. Anesthesia PCI Analogue: Lempel-Ziv Perturbational Complexity (LZ76) of a
     brief impulse response across Awake (multi-frequency quasi-periodic + coupled),
     Contractive (local die-out), and Propofol-Locked (rigid 1D phase-locked) regimes.
"""
import math
import numpy as np

rng = np.random.default_rng(2026)


def lz76_complexity(binary_seq: str) -> float:
    """Normalized Lempel-Ziv 1976 complexity (standard PCI 'zip' estimator)."""
    n = len(binary_seq)
    if n <= 1:
        return 0.0
    i, k, l = 0, 1, 1
    c = 1
    k_max = 1
    while True:
        if binary_seq[i + k - 1] == binary_seq[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            if k > k_max:
                k_max = k
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i, k, k_max = 0, 1, 1
            else:
                k = 1
    return float(c * math.log2(n) / n)


def test_prop1_clock_vs_contractive():
    T = 400
    sigma = 0.02
    c = 0.8
    h = np.array([1.0, 0.0, 0.0, 0.0])
    snr_contractive = []
    for _ in range(T):
        snr_contractive.append(np.linalg.norm((c - 1.0) * h) / sigma)
        h = c * h

    omegas = np.array([0.23, 0.23 / math.sqrt(2), 0.23 / math.sqrt(5), 0.23 / math.sqrt(13)])
    theta = np.zeros(4)
    states = []
    for _ in range(T):
        states.append(np.concatenate([np.cos(theta), np.sin(theta)]))
        theta = (theta + omegas) % (2 * math.pi)
    states = np.array(states)
    noisy = states + rng.normal(0, sigma, size=states.shape)
    pred_t = np.linalg.norm(noisy[:, None, :] - states[None, :, :], axis=-1).argmin(axis=1)

    c_states = np.array([[c ** t, 0, 0, 0] for t in range(T)])
    c_noisy = c_states + rng.normal(0, sigma, size=c_states.shape)
    c_pred = np.linalg.norm(c_noisy[:, None, :] - c_states[None, :, :], axis=-1).argmin(axis=1)

    print("=== PROPOSITION 1: Clock Torus T^4 vs Contractive Loop (T=400, sigma=0.02) ===")
    print(f"  Contractive (c=0.8): exact_t={np.mean(c_pred==np.arange(T)):.4f}, MAE={np.mean(np.abs(c_pred-np.arange(T))):.2f} ticks (SNR<1 at t={int(np.argmax(np.array(snr_contractive)<1))})")
    print(f"  Torus Clock (T^4)  : exact_t={np.mean(pred_t==np.arange(T)):.4f}, MAE={np.mean(np.abs(pred_t-np.arange(T))):.4f} ticks (norm={np.linalg.norm(states[-1]):.4f})")


def sim_attention(gamma: float, kappa: float, eta: float = 4.0, lam_d: float = 0.90, T: int = 120):
    p = np.array([0.5, 0.3, 0.2], dtype=np.float64)
    dwell = np.zeros(3, dtype=np.float64)
    total_prog = 0.0
    fr_steps = []
    for t in range(T):
        u = np.array([1.0, 0.75, 1.4 if (t % 15 == 5) else 0.0])
        prog = np.array([0.0, p[1], 0.0])
        total_prog += p[1]
        dwell = lam_d * dwell + p * (1.0 - prog)
        log_p = gamma * np.log(p + 1e-12) + eta * (u - kappa * dwell)
        log_p -= log_p.max()
        p_new = np.exp(log_p)
        p_new /= p_new.sum()
        fr_steps.append(2.0 * math.acos(float(np.clip(np.sum(np.sqrt(p * p_new)), -1.0, 1.0))))
        p = p_new
    return total_prog / T, float(np.mean(fr_steps))


def test_prop2_phase_regimes():
    print("\n=== PROPOSITION 2: Three Dynamical Regimes in (gamma, kappa) Space ===")
    for name, g, k in [
        ("Distractor-Thrashing (gamma=0.0, kappa=0.0)", 0.0, 0.0),
        ("Obsessive Stall      (gamma=0.8, kappa=0.0)", 0.8, 0.0),
        ("Adaptive Loop        (gamma=0.75, kappa=0.25)", 0.75, 0.25),
    ]:
        score, mean_fr = sim_attention(g, k)
        print(f"  {name:46s} -> target_harvest={score:.4f} | mean_FR_step={mean_fr:.4f} rad")


def test_prop3_bistable_cycle():
    print("\n=== PROPOSITION 3: Bistable Limit Cycle on S^1_+ (Above Hopf Threshold) ===")
    p = np.array([0.75, 0.25], dtype=np.float64)
    dwell = np.zeros(2, dtype=np.float64)
    gamma, kappa, eta, lam_d = 0.85, 0.65, 5.0, 0.85
    p0_hist = []
    for _ in range(120):
        p0_hist.append(p[0])
        dwell = lam_d * dwell + p
        log_p = gamma * np.log(p + 1e-12) + eta * (np.array([1.0, 1.0]) - kappa * dwell)
        log_p -= log_p.max()
        p = np.exp(log_p)
        p /= p.sum()
    tail = np.array(p0_hist[30:])
    switches = int(np.sum((tail[:-1] > 0.5) != (tail[1:] > 0.5)))
    print(f"  2 equal streams (gamma=0.85, kappa=0.65, eta=5.0): min={tail.min():.3f}, max={tail.max():.3f}, switches_in_90_ticks={switches}")


def test_prop4_anesthesia_pci():
    print("\n=== PROPOSITION 4: Perturbational Complexity (LZ76 PCI) Across Loop Regimes ===")
    T = 160
    N = 8  # 8 coupled nodes
    # Brief impulse at node 0 at t=5
    def run_regime(mode: str) -> float:
        x = np.zeros((T, N))
        if mode == "awake":
            # Skew-symmetric multi-frequency orthogonal coupling + mild nonlinearity
            A = rng.standard_normal((N, N))
            W = 0.35 * (A - A.T) / math.sqrt(N)
            # Orthogonal matrix exp(W)
            evals, evecs = np.linalg.eig(W)
            U = np.real(evecs @ np.diag(np.exp(evals)) @ np.linalg.inv(evecs))
            state = np.zeros(N)
            for t in range(T):
                if t == 5:
                    state[0] += 1.0
                state = np.tanh(U @ state + 0.15 * np.sin(np.arange(1, N + 1) * 0.17 * t) * (np.linalg.norm(state) > 0.05))
                x[t] = state
        elif mode == "contractive_dieout":
            state = np.zeros(N)
            for t in range(T):
                if t == 5:
                    state[0] += 1.0
                state = 0.65 * state  # contractive decay, feedback severed
                x[t] = state
        elif mode == "propofol_locked":
            # All 8 nodes locked to a single rigid 1D oscillation after impulse
            state = np.zeros(N)
            amp = 0.0
            for t in range(T):
                if t == 5:
                    amp = 1.0
                state = np.full(N, amp * math.sin(0.5 * t))
                x[t] = state
        # Binarize significant response above threshold 0.15 -> compute LZ76 PCI
        bits = "".join("1" if abs(v) > 0.15 else "0" for v in x[5:].ravel())
        return lz76_complexity(bits)

    for mode in ("awake", "contractive_dieout", "propofol_locked"):
        pci = run_regime(mode)
        print(f"  {mode:20s}: LZ76 PCI = {pci:.4f}")


def test_prop5_simulated_annealing_recalibration():
    """
    Proposition 5 (Pure dynamical test, no subjective claims):
    Initialize a 3-stream loop in Obsessive Stall (gamma=0.85, kappa=0.05, eta=4.0)
    with an over-weighted non-progressing trap (u0=1.2, prog0=0) vs a progressing
    stream (u1=0.75, prog1=p1) and slow prior plasticity updating u_m toward observed
    progress whenever p_m > 0.25. Compare unannealed control vs temporary annealing
    window t in [40, 75] (eta=1.2, gamma=0.30), then restore exact original params.
    """
    print("\n=== PROPOSITION 5: Trapped-Attractor Simulated Annealing & Baseline Recalibration ===")

    def run_anneal(do_anneal: bool):
        T = 160
        p = np.array([0.85, 0.10, 0.05], dtype=np.float64)
        u = np.array([1.20, 0.75, 0.20], dtype=np.float64)  # over-weighted trap prior on stream 0
        dwell = np.zeros(3, dtype=np.float64)
        lam_d = 0.90
        ent_window, post_harvest = [], []
        for t in range(T):
            in_window = do_anneal and (40 <= t < 75)
            gamma = 0.30 if in_window else 0.85
            eta = 1.20 if in_window else 4.00
            kappa = 0.05
            # Rigid baseline has very low prior plasticity; annealing reopens plasticity window
            lr_u = 0.08 if in_window else 0.002
            # Observed progress: only stream 1 yields real progress
            prog = np.array([0.0, p[1], 0.0])
            # Slow prior plasticity on attended streams (p_m > 0.25)
            for m in range(3):
                if p[m] > 0.25:
                    target_u = 1.1 if m == 1 else 0.2
                    u[m] = (1.0 - lr_u) * u[m] + lr_u * target_u
            dwell = lam_d * dwell + p * (1.0 - prog)
            log_p = gamma * np.log(p + 1e-12) + eta * (u - kappa * dwell)
            log_p -= log_p.max()
            p = np.exp(log_p)
            p /= p.sum()
            H = float(-np.sum(p * np.log(p + 1e-12)))
            if 40 <= t < 75:
                ent_window.append(H)
            if t >= 90:
                post_harvest.append(p[1])
        return float(np.mean(ent_window)), float(np.mean(post_harvest)), u.round(3).tolist()

    e_ctrl, h_ctrl, u_ctrl = run_anneal(do_anneal=False)
    e_ann, h_ann, u_ann = run_anneal(do_anneal=True)
    print(f"  Unannealed Control : window_H={e_ctrl:.4f} | post_window_target_harvest={h_ctrl:.4f} | final_priors={u_ctrl}")
    print(f"  Annealed (t=40..75): window_H={e_ann:.4f} | post_window_target_harvest={h_ann:.4f} | final_priors={u_ann}")


if __name__ == "__main__":
    test_prop1_clock_vs_contractive()
    test_prop2_phase_regimes()
    test_prop3_bistable_cycle()
    test_prop4_anesthesia_pci()
    test_prop5_simulated_annealing_recalibration()
