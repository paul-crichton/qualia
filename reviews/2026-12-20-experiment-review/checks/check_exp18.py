# Numpy-only reproduction of Exp 18's probe stage (run_exp16_to_19.py:334-363) using
# the repo's own helper functions from exp3_huginn_holonomy/run_exp3.py (imported read-only).
import sys, math, numpy as np
sys.path.insert(0, '/Users/paulcrichton/Qualia/experiments/exp3_huginn_holonomy')
src = open('/Users/paulcrichton/Qualia/experiments/exp3_huginn_holonomy/run_exp3.py').read()
# exec only the three helper defs (avoid torch/transformers imports at top of file)
ns = {'np': np, 'math': math, 'Dict': dict, 'Any': object, 'Tuple': tuple, 'List': list}
for name in ['polar_decompose_u2', 'fit_complex_transport', 'sheaf_cycle_invariants']:
    s = src.index('def ' + name); e = src.index('\ndef ', s + 10)
    exec(src[s:e], ns)
fit, polar, inv_fn = ns['fit_complex_transport'], ns['polar_decompose_u2'], ns['sheaf_cycle_invariants']

def fit_fixed(xu, xv, ridge=1e-5):
    # correct LS for row-sample data: xv ~ xu @ T^T  ->  T^T = (xu^H xu)^-1 xu^H xv
    G = xu.conj().T @ xu + ridge * np.eye(2)
    TT = np.linalg.solve(G, xu.conj().T @ xv)
    T = TT.T
    pred = (T @ xu.T).T
    r2 = max(0.0, 1 - np.sum(np.abs(xv - pred) ** 2) / np.sum(np.abs(xv) ** 2))
    return T, r2

rng0 = np.random.default_rng(0)
def rand_u2():
    z = rng0.normal(size=(2, 2)) + 1j * rng0.normal(size=(2, 2))
    q, r = np.linalg.qr(z); return q * (np.diag(r) / abs(np.diag(r)))
# Any 4 unitaries with product -I (what the trained net converges to, loss=0.0)
U0, U1, U2 = rand_u2(), rand_u2(), rand_u2()
U3 = -np.linalg.inv(U2 @ U1 @ U0)
Us = [U0, U1, U2, U3]
print('product == -I:', np.allclose(U3 @ U2 @ U1 @ U0, -np.eye(2)))

def probe(fitter):
    rng = np.random.default_rng(18); T = 64; out = []
    for tr in range(24):
        s0 = rng.normal(size=2) + 1j * rng.normal(size=2); s0 /= np.linalg.norm(s0)
        trajs = [[], [], [], []]
        for t in range(T + 1):
            s1 = Us[0] @ s0 + 0.08 * (rng.normal(size=2) + 1j * rng.normal(size=2))
            s2 = Us[1] @ s1 + 0.08 * (rng.normal(size=2) + 1j * rng.normal(size=2))
            s3 = Us[2] @ s2 + 0.08 * (rng.normal(size=2) + 1j * rng.normal(size=2))
            trajs[0].append(s0); trajs[1].append(s1); trajs[2].append(s2); trajs[3].append(s3)
            s0 = Us[3] @ s3 + 0.08 * (rng.normal(size=2) + 1j * rng.normal(size=2)); s0 /= np.linalg.norm(s0)
        P = [np.array(x) for x in trajs]
        pairs = [(P[0][:-1], P[1][:-1]), (P[1][:-1], P[2][:-1]), (P[2][:-1], P[3][:-1]), (P[3][:-1], P[0][1:])]
        Ui, r2l, nul = [], [], []
        for xu, xv in pairs:
            Tm, r2 = fitter(xu, xv); pol = polar(Tm)
            Ui.append(pol['U']); r2l.append(r2); nul.append(pol['non_unitarity'])
        iv = inv_fn(Ui, r2l)
        out.append((np.mean(r2l), np.mean(nul), iv['lambda0'], iv['curvature'],
                    max(np.abs(Ui[e] - np.conj(Us[e])).max() for e in range(4))))
    a = np.array(out)
    passed = int(np.sum((a[:, 0] > 0.5) & (a[:, 1] < 0.3) & (a[:, 2] > 0.05)))
    return a.mean(0), passed

for nm, f in [('repo fit_complex_transport', fit), ('conjugation-fixed fit', fit_fixed)]:
    m, p = probe(f)
    print(f'{nm:28s} R2={m[0]:.4f} NonU={m[1]:.4f} lam0={m[2]:.4f} C={m[3]:.4f} '
          f'max|U_inf-conj(U_true)|={m[4]:.3f} pass={p}/24')
print('analytic lambda0 for 4-cycle, unit weights, holonomy -I: 2(1-cos(pi/4)) =', 2 * (1 - math.cos(math.pi / 4)))
