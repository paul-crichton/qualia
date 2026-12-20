# Simulate Exp 12's 4-way readout: 12 prompts x 4 injected concepts, PCA-64 fit on all rows,
# stratified 4-fold by concept (NOT grouped by prompt), L2 multinomial logistic (C=0.5).
import numpy as np
from scipy.optimize import minimize
def fit_lr(X, y, C=0.5, K=4):
    n, d = X.shape
    def f(wb):
        W = wb[:d*K].reshape(d, K); b = wb[d*K:]
        Z = X @ W + b; Z -= Z.max(1, keepdims=True)
        P = np.exp(Z); P /= P.sum(1, keepdims=True)
        loss = -np.log(P[np.arange(n), y] + 1e-12).sum() + 0.5/C * (W**2).sum()
        G = P.copy(); G[np.arange(n), y] -= 1
        gW = X.T @ G + W / C; gb = G.sum(0)
        return loss, np.concatenate([gW.ravel(), gb])
    r = minimize(f, np.zeros(d*K+K), jac=True, method='L-BFGS-B', options={'maxiter': 1000})
    W = r.x[:d*K].reshape(d, K); b = r.x[d*K:]
    return lambda Xt: (Xt @ W + b).argmax(1)
def run(sig, rng, D=400, P=12, K=4, prompt_scale=10.0, noise=0.3):
    Pm = rng.standard_normal((P, D)) * prompt_scale / np.sqrt(D) * np.sqrt(D)
    Cm = rng.standard_normal((K, D))
    X = np.array([Pm[p] + sig * Cm[c] + noise * rng.standard_normal(D) for p in range(P) for c in range(K)])
    y = np.array([c for p in range(P) for c in range(K)])
    Xc = X - X.mean(0); _, _, Vt = np.linalg.svd(Xc, full_matrices=False); X64 = Xc @ Vt[:64].T
    folds = np.zeros(len(y), int)
    for c in range(K):
        idx = rng.permutation(np.where(y == c)[0]); folds[idx] = np.arange(len(idx)) % 4
    pred = np.zeros(len(y), int)
    for f in range(4):
        tr, va = folds != f, folds == f
        pred[va] = fit_lr(X64[tr], y[tr])(X64[va])
    return (pred == y).mean()
rng = np.random.default_rng(0)
for sig in [0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]:
    accs = [run(sig, rng) for _ in range(5)]
    print(f'concept signal {sig:4.2f}: 4-way acc mean {np.mean(accs):.3f}  runs {np.round(accs,3)}')
