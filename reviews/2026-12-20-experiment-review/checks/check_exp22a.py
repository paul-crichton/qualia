# Exp 22A mechanism check (run_exp22_to_25.py:107-137): 12 prompts x 4 injected vectors = 48 samples,
# PCA fit on ALL 48, StratifiedKFold(4) NOT grouped by prompt, standardize, L2 logistic (C=0.5).
import numpy as np
rng = np.random.default_rng(0)
d, P, K = 512, 12, 4
def stratified_folds(y, n_splits=4, seed=42):
    r = np.random.default_rng(seed); folds = [[] for _ in range(n_splits)]
    for c in np.unique(y):
        idx = r.permutation(np.where(y == c)[0])
        for i, j in enumerate(idx): folds[i % n_splits].append(j)
    return [np.array(f) for f in folds]
def logreg(X, y, C=0.5, iters=3000, lr=0.1):
    n, p = X.shape; W = np.zeros((p, K)); b = np.zeros(K); Y = np.eye(K)[y]
    for _ in range(iters):
        Z = X @ W + b; Z -= Z.max(1, keepdims=True); Pr = np.exp(Z); Pr /= Pr.sum(1, keepdims=True)
        G = Pr - Y; W -= lr * (X.T @ G / n + W / (C * n)); b -= lr * G.mean(0)
    return W, b
def run(sig, trials=5):
    out = {}
    for k in [16, 32, 47, 48]:
        accs = []
        for t in range(trials):
            prompts = rng.normal(size=(P, d)) * 1.0
            concepts = rng.normal(size=(K, d)); concepts /= np.linalg.norm(concepts, axis=1, keepdims=True)
            concepts *= sig * np.sqrt(d)
            X = np.array([prompts[p] + concepts[c] + 0.05 * rng.normal(size=d) for p in range(P) for c in range(K)])
            y = np.array([c for p in range(P) for c in range(K)])
            Xc = X - X.mean(0); _, _, Vt = np.linalg.svd(Xc, full_matrices=False); Xk = Xc @ Vt[:k].T
            pred = np.zeros(len(y), int)
            for va in stratified_folds(y):
                tr = np.setdiff1d(np.arange(len(y)), va)
                mu, sd = Xk[tr].mean(0), Xk[tr].std(0) + 1e-8
                W, b = logreg((Xk[tr] - mu) / sd, y[tr]); pred[va] = ((Xk[va] - mu) / sd @ W + b).argmax(1)
            accs.append((pred == y).mean())
        out[k] = round(float(np.mean(accs)), 3)
    return out
for sig in [0.3, 0.15]:
    print(f'injection/prompt norm ratio={sig}:', run(sig))
