# Exp 17 (run_exp16_to_19.py:157-247): show the target is (near-)exactly representable by the
# Cayley-SU(2) net's built-in structure with ZERO training: lin = s*I, head = linear 2-2w.
import numpy as np
def su2(aa):
    th = np.linalg.norm(aa, axis=-1, keepdims=True); u = aa / np.maximum(th, 1e-12)
    c = np.cos(.5 * th)[..., 0]; s = np.sin(.5 * th)[..., 0]
    U = np.zeros(aa.shape[:-1] + (2, 2), complex)
    U[..., 0, 0] = c - 1j * s * u[..., 2]; U[..., 0, 1] = -s * u[..., 1] - 1j * s * u[..., 0]
    U[..., 1, 0] = s * u[..., 1] - 1j * s * u[..., 0]; U[..., 1, 1] = c + 1j * s * u[..., 2]
    return U
def data(n, L, seed):
    rng = np.random.default_rng(seed); v = rng.normal(0, .7, size=(n, L, 3))
    U = su2(v); H = np.broadcast_to(np.eye(2), (n, 2, 2)).astype(complex).copy()
    for t in range(L): H = U[:, t] @ H
    return v, 2 - np.real(H[:, 0, 0] + H[:, 1, 1])
def cayley_net(v, W):
    co = v @ W.T; q = 0.25 * co; q2 = (q ** 2).sum(-1); inv = 1 / (1 + q2)
    c = (1 - q2) * inv; sx, sy, sz = [2 * q[..., i] * inv for i in range(3)]
    n = v.shape[0]; w, ix, iy, iz = np.ones(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for t in range(v.shape[1]):
        ct, a, b, d = c[:, t], sx[:, t], sy[:, t], sz[:, t]
        w, ix, iy, iz = (ct*w + a*ix + b*iy + d*iz, ct*ix - a*w - b*iz + d*iy,
                         ct*iy + a*iz - b*w - d*ix, ct*iz - a*iy + b*ix - d*w)
    return w, ix, iy, iz
def r2(y, p): return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
print('target var by L (Haar limit for 2-ReTr is 1.0):')
for L in [8, 16, 32, 64]:
    v, y = data(400, L, 900 + L)
    row = [f'L={L:2d} var(y)={y.var():.3f}']
    for s in [1.0, 2.0]:
        w, *_ = cayley_net(v, s * np.eye(3))
        row.append(f'W={s}I, head=2-2w: R2={r2(y, 2 - 2 * w):+.4f}')
    # exact quaternion (exp map, no Cayley approx) -> R2 = 1 by construction
    print(' | '.join(row))
# best scalar s (grid) at L=8 train-like lengths
v, y = data(3000, 8, 408)
best = max((r2(y, 2 - 2 * cayley_net(v, s * np.eye(3))[0]), s) for s in np.linspace(1.0, 2.5, 61))
print('best scalar s on L=8: R2=%.4f at s=%.3f' % best)
for L in [8, 16, 32, 64]:
    v, y = data(400, L, 900 + L)
    print(f'  s={best[1]:.3f}  L={L}: R2={r2(y, 2 - 2*cayley_net(v, best[1]*np.eye(3))[0]):.4f}')
# Trivial baseline: predict the mean (R2=0). Note at L>=32 the target is ~Haar: Re Tr H ~ cos(phi/2) wrt Haar
print('--- handedness: try W = -s*I (det<0) ---')
for s in [1.0, 1.05]:
    for L in [8, 16, 32, 64]:
        v, y = data(400, L, 900 + L)
        w, *_ = cayley_net(v, -s * np.eye(3))
        print(f'  W=-{s}I, head=2-2w (no training)  L={L:2d}: R2={r2(y, 2 - 2*w):.4f}')
