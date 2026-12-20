import numpy as np, math
def fit_complex_transport(xu, xv, ridge=1e-5):  # verbatim from run_exp3.py:81-93
    G = xu.conj().T @ xu + ridge * np.eye(2, dtype=np.complex128)
    C = xv.conj().T @ xu
    T = C @ np.linalg.inv(G)
    pred = (T @ xu.T).T
    ss_res = float(np.sum(np.abs(xv - pred) ** 2)); ss_tot = float(np.sum(np.abs(xv) ** 2))
    r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot)) if ss_tot > 1e-12 else 0.0
    return T, r2
def correct_fit(xu,xv):
    T,*_=np.linalg.lstsq(xu,xv,rcond=None); T=T.T
    pred=(T@xu.T).T; return T, 1-np.sum(np.abs(xv-pred)**2)/np.sum(np.abs(xv)**2)
rng=np.random.default_rng(0)
for trial in range(3):
    A=(rng.normal(size=(2,2))+1j*rng.normal(size=(2,2)))/1.5
    xu=rng.normal(size=(100,2))+1j*rng.normal(size=(100,2))
    xv=(A@xu.T).T
    T,r2=fit_complex_transport(xu,xv); Tc,r2c=correct_fit(xu,xv)
    print(f"trial{trial}: noiseless exact linear map. run_exp3 fit R2={r2:.3f}, |T-A|={np.abs(T-A).max():.3f}, |T-conj(A)|={np.abs(T-A.conj()).max():.2e} ; correct lstsq R2={r2c:.3f}")
# real-valued case: no bug
A=rng.normal(size=(2,2)).astype(complex); xu=rng.normal(size=(100,2)).astype(complex); xv=(A@xu.T).T
print("real-valued data: R2",fit_complex_transport(xu,xv)[1])
