"""
stationarity.py -- projected-gradient stationarity residual for (P1).

The residual printed by an earlier version of Algorithm 1,
||Phi_b w^{t+1} - r_{b,k}||, is identically zero: (39) DEFINES
w^{t+1} = Phi_b^{-1} r, so that quantity measures the accuracy of the linear
solve, not stationarity of f.  The correct first-order measure on the convex
set W = { w : sum_k ||w_{b,k}||^2 <= P_b } is the projected-gradient mapping

    R_tau(w) = (1/tau) || Proj_W( w + tau * grad_R f(w) ) - w ||,

where grad_R f = 2 df/dw* is the real ascent direction.  R_tau vanishes exactly
at first-order stationary points of (P1).  Reported at tau = 1, both absolute
and relative to ||w||.

Run with:  python -m sim.stationarity --n_mc 20
"""
import os
for _v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS","RAYON_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v,"1")
os.environ.setdefault("ISAC_DEVICE","cpu")
import argparse
import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
LN2 = np.log(2.0)


def _comm_grad(h, w, B, K, sigma2):
    """dU_com^bits/dw*, alpha_k = 1.  Verified against finite differences."""
    G = {b: {k: np.zeros(w[0][0].shape, dtype=complex) for k in range(K)} for b in range(B)}
    S, I, gam = {}, {}, {}
    for g in range(B * K):
        bg, kg = g // K, g % K
        s = sigma2
        for b in range(B):
            for j in range(K):
                if (b, j) != (bg, kg):
                    s += abs(np.vdot(h[b][g], w[b][j])) ** 2
        I[g] = s
        d = abs(np.vdot(h[bg][g], w[bg][kg])) ** 2
        S[g] = d + s
        gam[g] = d / s
    for b in range(B):
        for k in range(K):
            acc = np.zeros_like(G[b][k])
            for g in range(B * K):
                bg, kg = g // K, g % K
                if (bg, kg) == (b, k):
                    acc += (np.vdot(h[b][g], w[b][k]) / S[g]) * h[b][g]
                else:
                    c = gam[g] / ((1.0 + gam[g]) * I[g])
                    acc -= c * h[b][g] * np.vdot(h[b][g], w[b][k])
            G[b][k] = acc / LN2
    return G


def residual(sysobj, w, eta, tau=1.0):
    import torch
    B, K, P = sysobj.B, sysobj.K, float(sysobj.P)
    wn = {b: {k: w[b][k].detach().cpu().numpy() for k in range(K)} for b in range(B)}
    hn = {b: {g: sysobj.h[b][g].detach().cpu().numpy() for g in range(B * K)} for b in range(B)}
    J = sysobj.compute_fim(w)
    qs = sysobj.sensing_gradient(w, torch.linalg.inv(J))
    gc = _comm_grad(hn, wn, B, K, float(sysobj.sigma2))
    step = {}
    for b in range(B):
        step[b] = {}
        for k in range(K):
            g = eta * gc[b][k] + (1.0 - eta) * qs[b][k].detach().cpu().numpy()
            step[b][k] = wn[b][k] + tau * 2.0 * g
    pr = {}
    for b in range(B):
        v = np.concatenate([step[b][k] for k in range(K)])
        n2 = float(np.real(np.vdot(v, v)))
        sc = 1.0 if n2 <= P else np.sqrt(P / n2)
        pr[b] = {k: step[b][k] * sc for k in range(K)}
    d = np.sqrt(sum(float(np.real(np.vdot(pr[b][k] - wn[b][k], pr[b][k] - wn[b][k])))
                    for b in range(B) for k in range(K)))
    nw = np.sqrt(sum(float(np.real(np.vdot(wn[b][k], wn[b][k])))
                     for b in range(B) for k in range(K)))
    return d / tau, (d / tau) / max(nw, 1e-12)


def _one(args):
    seed, eta = args
    from sim.run_gpu import ISACSystem
    out = []
    for e in eta:
        s = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed, rho=0.1, max_iter=50)
        w, _ = s.proximal_sca_wmmse(eta=float(e))
        out.append((float(e),) + residual(s, w, float(e)))
    return seed, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=20)
    ap.add_argument("--n_eta", type=int, default=11)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    eta = np.linspace(0, 1, a.n_eta)
    from multiprocessing import Pool
    A = np.zeros((a.n_mc, a.n_eta)); R = np.zeros_like(A)
    with Pool(a.workers) as pool:
        for seed, rows in pool.imap_unordered(_one, [(s, eta) for s in range(a.n_mc)]):
            for j, (e, ab, rel) in enumerate(rows):
                A[seed, j], R[seed, j] = ab, rel
    np.savez(os.path.join(RESULTS, "stationarity.npz"),
             eta=eta, residual=A, residual_rel=R, N_MC=a.n_mc, tau=1.0)
    print(f"projected-gradient residual at tau=1, {a.n_mc} realizations")
    print(f"{'eta':>5} {'median':>11} {'p90':>11} {'max':>11} {'median rel':>12}")
    for j in range(a.n_eta):
        print(f"{eta[j]:>5.2f} {np.median(A[:,j]):>11.3e} {np.percentile(A[:,j],90):>11.3e} "
              f"{A[:,j].max():>11.3e} {np.median(R[:,j]):>12.3e}")
    print(f"\noverall: median {np.median(A):.3e}  max {A.max():.3e}  "
          f"median relative {np.median(R):.3e}")


if __name__ == "__main__":
    main()
