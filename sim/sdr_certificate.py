"""
sdr_certificate.py -- a genuine upper certificate for the convex outer bound.

The solver returns a FEASIBLE point W_hat of the concave program (53), so
F(W_hat) <= F* : it is a LOWER bound on the relaxation's optimum, and comparing
it with the achievable objective certifies nothing about f*.  Selecting an
interior-point solver does not change that.

Concavity supplies a cheap upper certificate.  With G_{b,k} = grad_{W_{b,k}} F
at any reference W_bar,

    F(W) <= F(W_bar) + sum_{b,k} tr[ G_{b,k} (W - W_bar) ] ,

and maximizing the right-hand side over { W >= 0, sum_k tr W_{b,k} <= P_b } is
a trace-constrained linear program whose value is P_b * max(0, max_k lmax G_{b,k}).
Hence

    U_cert = F(W_bar) - sum tr(G W_bar) + sum_b P_b max(0, max_k lmax(G_{b,k}))

satisfies f(w_alg) <= f* <= F* <= U_cert for ANY reference W_bar, whether or not
the solver reached the optimum.  Taking W_bar = W_hat makes it tight when the
solve is accurate, and it remains valid when the solve is not.

Run with:  python -m sim.sdr_certificate --n_mc 100
"""

import argparse
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")

import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def certificate(sys_obj, eta, Wbar):
    """U_cert for the program (53) at reference covariances Wbar[b][k]."""
    from sim.fim import fim_bilinear_terms
    from sim.config import build_j_prior
    B, K, M, Q = sys_obj.B, sys_obj.K, sys_obj.M, sys_obj.Q
    sigma2, P, dim = sys_obj.sigma2, sys_obj.P, 2 * Q
    h = {b: {g: sys_obj.h[b][g].detach().cpu().numpy() for g in range(B * K)}
         for b in range(B)}

    class _C: pass
    cfg = _C(); cfg.B, cfg.Q, cfg.sigma_r_sq = B, Q, sys_obj.sigma_r2
    sc = {"beta": sys_obj.beta,
          "a": {b: {q: sys_obj.a_vecs[b][q].detach().cpu().numpy() for q in range(Q)} for b in range(B)},
          "dot_a": {b: {q: sys_obj.da_vecs[b][q].detach().cpu().numpy() for q in range(Q)} for b in range(B)},
          "D": {b: {q: sys_obj.D_mats[b][q].detach().cpu().numpy() for q in range(Q)} for b in range(B)},
          "G": {b: {q: sys_obj.G_mats[b][q].detach().cpu().numpy() for q in range(Q)} for b in range(B)}}
    terms = fim_bilinear_terms(cfg, sc)
    Jp = build_j_prior(Q, sys_obj.prior_sigma_p)

    # F(Wbar) and J(Wbar)
    J = Jp.copy()
    for t in terms:
        E = np.zeros((dim, dim)); E[2*t["q"]:2*t["q"]+2, 2*t["q"]:2*t["q"]+2] = t["GtG"]
        s = sum(np.real(np.trace(t["Psi"] @ Wbar[t["b"]][k])) for k in range(K))
        J = J + t["c"] * s * E
    rate = 0.0
    for g in range(B * K):
        bg, kg = g // K, g % K
        H = np.outer(h[bg][g], h[bg][g].conj())
        rate += np.log1p(np.real(np.trace(H @ Wbar[bg][kg])) / sigma2) / np.log(2.0)
    F = eta * rate + (1 - eta) * np.linalg.slogdet(J)[1]

    # gradient blocks
    Ji = np.linalg.inv(J)
    Gm = {b: {k: np.zeros((M, M), dtype=complex) for k in range(K)} for b in range(B)}
    for g in range(B * K):
        bg, kg = g // K, g % K
        H = np.outer(h[bg][g], h[bg][g].conj())
        den = sigma2 + np.real(np.trace(H @ Wbar[bg][kg]))
        Gm[bg][kg] += eta / np.log(2.0) * H / den
    for t in terms:
        E = np.zeros((dim, dim)); E[2*t["q"]:2*t["q"]+2, 2*t["q"]:2*t["q"]+2] = t["GtG"]
        w = (1 - eta) * t["c"] * float(np.real(np.trace(Ji @ E)))
        for k in range(K):
            Gm[t["b"]][k] += w * t["Psi"]

    lin = 0.0; sup = 0.0
    for b in range(B):
        lm = -np.inf
        for k in range(K):
            Gh = 0.5 * (Gm[b][k] + Gm[b][k].conj().T)
            lin += float(np.real(np.trace(Gh @ Wbar[b][k])))
            lm = max(lm, float(np.linalg.eigvalsh(Gh)[-1]))
        sup += P * max(0.0, lm)
    return float(F - lin + sup), float(F)


def _one(args):
    seed, eta = args
    import numpy as _np
    from sim.run_gpu import ISACSystem
    from sim.sdr_tight import tight_sdr_point
    so = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed, rho=0.1, max_iter=50)
    out = []
    for e in eta:
        w, _ = so.proximal_sca_wmmse(eta=float(e))
        f_alg = e * float(so.compute_sum_rate(w)) + (1 - e) * so.sensing_utility(w)[0]
        v = tight_sdr_point(so, float(e), return_W=True)
        if v[4] is None:
            # The certificate is valid at ANY feasible reference, so a failed
            # relaxation solve need not cost the realization: fall back to the
            # rank-one covariances of the proposed design.  The bound is looser
            # there, but it is still a bound, which keeps the averaged
            # half-plane over a FIXED realization set valid.
            Wb = {b: {k: _np.outer(w[b][k].detach().cpu().numpy(),
                                   w[b][k].detach().cpu().numpy().conj())
                      for k in range(so.K)} for b in range(so.B)}
            u, Fhat = certificate(so, float(e), Wb)
            out.append((float(e), float(f_alg), _np.nan, float(u), "fallback-ref"))
            continue
        u, Fhat = certificate(so, float(e), v[4])
        out.append((float(e), float(f_alg), float(v[0]), float(u), v[3]))
    return seed, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=100)
    ap.add_argument("--n_eta", type=int, default=11)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    eta = np.linspace(0, 1, a.n_eta)
    from multiprocessing import Pool
    F = np.full((a.n_mc, a.n_eta), np.nan)   # solver primal value
    U = np.full((a.n_mc, a.n_eta), np.nan)   # upper certificate
    A = np.full((a.n_mc, a.n_eta), np.nan)   # achievable
    ST = np.full((a.n_mc, a.n_eta), '', dtype=object)
    with Pool(a.workers, maxtasksperchild=4) as pool:
        for k, (seed, rows) in enumerate(pool.imap_unordered(
                _one, [(s, eta) for s in range(a.n_mc)]), 1):
            for j, (e, f, fh, u, st) in enumerate(rows):
                A[seed, j], F[seed, j], U[seed, j] = f, fh, u
                ST[seed, j] = st
            if k % 20 == 0:
                print(f"  {k}/{a.n_mc}", flush=True)
    np.savez(os.path.join(RESULTS, "sdr_certificate.npz"),
             eta=eta, achievable=A, solver_primal=F, upper_cert=U,
             status=ST, N_MC=a.n_mc)
    ok = np.isfinite(U) & np.isfinite(F)
    cov = np.isfinite(U)
    print(f"\ncertificate available on {100*cov.mean():.2f}% of points "
          f"({int((ST=='fallback-ref').sum())} via fallback reference)")
    print(f"valid certificate U >= F_hat on {100*np.mean((U>=F-1e-6)[ok]):.2f}% of solved points")
    print(f"{'eta':>5} {'achievable':>11} {'solver F':>10} {'U_cert':>10} "
          f"{'cert gap':>9} {'U-F':>9}")
    for j in range(a.n_eta):
        m = cov[:, j]
        if not m.any():
            continue
        mo = ok[:, j]
        print(f"{eta[j]:>5.2f} {A[m,j].mean():>11.4f} {np.nanmean(F[mo,j]):>10.4f} "
              f"{U[m,j].mean():>10.4f} {(U[m,j]-A[m,j]).mean():>9.4f} "
              f"{np.nanmean((U-F)[mo,j]):>9.2e}")


if __name__ == "__main__":
    main()
