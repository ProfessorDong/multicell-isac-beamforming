"""
certify_all.py -- a certified outer-bound gap for EVERY realization.

Gaps were previously taken from the interior-point primal value on the subset
where the solver reached optimal status, 893-993 of 1000 realizations
depending on eta.  Two objections follow.  The primal value of a
feasible point is a LOWER bound on the relaxation's optimum, so primal minus
achievable is not a certified gap; and averaging over an eta-dependent, solver-
selected subset does not bound the full-sample mean of the curve it is drawn
against.

Both are avoidable, because the certificate

    U_cert(Wbar) = F(Wbar) - sum tr(G Wbar) + sum_b P_b [max_k lmax(G_{b,k})]_+

is valid at ANY feasible reference, not only at the relaxation's optimum.  Two
references are always available:

  * the relaxation's returned W_hat, when the solve succeeds, which gives the
    tighter certificate; and
  * the algorithm's OWN rank-one covariances w w^H, which cost no solve at all
    and exist for every realization.

Taking the smaller of the two certificates is valid and never worse than either,
so no realization need be discarded and the reported gap is a genuine upper
bound on f* - f(w_alg) everywhere.

Run with:  python -m sim.certify_all --n_mc 1000
"""

import argparse
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")

import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def _one(args):
    seed, n_eta, h_np = args
    import warnings
    warnings.filterwarnings("ignore")
    from sim.run_gpu import ISACSystem
    from sim.sdr_certificate import certificate
    from sim.sdr_tight import tight_sdr_point
    eta = np.linspace(0, 1, n_eta)
    so = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed, rho=0.1, max_iter=50)
    if h_np is not None:                      # ray-traced communication channels
        from sim.run_mc import _override_channels
        _override_channels(so, h_np)
    f = np.full(n_eta, np.nan)        # achievable objective
    ua = np.full(n_eta, np.nan)       # certificate at the algorithm's own design
    us = np.full(n_eta, np.nan)       # certificate at the relaxation's solution
    pr = np.full(n_eta, np.nan)       # the returned primal, for comparison
    for i, e in enumerate(eta):
        w, _ = so.proximal_sca_wmmse(eta=float(e))
        f[i] = e * so.compute_sum_rate(w) + (1 - e) * so.sensing_utility(w)[0]
        Wa = {b: {k: np.outer(w[b][k].detach().cpu().numpy(),
                              w[b][k].detach().cpu().numpy().conj())
                  for k in range(so.K)} for b in range(so.B)}
        ua[i] = certificate(so, float(e), Wa)[0]
        v = tight_sdr_point(so, float(e), return_W=True)
        if v[4] is not None:
            us[i] = certificate(so, float(e), v[4])[0]
            pr[i] = v[0]
    return seed, f, ua, us, pr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=1000)
    ap.add_argument("--n_eta", type=int, default=11)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--deepmimo", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import time, sys
    from multiprocessing import Pool
    chans = [None] * a.n_mc
    if a.deepmimo:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from deepmimo_adapter import get_deepmimo_channels
        print("loading DeepMIMO O1_28 channels", flush=True)
        for s_ in range(a.n_mc):
            chans[s_] = get_deepmimo_channels(seed=s_, M=16, K_per_cell=4)[0]
    sh = (a.n_mc, a.n_eta)
    F, UA, US, PR = (np.full(sh, np.nan) for _ in range(4))
    t0 = time.time()
    with Pool(a.workers, maxtasksperchild=4) as pool:
        for n, (seed, f, ua, us, pr) in enumerate(pool.imap_unordered(
                _one, [(s, a.n_eta, chans[s]) for s in range(a.n_mc)]), 1):
            F[seed], UA[seed], US[seed], PR[seed] = f, ua, us, pr
            if n % 20 == 0:
                el = time.time() - t0
                print("  %d/%d  %.0fs, ~%.0fs left" % (n, a.n_mc, el, el * (a.n_mc - n) / n),
                      flush=True)
    U = np.fmin(UA, np.where(np.isfinite(US), US, np.inf))   # tighter valid certificate
    gap = U - F
    out = a.out or os.path.join(
        RESULTS, "certified_gaps_deepmimo.npz" if a.deepmimo else "certified_gaps.npz")
    np.savez(out, eta=np.linspace(0, 1, a.n_eta), f_alg=F, u_alg=UA, u_sdp=US,
             primal=PR, u_best=U, gap=gap, N_MC=a.n_mc)
    print("\ncertified gap U_cert - f_alg, ALL %d realizations, no discards" % a.n_mc)
    print("  eta    mean      max     | coverage | mean gap from the primal subset")
    for i, e in enumerate(np.linspace(0, 1, a.n_eta)):
        sub = np.isfinite(PR[:, i])
        print("  %.1f  %8.4f %8.4f |  %4d/%d  | %8.4f"
              % (e, np.nanmean(gap[:, i]), np.nanmax(gap[:, i]),
                 np.isfinite(gap[:, i]).sum(), a.n_mc,
                 np.nanmean((PR[:, i] - F[:, i])[sub])))
    print("  negative certified gaps (must be none): %d" % int(np.nansum(gap < 0)))
    print("saved -> %s" % out)


if __name__ == "__main__":
    main()
