"""
matched_requirement.py -- compare the coordinated-SDR baseline against the
proposed design AT THE SAME COMMUNICATION REQUIREMENT.

The tradeoff curves of Fig. 1 put the two methods on one pair of axes, but they
optimize different communication objectives: the proposed design maximizes a
weighted sum rate, the baseline enforces a common SINR floor.  A sum-rate
comparison therefore shows different design priorities and cannot by itself
establish that one method is better.

The matched test removes that confound.  For each operating point of the
proposed design we read off the floor it actually delivers,

    Gamma = min_k gamma_k(w_proposed),

and solve the baseline at that same floor.  Both designs then meet the identical
per-user requirement, so the sensing utilities are directly comparable, and any
difference is attributable to the design and not to the objective.

Run with:  python -m sim.matched_requirement --n_mc 200
"""

import argparse
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")

import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ETAS = (0.1, 0.3, 0.5, 0.7, 0.9)


def _one(args):
    seed, etas = args
    import warnings
    warnings.filterwarnings("ignore")
    from sim.run_gpu import ISACSystem
    from sim.baseline_babu import babu_point
    so = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed, rho=0.1, max_iter=50)
    n = len(etas)
    out = {k: np.full(n, np.nan) for k in
           ("gam", "s_prop", "r_prop", "s_base", "r_base", "minsinr_base")}
    for i, e in enumerate(etas):
        w, _ = so.proximal_sca_wmmse(eta=float(e))
        g = float(so.compute_sinr(w).min())
        out["gam"][i] = g
        out["s_prop"][i] = float(so.sensing_utility(w)[0])
        out["r_prop"][i] = float(so.compute_sum_rate(w))
        r, s, st, _rk, mns, _dp = babu_point(so, g, criterion="logdet")
        if np.isfinite(s):
            out["s_base"][i], out["r_base"][i] = s, r
            out["minsinr_base"][i] = mns
    return seed, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=200)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    import time
    from multiprocessing import Pool
    keys = ("gam", "s_prop", "r_prop", "s_base", "r_base", "minsinr_base")
    A = {k: np.full((a.n_mc, len(ETAS)), np.nan) for k in keys}
    t0 = time.time()
    with Pool(a.workers, maxtasksperchild=4) as pool:
        for n, (seed, o) in enumerate(pool.imap_unordered(
                _one, [(s, ETAS) for s in range(a.n_mc)]), 1):
            for k in keys:
                A[k][seed] = o[k]
            if n % 25 == 0:
                el = time.time() - t0
                print("  %d/%d  %.0fs, ~%.0fs left" % (n, a.n_mc, el, el * (a.n_mc - n) / n),
                      flush=True)
    out = os.path.join(RESULTS, "matched_requirement.npz")
    np.savez(out, eta=np.asarray(ETAS), N_MC=a.n_mc, **A)

    # the baseline must actually meet the floor for the comparison to be matched
    ok = np.isfinite(A["s_base"]) & (A["minsinr_base"] >= 0.99 * A["gam"])
    print("\nmatched-requirement comparison, %d realizations" % a.n_mc)
    print("  eta   Gamma(dB)   solved+feasible   U_sen base - prop   rate base - prop")
    for i, e in enumerate(ETAS):
        m = ok[:, i]
        if not m.any():
            print("  %.1f   %8.2f   %3d/%d   baseline cannot meet the floor"
                  % (e, 10 * np.log10(np.nanmedian(A["gam"][:, i])), 0, a.n_mc))
            continue
        d = A["s_base"][m, i] - A["s_prop"][m, i]
        dr = A["r_base"][m, i] - A["r_prop"][m, i]
        print("  %.1f   %8.2f   %3d/%d          %+8.4f nat      %+8.3f bit/s/Hz"
              % (e, 10 * np.log10(np.nanmedian(A["gam"][:, i])), m.sum(), a.n_mc,
                 d.mean(), dr.mean()))
    print("saved -> %s" % out)


if __name__ == "__main__":
    main()
