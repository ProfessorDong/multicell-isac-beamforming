"""
run_backtrack_stats.py -- instrumented record of the backtracking safeguard.

Remark 4 of the manuscript reports how often the acceptance test fired, the
accepted proximal parameter, and the bracket it places on the descent modulus.
This runner produces that record as a saved artifact.

Run with:  python -m sim.run_backtrack_stats
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")
import argparse
import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ETA = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]


def _one(args):
    seed, eta = args
    from sim.run_gpu import ISACSystem
    out = []
    for e in eta:
        s = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed, rho=0.1, max_iter=50)
        w, h = s.proximal_sca_wmmse(eta=float(e))
        obj = np.asarray(h["objective"], float)
        out.append((float(e), float(h["rho_final"]), int(h["n_backtrack"]),
                    len(obj), bool(np.all(np.diff(obj) >= -1e-12))))
    return seed, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=10)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    from multiprocessing import Pool
    rows = []
    with Pool(a.workers) as pool:
        for seed, out in pool.imap_unordered(_one, [(s, ETA) for s in range(a.n_mc)]):
            for e, rho, nb, nit, mono in out:
                rows.append((seed, e, rho, nb, nit, mono))
    R = np.array([(r[1], r[2], r[3], r[4], float(r[5])) for r in rows])
    eta, rho, nb, nit, mono = R.T
    np.savez(os.path.join(RESULTS, "backtrack_stats.npz"),
             eta=eta, rho_final=rho, n_backtrack=nb, n_iter=nit, monotone=mono,
             N_MC=a.n_mc, eta_grid=np.array(ETA))
    print(f"runs = {len(R)}  ({len(ETA)} eta x {a.n_mc} realizations)")
    print(f"total iterations      : {int(nit.sum())}")
    print(f"monotone without exception: {bool(np.all(mono > 0))}")
    print(f"runs where backtracking fired: {int(np.sum(nb > 0))}")
    print(f"accepted rho: median {np.median(rho):.3g}  max {rho.max():.3g}")
    print(f"{'eta':>6} {'max rho':>9} {'n backtrack':>12}")
    for e in ETA:
        m = eta == e
        print(f"{e:>6.2f} {rho[m].max():>9.3g} {int(nb[m].sum()):>12d}")
    m0 = eta == 0.0
    r0 = rho[m0].max()
    print(f"\nbracket at eta=0 from the doubling rule: "
          f"C_sen in ({r0/2:.3g}, {r0:.3g}]")


if __name__ == "__main__":
    main()
