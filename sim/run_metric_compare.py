"""
run_metric_compare.py -- D-optimal vs A-optimal design comparison (Section II-C).

Section II-C claims that the two scalarizations trace nearly the same tradeoff on
the physically meaningful plane of sum rate against RMS position error bound.
No saved artifact backed that claim, so this runner produces one: for each seed
it sweeps eta under both metrics, evaluates every design on the common physical
plane (sum rate, sqrt(tr J^-1)), and applies one a-posteriori dominance filter
over the union.

Run with:  python -m sim.run_metric_compare --n_mc 10
"""

import argparse
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")

import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def _nondominated(P, tol=0.0):
    P = np.asarray(P, float)
    keep = np.ones(len(P), bool)
    for i in range(len(P)):
        ge = np.all(P >= P[i] - tol, axis=1)
        gt = np.any(P > P[i] + tol, axis=1)
        ge[i] = False
        if np.any(ge & gt):
            keep[i] = False
    return keep


def _one(args):
    seed, eta = args
    from sim.run_gpu import ISACSystem
    s = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed, rho=0.1, max_iter=50)
    rate, rmse, metr = [], [], []
    for m in ("logdet", "aopt"):
        for e in eta:
            w, _ = s.proximal_sca_wmmse(eta=float(e), metric=m)
            J = s.compute_fim(w).detach().cpu().numpy()
            rate.append(float(s.compute_sum_rate(w)))
            rmse.append(float(np.sqrt(np.trace(np.linalg.inv(J)))))
            metr.append(0 if m == "logdet" else 1)
    return seed, np.array(rate), np.array(rmse), np.array(metr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=10)
    ap.add_argument("--n_eta", type=int, default=13)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    eta = np.linspace(0, 1, a.n_eta)

    from multiprocessing import Pool
    todo = [(s, eta) for s in range(a.n_mc)]
    RATE = np.zeros((a.n_mc, 2 * a.n_eta)); RMSE = np.zeros_like(RATE)
    MET = np.zeros_like(RATE, dtype=int)
    with Pool(a.workers) as pool:
        for seed, r, m, mt in pool.imap_unordered(_one, todo):
            RATE[seed], RMSE[seed], MET[seed] = r, m, mt

    n_union, nD, nA, domD, domA, gains = [], [], [], [], [], []
    for i in range(a.n_mc):
        P = np.stack([RATE[i], -RMSE[i]], axis=1)      # both maximized
        keep = _nondominated(P)
        isD = MET[i] == 0
        n_union.append(int(keep.sum()))
        nD.append(int((keep & isD).sum())); nA.append(int((keep & ~isD).sum()))
        domD.append(int((~keep & isD).sum())); domA.append(int((~keep & ~isD).sum()))
        D = P[isD]; A = P[~isD]
        oD, oA = np.argsort(D[:, 0]), np.argsort(A[:, 0])
        lo = max(D[:, 0].min(), A[:, 0].min()); hi = min(D[:, 0].max(), A[:, 0].max())
        rr = np.linspace(lo, lo + 0.5 * (hi - lo), 20)
        rD = -np.interp(rr, D[oD, 0], D[oD, 1]); rA = -np.interp(rr, A[oA, 0], A[oA, 1])
        gains.append(100 * (rD - rA) / rD)
    gains = np.array(gains)

    out = os.path.join(RESULTS, "metric_compare.npz")
    np.savez(out, eta=eta, rate=RATE, rmse=RMSE, metric=MET,
             n_union=np.array(n_union), n_from_D=np.array(nD), n_from_A=np.array(nA),
             n_D_dominated=np.array(domD), n_A_dominated=np.array(domA),
             rmse_gain_pct=gains, N_MC=a.n_mc)
    tot = 2 * a.n_eta
    print(f"N = {a.n_mc} seeds, {tot} designs each ({a.n_eta} eta x 2 metrics)")
    print(f"  non-dominated union : {min(n_union)} to {max(n_union)} of {tot}")
    print(f"  of which from D     : {min(nD)} to {max(nD)};  from A : {min(nA)} to {max(nA)}")
    print(f"  D designs dominated : {min(domD)} to {max(domD)} of {a.n_eta}")
    print(f"  A designs dominated : {min(domA)} to {max(domA)} of {a.n_eta}")
    print(f"  A-vs-D RMSE gain in the sensing-heavy half: "
          f"{gains.min():.1f}% to {gains.max():.1f}% (median {np.median(gains):.1f}%)")
    print(f"  seeds where A beats D on average: "
          f"{int(np.sum(gains.mean(axis=1) > 0))} of {a.n_mc}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
