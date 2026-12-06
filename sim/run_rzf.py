"""
run_rzf.py -- RZF + sensing-steering baseline at full Monte-Carlo depth.

The original rzf_baseline.npz was produced at N_MC = 50 while every other
baseline in Fig. 1 uses 1000 realizations, and it stored only means and standard
deviations, so the comparison against the proposed design could not be paired.
This runner uses the same seeds 0..N-1 as pareto_frontier.npz, retains the raw
per-seed arrays, and reports bootstrap confidence intervals on the mean.

Run with:  python -m sim.run_rzf --n_mc 1000 --workers 12
"""

import argparse
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")

import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def _shard(args):
    s0, cnt, gammas = args
    from sim.run_gpu import ISACSystem
    from sim.run_mc_extensions import rzf_sensing_baseline
    R = np.zeros((len(gammas), cnt))
    S = np.zeros_like(R)
    for j, seed in enumerate(range(s0, s0 + cnt)):
        sys_obj = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed,
                             P_dBm=40.0, max_iter=1)
        for i, g in enumerate(gammas):
            w = rzf_sensing_baseline(sys_obj, float(g))
            R[i, j] = sys_obj.compute_sum_rate(w)
            S[i, j] = sys_obj.sensing_utility(w, mode="both")[0]
    return s0, cnt, R, S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=1000)
    ap.add_argument("--n_gamma", type=int, default=11)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()

    gammas = np.linspace(0.0, 1.0, a.n_gamma)
    base, rem = divmod(a.n_mc, a.workers)
    plan, s0 = [], 0
    for i in range(a.workers):
        c = base + (1 if i < rem else 0)
        if c:
            plan.append((s0, c, gammas)); s0 += c

    from multiprocessing import Pool
    R = np.zeros((a.n_gamma, a.n_mc)); S = np.zeros_like(R)
    with Pool(a.workers) as pool:
        for s0, cnt, r, s in pool.imap_unordered(_shard, plan):
            R[:, s0:s0 + cnt] = r
            S[:, s0:s0 + cnt] = s

    from sim.stats import bootstrap_ci
    rm, rlo, rhi = bootstrap_ci(R, axis=1)
    sm, slo, shi = bootstrap_ci(S, axis=1)
    out = os.path.join(RESULTS, "rzf_baseline.npz")
    np.savez(out, gamma_values=gammas,
             rate_rzf_mean=rm, rate_rzf_ci_lo=rlo, rate_rzf_ci_hi=rhi,
             rate_rzf_std=R.std(axis=1),
             sensing_rzf_mean=sm, sensing_rzf_ci_lo=slo, sensing_rzf_ci_hi=shi,
             sensing_rzf_std=S.std(axis=1),
             raw_rate_rzf=R, raw_sensing_rzf=S, N_MC=a.n_mc, seed_start=0)
    print(f"N = {a.n_mc}, seeds 0..{a.n_mc-1}")
    print(f"{'gamma':>6} {'rate':>9} {'U_sen':>9}")
    for i in range(a.n_gamma):
        print(f"{gammas[i]:>6.2f} {rm[i]:>9.3f} {sm[i]:>9.3f}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
