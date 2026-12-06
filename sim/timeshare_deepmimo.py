"""
timeshare_deepmimo.py -- Correct time-sharing baseline on ray-traced channels.

pareto_frontier_deepmimo.npz was produced by run_mc.py before the time-sharing
construction was corrected, so its sensing_ts still interpolates log det J
linearly and reaches the unattainable value 0 at tau = 1.  This recomputes the
curve with the construction of sim/timeshare.py, in which Fisher information,
not its logarithm, is what accumulates over the dwell:

    U_sen(tau) = log det( J_prior + tau*(J_co - J_prior) + (1-tau)*(J_so - J_prior) )

Run with:  python -m sim.timeshare_deepmimo --n_mc 100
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
    seed, h_np = args
    from sim.run_gpu import ISACSystem
    from sim.run_mc import _override_channels
    s = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed, rho=0.1, max_iter=50)
    _override_channels(s, h_np)
    w_so, _ = s.proximal_sca_wmmse(eta=0.0)
    J_so = s.compute_fim(w_so).detach().cpu().numpy()
    w_co, _ = s.proximal_sca_wmmse(eta=1.0)
    J_co = s.compute_fim(w_co).detach().cpu().numpy()
    R_co = float(s.compute_sum_rate(w_co))
    return seed, J_so, J_co, R_co


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=100)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()

    import sys as _sys
    _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from deepmimo_adapter import get_deepmimo_channels

    print("loading DeepMIMO O1_28 channels", flush=True)
    todo = []
    for seed in range(a.n_mc):
        h, _ = get_deepmimo_channels(seed=seed, M=16, K_per_cell=4)
        todo.append((seed, h))

    from multiprocessing import Pool
    J_so = np.zeros((a.n_mc, 4, 4)); J_co = np.zeros((a.n_mc, 4, 4))
    R_co = np.zeros(a.n_mc)
    with Pool(a.workers, maxtasksperchild=8) as pool:
        for k, (seed, jso, jco, rco) in enumerate(pool.imap_unordered(_one, todo), 1):
            J_so[seed], J_co[seed], R_co[seed] = jso, jco, rco
            if k % 20 == 0:
                print(f"  {k}/{a.n_mc}", flush=True)

    from sim.config import ISACConfig
    from sim.timeshare import timeshare_curve
    sp = ISACConfig().prior_sigma_p
    tau, rate, sens = timeshare_curve(J_so, R_co, sp, J_co=J_co)
    rm, sm = rate.mean(axis=0), sens.mean(axis=0)

    out = os.path.join(RESULTS, "timeshare_deepmimo.npz")
    np.savez(out, tau=tau, rate_ts=rm, sensing_ts=sm,
             raw_J_so=J_so, raw_J_co=J_co, raw_R_co=R_co,
             prior_sigma_p=sp, N_MC=a.n_mc)
    print(f"\nN = {a.n_mc}")
    print(f"  tau=0 : rate {rm[0]:8.3f}  U_sen {sm[0]:8.3f}   (sense-only)")
    print(f"  tau=1 : rate {rm[-1]:8.3f}  U_sen {sm[-1]:8.3f}   (comm-only)")
    print(f"  log det J_co mean = {np.mean([np.linalg.slogdet(J)[1] for J in J_co]):.3f}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
