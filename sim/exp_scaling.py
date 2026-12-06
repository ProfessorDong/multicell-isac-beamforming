"""
exp_scaling.py -- antenna-count and target-count scaling.

(a) M in {8, 16, 32, 64} at eta in {0.3, 0.5, 0.7, 0.9};
(b) Q in {1, 2, 3} over the 11-point eta grid.
Same seeds for every configuration, so all comparisons are paired.

    python -m sim.exp_scaling --n_mc 200 --workers 16
"""
import argparse
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results", "scaling")
M_LIST = [8, 16, 32, 64]
ETA_M = [0.3, 0.5, 0.7, 0.9]
Q_LIST = [1, 2, 3]
ETAS = np.linspace(0.0, 1.0, 11)


def run_seed(seed):
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from sim.isac_core import ISACSystem
    R = {}
    out = np.full((len(M_LIST), len(ETA_M), 4), np.nan)
    for i, M in enumerate(M_LIST):
        so = ISACSystem(seed=seed, M=M)
        for j, eta in enumerate(ETA_M):
            w, _ = so.proximal_sca_wmmse(eta=eta)
            m = so.metrics(w)
            out[i, j] = (m["rate"], m["U_J"], m["U_Jeq"], float(np.mean(m["rmse_J"])))
    R["M_sweep"] = out
    for Q in Q_LIST:
        so = ISACSystem(seed=seed, Q=Q)
        o = np.full((len(ETAS), 4), np.nan)
        for j, eta in enumerate(ETAS):
            w, _ = so.proximal_sca_wmmse(eta=float(eta))
            m = so.metrics(w)
            o[j] = (m["rate"], m["U_J"], m["U_Jeq"], float(np.mean(m["rmse_J"])))
        R[f"Q{Q}"] = o
        R[f"Q{Q}_logdet_prior"] = float(torch.logdet(so.j_prior()))
    return R


def _worker(seed):
    f = os.path.join(OUTDIR, f"seed_{seed:05d}.npz")
    if os.path.exists(f):
        return seed, 0.0
    t0 = time.time()
    R = run_seed(seed)
    np.savez(f + ".tmp.npz", **R)
    os.replace(f + ".tmp.npz", f)
    return seed, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=200)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    from multiprocessing import Pool
    os.makedirs(OUTDIR, exist_ok=True)
    todo = [s for s in range(a.n_mc)
            if not os.path.exists(os.path.join(OUTDIR, f"seed_{s:05d}.npz"))]
    print(f"{len(todo)} to run", flush=True)
    t0 = time.time()
    with Pool(a.workers, maxtasksperchild=8) as pool:
        for n, (seed, dt) in enumerate(pool.imap_unordered(_worker, todo), 1):
            if n % 10 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  {n}/{len(todo)} ({dt:.0f}s/seed); ~{el/n*(len(todo)-n)/60:.1f} min left",
                      flush=True)


if __name__ == "__main__":
    main()
