"""
exp_bound_eq.py -- certify the nuisance-aware designs.

For each realization and weight eta:
  f_eq(w_eq) : Algorithm 1 run on J_eq (projected derivative beams),
  f_eq(w_J)  : the known-gain design judged by J_eq,
  U_eq       : the certified bound of the convex J_eq relaxation
               (bounds_eq.ConvexBoundEq: LMI hypograph of d - |z|^2/v),
  U_J        : the certified bound of the known-gain relaxation, which also
               bounds the J_eq problem because J >= J_eq, but more loosely.

    python -m sim.exp_bound_eq --n_mc 50 --workers 4
"""
import argparse
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results", "bound_eq")
ETAS = np.linspace(0.0, 1.0, 11)


def run_seed(seed):
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from sim.isac_core import ISACSystem
    from sim.bounds import ConvexBound
    from sim.bounds_eq import ConvexBoundEq
    so = ISACSystem(seed=seed)
    cb, ce = ConvexBound(so), ConvexBoundEq(so)
    out = np.full((len(ETAS), 8), np.nan)
    st = []
    for j, eta in enumerate(ETAS):
        eta = float(eta)
        fE = lambda w: eta * so.compute_sum_rate(w) + (1 - eta) * so.sensing_utility(w, which="eq")[0]
        fJ = lambda w: eta * so.compute_sum_rate(w) + (1 - eta) * so.sensing_utility(w)[0]
        wJ, _ = so.proximal_sca_wmmse(eta=eta)
        wE, _ = so.proximal_sca_wmmse(eta=eta, which="eq")
        t0 = time.time()
        Ue, Fpe, ste = ce.bound(eta, w_fallback=wE)
        t1 = time.time()
        UJ, _, _ = cb.bound(eta, w_fallback=wJ)
        out[j] = (fE(wE), fE(wJ), fJ(wJ), Ue, Fpe, UJ, t1 - t0, so.compute_sum_rate(wE))
        st.append(str(ste))
    return {"res": out, "status": np.array(st)}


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
    ap.add_argument("--n_mc", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from multiprocessing import Pool
    os.makedirs(OUTDIR, exist_ok=True)
    todo = [s for s in range(a.n_mc)
            if not os.path.exists(os.path.join(OUTDIR, f"seed_{s:05d}.npz"))]
    print(f"{len(todo)} to run", flush=True)
    t0 = time.time()
    with Pool(a.workers, maxtasksperchild=4) as pool:
        for n, (seed, dt) in enumerate(pool.imap_unordered(_worker, todo), 1):
            el = time.time() - t0
            print(f"  {n}/{len(todo)} ({dt:.0f}s/seed); ~{el/n*(len(todo)-n)/60:.1f} min left",
                  flush=True)


if __name__ == "__main__":
    main()
