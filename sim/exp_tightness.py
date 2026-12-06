"""
exp_tightness.py -- how tight is the convex outer bound, and where does it loosen?

Sweeps the per-BS power P_b (noise-limited -> interference-limited) and the
inter-site distance (strong -> weak inter-cell coupling).  At each point:
  f_alg   : Algorithm 1 from the MRT start (the paper's design),
  f_best  : best of the MRT start and N_START random starts (a sharper lower
            bound on the optimum, which separates algorithmic suboptimality
            from relaxation looseness),
  U_cert  : the certified bound of Section IV-D,
  INR     : mean interference-to-noise ratio of the users at the design, and
  if_gap  : sum_k [log2(1 + |h^H w|^2/sigma^2) - log2(1 + SINR_k)] at the
            design, i.e. how much the interference-free relaxation over-credits
            the design itself.

    python -m sim.exp_tightness --n_mc 50 --workers 16
"""
import argparse
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results", "tightness")
P_LIST = [20.0, 30.0, 40.0, 50.0]
ISD_LIST = [250.0, 500.0, 1000.0]
ETAS = [0.0, 0.5, 1.0]
N_START = 4


def run_seed(seed):
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from sim.isac_core import ISACSystem
    from sim.bounds import ConvexBound
    R = {}
    for P in P_LIST:
        for isd in ISD_LIST:
            so = ISACSystem(seed=seed, P_dBm=P, isd=isd)
            rng = np.random.default_rng(40_000 + seed)
            cb = ConvexBound(so)
            out = np.full((len(ETAS), 7), np.nan)
            for j, eta in enumerate(ETAS):
                f = lambda w: eta * so.compute_sum_rate(w) + (1 - eta) * so.sensing_utility(w)[0]
                w0, _ = so.proximal_sca_wmmse(eta=eta)
                f0 = f(w0)
                fb, wb = f0, w0
                for _ in range(N_START):
                    wi, _ = so.proximal_sca_wmmse(eta=eta, w_init=so.random_beamformers(rng))
                    fi = f(wi)
                    if fi > fb:
                        fb, wb = fi, wi
                U, Fp, st = cb.bound(eta, w_fallback=w0)
                des, tot = so._desired_total(w0)
                pd = torch.abs(des) ** 2
                inr = float(torch.mean((tot - pd - so.sigma2) / so.sigma2))
                ifg = float(torch.sum(torch.log2(1 + pd / so.sigma2)
                                      - torch.log2(1 + pd / (tot - pd))))
                out[j] = (f0, fb, U, Fp, inr, ifg, so.compute_sum_rate(w0))
            R[f"P{int(P)}_isd{int(isd)}"] = out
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
    ap.add_argument("--n_mc", type=int, default=50)
    ap.add_argument("--workers", type=int, default=16)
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
