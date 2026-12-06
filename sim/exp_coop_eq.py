"""
exp_coop_eq.py -- the cooperation factorial with nuisance-aware designs.

exp_cooperation.py designs every cooperation level with the known-gain FIM J
and evaluates both J and J_eq.  Here every level is designed with J_eq itself
(Algorithm 1 with the projected derivative beams), so that the gains and the
ranking of the levels can be compared with both designs optimized for the
metric they are judged by.

    python -m sim.exp_coop_eq --n_mc 200 --workers 4
"""
import argparse
import copy
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")
import numpy as np

from sim.exp_cooperation import ETAS, _masked_terms, _view, _eval

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results", "coop_eq")


def _design_eq(so, eta, h_design, terms, joint):
    if joint:
        v = copy.copy(so)
        v.h = h_design
        v._stack_channels()
        v.design_terms = terms
        w, _ = v.proximal_sca_wmmse(eta=eta, which="eq")
        return w
    w0 = {b: {k: (so.P / so.K) ** 0.5 * h_design[b][b * so.K + k]
                 / h_design[b][b * so.K + k].norm() for k in range(so.K)}
          for b in range(so.B)}
    w = {}
    for b in range(so.B):
        v = _view(so, b, h_design, terms)
        wb, _ = v.proximal_sca_wmmse(eta=eta, w_init=w0, which="eq")
        w[b] = wb[b]
    return w


def run_seed(seed):
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from sim.isac_core import ISACSystem
    so = ISACSystem(seed=seed)
    allT = so.terms
    monoT = _masked_terms(so, lambda b, t, i: bool(t["mono"][i]))
    biT = _masked_terms(so, lambda b, t, i: not bool(t["mono"][i]))
    R = {}
    levels = {"full": (True, allT), "cobf": (True, monoT),
              "fusion": (False, allT), "none": (False, monoT), "mode_bi": (True, biT)}
    for name, (joint, T) in levels.items():
        out = np.full((len(ETAS), 3), np.nan)
        for j, eta in enumerate(ETAS):
            out[j] = _eval(so, _design_eq(so, float(eta), so.h, T, joint), T)
        R[name] = out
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
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from multiprocessing import Pool
    os.makedirs(OUTDIR, exist_ok=True)
    todo = [s for s in range(a.n_mc)
            if not os.path.exists(os.path.join(OUTDIR, f"seed_{s:05d}.npz"))]
    print(f"{len(todo)} to run", flush=True)
    t0 = time.time()
    with Pool(a.workers, maxtasksperchild=8) as pool:
        for n, (seed, dt) in enumerate(pool.imap_unordered(_worker, todo), 1):
            el = time.time() - t0
            if n % 5 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} ({dt:.0f}s/seed); ~{el/n*(len(todo)-n)/60:.1f} min left",
                      flush=True)


if __name__ == "__main__":
    main()
