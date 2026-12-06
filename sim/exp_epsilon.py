"""
exp_epsilon.py -- does the weighted sum miss efficient points?  (Remark 1)

For each realization:
  * the epsilon-constrained variant of Algorithm 1 (sim/eps_constrained.py) at
    9 sensing levels, each from n_starts starts;
  * weighted-sum sweeps of Algorithm 1 at 11 and at 101 weights eta;
  * a dominance check with tolerance tol.  An epsilon-constrained point is
    "dominated" if some computed point is at least as good, up to tol, in both
    utilities and better by more than tol in one.  A point that is not
    dominated is "below the hull" if it lies more than tol below the upper
    concave hull of the weighted-sum points.  Also counted: weighted-sum points
    that an epsilon-constrained point dominates by more than tol.

Results go to results/eps_constrained/seed{N}_starts{S}.npz (epsilon sweep and
11-point weighted sum) and seed{N}_wsdense.npz (101-point weighted sum); both are
reused when present, so the check can be repeated without re-solving.

    python -m sim.exp_epsilon --seeds 7 13 21 42 99 --starts 6
    python -m sim.exp_epsilon --seeds 42 --starts 16
"""
import argparse
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results", "eps_constrained")
TOLS = (1e-9, 1e-3, 1e-2)


def _ws_sweep(so, etas):
    pts = []
    for eta in etas:
        w, _ = so.proximal_sca_wmmse(eta=float(eta))
        pts.append((so.compute_sum_rate(w), so.sensing_utility(w)[0]))
    return np.array(pts)


def compute(seed, n_starts):
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from sim.isac_core import ISACSystem
    from sim import eps_constrained as ec
    so = None
    f_eps = os.path.join(OUTDIR, f"seed{seed}_starts{n_starts}.npz")
    if not os.path.exists(f_eps):
        so = ISACSystem(seed=seed)
        out = ec.sweep(so, n_eps=9, n_starts=n_starts, seed=seed, verbose=False)
        ws = _ws_sweep(so, np.linspace(0.0, 1.0, 11))
        np.savez(f_eps, all_points=out["all_points"], frontier=out["frontier"], ws=ws,
                 rows=out["rows"], s_min=out["s_min"], s_max=out["s_max"])
    f_dense = os.path.join(OUTDIR, f"seed{seed}_wsdense.npz")
    if not os.path.exists(f_dense):
        so = so or ISACSystem(seed=seed)
        np.savez(f_dense, ws=_ws_sweep(so, np.linspace(0.0, 1.0, 101)))
    z = np.load(f_eps, allow_pickle=True)
    return (np.asarray(z["all_points"]), np.asarray(z["ws"]),
            np.asarray(np.load(f_dense)["ws"]))


def check(E, Wref, tol):
    """(points below the hull as (rate, sensing, gap), # weighted-sum points dominated)."""
    from sim.eps_constrained import upper_hull
    allp = np.vstack([E, Wref])
    H = upper_hull(Wref)

    def hull_y(x):
        for i in range(len(H) - 1):
            if H[i, 0] - 1e-12 <= x <= H[i + 1, 0] + 1e-12:
                t = (x - H[i, 0]) / max(H[i + 1, 0] - H[i, 0], 1e-15)
                return H[i, 1] + t * (H[i + 1, 1] - H[i, 1])
        return -np.inf

    below = []
    for p in E:
        if np.any(np.all(allp >= p - tol, axis=1) & np.any(allp > p + tol, axis=1)):
            continue
        if H[:, 0].min() - 1e-9 <= p[0] <= H[:, 0].max() + 1e-9:
            g = hull_y(p[0]) - p[1]
            if g > tol:
                below.append((p[0], p[1], g))
    ws_dom = sum(int(np.any(np.all(E >= p, axis=1) & np.any(E > p + tol, axis=1)))
                 for p in Wref)
    return below, ws_dom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 13, 21, 42, 99])
    ap.add_argument("--starts", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    for seed in a.seeds:
        t0 = time.time()
        E, W11, W101 = compute(seed, a.starts)
        print(f"seed {seed}, {a.starts} starts, {len(E)} epsilon-constrained points "
              f"({time.time() - t0:.0f} s)", flush=True)
        for lab, Wref in (("WS11", W11), ("WS101", W101)):
            for tol in TOLS:
                below, wd = check(E, Wref, tol)
                mx = max((b[2] for b in below), default=0.0)
                print(f"  {lab:5s} tol {tol:g}: below hull {len(below)} (max {mx:.4f}) | "
                      f"weighted-sum points dominated: {wd}", flush=True)


if __name__ == "__main__":
    main()
