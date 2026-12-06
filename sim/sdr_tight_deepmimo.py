"""
sdr_tight_deepmimo.py -- Convex outer bound on ray-traced DeepMIMO channels.

Motivation
----------
The tangent bound of Section V-A is close to vacuous on ray-traced channels: it
reaches roughly 2.4e4 against an achievable objective near 44. The mechanism is
the rate tangent. For user g the linearization contributes

    log2(1 + x_ref) + (sig_g - ref_g) / (ln2 * (sigma^2 + ref_g)),

so a user sitting in a deep fade at the MRT reference has ref_g near zero, the
slope saturates at 1 / (ln2 * sigma^2), and the bound grows LINEARLY rather than
logarithmically in that user's signal power. Rayleigh channels rarely trigger
this; the far larger dynamic range of DeepMIMO O1_28 does, which is precisely why
the tangent bound degrades there and not on the synthetic channels.

This script recomputes the bound on the same ray-traced channels using the
linearization-free convex program of sim/sdr_tight.py, and reports the two side
by side so the improvement is attributable rather than asserted.

Only interior-point (CLARABEL) values are treated as certified, for the reason
documented in sim/sdr_tight.py: a first-order primal value that falls below the
achievable objective certifies nothing.

Run with:  python -m sim.sdr_tight_deepmimo --n_mc 100
"""

import argparse
import os

# Thread limits before numpy / cvxpy / solver backends are imported; see
# sim/sdr_tight.py for the measurement that motivates this.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")

import time

import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CK = os.path.join(RESULTS, "sdr_tight_deepmimo_partial.npz")


def _one_seed(args):
    """Proposed objective, convex bound and tangent bound for one realization."""
    seed, n_eta, h_np = args
    from sim.run_gpu import ISACSystem
    from sim.run_mc import _override_channels, sdr_pareto_point
    from sim.sdr_tight import tight_sdr_point

    eta = np.linspace(0, 1, n_eta)
    so = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed, rho=0.1,
                    max_iter=50)
    _override_channels(so, h_np)

    p_, t_, l_, sv_ = [], [], [], []
    for e in eta:
        w, _ = so.proximal_sca_wmmse(eta=float(e))
        r = float(so.compute_sum_rate(w))
        u, _ = so.sensing_utility(w)
        p_.append(e * r + (1 - e) * u)
        v = tight_sdr_point(so, float(e))
        t_.append(v[0])
        sv_.append(v[3])
        try:
            l_.append(sdr_pareto_point(so, float(e))[0])
        except BaseException:
            l_.append(np.nan)
    return (seed, np.array(p_), np.array(t_), np.array(l_),
            np.array(sv_, dtype=object))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=100)
    ap.add_argument("--n_eta", type=int, default=11)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--restart", action="store_true")
    a = ap.parse_args()

    import sys as _sys
    _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from deepmimo_adapter import get_deepmimo_channels

    print("loading DeepMIMO O1_28 ray-traced channels", flush=True)
    chans = {}
    for seed in range(a.n_mc):
        h, _ = get_deepmimo_channels(seed=seed, M=16, K_per_cell=4)
        chans[seed] = h
    print(f"loaded {len(chans)} realizations", flush=True)

    prop = np.full((a.n_mc, a.n_eta), np.nan)
    tight = np.full((a.n_mc, a.n_eta), np.nan)
    loose = np.full((a.n_mc, a.n_eta), np.nan)
    solvers = np.full((a.n_mc, a.n_eta), "", dtype=object)
    done = np.zeros(a.n_mc, dtype=bool)
    if os.path.exists(CK) and not a.restart:
        d = np.load(CK, allow_pickle=True)
        if d["prop"].shape == prop.shape:
            prop, tight, loose = d["prop"], d["tight"], d["loose"]
            solvers, done = d["solvers"], d["done"]
            print(f"resuming: {int(done.sum())}/{a.n_mc} done", flush=True)

    todo = [(s, a.n_eta, chans[s]) for s in range(a.n_mc) if not done[s]]
    if todo:
        from multiprocessing import Pool
        t0 = time.time()
        with Pool(a.workers, maxtasksperchild=4) as pool:
            for k, (seed, p_, t_, l_, sv_) in enumerate(
                    pool.imap_unordered(_one_seed, todo), start=1):
                prop[seed], tight[seed], loose[seed] = p_, t_, l_
                solvers[seed] = sv_
                done[seed] = True
                if k % 5 == 0 or k == len(todo):
                    np.savez(CK, prop=prop, tight=tight, loose=loose,
                             solvers=solvers, done=done)
                    el = time.time() - t0
                    print(f"  {int(done.sum())}/{a.n_mc}  ({el:.0f}s, "
                          f"~{el/k*(len(todo)-k):.0f}s left)", flush=True)
        np.savez(CK, prop=prop, tight=tight, loose=loose, solvers=solvers,
                 done=done)

    sl = tight - prop
    cert = np.isfinite(sl) & (solvers == "CLARABEL") & (sl >= -1e-6)
    np.savez(os.path.join(RESULTS, "sdr_tight_deepmimo.npz"),
             eta=np.linspace(0, 1, a.n_eta), tight=tight, loose=loose,
             prop=prop, solvers=solvers, done=done, certified=cert,
             tight_certified=np.where(cert, tight, np.nan))

    eta = np.linspace(0, 1, a.n_eta)
    import collections
    print("\nsolver usage:",
          dict(collections.Counter(solvers.ravel().tolist())))
    print(f"certified {int(cert.sum())}/{cert.size} points "
          f"({100*cert.sum()/max(cert.size,1):.1f}%)")
    print(f"\n{'eta':>5} {'proposed':>10} {'convex bound':>13} {'gap':>9} "
          f"{'tangent bound':>14} {'tangent gap':>12} {'n':>5}")
    for j in range(a.n_eta):
        m = cert[:, j]
        if m.sum() == 0:
            print(f"{eta[j]:>5.2f} {'--':>10} {'--':>13} {'--':>9}")
            continue
        pm = np.nanmean(prop[m, j])
        tm = np.nanmean(tight[m, j])
        lm = np.nanmean(loose[:, j])
        print(f"{eta[j]:>5.2f} {pm:>10.4f} {tm:>13.4f} {tm-pm:>9.4f} "
              f"{lm:>14.4g} {lm-np.nanmean(prop[:, j]):>12.4g} {int(m.sum()):>5d}")


if __name__ == "__main__":
    main()
