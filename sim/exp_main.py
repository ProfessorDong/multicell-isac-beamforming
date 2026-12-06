"""
exp_main.py -- the main Monte-Carlo study (Fig. 1 and the paired comparisons).

For every realization (seed) it computes, at 11 weights eta:
  * Algorithm 1 designed against the known-gain FIM J ("J-design") and against
    the nuisance-aware equivalent FIM J_eq ("Jeq-design"), each evaluated under
    J, J_eq and the receive-angle FIM J_rx;
  * the certified convex outer bound of Section IV-D;
and the baselines, each evaluated under J and J_eq:
  * heuristic power split (WMMSE at power gamma P plus a target-illuminating beam),
  * RZF blended with derivative steering,
  * time-sharing between the two single-function designs (rate AND sensing are
    mixed: during the sensing slot the sensing-only beams still carry data),
  * the coordinated SDR design adapted from Babu et al. (SINR floor sweep).

Each realization is written to results/main/seed_XXXXX.npz as soon as it
finishes, so an interrupted run resumes where it stopped.

    python -m sim.exp_main --n_mc 1000 --workers 18
    python -m sim.exp_main --merge
"""
import argparse
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
OUTDIR = os.path.join(RESULTS, "main")

ETAS = np.linspace(0.0, 1.0, 11)
GAMMAS = np.linspace(0.0, 1.0, 11)
TAUS = np.linspace(0.0, 1.0, 21)


# --------------------------------------------------------------------------
#  Baselines (all at full per-BS power)
# --------------------------------------------------------------------------
def _scale_to_power(so, w):
    import torch
    for b in range(so.B):
        tot = sum(float(torch.sum(torch.abs(w[b][k]) ** 2)) for k in range(so.K))
        if tot > 0:
            s = (so.P / tot) ** 0.5
            for k in range(so.K):
                w[b][k] = w[b][k] * s
    return w


def heuristic_split(so, gamma, w_comm_cache):
    """WMMSE beams at power gamma*P plus a common beam toward the targets carrying
    the remaining (1 - gamma)*P; the sum is rescaled to exactly P per BS."""
    import torch
    P0 = so.P
    key = round(float(gamma), 6)
    if key not in w_comm_cache:
        if gamma > 0:
            so.P = gamma * P0
            w_c, _ = so.proximal_sca_wmmse(eta=1.0)
            so.P = P0
        else:
            w_c = {b: {k: torch.zeros(so.M, dtype=so.h[0][0].dtype) for k in range(so.K)}
                   for b in range(so.B)}
        w_comm_cache[key] = w_c
    w_c = w_comm_cache[key]
    w = {}
    for b in range(so.B):
        sb = sum(so.a_vecs[b][q] for q in range(so.Q))
        sb = sb / torch.linalg.norm(sb) * ((1 - gamma) * P0) ** 0.5
        w[b] = {k: w_c[b][k] + sb / so.K ** 0.5 for k in range(so.K)}
    return _scale_to_power(so, w)


def rzf_steering(so, gamma):
    """Unit-norm RZF directions blended with the normalized sum of derivative
    beams, each blend renormalized, P/K per user."""
    import torch
    w = {}
    for b in range(so.B):
        H = torch.stack([so.h[b][b * so.K + k] for k in range(so.K)], dim=1)
        A = H @ H.conj().T + (so.sigma2 * so.K / so.P) * torch.eye(so.M, dtype=H.dtype)
        Wr = torch.linalg.solve(A, H)
        s = sum(so.da_vecs[b][q] / torch.linalg.norm(so.da_vecs[b][q]) for q in range(so.Q))
        s = s / torch.linalg.norm(s)
        w[b] = {}
        for k in range(so.K):
            c = Wr[:, k] / torch.linalg.norm(Wr[:, k])
            m = (1 - gamma) * c + gamma * s
            nm = torch.linalg.norm(m)
            m = c if nm < 1e-9 else m / nm
            w[b][k] = m * (so.P / so.K) ** 0.5
    return w


def time_share(so, w_co, w_so, tau):
    """Sensing-equivalent beam set of the time-shared design: R = tau R_co + (1-tau) R_so."""
    w = {}
    for b in range(so.B):
        w[b] = {}
        for k in range(so.K):
            w[b][k] = tau ** 0.5 * w_co[b][k]
            w[b][so.K + k] = (1 - tau) ** 0.5 * w_so[b][k]
    return w


def _evalJ(so, w):
    import torch
    return (float(torch.logdet(so.compute_fim(w))),
            float(torch.logdet(so.compute_fim(w, which="eq"))))


# --------------------------------------------------------------------------
#  One realization
# --------------------------------------------------------------------------
def run_seed(seed, with_babu=True, with_bound=True, sys_kw=None):
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from sim.isac_core import ISACSystem
    sys_kw = sys_kw or {}
    so = ISACSystem(seed=seed, **sys_kw)
    nE, Q = len(ETAS), so.Q
    R = {}

    def alloc(name, shape=(), fill=np.nan):
        R[name] = np.full((nE,) + shape, fill)

    designs = {}
    for tag, which in (("J", "full"), ("Jeq", "eq")):
        for f in ("rate", "U_J", "U_Jeq", "U_Jrx", "f_own", "iters", "stalled",
                  "converged", "n_backtrack", "n_trials", "rho_final", "t_total", "t_test"):
            alloc(f"{tag}_{f}")
        alloc(f"{tag}_rmse_J", (Q,)); alloc(f"{tag}_rmse_Jeq", (Q,))
        designs[tag] = []
        for j, eta in enumerate(ETAS):
            w, h = so.proximal_sca_wmmse(eta=float(eta), which=which)
            m = so.metrics(w)
            R[f"{tag}_rate"][j] = m["rate"]
            R[f"{tag}_U_J"][j], R[f"{tag}_U_Jeq"][j], R[f"{tag}_U_Jrx"][j] = \
                m["U_J"], m["U_Jeq"], m["U_Jrx"]
            R[f"{tag}_rmse_J"][j], R[f"{tag}_rmse_Jeq"][j] = m["rmse_J"], m["rmse_Jeq"]
            R[f"{tag}_f_own"][j] = h["objective"][-1]
            R[f"{tag}_iters"][j] = h["n_iter"]
            R[f"{tag}_stalled"][j] = float(h["stalled"])
            R[f"{tag}_converged"][j] = float(h["converged"])
            R[f"{tag}_n_backtrack"][j] = h["n_backtrack"]
            R[f"{tag}_n_trials"][j] = h["n_trials"]
            R[f"{tag}_rho_final"][j] = h["rho_final"]
            R[f"{tag}_t_total"][j] = h["t_total"]
            R[f"{tag}_t_test"][j] = h["t_test"]
            R[f"{tag}_pmax_excess"] = max(R.get(f"{tag}_pmax_excess", -np.inf),
                                          float(np.max(so.power(w) - so.P)))
            designs[tag].append(w)

    # heuristic split and RZF
    cache = {}
    for name, fn in (("heur", lambda g: heuristic_split(so, g, cache)),
                     ("rzf", lambda g: rzf_steering(so, g))):
        out = np.full((len(GAMMAS), 3), np.nan)
        for i, g in enumerate(GAMMAS):
            w = fn(float(g))
            out[i] = (so.compute_sum_rate(w),) + _evalJ(so, w)
        R[name] = out

    # time-sharing between the J-design endpoints
    w_so, w_co = designs["J"][0], designs["J"][-1]
    r_so, r_co = so.compute_sum_rate(w_so), so.compute_sum_rate(w_co)
    ts = np.full((len(TAUS), 3), np.nan)
    for i, tau in enumerate(TAUS):
        w = time_share(so, w_co, w_so, float(tau))
        ts[i] = (tau * r_co + (1 - tau) * r_so,) + _evalJ(so, w)
    R["ts"] = ts

    # certified convex outer bound
    if with_bound:
        from sim.bounds import ConvexBound
        cb = ConvexBound(so)
        R["U_cert"] = np.full(nE, np.nan); R["F_primal"] = np.full(nE, np.nan)
        st = []
        R["t_bound"] = np.full(nE, np.nan)
        for j, eta in enumerate(ETAS):
            t0 = time.perf_counter()
            U, Fp, s_ = cb.bound(float(eta), w_fallback=designs["J"][j])
            R["U_cert"][j], R["F_primal"][j] = U, Fp
            R["t_bound"][j] = time.perf_counter() - t0
            st.append(s_)
        R["bound_status"] = np.array(st)

    # coordinated SDR baseline (D-optimal variant, SINR floor sweep)
    if with_babu:
        from sim import baseline_babu as bb
        n_pts = 9
        out = np.full((n_pts, 4), np.nan)
        gmax = bb.gamma_max(so, criterion="logdet")
        if np.isfinite(gmax):
            for i, g in enumerate(np.linspace(gmax - 24.0, gmax - 1.0, n_pts)):
                so._babu_last_w = None
                rr, ss, stt, ratio, mns, dp = bb.babu_point(so, 10 ** (g / 10),
                                                            criterion="logdet")
                if np.isfinite(rr) and so._babu_last_w is not None:
                    out[i] = (rr,) + _evalJ(so, so._babu_last_w) + (g,)
        R["babu"] = out
        R["babu_gmax_db"] = gmax
    return R


def _worker(args):
    seed, kw = args
    f = os.path.join(OUTDIR, f"seed_{seed:05d}.npz")
    if os.path.exists(f):
        return seed, "cached"
    t0 = time.time()
    R = run_seed(seed, **kw)
    R["wall"] = time.time() - t0
    np.savez(f + ".tmp.npz", **R)
    os.replace(f + ".tmp.npz", f)
    return seed, f"{R['wall']:.1f}s"


def launch(n_mc, workers, seed0=0, **kw):
    from multiprocessing import Pool
    os.makedirs(OUTDIR, exist_ok=True)
    todo = [(s, kw) for s in range(seed0, seed0 + n_mc)
            if not os.path.exists(os.path.join(OUTDIR, f"seed_{s:05d}.npz"))]
    print(f"{len(todo)} realizations to run", flush=True)
    t0 = time.time()
    with Pool(workers, maxtasksperchild=8) as pool:
        for n, (seed, msg) in enumerate(pool.imap_unordered(_worker, todo), 1):
            if n % 10 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  {n}/{len(todo)} seed {seed} ({msg}); {el/60:.1f} min elapsed, "
                      f"~{el/n*(len(todo)-n)/60:.1f} min left", flush=True)


def load_all(n_mc=None):
    files = sorted(f for f in os.listdir(OUTDIR) if f.startswith("seed_") and f.endswith(".npz")
                   and ".tmp" not in f)
    if n_mc is not None:
        files = files[:n_mc]
    data = [dict(np.load(os.path.join(OUTDIR, f), allow_pickle=True)) for f in files]
    keys = data[0].keys()
    out = {}
    for k in keys:
        try:
            out[k] = np.stack([d[k] for d in data])
        except Exception:
            out[k] = [d[k] for d in data]
    out["seeds"] = np.array([int(f[5:10]) for f in files])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=1000)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--no_babu", action="store_true")
    ap.add_argument("--no_bound", action="store_true")
    a = ap.parse_args()
    launch(a.n_mc, a.workers, seed0=a.seed0, with_babu=not a.no_babu,
           with_bound=not a.no_bound)


if __name__ == "__main__":
    main()
