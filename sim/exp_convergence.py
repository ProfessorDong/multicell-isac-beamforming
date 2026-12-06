"""
exp_convergence.py: convergence, cost of the certified proximal parameter,
and stationarity of the returned designs.

Algorithm 1 is re-implemented here with timers around each of its steps (the
iteration itself is the one in isac_core, step for step), and run in three
variants from the same MRT start:
  adaptive : Algorithm 1, rho_0 = 0.1, acceptance test f(w+) >= g(w+; w, rho),
             rho doubled on failure and carried forward;
  fixed    : rho = 0.1 throughout and every trial accepted (no test);
  fixed_hi : rho = RHO_HI throughout and every trial accepted (no test), RHO_HI
             being eight times the largest rho that any adaptive run under J
             accepted (0.8, here and in the main study).
Recorded per run: objective trace, iterations, decreasing steps, accepted rho,
number of trials and of failed tests, and the time spent in each step.  The
fixed variants never evaluate the test, so their failed-test count is zero by
construction, not a measurement; their decreasing steps are measured.  Steps:
  aux  - MMSE receivers and weights,       grad - FIM inverse and sensing gradient,
  eig  - per-BS eigendecomposition,        upd  - closed-form update with bisection,
  f    - objective at the trial point (needed by the stopping rule anyway),
  g    - surrogate at the trial point (the only cost of the certificate).
For the adaptive runs the first-order residual
    R_1(w) = || Proj_W(w + grad_R f(w)) - w ||,  grad_R f = 2 df/dw^*,
is evaluated at the returned design, and on CONT_SEEDS realizations the run is
continued to N_CONT iterations without the stopping rule.  The convex bound of
bounds.py is also timed at every eta, so that both run times are measured with
one process per core.  The times in the paper come from 8 workers pinned to one
thread of each performance core of an Intel Core i7-12700KF, nothing else running:

    taskset -c 0,2,4,6,8,10,12,14 python -m sim.exp_convergence --n_mc 100 --workers 8
"""
import argparse
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results", "convergence")
ETAS = np.linspace(0.0, 1.0, 11)
RHO_HI = 6.4
CONT_SEEDS = 20
N_CONT = 400
LOG2E = 1.0 / np.log(2.0)
STEPS = ("aux", "grad", "eig", "upd", "f", "g")


def run_alg(so, eta, variant, w_init=None, rho0=None, max_iter=300, stop=True):
    import torch
    pc = time.perf_counter
    KT = so.B * so.K
    alpha = torch.ones(KT, dtype=torch.float64)
    rho = (0.1 if variant != "fixed_hi" else RHO_HI) if rho0 is None else rho0
    w = so.init_beamformers() if w_init is None else \
        {b: {k: w_init[b][k].clone() for k in w_init[b]} for b in w_init}
    T = dict.fromkeys(STEPS, 0.0)
    u_sen, J = so.sensing_utility(w)
    f = eta * so.compute_sum_rate(w) + (1 - eta) * u_sen
    trace, n_trials, n_fail, n_dec = [f], 0, 0, 0
    prev = None
    for it in range(max_iter):
        t0 = pc(); u, v = so.wmmse_update(w); t1 = pc(); T["aux"] += t1 - t0
        q = so.sensing_gradient(w, torch.linalg.inv(J)); t2 = pc(); T["grad"] += t2 - t1
        prep = so._prep_update(w, u, v, alpha, q); t3 = pc(); T["eig"] += t3 - t2
        for _ in range(60):
            t4 = pc()
            w_new = so._bf_update_fast(prep, eta * LOG2E, 1.0 - eta, rho)
            t5 = pc(); T["upd"] += t5 - t4
            n_trials += 1
            r_new = so.compute_sum_rate(w_new, alpha)
            s_new, J_new = so.sensing_utility(w_new)
            f_new = eta * r_new + (1 - eta) * s_new
            t6 = pc(); T["f"] += t6 - t5
            if variant != "adaptive":
                break
            d_re, d_sq = 0.0, 0.0
            for b in range(so.B):
                for k in range(so.K):
                    dk = w_new[b][k] - w[b][k]
                    d_re += 2.0 * float(torch.real(torch.vdot(q[b][k], dk)))
                    d_sq += float(torch.sum(torch.abs(dk) ** 2))
            g_new = (eta * LOG2E * so._uhat_com_nat(w_new, u, v, alpha)
                     + (1 - eta) * (u_sen + d_re) - rho * d_sq)
            T["g"] += pc() - t6
            if f_new >= g_new - 1e-10 * max(1.0, abs(g_new)):
                break
            rho *= 2.0
            n_fail += 1
        if f_new < f - 1e-12 * max(1.0, abs(f)):
            n_dec += 1
        w, J, u_sen, f = w_new, J_new, s_new, f_new
        trace.append(f)
        if stop and prev is not None and abs(f - prev) <= so.tol * max(1.0, abs(prev)):
            break
        prev = f
    return w, dict(trace=np.array(trace), n_iter=len(trace) - 1, n_trials=n_trials,
                   n_fail=n_fail, n_dec=n_dec, rho=rho, T=np.array([T[s] for s in STEPS]),
                   rate=r_new, sens=u_sen)


def residual(so, w, eta):
    """R_1 = || Proj_W(w + 2 df/dw^*) - w || and its value relative to ||w||."""
    import torch
    KT = so.B * so.K
    u, v = so.wmmse_update(w)
    J = so.compute_fim(w)
    q = so.sensing_gradient(w, torch.linalg.inv(J))
    ut = torch.stack([u[g] for g in range(KT)])
    vt = torch.stack([v[g] for g in range(KT)]).real
    cg = vt * torch.abs(ut) ** 2
    num, nw = 0.0, 0.0
    for b in range(so.B):
        H = torch.stack([so.h[b][g] for g in range(KT)], dim=1)            # (M, KT) columns h
        S = (H * cg[None, :]) @ H.conj().T
        Wb = so._Wc(w, b)
        gl = torch.arange(b * so.K, (b + 1) * so.K)
        r = H[:, gl] * (vt[gl] * ut[gl])[None, :]
        Q = torch.stack([q[b][k] for k in range(so.K)], dim=1)
        grad = 2.0 * (eta * LOG2E * (r - S @ Wb) + (1 - eta) * Q)
        Y = Wb + grad
        p = float(torch.sum(torch.abs(Y) ** 2))
        if p > so.P:
            Y = Y * (so.P / p) ** 0.5
        num += float(torch.sum(torch.abs(Y - Wb) ** 2))
        nw += float(torch.sum(torch.abs(Wb) ** 2))
    return num ** 0.5, (num / nw) ** 0.5


def run_seed(seed):
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from sim.isac_core import ISACSystem
    from sim.bounds import ConvexBound
    so = ISACSystem(seed=seed)
    R = {}
    cb = ConvexBound(so)
    R["t_bound"] = np.full(len(ETAS), np.nan)
    for j, eta in enumerate(ETAS):
        t0 = time.perf_counter()
        cb.bound(float(eta))
        R["t_bound"][j] = time.perf_counter() - t0
    for j, eta in enumerate(ETAS):
        eta = float(eta)
        for var in ("adaptive", "fixed", "fixed_hi"):
            t0 = time.perf_counter()
            w, h = run_alg(so, eta, var)
            tt = time.perf_counter() - t0
            tag = f"e{j}_{var}"
            R[tag + "_trace"] = h["trace"]
            R[tag + "_stats"] = np.array([h["n_iter"], h["n_trials"], h["n_fail"], h["n_dec"],
                                          h["rho"], tt, h["trace"][-1], h["rate"], h["sens"]])
            R[tag + "_T"] = h["T"]
            if var == "adaptive":
                R[tag + "_res"] = np.array(residual(so, w, eta))
                if seed < CONT_SEEDS:
                    w2, h2 = run_alg(so, eta, "adaptive", w_init=w, rho0=h["rho"],
                                     max_iter=N_CONT - h["n_iter"], stop=False)
                    R[tag + "_cont"] = np.array(
                        list(residual(so, w2, eta))
                        + [h2["trace"][-1] - h["trace"][-1], h2["rate"] - h["rate"],
                           h2["sens"] - h["sens"], h2["n_dec"]])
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
    ap.add_argument("--n_mc", type=int, default=100)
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
