"""
sdr_tight.py -- A tight semidefinite outer bound.

Why the existing bound is loose
-------------------------------
The earlier benchmark removes interference and then applies a FIRST-ORDER
TANGENT to both the rate and the log-determinant, expanded about an MRT
reference point. The resulting looseness is therefore not primarily a
rank-relaxation effect, and the measurements confirm it: on ray-traced
DeepMIMO channels the tangent bound reaches roughly 23600 against an
achievable objective near 44.

The mechanism is the rate tangent. For user g the linearization contributes

    log2(1 + x_ref) + (sig_g - ref_g) / (ln2 * (sigma^2 + ref_g)),

so a user that sits in a deep fade at the MRT reference has ref_g near zero, the
slope becomes 1 / (ln2 * sigma^2), and the bound grows LINEARLY in that user's
signal power instead of logarithmically. Rayleigh channels rarely trigger this;
the far larger dynamic range of ray-traced channels does.

The fix
-------
No linearization is needed, because both terms are already concave in the lifted
variables. With interference dropped,

    R_g(W) = log2( 1 + tr(H_g W_g) / sigma^2 )

is a logarithm of an affine function of W, hence concave, and

    U_sen(W) = log det( J(W) ),   J affine in W,

is concave on the positive semidefinite cone. So

    maximize    eta * sum_g R_g(W) + (1 - eta) * log det J(W)
    subject to  W_{b,k} >= 0,  sum_k tr(W_{b,k}) <= P_b

is a genuine convex program whose optimum is still a valid outer bound: dropping
interference can only raise each rate, and relaxing the rank-one constraint can
only enlarge the feasible set. It is tighter than the tangent bound because
nothing beyond those two relaxations is given away.

Run with:  python -m sim.sdr_tight --n_mc 20
"""

import argparse
import os

# Thread limits MUST be set before numpy, cvxpy and the solver backends are
# imported.  Each worker otherwise spawns its own pool: measured 21 threads per
# process, so 18 workers placed 378 threads on 20 cores, drove the load average
# to 138 and burned 22 percent of CPU in system time.  CLARABEL is Rust-based
# and ignores OMP_NUM_THREADS, hence RAYON_NUM_THREADS as well.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import time

import numpy as np


def tight_sdr_point(sys_obj, eta, solver=None, verbose=False, return_W=False):
    """
    Solve the concave outer bound at one eta.

    Returns (objective, rate_ub, sens_ub) with the objective in the same units
    as the proposed algorithm (rate in bit/s/Hz, sensing in nats).
    """
    import cvxpy as cp
    from sim.fim import fim_bilinear_terms
    from sim.config import build_j_prior

    B, K, M, Q = sys_obj.B, sys_obj.K, sys_obj.M, sys_obj.Q
    sigma2 = sys_obj.sigma2
    P = sys_obj.P
    dim = 2 * Q

    h = {b: {g: sys_obj.h[b][g].detach().cpu().numpy() for g in range(B * K)}
         for b in range(B)}
    sc = {"beta": sys_obj.beta,
          "a": {b: {q: sys_obj.a_vecs[b][q].detach().cpu().numpy()
                    for q in range(Q)} for b in range(B)},
          "dot_a": {b: {q: sys_obj.da_vecs[b][q].detach().cpu().numpy()
                        for q in range(Q)} for b in range(B)},
          "D": {b: {q: sys_obj.D_mats[b][q].detach().cpu().numpy()
                    for q in range(Q)} for b in range(B)},
          "G": {b: {q: sys_obj.G_mats[b][q].detach().cpu().numpy()
                    for q in range(Q)} for b in range(B)}}

    class _Cfg:
        pass
    cfg = _Cfg()
    cfg.B, cfg.Q, cfg.sigma_r_sq = B, Q, sys_obj.sigma_r2
    terms = fim_bilinear_terms(cfg, sc)

    W = {b: {k: cp.Variable((M, M), hermitian=True) for k in range(K)}
         for b in range(B)}
    cons = []
    for b in range(B):
        for k in range(K):
            cons.append(W[b][k] >> 0)
        cons.append(cp.sum([cp.real(cp.trace(W[b][k])) for k in range(K)]) <= P)

    # Interference-free rate: concave in W, no tangent.
    rate_terms = []
    for g in range(B * K):
        b_g, k_g = g // K, g % K
        H = np.outer(h[b_g][g], h[b_g][g].conj())
        sig = cp.real(cp.trace(H @ W[b_g][k_g]))
        rate_terms.append(cp.log1p(sig / sigma2) / np.log(2.0))
    rate_expr = cp.sum(rate_terms)

    # J(W) is affine in W; log_det is concave on the PSD cone.
    Jp = build_j_prior(Q, sys_obj.prior_sigma_p)
    J = cp.Constant(Jp)
    for t in terms:
        bb, q, c, Psi, GtG = t["b"], t["q"], t["c"], t["Psi"], t["GtG"]
        sq = cp.sum([cp.real(cp.trace(Psi @ W[bb][k])) for k in range(K)])
        E = np.zeros((dim, dim))
        E[2 * q:2 * q + 2, 2 * q:2 * q + 2] = GtG
        J = J + c * sq * cp.Constant(E)
    sens_expr = cp.log_det(J)

    prob = cp.Problem(cp.Maximize(eta * rate_expr + (1 - eta) * sens_expr), cons)

    # Solver policy.  CLARABEL is an interior-point method and is tried first
    # because the first-order solver SCS returns primal values on this log-det
    # cone that are inaccurate enough to UNDERSHOOT the true optimum: over 200
    # realizations SCS produced 36 apparent violations of a mathematically valid
    # bound, the worst by 0.909, every one of which became a positive slack under
    # CLARABEL.  CLARABEL in turn fails outright on a minority of instances, so a
    # fallback chain is used and the solver actually used is reported.  An
    # approximate primal value is not automatically a certified bound, so the
    # caller must check the status.
    chain = [solver] if solver is not None else [cp.CLARABEL, cp.SCS]
    for sv in chain:
        try:
            prob.solve(solver=sv, verbose=verbose)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:
            # CLARABEL is Rust-based and raises pyo3 PanicException (e.g.
            # "SVD error: SVD(1)") on ill-conditioned instances.  PanicException
            # derives from BaseException, NOT Exception, so a plain
            # `except Exception` lets it escape; inside a multiprocessing Pool
            # that kills the worker and deadlocks the parent, which is what
            # stalled two 1000-seed runs at the same tail point.
            continue
        if (W[0][0].value is not None
                and prob.status in ("optimal", "optimal_inaccurate")):
            out = (float(prob.value), float(rate_expr.value),
                   float(sens_expr.value), str(sv))
            if return_W:
                Wv = {b: {k: np.asarray(W[b][k].value) for k in range(K)}
                      for b in range(B)}
                return out + (Wv, str(prob.status))
            return out
    return (np.nan, np.nan, np.nan, "failed") + ((None, "failed") if return_W else ())


def _one_seed(args):
    """One Monte-Carlo realization: proposed objective, tight bound, tangent bound."""
    seed, n_eta, with_loose = args
    from sim.run_gpu import ISACSystem
    from sim.run_mc import sdr_pareto_point
    eta = np.linspace(0, 1, n_eta)
    so = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed, rho=0.1, max_iter=50)
    p_, t_, l_, sv_ = [], [], [], []
    for e in eta:
        w, _ = so.proximal_sca_wmmse(eta=float(e))
        r = float(so.compute_sum_rate(w))
        u, _ = so.sensing_utility(w)
        p_.append(e * r + (1 - e) * u)
        _v = tight_sdr_point(so, float(e))
        t_.append(_v[0]); sv_.append(_v[3])
        l_.append(sdr_pareto_point(so, float(e))[0] if with_loose else np.nan)
    return seed, np.array(p_), np.array(t_), np.array(l_), np.array(sv_, dtype=object)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=20)
    ap.add_argument("--n_eta", type=int, default=11)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--with_loose", action="store_true")
    ap.add_argument("--restart", action="store_true",
                    help="ignore any existing checkpoint")
    a = ap.parse_args()
    os.environ.setdefault("ISAC_DEVICE", "cpu")

    from sim.run_gpu import ISACSystem
    from sim.run_mc import sdr_pareto_point
    from sim.stats import bootstrap_ci

    eta = np.linspace(0, 1, a.n_eta)
    tight = np.full((a.n_mc, a.n_eta), np.nan)
    loose = np.full((a.n_mc, a.n_eta), np.nan)
    prop = np.full((a.n_mc, a.n_eta), np.nan)

    # Incremental, resumable execution.  pool.map is all-or-nothing: an earlier
    # 1000-seed attempt was killed by the OOM watchdog after 1.5 hours and
    # produced nothing at all.  Results are therefore streamed with
    # imap_unordered and checkpointed to disk as they arrive, and completed
    # seeds are skipped on restart.  maxtasksperchild recycles workers so that
    # per-process memory does not grow without bound across hundreds of solves.
    from multiprocessing import Pool
    ck = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                      "sdr_tight_partial.npz")
    prop = np.full((a.n_mc, a.n_eta), np.nan)
    tight = np.full((a.n_mc, a.n_eta), np.nan)
    loose = np.full((a.n_mc, a.n_eta), np.nan)
    solvers = np.full((a.n_mc, a.n_eta), "", dtype=object)
    done = np.zeros(a.n_mc, dtype=bool)

    if os.path.exists(ck) and not a.restart:
        d = np.load(ck, allow_pickle=True)
        if d["prop"].shape == prop.shape:
            prop, tight, loose = d["prop"], d["tight"], d["loose"]
            solvers, done = d["solvers"], d["done"]
            print(f"resuming: {int(done.sum())}/{a.n_mc} seeds already computed",
                  flush=True)

    todo = [(seed, a.n_eta, a.with_loose) for seed in range(a.n_mc)
            if not done[seed]]
    if todo:
        t0 = time.time()
        n0 = int(done.sum())
        with Pool(a.workers, maxtasksperchild=8) as pool:
            for k, (seed, p_, t_, l_, sv_) in enumerate(
                    pool.imap_unordered(_one_seed, todo), start=1):
                prop[seed], tight[seed], loose[seed] = p_, t_, l_
                solvers[seed] = sv_
                done[seed] = True
                if k % 20 == 0 or k == len(todo):
                    np.savez(ck, prop=prop, tight=tight, loose=loose,
                             solvers=solvers, done=done)
                    el = time.time() - t0
                    rate = el / k
                    print(f"  {n0+k}/{a.n_mc} seeds  ({el:.0f}s elapsed, "
                          f"~{rate*(len(todo)-k):.0f}s remaining)", flush=True)
        np.savez(ck, prop=prop, tight=tight, loose=loose, solvers=solvers,
                 done=done)

    print(f"\n{'eta':>5} {'proposed':>10} {'tight bound':>12} {'tangent bound':>14} "
          f"{'tight gap':>10} {'tangent gap':>12}")
    for j in range(a.n_eta):
        p, t, l = np.nanmean(prop[:, j]), np.nanmean(tight[:, j]), np.nanmean(loose[:, j])
        print(f"{eta[j]:>5.2f} {p:>10.4f} {t:>12.4f} {l:>14.4f} "
              f"{t-p:>10.4f} {l-p:>12.4f}")
    sl = tight - prop
    fin = np.isfinite(sl)
    nviol = int(np.sum(sl[fin] < -1e-6))
    print(f"\nsolver used: " + ", ".join(
        f"{k}={int(np.sum(solvers==k))}" for k in np.unique(solvers)))
    print(f"points solved: {int(fin.sum())}/{sl.size}")
    print(f"bound violations: {nviol}   min slack {np.nanmin(sl[fin]):.3e}")
    print(f"bound valid on every solved point: {nviol == 0}")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                       "sdr_tight.npz")
    np.savez(out, eta=eta, tight=tight, loose=loose, prop=prop,
             solvers=solvers)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
