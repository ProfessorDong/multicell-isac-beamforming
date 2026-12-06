"""
baseline_babu.py: the coordinated multi-cell ISAC precoder of

    N. Babu, C. Masouros, C. B. Papadias and Y. C. Eldar, "Precoding for
    multi-cell ISAC: From coordinated beamforming to coordinated multipoint
    and bi-static sensing," IEEE Trans. Wireless Commun. 23(10), Oct. 2024,

implemented as a baseline for this paper's model.

What is taken from Babu et al.
------------------------------
Their block-level CoMP design, problem (P2), maximizes a weighted combination
of a sensing term and the minimum communication SINR subject to a per-BS power
budget, lifts w w^H to W >= 0 to convexify, bounds the sensing term by a Schur
complement, solves the result as an SDP, and recovers beamformers by an
eigendecomposition of the optimal W.  The lifting, the power budget, the SDP
and the eigendecomposition are used here, the last with a fallback that
preserves feasibility (see ``_extract``), and the Schur complement serves the
"crb" criterion of item 5.  The rest is adapted as follows.

What is deliberately changed, and why
-------------------------------------
1.  THE MODEL IS OURS, NOT THEIRS.  The FIM in the sensing objective is this
    paper's monostatic and bistatic FIM J, built by ``fim_bilinear_terms``
    (sim/fim.py) from the system's own geometry and link budget, with the same
    prior, power budget, channels and noise; it agrees to machine precision
    with ``ISACSystem.compute_fim``, which scores every design.  Running their
    design against their own sensing model would compare two models and two
    algorithms at once, and since the model is one of this paper's
    contributions that comparison would be rigged.  Holding the model fixed
    isolates the design method.

2.  PER-CELL ASSOCIATION.  Their CoMP mode has every BS serve every user
    (joint transmission).  Our system model associates each user with one BS,
    so their variable w_k in C^{JM} is replaced by our w_{b,k} in C^M.  Their
    bistatic inter-cell sensing, which distinguishes CoMP from their CBF mode,
    is kept and extended: they treat the departure angle of a bistatic echo as
    a nuisance parameter, so a bistatic link informs only the arrival angle,
    whereas our FIM also credits the departure angle and fuses the echoes of
    every receiving BS.

3.  PERFECT CSI.  Their delta = 0 case, which they state explicitly.  This
    paper assumes perfect CSI; comparing against their robust variant would
    charge them for robustness our model never asks for.

4.  THE SINR FLOOR IS SWEPT DIRECTLY, NOT THE WEIGHT rho.  Their objective is
    rho * f / NF_R + (1 - rho) * gamma / NF_C with normalization constants
    obtained by solving at rho = 1 and rho = 0, and the coupling between gamma
    and the interference makes (P2) nonconvex, which they handle by alternating
    optimization.  For a FIXED gamma the SINR constraints are linear in W and
    the whole problem is a single convex SDP.  Fixing gamma is the
    epsilon-constraint method: it reaches every (sensing, gamma) point that a
    weighted sum over rho reaches, and also those that a weighted sum misses
    where the tradeoff is nonconvex.  This is favourable to the baseline: it
    removes any dependence on their normalization heuristic and on the
    convergence of their alternating loop.

5.  SENSING SCALAR.  Their parameter is a scalar angle, for which "minimize the
    maximum CRB" and "maximize the minimum Fisher information" coincide.  Ours
    is a 2-D position, where they do not.  criterion="crb" takes their
    objective as stated in words, minimizing the maximum CRB, with
    CRB_q = tr([J^-1]_q), the paper's per-target position-error proxy.  It is
    rendered exactly, not approximated, by their Schur-complement device:

        U_q >= S_q J(W)^-1 S_q^T   <=>   [[U_q, S_q], [S_q^T, J(W)]] >= 0,

    with S_q the 2 x 2Q selector of target q, so minimizing max_q tr(U_q) is an
    SDP.  This variant makes the baseline A-optimal (per target) where our
    design is D-optimal.  The paper reports criterion="logdet", which gives the
    baseline our objective log det J(W), so that it is judged on the axis it
    optimizes.

The paper's baseline points come from sim/exp_main.py, which calls
``babu_point`` with criterion="logdet" on every realization.  A stand-alone
sweep runs with:  python -m sim.baseline_babu --n_mc 1000
"""

import argparse
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("ISAC_DEVICE", "cpu")

import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def _model(sys_obj):
    """Pull the channels and the bilinear FIM terms out of an ISACSystem."""
    from sim.fim import fim_bilinear_terms
    B, K, Q = sys_obj.B, sys_obj.K, sys_obj.Q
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
    return h, fim_bilinear_terms(cfg, sc)


def babu_point(sys_obj, gamma_min, solver=None, verbose=False, criterion="crb",
               tlim=20.0):
    """One point of the baseline curve, at SINR floor ``gamma_min`` (linear).

    Returns (sum_rate, logdet_J, status, rank_ratio, min_sinr, power_excess),
    the last three as described in ``_extract``.  Rate and sensing are
    evaluated on the RANK-ONE beamformers recovered from the SDP, using this
    paper's own rate and sensing functions, so they form an achievable point
    and not a bound.

    ``criterion`` selects the sensing objective: "crb" follows the objective
    Babu et al. state, minimizing the largest per-target CRB; "logdet" gives
    the baseline our own D-optimal criterion instead, so that it is not judged
    on an axis it was never optimizing.  The paper reports "logdet"
    (sim/exp_main.py).

    Everything is solved in NORMALIZED units.  In physical units the SINR
    constraints compare quantities of order sigma^2 = 2e-12 W against a
    covariance of order P = 10 W, a dynamic range of 5e12 across one constraint
    matrix; CLARABEL then returns status "optimal" on points whose lifted
    solution violates the SINR floor by 80 dB.  Scaling the covariance by P and
    the channel Gram by P/sigma^2 puts every coefficient near unity, and a
    feasibility check on the returned solution is applied regardless.
    """
    import cvxpy as cp
    from sim.config import build_j_prior

    B, K, M, Q = sys_obj.B, sys_obj.K, sys_obj.M, sys_obj.Q
    sigma2, P, dim = sys_obj.sigma2, sys_obj.P, 2 * Q
    sp2 = float(sys_obj.prior_sigma_p) ** 2
    h, terms = _model(sys_obj)

    # X = W / P, so the power budget is  sum_k tr(X_{b,k}) <= 1.
    X = {b: {k: cp.Variable((M, M), hermitian=True) for k in range(K)}
         for b in range(B)}
    cons = []
    for b in range(B):
        for k in range(K):
            cons.append(X[b][k] >> 0)
        cons.append(cp.sum([cp.real(cp.trace(X[b][k])) for k in range(K)]) <= 1.0)

    # (49c) SINR_g >= gamma, with the channel Gram carrying the P/sigma^2 scale
    # so that tr(A_g X) is an SNR and the noise term is exactly 1.
    A = {b: {g: (P / sigma2) * np.outer(h[b][g], h[b][g].conj())
             for g in range(B * K)} for b in range(B)}
    for g in range(B * K):
        bg, kg = g // K, g % K
        sig = cp.real(cp.trace(A[bg][g] @ X[bg][kg]))
        interf = [cp.real(cp.trace(A[b][g] @ X[b][j]))
                  for b in range(B) for j in range(K) if (b, j) != (bg, kg)]
        cons.append(sig >= gamma_min * (cp.sum(interf) + 1.0))

    # J normalized by the prior scale: Jn = sigma_p^2 * J, so Jn_prior = I.
    # A positive scaling of J leaves both argmin max_q CRB_q and argmax log det
    # unchanged, so this is a change of units only.
    Jn = cp.Constant(sp2 * build_j_prior(Q, sys_obj.prior_sigma_p))
    for t in terms:
        E = np.zeros((dim, dim))
        E[2 * t["q"]:2 * t["q"] + 2, 2 * t["q"]:2 * t["q"] + 2] = t["GtG"]
        sq = cp.sum([cp.real(cp.trace(t["Psi"] @ X[t["b"]][k])) for k in range(K)])
        Jn = Jn + (sp2 * P * t["c"]) * sq * cp.Constant(E)

    if criterion == "logdet":
        obj = cp.Maximize(cp.log_det(Jn))
    else:
        # criterion "crb": per-target CRB epigraph by their Schur-complement
        # device, (49a); minimize the largest.
        u = cp.Variable()
        for q in range(Q):
            S = np.zeros((2, dim))
            S[0, 2 * q], S[1, 2 * q + 1] = 1.0, 1.0
            U = cp.Variable((2, 2), symmetric=True)
            cons += [cp.bmat([[U, cp.Constant(S)],
                              [cp.Constant(S.T), Jn]]) >> 0,
                     cp.trace(U) <= u]
        obj = cp.Minimize(u)

    prob = cp.Problem(obj, cons)
    chain = [solver] if solver is not None else [cp.CLARABEL, cp.SCS]
    for sv in chain:
        try:
            # Near the feasibility boundary of the SINR floor these SDPs are
            # ill-conditioned and CLARABEL can run for minutes on a single
            # point.  A wall-clock cap keeps the sweep tractable; a capped
            # solve returns a non-optimal status and is treated as a failure,
            # never as a feasible point.
            kw = {"time_limit": float(tlim)} if sv is cp.CLARABEL else {}
            prob.solve(solver=sv, verbose=verbose, **kw)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:
            continue
        if prob.status in ("infeasible", "infeasible_inaccurate"):
            return (np.nan, np.nan, "infeasible", np.nan, np.nan, np.nan)
        if X[0][0].value is None or prob.status not in ("optimal", "optimal_inaccurate"):
            continue
        # Independent feasibility check on the LIFTED solution: a reported
        # "optimal" is not evidence that the SINR floor was met.
        Xv = {b: {k: np.asarray(X[b][k].value) for k in range(K)} for b in range(B)}
        worst = np.inf
        for g in range(B * K):
            bg, kg = g // K, g % K
            sig = np.real(np.trace(A[bg][g] @ Xv[bg][kg]))
            I = sum(np.real(np.trace(A[b][g] @ Xv[b][j]))
                    for b in range(B) for j in range(K) if (b, j) != (bg, kg))
            worst = min(worst, sig / (I + 1.0))
        if worst < 0.90 * gamma_min:          # 0.46 dB tolerance
            return (np.nan, np.nan, "violated", np.nan, np.nan, np.nan)
        Wv = {b: {k: P * Xv[b][k] for k in range(K)} for b in range(B)}
        r_, s_, ratio, mns, dp = _extract(sys_obj, Wv, K, B)
        return (r_, s_, str(prob.status), ratio, mns, dp)
    return (np.nan, np.nan, "failed", np.nan, np.nan, np.nan)


def _extract(sys_obj, W, K, B, fallback=True):
    """Rank-one recovery from the lifted covariances.

    Babu et al. recover the principal eigenvector (end of their Sec. III-A).
    That can destroy the very SINR constraint the covariance was built to
    satisfy: for W = diag(0.99, 0.01), h = e_2 and sigma^2 = 0.01 the relaxed
    SINR is 1 while the scaled principal eigenvector attains 0, even though a
    feasible rank-one point exists.  Retaining most of the trace is therefore
    no evidence of feasibility; in an earlier iteration of the system model,
    1.55 percent of the principal-eigenvector recoveries missed the floor.

    When the principal eigenvector keeps less than 99 percent of the intended
    signal power h^H W h, we fall back to

        w_hat = W h / sqrt(h^H W h),      h the intended user's channel,

    the rank-one construction of Liu et al. (IEEE Trans. Signal Process. 70,
    2022, Thm. 4, eqs. (47)-(48)) and of Hua et al. (IEEE Trans. Veh. Technol.
    72(8), 2023, eq. (34b)).  It satisfies |h^H w_hat|^2 = h^H W h exactly and
    w_hat w_hat^H <= W, the latter because
    W - w_hat w_hat^H = W^{1/2} (I - u u^H) W^{1/2} >= 0 for the unit vector
    u = W^{1/2} h / ||W^{1/2} h||.  It therefore preserves the intended signal
    power and cannot increase interference to any other user or any base
    station's transmit power, so it preserves feasibility of every relaxed SINR
    constraint.  Those designs move the remainder W - w_hat w_hat^H into a
    dedicated radar covariance; with data-only waveforms it is dropped, so the
    fallback does NOT preserve sensing information, which is re-evaluated on
    the recovered design like everything else.

    Also returns the worst per-beam ratio ||w_hat||^2 / tr(W) (lambda_max /
    tr(W) for the principal eigenvector) over the beams that carry power.  A
    ratio near one means the relaxation returned a rank-one solution and the
    recovery is lossless, so any shortfall of the baseline is a property of
    its formulation and not of the rounding.
    """
    import torch
    from sim.run_gpu import device
    w = {}
    ratio = 1.0
    for b in range(B):
        w[b] = {}
        for k in range(K):
            Wv = np.asarray(W[b][k])
            Wv = (Wv + Wv.conj().T) / 2.0
            ev, V = np.linalg.eigh(Wv)
            lam = max(float(ev[-1]), 0.0)
            cand = np.sqrt(lam) * V[:, -1]
            if fallback:
                hh = sys_obj.h[b][b * K + k].detach().cpu().numpy()
                hWh = float(np.real(hh.conj() @ Wv @ hh))
                sig_eig = abs(np.vdot(hh, cand)) ** 2
                if hWh > 0 and sig_eig < 0.99 * hWh:
                    cand = (Wv @ hh) / np.sqrt(hWh)
            tr = float(np.real(np.trace(Wv)))
            lam = float(np.vdot(cand, cand).real)
            if tr > 1e-3 * sys_obj.P:
                ratio = min(ratio, lam / tr)
            w[b][k] = torch.tensor(cand, device=device,
                                   dtype=sys_obj.h[0][0].dtype)
        # the extraction can only lower the per-BS power, but guard anyway
        tot = sum(float(torch.sum(torch.abs(w[b][k]) ** 2)) for k in range(K))
        if tot > sys_obj.P:
            s = np.sqrt(sys_obj.P / tot)
            for k in range(K):
                w[b][k] = w[b][k] * s
    sys_obj._babu_last_w = w          # recovered design, for other metrics
    sinr = sys_obj.compute_sinr(w).detach().cpu().numpy()
    pwr = max(sum(float(torch.sum(torch.abs(w[b][k]) ** 2)) for k in range(K))
              for b in range(B))
    return (float(sys_obj.compute_sum_rate(w)),
            float(sys_obj.sensing_utility(w)[0]), ratio,
            float(np.min(sinr)), float(pwr - sys_obj.P))


def _sinr_feasible(sys_obj, gamma_min, tlim=8.0):
    """Is the common SINR floor attainable at all?

    This does not involve the sensing objective, so it is tested on the
    constraints alone, a far cheaper problem than the full design SDP, which
    is what makes the bisection affordable.
    """
    import cvxpy as cp
    B, K, M = sys_obj.B, sys_obj.K, sys_obj.M
    sigma2, P = sys_obj.sigma2, sys_obj.P
    h, _ = _model(sys_obj)
    X = {b: {k: cp.Variable((M, M), hermitian=True) for k in range(K)}
         for b in range(B)}
    cons = []
    for b in range(B):
        for k in range(K):
            cons.append(X[b][k] >> 0)
        cons.append(cp.sum([cp.real(cp.trace(X[b][k])) for k in range(K)]) <= 1.0)
    A = {b: {g: (P / sigma2) * np.outer(h[b][g], h[b][g].conj())
             for g in range(B * K)} for b in range(B)}
    for g in range(B * K):
        bg, kg = g // K, g % K
        sig = cp.real(cp.trace(A[bg][g] @ X[bg][kg]))
        interf = [cp.real(cp.trace(A[b][g] @ X[b][j]))
                  for b in range(B) for j in range(K) if (b, j) != (bg, kg)]
        cons.append(sig >= gamma_min * (cp.sum(interf) + 1.0))
    try:
        cp.Problem(cp.Minimize(0), cons).solve(solver=cp.CLARABEL,
                                               time_limit=float(tlim))
    except BaseException:
        return False
    return X[0][0].value is not None


def gamma_max(sys_obj, criterion="logdet", lo_db=-30.0, hi_db=40.0, iters=7):
    """Largest feasible common SINR floor, by bisection in dB.

    A common SINR floor is infeasible above a level that depends on the
    realization, and that limit is what caps the sum rate the baseline can
    reach.  Sweeping a fixed grid would therefore compare different seeds at
    different points of their own feasible range; we sweep relative to this.
    Feasibility does not involve sensing, so ``criterion`` is not used.
    """
    lo, hi = lo_db, hi_db
    if not _sinr_feasible(sys_obj, 10 ** (lo / 10)):
        return np.nan
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _sinr_feasible(sys_obj, 10 ** (mid / 10)) else (lo, mid)
    return lo


def curve(sys_obj, n_pts=9, span_db=24.0, criterion="logdet"):
    """Baseline tradeoff curve for one realization.

    Returns (sensing, rate, gamma_db, rank_ratio, min_sinr, power_excess)
    arrays, swept from ``span_db`` below the feasibility limit to 1 dB below it.
    """
    gmax = gamma_max(sys_obj, criterion=criterion)
    if not np.isfinite(gmax):
        z = np.full(n_pts, np.nan)
        return z, z.copy(), z.copy(), z.copy(), z.copy(), z.copy()
    gdb = np.linspace(gmax - span_db, gmax - 1.0, n_pts)
    s = np.full(n_pts, np.nan); r = np.full(n_pts, np.nan); rk = np.full(n_pts, np.nan)
    ms = np.full(n_pts, np.nan); dp = np.full(n_pts, np.nan)
    for i, g in enumerate(gdb):
        rr, ss, _, ratio, mns, dpw = babu_point(sys_obj, 10 ** (g / 10), criterion=criterion)
        s[i], r[i], rk[i], ms[i], dp[i] = ss, rr, ratio, mns, dpw
    return s, r, gdb, rk, ms, dp


def _one_seed(args):
    seed, n_pts, span_db, criterion = args
    from sim.run_gpu import ISACSystem
    so = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed, rho=0.1, max_iter=50)
    s, r, g, rk, ms, dp = curve(so, n_pts=n_pts, span_db=span_db, criterion=criterion)
    return seed, s, r, g, rk, ms, dp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_mc", type=int, default=1000)
    ap.add_argument("--n_pts", type=int, default=9)
    ap.add_argument("--span_db", type=float, default=24.0)
    ap.add_argument("--criterion", default="logdet", choices=["logdet", "crb"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import warnings, time
    warnings.filterwarnings("ignore")
    from multiprocessing import Pool
    todo = [(s, a.n_pts, a.span_db, a.criterion) for s in range(a.n_mc)]
    S = np.full((a.n_mc, a.n_pts), np.nan)
    R = np.full((a.n_mc, a.n_pts), np.nan)
    G = np.full((a.n_mc, a.n_pts), np.nan)
    RK = np.full((a.n_mc, a.n_pts), np.nan)
    MS = np.full((a.n_mc, a.n_pts), np.nan)
    DP = np.full((a.n_mc, a.n_pts), np.nan)
    t0 = time.time()
    with Pool(a.workers, maxtasksperchild=4) as pool:
        for n, (seed, s, r, g, rk, ms, dp) in enumerate(pool.imap_unordered(_one_seed, todo), 1):
            S[seed], R[seed], G[seed], RK[seed] = s, r, g, rk
            MS[seed], DP[seed] = ms, dp
            if n % 20 == 0:
                el = time.time() - t0
                print("  %d/%d  %.0fs elapsed, ~%.0fs left"
                      % (n, a.n_mc, el, el * (a.n_mc - n) / n), flush=True)
    ok = np.isfinite(S).all(axis=1)
    out = a.out or os.path.join(RESULTS, "baseline_babu_%s.npz" % a.criterion)
    np.savez(out, sensing_babu=np.nanmean(S[ok], axis=0),
             rate_babu=np.nanmean(R[ok], axis=0),
             sensing_babu_std=np.nanstd(S[ok], axis=0, ddof=1),
             rate_babu_std=np.nanstd(R[ok], axis=0, ddof=1),
             raw_sensing=S, raw_rate=R, raw_gamma_db=G, raw_rank_ratio=RK,
             raw_min_sinr=MS, raw_dpower=DP, solved=ok,
             N_MC=a.n_mc, N_OK=int(ok.sum()), criterion=a.criterion,
             span_db=a.span_db)
    print("\nsolved %d/%d realizations" % (ok.sum(), a.n_mc))
    print("gamma_max (dB): median %.2f  p10 %.2f  p90 %.2f"
          % (np.nanmedian(G[ok, -1]), np.nanpercentile(G[ok, -1], 10),
             np.nanpercentile(G[ok, -1], 90)))
    print("rank-one ratio lambda_max/trace: min %.4f  p1 %.4f  median %.4f"
          % (np.nanmin(RK[ok]), np.nanpercentile(RK[ok], 1), np.nanmedian(RK[ok])))
    gl = 10 ** (G / 10.0)
    fr = MS / gl
    f = np.isfinite(fr)
    print("recovered min SINR / floor: %.2f%% of points >= 0.99 ; min %.3e ; median %.4f"
          % (100 * (fr[f] >= 0.99).mean(), np.nanmin(fr[f]), np.nanmedian(fr[f])))
    print("power excess over P_b: max %.3e" % np.nanmax(DP[np.isfinite(DP)]))
    print("saved -> %s" % out)


if __name__ == "__main__":
    main()
