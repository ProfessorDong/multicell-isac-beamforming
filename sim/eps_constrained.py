"""
eps_constrained.py: direct epsilon-constrained SCA with multistart and
dominance filtering.

Motivation
----------
The weighted-sum algorithm (P1) traces only SUPPORTED efficient points, and only
when its subproblems are solved globally.  There is a correct objection to that:
a stationary point of a nonconvex weighted-sum problem need not be Pareto
optimal at all, so the computed curve cannot be called a Pareto frontier without
further evidence.  This module addresses that directly by

  1. solving (P2) as a genuine constrained problem,

         max_w  U_com(w)   s.t.  U_sen(w) >= eps,  ||w_b||^2 <= P_b,

     with a FEASIBLE-POINT successive convex approximation, so every iterate is
     feasible for the ORIGINAL problem and U_com increases monotonically;
  2. running each eps from many random starts (multistart), which is the
     standard practical hedge against a nonconvex landscape;
  3. applying an a posteriori DOMINANCE FILTER over the union of every point
     produced, so the reported curve contains no point dominated by any other
     point we found.

Point 3 is what licenses a defensible claim.  It does not establish global
Pareto optimality, which is not achievable for a nonconvex problem, but it does
certify mutual non-dominance of the reported set, which is exactly the
"a posteriori nondominance" check that claim requires.

The SCA subproblem
------------------
At the iterate w^t, minorize both utilities:

    U_com(w)  >=  Uhat_com(w)                            (WMMSE identity, tight)
    U_sen(w)  >=  Utilde_sen(w)
               =  U_sen(w^t) + 2 Re<w - w^t, q^t> - L ||w - w^t||^2

with q^t the sensing gradient and L large enough for the descent lemma.  The
subproblem

    max_w  Uhat_com(w)   s.t.  Utilde_sen(w) >= eps,  ||w_b||^2 <= P_b

is concave with a convex feasible set.  Two facts make the method work:

  * w^t is feasible for it, because Utilde_sen(w^t) = U_sen(w^t) >= eps
    (tightness), so the subproblem is always solvable when we start feasible;
  * its solution satisfies U_sen >= Utilde_sen >= eps, so feasibility for the
    ORIGINAL problem is preserved, and
    U_com(w^{t+1}) >= Uhat_com(w^{t+1}) >= Uhat_com(w^t) = U_com(w^t),
    so U_com ascends monotonically.

The subproblem is solved by bisection on the multiplier lambda >= 0 of the
sensing constraint, which reduces each inner solve to the same closed-form
update used by the weighted-sum algorithm, with (c_com, c_sen) = (1, lambda) and
proximal weight rho = lambda * L.  As lambda -> infinity the solution tends not
to w^t but to the maximizer of Utilde_sen over the power constraints, w^t + q^t/L
scaled back onto each BS's budget, where
Utilde_sen >= Utilde_sen(w^t) = U_sen(w^t) >= eps.  So a large enough lambda is
feasible and the bisection brackets, unless that maximum is exactly eps (which
needs U_sen(w^t) = eps at a maximizer of the minorizer); if the bracket fails,
the loop doubles L and retries.

Run with:  python -m sim.eps_constrained
"""

import numpy as np
import torch

from .run_gpu import ISACSystem, device


# =====================================================================
#  Dominance filtering
# =====================================================================

def pareto_filter(points, tol=0.0):
    """
    Indices of the non-dominated subset of `points`.

    `points[i] = (f1, f2)` with BOTH objectives to be maximized.  Point i is
    dominated if some j has f1_j >= f1_i + tol and f2_j >= f2_i + tol with at
    least one strict.  Returns indices sorted by the first objective.

    This is the standard nondominated-sorting test (cf. NSGA-II); with a few
    hundred points the naive O(n^2) form is far cheaper than the optimization
    that produced them.
    """
    P = np.asarray(points, dtype=float)
    n = P.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j or not keep[j]:
                continue
            ge = np.all(P[j] >= P[i] - tol)
            gt = np.any(P[j] > P[i] + tol)
            if ge and gt:
                keep[i] = False
                break
    idx = np.where(keep)[0]
    return idx[np.argsort(P[idx, 0])]


# =====================================================================
#  Epsilon-constrained SCA
# =====================================================================

def _dot_re(a, b):
    """2 Re<a, b> summed over the beamformer dictionary (real scalar)."""
    tot = 0.0
    for bb in a:
        for k in a[bb]:
            tot += 2.0 * float(torch.real(torch.vdot(a[bb][k], b[bb][k])))
    return tot


def _sqdist(a, b):
    tot = 0.0
    for bb in a:
        for k in a[bb]:
            tot += float(torch.sum(torch.abs(a[bb][k] - b[bb][k]) ** 2))
    return tot


def _diff(a, b):
    return {bb: {k: a[bb][k] - b[bb][k] for k in a[bb]} for bb in a}


def eps_constrained_sca(sys, eps, w_init, L0=1.0, max_iter=100, tol=1e-6,
                        max_backtrack=30, lam_max=1e12, n_bisect=32,
                        alpha=None):
    """
    Solve (P2) at sensing level `eps` by feasible-point SCA from `w_init`.

    `w_init` MUST satisfy U_sen(w_init) >= eps.  Returns (w, info); `info`
    carries the achieved utilities, feasibility, and the multiplier trace.
    """
    if alpha is None:
        alpha = torch.ones(sys.B * sys.K, device=device)

    w = {b: {k: w_init[b][k].clone() for k in w_init[b]} for b in w_init}
    u_sen0, _ = sys.sensing_utility(w)
    if u_sen0 < eps - 1e-9:
        return None, {"feasible": False, "reason": "infeasible start",
                      "U_sen": u_sen0, "eps": eps}

    L = float(L0)
    hist = {"U_com": [], "U_sen": [], "lam": [], "L": []}
    n_bt = 0

    for t in range(max_iter):
        u, v = sys.wmmse_update(w)
        u_sen_t, J = sys.sensing_utility(w)
        q = sys.sensing_gradient(w, torch.linalg.inv(J))
        r_com_t = float(sys.compute_sum_rate(w, alpha))

        prep = sys._prep_update(w, u, v, alpha, q)

        def solve(lam, Lc):
            wn = sys._bf_update_fast(prep, 1.0, lam, lam * Lc)
            d = _diff(wn, w)
            ut = u_sen_t + _dot_re(d, q) - Lc * _sqdist(wn, w)
            return wn, ut

        accepted = False
        for _bt in range(max_backtrack):
            # --- bisection on the sensing multiplier ---
            w0, ut0 = solve(0.0, L)
            if ut0 >= eps:
                lam, w_new, ut_new = 0.0, w0, ut0
            else:
                lo, hi = 0.0, 1.0
                grew = False
                for _ in range(60):
                    _, ut_hi = solve(hi, L)
                    if ut_hi >= eps:
                        grew = True
                        break
                    hi *= 4.0
                    if hi > lam_max:
                        break
                if not grew:
                    # Rare: lam -> inf tends to the maximizer of the sensing
                    # minorizer, which meets eps (see the module docstring),
                    # but the expanding bracket gives up at lam_max.  Shrink
                    # the trust region and retry.
                    L *= 2.0
                    n_bt += 1
                    continue
                for _ in range(n_bisect):
                    mid = 0.5 * (lo + hi)
                    _, ut_m = solve(mid, L)
                    if ut_m >= eps:
                        hi = mid
                    else:
                        lo = mid
                lam = hi
                w_new, ut_new = solve(lam, L)

            # --- verify the minorizer, which is what the descent lemma needs ---
            u_sen_new, _ = sys.sensing_utility(w_new)
            if u_sen_new >= ut_new - 1e-9 and u_sen_new >= eps - 1e-9:
                accepted = True
                break
            L *= 2.0
            n_bt += 1

        if not accepted:
            break

        r_new = float(sys.compute_sum_rate(w_new, alpha))
        hist["U_com"].append(r_new)
        hist["U_sen"].append(u_sen_new)
        hist["lam"].append(lam)
        hist["L"].append(L)
        w = w_new

        if t > 0 and abs(r_new - r_com_t) <= tol * max(1.0, abs(r_com_t)):
            break

    u_sen_f, _ = sys.sensing_utility(w)
    return w, {"feasible": bool(u_sen_f >= eps - 1e-6),
               "U_com": float(sys.compute_sum_rate(w, alpha)),
               "U_sen": float(u_sen_f), "eps": eps, "iters": len(hist["U_com"]),
               "n_backtrack": n_bt, "L_final": L, "hist": hist}


# =====================================================================
#  Feasible starts and multistart
# =====================================================================

def feasible_start(sys, eps, rng, max_tries=3):
    """
    Produce a random starting point with U_sen >= eps by running the
    sensing-weighted algorithm from a random initialization.
    """
    for _ in range(max_tries):
        w0 = sys.random_beamformers(rng)
        w, _ = sys.proximal_sca_wmmse(eta=0.0, w_init=w0, max_iter=60)
        us, _ = sys.sensing_utility(w)
        if us >= eps:
            return w, us
    return None, None


def multistart_eps(sys, eps, n_starts=6, seed=0, L0=1.0, include_ws=True):
    """
    Solve (P2) at one eps from several starts and keep the best sum rate.

    Returns (best_info, all_points) where all_points lists every feasible
    (U_com, U_sen) pair produced, for the global dominance filter.
    """
    rng = np.random.default_rng(seed)
    best, pts = None, []

    starts = []
    if include_ws:
        # A weighted-sum solution is a sensible, cheap start; sweeping eta gives
        # starts spread along the tradeoff.
        for eta in (0.0, 0.2, 0.5):
            w, _ = sys.proximal_sca_wmmse(eta=eta)
            us, _ = sys.sensing_utility(w)
            if us >= eps:
                starts.append(w)
    while len(starts) < n_starts:
        w, us = feasible_start(sys, eps, rng)
        if w is None:
            break
        starts.append(w)

    for w0 in starts:
        w, info = eps_constrained_sca(sys, eps, w0, L0=L0)
        if w is None or not info["feasible"]:
            continue
        pts.append((info["U_com"], info["U_sen"]))
        if best is None or info["U_com"] > best["U_com"]:
            best = info
    return best, pts


def sweep(sys, n_eps=9, n_starts=6, seed=0, verbose=True):
    """
    Sweep eps across the achievable sensing range and return the dominance
    filtered frontier together with every point computed.
    """
    w_s, _ = sys.proximal_sca_wmmse(eta=0.0)
    s_max, _ = sys.sensing_utility(w_s)
    w_c, _ = sys.proximal_sca_wmmse(eta=1.0)
    s_min, _ = sys.sensing_utility(w_c)
    if verbose:
        print(f"  sensing range: U_sen in [{s_min:.4f}, {s_max:.4f}]")

    eps_grid = np.linspace(s_min, s_max, n_eps + 2)[1:-1]
    all_pts, rows = [], []
    for e in eps_grid:
        best, pts = multistart_eps(sys, float(e), n_starts=n_starts, seed=seed)
        all_pts.extend(pts)
        if best is None:
            if verbose:
                print(f"  eps={e:9.4f}  no feasible solution found")
            continue
        rows.append((float(e), best["U_com"], best["U_sen"],
                     best["iters"], best["n_backtrack"]))
        if verbose:
            print(f"  eps={e:9.4f}  rate={best['U_com']:8.4f}  "
                  f"U_sen={best['U_sen']:9.4f}  iters={best['iters']:3d}  "
                  f"bt={best['n_backtrack']}")

    keep = pareto_filter(all_pts) if all_pts else np.array([], dtype=int)
    return {"rows": np.array(rows) if rows else np.zeros((0, 5)),
            "all_points": np.array(all_pts) if all_pts else np.zeros((0, 2)),
            "frontier": (np.array(all_pts)[keep] if all_pts
                         else np.zeros((0, 2))),
            "s_min": float(s_min), "s_max": float(s_max)}


def upper_hull(P):
    """Upper-left convex hull of a set of (f1, f2) points, both maximized."""
    P = np.asarray(P, float)
    P = P[np.argsort(P[:, 0])]
    h = []
    for pt in P:
        while len(h) >= 2:
            (x1, y1), (x2, y2) = h[-2], h[-1]
            if (x2 - x1) * (pt[1] - y1) - (y2 - y1) * (pt[0] - x1) >= 0:
                h.pop()
            else:
                break
        h.append((pt[0], pt[1]))
    return np.array(h)


def dominance_report(eps_pts, ws_pts, tol=1e-9):
    """
    Compare the epsilon-constrained point cloud against the weighted-sum curve.

    Two things are measured, and only these two are defensible:

    * MUTUAL DOMINANCE.  How many points of each set are dominated by some point
      of the other.  This is assumption-free.
    * NON-SUPPORTED POINTS.  Non-dominated points lying strictly below the upper
      convex hull of the weighted-sum curve.  Those are efficient points that NO
      weighted-sum scalarization can produce, whatever solver is used, so they
      measure what (P1) structurally misses.

    Deliberately NOT measured: rate at a "matched" sensing level obtained by
    linearly interpolating the weighted-sum samples.  Linear interpolation of a
    concave frontier lies below it, so that comparison flatters the
    epsilon-constrained method for a reason that has nothing to do with solution
    quality.
    """
    E = np.asarray(eps_pts, float)
    W = np.asarray(ws_pts, float)

    def dominated_by(P, Q):
        n = 0
        for p in P:
            ge = np.all(Q >= p - tol, axis=1)
            gt = np.any(Q > p + tol, axis=1)
            if np.any(ge & gt):
                n += 1
        return n

    both = np.vstack([E, W])
    keep = pareto_filter(both)
    F = both[keep]

    H = upper_hull(W)

    def hull_y(x):
        for i in range(len(H) - 1):
            if H[i, 0] - 1e-12 <= x <= H[i + 1, 0] + 1e-12:
                t = (x - H[i, 0]) / max(H[i + 1, 0] - H[i, 0], 1e-15)
                return H[i, 1] + t * (H[i + 1, 1] - H[i, 1])
        return -np.inf

    gaps = []
    for pt in F:
        if H[:, 0].min() - 1e-9 <= pt[0] <= H[:, 0].max() + 1e-9:
            g = hull_y(pt[0]) - pt[1]
            if g > 1e-6:
                gaps.append(g)

    return {
        "n_eps": len(E), "n_ws": len(W),
        "ws_dominated_by_eps": dominated_by(W, E),
        "eps_dominated_by_ws": dominated_by(E, W),
        "n_nondominated_union": len(F),
        "n_from_eps": int(np.sum(keep < len(E))),
        "n_from_ws": int(np.sum(keep >= len(E))),
        "n_nonsupported": len(gaps),
        "max_hull_gap": float(max(gaps)) if gaps else 0.0,
        "median_hull_gap": float(np.median(gaps)) if gaps else 0.0,
    }


# =====================================================================
#  Driver
# =====================================================================

def main(seed=42, n_eps=9, n_starts=6):
    sys_ = ISACSystem(B=2, M=16, K_per_cell=4, Q=2, seed=seed, rho=0.1)
    print(f"epsilon-constrained SCA, seed={seed}")
    out = sweep(sys_, n_eps=n_eps, n_starts=n_starts, seed=seed)

    # Weighted-sum curve on the same instance, for comparison.
    ws = []
    for eta in np.linspace(0.0, 1.0, 11):
        w, _ = sys_.proximal_sca_wmmse(eta=float(eta))
        us, _ = sys_.sensing_utility(w)
        ws.append((float(sys_.compute_sum_rate(w)), float(us)))
    ws = np.array(ws)

    both = np.vstack([out["all_points"], ws]) if len(out["all_points"]) else ws
    keep = pareto_filter(both)
    n_eps_pts = len(out["all_points"])
    from_eps = int(np.sum(keep < n_eps_pts))
    from_ws = int(np.sum(keep >= n_eps_pts))

    print(f"\n  points computed: {n_eps_pts} (eps-constrained) + {len(ws)} (weighted-sum)")
    print(f"  non-dominated union: {len(keep)}  "
          f"({from_eps} from eps-constrained, {from_ws} from weighted-sum)")

    ws_keep = pareto_filter(ws)
    dom_ws = 0
    for i, p in enumerate(ws):
        if len(out["all_points"]) and np.any(
                np.all(out["all_points"] >= p - 1e-12, axis=1)
                & np.any(out["all_points"] > p + 1e-12, axis=1)):
            dom_ws += 1
    print(f"  weighted-sum points dominated by an eps-constrained point: "
          f"{dom_ws}/{len(ws)}")

    np.savez("sim/results/eps_constrained_seed%d.npz" % seed,
             rows=out["rows"], all_points=out["all_points"],
             frontier=out["frontier"], ws=ws,
             s_min=out["s_min"], s_max=out["s_max"])
    print(f"\n  saved -> sim/results/eps_constrained_seed{seed}.npz")
    return out, ws


if __name__ == "__main__":
    main()
