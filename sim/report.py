"""
report.py -- the numbers the paper reports, recomputed from the saved arrays.

    python -m sim.report                      # every study whose results exist
    python -m sim.report tightness centering  # selected studies

Nothing is simulated: only sim/results/ is read.  Each study prints the
quantities quoted in the part of the paper named in its heading.  Studies:
    separability main optimism centering tightness bound_eq convergence
    cooperation robustness predicted_state predicted_state_eq estimation leakage
    scaling epsilon deepmimo
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
E11 = np.round(np.linspace(0.0, 1.0, 11), 1)
np.set_printoptions(precision=3, suppress=True, linewidth=150)


def _files(d):
    p = os.path.join(RES, d)
    if not os.path.isdir(p):
        return []
    return sorted(os.path.join(p, f) for f in os.listdir(p)
                  if f.startswith("seed_") and f.endswith(".npz") and ".tmp" not in f)


def _stack(d, keys=None):
    """Stack results/<d>/seed_*.npz.  Returns (dict, N, files)."""
    fs = _files(d)
    if not fs:
        return None, 0, []
    data = [np.load(f, allow_pickle=True) for f in fs]
    keys = keys or [k for k in data[0].files if data[0][k].dtype.kind in "fiu"]
    return {k: np.stack([z[k] for z in data]) for k in keys}, len(fs), fs


def _ci(x, axis=0):
    x = np.asarray(x, float)
    n = np.sum(np.isfinite(x), axis)
    return np.nanmean(x, axis), 1.96 * np.nanstd(x, axis, ddof=1) / np.sqrt(n)


def _head(title, n=None):
    print("\n" + "=" * 76 + f"\n{title}" + (f"   (N = {n})" if n is not None else "")
          + "\n" + "=" * 76)


def _missing(name):
    print(f"\n[{name}: no results under {RES}]")


# --------------------------------------------------------------------- V-A
def separability():
    f = os.path.join(RES, "separability", "separability.npz")
    if not os.path.exists(f):
        return _missing("separability")
    R = np.load(f)["rows"]
    _head("Separability conditions (S1)-(S3), Section V-A", len(R))
    print(f"(S1) holds on every link in {100 * R[:, 0].mean():.1f}% of realizations")
    smax, smed = R[:, 3].max(), np.median(R[:, 3])
    print(f"per-sample echo SNR: max {smax:.3f}, median of per-realization max {smed:.3f}; "
          f"noise floor raised by at most {10 * np.log10(1 + smax):.1f} dB, "
          f"typically {10 * np.log10(1 + smed):.1f} dB")
    print(f"direct path {10 * np.log10(R[0, 6]):.1f} dB above per-sample noise; "
          f"closest BS-target distance {R[:, 5].min():.1f} m")


# --------------------------------------------------------------------- V-B, V-C, V-E
def main():
    A, N, fs = _stack("main")
    if A is None:
        return _missing("main")
    E = np.linspace(0.0, 1.0, 11)
    fJ = E * A["J_rate"] + (1 - E) * A["J_U_J"]
    fE = E * A["Jeq_rate"] + (1 - E) * A["Jeq_U_Jeq"]
    fE_atJ = E * A["J_rate"] + (1 - E) * A["J_U_Jeq"]
    _head("Tradeoff, outer bound and baselines, Section V-B and Fig. 1", N)
    gap = A["U_cert"] - fJ
    m, c = _ci(gap)
    print("certified gap U_cert - f(w), mean per eta:", m)
    print(f"  positive at all points: {bool(np.all(gap[np.isfinite(gap)] > 0))}; "
          f"minimum {np.nanmin(gap):.2e}; certificate - primal, median "
          f"{np.nanmedian(A['U_cert'] - A['F_primal']):.2e}")

    def dominated(p, Q, tol=1e-9):
        return bool(np.any(np.all(Q >= p - tol, axis=1) & np.any(Q > p + tol, axis=1)))

    for tag, col, ucol in (("J", "J_U_J", 1), ("Jeq", "Jeq_U_Jeq", 2)):
        cnt = {}
        for nm in ("heur", "rzf", "ts", "babu"):
            n_dom = 0
            for n in range(N):
                Q = A[nm][n][:, [0, ucol]]
                Q = Q[np.all(np.isfinite(Q), 1)]
                for j in range(11):
                    n_dom += dominated(np.array([A[f"{tag}_rate"][n, j], A[col][n, j]]), Q)
            cnt[nm] = n_dom
        print(f"  {tag}-design points dominated (of {11 * N}):", cnt)
    b = A["babu"]
    bs = np.nanmax(b[:, :, 1], 1)
    ok = np.isfinite(bs)
    print(f"coordinated SDR baseline: sensing end, best log det J minus J-design "
          f"{np.nanmean(bs - A['J_U_J'][:, 0]):+.4f}; certificate minus J-design "
          f"{np.mean(A['U_cert'][ok, 0] - A['J_U_J'][ok, 0]):.4f}")
    print(f"  SINR floor infeasible beyond a median {np.nanmedian(A['babu_gmax_db']):.1f} dB; "
          f"max rate {np.nanmean(np.nanmax(b[:, :, 0], 1)):.1f} vs {A['J_rate'][:, -1].mean():.1f} bit/s/Hz")
    dl = fE - fE_atJ
    m, c = _ci(dl)
    print("f_eq(J_eq-design) - f_eq(J-design), mean per eta:", m, f" (CI at eta=0 +-{c[0]:.2f})")
    print("  log det J given up by the J_eq-design at eta=0:",
          round(float(np.mean(A["J_U_J"][:, 0] - A["Jeq_U_J"][:, 0])), 3))
    r = A["J_rmse_J"]
    print("J-design sqrt(CRB) per target, mean at eta=0:", r[:, 0].mean(0), " eta=1:", r[:, -1].mean(0))

    _head("Known-coefficient optimism, Section V-C", N)
    opt = A["J_U_J"] - A["J_U_Jeq"]
    print(f"optimism at J-designs: median {np.median(opt):.2f} (p90 {np.percentile(opt, 90):.2f}); "
          f"at eta=0 median {np.median(opt[:, 0]):.2f} (p90 {np.percentile(opt[:, 0], 90):.1f}, "
          f"max {opt[:, 0].max():.1f})")
    for tag in ("J", "Jeq"):
        infl = A[f"{tag}_rmse_Jeq"] / A[f"{tag}_rmse_J"]
        print(f"  sqrt(CRB) inflation under J_eq at {tag}-designs: median {100 * (np.median(infl) - 1):.1f}%, "
              f"p90 {100 * (np.percentile(infl, 90) - 1):.1f}%, worst {infl.max():.2f}x")
    c1 = (A["U_cert"][:, 0] - fJ[:, 0]) + opt[:, 0]
    print(f"Corollary 1 at eta=0: bound mean {np.nanmean(c1):.2f}, realized gain {dl[:, 0].mean():.2f}, "
          f"bound >= gain in {100 * np.mean(c1 >= dl[:, 0] - 1e-9):.1f}%")
    print("ordering J >= J_eq >= J_rx at every design:",
          bool(np.all(A["J_U_J"] >= A["J_U_Jeq"] - 1e-9) and np.all(A["J_U_Jeq"] >= A["J_U_Jrx"] - 1e-9)
               and np.all(A["Jeq_U_J"] >= A["Jeq_U_Jeq"] - 1e-9) and np.all(A["Jeq_U_Jeq"] >= A["Jeq_U_Jrx"] - 1e-9)))
    sepf = os.path.join(RES, "separability", "separability.npz")
    if os.path.exists(sepf):
        sep = np.load(sepf)["rows"]
        seeds = np.array([int(os.path.basename(f)[5:10]) for f in fs])
        okk = sep[seeds, 0] > 0.5
        print(f"restricted to the {okk.sum()} realizations where (S1) holds: certified gap at eta 0/0.5/1 "
              f"{np.nanmean(gap[okk], 0)[[0, 5, 10]]} (all: {np.nanmean(gap, 0)[[0, 5, 10]]}); "
              f"J_eq gain at eta=0 {dl[okk, 0].mean():.2f} (all {dl[:, 0].mean():.2f})")

    _head("Algorithm 1 in the main study, Remark 4 and Section V-E", N)
    for tag in ("J", "Jeq"):
        it = A[f"{tag}_iters"]
        print(f"{tag}: median iterations per eta {np.median(it, 0)}; stopped within the cap "
              f"{100 * A[f'{tag}_converged'].mean():.2f}%")
        print(f"   runs with a failed test, per eta: {np.mean(A[f'{tag}_n_backtrack'] > 0, 0)}; "
              f"accepted rho max {A[f'{tag}_rho_final'].max():.1f}")
        # a failed test at rho/2 means rho/2 < (1 - eta) C_sen (Remark 4)
        fail = A[f"{tag}_n_backtrack"][:, :-1] > 0
        lb = np.where(fail, 0.5 * A[f"{tag}_rho_final"][:, :-1] / (1.0 - E11[None, :-1]), 0.0)
        print(f"   lower bound on C_sen from the failed tests: {lb.max():.4f} "
              f"(at eta = {E11[int(np.argmax(lb.max(0)))]:.1f})")
        tt = A[f"{tag}_t_total"]
        print(f"   time per operating point, median: {np.median(tt[:, 0]):.3f} s at eta=0, "
              f"{np.median(tt[:, -1]):.3f} s at eta=1; share of the acceptance test "
              f"{np.median(A[f'{tag}_t_test'] / tt):.2f}")
    print(f"convex bound time per point, median {np.nanmedian(A['t_bound']):.1f} s")


# --------------------------------------------------------------------- V-C
def optimism():
    f = os.path.join(RES, "optimism", "optimism.npz")
    if not os.path.exists(f):
        return _missing("optimism")
    z = np.load(f)
    res, etas = z["res"], z["etas"]
    _head("Optimism bound (20), Proposition 1(iii), Section V-C", res.shape[0])
    for i, which in enumerate(("J-designs", "J_eq-designs")):
        for j, eta in enumerate(etas):
            d, k2, b1, b2 = (res[:, i, j, k] for k in range(4))
            mn = np.minimum(b1, b2)
            ok = bool(np.all((d >= -1e-9) & (d <= mn + 1e-9)))
            r = mn / np.maximum(d, 1e-12)
            print(f"{which:12s} eta={eta:.1f}: holds {ok}; bound/Delta median {np.median(r):.3f} "
                  f"(p90 {np.percentile(r, 90):.2f}, max {r.max():.2f}); kappa^2 median {np.median(k2):.2f}; "
                  f"first side smaller in {100 * np.mean(b1 < b2):.0f}%; Delta median {np.median(d):.3f}")


# --------------------------------------------------------------------- Table II
def centering():
    f = os.path.join(RES, "centering", "centering.npz")
    if not os.path.exists(f):
        return _missing("centering")
    z = np.load(f)
    res, designs = z["res"], z["designs"]
    _head("Centered and uncentered decompositions, Table II", res.shape[0])
    print("design      logdetJ cen/unc   logdetJeq   Delta cen/unc   rx share cen/unc   cross unc")
    for i, d in enumerate(designs):
        m = res[:, i].mean(0)
        print(f"{d:10s}  {m[0]:7.2f} {m[1]:7.2f}   {m[2]:7.2f}    {m[0] - m[2]:5.2f} {m[1] - m[2]:5.2f}"
              f"      {m[7]:5.2f} {m[9]:5.2f}        {m[10]:5.2f}")
    print(f"J_eq under the two references, max relative change {res[:, :, 6].max():.1e}; "
          f"generic FIM vs closed forms, max relative error {max(res[:, :, 4].max(), res[:, :, 5].max()):.1e}")


# --------------------------------------------------------------------- Table III
def tightness():
    A, N, _ = _stack("tightness")
    if A is None:
        return _missing("tightness")
    _head("Outer-bound tightness, Table III and Section V-D", N)
    etas = [0.0, 0.5, 1.0]
    rows, cells = [], []
    for P in (20, 30, 40, 50):
        row = []
        for isd in (250, 500, 1000):
            X = A[f"P{P}_isd{isd}"]                            # (N, 3, 7)
            st = {}
            for j, eta in enumerate(etas):
                f0, fb, U, Fp, inr, ifg, rate = X[:, j].T
                st[eta] = (np.mean(U - f0), np.mean(eta * ifg), 10 * np.log10(np.mean(inr)),
                           np.mean(fb - f0), np.max(fb - f0))
            cells.append(st)
            g, t, inr = st[1.0][:3]
            row.append(f"{g:6.4f} ({t:6.4f}) {inr:6.1f} dB")
        rows.append(f"{P} dBm: " + " | ".join(row))
    print("eta=1: gap (interference term) mean INR, ISD 250 | 500 | 1000 m")
    print("\n".join(rows))
    inr0 = A["P40_isd500"][:, 2, 4]                           # the setup of Section V-A, eta = 1
    print(f"median INR at 40 dBm and ISD 500 m (the setup of Section V-A), eta=1: "
          f"{np.median(10 * np.log10(inr0)):.1f} dB")
    print(f"eta=0: largest mean gap {max(c[0.0][0] for c in cells):.3f} nat")
    sh = [c[1.0][1] / c[1.0][0] for c in cells]
    print(f"interference term / gap at eta=1: {100 * min(sh):.0f} to {100 * max(sh):.0f}%")
    print(f"best of 4 restarts minus MRT start: largest mean {max(c[e][3] for c in cells for e in etas):.3f}, "
          f"largest single {max(c[e][4] for c in cells for e in etas):.3f}")


# --------------------------------------------------------------------- V-C (bound for J_eq)
def bound_eq():
    fs = _files("bound_eq")
    if not fs:
        return _missing("bound_eq")
    R = np.stack([np.load(f)["res"] for f in fs])               # (N, 11, 8)
    fE, fEJ, fJ, Ue, Fpe, UJ, t, r = (R[:, :, i] for i in range(8))
    _head("Certified bound for the nuisance-aware problem, Sections IV-D and V-C", len(fs))
    print("U_eq - f_eq(J_eq-design), mean per eta:", np.nanmean(Ue - fE, 0))
    print("U_J  - f_eq(J_eq-design), mean per eta:", np.nanmean(UJ - fE, 0))
    print(f"certificate - primal, median {np.nanmedian(Ue - Fpe):.1e}; bound time median {np.nanmedian(t):.0f} s")
    g0 = Ue[:, 0] - fE[:, 0]
    st0 = np.array([str(np.load(f)["status"][0]) for f in fs])
    ok = np.char.find(st0, "inaccurate") < 0                     # solves reported accurate
    print(f"eta = 0: gap median {np.median(g0):.4f}, below 0.025 in {int((g0 < 0.025).sum())} of {len(g0)}; "
          f"worst {g0.max():.2f} (solver status there: {st0[int(np.argmax(g0))]})")
    print(f"         worst where the solve was accurate: {g0[ok].max():.4f}")


# --------------------------------------------------------------------- V-E
def convergence():
    fs = _files("convergence")
    if not fs:
        return _missing("convergence")
    Z = [np.load(f) for f in fs]
    N = len(Z)
    steps = ("aux", "grad", "eig", "upd", "f", "g")
    V = ("adaptive", "fixed", "fixed_hi")
    S = {v: np.stack([[z[f"e{j}_{v}_stats"] for j in range(11)] for z in Z]) for v in V}
    T = {v: np.stack([[z[f"e{j}_{v}_T"] for j in range(11)] for z in Z]) for v in V}
    _head("Convergence and the cost of certification, Section V-E and Remark 5", N)
    # The fixed variants skip the acceptance test (exp_convergence.run_alg), so
    # their "failed tests" are zero by construction, not measured; their
    # decreasing steps are measured.
    for v in V:
        s, tt = S[v], T[v].sum(-1)
        sh = np.median((T[v] / np.maximum(tt[..., None], 1e-12)).reshape(-1, 6), 0)
        print(f"{v}: median iterations per eta {np.median(s[:, :, 0], 0)}")
        print(f"   median time per point {1e3 * np.median(s[:, :, 5]):.1f} ms; failed tests per run "
              f"mean {s[:, :, 2].mean():.2f}, max {s[:, :, 2].max():.0f}; runs with a decreasing step "
              f"{100 * np.mean(s[:, :, 3] > 0):.1f}%; time share " + ", ".join(
                  f"{k} {x:.2f}" for k, x in zip(steps, sh)))
    a = S["adaptive"]
    # Section V-E quotes per-eta medians: of the time per point, and of the ratio
    # of each run's time to that of the adaptive run on the same realization.
    print(f"adaptive: median time per point {1e3 * np.median(a[:, 0, 5]):.1f} ms at eta = 0, "
          f"{1e3 * np.median(a[:, -1, 5]):.1f} ms at eta = 1")
    r = np.median(S["fixed"][:, :, 5] / a[:, :, 5], 0)
    print(f"fixed / adaptive time, median per eta {r.round(3)}: {100 * (1 - r[3:]).min():.1f} to "
          f"{100 * (1 - r[3:]).max():.1f}% less for eta >= 0.3; {100 * (1 - r[0]):.1f}% less at eta = 0 "
          f"({1 / r[0]:.2f} times as fast)")
    cap = 300  # the iteration cap of exp_convergence.run_alg
    r = np.median(S["fixed_hi"][:, :, 5] / a[:, :, 5], 0)
    print(f"fixed_hi / adaptive time, median per eta {r.round(2)}: {r.min():.2f} to {r.max():.2f} times; "
          f"at the {cap}-iteration cap in {100 * np.mean(S['fixed_hi'][:, :2, 0] >= cap):.1f}% of runs "
          f"for eta <= 0.1")
    for v in ("fixed", "fixed_hi"):
        d = a[:, :, 6] - S[v][:, :, 6]
        print(f"objective, adaptive minus {v}: mean per eta {np.mean(d, 0)}; "
              f"largest single difference {np.abs(d).max():.4f}")
    R1 = np.stack([[z[f"e{j}_adaptive_res"] for j in range(11)] for z in Z])
    print(f"relative first-order residual at the returned designs: median {np.median(R1[:, :, 1]):.1e}, "
          f"max {R1[:, :, 1].max():.1e}")
    C = [np.stack([z[f"e{j}_adaptive_cont"] for j in range(11)]) for z in Z if "e0_adaptive_cont" in z.files]
    if C:
        C = np.stack(C)
        print(f"continued to 400 iterations ({len(C)} realizations): objective gain max {C[:, :, 2].max():.1e}, "
              f"relative residual max {C[:, :, 1].max():.1e}, decreasing steps max {C[:, :, 5].max():.0f}")
    if "t_bound" in Z[0].files:
        tb = np.stack([z["t_bound"] for z in Z])
        print(f"convex bound, time per point: median {np.median(tb):.2f} s (per eta {np.median(tb, 0).round(2)}), "
              f"{np.median(tb) / np.median(a[:, :, 5]):.0f} times the median time of Algorithm 1")
        rb = np.median(tb / a[:, :, 5], 0)
        print(f"convex bound / Algorithm 1 time, median per eta {rb.round(1)}: {rb.min():.1f} to {rb.max():.1f} times")


# --------------------------------------------------------------------- V-F, Fig. 2(a)
def cooperation():
    A, N, fs = _stack("coop_eq")
    if A is None:
        return _missing("cooperation")
    B, _, _ = _stack("cooperation", ["full", "cobf", "fusion", "none", "mode_bi"])
    fr = [0.5, 0.75, 0.9, 0.95]

    def at_rate(curve, rl):
        o = np.argsort(curve[:, 0])
        r, u = curve[o, 0], curve[o, 1:]
        return np.array([[np.interp(x, r, u[:, j]) if r[0] <= x <= r[-1] else np.nan
                          for j in range(u.shape[1])] for x in rl])

    def gain(S, a, b, col):
        g = []
        for n in range(N):
            rl = [f * min(S[a][n][:, 0].max(), S[b][n][:, 0].max()) for f in fr]
            g.append(at_rate(S[a][n], rl)[:, col] - at_rate(S[b][n], rl)[:, col])
        return np.nanmean(np.array(g), 0)

    _head("Cooperation, Section V-F and Fig. 2(a): gains at matched sum rate "
          f"({', '.join(str(int(100 * f)) for f in fr)}% of the common maximum)", N)
    for a, b in (("full", "none"), ("fusion", "none"), ("cobf", "none"), ("full", "fusion"),
                 ("full", "cobf"), ("mode_bi", "cobf")):
        line = f"{a:>7s} - {b:<6s} J_eq designs, judged by J_eq: {gain(A, a, b, 1)}"
        if B is not None:
            line += f" | J designs by J: {gain(B, a, b, 0)} | J designs by J_eq: {gain(B, a, b, 1)}"
        print(line)
    if B is not None:
        lv = ["full", "cobf", "fusion", "none"]
        for j in (0, 2, 5, 8):
            agree = sum(int(np.all(np.argsort([-A[k][n, j, 2] for k in lv])
                                   == np.argsort([-B[k][n, j, 1] for k in lv]))) for n in range(N))
            print(f"ranking of the four levels, J_eq vs J (each designed and judged alike), eta={j / 10}: "
                  f"identical in {agree}/{N}")


# --------------------------------------------------------------------- V-F, Fig. 2(b)
def robustness():
    A, N, _ = _stack("coop_robust_eq")
    if A is None:
        return _missing("robustness")
    col = 2                                                    # judged under J_eq

    def g(a, b):
        return A[a][:, :, col] - A[b][:, :, col]

    P = g("full", "none")
    _head("Cooperation under CSI and association errors, Section V-F and Fig. 2(b)", N)
    print("gain full - none with perfect CSI at eta 0.2/0.5/0.8:", P.mean(0)[[2, 5, 8]])
    dm = max(np.abs(g(f"csi{x}_full", f"csi{x}_none").mean(0) - P.mean(0)).max() for x in (-20, -10, -5))
    print(f"largest change of the mean gain under NMSE -20/-10/-5 dB, any eta: {dm:.3f}")
    print("rate at eta=1, full cooperation: perfect CSI", round(float(A["full"][:, -1, 0].mean()), 1),
          "| NMSE -20/-10/-5 dB", [round(float(A[f"csi{x}_full"][:, -1, 0].mean()), 1) for x in (-20, -10, -5)])
    for p in (10, 30, 50):
        Gn, Ga = g(f"assoc{p}_nominal", "none"), g(f"assoc{p}_aware", "none")
        print(f"p_a = {p / 100}: gain at eta 0.2/0.5/0.8 {Gn.mean(0)[[2, 5, 8]]}, smallest over eta "
              f"{Gn.mean(0).min():.3f}; expected-FIM design changes it by {(Ga - Gn).mean(0).min():+.3f} "
              f"to {(Ga - Gn).mean(0).max():+.3f}; positive in {100 * np.mean(Gn > 0):.0f}% of cases")


# --------------------------------------------------------------------- V-G
def predicted_state():
    fs = _files("robust")
    if not fs:
        return _missing("predicted_state")
    Z = [np.load(f) for f in fs]
    _head("Errors in the predicted state, Section V-G", len(Z))
    for eta in (2, 5, 8):
        for s in (10, 25, 50):
            t = f"eta{eta}_s{s}"
            res = np.stack([z[t] for z in Z])                   # (N, n_eval, 3 designs, 3 metrics)
            bim = np.stack([z[t + "_bim"] for z in Z])
            fb = np.stack([z[t + "_fbim"] for z in Z])
            loss = res[:, :, 2, 0] - res[:, :, 0, 0]
            print(f"eta={eta / 10} sigma_e={s:2d} m: log det J loss vs known positions {loss.mean():.2f}; "
                  f"median sqrt(CRB) {np.median(res[..., 0, 2]):.1f} m (known positions "
                  f"{np.median(res[..., 2, 2]):.1f}); expected-FIM design: weighted objective "
                  f"{np.mean(fb[:, 1] - fb[:, 0]):+.2f} (higher in {100 * np.mean(fb[:, 1] > fb[:, 0]):.0f}%), "
                  f"sensing part {np.mean(bim[:, 1] - bim[:, 0]):+.2f}")


def predicted_state_eq():
    fs = _files("robust_eq")
    if not fs:
        return _missing("predicted_state_eq")
    Z = [np.load(f) for f in fs]
    O = [np.load(os.path.join(RES, "robust", os.path.basename(f))) for f in fs]
    _head("Errors in the predicted state under J_eq, Section V-G", len(Z))
    nom, rob, orc, jnom, jrob, jorc = range(6)                  # designs, as in exp_robust_eq.py
    lj, le, rme = 0, 1, 3                                       # log det J, log det J_eq, sqrt(CRB) under J_eq
    pair = max(float(np.abs(z[t][:, jnom, :3] - o[t][:, 0]).max()) for z, o in zip(Z, O)
               for t in (f"eta{e}_s{s}" for e in (2, 5, 8) for s in (10, 25, 50)))
    runs = capped = stalled = 0
    for z in Z:
        for e in (0, 2, 5, 8):
            for s in (10, 25, 50):
                d = z[f"eta{e}_s{s}_diag"]                      # (n_eval, 6, 3): iterations, converged, stalled
                for i in range(6):
                    if np.isnan(d[0, i, 0]) or (i in (nom, jnom) and s != 10):
                        continue                                # a nominal design serves every sigma_e
                    r = d[:, i] if i in (orc, jorc) else d[:1, i]
                    runs, capped, stalled = runs + len(r), capped + int(np.sum(r[:, 1] == 0)), stalled + int(r[:, 2].sum())
    print(f"J-designs recomputed here vs results/robust: largest difference {pair:.1e}; design runs {runs}, "
          f"stopped at the iteration cap {capped}, stalled {stalled}")
    for e in (0, 2, 5, 8):
        for s in (10, 25, 50):
            t = f"eta{e}_s{s}"
            R = np.stack([z[t] for z in Z])                     # (N, n_eval, 6 designs, 5 metrics)
            Jn = R[:, :, jnom]
            Jo = R[:, :, jorc] if e == 0 else np.stack([o[t] for o in O])[:, :, 2]
            loss, loss_j = R[:, :, orc, le] - R[:, :, nom, le], Jo[..., lj] - Jn[..., lj]
            adv, known = R[:, :, nom, le] - Jn[..., le], R[:, :, orc, le] - Jo[..., le]
            gain = R[:, :, rob, le] - R[:, :, nom, le]
            m, h = _ci(adv.mean(1))                             # over realizations
            print(f"eta={e / 10} sigma_e={s:2d} m: loss of the J_eq-design in log det J_eq {loss.mean():.2f} (J-design "
                  f"in log det J {loss_j.mean():.2f}; larger in {100 * np.mean(loss > loss_j):.0f}% of draws); under J_eq "
                  f"at the truth, J_eq- minus J-design {m:.2f} +- {h:.2f}, positive in {100 * np.mean(adv > 0):.0f}% "
                  f"(positions known {known.mean():.2f})")
            print(f"    expected-J_eq design minus J_eq-design {gain.mean():+.2f}, positive in {100 * np.mean(gain > 0):.0f}%, "
                  f"{100 * gain.mean() / loss.mean():.0f}% of the loss; median sqrt(CRB) under J_eq: J_eq-design "
                  f"{np.median(R[:, :, nom, rme]):.1f} m, expected-J_eq {np.median(R[:, :, rob, rme]):.1f}, J-design "
                  f"{np.median(Jn[..., rme]):.1f}, positions known {np.median(R[:, :, orc, rme]):.1f}")
            if e == 0:                                          # the expected-J design is run at eta = 0 only
                vj = R[:, :, rob, le] - R[:, :, jrob, le]
                mv, hv = _ci(vj.mean(1))
                print(f"    expected-J_eq minus expected-J design under J_eq at the truth {mv:+.2f} +- {hv:.2f}, "
                      f"positive in {100 * np.mean(vj > 0):.0f}% of draws; median sqrt(CRB) under J_eq: expected-J "
                      f"{np.median(R[:, :, jrob, rme]):.1f} m")


def estimation():
    fs = _files("estimation")
    if not fs:
        return _missing("estimation")
    Z = [np.load(f) for f in fs]
    dw = Z[0]["dwells"]
    names = ("ML known gains / J", "ML unknown gains / J_eq", "bearings / J_rx")
    _head("Estimators against the bounds, Section V-G (RMSE / sqrt(CRB), median)", len(Z))
    for tag in ("J_eta0", "J_eta5", "J_eta9", "Jeq_eta0", "Jeq_eta5", "Jeq_eta9"):
        A = np.stack([z[tag] for z in Z])                       # (N, n_dwell, Q, 6)
        for i in range(A.shape[1]):
            r = [np.median(A[:, i, :, e] / A[:, i, :, 3 + e]) for e in range(3)]
            lab = f"L={dw[i]}" if A.shape[1] > 1 else "L=2048"
            print(f"{tag:9s} {lab:7s} " + "  ".join(f"{n}: {x:.2f}" for n, x in zip(names, r)))
    print("median RMSE (m) at L = 2048, estimators as above, and median sqrt(CRB) of J, J_eq, J_rx:")
    for tag in ("J_eta0", "J_eta5", "J_eta9", "Jeq_eta0", "Jeq_eta5", "Jeq_eta9"):
        A = np.stack([z[tag] for z in Z])
        i = list(dw).index(2048) if A.shape[1] > 1 else 0
        print(f"  {tag:9s} RMSE " + " ".join(f"{np.median(A[:, i, :, e]):6.2f}" for e in range(3))
              + "   sqrt(CRB) " + " ".join(f"{np.median(A[:, i, :, 3 + e]):6.2f}" for e in range(3)))
    if "J_eta5_sqerr" in Z[0].files:
        E = np.stack([z["J_eta5_sqerr"] for z in Z])               # (N, n_dwell, Q, trials, 3)
        C = np.stack([z["J_eta5"] for z in Z])
        for i in range(E.shape[1]):
            o = [np.mean(np.sqrt(E[:, i, :, :, e]) > 5 * C[:, i, :, 3 + e][..., None]) for e in range(3)]
            print(f"  eta=0.5, L={dw[i]}: trials with error above 5 sqrt(CRB): "
                  + "  ".join(f"{n} {100 * x:.1f}%" for n, x in zip(names, o)))


# --------------------------------------------------------------------- V-H
def leakage():
    f = os.path.join(RES, "leakage", "leakage.npz")
    if not os.path.exists(f):
        return _missing("leakage")
    z = np.load(f)
    _head("How sensing steers the beams, Proposition 4 and Section V-H", len(z["eta2_share"]) // 2)
    for eta in (2, 5, 8):
        t = f"eta{eta}_"
        print(f"eta={eta / 10}: sensing share of beam power median {100 * np.median(z[t + 'share']):.1f}%; "
              f"in sensing subspace median {100 * np.median(z[t + 'insub']):.0f}%; leakage lowered by "
              f"{-np.median(z[t + 'supp_own']):.1f} dB (own cell), {-np.median(z[t + 'supp_oth']):.1f} dB (other cell); "
              f"bound ratio max {z[t + 'viol'].max():.2f}; fixed-point residual max {z[t + 'resid'].max():.1e}")


# --------------------------------------------------------------------- V-I
def scaling():
    A, N, _ = _stack("scaling")
    if A is None:
        return _missing("scaling")
    M = A["M_sweep"]                                            # (N, 4 M, 4 eta, 4)
    _head("Scaling, Section V-I", N)
    print("M = 8/16/32/64 at eta=0.5: rate", M[:, :, 1, 0].mean(0), "| median sqrt(CRB)",
          np.median(M[:, :, 1, 3], 0), "| optimism", (M[:, :, 1, 1] - M[:, :, 1, 2]).mean(0))
    print("optimism over all M and eta: range", (M[..., 1] - M[..., 2]).mean(0).min().round(3),
          "to", (M[..., 1] - M[..., 2]).mean(0).max().round(3))
    for Q in (1, 2, 3):
        x, lp = A[f"Q{Q}"], A[f"Q{Q}_logdet_prior"]
        print(f"Q={Q} at eta=0: information per target beyond the prior "
              f"{((x[:, 0, 1] - lp) / Q).mean():.2f} nat; optimism {(x[:, 0, 1] - x[:, 0, 2]).mean():.2f}")


# --------------------------------------------------------------------- Remark 1
def epsilon():
    from sim.exp_epsilon import check, OUTDIR
    runs = [(s, 6) for s in (7, 13, 21, 99)] + [(42, 16)]
    if not all(os.path.exists(os.path.join(OUTDIR, f"seed{s}_starts{n}.npz")) for s, n in runs):
        return _missing("epsilon")
    _head("Weighted sum against the epsilon-constraint, Remark 1 (tolerance 1e-3)", len(runs))
    for s, n in runs:
        E = np.load(os.path.join(OUTDIR, f"seed{s}_starts{n}.npz"))["all_points"]
        W = np.load(os.path.join(OUTDIR, f"seed{s}_wsdense.npz"))["ws"]
        below, wd = check(E, W, 1e-3)
        print(f"realization {s:2d}, {n} starts: {len(below)} points below the 101-point hull "
              f"(max {max((b[2] for b in below), default=0.0):.4f} nat); "
              f"weighted-sum points dominated: {wd}")


# --------------------------------------------------------------------- V-J
def deepmimo():
    A, N, _ = _stack("deepmimo")
    if A is None:
        return _missing("deepmimo")
    _head("Ray-traced wideband channels, Section V-J and Fig. 3", N)
    print("eta:", E11)
    print("rate, narrowband design, narrowband model  :", A["nb_rate"].mean(0))
    print("rate, narrowband design, 64 subcarriers    :", A["nb_rate_wbeval"].mean(0))
    print("rate, wideband design, 64 subcarriers      :", A["wb_rate"].mean(0))
    print("log det J, narrowband / wideband design    :", A["nb_U_J"].mean(0)[[0, 5, 10]], A["wb_U_J"].mean(0)[[0, 5, 10]])
    d = A["wb_rate"] - A["nb_rate_wbeval"]
    print("wideband minus narrowband design, rate on 64 subcarriers:", d.mean(0),
          f" (negative in {100 * np.mean(d < -1e-6):.1f}% of cases)")
    gap0 = A["U_cert"][:, 0] - A["nb_U_J"][:, 0]
    print(f"certified gap at eta=0 (narrowband model): mean {gap0.mean():.3f}, max {gap0.max():.3f}")
    sc = A["nb_eta1_rate_per_sc"]
    print(f"narrowband design at eta=1, per-subcarrier rate: mean {sc.mean():.1f}, "
          f"spread (p90-p10 within a realization) median {np.median(np.percentile(sc, 90, 1) - np.percentile(sc, 10, 1)):.1f}")
    print("ratio of the narrowband design's rate on 64 subcarriers to its modeled rate:",
          (A["nb_rate_wbeval"].mean(0) / A["nb_rate"].mean(0)).round(3))
    for t in ("nb", "wb"):
        if f"{t}_conv" in A:
            print(f"{t} design: median iterations", np.median(A[f"{t}_iters"], 0),
                  " fraction at tolerance", A[f"{t}_conv"].mean(0).round(3))
    print("rate at eta=0.1 as a fraction of the curve's maximum (mean rates): narrowband model %.3f, "
          "narrowband design on subcarriers %.3f, wideband design %.3f" % tuple(
              A[k].mean(0)[1] / A[k].mean(0).max() for k in ("nb_rate", "nb_rate_wbeval", "wb_rate")))
    print("log det J, wideband minus narrowband design, mean per eta:", (A["wb_U_J"] - A["nb_U_J"]).mean(0))
    if "nb_inr" in A:
        gap = A["U_cert"] - (E11 * A["nb_rate"] + (1 - E11) * A["nb_U_J"])
        print("narrowband design, median INR (dB) per eta:", np.median(10 * np.log10(A["nb_inr"]), 0).round(1))
        print("certified gap, median per eta:", np.median(gap, 0).round(3))
        print("interference term / gap, median per eta > 0:",
              np.median(E11[1:] * A["nb_ifgap"][:, 1:] / gap[:, 1:], 0).round(3))
    # paired dominance on the subcarriers: does a baseline point beat a design point?
    tau = np.linspace(0.0, 1.0, A["ts"].shape[1])
    rts = tau[None, :] * A["nb_rate_wbeval"][:, -1:] + (1 - tau[None, :]) * A["nb_rate_wbeval"][:, :1]
    base = [(A["heur"][:, :, 3], A["heur"][:, :, 1], "heuristic"), (rts, A["ts"][:, :, 1], "time-sharing")]
    for rk, sk, lab in (("nb_rate_wbeval", "nb_U_J", "narrowband design"), ("wb_rate", "wb_U_J", "wideband design")):
        for rb, sb, bl in base:
            r, u = A[rk][:, :, None], A[sk][:, :, None]
            dom = (rb[:, None, :] >= r - 1e-9) & (sb[:, None, :] >= u - 1e-9) & \
                  ((rb[:, None, :] > r + 1e-6) | (sb[:, None, :] > u + 1e-6))
            print(f"  {bl} points dominating a {lab} point: {int(dom.any(2).sum())} of {r.size}")


STUDIES = {f.__name__: f for f in (separability, main, optimism, centering, tightness, bound_eq,
                                   convergence, cooperation, robustness, predicted_state,
                                   predicted_state_eq, estimation,
                                   leakage, scaling, epsilon, deepmimo)}

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    for name in (sys.argv[1:] or list(STUDIES)):
        STUDIES[name]()
