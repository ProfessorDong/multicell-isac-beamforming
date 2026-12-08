"""
gen_tikz.py -- emit publication-grade PGFPlots figures from the verified data.

Each figure is written as a standalone LaTeX document sized at exactly the
dimensions at which it appears in the manuscript, so that it is included at
natural size and the label fonts are neither scaled nor resampled.  Text is set
in the document's own Times face, matching IEEEtran.

Run with:  python sim/plots/tikz/gen_tikz.py
"""

import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results")
OUT = HERE

# Paul Tol bright palette, as used by the matplotlib figures
C = dict(blue="4477AA", red="EE6677", green="228833", yellow="CCBB44",
         cyan="66CCEE", purple="AA3377", grey="BBBBBB", orange="EE7733",
         teal="44AA99")

PREAMBLE = r"""\documentclass[border=1pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{pgfplots.groupplots}
"""


def _colors():
    return "\n".join(r"\definecolor{c%s}{HTML}{%s}" % (k, v) for k, v in C.items())


AXIS = r"""
\pgfplotsset{
  isac/.style={
    width=%(w)s, height=%(h)s,
    scale only axis,
    tick label style={font=\fontsize{7.1}{8.4}\selectfont},
    label style={font=\fontsize{8.2}{9.6}\selectfont},
    legend style={font=\fontsize{6.4}{7.5}\selectfont, draw=black!30,
                  fill=white, fill opacity=0.62, text opacity=1,
                  inner sep=1.4pt, row sep=-1.2pt},
    axis line style={line width=0.35pt, black!65},
    tick style={line width=0.32pt, black!65},
    grid style={line width=0.25pt, black!14},
    major grid style={line width=0.25pt, black!14},
    every axis plot/.append style={line width=0.7pt},
    xlabel near ticks, ylabel near ticks,
    grid=major,
  }
}
"""


def _fontstyle(fs):
    """Per-figure override of the isac tick / label / legend font sizes."""
    t, l, g = fs
    return (r"\pgfplotsset{isac/.append style={"
            r"tick label style={font=\fontsize{%.1f}{%.1f}\selectfont},"
            r"label style={font=\fontsize{%.1f}{%.1f}\selectfont},"
            r"legend style={font=\fontsize{%.1f}{%.1f}\selectfont}}}"
            % (t, t * 1.18, l, l * 1.17, g, g * 1.17))


def _legendfont(fs):
    """Per-figure override of the legend font size alone (tick and label sizes unchanged)."""
    return (r"\pgfplotsset{isac/.append style={legend style={font=\fontsize{%.1f}{%.1f}\selectfont}}}"
            % (fs, fs * 1.17))


def _fmt(x, y, prec=5):
    return " ".join("(%.*g,%.*g)" % (prec, a, prec, b) for a, b in zip(x, y))


def coords(x, y, prec=5):
    return "coordinates {%s}" % _fmt(np.asarray(x, float), np.asarray(y, float), prec)


def band(x, lo, hi, color, opacity=0.16):
    """A filled confidence band as a single closed path."""
    x = np.asarray(x, float); lo = np.asarray(lo, float); hi = np.asarray(hi, float)
    m = np.isfinite(x) & np.isfinite(lo) & np.isfinite(hi)
    x, lo, hi = x[m], lo[m], hi[m]
    pts = list(zip(x, lo)) + list(zip(x[::-1], hi[::-1]))
    s = " ".join("(%.5g,%.5g)" % p for p in pts)
    return (r"\addplot[draw=none, fill=c%s, fill opacity=%.2f, forget plot] "
            r"coordinates {%s} \closedcycle;" % (color, opacity, s))


def write(name, body, w="2.00in", h="0.84in", extra=""):
    src = (PREAMBLE + _colors() + "\n" + (AXIS % dict(w=w, h=h)) + extra +
           "\n\\begin{document}\n" + body + "\n\\end{document}\n")
    p = os.path.join(OUT, name + ".tex")
    open(p, "w").write(src)
    return p


def load(n):
    return np.load(os.path.join(RES, n), allow_pickle=True)


def ci(mean, std, N):
    """95% normal-approximation confidence interval on the MEAN.

    The manuscript states that a standard deviation describes the dispersion of
    realizations and supports no inferential claim, so the bands drawn here are
    intervals on the mean, not +/- 1 sigma spreads.
    """
    h = 1.96 * np.asarray(std, float) / np.sqrt(float(N))
    return np.asarray(mean, float) - h, np.asarray(mean, float) + h


def bound_path(eta, obj, s_lo, r_ref_s, r_ref_r, y_floor, npts=200):
    """Boundary of the certified outer region

        {(S,R) : eta*R + (1-eta)*S <= obj(eta) for every tested eta}.

    The eta = 0 constraint is a *vertical* face S <= obj(0), and on ray-traced
    channels it is the only face that is tight (median slack 0.078 nat).  An
    earlier version skipped eta = 0 to avoid dividing by it, so it drew only
    the sloped faces -- exactly the part of the bound that is loose -- and ran
    them to the right of the vertical face, into a region the bound already
    excludes.  The path returned here is the true boundary: up the vertical
    face, then leftward along the lower envelope of the sloped faces.
    """
    eta = np.asarray(eta, float)
    obj = np.asarray(obj, float)
    ok = np.isfinite(obj)
    z = ok & (eta <= 1e-3)
    s_face = float(np.min(obj[z])) if z.any() else float(np.max(r_ref_s))
    S = np.linspace(s_lo, s_face, npts)
    R = np.full_like(S, np.inf)
    for e, v in zip(eta[ok], obj[ok]):
        if e > 1e-3:
            R = np.minimum(R, (v - (1 - e) * S) / e)
    # r_ref_s (the sensing utility of the proposed curve) is DECREASING in eta,
    # and np.interp requires increasing x.  Interpolating the raw arrays returns
    # nonsense and truncates the envelope at the wrong abscissa, hiding a valid
    # portion of the bound; sort first.
    o = np.argsort(r_ref_s)
    xs, ys = np.asarray(r_ref_s)[o], np.asarray(r_ref_r)[o]
    r_at = np.interp(S, xs, ys, left=ys[0], right=ys[-1])
    # Display cap.  The sloped faces diverge as eta -> 0, so some ceiling is
    # needed; tying it to the span of the plotted data keeps the axis readable
    # without deciding how loose the bound is allowed to look.
    lo_r, hi_r = float(np.min(r_ref_r)), float(np.max(r_ref_r))
    cap = hi_r + 0.25 * (hi_r - lo_r)
    m = np.isfinite(R) & (R >= r_at) & (R < cap)
    if not m.any():
        return np.array([]), np.array([])
    Sk, Rk = S[m], R[m]
    px, py = [s_face], [y_floor]
    if Sk[-1] < s_face - 1e-9:
        px.append(s_face); py.append(cap)
    px += list(Sk[::-1]); py += list(Rk[::-1])
    return np.asarray(px), np.asarray(py)


def boot_ci(raw, n_boot=10000, seed=20260912):
    """Percentile bootstrap 95% interval on the mean of each column."""
    raw = np.asarray(raw, float)
    N = raw.shape[0]
    rng = np.random.default_rng(seed)
    bs = raw[rng.integers(0, N, size=(n_boot, N))].mean(axis=1)
    return np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)


def _stack(dirname, keys):
    """Stack per-realization arrays saved as results/<dirname>/seed_*.npz."""
    d = os.path.join(RES, dirname)
    fs = sorted(f for f in os.listdir(d)
                if f.startswith("seed_") and f.endswith(".npz") and ".tmp" not in f)
    data = [np.load(os.path.join(d, f), allow_pickle=True) for f in fs]
    return {k: np.stack([np.asarray(z[k], float) for z in data]) for k in keys}, len(fs)


def _mean(A):
    return np.nanmean(A, axis=0)


def _note(N, at=(0.985, 0.04, "south east"), fsz=6.4):
    x, y, a = at
    return (r"\node[anchor=%s, font=\fontsize{%.1f}{%.1f}\selectfont, black!55] "
            r"at (rel axis cs:%.3f,%.3f) {$N_{\mathrm{MC}}=%d$};" % (a, fsz, fsz * 1.18, x, y, N))


# Line styles shared by every tradeoff panel, so that a method looks the same
# wherever it appears.
STY = dict(
    J=r"cred, line width=1.0pt, mark=o, mark size=1.2pt, mark repeat=2, "
      r"mark options={fill=white, line width=0.5pt}",
    Jeq=r"cblue, line width=1.0pt, mark=square, mark size=1.1pt, mark repeat=2, "
        r"mark options={fill=white, line width=0.5pt}",
    bound=r"black!75, dashed, line width=0.8pt",
    sdr=r"cteal, dash dot, line width=0.8pt, mark=x, mark size=1.8pt, "
        r"mark options={solid, line width=0.6pt}",
    heur=r"cgreen, mark=triangle*, mark size=1.4pt, mark repeat=2, "
         r"mark options={fill=white, line width=0.5pt}",
    ts=r"cpurple, densely dotted, line width=0.8pt",
    rzf=r"corange, dashed, mark=diamond*, mark size=1.4pt, mark repeat=2, "
        r"mark options={solid, fill=white, line width=0.5pt}",
)


# ----------------------------------------------------------------- Fig. 1
def fig_tradeoff():
    """Two stacked panels: (a) under J with the certified bound, (b) under J_eq."""
    keys = ["J_rate", "J_U_J", "J_U_Jeq", "Jeq_rate", "Jeq_U_Jeq",
            "heur", "rzf", "ts", "babu", "U_cert"]
    A, N = _stack("main", keys)
    eta = np.linspace(0.0, 1.0, 11)
    rJ, sJ, sJe = _mean(A["J_rate"]), _mean(A["J_U_J"]), _mean(A["J_U_Jeq"])
    rE, sE = _mean(A["Jeq_rate"]), _mean(A["Jeq_U_Jeq"])
    loJ, hiJ = boot_ci(A["J_rate"])
    loE, hiE = boot_ci(A["Jeq_rate"])
    H, Z, T, S = (_mean(A[k]) for k in ("heur", "rzf", "ts", "babu"))
    # The coordinated-SDR baseline fails at a few (realization, floor) pairs;
    # average a floor only where at least 95% of realizations returned a design.
    S[np.mean(np.isfinite(A["babu"][:, :, 0]), axis=0) < 0.95] = np.nan
    ok = np.isfinite(S[:, 0])

    y_all = np.concatenate([rJ, rE, H[:, 0], Z[:, 0], T[:, 0], S[ok, 0]])
    y_floor = float(y_all.min()) - 0.04 * float(np.ptp(y_all))
    Bx, By = bound_path(eta, _mean(A["U_cert"]), float(sJ.min()) - 1.0, sJ, rJ, y_floor)

    def panel(col, curves):
        L = []
        for (x, lo, hi, c) in curves.get("bands", []):
            L.append(band(x, lo, hi, c))
        for st, x, y, lab in curves["lines"]:
            L.append(r"\addplot[%s] %s;" % (STY[st], coords(x, y)))
            if lab:
                L.append(r"\addlegendentry{%s}" % lab)
            else:
                L[-1] = L[-1].replace(r"\addplot[", r"\addplot[forget plot, ", 1)
        return L

    pa = panel(1, dict(
        bands=[(sJ, loJ, hiJ, "red")],
        lines=[("bound", Bx, By, None), ("J", sJ, rJ, None),
               ("sdr", S[ok, 1], S[ok, 0], None), ("heur", H[:, 1], H[:, 0], None),
               ("ts", T[:, 1], T[:, 0], None), ("rzf", Z[:, 1], Z[:, 0], None)]))
    pb = panel(2, dict(
        bands=[(sJe, loJ, hiJ, "red"), (sE, loE, hiE, "blue")],
        lines=[("J", sJe, rJ, r"$\mathbf{J}$-design"),
               ("Jeq", sE, rE, r"$\mathbf{J}_{\mathrm{eq}}$-design"),
               ("sdr", S[ok, 2], S[ok, 0], "Coordinated SDR"),
               ("heur", H[:, 2], H[:, 0], "Heuristic split"),
               ("ts", T[:, 2], T[:, 0], "Time-sharing"),
               ("rzf", Z[:, 2], Z[:, 0], "RZF + steering")]))
    pb.append(r"\addlegendimage{%s}\addlegendentry{Outer bound, (a)}" % STY["bound"])

    # Baselines that collapse under J_eq (RZF + steering at pure steering) are
    # clipped at the left edge rather than allowed to set the range.
    xmin = float(min(sJ.min(), sJe.min(), sE.min(), Bx.min() if len(Bx) else 0.0) - 0.6)
    xmax = float(np.ceil(max(sJ.max(), sE.max(), Bx.max() if len(Bx) else -np.inf) + 0.3))
    ymax = float(np.ceil(max(np.nanmax(By) if len(By) else 0, y_all.max()) + 1.0))
    body = (r"\begin{tikzpicture}" "\n"
            r"\begin{groupplot}[group style={group size=1 by 2, vertical sep=0.50in},"
            r" isac, xmin=%.1f, xmax=%.1f, ymin=%.2f, ymax=%.1f]" % (xmin, xmax, y_floor, ymax) + "\n"
            r"\nextgroupplot[xlabel={(a)~~Sensing utility $\log\det\mathbf{J}$ (nats)},"
            r" ylabel={Sum rate (bps/Hz)}]" "\n"
            + "\n".join(pa) + "\n" + _note(N, at=(0.02, 0.05, "south west")) + "\n"
            r"\nextgroupplot[xlabel={(b)~~Sensing utility $\log\det\mathbf{J}_{\mathrm{eq}}$ (nats)},"
            r" ylabel={Sum rate (bps/Hz)}, legend cell align=left, legend columns=3,"
            r" legend style={at={(0.468,-0.377)}, anchor=north, draw=none, fill=none,"
            r" column sep=4pt}]" "\n"
            + "\n".join(pb) + "\n"
            r"\end{groupplot}\end{tikzpicture}")
    # The legend is set at the tick-label size and placed so that the figure keeps
    # the width and height it has in the manuscript.
    return write("fig_pareto_tikz", body, w="2.86in", h="0.86in", extra=_legendfont(7.1))


# ----------------------------------------------------------------- Fig. 2
def fig_cooperation():
    """(a) Cooperation levels designed and judged under J_eq; (b) the gain of
    full cooperation over none under CSI and association errors."""
    lv = [("full", "Full", "cred", "*"), ("fusion", "Fusion only", "cblue", "square*"),
          ("cobf", "Coord.\\ BF only", "cgreen", "triangle*"), ("none", "None", "cpurple", "diamond*"),
          ("mode_bi", "Bistatic only", "corange", "pentagon*")]
    A, Na = _stack("coop_eq", [k for k, *_ in lv])
    La = []
    for k, lab, col, mk in lv:
        m = _mean(A[k])
        La.append(r"\addplot[%s, mark=%s, mark size=1.1pt, mark repeat=2, "
                  r"mark options={fill=white, line width=0.45pt}] %s;" % (col, mk, coords(m[:, 2], m[:, 0])))
        La.append(r"\addlegendentry{%s}" % lab)

    eta = np.linspace(0.0, 1.0, 11)
    src = "coop_robust_eq"
    if not os.path.isdir(os.path.join(RES, src)) or not os.listdir(os.path.join(RES, src)):
        src = "cooperation"
        print("  fig_cooperation: nuisance-aware robustness runs not found; using", src)
    keys = ["full", "none", "csi-5_full", "csi-5_none", "csi-20_full", "csi-20_none",
            "assoc10_nominal", "assoc30_nominal", "assoc50_nominal"]
    B, Nb = _stack(src, keys)
    col_eval = 2                         # judged under J_eq
    g = lambda a, b: B[a][:, :, col_eval] - B[b][:, :, col_eval]
    curves = [(g("full", "none"), "Perfect CSI", "black!80", "", "*"),
              (g("csi-20_full", "csi-20_none"), r"NMSE $-20$\,dB", "cblue", "dashed", "square*"),
              (g("csi-5_full", "csi-5_none"), r"NMSE $-5$\,dB", "ccyan", "densely dashed", "o"),
              (g("assoc10_nominal", "none"), r"$p_a=0.1$", "cgreen", "", "triangle*"),
              (g("assoc30_nominal", "none"), r"$p_a=0.3$", "corange", "", "diamond*"),
              (g("assoc50_nominal", "none"), r"$p_a=0.5$", "cred", "", "pentagon*")]
    Lb = []
    for G, lab, col, dash, mk in curves:
        lo, hi = boot_ci(G)
        Lb.append(band(eta, lo, hi, col.replace("c", "", 1) if col.startswith("c") else "grey", 0.14))
    for G, lab, col, dash, mk in curves:
        Lb.append(r"\addplot[%s, %s mark=%s, mark size=1.1pt, mark repeat=2, "
                  r"mark options={solid, fill=white, line width=0.45pt}] %s;"
                  % (col, (dash + ",") if dash else "", mk, coords(eta, _mean(G))))
        Lb.append(r"\addlegendentry{%s}" % lab)
    body = (r"\begin{tikzpicture}" "\n"
            r"\begin{groupplot}[group style={group size=2 by 1, horizontal sep=0.40in}, isac,"
            r" legend cell align=left, legend columns=2,"
            r" legend image code/.code={\draw[mark repeat=2, mark phase=2, #1] plot coordinates"
            r" {(0cm,0cm) (0.19cm,0cm) (0.38cm,0cm)};},"
            r" legend style={at={(0.5,-0.4035)}, anchor=north, draw=none, fill=none, column sep=2pt,"
            r" font=\fontsize{6.4}{7.5}\selectfont}]" "\n"
            r"\nextgroupplot[xlabel={(a)~~$\log\det\mathbf{J}_{\mathrm{eq}}$ (nats)},"
            r" ylabel={Sum rate (bps/Hz)}, legend style={at={(0.38,-0.4035)}}]" "\n"
            + "\n".join(La) + "\n" + _note(Na, at=(0.03, 0.04, "south west"), fsz=5.9) + "\n"
            r"\nextgroupplot[xlabel={(b)~~Weight $\eta$}, ylabel={Gain (nats)}, xmin=0, xmax=1,"
            r" legend style={at={(0.565,-0.4035)}}]" "\n"
            + "\n".join(Lb) + "\n" + _note(Nb, at=(0.03, 0.04, "south west"), fsz=5.9) + "\n"
            r"\end{groupplot}\end{tikzpicture}")
    return write("fig_cooperation_tikz", body, w="1.16in", h="0.86in",
                 extra=_fontstyle((6.4, 7.4, 6.4)))


# ----------------------------------------------------------------- Fig. 3
def fig_deepmimo():
    """Ray-traced channels: designs evaluated on 64 subcarriers."""
    keys = ["nb_rate", "nb_rate_wbeval", "nb_U_J", "wb_rate", "wb_U_J", "U_cert", "heur", "ts"]
    A, N = _stack("deepmimo", keys)
    eta = np.linspace(0.0, 1.0, 11)
    sN, rN, rNw = _mean(A["nb_U_J"]), _mean(A["nb_rate"]), _mean(A["nb_rate_wbeval"])
    sW, rW = _mean(A["wb_U_J"]), _mean(A["wb_rate"])
    H, T = _mean(A["heur"]), _mean(A["ts"])
    # time-sharing between the narrowband endpoints, both slots evaluated wideband
    tau = np.linspace(0.0, 1.0, T.shape[0])
    rTw = tau * rNw[-1] + (1 - tau) * rNw[0]
    lo, hi = boot_ci(A["wb_rate"])
    s_face = float(_mean(A["U_cert"])[0])          # eta = 0: sensing alone, channel-free
    L = [band(sW, lo, hi, "blue")]
    L.append(r"\addplot[%s] %s;" % (STY["Jeq"].replace("cblue", "cblue"), coords(sW, rW)))
    L.append(r"\addlegendentry{Wideband design}")
    L.append(r"\addplot[%s] %s;" % (STY["J"], coords(sN, rNw)))
    L.append(r"\addlegendentry{Narrowband design}")
    L.append(r"\addplot[cred, densely dotted, line width=0.8pt] %s;" % coords(sN, rN))
    L.append(r"\addlegendentry{Narrowband, as modeled}")
    L.append(r"\addplot[%s] %s;" % (STY["heur"], coords(H[:, 1], H[:, 3])))
    L.append(r"\addlegendentry{Heuristic split}")
    L.append(r"\addplot[%s] %s;" % (STY["ts"], coords(T[:, 1], rTw)))
    L.append(r"\addlegendentry{Time-sharing}")
    L.append(r"\addplot[%s] coordinates {(%.4f,0) (%.4f,1000)};" % (STY["bound"], s_face, s_face))
    L.append(r"\addlegendentry{Sensing bound}")
    ys = np.concatenate([rN, rNw, rW, H[:, 3], rTw])
    body = (r"\begin{tikzpicture}" "\n"
            r"\begin{axis}[isac, xlabel={Sensing utility $\log\det\mathbf{J}$ (nats)},"
            r" ylabel={Sum rate (bps/Hz)}, ymin=%.2f, ymax=%.2f," % (ys.min() - 1.0, ys.max() + 1.5) +
            r" legend cell align=left, legend columns=3,"
            r" legend image code/.code={\draw[mark repeat=2, mark phase=2, #1] plot coordinates"
            r" {(0cm,0cm) (0.19cm,0cm) (0.38cm,0cm)};},"
            r" legend style={at={(0.458,-0.347)}, anchor=north, draw=none, fill=none, column sep=3pt}]" "\n"
            + "\n".join(L) + "\n" + _note(N, at=(0.02, 0.04, "south west")) + "\n"
            r"\end{axis}\end{tikzpicture}")
    return write("fig_pareto_deepmimo_tikz", body, w="2.86in", h="1.02in", extra=_legendfont(7.1))


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["tradeoff", "cooperation", "deepmimo"]
    fns = dict(tradeoff=fig_tradeoff, cooperation=fig_cooperation, deepmimo=fig_deepmimo)
    for k in which:
        try:
            print("wrote", os.path.basename(fns[k]()))
        except FileNotFoundError as e:
            print("skipped", k, "(results not found:", e, ")")
