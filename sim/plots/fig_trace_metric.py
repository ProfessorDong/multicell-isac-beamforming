"""fig_trace_metric.py -- 2-panel: log det J vs. tr(J^-1) metric robustness."""

import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pub_style import apply_style, PALETTE, save_figure, add_legend


def _fetch(data, key):
    if key + "_mean" in data.files:
        return np.asarray(data[key + "_mean"])
    if key in data.files:
        return np.asarray(data[key])
    return None


def main():
    apply_style()
    import matplotlib.pyplot as plt

    script_dir = os.path.dirname(os.path.abspath(__file__))
    res = os.path.join(script_dir, "..", "results")

    pf = np.load(os.path.join(res, "pareto_frontier.npz"), allow_pickle=True)
    tm_path = os.path.join(res, "trace_metric.npz")

    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.3))
    # Left panel: log det J (D-optimal), from synthetic pareto
    s_l = _fetch(pf, "sensing_proposed")
    r_l = _fetch(pf, "rate_proposed")
    r_std = pf.get("rate_proposed_std", None)
    ax = axes[0]
    if r_std is not None:
        ax.fill_between(s_l, r_l - r_std, r_l + r_std,
                        color=PALETTE["red"], alpha=0.15, linewidth=0)
    ax.plot(s_l, r_l, "-", color=PALETTE["red"], linewidth=1.4,
            marker="o", markevery=2, markersize=5, markerfacecolor="white",
            markeredgewidth=0.9)
    ax.set_xlabel(r"$\log\det(\mathbf{J})$  (nats)", fontsize=9)
    ax.set_ylabel("Sum rate  (bps/Hz)", fontsize=9)
    ax.text(0.03, 0.97, "(a) D-opt", transform=ax.transAxes,
            fontsize=9, va="top")
    ax.tick_params(labelsize=8)

    # Right panel: tr(J^-1) (A-optimal)
    ax = axes[1]
    if os.path.exists(tm_path):
        tm = np.load(tm_path, allow_pickle=True)
        r_a = _fetch(tm, "rate")
        ti = _fetch(tm, "traceJinv")
        order = np.argsort(ti)
        ti_s = ti[order]
        r_s = r_a[order]
        ax.plot(ti_s, r_s, "-", color=PALETTE["red"], linewidth=1.4,
                marker="o", markevery=2, markersize=5, markerfacecolor="white",
                markeredgewidth=0.9)
        ax.set_xscale("log")
    else:
        ax.text(0.5, 0.5, "trace metric data\nnot yet produced",
                ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel(r"$\mathrm{tr}(\mathbf{J}^{-1})$  (m$^2$)", fontsize=9)
    ax.text(0.03, 0.97, "(b) A-opt", transform=ax.transAxes,
            fontsize=9, va="top")
    ax.tick_params(labelsize=8)

    fig.tight_layout(pad=0.2, w_pad=0.6)
    save_figure(fig, "fig_trace_metric")
    plt.close(fig)


if __name__ == "__main__":
    main()
