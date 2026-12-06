"""fig_scaling.py -- 2-panel figure merging the antenna and target-count sweeps.

Panel (a): sum rate versus number of antennas M, at four operating points eta.
Panel (b): tradeoff curves for Q = 1, 2, 3 targets.

The two panels carry different abscissae (M and log det J), so each keeps its own
x-label; there is no shared supxlabel as in fig_cooperation_modes.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pub_style import apply_style, PALETTE, save_figure, add_legend

Q_VALUES = [1, 2, 3]


def main():
    apply_style()
    import matplotlib.pyplot as plt

    here = os.path.dirname(os.path.abspath(__file__))
    res = os.path.join(here, "..", "results")
    ant = np.load(os.path.join(res, "antennas_sweep.npz"), allow_pickle=True)
    tgt = np.load(os.path.join(res, "targets_sweep.npz"), allow_pickle=True)

    colors = [PALETTE["red"], PALETTE["blue"], PALETTE["green"], PALETTE["purple"]]
    markers = ["o", "s", "^", "D"]

    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.3))

    # ---- panel (a): antenna scaling ----
    M_values = np.asarray(ant["M_values"]).astype(int)
    sum_rates = np.asarray(ant["sum_rates"])              # (n_eta, n_M)
    sr_std = ant["sum_rates_std"] if "sum_rates_std" in ant.files else None
    eta_levels = (np.asarray(ant["eta_levels"]) if "eta_levels" in ant.files
                  else np.array([0.3, 0.5, 0.7, 0.9]))
    for i, eta in enumerate(eta_levels):
        y = sum_rates[i]
        axes[0].plot(M_values, y, "-", color=colors[i % len(colors)],
                     marker=markers[i % len(markers)], markersize=4,
                     markerfacecolor="white", markeredgewidth=0.9,
                     label=rf"$\eta={float(eta):.1f}$")
        if sr_std is not None:
            s = np.asarray(sr_std)[i]
            axes[0].fill_between(M_values, y - s, y + s,
                                 color=colors[i % len(colors)], alpha=0.12,
                                 linewidth=0)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(M_values)
    axes[0].set_xticklabels([str(m) for m in M_values])
    axes[0].set_xlabel(r"Antennas $M$")
    axes[0].set_ylabel("Sum rate  (bps/Hz)")
    axes[0].text(0.97, 0.04, "(a)", transform=axes[0].transAxes,
                 fontsize=9, va="bottom", ha="right")
    add_legend(axes[0], loc="upper left", ncol=2, framealpha=0.55, fontsize=6.0)

    # ---- panel (b): target count ----
    for i, q in enumerate(Q_VALUES):
        sk, rk = f"sensing_Q{q}_mean", f"rate_Q{q}_mean"
        if sk not in tgt.files or rk not in tgt.files:
            sk, rk = f"sensing_Q{q}", f"rate_Q{q}"
        s = np.asarray(tgt[sk])
        r = np.asarray(tgt[rk])
        o = np.argsort(s)
        axes[1].plot(s[o], r[o], "-", color=colors[i], marker=markers[i],
                     markevery=2, markersize=4, markerfacecolor="white",
                     markeredgewidth=0.9, label=rf"$Q={q}$")
        rstd = f"rate_Q{q}_std"
        if rstd in tgt.files:
            rs = np.asarray(tgt[rstd])[o]
            axes[1].fill_between(s[o], r[o] - rs, r[o] + rs, color=colors[i],
                                 alpha=0.12, linewidth=0)
    axes[1].set_xlabel(r"$\log\det(\mathbf{J})$  (nats)")
    axes[1].text(0.03, 0.97, "(b)", transform=axes[1].transAxes,
                 fontsize=9, va="top")
    add_legend(axes[1], loc="lower left", framealpha=0.55, fontsize=6.0)

    fig.tight_layout(pad=0.2, w_pad=0.6)
    save_figure(fig, "fig_scaling")
    plt.close(fig)


if __name__ == "__main__":
    main()
