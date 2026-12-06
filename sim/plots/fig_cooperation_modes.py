"""fig_cooperation_modes.py -- 2-panel figure merging cooperation and mono/bi sweeps.

Panel (a): Pareto frontiers under Full / Partial / No inter-cell cooperation.
Panel (b): Pareto frontiers with Monostatic-only / Bistatic-only / Combined sensing.
"""

import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pub_style import apply_style, PALETTE, save_figure, add_legend


def _load(path):
    return np.load(path, allow_pickle=True) if os.path.exists(path) else None


def _plot_series(ax, data, series):
    for (lbl, s_k, r_k, col, ls, mk) in series:
        if data is None or s_k not in data.files:
            continue
        s = np.asarray(data[s_k])
        r = np.asarray(data[r_k])
        order = np.argsort(s)
        s, r = s[order], r[order]
        ax.plot(s, r, ls, color=col, linewidth=1.4, marker=mk,
                markevery=2, markersize=5, markerfacecolor="white",
                markeredgewidth=0.9, label=lbl)
        r_std_k = r_k + "_std"
        if r_std_k in data.files:
            rs = np.asarray(data[r_std_k])[order]
            ax.fill_between(s, r - rs, r + rs, color=col, alpha=0.12, linewidth=0)


def main():
    apply_style()
    import matplotlib.pyplot as plt

    script_dir = os.path.dirname(os.path.abspath(__file__))
    res = os.path.join(script_dir, "..", "results")
    coop = _load(os.path.join(res, "cooperation.npz"))
    mono = _load(os.path.join(res, "mono_bi.npz"))

    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.3))

    # Panel (a): cooperation intensity
    _plot_series(axes[0], coop, [
        ("Full cooperation",    "sensing_full",    "rate_full",    PALETTE["red"],   "-",  "o"),
        ("Partial cooperation", "sensing_partial", "rate_partial", PALETTE["blue"],  "--", "s"),
        ("No cooperation",      "sensing_none",    "rate_none",    PALETTE["green"], "-.", "^"),
    ])
    axes[0].set_ylabel("Sum rate  (bps/Hz)")
    axes[0].text(0.03, 0.97, "(a)",
                 transform=axes[0].transAxes, fontsize=9, va="top")
    add_legend(axes[0], loc="lower left", framealpha=0.55, fontsize=6.5)

    # Panel (b): sensing mode composition
    _plot_series(axes[1], mono, [
        ("Mono + bistatic", "sensing_both", "rate_both", PALETTE["red"],   "-",  "o"),
        ("Monostatic only", "sensing_mono", "rate_mono", PALETTE["blue"],  "--", "s"),
        ("Bistatic only",   "sensing_bi",   "rate_bi",   PALETTE["green"], "-.", "^"),
    ])
    axes[1].text(0.03, 0.97, "(b)",
                 transform=axes[1].transAxes, fontsize=9, va="top")
    add_legend(axes[1], loc="lower left", framealpha=0.55, fontsize=6.5)

    # Single shared x-label across both panels
    fig.supxlabel(r"Sensing utility $\log\det(\mathbf{J})$  (nats)",
                  fontsize=9, y=0.02)
    fig.tight_layout(pad=0.2, w_pad=0.6, rect=[0, 0.04, 1, 1])
    save_figure(fig, "fig_cooperation_modes")
    plt.close(fig)


if __name__ == "__main__":
    main()
