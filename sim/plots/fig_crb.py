"""fig_crb.py -- Per-target position RMSE bound vs sum rate."""

import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pub_style import apply_style, PALETTE, FIG_SIZE_SINGLE, save_figure, add_legend


def main():
    apply_style()
    import matplotlib.pyplot as plt

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "..", "results", "crb_vs_rate.npz")
    data = np.load(data_path, allow_pickle=True)
    rates = np.asarray(data["sum_rate"])
    rmse = np.asarray(data["rmse_bound"])  # (Q, n_eta)
    Q = rmse.shape[0]

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    colors = [PALETTE["red"], PALETTE["blue"], PALETTE["green"]]
    markers = ["o", "s", "^"]

    order = np.argsort(rates)
    rates_s = rates[order]

    for q in range(Q):
        rmse_s = rmse[q][order]
        ax.plot(rates_s, rmse_s, "-", color=colors[q % len(colors)],
                marker=markers[q % len(markers)], markevery=2,
                markerfacecolor="white", markeredgewidth=1.0,
                label=fr"Target {q+1}")
        # Error band across seeds is dominated by per-seed target-geometry
        # randomness and is not informative; omit for visual clarity.

    ax.set_yscale("log")
    ax.set_xlabel("Sum rate  (bps/Hz)")
    ax.set_ylabel(r"Position RMSE $\sqrt{\mathrm{CRB}_q}$  (m)")
    add_legend(ax, loc="upper left")
    fig.tight_layout(pad=0.3)
    save_figure(fig, "fig_crb")
    plt.close(fig)


if __name__ == "__main__":
    main()
