"""fig_antennas.py -- Sum rate vs antenna count M, at several eta."""

import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pub_style import apply_style, PALETTE, FIG_SIZE_SINGLE, save_figure, add_legend


def main():
    apply_style()
    import matplotlib.pyplot as plt

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "..", "results", "antennas_sweep.npz")
    data = np.load(data_path, allow_pickle=True)
    M_values = np.asarray(data["M_values"]).astype(int)
    sum_rates = np.asarray(data["sum_rates"])          # (n_eta, n_M)
    sum_rates_std = data.get("sum_rates_std", None)
    eta_levels = data.get("eta_levels", None)
    if eta_levels is not None:
        eta_levels = np.asarray(eta_levels)
    else:
        eta_levels = np.array([0.3, 0.5, 0.7, 0.9])

    colors = [PALETTE["red"], PALETTE["blue"], PALETTE["green"], PALETTE["purple"]]
    markers = ["o", "s", "^", "D"]

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    for i, eta in enumerate(eta_levels):
        y = sum_rates[i]
        ax.plot(M_values, y, "-", color=colors[i % len(colors)],
                marker=markers[i % len(markers)],
                markerfacecolor="white", markeredgewidth=1.0,
                label=rf"$\eta={float(eta):.1f}$")
        if sum_rates_std is not None:
            s = np.asarray(sum_rates_std)[i]
            ax.fill_between(M_values, y - s, y + s,
                             color=colors[i % len(colors)], alpha=0.12, linewidth=0)

    ax.set_xlabel(r"Number of antennas $M$")
    ax.set_ylabel("Sum rate  (bps/Hz)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(M_values)
    ax.set_xticklabels([str(m) for m in M_values])
    add_legend(ax, loc="upper left", ncol=2)
    fig.tight_layout(pad=0.3)
    save_figure(fig, "fig_antennas")
    plt.close(fig)


if __name__ == "__main__":
    main()
