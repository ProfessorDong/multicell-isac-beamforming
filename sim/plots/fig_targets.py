"""fig_targets.py -- Pareto frontiers for different target counts Q."""

import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pub_style import apply_style, PALETTE, FIG_SIZE_SINGLE, save_figure, add_legend


Q_VALUES = [1, 2, 3]


def main():
    apply_style()
    import matplotlib.pyplot as plt

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "..", "results", "targets_sweep.npz")
    data = np.load(data_path, allow_pickle=True)

    colors = [PALETTE["red"], PALETTE["blue"], PALETTE["green"]]
    markers = ["o", "s", "^"]

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    for i, q in enumerate(Q_VALUES):
        s_key = f"sensing_Q{q}_mean"
        r_key = f"rate_Q{q}_mean"
        s_std = f"sensing_Q{q}_std"
        r_std = f"rate_Q{q}_std"
        if s_key in data.files and r_key in data.files:
            s = np.asarray(data[s_key])
            r = np.asarray(data[r_key])
        else:
            s = np.asarray(data[f"sensing_Q{q}"])
            r = np.asarray(data[f"rate_Q{q}"])
        order = np.argsort(s)
        ax.plot(s[order], r[order], "-", color=colors[i],
                marker=markers[i], markevery=2,
                markerfacecolor="white", markeredgewidth=1.0,
                label=rf"$Q={q}$")
        # Error band on rate axis
        if r_std in data.files:
            rs = np.asarray(data[r_std])[order]
            ax.fill_between(s[order], r[order] - rs, r[order] + rs,
                             color=colors[i], alpha=0.12, linewidth=0)

    ax.set_xlabel(r"Sensing utility $\log\det(\mathbf{J})$  (nats)")
    ax.set_ylabel("Sum rate  (bps/Hz)")
    add_legend(ax, loc="lower left", framealpha=0.55)
    fig.tight_layout(pad=0.3)
    save_figure(fig, "fig_targets")
    plt.close(fig)


if __name__ == "__main__":
    main()
