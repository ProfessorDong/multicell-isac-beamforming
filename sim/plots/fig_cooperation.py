"""fig_cooperation.py -- Pareto frontiers under full / partial / no cooperation."""

import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pub_style import apply_style, PALETTE, FIG_SIZE_SINGLE, save_figure, add_legend


def main():
    apply_style()
    import matplotlib.pyplot as plt

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "..", "results", "cooperation.npz")
    data = np.load(data_path, allow_pickle=True)

    series = [
        ("Full cooperation",    "sensing_full",    "rate_full",    PALETTE["red"],    "-",  "o"),
        ("Partial cooperation", "sensing_partial", "rate_partial", PALETTE["blue"],   "--", "s"),
        ("No cooperation",      "sensing_none",    "rate_none",    PALETTE["green"],  "-.", "^"),
    ]

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    for (lbl, s_k, r_k, col, ls, mk) in series:
        if s_k not in data.files:
            continue
        s = np.asarray(data[s_k])
        r = np.asarray(data[r_k])
        order = np.argsort(s)
        s, r = s[order], r[order]
        ax.plot(s, r, ls, color=col, linewidth=1.5, marker=mk,
                markevery=2, markerfacecolor="white", markeredgewidth=1.0,
                label=lbl)
        s_std_k, r_std_k = s_k + "_std", r_k + "_std"
        if r_std_k in data.files:
            rs = np.asarray(data[r_std_k])[order]
            ax.fill_between(s, r - rs, r + rs, color=col, alpha=0.12, linewidth=0)

    ax.set_xlabel(r"Sensing utility $\log\det(\mathbf{J})$  (nats)")
    ax.set_ylabel("Sum rate  (bps/Hz)")
    add_legend(ax, loc="lower left", framealpha=0.55)
    fig.tight_layout(pad=0.3)
    save_figure(fig, "fig_cooperation")
    plt.close(fig)


if __name__ == "__main__":
    main()
