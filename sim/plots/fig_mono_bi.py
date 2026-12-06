"""fig_mono_bi.py -- Pareto frontier: monostatic, bistatic, combined."""

import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pub_style import apply_style, PALETTE, FIG_SIZE_SINGLE, save_figure, add_legend


def main():
    apply_style()
    import matplotlib.pyplot as plt

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "..", "results", "mono_bi.npz")
    data = np.load(data_path, allow_pickle=True)

    series = [
        ("Mono + bistatic (combined)", "both", PALETTE["red"], "-",  "o"),
        ("Monostatic only",            "mono", PALETTE["blue"],"--", "s"),
        ("Bistatic only",              "bi",   PALETTE["green"],"-.","^"),
    ]

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    for (lbl, tag, col, ls, mk) in series:
        s = np.asarray(data[f"sensing_{tag}"])
        r = np.asarray(data[f"rate_{tag}"])
        order = np.argsort(s)
        s, r = s[order], r[order]
        ax.plot(s, r, ls, color=col, linewidth=1.5, marker=mk,
                markevery=2, markerfacecolor="white", markeredgewidth=1.0,
                label=lbl)
        r_std_k = f"rate_{tag}_std"
        if r_std_k in data.files:
            rs = np.asarray(data[r_std_k])[order]
            ax.fill_between(s, r - rs, r + rs, color=col, alpha=0.12, linewidth=0)

    ax.set_xlabel(r"Sensing utility $\log\det(\mathbf{J})$  (nats)")
    ax.set_ylabel("Sum rate  (bps/Hz)")
    add_legend(ax, loc="lower left", framealpha=0.55)
    fig.tight_layout(pad=0.3)
    save_figure(fig, "fig_mono_bi")
    plt.close(fig)


if __name__ == "__main__":
    main()
