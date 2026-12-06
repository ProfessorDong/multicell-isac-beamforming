"""fig_cooperation_deepmimo.py -- Cooperation gain under DeepMIMO channels."""

import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pub_style import apply_style, PALETTE, FIG_SIZE_SINGLE, save_figure, add_legend


def main():
    apply_style()
    import matplotlib.pyplot as plt

    script_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(script_dir, "..", "results", "cooperation_deepmimo.npz")
    if not os.path.exists(path):
        # Fall back to synthetic
        path = os.path.join(script_dir, "..", "results", "cooperation.npz")
    if not os.path.exists(path):
        print("No cooperation data; skipping.")
        return

    data = np.load(path, allow_pickle=True)
    series = [
        ("Full cooperation",    "sensing_full",    "rate_full",    PALETTE["red"],   "-",  "o"),
        ("Partial cooperation", "sensing_partial", "rate_partial", PALETTE["blue"],  "--", "s"),
        ("No cooperation",      "sensing_none",    "rate_none",    PALETTE["green"], "-.", "^"),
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
                markevery=2, markerfacecolor="white", markeredgewidth=1.0, label=lbl)

    ax.set_xlabel(r"Sensing utility $\log\det(\mathbf{J})$  (nats)")
    ax.set_ylabel("Sum rate  (bps/Hz)")
    add_legend(ax, loc="upper right")
    fig.tight_layout(pad=0.3)
    save_figure(fig, "fig_cooperation_deepmimo")
    plt.close(fig)


if __name__ == "__main__":
    main()
