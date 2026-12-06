"""fig_overhead.py -- Pareto frontier for different backhaul capacities C_b."""

import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pub_style import apply_style, PALETTE, FIG_SIZE_SINGLE, save_figure, add_legend


def _fmt(c):
    if not np.isfinite(c):
        return r"$C_b=\infty$"
    return rf"$C_b={int(c)}$ bits"


def main():
    apply_style()
    import matplotlib.pyplot as plt

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "..", "results", "overhead.npz")
    data = np.load(data_path, allow_pickle=True)

    C_values = data.get("C_b_values", None)
    if C_values is None:
        C_values = [10, 50, 200, np.inf]
    C_values = list(np.asarray(C_values))

    colors = [PALETTE["red"], PALETTE["orange"], PALETTE["green"], PALETTE["blue"]]
    styles = [":", "-.", "--", "-"]
    markers = ["v", "D", "s", "o"]

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    for ci, C in enumerate(C_values):
        s_k_mean = f"sensing_cb{ci}_mean"
        r_k_mean = f"rate_cb{ci}_mean"
        if s_k_mean in data.files:
            s = np.asarray(data[s_k_mean])
            r = np.asarray(data[r_k_mean])
            r_std = np.asarray(data.get(f"rate_cb{ci}_std", None)) \
                if f"rate_cb{ci}_std" in data.files else None
        else:
            s = np.asarray(data[f"sensing_cb{ci}"])
            r = np.asarray(data[f"rate_cb{ci}"])
            r_std = None
        order = np.argsort(s)
        s, r = s[order], r[order]
        ax.plot(s, r, styles[ci % len(styles)], color=colors[ci % len(colors)],
                marker=markers[ci % len(markers)], markevery=2,
                markerfacecolor="white", markeredgewidth=1.0,
                label=_fmt(float(C)))
        if r_std is not None:
            r_std = r_std[order]
            ax.fill_between(s, r - r_std, r + r_std,
                             color=colors[ci % len(colors)], alpha=0.1, linewidth=0)

    ax.set_xlabel(r"Sensing utility $\log\det(\mathbf{J})$  (nats)")
    ax.set_ylabel("Sum rate  (bps/Hz)")
    add_legend(ax, loc="lower left", framealpha=0.55)
    fig.tight_layout(pad=0.3)
    save_figure(fig, "fig_overhead")
    plt.close(fig)


if __name__ == "__main__":
    main()
