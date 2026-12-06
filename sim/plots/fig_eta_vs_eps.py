"""fig_eta_vs_eps.py -- overlay eta-sweep with eps-constraint sweep."""

import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pub_style import apply_style, PALETTE, FIG_SIZE_SINGLE, save_figure, add_legend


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
    eps_path = os.path.join(res, "eps_sweep.npz")

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    s_eta = _fetch(pf, "sensing_proposed")
    r_eta = _fetch(pf, "rate_proposed")
    r_std = pf.get("rate_proposed_std", None)
    if r_std is not None:
        ax.fill_between(s_eta, r_eta - r_std, r_eta + r_std,
                        color=PALETTE["red"], alpha=0.15, linewidth=0)
    ax.plot(s_eta, r_eta, "-", color=PALETTE["red"], linewidth=1.8,
            marker="o", markevery=2, markerfacecolor="white",
            markeredgewidth=1.1, label=r"$\eta$-sweep  $(P_1)$", zorder=6)

    if os.path.exists(eps_path):
        ed = np.load(eps_path, allow_pickle=True)
        s_eps = _fetch(ed, "sensing_eps")
        r_eps = _fetch(ed, "rate_eps")
        order = np.argsort(s_eps)
        ax.plot(s_eps[order], r_eps[order], ":",
                color=PALETTE["blue"], linewidth=1.3,
                marker="s", markersize=5.5,
                markerfacecolor="white", markeredgewidth=1.0,
                label=r"$\epsilon$-sweep  $(P_2)$")

    ax.set_xlabel(r"Sensing utility $\log\det(\mathbf{J})$  (nats)")
    ax.set_ylabel("Sum rate  (bps/Hz)")
    add_legend(ax, loc="lower left", framealpha=0.55)
    fig.tight_layout(pad=0.3)
    save_figure(fig, "fig_eta_vs_eps")
    plt.close(fig)


if __name__ == "__main__":
    main()
