"""fig_baseline_rzf.py -- Pareto frontier w/ added RZF+sensing-steering baseline."""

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
    rzf_path = os.path.join(res, "rzf_baseline.npz")
    has_rzf = os.path.exists(rzf_path)
    if has_rzf:
        rzf = np.load(rzf_path, allow_pickle=True)

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)

    s_p = _fetch(pf, "sensing_proposed")
    r_p = _fetch(pf, "rate_proposed")
    r_std = pf.get("rate_proposed_std", None)
    if r_std is not None:
        ax.fill_between(s_p, r_p - r_std, r_p + r_std,
                        color=PALETTE["red"], alpha=0.15, linewidth=0)
    ax.plot(s_p, r_p, "-", color=PALETTE["red"], linewidth=1.8,
            marker="o", markevery=2, markerfacecolor="white",
            markeredgewidth=1.1, label="Proposed SCA-WMMSE", zorder=6)

    s_h = _fetch(pf, "sensing_heuristic"); r_h = _fetch(pf, "rate_heuristic")
    if s_h is not None:
        ax.plot(s_h, r_h, "-", color=PALETTE["green"], marker="^",
                markevery=2, markerfacecolor="white", markeredgewidth=1.0,
                label="Heuristic split")

    s_ts = _fetch(pf, "sensing_ts"); r_ts = _fetch(pf, "rate_ts")
    if s_ts is not None:
        ax.plot(s_ts, r_ts, ":", color=PALETTE["purple"], marker="d",
                markevery=4, markerfacecolor="white", markeredgewidth=0.8,
                label="Time-sharing")

    if has_rzf:
        s_rzf = _fetch(rzf, "sensing_rzf")
        r_rzf = _fetch(rzf, "rate_rzf")
        order = np.argsort(s_rzf)
        ax.plot(s_rzf[order], r_rzf[order], "--", color=PALETTE["yellow"],
                linewidth=1.4, marker="v", markevery=2,
                markerfacecolor="white", markeredgewidth=0.9,
                label="RZF + sensing steering")

    r_co = _fetch(pf, "rate_commonly"); s_co = _fetch(pf, "sensing_commonly")
    if r_co is not None:
        ax.plot(s_co, r_co, "P", color=PALETTE["orange"], markersize=9,
                markeredgewidth=0.8, markeredgecolor="white",
                label="Comm-only", zorder=7)
    r_so = _fetch(pf, "rate_senseonly"); s_so = _fetch(pf, "sensing_senseonly")
    if r_so is not None:
        ax.plot(s_so, r_so, "*", color=PALETTE["cyan"], markersize=11,
                markeredgewidth=0.7, markeredgecolor="0.1",
                label="Sense-only", zorder=7)

    ax.set_xlabel(r"Sensing utility $\log\det(\mathbf{J})$  (nats)")
    ax.set_ylabel("Sum rate  (bps/Hz)")
    add_legend(ax, loc="lower left", framealpha=0.55)
    fig.tight_layout(pad=0.3)
    save_figure(fig, "fig_baseline_rzf")
    plt.close(fig)


if __name__ == "__main__":
    main()
