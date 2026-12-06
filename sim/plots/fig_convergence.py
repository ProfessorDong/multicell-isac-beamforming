"""fig_convergence.py -- Objective vs iteration, MC median with IQR band."""

import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pub_style import apply_style, PALETTE, FIG_SIZE_SINGLE, save_figure, add_legend


def main():
    apply_style()
    import matplotlib.pyplot as plt

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "..", "results", "convergence.npz")
    data = np.load(data_path, allow_pickle=True)

    iters = np.asarray(data["iterations"])
    eta_keys = []
    for k in data.files:
        if k.startswith("obj_eta") and not k.endswith(("_mean", "_q25", "_q75")):
            eta_keys.append(k)
    # Deduplicate etas and pick mean/q25/q75 if available
    etas = sorted({k.split("_")[1] for k in eta_keys if k.startswith("obj_eta")})

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    palette_cycle = [PALETTE["red"], PALETTE["orange"], PALETTE["green"],
                     PALETTE["cyan"], PALETTE["blue"]]
    linestyles = ["-", "--", "-.", ":", "-"]
    markers = ["o", "s", "^", "D", "P"]
    for i, etag in enumerate(etas):
        mean_k = f"obj_{etag}_mean"
        q25_k = f"obj_{etag}_q25"
        q75_k = f"obj_{etag}_q75"
        if mean_k in data.files:
            obj = np.asarray(data[mean_k])
        else:
            obj = np.asarray(data[f"obj_{etag}"])
        col = palette_cycle[i % len(palette_cycle)]
        eta_num = float(etag.replace("eta", "")) / 10.0
        ax.plot(iters, obj, linestyles[i % len(linestyles)], color=col,
                marker=markers[i % len(markers)], markevery=max(1, len(iters) // 6),
                markerfacecolor="white", markeredgewidth=0.9,
                label=rf"$\eta={eta_num:.1f}$")
        if q25_k in data.files and q75_k in data.files:
            ax.fill_between(iters, np.asarray(data[q25_k]),
                             np.asarray(data[q75_k]),
                             color=col, alpha=0.12, linewidth=0)

    ax.set_xlabel("Iteration $t$")
    ax.set_ylabel(r"Objective $\eta U_{\mathrm{com}}+(1{-}\eta)U_{\mathrm{sen}}$")
    add_legend(ax, loc="lower right", ncol=2, framealpha=0.55)
    ax.set_xlim(1, iters.max())
    fig.tight_layout(pad=0.3)
    save_figure(fig, "fig_convergence")
    plt.close(fig)


if __name__ == "__main__":
    main()
