"""fig_heatmap.py -- 2D CRB spatial heatmap."""

import os, sys
import numpy as np
import matplotlib.colors as mcolors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pub_style import apply_style, PALETTE, FIG_SIZE_SQUARE, save_figure, add_legend


def main():
    apply_style()
    import matplotlib.pyplot as plt

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "..", "results", "crb_heatmap.npz")
    data = np.load(data_path, allow_pickle=True)
    x_grid = data["x_grid"]
    y_grid = data["y_grid"]
    rmse_map = np.asarray(data["rmse_map"])
    bs_pos = np.asarray(data["bs_pos"])
    user_pos = data.get("user_pos", None)
    target_pos = data.get("target_pos", None)

    # Protect against all-infinite rows
    rmse_map = np.where(np.isfinite(rmse_map), rmse_map, np.nan)
    vmin = max(np.nanpercentile(rmse_map, 2), 0.05)
    vmax = np.nanpercentile(rmse_map, 98)

    # Two-column IEEE width (7.16 in) with aspect preserved on the equal-
    # scaled data axes.
    fig, ax = plt.subplots(figsize=(7.16, 3.6))
    # Use perceptually uniform colormap; viridis is IEEE-approved
    norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)
    im = ax.pcolormesh(x_grid, y_grid, rmse_map, cmap="viridis",
                       norm=norm, shading="auto", rasterized=True)

    # Contour overlay for reference levels
    levels = np.geomspace(vmin, vmax, 6)
    cs = ax.contour(x_grid, y_grid, rmse_map, levels=levels,
                    colors="white", linewidths=0.5, alpha=0.7)
    ax.clabel(cs, inline=True, fontsize=6, fmt="%.1f m")

    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.045)
    cbar.set_label("Position RMSE bound (m)")
    cbar.ax.tick_params(labelsize=7.5)

    bs_xy = bs_pos[:, :2] if bs_pos.ndim == 2 and bs_pos.shape[1] >= 2 else bs_pos
    ax.plot(bs_xy[:, 0], bs_xy[:, 1], "^", color=PALETTE["black"],
            markersize=10, markeredgewidth=1.1, markeredgecolor="white",
            label="BS", zorder=10)

    if user_pos is not None:
        user_pos = np.asarray(user_pos)
        ax.plot(user_pos[:, 0], user_pos[:, 1], "o", color=PALETTE["cyan"],
                markersize=5, markeredgewidth=0.6, markeredgecolor="0.1",
                label="User", zorder=10)
    if target_pos is not None:
        target_pos = np.asarray(target_pos)
        ax.plot(target_pos[:, 0], target_pos[:, 1], "*",
                color=PALETTE["red"], markersize=12,
                markeredgewidth=0.8, markeredgecolor="white",
                label="Target", zorder=11)

    ax.set_xlabel(r"$x$  (m)")
    ax.set_ylabel(r"$y$  (m)")
    ax.set_aspect("equal", adjustable="box")
    add_legend(ax, loc="upper right", ncol=3, handletextpad=0.25)

    fig.tight_layout(pad=0.3)
    save_figure(fig, "fig_heatmap")
    plt.close(fig)


if __name__ == "__main__":
    main()
