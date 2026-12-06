"""fig_beampattern.py -- Beampattern |w^H a(theta)|^2 vs theta for different eta."""

import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pub_style import apply_style, PALETTE, FIG_SIZE_SINGLE, save_figure, add_legend


def main():
    apply_style()
    import matplotlib.pyplot as plt

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "..", "results", "beampattern.npz")
    data = np.load(data_path, allow_pickle=True)
    theta_deg = data["theta_deg"]
    patterns = {
        0.0: data["pattern_eta0"],
        0.5: data["pattern_eta05"],
        1.0: data["pattern_eta1"],
    }
    user_dirs = data["user_dirs_deg"]
    target_dirs = data["target_dirs_deg"]

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    styles = [("-", PALETTE["red"], r"$\eta=0$  (sensing-only)"),
              ("--", PALETTE["blue"], r"$\eta=0.5$  (balanced)"),
              ("-.", PALETTE["green"], r"$\eta=1$  (comm-only)")]
    for (eta_key, (ls, col, lbl)) in zip([0.0, 0.5, 1.0], styles):
        pat = patterns[eta_key]
        # Already in dB and normalised by run_gpu.py; re-normalise for safety
        pat = pat - np.max(pat)
        ax.plot(theta_deg, pat, ls, color=col, linewidth=1.5, label=lbl)

    # User/target markers (vertical spans)
    y_lo, y_hi = -30.0, 3.0
    for td in target_dirs:
        ax.axvline(td, color=PALETTE["red"], linestyle=":",
                   linewidth=0.8, alpha=0.65)
    for ud in user_dirs:
        ax.axvline(ud, color=PALETTE["green"], linestyle=":",
                   linewidth=0.8, alpha=0.55)

    # Legend-only proxy handles for target/user directions
    ax.plot([], [], ":", color=PALETTE["red"],  alpha=0.7, label="Target dir.")
    ax.plot([], [], ":", color=PALETTE["green"], alpha=0.7, label="User dir.")

    ax.set_xlabel(r"Angle $\theta$  (deg)")
    ax.set_ylabel("Normalised beampattern  (dB)")
    ax.set_xlim(-90, 90)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    add_legend(ax, loc="lower center", ncol=2, framealpha=0.55)
    fig.tight_layout(pad=0.3)
    save_figure(fig, "fig_beampattern")
    plt.close(fig)


if __name__ == "__main__":
    main()
