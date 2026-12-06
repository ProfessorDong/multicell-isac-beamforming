"""
pub_style.py -- Shared matplotlib style for all publication figures.

IEEE Transactions / JSAC-friendly single-column (3.5 in wide) rasterisation,
Times-like serif fonts, subtle grid, CVD-friendly palette.

Usage:
    from pub_style import apply_style, PALETTE, FIG_SIZE, save_figure
    apply_style()
    # ... plot ...
    save_figure(fig, 'fig_foo')
"""

from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl

# Paul Tol "bright" palette: CVD-friendly, distinguishable in grayscale
PALETTE = {
    "blue":    "#4477AA",
    "red":     "#EE6677",
    "green":   "#228833",
    "yellow":  "#CCBB44",
    "cyan":    "#66CCEE",
    "purple":  "#AA3377",
    "grey":    "#BBBBBB",
    "orange":  "#EE7733",
    "black":   "#000000",
}

# Default ordering for categorical series
SERIES_CYCLE = [
    PALETTE["red"],      # Proposed (featured)
    PALETTE["blue"],     # SDR bound / reference
    PALETTE["green"],    # Heuristic
    PALETTE["purple"],   # Time-sharing / 3rd baseline
    PALETTE["orange"],   # Comm-only
    PALETTE["cyan"],     # Sense-only
    PALETTE["yellow"],
    PALETTE["grey"],
]

MARKERS = ["o", "s", "^", "D", "P", "X", "*", "v"]
LINESTYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]

FIG_SIZE_SINGLE = (3.5, 2.7)    # single-column IEEE
FIG_SIZE_DOUBLE = (7.16, 3.0)   # double-column IEEE (two-column wide)
FIG_SIZE_SQUARE = (3.5, 3.3)    # near-square for heatmaps, etc.


def apply_style():
    """Apply global matplotlib rcParams for publication."""
    mpl.rcParams.update({
        # Fonts: use Times look (IEEE standard)
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,

        # Lines and markers
        "lines.linewidth": 1.4,
        "lines.markersize": 4.5,
        "lines.markeredgewidth": 0.8,

        # Axes
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.grid.which": "major",
        "axes.grid.axis": "both",
        "axes.axisbelow": True,
        "axes.prop_cycle": plt.cycler("color", SERIES_CYCLE),
        "axes.edgecolor": "0.2",
        "axes.labelcolor": "0.0",

        # Grid
        "grid.color": "0.85",
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "grid.alpha": 0.7,

        # Ticks
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,

        # Legend
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "0.3",
        "legend.fancybox": False,
        "legend.borderpad": 0.4,
        "legend.handletextpad": 0.5,
        "legend.handlelength": 1.8,
        "legend.columnspacing": 1.0,

        # Figure
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,  # Type 42 (TrueType) for embedding
        "ps.fonttype": 42,
    })


def save_figure(fig, name: str, fig_dir: str | None = None,
                formats=("pdf", "png")):
    """Save figure in both PDF (vector) and PNG (preview)."""
    if fig_dir is None:
        this_dir = os.path.dirname(os.path.abspath(__file__))
        fig_dir = os.path.join(this_dir, "..", "results", "figures")
    os.makedirs(fig_dir, exist_ok=True)
    for fmt in formats:
        fig.savefig(os.path.join(fig_dir, f"{name}.{fmt}"))
    print(f"  Saved {name}.{'/'.join(formats)}")


def add_legend(ax, *, loc="best", ncol=1, **kwargs):
    """Add a subtly-styled legend."""
    leg = ax.legend(loc=loc, ncol=ncol, **kwargs)
    if leg is not None:
        leg.get_frame().set_linewidth(0.5)
    return leg
