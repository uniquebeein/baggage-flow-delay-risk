"""Shared chart style for the notebooks: one palette, thin marks, recessive axes."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# Categorical slots - always assigned in this order, never cycled.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SURFACE = "#fcfcfb"


def set_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.figsize": (10, 4), "figure.dpi": 110,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_SECONDARY, "axes.titlecolor": TEXT_PRIMARY,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "lines.linewidth": 2, "legend.frameon": False, "font.size": 10,
    })


def direct_label(ax: plt.Axes, x, y, text: str, color: str, dy: float = 0) -> None:
    """Label a series at its end point (text in ink colour, a coloured marker carries identity)."""
    ax.plot([x], [y], "o", color=color, markersize=6)
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center",
                color=TEXT_PRIMARY, fontsize=9)
