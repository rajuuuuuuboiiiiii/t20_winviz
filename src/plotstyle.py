"""Shared matplotlib style so every figure looks the same."""
import matplotlib

matplotlib.use("Agg")  # write files, never open windows (works on servers too)
import matplotlib.pyplot as plt  # noqa: E402

BLUE = "#257de0"     # series 1 (e.g. gradient boosting, IPL)
ORANGE = "#f47230"   # series 2 (e.g. logistic, men's T20I)
AQUA = "#00b894"     # series 3 (women's T20I)
INK = "#191919"      # main text
MUTED = "#666666"    # secondary text, reference lines
GRID = "#e6e6e6"


def apply():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlesize": 12,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "lines.linewidth": 2, "font.size": 10, "legend.frameon": False,
    })
