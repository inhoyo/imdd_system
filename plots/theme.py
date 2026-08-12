"""LUXONNIC dark theme for matplotlib."""
from __future__ import annotations

LUXONNIC_DARK = {
    "figure.facecolor": "#0e1117",
    "axes.facecolor": "#0e1117",
    "axes.edgecolor": "#3a3f4b",
    "axes.labelcolor": "#e6e6e6",
    "axes.titlecolor": "#ffffff",
    "axes.grid": True,
    "grid.color": "#242833",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "text.color": "#e6e6e6",
    "xtick.color": "#b7bdc9",
    "ytick.color": "#b7bdc9",
    "legend.facecolor": "#161a22",
    "legend.edgecolor": "#3a3f4b",
    "legend.labelcolor": "#e6e6e6",
    "font.size": 10,
    "figure.dpi": 140,
    "savefig.facecolor": "#0e1117",
    "savefig.edgecolor": "#0e1117",
    "lines.linewidth": 1.4,
}

ACCENT = "#3ec6ff"
ACCENT2 = "#ff7a45"
LEVEL_COLORS = ["#3ec6ff", "#61d6a0", "#ffd166", "#ff7a45"]


def apply_theme(dpi: int = 140):
    import matplotlib
    style = dict(LUXONNIC_DARK)
    style["figure.dpi"] = dpi
    matplotlib.rcParams.update(style)
