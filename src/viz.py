"""Shared figure styling.

Colors come from the validated categorical palette (light mode, surface #fcfcfb). The slot
order is the colorblind-safety mechanism, so slots are taken in order and never cycled:

    node scripts/validate_palette.js "#2a78d6,#eb6834" --mode light          -> ALL PASS
    node scripts/validate_palette.js "#2a78d6,#eb6834,#1baf7a,#eda100" ...   -> ALL PASS
                                                       (contrast WARN on aqua/yellow)

The contrast WARN on slots 3-4 obliges relief: every figure that uses them carries direct
end-of-line labels, and RESULTS.md / STATUS.md carry the full table view of every number.
Figures are static PNGs for a written report, so there is no hover layer and no dark mode.
"""

from __future__ import annotations

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#d8d7d2"

# categorical slots, in fixed order
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")

# secondary encoding so identity is never color-alone
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")


def color_for(i: int) -> str:
    if i >= len(SERIES):
        raise ValueError("more series than validated slots; facet or fold to 'Other' instead")
    return SERIES[i]


def marker_for(i: int) -> str:
    return MARKERS[i % len(MARKERS)]


def apply_style() -> None:
    """Recessive grid/axes, thin marks, text in ink tokens rather than series color."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": TEXT_PRIMARY,
        "axes.labelcolor": TEXT_PRIMARY,
        "axes.titlecolor": TEXT_PRIMARY,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.8,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.alpha": 0.9,
        "lines.linewidth": 2.0,
        "lines.markersize": 5.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 11,
        "legend.frameon": False,
        "figure.dpi": 150,
    })
