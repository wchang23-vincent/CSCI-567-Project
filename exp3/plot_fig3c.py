"""From the project root run python -m exp3.plot_fig3c after compare_c1_seeds.py."""
import csv
from pathlib import Path

import numpy as np
from src import viz

viz.apply_style()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


HERE = Path(__file__).resolve().parent
SOURCES = ["Table S2", "Public", *(f"C1 seed {i}" for i in range(5)), "C1 mean"]
N = 18
BLUE, ORANGE = viz.SERIES[:2]
INK, GRAY = viz.TEXT_PRIMARY, viz.TEXT_SECONDARY


def load_scores():
    """Recover exact hit counts before subtracting rounded percentages."""
    with (HERE / "results/paper18_seeds.csv").open(newline="") as f:
        rows = {row["source"]: row for row in csv.DictReader(f)}
    pct = np.array([[[float(rows[src][f"{key}_vgg{depth}_pct"]) for depth in (11, 19)]
                     for key in ("original", "corrected")] for src in SOURCES])
    hits = np.rint(pct[:-1] * N / 100)
    scores = np.concatenate([hits, hits[2:].mean(axis=0, keepdims=True)]) * 100 / N
    if not np.allclose(scores, pct, atol=0.005, rtol=0) or np.any(scores.sum(axis=1) > 100.001):
        raise ValueError("Check the 18-image scores and the five-seed mean.")
    return scores


def scatter(ax, scores):
    ax.set(xlim=(20, 56), ylim=(32, 72), xticks=[20, 30, 40, 50], yticks=[40, 50, 60, 70])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(True)
    ax.tick_params(length=0, pad=5)
    ax.set_xlabel("Top-1 accuracy on original labels", labelpad=8)
    ax.set_ylabel("Top-1 accuracy on corrected labels", labelpad=8)
    for i, label in enumerate(["Paper", "Public"]):
        x, y = scores[i]
        ax.plot(x, y, color="#868784", linewidth=1.4, ls=("--" if i == 0 else "-"), zorder=2)
        for j, color in enumerate([BLUE, ORANGE]):
            ax.plot(x[j], y[j], marker=viz.marker_for(j), ms=9, color=color,
                    markeredgecolor="white", markeredgewidth=0.9, zorder=3)
        if i == 0:
            ax.annotate(label, (x.mean(), y.mean()), xytext=(12, 1), textcoords="offset points",
                        va="center", color=GRAY, weight="medium")
        else:
            ax.annotate(label, (x.mean(), y.mean()), xytext=(0, 10), textcoords="offset points",
                        ha="center", color=GRAY, weight="medium")


def gap_column(ax, gaps, title, names=False):
    # Left of zero favors VGG-11. Right of zero favors VGG-19.
    y = np.array([0, 1, 2.35, 3.35, 4.35, 5.35, 6.35, 7.7])
    ax.set(xlim=(-45, 45), ylim=(8.25, -0.6))
    ax.set_axis_off()
    ax.set_title(title, fontsize=10, color=GRAY, pad=6)
    ax.axvline(0, color="#a9a8a2", lw=1, zorder=0)
    for h in [1.675, 7.025]:
        ax.axhline(h, color=viz.GRID, lw=0.8)
    for i, (pos, gap) in enumerate(zip(y, gaps)):
        bold = "bold" if i == len(y) - 1 else "normal"
        if names:
            ax.text(-46, pos, SOURCES[i].replace("Table S2", "Paper"), ha="right",
                    va="center", fontsize=10, weight=bold)
        if abs(gap) < 1e-6:
            ax.text(0, pos, "Tie", ha="center", va="center", color=GRAY, fontsize=9,
                    bbox=dict(facecolor=viz.SURFACE, edgecolor="none", pad=1))
            continue
        ax.barh(pos, gap, height=0.46, color=BLUE if gap < 0 else ORANGE)
        text = f"{gap:+.1f}".replace("-", "−")
        ax.annotate(text, (gap, pos), xytext=(4 if gap > 0 else -4, 0),
                    textcoords="offset points", ha="left" if gap > 0 else "right",
                    va="center", fontsize=9.5, weight=bold)


def main():
    scores = load_scores()
    gaps = scores[:, :, 1] - scores[:, :, 0]
    fig = plt.figure(figsize=(11.4, 5.25))
    fig.text(.025, .936, "VGG rankings on 18 mislabeled CIFAR-10 images", size=16, weight="bold")
    handles = [Line2D([], [], color=c, marker=viz.marker_for(i), ms=8, linestyle="None")
               for i, c in enumerate([BLUE, ORANGE])]
    fig.legend(handles, ["VGG-11", "VGG-19"], loc="center right", bbox_to_anchor=(.985, .952),
               ncol=2, handlelength=1, columnspacing=1.6, fontsize=11)
    fig.text(.025, .845, "(a)  Original vs. corrected accuracy", weight="bold", size=12)
    fig.text(.025, .79, "Each line connects the two VGG models from one source.", color=GRAY)
    fig.text(.485, .845, "(b)  VGG-19 minus VGG-11", weight="bold", size=12)
    fig.text(.485, .79, "Gap in percentage points. Negative values favor VGG-11.", color=GRAY)
    scatter(fig.add_axes([.096, .218, .323, .507]), scores)
    for j, title in enumerate(["Original labels", "Corrected labels"]):
        gap_column(fig.add_axes([.563 + j * .217, .139, .195, .545]), gaps[:, j], title, j == 0)
    fig.add_artist(Line2D([.025, .975], [.103, .103], transform=fig.transFigure, color=viz.GRID, lw=.8))
    fig.text(.025, .047, "Paper = Northcutt et al. (2021), Table S2.    Public = huyvnphan checkpoints.    "
             "C1 = five seeds trained on original labels.    All rows use the same 18 images.", color=GRAY, size=9.2)
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(out / "fig3c_vgg.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "fig3c_vgg.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
