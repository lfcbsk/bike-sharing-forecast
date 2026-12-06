"""Create the encoder-decoder diagram used in the Task 2 report."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).resolve().parent.parent / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def box(ax, x, y, width, height, label, color="#E8EEF4", fontsize=11):
    patch = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.02",
                           linewidth=1, edgecolor="#50657A", facecolor=color)
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=fontsize)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=14, linewidth=1.3, color="#50657A"))


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


fig, ax = plt.subplots(figsize=(12, 5.1))
ax.set(xlim=(0, 12), ylim=(0, 5.1))
ax.axis("off")
box(ax, 0.25, 2.5, 2.0, 0.85, "24 × 19 observed\nhistory", fontsize=10)
box(ax, 2.8, 2.5, 2.0, 0.85, "Two-layer LSTM\nencoder", fontsize=10)
box(ax, 5.35, 2.5, 2.0, 0.85, "24 encoder\nhidden states", fontsize=10)
box(ax, 7.9, 3.65, 1.75, 0.8, "Bahdanau\nattention", fontsize=10)
box(ax, 7.9, 1.25, 1.75, 0.8, "LSTM decoder\nstep k", fontsize=10)
box(ax, 10.25, 1.25, 1.5, 0.8, "Predicted\ncount k", "#E9F3E9", 10)
arrow(ax, 2.28, 2.92, 2.77, 2.92)
arrow(ax, 4.83, 2.92, 5.32, 2.92)
arrow(ax, 7.38, 3.1, 7.87, 3.9)
arrow(ax, 8.78, 3.62, 8.78, 2.08)
arrow(ax, 9.68, 1.65, 10.22, 1.65)
arrow(ax, 4.45, 2.48, 7.85, 1.85)
ax.text(5.95, 1.62, "final hidden and cell states", fontsize=8.5, ha="center")
arrow(ax, 8.15, 2.08, 8.15, 3.62)
ax.text(7.68, 2.85, "decoder query", fontsize=8, ha="center", va="center", rotation=90)
arrow(ax, 10.95, 1.2, 10.95, 0.65)
arrow(ax, 10.95, 0.65, 8.72, 0.65)
arrow(ax, 8.72, 0.65, 8.72, 1.2)
ax.text(9.75, 0.27, "feed prediction into next step; repeat for k = 1,…,5", ha="center", fontsize=9)
save(fig, "architecture_overview.png")

print(OUT)
