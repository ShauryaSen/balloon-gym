"""Rebuild the illustrative wind profile and the July training-level comparison."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "results" / "qrdqn"
LEVELS = [2, 3, 6, 9, 10, 18]
INK, LABEL, GRID = "#172435", "#425265", "#d7dfe5"
TEAL, ORANGE, BLUE = "#007a72", "#cb5823", "#4066ae"


def training():
    scores = np.empty((len(LEVELS), 5))
    for i, n in enumerate(LEVELS):
        for j in range(5):
            seed = j + 1
            run = f"r2-C{seed}" if n == 18 else f"sweep/levels-{n}-s{seed}"
            row = json.loads((RUNS / run / "test.json").read_text())
            values = np.array(row["test_twr50"])
            expected = None if n == 18 else f"levels:{n}"
            if (row["seed"] != seed or row.get("copy") != expected or values.shape != (32,)
                    or not np.all((values >= 0) & (values <= 1))
                    or not np.isclose(values.mean(), row["test_mean"], atol=1e-7)):
                raise ValueError(f"Check test data for {run}")
            scores[i, j] = 100 * values.mean()
    with (HERE / "training.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["levels", *(f"seed_{i}_pct" for i in range(1, 6)), "mean_pct"])
        for n, group in zip(LEVELS, scores):
            writer.writerow([n, *(f"{x:.6f}" for x in group), f"{group.mean():.6f}"])
    return scores


def profile(ax):
    height, east, _ = np.loadtxt(HERE / "profile.csv", delimiter=",", skiprows=1).T
    if len(height) != 18 or not np.all(np.diff(height) < 0):
        raise ValueError("Expected 18 wind levels in descending altitude order")
    two = np.interp(height, height[[-1, 0]], east[[-1, 0]])
    k = east.argmin()
    h = height[k]
    ax.set(xlim=(-10, 15), xticks=[-5, 0, 5, 10, 15], ylim=(14, 20.5), yticks=range(14, 21))
    ax.set_ylabel("Altitude (km)", labelpad=4)
    ax.set_xlabel("Eastward wind (m/s)", labelpad=4)
    ax.axvline(0, color="#8b99a5", lw=0.7)
    ax.plot(east, height, "o-", color=TEAL, ms=3, lw=1.4, label="ERA5, 18 levels")
    ax.plot(two, height, "--", color=ORANGE, lw=1.5, label="2 levels")
    ax.plot([east[k], two[k]], [h, h], lw=0.8, color=LABEL)
    for value, color, dx, align in [(east[k], TEAL, -3, "right"), (two[k], ORANGE, 4, "left")]:
        ax.scatter(value, h, s=25, color=color, edgecolors="white", linewidths=0.6, zorder=4)
        ax.annotate(f"{value:+.1f}".replace("-", "−"), (value, h), xytext=(dx, 0),
                    textcoords="offset points", ha=align, va="center", weight="bold", color=color)
    ax.annotate(f"{h:.2f} km", ((east[k] + two[k]) / 2, h), xytext=(0, 0),
                textcoords="offset points", ha="center", va="center", fontsize=7.5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))


def performance(ax, scores):
    x = np.arange(len(LEVELS))
    ax.set(xlim=(-0.5, len(x) - 0.5), xticks=x, xticklabels=LEVELS, ylim=(0, 40), yticks=range(0, 41, 10))
    ax.set_ylabel("Time within 50 km (%)", labelpad=5)
    ax.set_xlabel("Altitude levels used in training", labelpad=4)
    # Separate seeds horizontally so even coincident scores are visible.
    offsets = np.linspace(-0.25, 0.25, 5)
    for j, group in enumerate(scores):
        ax.scatter(j + offsets, group, s=13, color=BLUE, edgecolors="white", linewidths=0.4,
                   zorder=4, label="Training seed" if j == 0 else None)
        ax.plot([j - 0.35, j + 0.35], [group.mean()] * 2, color=INK, lw=1.5,
                zorder=3, label="Five-seed mean" if j == 0 else None)
        ax.annotate(f"{group.mean():.1f}", (j, group.max()), xytext=(0, 4.5),
                    textcoords="offset points", ha="center", va="bottom", weight="bold", fontsize=7.8)


def figure():
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK,
                         "xtick.color": INK, "ytick.color": LABEL, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.left": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8b99a5", "axes.linewidth": 0.65, "pdf.fonttype": 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.95))
    fig.subplots_adjust(left=0.085, right=0.987, bottom=0.275, top=0.85, wspace=0.33)
    profile(a)
    performance(b, training())
    for ax, title, subtitle in [(a, "a   A missed wind reversal", "Equator, 60°W  ·  16 July 2021, 00 UTC"),
                                (b, "b   QR-DQN station keeping", "Same 32 test sites and 18-level winds")]:
        ax.text(0, 1.155, title, transform=ax.transAxes, fontsize=10, weight="bold")
        ax.text(0, 1.047, subtitle, transform=ax.transAxes, color=LABEL)
        ax.tick_params(axis="both", length=0, pad=4)
        ax.grid(axis="y", lw=0.55, color=GRID)
        ax.set_axisbelow(True)
        ax.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.455),
                  handlelength=1.65, handletextpad=0.45, columnspacing=1.25)
    fig.savefig(HERE / "layers.pdf", metadata={"CreationDate": None, "Title": "Wind layers and station keeping in July 2021"})
    fig.savefig(HERE / "layers.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    figure()
