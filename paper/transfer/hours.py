"""Plot the same 15 policies as transfer.tex in hours per two-day flight."""
import sys
sys.dont_write_bytecode = True

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from build import HERE, LEVELS, scores

INK, LABEL, GRID = "#172435", "#425265", "#d7dfe5"
TEAL, BLUE = "#007a72", "#4066ae"


def figure():
    # Dimensions after averaging the 32 launches: date, training seed, layer count.
    hours = scores().mean(axis=1) * (48 / 100)
    by_seed = hours.mean(axis=0)
    means = by_seed.mean(axis=0)
    differences = hours[:, :, -1] - hours[:, :, 0]
    gap = differences.mean()
    print(f"18 minus 2 layers, hours: {gap:.6f} overall, {differences[1:].mean():.6f} without August")
    print(f"{(differences > 0).sum()} of {differences.size} matched seed-by-date means favor 18 layers.")

    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK,
                         "xtick.color": INK, "ytick.color": LABEL, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.left": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8b99a5", "axes.linewidth": 0.65, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.5, 3.05))
    fig.subplots_adjust(left=0.104, right=0.979, top=0.789, bottom=0.19)
    x = np.arange(len(LEVELS))
    ax.set(xlim=(-0.34, 2.34), ylim=(6, 14.9), yticks=range(6, 15, 2), xticks=x, xticklabels=LEVELS)
    ax.set_ylabel("Hours within 50 km", labelpad=6)
    ax.set_xlabel("Wind layers used in training", labelpad=5)
    ax.tick_params(length=0, pad=4)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.55, color=GRID)

    # Stagger runs in seed order, preserving all five points even at similar scores.
    for j, offset in enumerate(np.linspace(-0.112, 0.112, 5)):
        ax.plot(x + offset, by_seed[j], color="#a5b7d6", lw=0.8, zorder=2)
        ax.scatter(x + offset, by_seed[j], s=16, color=BLUE, edgecolors="white",
                   linewidths=0.5, zorder=4, label="Matched training seed" if j == 0 else None)
    for k, mean in enumerate(means):
        ax.plot([k - .17, k + .17], [mean] * 2, lw=1.7, color=INK, zorder=3,
                label="Five-run mean" if k == 0 else None)
        ax.annotate(f"{mean:.2f} h", (k, by_seed[:, k].max()), xytext=(0, 9 if k == 0 else 5),
                    textcoords="offset points", ha="center", va="bottom", weight="bold", fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.3))

    fig.text(0.038, 0.916, f"{gap:.2f} more hours near the station with 18 vs. 2 wind layers",
             color=TEAL, weight="bold", fontsize=10)
    fig.text(0.038, 0.85, "QR-DQN  ·  48-hour flights  ·  Trained in July 2021  ·  Tested August–October 2021",
             color=LABEL)
    ax.legend(loc="lower right", frameon=False, borderaxespad=0.9, handlelength=1.6, handletextpad=0.5, ncol=2)
    fig.savefig(HERE / "hours.pdf", metadata={"CreationDate": None, "Title": "Wind layers and time near the station"})
    fig.savefig(HERE / "hours.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    figure()
