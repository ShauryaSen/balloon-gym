"""Fleet-task baseline table and figure from fleet_baselines.json (fleet3, collected on Unicorn by the snippet in
fleet_baselines.md). Writes fleet_baselines_table.md and fleet_baselines.png next to this file.

    python paper/missions/fleet_baselines.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
DATA = json.loads((HERE / "fleet_baselines.json").read_text())
TITLE = {"area": "Fleet area coverage (time-mean share covered)", "targets": "Targeted observation (share of site-window slots seen)"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"
DRIFT, STEER, LEARNED = "#b0b0b0", "#257de0", "#f47230"


def table(task: str) -> str:
    d = DATA[task]
    lines = [f"| {TITLE[task]} | 2021 validation (128 launches) | 2022 test (384 launches) |", "|---|---|---|"]
    for name in ("drift", "steer"):
        cells = [f"{d[y][name]['mean']:.3f} (launch SE {d[y][name]['se']:.3f})" for y in ("2021", "2022")]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    cells = []
    for y in ("2021", "2022"):
        v = np.array(d[y]["learned"])
        cells.append(f"{v.mean():.3f} ± {v.std(ddof=1):.3f} (seeds: {', '.join(f'{x:.3f}' for x in v)})")
    lines.append("| learned, ERA5 archive, mean ± SD over 5 seeds | " + " | ".join(cells) + " |")
    v = np.array(d["2022"]["learned_minus_steer"])
    lines.append(f"| learned − steer, 2022, paired by launch | | {v.mean():+.3f} ± {v.std(ddof=1):.3f} (seeds: {', '.join(f'{x:+.3f}' for x in v)}) |")
    return "\n".join(lines)


def figure(path: Path) -> None:
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    for ax, task in zip(axes, ("area", "targets")):
        d = DATA[task]
        for g, year in enumerate(("2021", "2022")):
            x0 = g * 3.6
            for k, (name, color) in enumerate((("drift", DRIFT), ("steer", STEER))):
                m = d[year][name]["mean"]
                ax.bar(x0 + k, m, width=0.8, color=color, edgecolor="white", linewidth=2, zorder=2)
                ax.errorbar(x0 + k, m, yerr=d[year][name]["se"], color=TEXT2, lw=1, capsize=0, zorder=3)
            v = np.array(d[year]["learned"])
            jitter = np.linspace(-0.18, 0.18, len(v))
            ax.scatter(x0 + 2 + jitter, v, s=28, color=LEARNED, edgecolor="white", linewidth=1.5, zorder=4)
            ax.plot([x0 + 1.7, x0 + 2.3], [v.mean()] * 2, color=TEXT, lw=1.5, zorder=5)
            ax.text(x0 + 1, -0.1, year, ha="center", va="top", color=TEXT, fontsize=9, transform=ax.get_xaxis_transform())
        ax.set_xticks([0, 1, 2, 3.6, 4.6, 5.6], ["drift", "steer", "learned"] * 2, fontsize=8)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_ylim(0, None)
        ax.set_xlim(-0.6, 6.2)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(TITLE[task], fontsize=9, color=TEXT, loc="left")
    axes[0].set_ylabel("score (higher is better)")
    fig.text(0.01, -0.06, "Bars: drift and steer (whisker = launch SE). Dots: learned policy, one per seed (5); line = seed mean. "
             "2021 = validation launches (checkpoint chosen there); 2022 = test, scored once.", fontsize=7, color=TEXT2)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")


def curves(path: Path) -> None:
    """2021 validation curves of the five archive seeds, with drift and steer on the same 128 launches"""
    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    for ax, task in zip(axes, ("area", "targets")):
        d = DATA[task]["2021"]
        for i, points in enumerate(d["curves"]):
            x, y = np.array(points).T
            ax.plot(x, y, color=LEARNED, lw=1.2, alpha=0.85, zorder=3, label="learned, 5 seeds" if i == 0 else None)
        for name, style in (("steer", "-"), ("drift", ":")):
            ax.axhline(d[name]["mean"], color=TEXT2, ls=style, lw=1, zorder=2)
            ax.text(2000, d[name]["mean"], f" {name} {d[name]['mean']:.3f}", va="center", ha="left", fontsize=7, color=TEXT2)
        ax.set_xlim(0, 2000)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("PPO iteration (64 fleet episodes each)")
        ax.set_title(TITLE[task], fontsize=9, color=TEXT, loc="left")
    axes[0].set_ylabel("2021 validation score")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.text(0.01, -0.05, "ERA5 archive training (312 windows, 2007-2019, 128 launches per window); policy mean action on "
             "128 ERA5 2021 launches every 50 iterations. 2022 not shown.", fontsize=7, color=TEXT2)
    fig.savefig(path, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    curves(HERE / "fleet_baselines_curves.png")
    (HERE / "fleet_baselines_table.md").write_text("\n\n".join(table(t) for t in ("area", "targets")) + "\n")
    figure(HERE / "fleet_baselines.png")
    print((HERE / "fleet_baselines_table.md").read_text())
