"""loop.png: fast-loop 2021 validation hours at 6M against the launch-band opposing-wind share, one dot per variant.

    python figure.py results.json colstats.json sets/    # inputs fetched from ~/balloongym-transfer/fast1

Hours: mean of the evaluations from 5M to 6M transitions ("late" in fast_report.py), per seed (open circles) and
their mean (filled). Opposing share: pooled over the variant's training records (stats.py definition, |lat| <= 10).
"""
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
MARK, JUL = "#2a6fdb", "#d1661b"
NUDGE = {"bc": (6, -10), "c1": (6, 2)}


def pooled_opp(stats, files):
    rows = [stats[f] for f in files]
    return sum(r["opp_n"] for r in rows) / sum(r["opp_den"] for r in rows)


def main(results, colstats, sets):
    res, st = json.loads(Path(results).read_text()), json.loads(Path(colstats).read_text())
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    for name, seeds in res.items():
        if not seeds:
            continue
        files = Path(sets, f"{name}.txt").read_text().split()
        x = 100 * pooled_opp(st, files)
        ys = [r["late"] for r in seeds.values()]
        col, mk = (JUL, "s") if name.endswith("_jul") else (MARK, "o")
        ax.scatter([x] * len(ys), ys, s=22, marker=mk, facecolors="none", edgecolors=col, linewidths=1.2, zorder=3)
        ax.scatter([x], [statistics.mean(ys)], s=46, marker=mk, color=col, edgecolors="white", linewidths=1.5, zorder=4)
        ax.annotate(name, (x, statistics.mean(ys)), xytext=NUDGE.get(name, (6, 4)), textcoords="offset points",
                    fontsize=8, color=INK)
    ax.scatter([], [], marker="o", color=MARK, label="Jan + Apr + Jul 2019 windows")
    ax.scatter([], [], marker="s", color=JUL, label="July 2019 window only")
    ax.legend(loc="lower center", fontsize=8, frameon=False)
    ax.set_xlabel("Opposing-wind columns in training weather, |lat| ≤ 10° (%)", color=INK)
    ax.set_ylabel("2021 validation hours within 50 km\n(mean of evaluations 5–6M)", color=INK)
    ax.grid(color=GRID, linewidth=0.6)
    ax.tick_params(colors=MUTED)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.set_title("Fast loop, setup C, 6M transitions; open = seed, filled = mean", fontsize=9, color=MUTED, loc="left")
    fig.tight_layout()
    fig.savefig(Path(__file__).parent / "loop.png")


if __name__ == "__main__":
    main(*sys.argv[1:4])
