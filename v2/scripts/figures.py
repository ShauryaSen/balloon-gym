"""The report's figures from a run's rows: the year in 2022, fleet size, and the BLE balloon against the kinematic one.

    python scripts/figures.py runs/2026-12-15        # writes runs/2026-12-15/summary/figures/*.png

Each panel is one task in its own units (higher is better for station keeping and max distance; lower for the summed
cost of reach and waypoints), the mean over the 32 test launches with its 95% bootstrap interval as a band or bar.
A setting whose rows are not in yet is left out of its figure.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym.benchmark import summary  # noqa: E402

TASKS = ("station_keeping", "reach", "max_distance", "waypoints")
UNITS = {"station_keeping": ("time within 50 km", 1.0), "reach": ("summed cost (1,000 km)", -1e-3),
         "max_distance": ("summed distance (1,000 km)", 1e-3), "waypoints": ("summed cost (1,000 km)", -1e-3)}
SERIES = ("#257de0", "#f47230", "#00b894")  # the first three categorical slots: validated all-pairs, light surface
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
MONTHS = {"season": "2022-01", "control": "2022-07", **{f"month_2022-{m:02d}": f"2022-{m:02d}" for m in range(1, 13)}}


def read(run: Path) -> list[dict]:
    rows = []
    for f in sorted((run / "rows").glob("*.jsonl")):
        rows += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    return rows


def style(ax, task: str) -> None:
    ax.set_title(task.replace("_", " "), color=INK, fontsize=10, loc="left")
    ax.set_ylabel(UNITS[task][0], color=INK_2, fontsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)


def stat(values: list[float], task: str) -> tuple[float, float, float]:
    s, scale = summary(np.asarray(values)), UNITS[task][1]
    lo, hi = sorted((s["low"] * scale, s["high"] * scale))
    return s["mean"] * scale, lo, hi


def lines(ax, xs, by: dict[str, dict], names: list[str], task: str, labels: list[str]) -> None:
    """One 2 px line per controller with its interval as a band, named at its right end (names kept apart)"""
    ends = []
    for i, name in enumerate(names):
        pts = [(x, stat(by[name][x], task)) for x in xs if by[name].get(x)]
        if not pts:
            continue
        x = np.array([p[0] for p in pts], float)
        m, lo, hi = (np.array([p[1][j] for p in pts]) for j in range(3))
        ax.fill_between(x, lo, hi, color=SERIES[i], alpha=0.15, linewidth=0)
        ax.plot(x, m, color=SERIES[i], linewidth=2, marker="o", markersize=4)
        ends.append([m[-1], x[-1], m[-1], labels[i]])
    if not ends:
        return
    low, high = ax.get_ylim()
    gap = 0.07 * (high - low)
    ends.sort()
    for k in range(1, len(ends)):  # push each name up until it clears the one below
        ends[k][2] = max(ends[k][2], ends[k - 1][2] + gap)
    for _, x_end, y, text in ends:
        ax.annotate(text, (x_end, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK)


def year(rows: list[dict], out: Path) -> None:
    names, labels = ["coast", "mpc", "mpc_truth"], ["coast", "MPC", "MPC, true wind"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    found = False
    for ax, task in zip(axes.flat, TASKS):
        by = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r["task"] == task and r["n_balloons"] == 1 and r["physics"] == "kinematic" and r["setting"] in MONTHS:
                by[r["controller"]][int(MONTHS[r["setting"]][-2:])].append(r["value"])
        found |= bool(by)
        lines(ax, range(1, 13), by, names, task, labels)
        ax.set_xticks(range(1, 13), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
        ax.set_xlim(0.5, 14)
        style(ax, task)
    fig.suptitle("Every month of 2022, one balloon (July is the test split, January the season split)", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    if found:
        fig.savefig(out / "year.png", dpi=200)
    plt.close(fig)


def fleet_size(rows: list[dict], out: Path) -> None:
    where = {("control", 1): 1, ("fleet2", 2): 2, ("fleet", 4): 4, ("fleet8", 8): 8}
    names, labels = ["coast", "mpc", "mpc own"], ["coast", "MPC (shared belief, joint plan)", "MPC (own belief, own plan)"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for ax, task in zip(axes.flat, TASKS):
        by = defaultdict(lambda: defaultdict(list))
        for r in rows:
            n = where.get((r["setting"], r["n_balloons"]))
            if r["task"] != task or n is None:
                continue
            name = r["controller"] if (r.get("sharing", "shared"), r.get("planning", "joint")) == ("shared", "joint") else \
                "mpc own" if (r["controller"], r["sharing"], r["planning"]) == ("mpc", "own", "own") or n == 1 and r["controller"] == "mpc" else None
            if name in names:
                by[name][n].append(r["value"])
        if 1 in by["mpc"]:
            by["mpc own"][1] = by["mpc"][1]  # one balloon: the modes are the same flight
        lines(ax, [1, 2, 4, 8], by, names, task, labels)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
        ax.set_xlim(0.85, 30)
        ax.set_xlabel("balloons", color=INK_2, fontsize=8)
        style(ax, task)
    fig.suptitle("Fleet size, test split: what cooperating is worth as the fleet grows", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "fleet_size.png", dpi=200)
    plt.close(fig)


def balloon(rows: list[dict], out: Path) -> None:
    controllers = ["coast", "greedy", "fixed_plan", "mpc_blind", "mpc", "mpc_truth", "hindsight"]
    pair = {"control": ("kinematic", 0), "physics": ("BLE", 1)}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for ax, task in zip(axes.flat, TASKS):
        by = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r["task"] == task and r["setting"] in pair and r["n_balloons"] == 1:
                by[pair[r["setting"]][1]][r["controller"]].append(r["value"])
        shown = [c for c in controllers if by[0].get(c)]
        x = np.arange(len(shown))
        for k, (label, j) in enumerate(pair.values()):
            st = [stat(by[j][c], task) if by[j].get(c) else (np.nan, np.nan, np.nan) for c in shown]
            m = np.array([s[0] for s in st])
            err = np.array([[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]])
            ax.bar(x + (k - 0.5) * 0.38, m, width=0.36, color=SERIES[k], label=label, edgecolor="white", linewidth=2)
            ax.errorbar(x + (k - 0.5) * 0.38, m, yerr=err, fmt="none", ecolor=INK_2, elinewidth=1, capsize=0)
        ax.set_xticks(x, [c.replace("_", " ") for c in shown], rotation=30, ha="right")
        style(ax, task)
    axes.flat[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("The kinematic balloon against BLE's, test split, one balloon", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "balloon.png", dpi=200)
    plt.close(fig)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    run = Path(sys.argv[1])
    out = run / "summary" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    rows = read(run)
    year(rows, out)
    fleet_size(rows, out)
    balloon(rows, out)
    print(f"{len(rows)} rows; wrote {', '.join(sorted(p.name for p in out.glob('*.png')))} in {out}")


if __name__ == "__main__":
    main()
