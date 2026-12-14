"""Rebuild the four-window station-keeping figure and tables, offline by default."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATES = ["2021-04-16", "2021-07-16", "2021-09-16", "2021-10-16"]
N = 32
MOVES = 960
INPUT = HERE / "flights.csv"
JULY = ["fidelity-2026-11-17", "errors-2026-11-18", "readings-2026-11-18", "readings-on-2026-11-18"]
ARMS = ["ladders", "errors", "readings", "readings_on"]
LADDER = [f"levels:{n}" for n in [1, 2, 3, 6, 9, 10]] + [
    "frames:3", "frames:6", "frames:12", "frames:24", "frames:frozen", "grid:2", "grid:4", "grid:8"]
ERRORS = [f"{m}@{s}" for m in ("simplex", "gp_ble", "gp_fitted", "persistence_scaled")
          for s in ("0.5", "1", "2", "3.5", "5")]
FORECASTS = ["forecast_blind", "forecast_assumed", "forecast_measured"]
REFS = ["coast", "truth"]
CONDITIONS = REFS + FORECASTS + LADDER + ERRORS + ["on/" + k for k in LADDER + ERRORS]


def require(check, detail):
    if not check:
        raise ValueError(detail)


def original_rows(date):
    if date == DATES[1]:
        for stem in JULY:
            with (HERE.parents[1] / "results" / f"rows-{stem}.jsonl").open() as src:
                yield from map(json.loads, src)
    else:
        paths = " ".join(f"fidelity-{arm}-{date}/rows/*.jsonl" for arm in ARMS)
        command = ["ssh", "-o", "BatchMode=yes", "unicorn", f"cd ~/balloon-sim/results && cat {paths}"]
        yield from map(json.loads, subprocess.check_output(command).splitlines())


def extract():
    # One wide row per date/site. Repeated reference runs must agree before deduplication.
    table = []
    for date in DATES:
        locations, seen, data = {}, set(), [{} for _ in range(N)]
        for row in original_rows(date):
            arm, name, i = row["arm"], row["copy"], row["seed"]
            if date == DATES[1] and (arm in ("climb", "horizon") or (arm == "base" and name not in LADDER + ["truth"])):
                continue  # extra conditions only tested in July
            require(0 <= i < N and row["task.n_moves"] == MOVES and row["task.n_agents"] == 1
                    and row["task.objective"] == "station" and row["task.arrival_km"] == 50
                    and row["task.start_hours"] == 0 and row["climb_scale"] == 1
                    and row["balloon.step_hours"] == 0.05 and row["planner.horizon"] == 240
                    and row["planner.replan_every"] == 24 and row["planner.iterations"] == 100
                    and row["planner.candidates"] == 100 and row["controller"] in ("mpc", "coast"),
                    (date, i, name, "unexpected configuration"))
            point = (row["start_lat"], row["start_lon"])
            require(locations.setdefault(i, point) == point == (row["targets_lat"][0], row["targets_lon"][0]),
                    (date, i, "unpaired launch"))
            if row["controller"] == "coast":
                require(name == "truth", name)
                name = "coast"
            if arm == "errors" and name not in REFS:
                name += f"@{row['size_ms']:g}"
            if arm == "readings_on":
                name = "on/" + name
            key = arm, name, i
            require(key not in seen, (date, key, "duplicate"))
            seen.add(key)
            moves = row["covered_fraction"] * MOVES
            count = round(moves)
            require(abs(moves - count) < 0.0002 and 0 <= count <= MOVES, (date, key, moves))
            require(data[i].setdefault(name, count) == count, (date, key, "reference mismatch"))
        groups = {"base": REFS + LADDER, "readings": REFS + FORECASTS, "errors": REFS + ERRORS,
                  "readings_on": ["on/" + k for k in LADDER + ERRORS]}
        expected = {(arm, name, i) for arm, names in groups.items() for name in names for i in range(N)}
        require(seen == expected, (date, "unexpected or missing", seen ^ expected))
        print(date, len(seen), "source flights checked")
        for i, counts in enumerate(data):
            table.append([date, i, *locations[i], *(counts[k] for k in CONDITIONS)])
    write_csv(INPUT, ["date", "seed", "lat", "lon", *CONDITIONS], table)


def write_csv(path, header, rows):
    with path.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def load():
    with INPUT.open() as src:
        reader = csv.DictReader(src)
        require(reader.fieldnames == ["date", "seed", "lat", "lon", *CONDITIONS], "unexpected columns")
        rows = list(reader)
    expected = [(date, i) for date in DATES for i in range(N)]
    require([(r["date"], int(r["seed"])) for r in rows] == expected, "invalid date/seed grid")
    require(len({(r["date"], r["lat"], r["lon"]) for r in rows}) == N * len(DATES), "duplicate sites")
    counts = np.array([[int(r[k]) for r in rows] for k in CONDITIONS]).reshape(-1, len(DATES), N)
    require(np.all((counts >= 0) & (counts <= MOVES)), "count outside episode")
    return dict(zip(CONDITIONS, counts / MOVES))


def summaries(scores):
    rows = []
    for key, values in scores.items():
        means = values.mean(axis=1)
        rows.append([key, *[f"{x * 100:.6f}" for x in means], f"{means.mean() * 100:.6f}", f"{means.mean() * 48:.6f}"])
    write_csv(HERE / "twr50.csv", ["condition", *DATES, "mean_pct", "mean_hours"], rows)
    pairs = [("forecast_measured", "forecast_blind"), ("forecast_measured", "forecast_assumed"),
             ("truth", "forecast_measured"), ("truth", "levels:2"), ("truth", "levels:10"),
             ("levels:10", "levels:2"), ("truth", "frames:6"), ("on/persistence_scaled@5", "on/simplex@5")]
    rows = []
    for a, b in pairs:
        diff = scores[a] - scores[b]
        hours = diff.mean(axis=1) * 48
        rows.append([a, b, *[f"{x:.6f}" for x in hours], f"{hours.mean():.6f}", f"{diff.mean() * 100:.6f}"])
    write_csv(HERE / "paired.csv", ["a", "b", *DATES, "mean_hours", "mean_percentage_points"], rows)


def figure(scores):
    ink, label, grid = "#172435", "#425265", "#d7dfe5"
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": ink,
                         "xtick.color": ink, "ytick.color": label, "axes.labelcolor": ink,
                         "axes.spines.top": False, "axes.spines.left": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8b99a5", "axes.linewidth": 0.65, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.95), sharey=True, gridspec_kw={"width_ratios": [1.08, 1]})
    fig.subplots_adjust(left=0.101, right=0.992, bottom=0.275, top=0.85, wspace=0.105)
    levels = [2, 3, 6, 9, 10, 18]
    settings = [
        ("a   Altitude detail", "MPC with no onboard readings",
         [f"levels:{n}" for n in levels[:-1]] + ["truth"], [str(n) for n in levels]),
        ("b   Onboard measurements", "All 18 levels available",
         ["coast", "forecast_blind", "forecast_measured", "truth"],
         ["Drift", "Day-old\nwind", "Day-old wind\n+ readings", "Perfect\nwind"])]
    palette = ["#007a72", "#cb5823", "#4066ae", "#944980"]
    symbols = ["o", "s", "^", "D"]
    for ax, (title, subtitle, keys, ticks) in zip(axes, settings):
        ax.text(0, 1.155, title, transform=ax.transAxes, fontsize=10, weight="bold")
        ax.text(0, 1.047, subtitle, transform=ax.transAxes, color=label)
        x = np.arange(len(keys))
        means = np.array([scores[k].mean(axis=1) for k in keys]) * 100
        ax.set(ylim=(0, 60), xlim=(-0.5, len(x) - 0.5), xticks=x, xticklabels=ticks,
               yticks=[0, 15, 30, 45, 60])
        ax.tick_params(axis="both", length=0, pad=4)
        ax.grid(axis="y", lw=0.55, color=grid, zorder=0)
        ax.set_axisbelow(True)
        # Fixed physical separation between dates even though the panels have different category counts.
        width = 0.23 if ax is axes[0] else 0.17
        for i, (color, symbol, month) in enumerate(zip(palette, symbols, ["Apr", "Jul", "Sep", "Oct"])):
            ax.scatter(x + (2 * i / 3 - 1) * width, means[:, i], s=14, marker=symbol, color=color,
                       edgecolors="white", linewidths=0.35, zorder=4, label=month)
        for j, mean in enumerate(means.mean(axis=1)):
            ax.plot([j - width * 1.45, j + width * 1.45], [mean] * 2, color=ink, lw=1.5, zorder=3)
            ax.annotate(f"{mean:.1f}", (j, max(means[j])), xytext=(0, 4.5), textcoords="offset points",
                        ha="center", va="bottom", weight="bold", fontsize=7.8)
    axes[0].set_ylabel("Time within 50 km (%)", labelpad=6)
    axes[0].set_xlabel("Altitude levels shown to MPC", labelpad=4)
    axes[0].plot([], [], lw=1.5, color=ink, label="Four-date mean")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.005), handlelength=1.5, handletextpad=0.35, columnspacing=1.8)
    fig.savefig(HERE / "station.pdf", metadata={"CreationDate": None, "Title": "Station keeping across four ERA5 windows in 2021"})
    fig.savefig(HERE / "station.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="re-extract from local July logs and read-only SSH to unicorn")
    if parser.parse_args().refresh:
        extract()
    results = load()
    summaries(results)
    figure(results)
