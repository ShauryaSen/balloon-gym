"""Rebuild the Dec 11 station-keeping pilot table from step counts or original rows."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "flights.csv"
DATES = {"jul2021": "Jul", "2021-08-16": "Aug", "2021-09-16": "Sep", "2021-10-16": "Oct"}
COLS = ["coast", "mpc_blind", "mpc", "mpc_truth", *[f"C{i}" for i in range(1, 6)]]
STEPS = 960
SITES = 32


def extract(stream):
    """Keep only station time counts, record identifiers and paired launch keys."""
    flights = {}
    for line in stream:
        r = json.loads(line)
        assert r["task"] == "station_keeping" and r["n_balloons"] == 1
        date = Path(r["record"]).name.removeprefix("era5_tropics_").removesuffix("_l18_1h.npz")
        assert date in DATES and r["starts"] == ("zero" if date == "jul2021" else "spread")
        key = (date, r["seed"])
        row = flights.setdefault(key, {"hour": int(r["start_hours"])})
        assert row["hour"] == r["start_hours"], f"Unmatched launch {key}"
        name = r["controller"]
        if name == "qrdqn":
            path = Path(r["params"])
            assert path.name == "params_best.npz" and path.parent.name.startswith("r2-C")
            name = path.parent.name[3:]
        assert name in COLS and name not in row, (key, name)
        n = r["score"] * STEPS
        assert r["score"] == r["value"] and abs(n - round(n)) < 0.0002 and 0 <= n <= STEPS
        row[name] = round(n)
    assert len(flights) == len(DATES) * SITES
    rows = []
    for date in DATES:
        for seed in range(SITES):
            row = flights[date, seed]
            rows.append([date, seed, row["hour"], *[row[c] for c in COLS]])
    with DATA.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["record", "launch_seed", "start_hour", *COLS])
        writer.writerows(rows)


def build():
    with DATA.open() as f:
        entries = list(csv.DictReader(f))
    assert len(entries) == len(DATES) * SITES
    rng = np.random.default_rng(841948)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\small",
        r"\caption{Time within 50 km (\%) over 48 hours for 32 matched launches per 2021 record. "
        r"July reuses the training weather with new launches at hour zero. August through October use "
        r"other weather and staggered starts. August contributed to the forecast correction fit. "
        r"QR-DQN shows the mean $\pm$ sample standard deviation of "
        r"five training runs. The final column gives the planner perfect wind information.}",
        r"\label{tab:station-pilot}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{MPC, day-old wind} & & MPC \\",
        r"\cmidrule(lr){3-4}",
        r"Record & Drift & Alone & + readings & QR-DQN & Perfect \\",
        r"\midrule",
    ]
    for date, month in DATES.items():
        rows = [x for x in entries if x["record"] == date]
        assert [int(x["launch_seed"]) for x in rows] == list(range(SITES))
        hours = [int(x["start_hour"]) for x in rows]
        assert all(h == 0 if month == "Jul" else 24 <= h <= 180 for h in hours)
        counts = np.array([[int(x[c]) for c in COLS] for x in rows])
        assert np.all((0 <= counts) & (counts <= STEPS))
        values = counts * (100 / STEPS)
        drift, blind, mpc, perfect, *trained = values.mean(axis=0)
        qr, sd = np.mean(trained), np.std(trained, ddof=1)
        lines.append(rf"{month} & {drift:.1f} & {blind:.1f} & {mpc:.1f} & "
                     rf"${qr:.1f} \pm {sd:.1f}$ & {perfect:.1f} \\")
        if month == "Jul":
            lines.append(r"\midrule")
        # Each training run flew each launch. Resample the two axes independently,
        # keeping a launch's MPC and QR-DQN scores paired in every replicate.
        diff = values[:, 4:] - values[:, 2:3]
        sites = rng.integers(SITES, size=(10_000, SITES, 1))
        runs = rng.integers(len(trained), size=(10_000, 1, len(trained)))
        lo, hi = np.quantile(diff[sites, runs].mean(axis=(1, 2)), [0.025, 0.975])
        print(f"{month}  hours {min(hours)}–{max(hours)}  QR-DQN minus MPC in percentage points "
              f"{qr - mpc:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (HERE / "pilot.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--extract"]:
        extract(sys.stdin)
    elif sys.argv[1:]:
        raise SystemExit("Use build.py or build.py --extract < rows.jsonl")
    build()
