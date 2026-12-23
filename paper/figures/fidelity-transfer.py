"""Rebuild the July fidelity figure from the saved MPC and QR-DQN flights."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[2]
paper = root / "paper"
with (paper / "evidence/flights.csv").open() as f:
    flights = sorted((r for r in csv.DictReader(f) if r["date"] == "2021-07-16"),
                     key=lambda r: int(r["seed"]))
assert [int(r["seed"]) for r in flights] == list(range(32))
with (paper / "fidelity/planner.csv").open() as f:
    planner = {r["condition"]: float(r["2021-07-16_pct"]) for r in csv.DictReader(f)}
with (paper / "fidelity/learner.csv").open() as f:
    learner = {r["condition"]: float(r["mean_pct"]) for r in csv.DictReader(f)}
runs = {}
for path in sorted((root / "results/qrdqn/sweep").glob("*/test.json")):
    run = json.loads(path.read_text())
    runs.setdefault(run["copy"], {})[run["seed"]] = run["test_twr50"]


def scores(key, prefix):
    if prefix is None:
        assert set(runs[key]) == set(range(1, 6))
        values = np.mean(list(runs[key].values()), axis=0) * 100
        expected = learner[key]
    else:
        values = np.array([float(r[prefix + key]) for r in flights]) * 100 / 960
        expected = planner[prefix + key]
    assert values.shape == (32,) and abs(values.mean() - expected) < 1e-5
    return values


panels = [
    ("Altitude levels", "levels", [10, 9, 6, 3, 2, 1], ["10", "9", "6", "3", "2", "1"]),
    ("Time spacing", "frames", [3, 6, 12, 24, "frozen"], ["3 h", "6 h", "12 h", "24 h", "Frozen"]),
    ("Grid spacing", "grid", [2, 4, 8], ["4°", "8°", "16°"]),
]
series = [
    ("", "MPC without readings", "#667482", "s", "--"),
    ("on/", "MPC with readings", "#235F96", "o", "-"),
    (None, "QR-DQN", "#B44D13", "D", "-"),
]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 3, figsize=(6.45, 2.45), sharey=True,
                         gridspec_kw={"width_ratios": [6, 5.6, 3.3]})
fig.subplots_adjust(top=.73, bottom=.13, left=.105, right=.978, wspace=.16)
draws = np.random.default_rng(0).integers(0, 32, (10000, 32))
for ax, (title, axis, settings, ticks) in zip(axes, panels):
    for i, (prefix, label, color, marker, style) in enumerate(series):
        vals = np.array([scores(f"{axis}:{v}", prefix) for v in settings])
        mean = vals.mean(axis=1)
        lo, hi = np.percentile(vals[:, draws].mean(axis=2), [2.5, 97.5], axis=1)
        ax.errorbar(np.arange(len(ticks)) + .075 * (i - 1), mean, yerr=[mean-lo, hi-mean],
                    label=label, color=color, marker=marker, ms=3.5, ls=style, lw=1.35,
                    elinewidth=.85, ecolor=color+"99")
    ax.set(ylim=(0, 55), xticks=range(len(ticks)), xticklabels=ticks,
           xlim=(-.38, len(ticks) - .45))
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", lw=.4, color="#CFD5D9")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=4, labelsize=8)
axes[0].set_yticks(range(0, 51, 10))
axes[0].set_ylabel("Time within 50 km (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
           fontsize=9, frameon=False)
fig.savefig(Path(__file__).with_suffix(".pdf"))
