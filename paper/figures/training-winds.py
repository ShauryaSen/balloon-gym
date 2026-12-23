"""Draw training-winds.pdf: hours within 50 km in 2022 by the winds used for training.

    python paper/figures/training-winds.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tables import DAYS, HOURS, SOURCES, scores

ORANGE, GRAY = "#B44D13", "#667482"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})


def draw(ax, x, runs, color):
    """One dot per training run, a bar at their mean"""
    ax.plot(x + np.linspace(-.13, .13, len(runs)), runs, "o", ms=2.8, color=color, alpha=.45, mew=0)
    ax.plot([x - .24, x + .24], [runs.mean()] * 2, color=color, lw=2)
    ax.text(x, runs.max() + .45, f"{runs.mean():.1f}", ha="center", fontsize=8, color=color)


fig, (a, b) = plt.subplots(1, 2, figsize=(6.45, 2.5), sharey=True, gridspec_kw={"width_ratios": [1, 1.15]})
fig.subplots_adjust(top=.87, bottom=.24, left=.075, right=.985, wspace=.07)
for x, days in enumerate(DAYS):
    draw(a, x, HOURS * scores("training_days", days=days, year=2022).mean(axis=1), ORANGE)
for x, source in enumerate(SOURCES):
    draw(b, x, HOURS * scores("training_sources", source=source, year=2022).mean(axis=1), ORANGE if source == "era5" else GRAY)
a.set_title("(a) More historical weather", fontsize=9.5)
a.set_xticks(range(len(DAYS)), [f"{days:,}" for days in DAYS])
a.set_xlabel("Days of ERA5 winds used for training")
b.set_title("(b) Generated weather, matched training", fontsize=9.5)
b.set_xticks(range(len(SOURCES)), ["ERA5", "BLE", "Random\nfield", "cBottle\n(adapted)", "cBottle\n(original)"])
drift = HOURS * scores("station_keeping", controller="drift").mean()
for ax in (a, b):
    ax.axhline(drift, color="#8A949C", lw=.9, ls=":")
    ax.set(ylim=(0, 15), xlim=(-.5, 4.5))
    ax.grid(axis="y", lw=.4, color="#CFD5D9")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=8)
a.text(-.45, drift + .25, "Passive drift", fontsize=8, color=GRAY)
a.set_yticks([0, 5, 10, 15])
a.set_ylabel("Hours within 50 km")
fig.savefig(Path(__file__).with_suffix(".pdf"), metadata={"CreationDate": None})
