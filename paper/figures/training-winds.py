"""Rebuild the Section 6.2 training-winds figure from the saved test scores, and print the appendix intervals."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[2]
scores = json.loads((root / "paper/sources/years.json").read_text())["ticks"]
ticks = scores["2022"]
def runs(arm):  # mean hours within 50 km for each of the five training runs
    return np.array([np.mean(ticks[f"{arm}-s{s}"]) * 48 / 960 for s in range(1, 6)])
def one(arm):
    return np.mean(ticks[arm if arm in ticks else f"{arm}-s1"]) * 48 / 960

plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})
C, G, B = "#B44D13", "#667482", "#235F96"
fig, (a, b) = plt.subplots(1, 2, figsize=(6.45, 2.5), sharey=True, gridspec_kw={"width_ratios": [1, 1.15]})
fig.subplots_adjust(top=.87, bottom=.24, left=.075, right=.985, wspace=.07)
def draw(ax, x, arm, color):
    v = runs(arm)
    ax.plot(x + np.linspace(-.13, .13, 5), v, "o", ms=2.8, color=color, alpha=.45, mew=0)
    ax.plot([x - .24, x + .24], [v.mean()] * 2, color=color, lw=2)
    ax.text(x, v.max() + .45, f"{v.mean():.1f}", ha="center", fontsize=8, color=color)
    print(arm, v.mean().round(2), v.std(ddof=1).round(2))
for i, arm in enumerate(["limited", "era5_1y", "era5_3y", "era5_6y", "archive"]):
    draw(a, i, arm, C)
a.set_xticks(range(5), ["30", "240", "720", "1,440", "3,120"])
a.set_xlabel("Days of ERA5 winds used for training")
a.set_title("(a) More historical weather", fontsize=9.5)
b.set_title("(b) Generated weather, matched training", fontsize=9.5)
for i, (arm, c) in enumerate([("era5_matched", C), ("ble_matched", G), ("gp_fitted_matched", G),
                              ("cbottle_calibrated_matched", G), ("cbottle_original_matched", G)]):
    draw(b, i, arm, c)
b.set_xticks(range(5), ["ERA5", "BLE", "Random\nfield", "cBottle\n(adapted)", "cBottle\n(original)"])
print("mpc", one("mpc"), "drift", one("drift"))
for ax in (a, b):
    ax.axhline(one("drift"), color="#8A949C", lw=.9, ls=":")
    ax.set(ylim=(0, 15), xlim=(-.5, 4.5)); ax.grid(axis="y", lw=.4, color="#CFD5D9"); ax.set_axisbelow(True)
    ax.spines[:].set_visible(False); ax.tick_params(length=0, labelsize=8)
a.text(-.45, one("drift") + .25, "Passive drift", fontsize=8, color="#667482")
a.set_yticks([0, 5, 10, 15]); a.set_ylabel("Hours within 50 km")
fig.savefig(Path(__file__).with_suffix(".pdf"))

# Four test years: 48 weather windows of 32 launches. Resample windows, launches within windows and training runs.
def pooled(arm):
    return np.array([[scores[y][f"{arm}-s{s}"] for y in ("2020", "2022", "2023", "2024")]
                     for s in range(1, 6)], float).reshape(5, 48, 32) * 48 / 960
rng = np.random.default_rng(0)
for arm, ref in [("archive", "limited")] + [(f"{x}_matched", "era5_matched") for x in
                                          ("ble", "gp_fitted", "cbottle_calibrated", "cbottle_original")]:
    x, y, diffs = pooled(arm), pooled(ref), []
    for _ in range(10000):
        w, n = rng.integers(0, 48, 48)[:, None], rng.integers(0, 32, (48, 32))
        i, j = rng.integers(0, 5, 5), rng.integers(0, 5, 5)
        diffs.append(x[i][:, w, n].mean() - y[j][:, w, n].mean())
    print(arm, "minus", ref, round(x.mean() - y.mean(), 2), np.percentile(diffs, [2.5, 97.5]).round(2))
