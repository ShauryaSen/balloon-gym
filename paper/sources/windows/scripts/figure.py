"""windows.png: 2021 validation hours within 50 km against number of training windows and launches per window.

Reads ../curves_full.json (v1, v1b full runs) and ../curves_fast2.json (fast2 runs), both made by extract.py on
Unicorn from runs/*/curve.jsonl. Only 2021 validation is read; 2022 is never loaded.
python figure.py  ->  ../windows.png, ../windows.json
"""
import json, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent.parent
runs = {**json.loads((here / "curves_full.json").read_text())}
fast = here / "curves_fast2.json"
if fast.exists():
    runs.update(json.loads(fast.read_text()))

# arm -> (weather, windows, launches per window); 2,184 launches split over the windows unless stated
ARMS = {
    "full-limited": ("ERA5", 3, 728), "full-era5_1y": ("ERA5", 24, 91), "full-era5_3y": ("ERA5", 72, 30.3),
    "full-era5_6y": ("ERA5", 144, 15.2), "full-archive": ("ERA5", 312, 7),
    "full-gp_fitted_24": ("fitted GP", 24, 91), "full-gp_fitted_312": ("fitted GP", 312, 7),
    "lim_l7": ("ERA5", 3, 7), "gp312_l128": ("fitted GP", 312, 128), "e144_l128_20M": ("ERA5", 144, 128),
    "lim_l13": ("ERA5", 3, 13), "gp312_l32": ("fitted GP", 312, 32), "gp24_l7": ("fitted GP", 24, 7),
}

def window_mean(valid, lo, hi):
    v = [h for t, h in valid if lo < t <= hi]
    return 48 * float(np.mean(v)) if v else None

by_arm = {}
for name, r in runs.items():
    m = re.match(r"(.*)-s(\d+)-", name)
    arm, seed = m.group(1), int(m.group(2))
    if arm not in ARMS:
        continue
    last = r["valid"][-1][0] if r["valid"] else 0
    key = (arm, seed)
    if key not in by_arm or last > by_arm[key]["last"]:
        by_arm[key] = {"last": last, "valid": r["valid"]}

rows = []
for (arm, seed), r in sorted(by_arm.items()):
    w, n, lpw = ARMS[arm]
    rows.append({"arm": arm, "seed": seed, "weather": w, "windows": n, "launches_per_window": lpw,
                 "late6": window_mean(r["valid"], 5.1e6, 6.0e6), "h20": window_mean(r["valid"], 15e6, 20e6),
                 "lastq": window_mean(r["valid"], 30e6, 40e6) if r["last"] >= 40e6 else None})
(here / "windows.json").write_text(json.dumps(rows, indent=1))

C = {"ERA5": "#257de0", "fitted GP": "#f47230"}
fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), constrained_layout=True)

def panel(ax, metric, xkey, title, xlabel, split_fixed):
    for w in C:
        fixed_pts, new_pts = {}, {}
        for r in rows:
            if r["weather"] != w or r[metric] is None:
                continue
            fixed = r["arm"].startswith("full-")
            (fixed_pts if fixed else new_pts).setdefault(r[xkey], []).append(r[metric])
        for pts, filled in ((fixed_pts, False), (new_pts, True)):
            if not pts:
                continue
            xs = sorted(pts)
            for x in xs:
                ax.scatter([x] * len(pts[x]), pts[x], s=22, alpha=0.45,
                           facecolor=C[w] if filled else "none", edgecolor=C[w], linewidth=1.2)
            ms = [np.mean(pts[x]) for x in xs]
            if split_fixed or not filled:
                ax.plot(xs, ms, "-" if not filled else "--", color=C[w], lw=2,
                        marker="o", ms=8, mfc=C[w] if filled else "white", mec=C[w],
                        label=f"{w}, {'2,184 launches split over windows' if not filled else '128 launches per window (fast2)'}")
            else:
                ax.plot(xs, ms, "o", color=C[w], ms=8, label=f"{w}, fast2 launch count")
    ax.set_xscale("log"); ax.set_title(title, fontsize=10, loc="left"); ax.set_xlabel(xlabel)
    ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False)

panel(axes[0], "lastq", "windows", "a  40M transitions, last quarter (v1, v1b)", "training windows", True)
panel(axes[1], "late6", "windows", "b  6M transitions, before and after", "training windows", True)
ax = axes[2]
for w in C:
    groups = {}
    for r in rows:
        if r["weather"] == w and r["late6"] is not None:
            groups.setdefault((r["arm"], r["windows"], r["launches_per_window"]), []).append(r["late6"])
    for (arm, n, lpw), v in groups.items():
        filled = not arm.startswith("full-")
        ax.scatter([lpw] * len(v), v, s=22, alpha=0.45, facecolor=C[w] if filled else "none", edgecolor=C[w], lw=1.2)
        ax.plot([lpw], [np.mean(v)], "o", ms=8, color=C[w], mfc=C[w] if filled else "white", mec=C[w])
        ax.annotate(f"{n}", (lpw, np.mean(v)), xytext=(6, -3), textcoords="offset points", fontsize=7, color="#555")
    ax.plot([], [], "o", color=C[w], label=f"{w} (label = windows)")
ax.set_xscale("log"); ax.set_title("c  6M transitions, by launches per window", fontsize=10, loc="left")
ax.set_xlabel("training launches per window"); ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("2021 validation hours within 50 km (of 48)")
for ax in axes:
    ax.legend(fontsize=7, frameon=False, loc="lower left")
fig.text(0.01, -0.03, "Measured, 2021 ERA5 validation (128 launches, all 12 months). Small points = seeds; large = mean. "
         "Open markers: trainer as run (2,184 launch draws split over windows); filled: fast2 runs with the stated launch count.",
         fontsize=7.5)
fig.savefig(here / "windows.png", dpi=170, bbox_inches="tight")
print(json.dumps([r for r in rows if not r["arm"].startswith("full-")], indent=0))
