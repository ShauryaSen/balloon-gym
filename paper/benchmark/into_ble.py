"""Trained in BalloonGym, flown inside BLE (intoble1). Tables and figure for into_ble.md from into_ble.json.

    python paper/benchmark/into_ble.py gather OUT.json INTOBLE1_DIR    # on the cluster: rows, Part A scores, checks, costs
    python paper/benchmark/into_ble.py                                 # prints the tables, writes into_ble.png

into_ble.json holds every number: per-flight rows inside BLE (BLE's generated suite, seeds 0-383), Part A's 2021
validation scores under BLE's balloon, the training curves' summaries, the adapter checks and GPU-hours (sacct).
BLE's shipped controllers' rows come from ble_real.json (blereal1, same suite and seeds). Bootstrap: 2,000 resamples
of flights (seed 0) of the seed-mean per flight, percentile 95 % interval (pre-registered).
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = {"B": "BLE-like (BLE's balloon, generated winds, BLE conventions)", "A": "ERA5 limited + BLE's balloon",
        "S": "ERA5 limited, simple balloon (physics features not fed)",
        "S1": "same as S, adapter v1 (earlier run, disclosed; superseded)"}
PREFIX = {"B": "ble", "A": "era5", "S": "simple2", "S1": "simple"}  # simple = row S flown with adapter v1
P44 = (31.7, 38.2)  # perciatelli44's interval in ble_real.md (measured)
SS_LOW = 28.5


def gather(out, root):
    root = Path(root)
    data = {"flights": {}, "train": {}, "checks": {}, "part_a": None}
    for d in sorted((root / "rows").iterdir()):
        rows = [json.loads(p.read_text()) for p in sorted(d.glob("[0-9][0-9][0-9][0-9].json"))]
        keys = ("index", "twr50", "twr50_of_960", "steps", "ended_early", "out_of_power", "envelope_burst", "zeropressure",
                "mean_distance_km", "battery_min_wh", "pressure_min_pa", "pressure_max_pa", "commands_ble_down_stay_up", "wall_s")
        data["flights"][d.name] = {k: [r[k] for r in rows] for k in keys}
    for t in sorted((root / "runs").glob("*/trained.json")):
        run = t.parent
        curve = [json.loads(x) for x in (run / "curve.jsonl").read_text().splitlines()]
        man = json.loads((run / "manifest.json").read_text())
        data["train"][run.name] = {"trained": json.loads(t.read_text()), "device": man["device"],
                                   "validation": [(r["vector_steps"], r["validation_twr50"]) for r in curve if "validation_twr50" in r]}
    for p in sorted((root / "check").glob("*-check.json")):
        data["checks"][p.stem] = json.loads(p.read_text())
    a = root / "scores" / "part_a.json"
    if a.exists():
        data["part_a"] = json.loads(a.read_text())
    c = root / "scores" / "gpu_hours.json"
    if c.exists():
        data["gpu_hours"] = json.loads(c.read_text())
    Path(out).write_text(json.dumps(data))


def boot(per_flight, n=2000, seed=0):
    x = np.asarray(per_flight, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def row_stats(flights, prefix):
    names = sorted(k for k in flights if k.startswith(prefix + "-s"))
    if not names:
        return None
    per_seed = [np.asarray(flights[k]["twr50"]) for k in names]
    if any(len(x) != 384 for x in per_seed):
        return {"incomplete": {k: len(flights[k]["twr50"]) for k in names}}
    seed_means = 100 * np.array([x.mean() for x in per_seed])
    per_flight = 100 * np.mean(per_seed, axis=0)
    lo, hi = boot(per_flight)
    early = np.mean([np.mean(flights[k]["ended_early"]) for k in names])
    hours = 48 * np.mean([np.mean(flights[k]["twr50_of_960"]) for k in names])
    m = seed_means.mean()
    verdict = "matches" if m >= P44[0] else "competitive" if m >= SS_LOW else f"gap {m - SS_LOW:+.1f} to station_seeker's lower bound"
    return {"seeds": names, "seed_means": seed_means.round(2).tolist(), "mean": float(m), "sd": float(seed_means.std(ddof=1)),
            "boot": [float(lo), float(hi)], "hours": float(hours), "ended_early": float(early), "verdict": verdict}


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "gather":
        return gather(sys.argv[2], sys.argv[3])
    d = json.loads((HERE / "into_ble.json").read_text())
    base = json.loads((HERE / "ble_real.json").read_text())["flights"]["gen"]
    print("| controller | TWR50 % inside BLE, generated seeds 0–383 | per seed | hours of 48 | ended early | verdict |")
    print("|---|---|---|---|---|---|")
    for agent in ("perciatelli44", "station_seeker", "random"):
        x = 100 * np.asarray(base[agent]["twr50"])
        lo, hi = boot(x)
        print(f"| `{agent}` (BLE, cited code, measured) | {x.mean():.1f} [{lo:.1f}, {hi:.1f}] | — | {48 * np.mean(base[agent]['twr50_of_960']):.1f} | "
              f"{100 * np.mean(base[agent]['ended_early']):.1f} % | — |")
    stats = {}
    for key, label in ROWS.items():
        s = row_stats(d["flights"], PREFIX[key])
        stats[key] = s
        if s is None or "incomplete" in s:
            print(f"| {label} | {s} |")
            continue
        print(f"| {label} | {s['mean']:.1f} ± {s['sd']:.1f} [{s['boot'][0]:.1f}, {s['boot'][1]:.1f}] | "
              f"{', '.join(f'{v:.1f}' for v in s['seed_means'])} | {s['hours']:.1f} | {100 * s['ended_early']:.1f} % | {s['verdict']} |")
    figure(d, base, stats)


def figure(d, base, stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=150)
    items = [("perciatelli44", 100 * np.asarray(base["perciatelli44"]["twr50"]), "#257de0"),
             ("station_seeker", 100 * np.asarray(base["station_seeker"]["twr50"]), "#f47230"),
             ("random", 100 * np.asarray(base["random"]["twr50"]), "#8a8a8a")]
    labels, y = [], 0
    for name, x, c in items:
        lo, hi = boot(x)
        ax.plot([lo, hi], [y, y], color=c, lw=3, solid_capstyle="butt")
        ax.plot([x.mean()], [y], "o", color=c)
        labels.append(f"{name} (BLE)")
        y += 1
    colors = {"B": "#2a9d55", "A": "#7a4fc0", "S": "#c0392b"}
    short = {"B": "BalloonGym: BLE-like", "A": "BalloonGym: ERA5 + BLE balloon", "S": "BalloonGym: ERA5, simple balloon"}
    for key in ("B", "A", "S"):
        s = stats.get(key)
        if not s or "incomplete" in s:
            continue
        ax.plot(s["boot"], [y, y], color=colors[key], lw=3, solid_capstyle="butt")
        ax.plot([s["mean"]], [y], "o", color=colors[key])
        ax.plot(s["seed_means"], [y + 0.18] * len(s["seed_means"]), "|", color=colors[key], ms=7)
        labels.append(short[key])
        y += 1
    ax.axvspan(*P44, color="#257de0", alpha=0.08, lw=0)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("TWR50 inside BLE, generated suite seeds 0–383 (%)")
    ax.set_xlim(0, max(45, ax.get_xlim()[1]))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Flown inside unmodified BLE: mean, 95 % bootstrap over flights, ticks = seeds", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(HERE / "into_ble.png")


if __name__ == "__main__":
    main()
