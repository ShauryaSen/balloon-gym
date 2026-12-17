"""BLE's shipped controllers flown inside BLE on its generated winds and on ERA5 (2021 validation, 2022 test).

    python paper/benchmark/ble_real.py     # rewrites the block between the TABLES markers in ble_real.md, and ble_real.png

Reads only ble_real.json (per-flight rows gathered from the cluster run blereal1). Bootstrap: 10,000 resamples of
flights, fixed seed, percentile 95 % interval of the mean.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "ble_real.json").read_text())
F = DATA["flights"]
AGENTS = ["perciatelli44", "station_seeker", "random"]
CONFIGS = [("gen", "BLE generated (seeds 0–383)"), ("val", "ERA5 2021 val (128)"), ("test", "ERA5 2022 test (384)"),
           ("test_f24", "2022, 24-h-old forecast, no noise"), ("test_onstation", "2022, start on station")]
COLORS = {"perciatelli44": "#257de0", "station_seeker": "#f47230", "random": "#8a8a8a"}
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def boot(x, n=10_000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def get(cfg, agent):
    return F.get(cfg, {}).get(agent)


def cell(cfg, agent):
    r = get(cfg, agent)
    if not r:
        return "—"
    m, lo, hi = boot(r["twr50"])
    h = 48 * np.mean(r["twr50_of_960"])
    return f"{100 * m:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] · {h:.1f} h"


def tables():
    s = ["### Main table: TWR50 inside BLE (measured)\n",
         "Mean TWR50 % over flights [95 % bootstrap interval] · hours within 50 km of the 48 (= fraction of all 960 steps "
         "× 48 h). TWR50 is BLE's own `eval_lib` metric: steps within 50 km over steps flown.\n"]
    s.append("| controller | " + " | ".join(n for _, n in CONFIGS) + " |")
    s.append("|---|" + "---|" * len(CONFIGS))
    for a in AGENTS:
        s.append(f"| `{a}` | " + " | ".join(cell(c, a) for c, _ in CONFIGS) + " |")
    s.append("\nFlights per cell: " + ", ".join(f"{k} {v}" for k, v in DATA["counts"].items()) + ".")

    s.append("\n\n### Early termination (measured)\n")
    s.append("Share of flights that ended before 960 steps, and why (BLE's terminal flags: out of power, envelope burst, "
             "zero pressure = fell too low).\n")
    s.append("| config | controller | ended early | out of power | burst | zero pressure | mean distance km | pressure range hPa | balloon steps outside 52.9–133.9 hPa | steps beyond ±30° lat |")
    s.append("|---|---|---|---|---|---|---|---|---|---|")
    for c, _ in CONFIGS:
        for a in AGENTS:
            r = get(c, a)
            if not r:
                continue
            pct = lambda k: f"{100 * np.mean(r[k]):.1f} %"
            lat = "—" if c == "gen" else f"{100 * np.mean(r['frac_lat_outside_record']):.2f} %"
            s.append(f"| {c} | `{a}` | {pct('ended_early')} | {pct('out_of_power')} | {pct('envelope_burst')} | "
                     f"{pct('zeropressure')} | {np.mean(r['mean_distance_km']):.0f} | "
                     f"{min(r['pressure_min_pa']) / 100:.1f}–{max(r['pressure_max_pa']) / 100:.1f} | "
                     f"{100 * np.mean(r['frac_pressure_outside_levels']):.2f} % | "
                     f"{lat} |")

    if get("test", "perciatelli44"):
        s.append("\n\n### ERA5 2022 by month (config `test`, measured)\n")
        s.append("Mean TWR50 % over the month's 32 launches.\n")
        s.append("| controller | " + " | ".join(MONTHS) + " |")
        s.append("|---|" + "---|" * 12)
        for a in AGENTS:
            r = get("test", a)
            if not r:
                continue
            m = np.asarray(r["month"])
            t = np.asarray(r["twr50"])
            s.append(f"| `{a}` | " + " | ".join(f"{100 * t[m == k].mean():.1f}" for k in range(1, 13)) + " |")

    u = DATA.get("unit_check")
    if u:
        d = u["max_abs_diff_ms"]
        s.append("\n\n### Wind field unit check (measured)\n")
        s.append(f"{u['n_points']:,} random queries (3 launches × 2 modes in each of the 24 monthly records of 2021 and 2022; ±1,500 km, 45–150 hPa, "
                 f"0–48 h) against scipy's `RegularGridInterpolator` on the whole record. Max |difference|: forecast "
                 f"{d['ble_forecast']:.1e} m/s, 24-h-old forecast {d['f24_forecast']:.1e}, f24 truth {d['f24_truth']:.1e} "
                 f"(float32 rounding). BLE's simplex noise on the ERA5 field (truth − forecast): s.d. "
                 f"{u['noise_sd_ms'][0]:.2f} / {u['noise_sd_ms'][1]:.2f} m/s (u / v).")
    return "\n".join(s) + "\n"


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfgs = [(c, n) for c, n in CONFIGS if any(get(c, a) for a in AGENTS)]
    fig, ax = plt.subplots(figsize=(8.5, 3.8), dpi=200)
    for k, a in enumerate(AGENTS):
        xs, ms, los, his = [], [], [], []
        for i, (c, _) in enumerate(cfgs):
            r = get(c, a)
            if not r:
                continue
            m, lo, hi = boot(r["twr50"])
            xs.append(i + (k - 1) * 0.22); ms.append(100 * m); los.append(100 * (m - lo)); his.append(100 * (hi - m))
        ax.errorbar(xs, ms, yerr=[los, his], fmt="o", ms=7, lw=2, capsize=0, color=COLORS[a], label=a,
                    markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xticks(range(len(cfgs)))
    ax.set_xticklabels([n.replace(" (", "\n(").replace(", ", ",\n", 1) for _, n in cfgs], fontsize=8, color="#191919")
    ax.set_ylabel("TWR50 inside BLE (%)", color="#191919")
    ax.set_ylim(0, None)
    ax.axvline(0.5, color="#cccccc", lw=1)
    ax.grid(axis="y", color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors="#666666")
    ax.legend(frameon=False, fontsize=8, loc="lower right", ncol=1)
    ax.set_title("BLE's controllers in BLE: generated weather vs ERA5 (mean, 95 % bootstrap interval)", fontsize=9,
                 color="#191919", loc="left")
    fig.tight_layout()
    fig.savefig(HERE / "ble_real.png", facecolor="white")


if __name__ == "__main__":
    md = HERE / "ble_real.md"
    text = md.read_text()
    a, b = "<!-- TABLES BEGIN (ble_real.py writes this block) -->", "<!-- TABLES END -->"
    head, rest = text.split(a)
    _, tail = rest.split(b)
    md.write_text(head + a + "\n\n" + tables() + "\n" + b + tail)
    figure()
    print("wrote", md, HERE / "ble_real.png")
