"""What forecast error costs: hours within 50 km as the forecast gets worse, for the planner and the learned controller.

Reads forecast_error.json and writes forecast_error.pdf, forecast_error.png and forecast_error.md. Nothing is flown.

    .venv/bin/python paper/fidelity/forecast_error.py
    .venv/bin/python paper/fidelity/forecast_error.py --refresh    # first rebuilds forecast_error.json (SSH to unicorn)

The flights are the ferr1 runs (paper/EXPERIMENTS.md, "What forecast error costs · ferr1"): the 128 launches of 2021
validation, forecast = truth - (s / 3.2) * e with e one stored GP error field per record. 2022 is never read.
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "forecast_error.json"
OLDER = ROOT / "paper" / "evidence" / "flights.csv"
REMOTE = "/share/dean/sps252/balloongym-transfer/ferr1"
REF2 = "/share/dean/sps252/balloongym-transfer/v2/scores/ref2"
SIGMAS = [0.0, 1.0, 2.0, 3.2, 5.0, 5.7]  # 5.7 added after the Loon result (EXPERIMENTS.md, ferr1)
# Our own measurement against 780 real Loon flights (paper/flights/README.md): RMS per wind component
LOON = {"ERA5 vs real Loon flights": 3.55, "day-old ERA5 vs real Loon flights": 5.73}
TRAINED_SIGMAS = [0.0, 1.0, 3.2, 5.0]
HOURS, MOVES, N = 48.0, 960, 128
DRAWS = 2000  # bootstrap resamples, as bg.summary
ZERO_SHOT = {"s1": "full-limited-s1-4955", "s2": "full-limited-s2-5041-r1", "s3": "full-limited-s3-9873-r1",
             "s4": "full-limited-s4-11545", "s5": "full-limited-s5-15667"}


def require(check, detail):
    if not check:
        raise ValueError(detail)


# --- collecting the rows from the cluster -----------------------------------------------------------------------

COLLECT = r'''
import glob, json, os, sys
F, REF2 = sys.argv[1], sys.argv[2]
def rows(pattern):
    out = []
    for f in sorted(glob.glob(pattern)):
        out += [json.loads(l) for l in open(f)]
    return out
planner = {}
for c in ("mpc", "mpc_blind"):
    for s in ("default", "0", "1.0", "2.0", "3.2", "5.0", "5.7"):
        r = rows(f"{F}/scores/planner/valid2021-{c}-e{s}-w*.jsonl")
        if r:
            planner[f"{c}|{s}"] = {str(x["launch_seed"]): x["ticks"] for x in r}
ref2 = {c: {str(x["launch_seed"]): x["ticks"] for x in rows(f"{REF2}/valid2021-{c}-w*.jsonl")} for c in ("mpc", "mpc_truth", "coast")}
learned = {}
for f in [f"{F}/scores/learned/all.jsonl"]:  # every learned policy flown in one job on one node
    if not os.path.exists(f):
        continue
    for x in map(json.loads, open(f)):
        learned.setdefault(x["policy"], {}).setdefault(x["condition"], [None] * 128)[x["launch"]] = x["twr50"]
gpucheck = {}
for f in sorted(glob.glob(f"{F}/scores/learned/gpucheck*.jsonl")):
    for x in map(json.loads, open(f)):
        gpucheck.setdefault(x["policy"], [None] * 128)[x["launch"]] = x["twr50"]
runs = {}
for d in sorted(glob.glob(f"{F}/runs/full-limited-e*")) + [f"/home/sps252/balloongym-transfer/runs/v2/{r}" for r in sys.argv[3:]]:
    if not os.path.exists(f"{d}/trained.json"):
        continue
    curve = [json.loads(l) for l in open(f"{d}/curve.jsonl")]
    evals = [r for r in curve if "validation_twr50" in r]
    last_quarter = [r["validation_twr50"] for r in evals if r["transitions"] >= 30_000_000]
    runs[os.path.basename(d)] = {"trained": json.load(open(f"{d}/trained.json")), "evals": len(evals),
                                 "last_quarter_twr50": last_quarter, "device": json.load(open(f"{d}/manifest.json"))["device"]}
checks = {os.path.basename(f): {str(x["launch_seed"]): x["ticks"] for x in map(json.loads, open(f))}
          for f in sorted(glob.glob(f"{F}/scores/planner/check-*.jsonl"))}
errors = json.load(open(f"{F}/errors/manifest.json"))
errors.pop("per_launch")
print(json.dumps({"planner": planner, "ref2": ref2, "learned": learned, "gpucheck": gpucheck, "runs": runs,
                  "checks": checks, "errors": errors}))
'''


def refresh():
    command = ["ssh", "-o", "BatchMode=yes", "unicorn",
               f"/share/dean/sps252/balloongym-transfer/venv/bin/python - {REMOTE} {REF2} {' '.join(ZERO_SHOT.values())}"]
    data = json.loads(subprocess.run(command, input=COLLECT, capture_output=True, text=True, check=True).stdout)
    for k, v in data["learned"].items():
        for c, xs in v.items():
            require(None not in xs, (k, c, "missing launches"))
    DATA.write_text(json.dumps(data, indent=0, sort_keys=True) + "\n")


# --- older simulator rows (paper/evidence) ----------------------------------------------------------------------

def older():
    with OLDER.open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 128, "flights.csv: 128 launches")
    mean = lambda c: float(np.mean([int(r[c]) for r in rows]) * HOURS / MOVES)
    out = {"truth": mean("truth"), "persistence, readings off": mean("forecast_blind"),
           "persistence, readings on": mean("forecast_measured"), "coast": mean("coast")}
    for s in ("0.5", "1", "2", "3.5", "5"):
        out[f"gp {s}, readings off"] = mean(f"gp_fitted@{s}")
        out[f"gp {s}, readings on"] = mean(f"on/gp_fitted@{s}")
    return out


# --- statistics -------------------------------------------------------------------------------------------------

def boot(x, seed=0):
    """bg.summary's interval: mean and a 95% bootstrap interval over launches (2000 resamples, seed 0)"""
    x = np.sort(np.asarray(x, float))
    draws = np.random.default_rng(seed).choice(x, (DRAWS, len(x))).mean(axis=1)
    return {"mean": float(x.mean()), "low": float(np.percentile(draws, 2.5)), "high": float(np.percentile(draws, 97.5)), "n": len(x)}


def statistics(d):
    seeds = sorted(d["ref2"]["mpc_truth"], key=int)
    require(len(seeds) == N, "128 validation launches")
    hours = lambda ticks: np.array([ticks[s] for s in seeds]) * HOURS / MOVES
    out = {"planner": {}, "ref2": {k: boot(hours(v)) for k, v in d["ref2"].items()}, "zero_shot": {}, "trained": {}}
    for key, ticks in d["planner"].items():
        controller, cond = key.split("|")
        if len(ticks) == N:
            out["planner"][key] = boot(hours(ticks))
    # paired difference readings on minus off, by sigma
    out["readings_gain"] = {}
    for s in ["default", "0", "1.0", "2.0", "3.2", "5.0", "5.7"]:
        a, b = d["planner"].get(f"mpc|{s}"), d["planner"].get(f"mpc_blind|{s}")
        if s == "default":
            a = d["ref2"]["mpc"]
        if a and b and len(a) == len(b) == N:
            out["readings_gain"][s] = boot(hours(a) - hours(b))

    def seeds_summary(values):
        v = np.array(values) * HOURS
        return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None, "n": len(v),
                "seeds": [float(x) for x in v]}

    conds = ["persistence", "0", "1.0", "2.0", "3.2", "5.0", "5.7"]
    for ckpt in ("best", "last"):
        names = [f"zs_{ckpt}_{k}" for k in ZERO_SHOT]
        out["zero_shot"][ckpt] = {c: seeds_summary([np.mean(d["learned"][n][c]) for n in names])
                                  for c in conds if all(c in d["learned"].get(n, {}) for n in names)}
    for s in TRAINED_SIGMAS:
        tag = {0.0: "e0", 1.0: "e1.0", 3.2: "e3.2", 5.0: "e5.0"}[s]
        entry = {}
        for ckpt in ("best", "last"):
            names = [n for n in d["learned"] if n.startswith(f"tr_{tag}_{ckpt}_")]
            entry[ckpt] = {c: seeds_summary([np.mean(d["learned"][n][c]) for n in names]) for c in conds
                           if names and all(c in d["learned"][n] for n in names)}
        runs = {k: v for k, v in d["runs"].items() if k.startswith(f"full-limited-{tag}-")}
        entry["curve_last_quarter"] = seeds_summary([np.mean(v["last_quarter_twr50"]) for v in runs.values()]) if runs else None
        entry["curve_best"] = seeds_summary([v["trained"]["best_twr50"] for v in runs.values()]) if runs else None
        entry["runs"] = sorted(runs)
        out["trained"][str(s)] = entry
    zs_runs = {k: v for k, v in d["runs"].items() if k in ZERO_SHOT.values()}
    out["zero_shot"]["curve_last_quarter"] = seeds_summary([np.mean(v["last_quarter_twr50"]) for v in zs_runs.values()])
    out["zero_shot"]["curve_best"] = seeds_summary([v["trained"]["best_twr50"] for v in zs_runs.values()])
    out["older"] = older()
    out["errors"] = d["errors"]
    return out


# --- figure -----------------------------------------------------------------------------------------------------

BLUE, ORANGE = "#2a78d6", "#eb6834"


def figure(stats):
    ink, muted, grid = "#0b0b0b", "#7a7973", "#e1e0d9"
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8,
                         "pdf.fonttype": 42})
    day_old = stats["errors"]["along_launches"]["persistence_rms"]
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.98, bottom=0.36)
    x = np.array(SIGMAS)

    def line(xs, ms, lo, hi, colour, ls, marker, label, fill=True):
        ms, lo, hi = map(np.array, (ms, lo, hi))
        ax.errorbar(xs, ms, yerr=[ms - lo, hi - ms], color=colour, ls=ls, lw=1.6, elinewidth=1.0, capsize=2.5,
                    marker=marker, ms=4.5, mfc=colour if fill else "white", mew=1.1, zorder=4, label=label)

    p = stats["planner"]
    for key, ls, label in (("mpc", "-", "Planner, readings on"), ("mpc_blind", (0, (4, 2)), "Planner, readings off")):
        b = [p[f"{key}|{COND[v]}"] for v in SIGMAS]
        line(x, [v["mean"] for v in b], [v["low"] for v in b], [v["high"] for v in b], BLUE, ls, "o", label + " [95%]",
             fill=key == "mpc")
    zs = stats["zero_shot"]["best"]
    m = np.array([zs[COND[v]]["mean"] for v in SIGMAS])
    sd = np.array([zs[COND[v]]["sd"] for v in SIGMAS])
    line(x, m, m - sd, m + sd, ORANGE, (0, (4, 2)), "s", "Learned, trained on day-old, zero-shot (± s.d., 5)", fill=False)
    tr = stats["trained"]
    have = [s for s in TRAINED_SIGMAS if tr[str(s)]["best"].get(COND[s])]
    if have:
        cond = lambda s: {0.0: "0", 1.0: "1.0", 3.2: "3.2", 5.0: "5.0"}[s]
        m = np.array([tr[str(s)]["best"][cond(s)]["mean"] for s in have])
        sd = np.array([tr[str(s)]["best"][cond(s)]["sd"] for s in have])
        line(np.array(have), m, m - sd, m + sd, ORANGE, "-", "s", "Learned, trained at that error (± s.d., 2–3)")
    # where the benchmark's day-old forecast sits: its measured RMS on these launches
    ax.axvline(day_old, color=muted, lw=0.8, ls=(0, (1, 2)), zorder=1)
    ax.text(day_old - 0.06, 24.6, f"day-old\nforecast\n(ERA5 vs\nERA5)\n{day_old:.1f} m/s", ha="right", va="top", fontsize=7, color=muted)
    marks = [(stats["ref2"]["mpc"]["mean"], BLUE, "o", True, "Day-old: planner, readings on (12.47)"),
             (p["mpc_blind|default"]["mean"], BLUE, "o", False, f"Day-old: planner, readings off ({p['mpc_blind|default']['mean']:.2f})"),
             (stats["zero_shot"]["best"]["persistence"]["mean"], ORANGE, "s", False,
              f"Day-old: learned zero-shot, best-checkpoint replay ({stats['zero_shot']['best']['persistence']['mean']:.2f})"),
             (stats["zero_shot"]["curve_last_quarter"]["mean"], ORANGE, "D", True,
              f"Day-old: learned, 2021 headline ({stats['zero_shot']['curve_last_quarter']['mean']:.2f} ± {stats['zero_shot']['curve_last_quarter']['sd']:.2f})")]
    for y, colour, marker, filled, label in marks:
        ax.plot([day_old], [y], ls="none", marker=marker, ms=6.5, color=colour, mfc=colour if filled else "white",
                mew=1.4, zorder=5, label=label)
    for label, xv in LOON.items():  # cited: our own Loon comparison
        ax.axvline(xv, color="#4a3aa7", lw=0.8, ls=(0, (5, 2, 1, 2)), zorder=1)
        ax.text(xv + 0.06, 3.2, label.replace(" vs ", " vs\n") + f"\n{xv:.2f} m/s", ha="left", va="top", fontsize=6.5,
                color="#4a3aa7")
    for xv, text, ha in ((1.0, "BLE ≈ 1.0", "center"), (3.15, "assumed by\nthe correction", "right")):
        ax.text(xv, 26.8, text, ha=ha, va="top", fontsize=7, color=muted)
    ax.axhline(stats["ref2"]["coast"]["mean"], color=muted, lw=1.0, ls=(0, (4, 3)), zorder=1, label="No control (coast)")
    ax.set_xlabel("Forecast error, m/s per wind component (RMS)")
    ax.set_ylabel("Hours within 50 km (of 48)")
    ax.set_xticks([0, 1, 2, 3.2, 5, 5.7], ["0\n(true wind)", "1", "2", "3.2", "5", "5.7"])
    ax.set_xlim(-0.25, 7.3)
    ax.set_ylim(0, 27)
    ax.set_yticks(np.arange(0, 25, 4))
    ax.tick_params(length=0, pad=3)
    ax.grid(axis="y", color=grid, lw=0.6)
    ax.set_axisbelow(True)
    handles = dict(zip(*ax.get_legend_handles_labels()[::-1]))
    order = [k for k in handles if not k.startswith("Day-old")] + [k for k in handles if k.startswith("Day-old")]
    order = [k for k in order if k != "No control (coast)"] + ["No control (coast)"]
    fig.legend([handles[k] for k in order], order, loc="lower left", bbox_to_anchor=(0.06, 0.0), ncol=2, frameon=False,
               fontsize=7, handlelength=2.4, columnspacing=1.6)
    fig.savefig(HERE / "forecast_error.pdf", metadata={"CreationDate": None})
    fig.savefig(HERE / "forecast_error.png", dpi=300)
    plt.close(fig)


# --- page -------------------------------------------------------------------------------------------------------

COND = {0.0: "0", 1.0: "1.0", 2.0: "2.0", 3.2: "3.2", 5.0: "5.0", 5.7: "5.7"}


def page(stats, d):
    p, zs, tr, er = stats["planner"], stats["zero_shot"], stats["trained"], stats["errors"]
    day_old = er["along_launches"]["persistence_rms"]
    ci = lambda b: f"{b['mean']:.1f} [{b['low']:.1f}, {b['high']:.1f}]"
    sd = lambda v: f"{v['mean']:.1f} ± {v['sd']:.1f}" if v else "–"
    cols = [COND[s] for s in SIGMAS]
    head = "| Controller | " + " | ".join(f"{s:g}" for s in SIGMAS) + f" | day-old ({day_old:.1f}) |"
    rule = "|---|" + "---:|" * (len(SIGMAS) + 1)
    rows = [
        "| Planner, readings on [95%] | " + " | ".join(ci(p[f"mpc|{c}"]) for c in cols) + f" | {ci(stats['ref2']['mpc'])}¹ |",
        "| Planner, readings off [95%] | " + " | ".join(ci(p[f"mpc_blind|{c}"]) for c in cols) + f" | {ci(p['mpc_blind|default'])} |",
        "| Gain from readings, paired [95%] | " + " | ".join(ci(stats["readings_gain"][c]) for c in cols)
        + f" | {ci(stats['readings_gain']['default'])} |",
        "| Learned zero-shot, best checkpoint (5 seeds) | " + " | ".join(sd(zs["best"].get(c)) for c in cols)
        + f" | {sd(zs['best']['persistence'])}² |",
        "| Learned zero-shot, last checkpoint (5 seeds) | " + " | ".join(sd(zs["last"].get(c)) for c in cols)
        + f" | {sd(zs['last']['persistence'])} |",
    ]
    for ckpt, label in (("best", "best checkpoint"), ("last", "last checkpoint")):
        cells = [sd(tr[str(s)][ckpt].get(COND[s])) if str(s) in tr and tr[str(s)][ckpt] else "–" for s in SIGMAS]
        rows.append(f"| Learned trained at that error, {label} (seeds: 3, 2, 2, 3) | " + " | ".join(cells) + " | – |")
    cells = [sd(tr[str(s)]["curve_last_quarter"]) if str(s) in tr and tr[str(s)]["curve_last_quarter"] else "–" for s in SIGMAS]
    rows.append("| Learned trained at that error, curve last quarter³ | " + " | ".join(cells)
                + f" | {sd(zs['curve_last_quarter'])}⁴ |")
    trained_any = [s for s in TRAINED_SIGMAS if tr[str(s)]["best"]]
    matrix = []
    if trained_any:
        matrix = ["", "**Trained at one error, flown at another** (best checkpoint, mean ± s.d. over seeds, hours; 3 seeds at 0 and 5, 2 at 1 and 3.2):", "",
                  "| Trained at \\ flown at | " + " | ".join(f"{s:g}" for s in SIGMAS) + " | day-old |",
                  "|---|" + "---:|" * (len(SIGMAS) + 1)]
        for s in trained_any:
            b = tr[str(s)]["best"]
            matrix.append(f"| {s:g} | " + " | ".join(sd(b.get(c)) for c in cols) + f" | {sd(b.get('persistence'))} |")
        matrix.append(f"| day-old (zero-shot, 5 seeds) | " + " | ".join(sd(zs["best"].get(c)) for c in cols)
                      + f" | {sd(zs['best']['persistence'])} |")
    o = stats["older"]
    older_rows = ["| Older simulator (hourly 2° ERA5, 4 dates) | 0.5 | 1 | 2 | 3.5 | 5 | day-old | true wind |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ("on", "off"):
        older_rows.append(f"| Planner, readings {k} | " + " | ".join(f"{o[f'gp {x}, readings {k}']:.1f}" for x in ("0.5", "1", "2", "3.5", "5"))
                          + f" | {o[f'persistence, readings {k}']:.1f} | {o['truth']:.1f} |")
    checks = check_text(d)
    return head, rule, rows, matrix, older_rows, checks


def check_text(d):
    """The sigma = 0 and default-path checks, counted from the rows"""
    ref = d["ref2"]
    out = {}
    for c in ("mpc", "mpc_blind"):
        rows = d["planner"][f"{c}|0"]
        diff = [rows[k] - ref["mpc_truth"][k] for k in rows]
        out[f"{c}_s0_equal"] = sum(x == 0 for x in diff)
        out[f"{c}_s0_mean_diff_h"] = float(np.mean(diff)) * HOURS / MOVES
    rows = d["planner"]["mpc|default"]
    diff = [rows[k] - ref["mpc"][k] for k in rows]
    out["default_n"], out["default_equal"] = len(diff), sum(x == 0 for x in diff)
    for name, rows in d["checks"].items():
        mine = d["planner"]["mpc|default" if "-mpc-" in name else "mpc_blind|0"]
        out[name] = (len(rows), sum(rows[k] == mine[k] for k in rows))
    return out


def write_md(stats, d):
    head, rule, rows, matrix, older_rows, c = page(stats, d)
    p, zs, er = stats["planner"], stats["zero_shot"], stats["errors"]
    al = er["along_launches"]
    band = [r["persistence_rms_band"] for r in er["records"] if "persistence_rms_band" in r]
    stored = [r["rms_band"] for r in er["records"]]
    truth = stats["ref2"]["mpc_truth"]["mean"]
    lines = [
        "# What forecast error costs: hours within 50 km",
        "",
        "**Limitation.** The 128 launches of 2021 validation (12 windows of 240 h from the 16th, 10 or 11 launches each), "
        "historical ERA5 weather, not real flight. One stored error pattern per window, scaled to each size, so the sizes "
        "differ only in amplitude. A Gaussian-process error is not a real forecast's error: the day-old forecast is placed "
        "on the axis by its RMS only. Nothing here reads 2022.",
        "",
        "![Hours within 50 km against forecast error](forecast_error.png)",
        "",
        "*Caption.* Hours within 50 km of the station, out of 48, when the controller's forecast is the true wind minus a "
        "random error field of the given RMS per wind component (the simulator's own error kernel: Matérn 5/2 over 544 km "
        "and 1.3 km, Matérn 3/2 over 9.1 h). Blue: the package's planner (MPC, 12 h horizon, replanning every 72 min), "
        "with in-flight wind readings correcting the forecast (solid) or without (dashed); 95% bootstrap intervals over "
        "launches. Orange: the learned QR-DQN controller (setup C, ERA5 `limited` arm), trained on the day-old forecast "
        "and flown zero-shot at each error (dashed, 5 seeds), or trained and validated at that error (solid; 3 seeds at 0 and 5 m/s, 2 at 1 and 3.2); "
        "bars ± 1 s.d. over seeds, best-on-validation checkpoints. The dotted line is the measured RMS of the benchmark's "
        f"day-old (24 h persistence) forecast error on these launches, {al['persistence_rms']:.1f} m/s; its markers are "
        "the scores with that forecast. Purple dash-dot lines: our own measurement against 780 real Loon flights "
        "(`paper/flights/README.md`), ERA5 3.55 m/s and 24-h-old ERA5 5.73 m/s RMS per component. The 5.7 m/s level was "
        "added after that measurement. Every controller's correction assumes 3.2 m/s throughout. Grey dashed: no control.",
        "",
        "## Hours within 50 km (of 48)",
        "",
        head, rule, *rows,
        "",
        f"¹ ref2's row (same planner, same launches). ² The best checkpoint was chosen on these 128 launches under the "
        f"day-old forecast, so this cell is biased up; the last checkpoint is unselected. ³ Mean validation score over the "
        f"last quarter of training (30–40M transitions, GPU), at the training error. ⁴ The paper's 2021 headline for "
        f"`limited` (same definition, day-old forecast).",
        *matrix,
        "",
        *reading(stats),
        "",
        "## Where the day-old forecast sits",
        "",
        f"- Measured RMS per component of the 24 h persistence error along the 128 launches (frames spanning each 48 h "
        f"flight, grid points within 5° of the station, all 18 levels): **{al['persistence_rms']:.2f} m/s** (median over "
        f"launches {al['persistence_rms_launch_median']:.2f}). Over the whole 10°S–10°N band, by window: "
        f"{min(band):.2f}–{max(band):.2f} m/s.",
        f"- The stored error at nominal 3.2 m/s measures {al['stored_rms_at_3.2']:.2f} m/s on the same points "
        f"({min(stored):.2f}–{max(stored):.2f} over the band, by window), so the axis is close to nominal.",
        "- The benchmark's correction assumes 3.2 m/s (`FORECAST_SIGMA_MS`, fitted at 20–50°N); BLE's forecast error is "
        "about 1.0 m/s (project figure, not measured here).",
        "- Against real flights (cited, our own measurement, `paper/flights/README.md`): ERA5 itself is off by 3.55 m/s RMS "
        "per component against 780 Loon flights, and 24-h-old ERA5 by 5.73 m/s (4.34 m/s ERA5 against ERA5 on the same "
        "samples). So 3.2 m/s is about the size of the analysis error, not of a day-old forecast's.",
        "",
        "## Checks",
        "",
        f"- **Error 0 reproduces the true-wind planner.** With error 0 the forecast equals the truth bit for bit. "
        f"Readings on: {c['mpc_s0_equal']}/128 launches equal ref2's true-wind row to the step; readings off: "
        f"{c['mpc_blind_s0_equal']}/128. Mean differences {c['mpc_s0_mean_diff_h']:+.3f} and {c['mpc_blind_s0_mean_diff_h']:+.3f} h "
        f"({p['mpc|0']['mean']:.2f} and {p['mpc_blind|0']['mean']:.2f} against {truth:.2f}). All differing launches are in "
        "windows flown on two machines (acadia, jingjie-cpu-04); ref2's own unmodified script, run on the machine that gave the most "
        "differences (acadia, window 2), matches ours on all 11 launches. The planner's flights change by a few steps "
        "between CPU types (floating point), not between code paths.",
        f"- **The default path is unchanged.** Without the flag, the copied scorer's day-old planner on windows 0–1 "
        f"equals ref2's row on {c['default_equal']}/{c['default_n']} launches; on the same machine (lisbeth, window 0), "
        "ref2's unmodified script and ours agree on all 11.",
        "- **Learned replay.** The learned flights are hardware-sensitive too: replaying the five best checkpoints under "
        "the day-old forecast gives "
        + ", ".join(f"{v:.2f}" for v in zs["best"]["persistence"]["seeds"])
        + " h on CPU against " + ", ".join(f"{v:.2f}" for v in zs["curve_best"]["seeds"])
        + " h logged at training (GPU). So every learned number on this page comes from one CPU job on one machine.",
        "",
        "## The same question in the older simulator",
        "",
        "`paper/evidence/flights.csv` (balloon_sim, hourly ERA5 on a 2° grid, 32 launches on each of 16 April, July, "
        "September and October 2021) has the same planner with a fitted-GP error at 0.5–5 m/s, readings on and off. "
        "Other code, other launches and a different readings correction, so these rows are shown beside the new ones, not pooled:",
        "",
        *older_rows,
        "",
        "## Compute and files",
        "",
        "- **Compute (sacct).** GPU: 12.38 GPU-hours for the 10 completed training runs (58–85 min each on A6000, A40, "
        "H100), 2.11 lost to 5 preemptions (each restarted from zero), about 0.05 for one GPU replay check: **14.5 of 16**. "
        "Two of the planned 12 runs (s = 1.0 and 3.2, seed 3) were cancelled before starting, for budget. CPU (sacct): "
        "36 core-hours (planner 32.6 over 158 window jobs, learned evaluations 2.8, checks and error fields 0.7).",
        "- **Code and rows.** `unicorn:/share/dean/sps252/balloongym-transfer/ferr1/` (`planner/`, `learn/`, `errors/`, "
        "`runs/`, `scores/`, `logs/`). Ledger entry: `paper/EXPERIMENTS.md`, \"What forecast error costs · ferr1\".",
        "",
        "Reproduce from the repository root: `.venv/bin/python paper/fidelity/forecast_error.py` (reads "
        "`forecast_error.json`); `--refresh` first rebuilds the JSON from the cluster rows over SSH.",
    ]
    return lines


def reading(stats):
    """The sentences under the table, written by hand: stop if the numbers no longer support their wording"""
    p, zs, tr = stats["planner"], stats["zero_shot"], stats["trained"]
    on = {c: p[f"mpc|{c}"]["mean"] for c in ("0", "1.0", "2.0", "3.2", "5.0", "5.7")}
    off = {c: p[f"mpc_blind|{c}"]["mean"] for c in ("0", "1.0", "2.0", "3.2", "5.0", "5.7")}
    day_on, day_off = stats["ref2"]["mpc"]["mean"], p["mpc_blind|default"]["mean"]
    z = {c: zs["best"][c]["mean"] for c in ("0", "1.0", "5.0", "5.7", "persistence")}
    t = {s: tr[str(s)]["best"][COND[s]]["mean"] for s in TRAINED_SIGMAS}
    t_day = [tr[str(s)]["best"]["persistence"]["mean"] for s in TRAINED_SIGMAS]
    require(on["5.7"] < day_on < on["5.0"] and off["5.7"] > day_off - 0.5, "day-old sits near 5-5.7 for the planner")
    require(all(stats["readings_gain"][c]["low"] > 0 for c in ("1.0", "2.0", "3.2", "5.0", "5.7")), "readings help")
    require(z["0"] - z["5.7"] < 2.0 and on["0"] - on["5.7"] > 8, "zero-shot is flat, planner is steep")
    require(all(t[s] > zs["best"][COND[s]]["mean"] + 0.8 for s in TRAINED_SIGMAS), "training at s beats zero-shot at s")
    require(t[5.0] > on["5.0"] + 2 and t[0.0] < on["0"] - 2, "learned above planner at 5, below at 0")
    require(max(t_day) < z["persistence"], "GP-trained policies do not beat the day-old-trained one on day-old")
    f = lambda v: f"{v:.1f}"
    return [
        "## Reading (measured, 2021 validation only)",
        "",
        f"- **Planner.** With readings, {f(on['0'])} h at error 0, {f(on['1.0'])} at 1 m/s, {f(on['3.2'])} at 3.2, "
        f"{f(on['5.0'])} at 5 and {f(on['5.7'])} at 5.7; the day-old forecast gives {f(day_on)}, between the 5 and 5.7 m/s "
        f"GP errors, close to its measured {stats['errors']['along_launches']['persistence_rms']:.1f} m/s. Without readings "
        f"the fall is steeper ({f(off['3.2'])} at 3.2, {f(off['5.7'])} at 5.7, {f(day_off)} day-old); readings are worth "
        f"{stats['readings_gain']['1.0']['mean']:.1f} h at 1 m/s and 5–6 h from 3.2 m/s up. So for the planner the "
        f"{on['0'] - day_on:.1f} h between the day-old row and the true-wind row is forecast error: an information problem.",
        f"- **Learned, trained on the day-old forecast.** Nearly flat: {f(z['0'])} h with the true wind, {f(z['1.0'])} at "
        f"1 m/s, {f(z['5.7'])} at 5.7. A better forecast barely helps a controller that never trained with one.",
        f"- **Learned, trained at the error it meets.** {f(t[0.0])} h at 0, {f(t[1.0])} at 1, {f(t[3.2])} at 3.2 and "
        f"{f(t[5.0])} at 5 m/s: above zero-shot at every error and above the planner from 3.2 m/s up, but "
        f"{on['0'] - t[0.0]:.1f} h below the planner with the true wind (best checkpoints are chosen at their own error; the "
        f"unselected last checkpoints give {', '.join(f(tr[str(s)]['last'][COND[s]]['mean']) for s in TRAINED_SIGMAS)}). "
        f"They are robust across GP errors (table below), yet under the real day-old forecast all score "
        f"{min(t_day):.1f}–{max(t_day):.1f} h, no better than the day-old-trained policy ({f(z['persistence'])} best, biased "
        f"up by selection; {zs['last']['persistence']['mean']:.1f} last): a GP error of matching size does not stand in for "
        "persistence error when training.",
        f"- **What the assumed size costs.** At 3.2 m/s, the benchmark's assumed scale, the planner with readings scores "
        f"{f(on['3.2'])} h; at BLE's about 1 m/s, {f(on['1.0'])}. The benchmark's actual day-old forecast is larger than the "
        f"3.2 m/s its correction assumes (5.2 m/s measured, {f(day_on)} h); against real Loon flights, 3.2 m/s is about "
        "ERA5's own analysis error.",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="rebuild forecast_error.json from the cluster (read-only SSH)")
    arguments = parser.parse_args()
    if arguments.refresh:
        refresh()
    stats = statistics(json.loads(DATA.read_text()))
    figure(stats)
    (HERE / "forecast_error.md").write_text("\n".join(write_md(stats, json.loads(DATA.read_text()))) + "\n")
