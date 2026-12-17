"""How much station-keeping time is lost when the planner's wind data is made coarser: one figure and one table.

Reads the stored flights (paper/evidence/flights.csv, four weather periods in 2021) and writes knobs.pdf,
knobs.png and knobs.md. No flight is rerun.

    .venv/bin/python paper/fidelity/knobs.py
    .venv/bin/python paper/fidelity/knobs.py --check-settings    # also reads the raw flight logs (SSH to unicorn)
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
FLIGHTS = ROOT / "paper" / "evidence" / "flights.csv"
JULY_LOG = ROOT / "results" / "rows-fidelity-2026-11-17.jsonl"
# date: (name, colour, marker) of its thin line
PERIODS = {"2021-04-16": ("April", "#2a78d6", "o"), "2021-07-16": ("July", "#eb6834", "s"),
           "2021-09-16": ("September", "#1baf7a", "^"), "2021-10-16": ("October", "#4a3aa7", "D")}
N = 32  # launches per period
MOVES = 960  # 3-minute moves in a 48 h flight
HOURS = 48.0
DRAWS = 10_000
# Fields of a logged flight that are its outcome or its launch, not a setting
PER_FLIGHT = {"seed", "start_lat", "start_lon", "goal_lat", "goal_lon", "starts_lat", "starts_lon", "targets_lat",
              "targets_lon", "cost_km", "summed_km", "final_km", "closest_km", "closest_move", "farthest_km",
              "escape_final_km", "arrived", "arrived_move", "arrived_count", "visited_count", "covered_fraction",
              "seconds", "copy", "controller", "wind_error_ms", "level_difference_error_ms", "one_x_ms", "size_ms"}

# (panel title, x-axis label, settings from full to coarsest as (stored condition, tick label, table label))
KNOBS = [
    ("Height levels", "Levels the planner sees", [("truth", "18\n(full)", "18 (full)")]
     + [(f"levels:{n}", str(n), str(n)) for n in (10, 9, 6, 3, 2, 1)]),
    ("Time spacing", "Hours between wind snapshots", [("truth", "1\n(full)", "1 h (full)")]
     + [(f"frames:{k}", str(k), f"{k} h") for k in (3, 6, 12, 24)] + [("frames:frozen", "frozen", "frozen")]),
    ("Horizontal grid", "Coarsening (grid spacing)", [("truth", "1×\n2°\n(full)", "1×, 2° (full)")]
     + [(f"grid:{k}", f"{k}×\n{2 * k}°", f"{k}×, {2 * k}°") for k in (2, 4, 8)]),
]
CONDITIONS = ["truth", "coast"] + [c for _, _, settings in KNOBS for c, _, _ in settings if c != "truth"]


def require(check, detail):
    if not check:
        raise ValueError(detail)


def load():
    """Hours within 50 km per condition, an array of (period, launch)"""
    with FLIGHTS.open() as f:
        rows = {(r["date"], int(r["seed"])): r for r in csv.DictReader(f)}
    require(set(rows) == {(d, i) for d in PERIODS for i in range(N)}, "expected four periods of launches 0..31")
    return {c: np.array([[int(rows[d, i][c]) for i in range(N)] for d in PERIODS]) * HOURS / MOVES
            for c in CONDITIONS}


def check_settings(hours):
    """The raw logs behind flights.csv: every condition present in every period, one set of settings for all of
    them, and the same counts. July's log is in the repository; the other three are read from the cluster."""
    settings = {}
    for p, date in enumerate(PERIODS):
        if date == "2021-07-16":
            text = JULY_LOG.read_text()
        else:
            command = f"cat balloon-sim/results/fidelity-ladders-{date}/rows/*.jsonl"
            text = subprocess.check_output(["ssh", "-o", "BatchMode=yes", "unicorn", command], text=True)
        flights = {}
        for line in text.splitlines():
            r = json.loads(line)
            coast = r["controller"] == "coast"
            key = ("coast" if coast else r["copy"], r["seed"])
            if not (coast or r["arm"] == "base") or key[0] not in CONDITIONS:
                continue
            require(key not in flights and r["controller"] in ("coast", "mpc"), (date, key, "unexpected flight"))
            flights[key] = r
        require(set(flights) == {(c, i) for c in CONDITIONS for i in range(N)}, (date, "missing flights"))
        for (c, i), r in flights.items():
            require(round(r["covered_fraction"] * MOVES) * HOURS / MOVES == hours[c][p, i], (date, c, i, "count"))
        keys = set().union(*flights.values()) - PER_FLIGHT
        settings[date] = {k: {json.dumps(r.get(k)) for r in flights.values()} for k in keys}
        print(date, len(flights), "flights match flights.csv")
    first = settings[next(iter(PERIODS))]
    require(all(s == first and all(len(v) == 1 for v in s.values()) for s in settings.values()), "settings differ")
    print(len(first), "recorded settings, identical across conditions and periods")


def statistics(hours):
    """Per condition: pooled and per-period means and paired losses against truth, each with a 95% interval.
    Launches are resampled within each period; the periods themselves are fixed."""
    picks = np.random.default_rng(20261216).integers(0, N, size=(DRAWS, len(PERIODS), N))
    period = np.arange(len(PERIODS))[None, :, None]

    def summary(x):
        draws = x[period, picks].mean(2)  # (draws, periods)
        q = lambda v: tuple(float(z) for z in np.quantile(v, [0.025, 0.975]))
        return {"mean": float(x.mean()), "ci": q(draws.mean(1)), "by": [float(v) for v in x.mean(1)],
                "by_ci": [q(draws[:, p]) for p in range(len(PERIODS))]}

    out = {c: {"hours": summary(x), "loss": summary(hours["truth"] - x)} for c, x in hours.items()}
    for c in ("levels:1", "levels:2"):
        out[c]["over_coast"] = summary(hours[c] - hours["coast"])
    return out


def figure(stats):
    ink, muted, grid = "#0b0b0b", "#7a7973", "#e1e0d9"
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8,
                         "pdf.fonttype": 42})
    top = 4 * np.ceil(max(max(*s["hours"]["by"], s["hours"]["ci"][1]) for s in stats.values()) / 4)
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 3.1), sharey=True, gridspec_kw={"width_ratios": [7, 6, 4.4]})
    fig.subplots_adjust(left=0.075, right=0.995, top=0.91, bottom=0.31, wspace=0.08)
    for ax, (title, label, settings) in zip(axes, KNOBS):
        x = np.arange(len(settings))
        ax.axhline(stats["truth"]["hours"]["mean"], color=muted, lw=1.0, zorder=1, label="Full data, pooled")
        ax.axhline(stats["coast"]["hours"]["mean"], color=muted, lw=1.0, ls=(0, (4, 3)), zorder=1,
                   label="No control, pooled")
        for p, (name, colour, marker) in enumerate(PERIODS.values()):
            ax.plot(x, [stats[c]["hours"]["by"][p] for c, _, _ in settings], color=colour, lw=0.9, marker=marker,
                    ms=3.2, mew=0, zorder=2, label=f"{name} (32)")
        mean = np.array([stats[c]["hours"]["mean"] for c, _, _ in settings])
        ci = np.array([stats[c]["hours"]["ci"] for c, _, _ in settings])
        ax.errorbar(x, mean, yerr=[mean - ci[:, 0], ci[:, 1] - mean], color=ink, lw=2.0, elinewidth=1.1, capsize=2.5,
                    marker="o", ms=4.5, zorder=4, label="All four (128), 95% interval")
        ax.set_title(title, loc="left", fontsize=9, weight="bold", pad=6)
        ax.set_xlabel(label)
        ax.set_xticks(x, [tick for _, tick, _ in settings], fontsize=7)
        ax.set_xlim(-0.5, len(x) - 0.5)
        ax.set_ylim(0, top)
        ax.set_yticks(np.arange(0, top + 1, 4))
        ax.tick_params(length=0, pad=3)
        ax.grid(axis="y", color=grid, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Hours within 50 km (of 48)")
    handles = dict(zip(*axes[0].get_legend_handles_labels()[::-1]))
    order = ["All four (128), 95% interval", *[f"{name} (32)" for name, _, _ in PERIODS.values()], "Full data, pooled",
             "No control, pooled"]
    fig.legend([handles[k] for k in order], order, loc="lower center", ncol=4, frameon=False, fontsize=7.5,
               handlelength=2.0, columnspacing=1.6)
    fig.savefig(HERE / "knobs.pdf", metadata={"CreationDate": None})
    fig.savefig(HERE / "knobs.png", dpi=300)
    plt.close(fig)


def table(stats):
    s = stats
    names = [name for name, _, _ in PERIODS.values()]
    coarse = [c for c in CONDITIONS if c not in ("truth", "coast")]
    # The sentences below are written by hand; stop if the numbers no longer support their wording.
    clear = lambda c: {n for n, ci in zip(names, s[c]["loss"]["by_ci"]) if ci[0] > 0}
    everyone = set(names)
    require(all(s[c]["loss"]["ci"][0] > 0 for c in coarse), "pooled: every coarsening loses")
    require(all(clear(f"levels:{n}") == everyone for n in (9, 6, 3, 2, 1)), "levels: periods")
    require(clear("levels:10") == {"July", "September"}, "levels:10: periods")
    require(clear("frames:3") == {"September", "October"} and clear("frames:6") == everyone - {"October"}
            and all(clear(f"frames:{k}") == everyone for k in (12, 24, "frozen")), "time: periods")
    require(all(clear(f"grid:{k}") == everyone for k in (2, 4, 8)), "grid: periods")
    require(s["levels:2"]["over_coast"]["ci"][0] > 0, "two levels against coast")
    require(s["levels:1"]["over_coast"]["ci"][0] < 0 < s["levels:1"]["over_coast"]["ci"][1], "one level against coast")

    span = lambda ci: f"[{ci[0]:.1f}, {ci[1]:.1f}]"
    cell = lambda mean, ci: f"{mean:.1f} {span(ci)}"
    loss = lambda c: f"{s[c]['loss']['mean']:.1f} h {span(s[c]['loss']['ci'])}"
    by = lambda c: ", ".join(f"{n} {v:.1f}" for n, v in zip(names, s[c]["loss"]["by"]))
    lines = [
        "# Coarser wind data: hours within 50 km",
        "",
        "**Limitation.** Four 48 h periods in one year (flights start 00 UTC on 16 April, July, September and "
        f"October 2021), {N} launches each, {N * len(PERIODS)} in all, one controller (MPC, 12 h horizon, no onboard "
        "readings). The planner's wind is a coarsened copy of the true weather, so there is no forecast error. The "
        "intervals cover the spread between launches within these four periods, not what another period would give.",
        "",
        "![Hours within 50 km against each coarsening knob](knobs.png)",
        "",
        "*Caption.* Hours within 50 km of the launch point, out of 48, when the planner sees coarser wind data and "
        f"the balloon flies in the full data. ERA5 winds, four 48 h periods starting 00 UTC on 16 April, July, "
        f"September and October 2021, {N} launches between 10°S and 10°N in each. Black: mean over all "
        f"{N * len(PERIODS)} launches with 95% bootstrap intervals (launches resampled within each period). Thin "
        "coloured lines: the mean of each period. Full data is 18 height levels, hourly, on a 2° grid. Grey solid "
        "line: MPC with full data, pooled. Grey dashed line: no control, pooled. The bars include the large spread "
        "between launches, so judge a loss from the paired losses in the table, not from overlapping bars.",
        "",
        "## Where performance starts to fall",
        "",
        "Losses are paired by launch against full data, pooled over the four periods, with 95% intervals.",
        "",
        f"- **Height levels:** small loss at 10 levels ({loss('levels:10')}) and 9 ({loss('levels:9')}), large at 6 "
        f"({loss('levels:6')}) and 3 ({loss('levels:3')}). Every period shows a loss at 9 levels and below; at 10, "
        "the April and October intervals include zero. Two levels keep "
        f"{s['levels:2']['over_coast']['mean']:.1f} h more than no control; one level is no different from it.",
        f"- **Time spacing:** small loss from 3 h ({loss('frames:3')}) to 6 h ({loss('frames:6')}), "
        f"{loss('frames:12')} at 12 h, large at 24 h ({loss('frames:24')}) and frozen ({loss('frames:frozen')}). "
        f"Periods disagree on how early it matters: at 12 h the loss is {by('frames:12')} h.",
        f"- **Horizontal grid:** loss already at 2× ({loss('grid:2')}), growing at 4× ({loss('grid:4')}) and 8× "
        f"({loss('grid:8')}). All four periods agree.",
        "",
        "The intervals are not adjusted for making many comparisons.",
        "",
    ]
    conditions = [("Reference", "full data (truth)", "truth"), ("Reference", "no control (coast)", "coast")]
    conditions += [(title, label, c) for title, _, settings in KNOBS for c, _, label in settings if c != "truth"]
    head = ["| Knob | Setting | All four [95%] | " + " | ".join(names) + " |", "|---|---|" + "---:|" * 5]
    lines += ["## Hours within 50 km", "", *head]
    lines += [f"| {knob} | {label} | {cell(s[c]['hours']['mean'], s[c]['hours']['ci'])} | "
              + " | ".join(f"{v:.1f}" for v in s[c]["hours"]["by"]) + " |" for knob, label, c in conditions]
    lines += ["", "## Hours lost against full data, paired by launch [95%]", "", *head]
    lines += [f"| {knob} | {label} | "
              + " | ".join(cell(m, ci) for m, ci in [(s[c]["loss"]["mean"], s[c]["loss"]["ci"]),
                                                     *zip(s[c]["loss"]["by"], s[c]["loss"]["by_ci"])])
              + " |" for knob, label, c in conditions if c != "truth"]
    lines += [
        "",
        "## Same settings in every period",
        "",
        "All 16 conditions, including full data and no control, exist in all four periods with 32 launches each. The "
        "35 settings recorded with each flight are identical across them, and the counts match the raw flight logs "
        "(`knobs.py --check-settings`). Each period has its own full-data and no-control flights, and every loss is "
        "taken within a period. Launch sites are the same across periods except for 5 of the 32 seeds (13, 24, 26, "
        "30, 31). July was flown on 17 November and the other three later; the logs do not record the code "
        "version, but the flight code for these conditions did not change in between (git history and the cluster "
        "copy, checked by hand on 16 December).",
        "",
        "## Stored but not used here",
        "",
        "Listed only. None of these was analysed for this page.",
        "",
        "- **Same planner with onboard readings:** all three knobs in all four periods (`on/` conditions).",
        "- **Other planner settings, July only:** height levels at twice the climb limit; time spacing at 6 h and "
        "24 h planning horizons (`results/rows-fidelity-2026-11-17.jsonl`).",
        "- **Learned controller (QR-DQN), July 2021:** all three knobs applied to the *training* wind, tested in "
        "true wind, 5 training seeds × 32 launches (`learner.csv`). This is a different question from the one "
        "above.",
        "- **Learned controller, height levels only (2, 6, 18), other periods:** `paper/transfer/` (August to "
        "October 2021) and `paper/annual/` (2022, not opened).",
        "",
        "Reproduce from the repository root: `.venv/bin/python paper/fidelity/knobs.py`. Flight counts come from "
        "`paper/evidence/flights.csv`.",
    ]
    (HERE / "knobs.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-settings", action="store_true", help="check the raw logs (read-only SSH to unicorn)")
    arguments = parser.parse_args()
    flights = load()
    if arguments.check_settings:
        check_settings(flights)
    results = statistics(flights)
    figure(results)
    table(results)
