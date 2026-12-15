"""Recompute the pre-registered fidelity test and label every appendix condition.

Run from the repository root (NumPy and Matplotlib, no cluster):

    .venv/bin/python paper/fidelity/registered_test.py

Reads results/rows-fidelity-2026-11-17.jsonl, checks it against the table published in
docs/fidelity-results-2026-11-17.md, and writes registered_test.csv, registered_correlations.csv,
conditions.csv, registered_test.pdf and registered_test.png beside this file.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ROWS = ROOT / "results" / "rows-fidelity-2026-11-17.jsonl"
PUBLISHED = ROOT / "docs" / "fidelity-results-2026-11-17.md"

N = 32
DRAWS = 10_000

LEVELS = [f"levels:{n}" for n in (10, 9, 6, 3, 2, 1)]
FRAMES = [f"frames:{k}" for k in (3, 6, 12, 24, "frozen")]
GRID = [f"grid:{k}" for k in (2, 4, 8)]
SHAPES = [  # (copy, size, label)
    ("offset", 1.0, "Uniform offset"),
    ("offset_altitude", 1.0, "Offset by altitude"),
    ("random", 1.0, "Random"),
    ("random_altitude", 1.0, "Random by altitude"),
    ("persistence", 0.0, "Persistence"),
]
TWICE = [("offset", 2.0), ("offset_altitude", 2.0)]
SHAPE_KEYS = [(c, s) for c, s, _ in SHAPES]
LADDER_KEYS = [(c, 0.0) for c in LEVELS + FRAMES + GRID]
NOV5_LADDERS = [(c, 0.0) for c in LEVELS + FRAMES + GRID if c not in ("levels:10", "frames:3")]


# --- the registered test -----------------------------------------------------------------------------------------


def load():
    """Per copy of the base arm: per-launch TWR50, wind error and level-difference error, in seed order"""
    rows = [json.loads(line) for line in ROWS.read_text().splitlines() if line.strip()]
    coast, base = {}, defaultdict(dict)
    for r in rows:
        if r["controller"] == "coast":
            coast[r["seed"]] = r["covered_fraction"]
        elif r["arm"] == "base":
            if r["seed"] in base[(r["copy"], r["size"])]:
                raise ValueError("duplicate flight")
            base[(r["copy"], r["size"])][r["seed"]] = r

    def column(key, field):
        if sorted(base[key]) != list(range(N)):
            raise ValueError(f"missing launches for {key}")
        return np.array([base[key][i][field] for i in range(N)])

    truth = column(("truth", 0.0), "covered_fraction")
    coast = np.array([coast[i] for i in range(N)])
    keys = sorted(k for k in base if k[0] != "truth")
    if set(keys) != set(LADDER_KEYS + SHAPE_KEYS + TWICE):
        raise ValueError(f"unexpected base arm: {keys}")
    data = {k: {"twr": column(k, "covered_fraction"), "wind": column(k, "wind_error_ms"),
                "level": column(k, "level_difference_error_ms")} for k in keys}
    return truth, coast, keys, data


def lost(truth, copy, coast, picks):
    """Share of control lost (ratio of means over launches), once per row of `picks`"""
    t = truth[picks].mean(-1)
    return (t - copy[picks].mean(-1)) / (t - coast[picks].mean(-1))


def ordinal(x):
    """The ranking scripts/summarise_fidelity.py used: ties broken by order, so by float noise near zero"""
    return np.argsort(np.argsort(x)).astype(float)


def averaged(x):
    """Average ranks, errors rounded to 0.001 m/s so that float noise around zero counts as a tie"""
    x = np.round(x, 3)
    return np.array([(x < v).sum() + ((x == v).sum() - 1) / 2 for v in x])


def spearman(x, y, rank):
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def interval(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return tuple(float(v) for v in np.percentile(values, [2.5, 97.5]))


def check_against_published(keys, scores, wind, level):
    found = {}
    for line in PUBLISHED.read_text().splitlines():
        cell = [c.strip() for c in line.strip("|").split("|")]
        if len(cell) == 10 and cell[0] == "base":
            found[(cell[3], float(cell[4]))] = (cell[5].split()[0], cell[7], cell[8])
    for k, s, w, d in zip(keys, scores, wind, level):
        if found[k] != (f"{s:+.2f}", f"{w:.2f}", f"{d:.2f}"):
            raise ValueError(f"{k} does not match {PUBLISHED.name}: {found[k]} vs {s:+.2f} {w:.2f} {d:.2f}")


def correlations(keys, data, truth, coast, subset, picks, name, wind_varies=True):
    """Both rank correlations over one set of conditions, with an interval over launches and one over conditions"""
    idx = [keys.index(k) for k in subset]
    everyone = np.arange(N)[None]
    scores = np.array([lost(truth, data[k]["twr"], coast, everyone)[0] for k in subset])
    wind = np.array([data[k]["wind"].mean() for k in subset])
    level = np.array([data[k]["level"].mean() for k in subset])

    by_launch = np.stack([lost(truth, data[k]["twr"], coast, picks) for k in subset], 1)  # (draws, conditions)
    wind_l = np.stack([data[k]["wind"][picks].mean(1) for k in subset], 1)
    level_l = np.stack([data[k]["level"][picks].mean(1) for k in subset], 1)

    out = []
    for method, rank in (("as scored 17 Nov", ordinal), ("average ranks for ties", averaged)):
        rl_launch = [spearman(level_l[d], by_launch[d], rank) for d in range(DRAWS)]
        row = {"set": name, "n_conditions": len(idx), "ranks": method, "rho_level": spearman(level, scores, rank)}
        row["rho_level_launch_lo"], row["rho_level_launch_hi"] = interval(rl_launch)
        if wind_varies:
            rw_launch = [spearman(wind_l[d], by_launch[d], rank) for d in range(DRAWS)]
            row["rho_wind"] = spearman(wind, scores, rank)
            row["rho_wind_launch_lo"], row["rho_wind_launch_hi"] = interval(rw_launch)
            row["level_minus_wind"] = row["rho_level"] - row["rho_wind"]
            row["gap_launch_lo"], row["gap_launch_hi"] = interval(np.subtract(rl_launch, rw_launch))
            # as summarise_fidelity.py: resample the conditions themselves
            drawn = np.random.default_rng(0).integers(0, len(idx), (DRAWS, len(idx)))
            with np.errstate(invalid="ignore", divide="ignore"):
                gap = np.array([spearman(level[i], scores[i], rank) - spearman(wind[i], scores[i], rank) for i in drawn])
            row["gap_condition_mean"] = float(np.nanmean(gap))
            row["gap_condition_lo"], row["gap_condition_hi"] = interval(gap)
        out.append(row)
    return out


def write_csv(path, rows, header=None):
    header = header or list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, header, lineterminator="\n", restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def registered_test():
    truth, coast, keys, data = load()
    everyone = np.arange(N)[None]
    picks = np.random.default_rng(0).integers(0, N, (DRAWS, N))

    table = []
    for k in keys:
        low, high = interval(lost(truth, data[k]["twr"], coast, picks))
        table.append({"copy": k[0], "size": k[1], "in_five_shapes": int(k in SHAPE_KEYS),
                      "control_lost": float(lost(truth, data[k]["twr"], coast, everyone)[0]),
                      "lost_lo": low, "lost_hi": high, "twr50_pct": float(100 * data[k]["twr"].mean()),
                      "wind_error_ms": float(data[k]["wind"].mean()),
                      "level_difference_error_ms": float(data[k]["level"].mean()), "n_launches": N})
    check_against_published(keys, [r["control_lost"] for r in table], [r["wind_error_ms"] for r in table],
                            [r["level_difference_error_ms"] for r in table])
    write_csv(HERE / "registered_test.csv", table)

    no_twice = LADDER_KEYS + SHAPE_KEYS
    nov5 = NOV5_LADDERS + [k for k in SHAPE_KEYS if k[0] != "persistence"]
    corr = []
    corr += correlations(keys, data, truth, coast, keys, picks, "all base-arm conditions (registered test)")
    corr += correlations(keys, data, truth, coast, SHAPE_KEYS, picks, "five shapes at 1x", wind_varies=False)
    corr += correlations(keys, data, truth, coast, no_twice, picks, "without the two 2x offsets")
    corr += correlations(keys, data, truth, coast, nov5, picks, "only conditions in the 5 Nov text")
    corr += correlations(keys, data, truth, coast, LADDER_KEYS, picks, "ladders only")
    write_csv(HERE / "registered_correlations.csv", corr)

    print(f"truth TWR50 {100 * truth.mean():.2f}%, coast {100 * coast.mean():.2f}%")
    for r in table:
        if r["in_five_shapes"] or r["size"] == 2.0:
            print("  {copy:16s} size {size:g}  lost {control_lost:.3f} [{lost_lo:.3f}, {lost_hi:.3f}]  "
                  "wind {wind_error_ms:.2f}  level {level_difference_error_ms:.2f}".format(**r))
    for r in corr:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

    # paired contrasts over launches: does corrupting the level differences cost more at equal wind error?
    def contrast(name, a, b):
        at = lambda p: (np.mean([lost(truth, data[k]["twr"], coast, p) for k in a], 0)
                        - np.mean([lost(truth, data[k]["twr"], coast, p) for k in b], 0))
        low, high = interval(at(picks))
        print(f"  {name}: {at(everyone)[0]:+.3f} [{low:+.3f}, {high:+.3f}]")

    contrast("uniform offset - offset by altitude, 1x", [("offset", 1.0)], [("offset_altitude", 1.0)])
    contrast("uniform offset - offset by altitude, 2x", [("offset", 2.0)], [("offset_altitude", 2.0)])
    contrast("random - random by altitude, 1x", [("random", 1.0)], [("random_altitude", 1.0)])
    contrast("two level-preserving shapes - three level-changing shapes",
             [("offset", 1.0), ("random", 1.0)],
             [("offset_altitude", 1.0), ("random_altitude", 1.0), ("persistence", 0.0)])
    return table, corr


# --- figure -------------------------------------------------------------------------------------------------------


def figure(table, corr):
    ink, label, grid, other = "#191919", "#666666", "#e3e3e3", "#a8a8a8"
    colors = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7"]
    markers = ["o", "s", "^", "D", "v"]
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": label, "ytick.color": label, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.linewidth": 0.65,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.3), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.285, top=0.84, wspace=0.09)
    main = corr[0]
    panels = [("wind_error_ms", "a   Wind error", main["rho_wind"], "Wind error (m/s)"),
              ("level_difference_error_ms", "b   Level-difference error", main["rho_level"],
               "Error in level-to-level differences (m/s)")]
    by_key = {(r["copy"], r["size"]): r for r in table}
    for ax, (field, title, rho, xlabel) in zip(axes, panels):
        ax.grid(color=grid, lw=0.55)
        ax.set_axisbelow(True)
        for r in table:
            key = (r["copy"], r["size"])
            if key in LADDER_KEYS:
                ax.scatter(r[field], r["control_lost"], s=20, color=other, edgecolors="white", linewidths=0.5,
                           zorder=3, label="Coarsened copy (14)")
        # the five shapes share one wind error by design, so spread them sideways in panel a to keep them apart
        spread = (-0.36, -0.18, 0.0, 0.18, 0.36) if field == "wind_error_ms" else (-0.03, 0, 0.03, 0, 0)
        for (copy, size, name), color, marker, dx in zip(SHAPES, colors, markers, spread):
            r = by_key[(copy, size)]
            ax.errorbar(r[field] + dx, r["control_lost"],
                        yerr=[[r["control_lost"] - r["lost_lo"]], [r["lost_hi"] - r["control_lost"]]],
                        fmt=marker, ms=6, color=color, mec="white", mew=0.6, elinewidth=0.9, zorder=5, label=name)
        for (copy, size), color, marker in zip(TWICE, colors, markers):
            r = by_key[(copy, size)]
            ax.scatter(r[field], r["control_lost"], s=32, marker=marker, facecolors="white", edgecolors=color,
                       linewidths=1.2, zorder=4, label="Offsets at 2x (hollow)")
        ax.text(0, 1.11, title, transform=ax.transAxes, fontsize=9.5, weight="bold")
        ax.text(0, 1.03, f"Rank correlation over 21 conditions: {rho:+.2f}", transform=ax.transAxes, color=label)
        ax.set_xlabel(xlabel)
        ax.set_ylim(-0.02, 1.12)
        ax.tick_params(length=0, pad=3)
    axes[0].set_ylabel("Share of control lost")
    handles, names = axes[0].get_legend_handles_labels()
    unique = dict(zip(names, handles))
    fig.legend(unique.values(), unique.keys(), loc="lower center", ncol=4, frameon=False,
               handletextpad=0.3, columnspacing=1.2)
    fig.savefig(HERE / "registered_test.pdf", metadata={"CreationDate": None})
    fig.savefig(HERE / "registered_test.png", dpi=220)
    plt.close(fig)


# --- when was each appendix condition added? ----------------------------------------------------------------------

REGISTERED, BEFORE, AFTER = "registered", "added before results", "added after results"
DESIGN_DOC = "docs/fidelity-design-2026-11-06.md"


def copy_origin(name):
    """(status, commit, file) for a wind copy or forecast arm as the planner flew it, readings off"""
    if name in ["truth"] + [c for c, _ in NOV5_LADDERS]:
        return REGISTERED, "f91fa39", DESIGN_DOC + " (The five properties and their ladders)"
    if name == "coast":
        return BEFORE, "ffca2dd", DESIGN_DOC + " (change 1, 17 Nov)"
    if name == "levels:10":
        return BEFORE, "ea6891a", DESIGN_DOC + " (change 7, 17 Nov)"
    if name == "frames:3":  # 3 h was the truth on 5 Nov; an hourly truth made it a degraded rung
        return BEFORE, "d0b5748", "DESIGN.md (decision 54, hourly truth); flown from 4d12a07"
    if name.startswith("forecast_"):
        return AFTER, "cedd048", "balloon_sim/fidelity.py (READINGS)"
    if "@" in name:
        return AFTER, "55915dc", "balloon_sim/fidelity.py (ERROR_MODELS, ERROR_SIZES_MS)"
    raise ValueError(name)


# Read by hand from paper/main.tex. Line numbers are those of the sentence or caption.
USED = {
    ("planner", "truth"): "sentence: l.100 caption, l.103",
    ("planner", "forecast_blind"): "sentence: l.100 caption, l.103 (5.38 h gain)",
    ("planner", "forecast_measured"): "sentence: l.100 caption, l.103 (5.38 h gain)",
    ("planner", "coast"): "figure only: Fig. evidence/station.pdf b, named drift at l.75",
    **{("planner", f"levels:{n}"): "figure only: evidence/station.pdf a, caption l.100" for n in (10, 9, 6, 3, 2)},
    ("learner", "truth"): "sentence: l.83 (31.5%), l.95",
    ("learner", "levels:2"): "sentence: l.83 (16.7%), l.95",
    ("learner", "levels:6"): "sentence: l.83 (29.3%), l.95",
    **{("learner", f"levels:{n}"): "figure only: layers/layers.pdf b, caption l.48" for n in (10, 9, 3)},
}


def conditions():
    out = []
    for controller, source in (("planner", "planner.csv"), ("learner", "learner.csv")):
        with (HERE / source).open() as f:
            names = [r["condition"] for r in csv.DictReader(f)]
        for name in names:
            base = name.removeprefix("on/")
            if controller == "learner":
                copy_status = BEFORE if base == "persistence" else copy_origin(base)[0]
                status, commit, shown = AFTER, "268471e", "DESIGN.md (decision 58); QR-DQN itself from b50295b"
            else:
                copy_status = copy_origin(base)[0]
                status, commit, shown = copy_origin(base)
                if name.startswith("on/"):
                    status, commit, shown = AFTER, "268471e", "DESIGN.md (decision 58, readings on)"
            out.append({"controller": controller, "condition": name, "status": status, "commit": commit,
                        "shown_by": shown, "wind_copy_status": copy_status,
                        "main_tex": USED.get((controller, name), "none")})
    if len(out) != 109:
        raise ValueError(f"expected 109 conditions, found {len(out)}")
    if sum(r["main_tex"] != "none" for r in out) != len(USED):
        raise ValueError("a main.tex entry names a condition that does not exist")
    write_csv(HERE / "conditions.csv", out)
    for field in ("status", "wind_copy_status"):
        for status in (REGISTERED, BEFORE, AFTER):
            n = {c: sum(r[field] == status and r["controller"] == c for r in out) for c in ("planner", "learner")}
            print(f"{field:17s} {status:22s} {sum(n.values()):3d}  (planner {n['planner']}, learner {n['learner']})")
    print(f"used in main.tex {len(USED)}, unused {len(out) - len(USED)}")


if __name__ == "__main__":
    figure(*registered_test())
    conditions()
