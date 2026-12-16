"""Exploratory analysis: which measure of forecast error predicts the loss of control? Plus the condition labels.

Across forecast-degradation conditions for July station keeping, rank the conditions by the share of control
they lose and ask how that ranking relates to (a) the error in the wind and (b) the error in the differences
between adjacent levels. Run from the repository root (NumPy, Matplotlib and the repository's JAX):

    .venv/bin/python paper/fidelity/registered_test.py --record records/era5_tropics_jul2021_l18_1h.npz

The record is not in the repository. Its SHA-256 and where it lives are in README.md. The script

  1. checks the record's SHA-256;
  2. recomputes both error measures from the record for every condition and launch, and checks them against the
     values stored in the flight rows (max difference printed, written to recompute_check.csv);
  3. reads the flown scores from results/rows-fidelity-2026-11-17.jsonl (21 conditions, chosen before the results)
     and results/rows-errors-2026-11-18.jsonl (20 error models, chosen after), checks the first against
     docs/fidelity-results-2026-11-17.md;
  4. writes registered_test.csv, registered_correlations.csv, conditions.csv, registered_test.pdf and .png.

No flight is rerun. File names keep "registered" because the 17 November write-up and the paper's references use
them; the analysis is exploratory (see README.md). `--out DIR` writes the outputs elsewhere.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE
ROWS = ROOT / "results" / "rows-fidelity-2026-11-17.jsonl"
ROWS_ERRORS = ROOT / "results" / "rows-errors-2026-11-18.jsonl"
PUBLISHED = ROOT / "docs" / "fidelity-results-2026-11-17.md"

RECORD_SHA256 = "3fdd5acd7032ee0aeadc9dadf1592ea45dcc969bb7b909ce921d8be294f20a32"
TOLERANCE_MS = 1e-4  # stored and recomputed errors are float32 results of the same code; they agree to ~3e-7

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
ERROR_MODELS = ("simplex", "gp_ble", "gp_fitted", "persistence_scaled")
ERROR_SIZES = (0.5, 1.0, 2.0, 3.5, 5.0)  # m/s per component
ERROR_KEYS = [(m, s) for m in ERROR_MODELS for s in ERROR_SIZES]

NAMED, BEFORE_RESULTS, AFTER_RESULTS = "named 5 Nov", "added before results", "added after results"
NOV5_KEYS = NOV5_LADDERS + [k for k in SHAPE_KEYS if k[0] != "persistence"]
BEFORE_KEYS = [("levels:10", 0.0), ("frames:3", 0.0), ("persistence", 0.0)] + TWICE


def chosen(key):
    """When the condition was chosen, relative to the first results (17 November): see README.md"""
    if key in NOV5_KEYS:
        return NAMED
    if key in BEFORE_KEYS:
        return BEFORE_RESULTS
    if key in ERROR_KEYS:
        return AFTER_RESULTS
    raise ValueError(key)


def pre_chosen(key):
    return chosen(key) != AFTER_RESULTS


def label(key):
    """The appendix's name for a condition: error models are `model@size`, the rest `copy` (and `copy at 2x`)"""
    if key in ERROR_KEYS:
        return f"{key[0]}@{key[1]:g}"
    return key[0] if key[1] in (0.0, 1.0) else f"{key[0]} at {key[1]:g}x"


# --- the record -----------------------------------------------------------------------------------------------------


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def recompute_errors(record, keys, data):
    """Both error measures from the weather itself, per condition and launch, against the flight rows' values.

    The copy is built exactly as scripts/run_fidelity.py builds it: the seed's error key, sizes in multiples of a
    day-old forecast's error for the base arm and in m/s for the error models, readings off."""
    sys.path.insert(0, str(ROOT))
    from balloon_sim import degrade
    from balloon_sim.cells import keys as seed_keys
    from balloon_sim.config import BeliefConfig
    from balloon_sim.fidelity import LAUNCH_BAND
    from balloon_sim.wind import load_record

    truth, earlier = load_record(record), load_record(record, "forecast_")
    one_x = degrade.error_size(truth, earlier, LAUNCH_BAND)
    stored_one_x = {r["one_x_ms"] for r in rows_of(ROWS) + rows_of(ROWS_ERRORS)}
    if len(stored_one_x) != 1 or abs(one_x - stored_one_x.pop()) > 1e-5:
        raise ValueError(f"1x error {one_x} does not match the flight rows")
    print(f"1x a day-old forecast: {one_x:.4f} m/s per component, from the record", flush=True)

    check = []
    for key in keys:
        copy, size = key
        size_ms = size if key in ERROR_KEYS else size * one_x
        wind, level = np.zeros(N), np.zeros(N)
        for seed in range(N):
            made = degrade.copy(copy, truth, seed_keys(seed)[1], BeliefConfig(), size_ms, earlier, LAUNCH_BAND)
            e = degrade.errors(truth, made, LAUNCH_BAND)
            wind[seed], level[seed] = e["wind_error_ms"], e["level_difference_error_ms"]
        check.append({"condition": label(key), "arm": "errors" if key in ERROR_KEYS else "base", "n_launches": N,
                      "max_abs_diff_wind_ms": float(np.abs(wind - data[key]["wind"]).max()),
                      "max_abs_diff_level_ms": float(np.abs(level - data[key]["level"]).max())})
        print(f"  recomputed {label(key):24s} max |diff| wind {check[-1]['max_abs_diff_wind_ms']:.1e}  "
              f"level {check[-1]['max_abs_diff_level_ms']:.1e}", flush=True)
    worst = max(max(c["max_abs_diff_wind_ms"], c["max_abs_diff_level_ms"]) for c in check)
    print(f"largest difference between recomputed and stored errors, {len(check)} conditions x {N} launches: {worst:.2e} m/s")
    if worst > TOLERANCE_MS:
        raise ValueError(f"recomputed errors differ from the flight rows by {worst} m/s (> {TOLERANCE_MS})")
    write_csv(OUT / "recompute_check.csv", [{k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in c.items()} for c in check])
    return worst


# --- the analysis -------------------------------------------------------------------------------------------------


def rows_of(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load():
    """Per condition: per-launch TWR50, wind error and level-difference error, in seed order.

    Conditions chosen before results are the base arm of the 17 November sweep; those chosen after are the
    error-model arm of 18 November. Both fly MPC without readings in the 16 July 2021 weather, 32 paired launches,
    so one truth and one coast baseline serve both (checked)."""
    coast, base, truths = {}, defaultdict(dict), {}
    for arm, path in (("base", ROWS), ("errors", ROWS_ERRORS)):
        c, b = {}, defaultdict(dict)
        for r in rows_of(path):
            if r["controller"] == "coast":
                c[r["seed"]] = r["covered_fraction"]
            elif r["arm"] == arm:
                if r["seed"] in b[(r["copy"], r["size"])]:
                    raise ValueError("duplicate flight")
                b[(r["copy"], r["size"])][r["seed"]] = r
        truths[arm] = (c, b)

    def column(table, key, field):
        if sorted(table[key]) != list(range(N)):
            raise ValueError(f"missing launches for {key}")
        return np.array([table[key][i][field] for i in range(N)])

    (coast_b, base), (coast_e, errors) = truths["base"], truths["errors"]
    truth = column(base, ("truth", 0.0), "covered_fraction")
    if not (np.array_equal(truth, column(errors, ("truth", 0.0), "covered_fraction")) and coast_b == coast_e):
        raise ValueError("the two sweeps do not share a truth and a coast baseline")
    coast = np.array([coast_b[i] for i in range(N)])
    keys = sorted(k for k in base if k[0] != "truth")
    if set(keys) != set(LADDER_KEYS + SHAPE_KEYS + TWICE):
        raise ValueError(f"unexpected base arm: {keys}")
    if set(k for k in errors if k[0] != "truth") != set(ERROR_KEYS):
        raise ValueError("unexpected error-model arm")
    data = {}
    for table, ks in ((base, keys), (errors, ERROR_KEYS)):
        for k in ks:
            data[k] = {"twr": column(table, k, "covered_fraction"), "wind": column(table, k, "wind_error_ms"),
                       "level": column(table, k, "level_difference_error_ms")}
    return truth, coast, keys + ERROR_KEYS, data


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


def analysis(record):
    truth, coast, keys, data = load()
    everyone = np.arange(N)[None]
    picks = np.random.default_rng(0).integers(0, N, (DRAWS, N))

    if sha256(record) != RECORD_SHA256:
        raise ValueError(f"{record} is not the record the flights used (expected SHA-256 {RECORD_SHA256})")
    recompute_errors(record, keys, data)

    table = []
    for k in keys:
        low, high = interval(lost(truth, data[k]["twr"], coast, picks))
        table.append({"copy": k[0], "size": k[1], "in_five_shapes": int(k in SHAPE_KEYS),
                      "control_lost": float(lost(truth, data[k]["twr"], coast, everyone)[0]),
                      "lost_lo": low, "lost_hi": high, "twr50_pct": float(100 * data[k]["twr"].mean()),
                      "wind_error_ms": float(data[k]["wind"].mean()),
                      "level_difference_error_ms": float(data[k]["level"].mean()), "n_launches": N,
                      "chosen": chosen(k)})
    first = [r for r in table if pre_chosen((r["copy"], r["size"]))]  # the 21 base-arm rows, in the old order
    check_against_published([(r["copy"], r["size"]) for r in first], [r["control_lost"] for r in first],
                            [r["wind_error_ms"] for r in first], [r["level_difference_error_ms"] for r in first])
    write_csv(OUT / "registered_test.csv", table)

    base_keys = [k for k in keys if k not in ERROR_KEYS]
    no_twice = LADDER_KEYS + SHAPE_KEYS
    corr = []
    corr += correlations(keys, data, truth, coast, base_keys, picks, "chosen before results: all 21 conditions")
    corr += correlations(keys, data, truth, coast, SHAPE_KEYS, picks, "five shapes at 1x", wind_varies=False)
    corr += correlations(keys, data, truth, coast, no_twice, picks, "chosen before results, without the two 2x offsets")
    corr += correlations(keys, data, truth, coast, NOV5_KEYS, picks, "chosen before results: only those in the 5 Nov text")
    corr += correlations(keys, data, truth, coast, LADDER_KEYS, picks, "chosen before results: ladders only")
    corr += correlations(keys, data, truth, coast, ERROR_KEYS, picks, "chosen after results: 20 error models")
    corr += correlations(keys, data, truth, coast, keys, picks, "all 41 conditions")
    write_csv(OUT / "registered_correlations.csv", corr)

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
    """Control lost against each error measure, one point per condition; before-results solid, after-results open.
    Each panel states the rank correlation (ties averaged) with its 95% interval over launches, both sets."""
    ink, label_c, grid = "#191919", "#555555", "#e6e6e6"
    before_c, after_c = "#1f5fa8", "#c4560a"
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": label_c, "ytick.color": label_c, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.linewidth": 0.65,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.55), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.25, top=0.76, wspace=0.09)
    pick = {r["set"]: r for r in corr if r["ranks"] == "average ranks for ties"}
    sets = [("chosen before results: all 21 conditions", "Before results"),
            ("all 41 conditions", "All")]
    panels = [("wind_error_ms", "a   Wind error", "rho_wind", "Error in the wind (m/s)"),
              ("level_difference_error_ms", "b   Level-difference error", "rho_level",
               "Error in level-to-level differences (m/s)")]
    for ax, (field, title, rho, xlabel) in zip(axes, panels):
        ax.grid(color=grid, lw=0.55)
        ax.set_axisbelow(True)
        for r in table:
            if pre_chosen((r["copy"], r["size"])):
                ax.scatter(r[field], r["control_lost"], s=22, marker="o", color=before_c, edgecolors="white",
                           linewidths=0.5, zorder=4, label="Chosen before results (21)")
            else:
                ax.scatter(r[field], r["control_lost"], s=26, marker="D", facecolors="white", edgecolors=after_c,
                           linewidths=1.0, zorder=3, label="Chosen after results (20)")
        ax.text(0, 1.28, title, transform=ax.transAxes, fontsize=9.5, weight="bold")
        for i, (name, short) in enumerate(sets):
            c = pick[name]
            lo, hi = c[rho + "_launch_lo"], c[rho + "_launch_hi"]
            ax.text(0, 1.16 - 0.1 * i, f"{short}, n = {c['n_conditions']}:  ρ = {c[rho]:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                    transform=ax.transAxes, color=before_c if i == 0 else ink, fontsize=7.4)
        ax.set_xlabel(xlabel)
        ax.set_ylim(-0.04, 1.12)
        ax.tick_params(length=0, pad=3)
    axes[0].set_ylabel("Share of control lost")
    handles, names = axes[0].get_legend_handles_labels()
    unique = dict(zip(names, handles))
    fig.legend(unique.values(), unique.keys(), loc="lower center", ncol=2, frameon=False,
               handletextpad=0.3, columnspacing=1.6)
    fig.savefig(OUT / "registered_test.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / "registered_test.png", dpi=220)
    plt.close(fig)


# --- when was each appendix condition added? ----------------------------------------------------------------------

REGISTERED, BEFORE, AFTER = NAMED, BEFORE_RESULTS, AFTER_RESULTS  # "registered" in the 17 November write-up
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
    write_csv(OUT / "conditions.csv", out)
    for field in ("status", "wind_copy_status"):
        for status in (REGISTERED, BEFORE, AFTER):
            n = {c: sum(r[field] == status and r["controller"] == c for r in out) for c in ("planner", "learner")}
            print(f"{field:17s} {status:22s} {sum(n.values()):3d}  (planner {n['planner']}, learner {n['learner']})")
    print(f"used in main.tex {len(USED)}, unused {len(out) - len(USED)}")


def main():
    global OUT
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--record", required=True, type=Path, help="era5_tropics_jul2021_l18_1h.npz (SHA-256 in README.md)")
    ask.add_argument("--out", type=Path, default=HERE, help="where to write the CSVs and the figure (default: beside this file)")
    asked = ask.parse_args()
    OUT = asked.out.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    figure(*analysis(asked.record))
    conditions()


if __name__ == "__main__":
    main()
