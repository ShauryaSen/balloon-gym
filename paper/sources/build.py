"""The paper's evidence for "Do the winds transfer to 2022?": tables, figures, CSVs and README from the score rows.

    .venv/bin/python paper/sources/build.py                    # inputs in their default places below
    .venv/bin/python paper/sources/build.py --rows DIR --matched FILE --trained DIR --matched-trained FILE

--rows             transfer_eval.py rows, one <source>.jsonl per training source (default paper/sources/rows/).
                   Read and checked by v2/scripts/transfer_summary.py, whose numbers this script reproduces.
--matched          the matched-forecast BLE/ERA5 rows, scores/matched.jsonl (default paper/sources/matched/).
--trained          trained.json of the global runs: a folder searched recursively, or a JSONL of them (optional).
--matched-trained  the matched runs' scores/truncations.jsonl (optional; training box exits).

Sources without rows render as "pending" everywhere, so the first two sources can be published hours before the
rest. Nothing in the tables depends on which sources are present except the pending marks. Rows marked "fake"
(paper/sources/fake_rows.py) are refused for any output inside paper/.

Writes beside this file (or --out): table.tex (tab:transfer), supplement.tex, matched.tex, twr50/months/matched
.png and .pdf, metrics.csv, months.csv, seeds.csv and README.md.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER.parent / "v2"))
from scripts import transfer_summary as ts  # noqa: E402

SOURCES = ("limited", "gp", "original", "tuned", "archive")  # the paper's order
ARMS = ("ble_matched", "era5_matched")
LABEL = {"limited": "ERA5, limited", "gp": "Random field (GP)", "original": "cBottle, original",
         "tuned": "cBottle, tuned", "archive": "ERA5, archive", "coast": "Hold altitude",
         "ble_matched": "BLE", "era5_matched": "ERA5"}
REF = {"limited": "limited ERA5", "gp": "GP", "original": "original cBottle", "tuned": "tuned cBottle",
       "archive": "ERA5 archive"}
SHORT = {"limited": "ERA5\nlimited", "gp": "GP", "original": "cBottle\noriginal", "tuned": "cBottle\ntuned",
         "archive": "ERA5\narchive", "coast": "Hold\naltitude", "ble_matched": "BLE", "era5_matched": "ERA5"}
SEEDS, MONTHS, PER_MONTH = len(ts.SEEDS), ts.MONTHS, ts.PER_MONTH
HOURS = 48.0  # one flight; every test flight runs the full 48 h (the test is not boxed)
WINDOWS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
DRAWS, BOOT_SEED = 10_000, 0  # transfer_summary.py's defaults
DIFF_REFS = ("limited", "tuned")  # both differences are always computed; --reference picks the main table's

# dataviz default categorical slots 1-5 in this order (adjacent pairs pass the CVD and normal-vision checks);
# markers carry identity as well, and every source is labelled on the axis
COLOR = {"limited": "#257de0", "gp": "#f47230", "original": "#00b894", "tuned": "#f2a600", "archive": "#ee7fac",
         "coast": "#8a8984", "ble_matched": "#257de0", "era5_matched": "#f47230"}
MARKER = {"limited": "o", "gp": "s", "original": "D", "tuned": "^", "archive": "v", "coast": "X",
          "ble_matched": "o", "era5_matched": "s"}
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"


def _need(ok, message):
    if not ok:
        raise ValueError(message)


# --- inputs -------------------------------------------------------------------------------------------------------


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _is_fake(paths) -> bool:
    return any(r.get("fake") for p in paths for r in _jsonl(p))


def load_global(folder: Path | None):
    """({source: TWR50 (seeds, launches)}, coast TWR50 per launch or None, any fake rows)"""
    files = sorted(Path(folder).glob("*.jsonl")) if folder and Path(folder).is_dir() else []
    if not files:
        return {}, None, False
    scores, coast = ts.read_rows(Path(folder))  # transfer_summary's checks, unchanged
    return scores, coast, _is_fake(files)


def load_matched(path: Path | None):
    """({arm: TWR50 (seeds, launches)}, coast, fake) from one transfer_eval.py file, with transfer_summary's checks"""
    if not path or not Path(path).is_file():
        return {}, None, False
    rows = _jsonl(path)
    policies = [f"{a}-s{k}" for a in ARMS for k in ts.SEEDS] + ["coast"]
    names = {r["policy"] for r in rows}
    _need(names == set(policies), f"{Path(path).name}: want policies {policies}, got {sorted(names)}")
    by = {}
    for r in rows:
        key = r["policy"], r["launch_seed"]
        _need(key not in by, f"{Path(path).name}: duplicate row {key}")
        _need(abs(r["sigma_ms"] - ts.SIGMA_MS) < 1e-9, f"{Path(path).name}: sigma_ms is {r['sigma_ms']}")
        _need(0 <= r["ticks"] <= r["n_moves"] and abs(r["twr50"] - r["ticks"] / r["n_moves"]) < 1e-9,
              f"{Path(path).name}: twr50 does not match ticks at {key}")
        by[key] = r
    _need(set(by) == {(p, s) for p in policies for s in range(ts.PANEL)}, f"{Path(path).name}: rows missing or extra")
    for s in range(ts.PANEL):
        first = {k: by[policies[0], s][k] for k in ts.LAUNCH}
        _need((first["year"], first["month"], first["launch"]) == (2022, s // PER_MONTH + 1, s % PER_MONTH),
              f"{Path(path).name}: launch_seed {s} is filed under the wrong month or launch")
        _need(all({k: by[p, s][k] for k in ts.LAUNCH} == first for p in policies),
              f"{Path(path).name}: policies flew different launches at launch_seed {s}")
    for p in policies[:-1]:
        _need(len({by[p, s]["params"] for s in range(ts.PANEL)}) == 1, f"{Path(path).name}: {p} has several params")
    scores = {a: np.array([[by[f"{a}-s{k}", s]["twr50"] for s in range(ts.PANEL)] for k in ts.SEEDS]) for a in ARMS}
    coast = np.array([by["coast", s]["twr50"] for s in range(ts.PANEL)])
    return scores, coast, any(r.get("fake") for r in rows)


def load_trained(path: Path | None) -> tuple[dict, bool]:
    """({source: [trained.json of each seed]}, fake) from a folder (searched for trained.json) or a JSONL file"""
    if not path or not Path(path).exists():
        return {}, False
    path = Path(path)
    items = ([json.loads(p.read_text()) for p in sorted(path.rglob("trained.json"))] if path.is_dir() else _jsonl(path))
    out = {}
    for x in items:
        out.setdefault(x["source"], []).append(x)
    for source, xs in out.items():
        _need(len({x["seed"] for x in xs}) == len(xs), f"trained summaries: {source} has a seed twice")
    return out, any(x.get("fake") for x in items)


# --- statistics -----------------------------------------------------------------------------------------------------


def _ci(values) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def window_draws(draws: int, seed: int):
    """Seed weights (draws, seeds) and launch weights within each window (draws, windows, launches)"""
    rng = np.random.default_rng(seed)
    seeds = rng.multinomial(SEEDS, np.full(SEEDS, 1 / SEEDS), size=draws) / SEEDS
    launches = np.stack([rng.multinomial(PER_MONTH, np.full(PER_MONTH, 1 / PER_MONTH), size=draws)
                         for _ in range(MONTHS)], axis=1) / PER_MONTH
    return seeds, launches


def months_resampled(scores: dict, coast: np.ndarray, draws: int, seed: int) -> dict:
    """Sensitivity check: also resample the twelve windows (launches follow their window). {name: mean per draw}"""
    rng = np.random.default_rng(seed + 1)
    months = rng.multinomial(MONTHS, np.full(MONTHS, 1 / MONTHS), size=draws)
    launches = np.concatenate([rng.multinomial(PER_MONTH * months[:, m], np.full(PER_MONTH, 1 / PER_MONTH))
                               for m in range(MONTHS)], axis=1) / ts.PANEL
    seeds = rng.multinomial(SEEDS, np.full(SEEDS, 1 / SEEDS), size=draws) / SEEDS
    out = {s: ((seeds @ v) * launches).sum(1) for s, v in scores.items()}
    out["coast"] = launches @ coast
    return out


def summarise(scores: dict, coast: np.ndarray, trained: dict, refs, draws=DRAWS, seed=BOOT_SEED) -> dict:
    """Every number the tables, figures and CSVs show, per policy name (sources and coast)"""
    boot = ts.bootstrap(scores, coast, draws, seed)  # transfer_summary's draws exactly
    wide = months_resampled(scores, coast, draws, seed)
    seed_w, launch_w = window_draws(draws, seed + 2)
    out = {}
    for name in (*scores, "coast"):
        v = coast[None] if name == "coast" else scores[name]  # (seeds, launches)
        by_month = v.reshape(len(v), MONTHS, PER_MONTH)
        if name == "coast":
            month_boot = np.einsum("dml,ml->dm", launch_w, by_month[0])
        else:
            month_boot = np.einsum("ds,sml,dml->dm", seed_w, by_month, launch_w)
        x = {"twr50": float(v.mean()), "ci": _ci(boot[name]), "ci_windows": _ci(wide[name]),
             "seeds": v.mean(1).tolist(), "median_hours": float(np.median(v.mean(0)) * HOURS),
             "never": float((v == 0).mean()), "month": by_month.mean((0, 2)).tolist(),
             "month_ci": [_ci(month_boot[:, m]) for m in range(MONTHS)], "month_boot": month_boot, "diff": {}}
        for ref in refs:
            if ref in scores and name != ref:
                r = scores[ref]
                rb = np.einsum("ds,sml,dml->dm", seed_w, r.reshape(SEEDS, MONTHS, PER_MONTH), launch_w)
                x["diff"][ref] = {
                    "value": float(v.mean() - r.mean()), "ci": _ci(boot[name] - boot[ref]),
                    "ci_windows": _ci(wide[name] - wide[ref]),
                    "month": (by_month.mean((0, 2)) - r.reshape(SEEDS, MONTHS, PER_MONTH).mean((0, 2))).tolist(),
                    "month_ci": [_ci(month_boot[:, m] - rb[:, m]) for m in range(MONTHS)],
                    "seeds_better": int(np.sum(v.mean(1) > r.mean(1))) if name != "coast" else None}
        t = trained.get(name, [])
        if t:
            x["trained"] = {"runs": len(t), "valid_twr50": float(np.mean([y["best_twr50"] for y in t])),
                            "best_step_median": float(np.median([y["best_step"] for y in t])),
                            "transitions": int(np.mean([y["transitions"] for y in t]))}
            if all("box_exits" in y for y in t):
                x["trained"]["box_exits"] = int(sum(y["box_exits"] for y in t))
                x["trained"]["episode_ends"] = int(sum(y["episode_ends"] for y in t))
        out[name] = x
    return out


def cross_check(scores: dict, coast: np.ndarray, stats: dict, draws: int, seed: int) -> None:
    """The numbers must equal transfer_summary.py's own table (its reference is tuned)"""
    for line in ts.table(scores, coast, draws=draws, seed=seed):
        if line["status"] != "present":
            continue
        x, name = stats[line["source"]], line["source"]
        _need(np.isclose(line["twr50"], x["twr50"]) and np.allclose([line["ci_low"], line["ci_high"]], x["ci"]),
              f"{name}: TWR50 or interval differs from transfer_summary.py")
        if "diff_vs_tuned" in line:
            d = x["diff"]["tuned"]
            _need(np.isclose(line["diff_vs_tuned"], d["value"]) and np.allclose([line["diff_low"], line["diff_high"]], d["ci"]),
                  f"{name}: difference vs tuned differs from transfer_summary.py")


# --- formatting -------------------------------------------------------------------------------------------------------


def pct(v: float) -> str:
    return f"{100 * v:.1f}"


def with_ci(v: float, ci, scale=100.0, digits=1, sign=False) -> str:
    f = f"{{:{'+' if sign else ''}.{digits}f}}"
    return f"{f.format(scale * v)} [{f.format(scale * ci[0])}, {f.format(scale * ci[1])}]"


def tex_ci(v: float, ci, scale=100.0, digits=1, sign=False) -> str:
    f = f"{{:{'+' if sign else ''}.{digits}f}}"
    return rf"${f.format(scale * v)}\;[{f.format(scale * ci[0])}, {f.format(scale * ci[1])}]$"


def fake_note(fake: bool) -> str:
    return r"\textbf{FAKE DATA, TEST ONLY.} " if fake else ""


def table_tex(stats: dict, reference: str, fake: bool) -> str:
    pending = [s for s in SOURCES if s not in stats]
    ref = REF[reference]
    caption = (fake_note(fake) + "Training-source comparison on the same 2022 launches: 384 ERA5 launches, 32 in "
               "each of twelve 10-day windows, five training runs per source. TWR50 is the share of the 48-hour "
               "flight within 50~km of the station. Intervals are 95\\% percentile bootstraps that resample training "
               "runs and, within each window, launches, with the same draws for every source; differences are "
               "paired, in percentage points.")
    if pending:
        caption += " Pending: " + "; ".join(LABEL[s] for s in pending) + "."
    lines = [r"\begin{table}[htbp]", r"\centering\small", rf"\caption{{{caption}}}", r"\label{tab:transfer}",
             r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
             rf"Training winds & TWR50 (\%) [95\% interval] & Difference vs.\ {ref} \\", r"\midrule"]
    for s in SOURCES:
        if s not in stats:
            cells = ["pending", "pending"]
        else:
            x = stats[s]
            diff = ("Reference" if s == reference else tex_ci(x["diff"][reference]["value"], x["diff"][reference]["ci"],
                                                              sign=True) if reference in x["diff"] else "---")
            cells = [tex_ci(x["twr50"], x["ci"]), diff]
        lines.append(" & ".join([LABEL[s], *cells]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def _trained_cell(x: dict, key: str) -> str:
    t = x.get("trained")
    if not t:
        return "---"
    if key == "valid":
        return pct(t["valid_twr50"])
    return f"{100 * t['box_exits'] / t['episode_ends']:.1f}" if "box_exits" in t else "---"


def supplement_tex(stats: dict, fake: bool) -> str:
    names = [*SOURCES, "coast"]
    pending = [s for s in SOURCES if s not in stats]
    note = (" Pending: " + "; ".join(LABEL[s] for s in pending) + ".") if pending else ""
    out = [r"\begin{table}[htbp]", r"\centering\footnotesize",
           r"\caption{" + fake_note(fake) + "Every station-keeping metric the 2022 score rows carry. Hours count "
           "time within 50~km of the station per 48-hour flight; every test flight lasts the full 48 hours, so the "
           "rows have no early exits. Never: share of launch--run pairs with no time within 50~km. Runs: lowest "
           "and highest of the five training-run means. Validation: mean over runs of the 2021 validation TWR50 at "
           "the saved checkpoint. Hold altitude never changes height and has no training runs." + note + "}",
           r"\label{tab:transfer-all}", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
           r"Training winds & TWR50 (\%) & Hours within 50 km & Never (\%) & Runs (\%) & Validation (\%) \\",
           r"\midrule"]
    for s in names:
        if s not in stats:
            out.append(LABEL[s] + r" & \multicolumn{5}{c}{pending} \\")
            continue
        x = stats[s]
        runs = "---" if s == "coast" else f"{pct(min(x['seeds']))}--{pct(max(x['seeds']))}"
        out.append(" & ".join([LABEL[s], tex_ci(x["twr50"], x["ci"]), tex_ci(x["twr50"], x["ci"], scale=HOURS, digits=2),
                               pct(x["never"]), runs, _trained_cell(x, "valid")]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    out += [r"\begin{table}[htbp]", r"\centering\footnotesize",
            r"\caption{" + fake_note(fake) + "Paired differences in TWR50 (percentage points) against both candidate "
            "references, with 95\\% intervals. Main: the fixed method (training runs and launches within window "
            "resampled). Windows: also resampling the twelve windows, a sensitivity check. Runs ahead: training "
            "seeds $k$ whose mean beats the reference's seed $k$, of five." + note + "}",
            r"\label{tab:transfer-diff}", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lcccccc@{}}",
            r"\toprule",
            r" & \multicolumn{3}{c}{vs.\ limited ERA5} & \multicolumn{3}{c}{vs.\ tuned cBottle} \\",
            r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
            r"Training winds & Main & Windows & Runs ahead & Main & Windows & Runs ahead \\", r"\midrule"]
    for s in names:
        if s not in stats:
            out.append(LABEL[s] + r" & \multicolumn{6}{c}{pending} \\")
            continue
        cells = [LABEL[s]]
        for ref in DIFF_REFS:
            d = stats[s]["diff"].get(ref)
            if s == ref:
                cells += [r"\multicolumn{3}{c}{Reference}"]
            elif d is None:
                cells += ["pending", "pending", "pending"]
            else:
                cells += [tex_ci(d["value"], d["ci"], sign=True), tex_ci(d["value"], d["ci_windows"], sign=True),
                          "---" if d["seeds_better"] is None else str(d["seeds_better"])]
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    out += [r"\begin{table}[htbp]", r"\centering\footnotesize",
            r"\caption{" + fake_note(fake) + "TWR50 (\\%) in each 2022 window (ten days from the 16th of the month), "
            "32 launches and five training runs each." + note + "}", r"\label{tab:transfer-months}",
            r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{@{}l" + "r" * MONTHS + "@{}}", r"\toprule",
            "Training winds & " + " & ".join(WINDOWS) + r" \\", r"\midrule"]
    for s in names:
        if s not in stats:
            out.append(LABEL[s] + rf" & \multicolumn{{{MONTHS}}}{{c}}{{pending}} \\")
            continue
        out.append(" & ".join([LABEL[s], *(pct(v) for v in stats[s]["month"])]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out) + "\n"


def matched_tex(stats: dict, fake: bool) -> str:
    caption = (fake_note(fake) + "Matched forecast error: the same local-patch learner trained on 324 BLE or 324 ERA5 "
               "patches with one shared forecast error, scored on the same 384 ERA5 2022 launches. Intervals and the "
               "paired difference as in Table~\\ref{tab:transfer}. Box exits: share of training episodes ended at "
               "the patch edge, summed over the five runs.")
    out = [r"\begin{table}[htbp]", r"\centering\footnotesize", rf"\caption{{{caption}}}", r"\label{tab:matched}",
           r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
           r"Training winds & TWR50 (\%) & Hours within 50 km & Validation (\%) & Box exits (\%) \\", r"\midrule"]
    if not stats:
        out.append(r"\multicolumn{5}{c}{pending} \\")
    else:
        for a in (*ARMS, "coast"):
            x = stats[a]
            out.append(" & ".join([LABEL[a], tex_ci(x["twr50"], x["ci"]), tex_ci(x["twr50"], x["ci"], scale=HOURS, digits=2),
                                   _trained_cell(x, "valid"), _trained_cell(x, "exits")]) + r" \\")
        d = stats["ble_matched"]["diff"]["era5_matched"]
        out += [r"\midrule", r"BLE minus ERA5 & " + tex_ci(d["value"], d["ci"], sign=True) + " & "
                + tex_ci(d["value"], d["ci"], scale=HOURS, digits=2, sign=True)
                + rf" & \multicolumn{{2}}{{c}}{{BLE ahead in {d['seeds_better']} of 5 runs}} \\"]
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out) + "\n"


# --- CSVs -------------------------------------------------------------------------------------------------------------


def write_csvs(out: Path, groups: dict) -> None:
    """metrics.csv (one line per experiment and policy), months.csv, seeds.csv"""
    refs_all = ("limited", "tuned", "era5_matched")
    head = ["experiment", "policy", "status", "twr50", "ci_low", "ci_high", "ci_windows_low", "ci_windows_high",
            "hours", "median_hours", "never", *(f"s{k}" for k in ts.SEEDS)]
    for ref in refs_all:
        head += [f"diff_vs_{ref}", f"diff_vs_{ref}_low", f"diff_vs_{ref}_high", f"diff_vs_{ref}_windows_low",
                 f"diff_vs_{ref}_windows_high", f"seeds_ahead_of_{ref}"]
    head += ["valid_twr50", "best_step_median", "transitions", "train_box_exits", "train_episode_ends"]
    lines, months, seeds = [], [], []
    for experiment, (names, stats) in groups.items():
        for n in names:
            if n not in stats:
                lines.append({"experiment": experiment, "policy": n, "status": "pending"})
                continue
            x = stats[n]
            line = {"experiment": experiment, "policy": n, "status": "present", "twr50": x["twr50"],
                    "ci_low": x["ci"][0], "ci_high": x["ci"][1], "ci_windows_low": x["ci_windows"][0],
                    "ci_windows_high": x["ci_windows"][1], "hours": x["twr50"] * HOURS,
                    "median_hours": x["median_hours"], "never": x["never"]}
            if n != "coast":
                line.update({f"s{k}": v for k, v in zip(ts.SEEDS, x["seeds"])})
                seeds += [{"experiment": experiment, "policy": n, "seed": k, "twr50": v} for k, v in zip(ts.SEEDS, x["seeds"])]
            for ref, d in x["diff"].items():
                line.update({f"diff_vs_{ref}": d["value"], f"diff_vs_{ref}_low": d["ci"][0],
                             f"diff_vs_{ref}_high": d["ci"][1], f"diff_vs_{ref}_windows_low": d["ci_windows"][0],
                             f"diff_vs_{ref}_windows_high": d["ci_windows"][1], f"seeds_ahead_of_{ref}": d["seeds_better"]})
            t = x.get("trained", {})
            line.update({"valid_twr50": t.get("valid_twr50"), "best_step_median": t.get("best_step_median"),
                         "transitions": t.get("transitions"), "train_box_exits": t.get("box_exits"),
                         "train_episode_ends": t.get("episode_ends")})
            lines.append(line)
            for m in range(MONTHS):
                row = {"experiment": experiment, "policy": n, "window": f"2022-{m + 1:02d}-16", "twr50": x["month"][m],
                       "ci_low": x["month_ci"][m][0], "ci_high": x["month_ci"][m][1]}
                for ref, d in x["diff"].items():
                    row.update({f"diff_vs_{ref}": d["month"][m], f"diff_vs_{ref}_low": d["month_ci"][m][0],
                                f"diff_vs_{ref}_high": d["month_ci"][m][1]})
                months.append(row)
    month_head = ["experiment", "policy", "window", "twr50", "ci_low", "ci_high"]
    for ref in refs_all:
        month_head += [f"diff_vs_{ref}", f"diff_vs_{ref}_low", f"diff_vs_{ref}_high"]
    for name, rows, columns in (("metrics.csv", lines, head), ("months.csv", months, month_head),
                                ("seeds.csv", seeds, ["experiment", "policy", "seed", "twr50"])):
        with (out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, columns)
            w.writeheader()
            w.writerows(rows)


# --- figures ----------------------------------------------------------------------------------------------------------


def _style():
    mpl.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none"})


def _save(fig, out: Path, name: str, fake: bool):
    if fake:
        fig.text(0.5, 0.5, "FAKE DATA - TEST ONLY", ha="center", va="center", fontsize=28, color="#dc3c3d",
                 alpha=0.35, rotation=20)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight", metadata=None if ext == "png" else {"CreationDate": None})
    plt.close(fig)


def _pending(ax, x, y):
    ax.text(x, y, "pending", ha="center", va="center", rotation=90, color=MUTED, fontsize=7, style="italic")


def _dots_panel(ax, names, stats, label_y="TWR50 (%)"):
    rng = np.random.default_rng(0)
    present = [stats[n]["twr50"] for n in names if n in stats]
    mid = 100 * float(np.mean(present)) if present else 50
    for i, n in enumerate(names):
        if n not in stats:
            _pending(ax, i, mid)
            continue
        x = stats[n]
        if n != "coast":
            ax.scatter(i + rng.uniform(-0.12, 0.12, SEEDS), 100 * np.array(x["seeds"]), s=14, color=COLOR[n], alpha=0.55,
                       marker=MARKER[n], linewidths=0, zorder=2)
        ax.plot([i + 0.22] * 2, [100 * x["ci"][0], 100 * x["ci"][1]], color=INK, lw=1.2, zorder=3)
        ax.scatter([i + 0.22], [100 * x["twr50"]], s=34, color=COLOR[n], marker=MARKER[n], edgecolor="white",
                   linewidth=0.7, zorder=4)
    ax.set_xticks(range(len(names)), [SHORT[n] for n in names])
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylabel(label_y)


def _diff_panel(ax, names, stats, ref):
    ax.axhline(0, color=MUTED, lw=0.8)
    for i, n in enumerate(names):
        if n not in stats or (n != ref and ref not in stats):
            _pending(ax, i, 0)
            continue
        if n == ref:
            ax.text(i, 0, "reference", ha="center", va="bottom", color=MUTED, fontsize=7)
            continue
        d = stats[n]["diff"][ref]
        ax.plot([i, i], [100 * d["ci"][0], 100 * d["ci"][1]], color=INK, lw=1.2)
        ax.scatter([i], [100 * d["value"]], s=34, color=COLOR[n], marker=MARKER[n], edgecolor="white", linewidth=0.7, zorder=3)
    ax.set_xticks(range(len(names)), [SHORT[n] for n in names])
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylabel(f"Difference vs. {REF[ref]} (pp)")


def figure_twr50(out: Path, stats: dict, reference: str, fake: bool):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [6, 5]})
    _dots_panel(a, [*SOURCES, "coast"], stats)
    a.set_title("(a) Time within 50 km, 2022", loc="left", fontsize=8, color=INK)
    _diff_panel(b, list(SOURCES), stats, reference)
    b.set_title("(b) Paired difference", loc="left", fontsize=8, color=INK)
    fig.tight_layout()
    _save(fig, out, "twr50", fake)


def figure_months(out: Path, stats: dict, reference: str, fake: bool):
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True)
    x = np.arange(MONTHS)
    for n in (*SOURCES, "coast"):
        if n not in stats:
            continue
        a.plot(x, 100 * np.array(stats[n]["month"]), color=COLOR[n], marker=MARKER[n], ms=4, lw=1.5 if n != "coast" else 1.2,
               ls="--" if n == "coast" else "-", label=LABEL[n])
    pending = [LABEL[s] for s in SOURCES if s not in stats]
    fig.legend(*a.get_legend_handles_labels(), ncol=6, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               handlelength=2.2, columnspacing=1.2)
    a.set_ylabel("TWR50 (%)")
    a.set_title("(a) Each 2022 window" + (f"; pending: {'; '.join(pending)}" if pending else ""), loc="left",
                fontsize=8, color=INK)
    b.axhline(0, color=MUTED, lw=0.8)
    others = [n for n in SOURCES if n != reference and n in stats and reference in stats]
    for j, n in enumerate(others):
        off = (j - (len(others) - 1) / 2) * 0.15
        d = stats[n]["diff"][reference]
        lo, hi = (100 * np.array([c[k] for c in d["month_ci"]]) for k in (0, 1))
        b.vlines(x + off, lo, hi, color=COLOR[n], lw=1)
        b.scatter(x + off, 100 * np.array(d["month"]), color=COLOR[n], marker=MARKER[n], s=14, zorder=3)
    if reference not in stats:
        b.text(MONTHS / 2 - 0.5, 0, f"{REF[reference]} pending", ha="center", va="bottom", color=MUTED, style="italic")
    b.set_ylabel(f"vs. {REF[reference]} (pp)")
    b.set_title("(b) Paired difference in each window, 95% interval", loc="left", fontsize=8, color=INK)
    b.set_xticks(x, WINDOWS)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out, "months", fake)


def figure_matched(out: Path, stats: dict, fake: bool):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [3, 7]})
    _dots_panel(a, [*ARMS, "coast"], stats)
    a.set_title("(a) Matched forecast error", loc="left", fontsize=8, color=INK)
    d = stats["ble_matched"]["diff"]["era5_matched"]
    b.axhline(0, color=MUTED, lw=0.8)
    x = np.arange(MONTHS)
    lo, hi = (100 * np.array([c[k] for c in d["month_ci"]]) for k in (0, 1))
    b.vlines(x, lo, hi, color=INK, lw=1)
    b.scatter(x, 100 * np.array(d["month"]), color=COLOR["ble_matched"], s=16, zorder=3)
    b.plot([MONTHS + 0.5] * 2, [100 * d["ci"][0], 100 * d["ci"][1]], color=INK, lw=1.6)
    b.scatter([MONTHS + 0.5], [100 * d["value"]], color=COLOR["ble_matched"], s=34, edgecolor="white", linewidth=1.5, zorder=3)
    b.set_xticks([*x, MONTHS + 0.5], [*WINDOWS, "All"])
    b.set_ylabel("BLE minus ERA5 (pp)")
    b.set_title("(b) Paired difference by 2022 window, 95% interval", loc="left", fontsize=8, color=INK)
    fig.tight_layout()
    _save(fig, out, "matched", fake)


# --- README -----------------------------------------------------------------------------------------------------------


def readme(stats: dict, matched: dict, reference: str, fake: bool, inputs: dict, has_trained: bool,
           coast_same: bool | None = None) -> str:
    present = [s for s in SOURCES if s in stats]
    pending = [s for s in SOURCES if s not in stats]
    t = ["# Training sources: 2022 transfer evidence", "",
         "Generated by `build.py`; edit that, not this file.", ""]
    if fake:
        t += ["> **FAKE DATA, TEST ONLY.** These numbers come from `fake_rows.py` and describe no experiment.", ""]
    t += ["## Status", "",
          f"- Global sources: {len(present)} of {len(SOURCES)} scored"
          + (f"; **pending: {'; '.join(LABEL[s] for s in pending)}**." if pending else ", complete."),
          f"- Matched BLE vs ERA5: {'scored' if matched else '**pending**'}.",
          f"- Training summaries (2021 validation, box exits): {'read' if has_trained else 'not given'}.",
          f"- Main-table reference: {LABEL[reference]}.", ""]
    t += ["## Reproduce", "", "From the repository root, with the project's Python (NumPy, Matplotlib):", "", "```bash",
          ".venv/bin/python paper/sources/build.py \\",
          f"    --rows {inputs['rows']} --matched {inputs['matched']} \\",
          f"    --trained {inputs['trained']} --matched-trained {inputs['matched_trained']} --reference {reference}",
          "```", "",
          "Rows are `v2/scripts/transfer_eval.py` output, one `<source>.jsonl` per source (`scores/v1/` on Unicorn) and "
          "`scores/matched.jsonl` of the matched run. `v2/scripts/transfer_summary.py` reads and checks the global "
          "rows; this build asserts that its TWR50, intervals and differences against tuned equal that script's "
          "`table.csv` for the same draws. Missing sources render as pending. Tests: "
          "`.venv/bin/python -m pytest paper/sources/test_build.py`.", "",
          "Include with `\\input{sources/table.tex}` (label `tab:transfer`), `\\input{sources/supplement.tex}` "
          "(`tab:transfer-all`, `tab:transfer-diff`, `tab:transfer-months`) and `\\input{sources/matched.tex}` "
          "(`tab:matched`). Figures: `twr50`, `months`, `matched` as `.pdf` for print and `.png` for slides.", ""]
    if present:
        t += ["## Results", "", "TWR50 in %, differences in percentage points, 95% intervals. 1 pp = 0.48 h per flight.",
              "", "| Training winds | TWR50 | Hours within 50 km | vs limited ERA5 | vs tuned cBottle | runs (min to max) |",
              "|---|---|---|---|---|---|"]
        for s in (*SOURCES, "coast"):
            if s not in stats:
                t.append(f"| {LABEL[s]} | pending | | | | |")
                continue
            x = stats[s]
            diffs = ["reference" if s == r else (with_ci(x["diff"][r]["value"], x["diff"][r]["ci"], sign=True)
                                                 if r in x["diff"] else "pending") for r in DIFF_REFS]
            runs = "" if s == "coast" else f"{pct(min(x['seeds']))} to {pct(max(x['seeds']))}"
            t.append(f"| {LABEL[s]} | {with_ci(x['twr50'], x['ci'])} | {with_ci(x['twr50'], x['ci'], HOURS, 2)} | "
                     f"{diffs[0]} | {diffs[1]} | {runs} |")
        t.append("")
    if matched:
        d = matched["ble_matched"]["diff"]["era5_matched"]
        t += ["## Matched forecast error", "", "| Training winds | TWR50 | Hours within 50 km |", "|---|---|---|"]
        for a in (*ARMS, "coast"):
            x = matched[a]
            t.append(f"| {LABEL[a]} | {with_ci(x['twr50'], x['ci'])} | {with_ci(x['twr50'], x['ci'], HOURS, 2)} |")
        t += ["", f"BLE minus ERA5: {with_ci(d['value'], d['ci'], sign=True)} pp; BLE ahead in {d['seeds_better']} "
              "of 5 paired runs. `era5_matched` is not the global `limited` arm (see `v2/MATCHED.md`).", ""]
        if coast_same is not None:
            t += [f"Hold-altitude scores on the matched rows {'equal' if coast_same else '**differ from**'} the global "
                  "rows' launch by launch" + ("." if coast_same else ": the two experiments did not fly the same launches."), ""]
    t += ["## Method (fixed before any score was read)", "",
          "- TWR50: share of the 960 three-minute steps of a 48-hour flight that end within 50 km of the station, raw. "
          "Hours within 50 km = TWR50 x 48.",
          "- 95% percentile bootstrap, 10,000 draws, seed 0: resample the five training runs and, within each of the "
          "twelve windows, the 32 launches; the same draws for every source, run k paired with run k. This is "
          "`transfer_summary.py`'s method and draws. Differences are paired on those draws.",
          "- Sensitivity (supplement only): also resample the twelve windows, launches following their window.",
          "- Per-window intervals resample runs and that window's launches.",
          "- Intervals are conditional on the 2022 windows flown, ignore dependence among launches in a window, rest on "
          "five runs and are not corrected for comparing several sources.", "",
          "## Reference for differences", "",
          "`transfer_summary.py` subtracts **tuned cBottle** (`REFERENCE = \"tuned\"`); the paper's table header says "
          "**limited ERA5**. Both are computed everywhere (`metrics.csv`, `tab:transfer-diff`, the table above); "
          "`--reference` picks the main table's column and the figures' difference panels.", "",
          "## What the rows do and do not carry", "",
          "Score rows carry ticks within 50 km per launch (and the launch's place and time). Test flights are not "
          "boxed and always last 48 hours, so there are no early exits, box exits or flight-time differences at "
          "test. Box exits exist only in training, and only the matched (local-patch) runs count them "
          "(`truncations.jsonl`). The global runs' `trained.json` gives the 2021 validation TWR50 of the saved "
          "checkpoint, the step it came from and the transitions trained.", "",
          "## Files", "",
          "| file | contents |", "|---|---|",
          "| `table.tex` | `tab:transfer`, drop-in for the paper's table |",
          "| `supplement.tex` | all metrics, both references with a window-resampling check, per-window TWR50 |",
          "| `matched.tex` | `tab:matched`, BLE vs ERA5 with matched forecast error |",
          "| `twr50.pdf/png` | per-source TWR50 with interval and per-run dots; paired differences |",
          "| `months.pdf/png` | per-window TWR50 and per-window paired differences |",
          "| `matched.pdf/png` | matched arms, and BLE minus ERA5 per window |",
          "| `metrics.csv`, `months.csv`, `seeds.csv` | every number above |", "",
          "Historical weather (ERA5 reanalysis), not real flights. Contains modified Copernicus Climate Change Service "
          "information (ERA5). Neither the European Commission nor ECMWF is responsible for any use of this information."]
    return "\n".join(t) + "\n"


# --- main -------------------------------------------------------------------------------------------------------------

OUTPUTS = ("table.tex", "supplement.tex", "matched.tex", "metrics.csv", "months.csv", "seeds.csv", "README.md",
           *(f"{n}.{e}" for n in ("twr50", "months", "matched") for e in ("png", "pdf")))


def build(rows=None, matched=None, trained=None, matched_trained=None, out=HERE, reference="limited",
          draws=DRAWS, seed=BOOT_SEED, log=print) -> dict:
    _need(reference in SOURCES, f"--reference must be one of {SOURCES}")
    out = Path(out).resolve()
    scores, coast, fake_g = load_global(rows)
    m_scores, m_coast, fake_m = load_matched(matched)
    t_global, fake_t = load_trained(trained)
    t_matched, fake_tm = load_trained(matched_trained)
    fake = fake_g or fake_m or fake_t or fake_tm
    _need(not (fake and (out == PAPER or PAPER in out.parents)), f"refusing to write fake rows into {out}")
    if t_global:
        unknown = set(t_global) - set(SOURCES)
        _need(not unknown, f"trained summaries for unknown sources {sorted(unknown)}")

    stats = summarise(scores, coast, t_global, DIFF_REFS, draws, seed) if scores else {}
    if scores:
        cross_check(scores, coast, stats, draws, seed)
    mstats = summarise(m_scores, m_coast, t_matched, ("era5_matched",), draws, seed) if m_scores else {}

    out.mkdir(parents=True, exist_ok=True)
    for name in OUTPUTS:  # no stale figure survives a rebuild with fewer inputs
        (out / name).unlink(missing_ok=True)
    (out / "table.tex").write_text(table_tex(stats, reference, fake))
    (out / "supplement.tex").write_text(supplement_tex(stats, fake))
    (out / "matched.tex").write_text(matched_tex(mstats, fake))
    write_csvs(out, {"global": ([*SOURCES, "coast"], stats), "matched": ([*ARMS, "coast"], mstats)})
    _style()
    if stats:
        figure_twr50(out, stats, reference, fake)
        figure_months(out, stats, reference, fake)
    if mstats:
        figure_matched(out, mstats, fake)
    names = {"rows": rows, "matched": matched, "trained": trained, "matched_trained": matched_trained}
    shown = {k: (str(Path(v).resolve().relative_to(PAPER.parent)) if v and PAPER.parent in Path(v).resolve().parents
                 else (v or "<path>")) for k, v in names.items()}
    coast_same = bool(np.array_equal(coast, m_coast)) if scores and m_scores else None
    (out / "README.md").write_text(readme(stats, mstats, reference, fake, shown, bool(t_global or t_matched), coast_same))
    status = {"present": [s for s in SOURCES if s in stats], "pending": [s for s in SOURCES if s not in stats],
              "matched": bool(mstats), "coast_same": coast_same, "fake": fake, "out": str(out)}
    log(json.dumps(status))
    return {"status": status, "stats": stats, "matched": mstats}


def main(argv=None):
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--rows", type=Path, default=HERE / "rows")
    ask.add_argument("--matched", type=Path, default=HERE / "matched" / "matched.jsonl")
    ask.add_argument("--trained", type=Path, default=HERE / "trained")
    ask.add_argument("--matched-trained", type=Path, default=HERE / "matched" / "truncations.jsonl")
    ask.add_argument("--reference", default="limited", choices=SOURCES, help="the main table's difference column")
    ask.add_argument("--out", type=Path, default=HERE)
    ask.add_argument("--draws", type=int, default=DRAWS)
    a = ask.parse_args(argv)
    try:
        build(a.rows, a.matched, a.trained, a.matched_trained, a.out, a.reference, a.draws)
    except (ValueError, KeyError) as error:
        ask.error(str(error))


if __name__ == "__main__":
    main()
