"""2022 test hours for the v2 station-keeping arms, next to their 2021 validation hours.

Each policy (params_best.npz, v1's checkpoint rule) was scored once on the 384 ERA5 2022 test launches (12 windows x 32)
by scripts/v2_score.sh. Drift is the --coast row, which never changes altitude. Historical weather, not real flight.

  # on Unicorn (plain python3, no packages): per policy and month, ticks within 50 km and launches
  ssh unicorn 'python3 - extract ~/balloongym-transfer/scores/v2' < v2_test.py > v2_test.json
  # locally (2021 numbers come from v2_validation.json, built by v2_validation.py):
  python3 v2_test.py report v2_test.json v2_validation.json      # writes v2_test.md and v2_test.png
  # reference rows (the package's forecast-search planner, ledger "planner reference row"): per launch, on Unicorn
  ssh unicorn 'python3 - reference /share/dean/sps252/balloongym-transfer/v2/scores' < v2_test.py > v2_test_reference.json
  (report reads v2_test_reference.json beside this file when it exists)

Hours = mean TWR50 over a policy's launches x 48. Mean and sample SD are across the five seeds.
QBO phase (NOAA CPC 50 hPa index, ledger): 2022 easterly January-August, westerly from October; split Jan-Aug vs Sep-Dec.
"""
import json
import sys
from pathlib import Path

REAL = [("limited", "ERA5 limited", 3), ("era5_1y", "ERA5 1 y", 24), ("era5_3y", "ERA5 3 y", 72),
        ("era5_6y", "ERA5 6 y", 144), ("archive", "ERA5 archive", 312)]
GENERATED = [("gp_fitted_24", "GP fitted 24", 24), ("gp_fitted_312", "GP fitted 312", 312),
             ("original", "cBottle original", 3), ("tuned", "cBottle tuned", 3),
             ("cbottle_calibrated", "cBottle calibrated", 3),
             ("cbottle_calibrated_24", "cBottle calibrated, 24 windows", 24)]
ARMS = REAL + GENERATED
EARLY = range(1, 9)  # Jan-Aug 2022, easterly QBO
# Written after the scores were read, applying the ledger's reading rule (Dec 15 ~15:00 ET) to the numbers above.
VERDICT = [
    "## Reading (ledger rule applied literally)",
    "",
    "A gap is \"more than the seed spread\" when it exceeds the larger of the two arms' sample SDs (our operationalisation; the rule does not fix one).",
    "",
    "1. Calibrated cBottle is **comparable to** GP fitted 24, not above it: 11.65 ± 0.31 vs 11.30 ± 0.46 h, gap +0.35 inside GP 24's SD. It is above GP fitted 312 (+0.44), tuned (+1.15) and original (+4.20). The 24-window variant reads the same (11.76 ± 0.21, +0.46 over GP 24, inside its 0.46 SD).",
    "2. Amount of ERA5: on 2022, 3 y (+0.32) and 6 y (+0.36) beat limited by more than the seed spread, 1 y (+0.12) and archive (+0.22) do not; on 2021, 1 y and 3 y did and 6 y did not, so the only gain new on 2022 is 6 y, by 0.02 h over its SD. The 2022 gains sit in Jan-Aug (easterly QBO: 3 y +0.48, archive +0.31, 6 y +0.44 inside its 0.49 SD) and vanish in Sep-Dec (+0.01 to +0.22, all inside). There is no monotone trend in years (archive is below 3 y and 6 y).",
    "3. More generated windows do not matter on either year: GP 312 minus 24 is +0.04 (2021) and -0.09 (2022); calibrated 24 minus 3 is +0.20 and +0.11, all inside the spread.",
    "4. Ordering: the group order is unchanged (ERA5 > calibrated cBottle > GP > tuned > original); inside groups 1 y falls from first to fourth, 6 y rises to first and the GP arms swap, all within seed spread (Spearman 0.93 over 11 arms). Every arm loses 1.65-2.14 h from 2021 to 2022 except tuned (-0.97) and original (-0.66).",
]


def extract(root):
    out = {}
    for f in sorted(Path(root).glob("*.jsonl")):
        arm = f.stem
        for line in f.open():
            r = json.loads(line)
            name = r["policy"]
            key = "drift" if name == "coast" else name
            if key == "drift" and arm != "limited":  # drift is flown in every job; keep one copy, check the others match
                cell = out.setdefault("_drift_check", {}).setdefault(arm, {})
            else:
                cell = out.setdefault(key, {"arm": arm if key != "drift" else "drift", "params": r["params"], "months": {}})["months"]
            m = cell.setdefault(str(r["month"]), [0, 0, 0])
            m[0] += r["ticks"]
            m[1] += r["n_moves"]
            m[2] += 1
    json.dump(out, sys.stdout, indent=1)


REFERENCE = [("mpc", "Forecast-search planner (MPC on forecast + readings, baseline)"),
             ("mpc_truth", "Forecast-search planner on the true wind (upper reference)")]


def reference(root):
    """Per launch: ticks of the planner rows (ref2/, both splits), of ref2's coast check, and of each learned arm summed
    over its five seeds (v2's 2022 rows), so the report can pair them by launch"""
    root = Path(root)
    out = {"test2022": {}, "valid2021": {}, "learned2022": {}}
    for f in sorted((root / "ref2").glob("*-w*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            out[r["split"]].setdefault(r["controller"], {})[str(r["launch_seed"])] = [r["ticks"], r["n_moves"], r["month"]]
    for f in sorted(root.glob("*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            if r["policy"] == "coast":
                out["test2022"].setdefault("v2_drift", {})[str(r["launch_seed"])] = [r["ticks"], r["n_moves"], r["month"]]
                continue
            cell = out["learned2022"].setdefault(f.stem, {}).setdefault(str(r["launch_seed"]), [0, 0])
            cell[0] += r["ticks"]
            cell[1] += r["n_moves"]
    json.dump(out, sys.stdout)


def boot(values, n_boot=2000, seed=0):
    """balloongym.summary's mean and 95 % bootstrap interval over launches"""
    import numpy as np
    x = np.sort(np.asarray(values, float))
    b = np.random.default_rng(seed).choice(x, (n_boot, len(x))).mean(axis=1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def stats(values):
    n = len(values)
    mean = sum(values) / n
    sd = (sum((v - mean) ** 2 for v in values) / (n - 1)) ** 0.5 if n > 1 else float("nan")
    return mean, sd


def hours(months, keep=lambda m: True):
    sel = [v for k, v in months.items() if keep(int(k[-2:]) if "-" in k else int(k))]
    return 48 * sum(v[0] for v in sel) / sum(v[1] for v in sel)


def report(test_file, valid_file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    here = Path(__file__).resolve().parent
    test = json.loads(Path(test_file).read_text())
    valid = json.loads(Path(valid_file).read_text())["v2"]
    for arm, months in test.pop("_drift_check", {}).items():
        assert months == test["drift"]["months"], f"drift rows differ in {arm}"
    drift = test.pop("drift")
    assert sum(v[2] for v in drift["months"].values()) == 384

    def seeds(arm):
        pols = sorted((p for p in test.values() if p["arm"] == arm), key=lambda p: p["params"])
        got = {}
        for name, p in test.items():
            if p["arm"] == arm:
                assert sum(v[2] for v in p["months"].values()) == 384, name
                got[int(name.rsplit("-s", 1)[1])] = p
        assert sorted(got) == [1, 2, 3, 4, 5], (arm, sorted(got))
        return [got[s] for s in sorted(got)]

    def val(arm, field):
        rows = sorted((r for r in valid if r["arm"] == arm), key=lambda r: r["seed"])
        assert len(rows) == 5, arm
        return [r[field] for r in rows]

    cell = lambda vs: ", ".join(f"{v:.2f}" for v in vs)
    ms = lambda vs: "{:.2f} ± {:.2f}".format(*stats(vs))
    month_keys = sorted(drift["months"], key=int)
    names = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    summary = {}
    t1 = ["| Arm | Windows | 2021 val. (last quarter), seeds 1-5 | 2021 mean ± SD | 2021 val. of scored checkpoint, mean ± SD"
          " | 2022 test, seeds 1-5 | 2022 mean ± SD | 2022 Jan-Aug (easterly QBO) | 2022 Sep-Dec | Sep-Dec minus Jan-Aug |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    t2 = ["| Arm | " + " | ".join(names[int(k) - 1] for k in month_keys) + " |", "|---|" + "---|" * len(month_keys)]
    for i, (arm, label, windows) in enumerate(ARMS):
        if i == len(REAL):
            t1.append("| *Generated weather* | | | | | | | | | |")
        pols = seeds(arm)
        v21, b21 = val(arm, "hours_last_quarter"), val(arm, "hours_best")
        t22 = [hours(p["months"]) for p in pols]
        early = [hours(p["months"], lambda m: m in EARLY) for p in pols]
        late = [hours(p["months"], lambda m: m not in EARLY) for p in pols]
        summary[arm] = {"label": label, "windows": windows, "val2021": v21, "val2021_scored": b21, "test2022": t22,
                        "jan_aug": early, "sep_dec": late, "params": [p["params"] for p in pols]}
        t1.append(f"| {label} | {windows} | {cell(v21)} | {ms(v21)} | {ms(b21)} | {cell(t22)} | {ms(t22)} | {ms(early)}"
                  f" | {ms(late)} | {stats(late)[0] - stats(early)[0]:+.2f} |")
        per_month = [stats([48 * p["months"][k][0] / p["months"][k][1] for p in pols]) for k in month_keys]
        t2.append(f"| {label} | " + " | ".join(f"{m:.2f} ± {s:.2f}" for m, s in per_month) + " |")
    d22, de, dl = hours(drift["months"]), hours(drift["months"], lambda m: m in EARLY), hours(drift["months"], lambda m: m not in EARLY)
    t1.append(f"| Drift (no control, baseline) | n/a | not run | n/a | n/a | one controller | {d22:.2f} | {de:.2f} | {dl:.2f} | {dl - de:+.2f} |")
    t2.append("| Drift (no control) | " + " | ".join(f"{48 * drift['months'][k][0] / drift['months'][k][1]:.2f}" for k in month_keys) + " |")
    summary["drift"] = {"test2022": d22, "jan_aug": de, "sep_dec": dl}
    ref_file, ref_lines, refs = here / "v2_test_reference.json", [], {}
    if ref_file.exists():
        ref = json.loads(ref_file.read_text())
        coast = ref["test2022"]["coast"]
        assert coast == ref["test2022"]["v2_drift"], "ref2's coast differs from v2's drift launch by launch"
        assert round(48 * sum(v[0] for v in coast.values()) / sum(v[1] for v in coast.values()), 2) == round(d22, 2)
        ci = lambda m, lo, hi: f"{m:.2f} [{lo:.2f}, {hi:.2f}]"
        for name, label in REFERENCE:
            r22, r21 = ref["test2022"][name], ref["valid2021"][name]
            assert len(r22) == 384 and len(r21) == 128, name
            h = lambda rows, keep=lambda m: True: [48 * t / n for t, n, m in rows.values() if keep(m)]
            a21, a22 = boot(h(r21)), boot(h(r22))
            e, l = boot(h(r22, lambda m: m in EARLY)), boot(h(r22, lambda m: m not in EARLY))
            refs[name] = {"label": label, "valid2021": a21, "test2022": a22, "jan_aug": e, "sep_dec": l}
            t1.append(f"| {label} | n/a | one controller | {ci(*a21)} | n/a | one controller | {ci(*a22)} | {ci(*e)} | {ci(*l)} | {l[0] - e[0]:+.2f} |")
            t2.append(f"| {label} | " + " | ".join(f"{48 * sum(v[0] for v in r22.values() if v[2] == int(k)) / sum(v[1] for v in r22.values() if v[2] == int(k)):.2f}"
                                                  for k in month_keys) + " |")
        mpc = ref["test2022"]["mpc"]
        ref_lines = ["## Learned policies against the planner (2022, paired by launch)", "",
                     "Measured. Per launch: the arm's mean over its 5 seeds minus the planner (MPC on forecast + readings), hours of 48;"
                     " mean and 95 % bootstrap interval over the 384 launches (launches resampled, seeds kept together).", "",
                     "| Arm | Learned minus planner, hours [95 % interval] |", "|---|---|"]
        for arm, label, _ in ARMS:
            rows = ref["learned2022"][arm]
            assert len(rows) == 384 and all(n == 5 * 960 for _, n in rows.values()), arm
            d = [48 * (rows[s][0] / rows[s][1] - mpc[s][0] / mpc[s][1]) for s in mpc]
            refs.setdefault("paired", {})[arm] = boot(d)
            ref_lines.append(f"| {label} | {ci(*boot(d))} |")
        ref_lines.append("")
        summary["reference"] = refs
    else:
        t1.append("| Forecast-search planner (baseline) | n/a | not run | n/a | n/a | not run | n/a | n/a | n/a | n/a |")
    (here / "v2_test_summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    lines = ["# v2 station keeping: 2022 test hours",
             "",
             "Measured. Hours within 50 km per 48-hour flight (TWR50 x 48). 2022: the 384 ERA5 2022 test launches (12 windows",
             "of 240 h from the 16th of each month, 32 launches each), each policy scored once with `params_best.npz` (v1's rule:",
             "the checkpoint with the best 2021 validation TWR50). 2021: the 128 ERA5 2021 validation launches; the headline 2021",
             "column is the last-quarter mean of training (as in v2_validation.md); the scored checkpoint's own 2021 value is",
             "selected as the best of ~63 evaluations, so it is biased upward. Mean and sample SD across 5 seeds. QBO split:",
             "Jan-Aug 2022 (easterly, 256 launches) vs Sep-Dec (128). Historical weather (ERA5), not real flight. Built by",
             "`v2_test.py` from `v2_test.json` (per policy and month: ticks within 50 km, steps, launches).",
             "Reference rows: the package's built-in station-keeping MPC (12 h horizon, replanning every 72 min, default settings,",
             "untuned), scored once per split by `bg.evaluate` on the same launches; cells are the mean over launches with a 95 %",
             "bootstrap interval over launches in brackets (one controller, no seeds). Per launch in `v2_test_reference.json`.",
             "", *t1, "", *VERDICT, "", *ref_lines,
             "## By month (2022, mean ± SD across seeds, hours of 48)", "", *t2, ""]
    (here / "v2_test.md").write_text("\n".join(lines))

    fig, ax = plt.subplots(figsize=(10, 4.4), constrained_layout=True)
    c21, c22 = "#8c8c8c", "#1f6feb"
    for i, (arm, label, _) in enumerate(ARMS):
        s = summary[arm]
        ax.scatter([i - 0.13] * 5, s["val2021"], s=26, facecolors="none", edgecolors=c21, linewidths=1.2, zorder=3,
                   label="2021 validation (last quarter)" if i == 0 else None)
        ax.scatter([i + 0.13] * 5, s["test2022"], s=26, color=c22, zorder=3, label="2022 test (scored once)" if i == 0 else None)
        ax.hlines(stats(s["val2021"])[0], i - 0.26, i - 0.0, color=c21, lw=2)
        ax.hlines(stats(s["test2022"])[0], i + 0.0, i + 0.26, color=c22, lw=2)
    ax.axhline(d22, color="#444444", lw=1, ls="--", zorder=1)
    ax.text(len(ARMS) - 0.5, d22 + 0.15, f"drift, 2022: {d22:.2f} h", ha="right", va="bottom", fontsize=8, color="#444444")
    for (name, short), colour in zip((("mpc", "planner on forecast + readings"), ("mpc_truth", "planner on the true wind")), ("#b35900", "#7a3db8")):
        if name in refs:
            m, lo, hi = refs[name]["test2022"]
            ax.axhspan(lo, hi, color=colour, alpha=0.08, lw=0, zorder=0)
            ax.axhline(m, color=colour, lw=1, ls="--", zorder=1)
            left = name == "mpc"  # its line crosses the last arms' dots; the left end below it is empty
            ax.text(-0.5 if left else len(ARMS) - 0.5, m - 0.15 if left else m + 0.15, f"{short}, 2022: {m:.2f} h",
                    ha="left" if left else "right", va="top" if left else "bottom", fontsize=8, color=colour)
    ax.axvline(len(REAL) - 0.5, color="#d0d0d0", lw=0.8)
    ax.text(len(REAL) / 2 - 0.5, 1.0, "real historical weather (ERA5)", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
    ax.text(len(REAL) + len(GENERATED) / 2 - 0.5, 1.0, "generated weather", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(ARMS)), [f"{label.replace(' ', chr(10), 1).replace(', ', chr(10))}\n({w})" for _, label, w in ARMS], fontsize=7.5)
    ax.set_xlim(-0.6, len(ARMS) - 0.4)
    ax.set_ylim(0, None)
    ax.set_ylabel("Hours within 50 km (of 48)")
    ax.grid(axis="y", color="#eeeeee")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Station keeping by training weather: one dot per seed, windows in brackets. ERA5 reanalysis, not real flight.",
                 fontsize=9, pad=14)
    fig.savefig(here / "v2_test.png", dpi=200)


if __name__ == "__main__":
    {"extract": lambda: extract(sys.argv[2]), "reference": lambda: reference(sys.argv[2]), "report": lambda: report(*sys.argv[2:4])}[sys.argv[1]]()
