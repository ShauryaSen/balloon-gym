"""Station-keeping test across years: every trained controller scored once on the 2022 test launches rebuilt in
2020, 2023 and 2024 (ledger "Test years beyond 2022 · years1"). Nothing is trained or selected on the new years.

Same 384 launch seeds, same windows (240 h from 00 UTC on the 16th of each month), same recipe, same frozen scorer;
only the year of the ERA5 weather changes. Historical weather (ERA5), not real flight.

  # on Unicorn (plain python3): per launch ticks of every policy, drift and planner row, all four years
  ssh unicorn 'python3 - extract' < years.py > years.json
  # locally (numpy, matplotlib): writes years.md and years.png
  python3 years.py report years.json

Hours = mean TWR50 over launches x 48. Arms: mean and sample SD across the five seeds' means. Reference rows (one
controller): mean over launches with a 95 % bootstrap interval over launches (2000 resamples, seed 0).
Reading rule (ledger, written before any new-year score): rankings hold across years if the Spearman correlation of
arm means between 2022 and each new year is at least 0.9 and no pair of arms whose 2022 gap exceeds the larger seed
s.d. changes order; otherwise report per-year tables and say the year matters.
"""
import json
import sys
from pathlib import Path

YEARS = [2020, 2022, 2023, 2024]
NEW = [2020, 2023, 2024]
V2 = [("limited", "ERA5 limited"), ("era5_1y", "ERA5 1 y"), ("era5_3y", "ERA5 3 y"), ("era5_6y", "ERA5 6 y"),
      ("archive", "ERA5 archive"), ("gp_fitted_24", "GP fitted 24"), ("gp_fitted_312", "GP fitted 312"),
      ("original", "cBottle original"), ("tuned", "cBottle tuned"), ("cbottle_calibrated", "cBottle calibrated"),
      ("cbottle_calibrated_24", "cBottle calibrated, 24 windows")]
MATCHED = [("ble_matched", "BLE (matched)"), ("era5_matched", "ERA5 (matched)"),
           ("cbottle_calibrated_matched", "cBottle calibrated (matched)"),
           ("cbottle_original_matched", "cBottle original (matched)"), ("gp_fitted_matched", "GP fitted (matched)")]
REFS = [("drift", "Drift (no control)"), ("mpc", "Planner on forecast + readings"),
        ("mpc_truth", "Planner on the true wind (upper reference)")]
# Written after the new-year scores were read, applying the ledger rule (Dec 16 23:45 ET) to the tables below.
READING = [
    "## Reading (ledger rule applied literally)", "",
    "1. **v2 arms (the paper's main table): rankings hold in every new year.** Spearman with 2022: 2020 0.900 (exactly at "
    "the threshold), 2023 0.945, 2024 1.000; none of the 43 pairs separated by more than the seed SD in 2022 changes "
    "order. This includes 2023, the year of opposite QBO phase.",
    "2. **matched2 design: holds in 2020 and 2024 (0.900, at the threshold), the year matters in 2023 (Spearman 0.700).** "
    "No tested pair flips in any year; the 2023 reorder is among arms that were within seed spread in 2022 (ERA5 rises "
    "above BLE and GP fitted, -0.35 h for BLE vs ERA5). BLE above calibrated cBottle and calibrated cBottle below GP "
    "fitted hold in all four years.",
    "3. **The year moves every arm together.** Absolute hours change by about 1.5-2 h between years (2022 highest, 2024 "
    "lowest), and so does the headroom (true-wind planner minus drift, 13.6-16.2 h). The best v2 arm closes 60-63 % "
    "of the headroom in each year.",
    "4. **Secondary 2022 readings are year-dependent at the seed-SD threshold.** Calibrated cBottle vs GP fitted 24 is "
    "\"comparable\" in 2022, 2023 and 2024 and \"beats\" in 2020; ERA5 3 y and 6 y beat limited in 2022 and 2024 but not "
    "in 2020 or 2023. Claims that rest on gaps of about one seed SD should be stated per year or on the pooled table.",
    "",
]

CLAIMS = [("cbottle_calibrated", "gp_fitted_24"), ("cbottle_calibrated", "gp_fitted_312"), ("cbottle_calibrated", "tuned"),
          ("era5_1y", "limited"), ("era5_3y", "limited"), ("era5_6y", "limited"), ("archive", "limited"),
          ("gp_fitted_312", "gp_fitted_24"), ("cbottle_calibrated_24", "cbottle_calibrated"),
          ("ble_matched", "cbottle_calibrated_matched"), ("cbottle_calibrated_matched", "gp_fitted_matched"),
          ("ble_matched", "era5_matched")]
# QBO, NOAA CPC 50 hPa zonal wind index, original series, m/s, monthly (https://www.cpc.ncep.noaa.gov/data/indices/qbo.u50.index)
QBO = {2020: [1.89, -0.96, -2.16, -5.54, -9.06, -9.71, -8.12, -4.07, 2.28, 6.94, 8.09, 8.36],
       2022: [-6.07, -6.60, -5.18, -7.23, -12.39, -13.36, -12.16, -6.87, -0.52, 5.13, 7.86, 8.12],
       2023: [8.05, 7.00, 7.70, 11.10, 12.48, 11.39, 5.96, 2.67, 1.12, 1.60, -0.38, -6.82],
       2024: [-9.10, -11.01, -11.07, -14.35, -13.15, -11.32, -7.02, -1.35, 4.93, 9.54, 12.17, 11.70]}
HOME = "/home/sps252/balloongym-transfer"
SHARE = "/share/dean/sps252/balloongym-transfer"


# ---------------------------------------------------------------- extract (Unicorn, standard library only)

def _rows(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


def _sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract():
    """{year: {policy: [ticks per launch seed 0..383]}}, plus provenance and consistency checks"""
    out = {"n_moves": 960, "ticks": {}, "files": {}, "checks": {}}
    for year in YEARS:
        if year == 2022:
            files = sorted(Path(f"{HOME}/scores/v2").glob("*.jsonl")) + [Path(f"{HOME}/matched1/scores/matched.jsonl"),
                                                                        Path(f"{HOME}/matched2/scores/matched2.jsonl")]
            ref = Path(f"{SHARE}/v2/scores/ref2")
            ref_files = sorted(ref.glob("test2022-*-w*.jsonl"))
        else:
            files = sorted(Path(f"{SHARE}/years1/scores/{year}").glob("*.jsonl"))
            ref_files = sorted(Path(f"{SHARE}/years1/scores/{year}/ref2").glob(f"test{year}-*-w*.jsonl"))
        ticks, drifts = {}, {}
        if not files:
            out["checks"][f"{year} scored"] = False
            continue
        for f in files:
            out["files"][str(f)] = _sha(f)
            for r in _rows(f):
                assert r["year"] == year and r["n_moves"] == 960 and r["sigma_ms"] == 3.2, (f, r)
                if r["policy"] == "coast":
                    drifts.setdefault(f.name, [None] * 384)[r["launch_seed"]] = r["ticks"]
                    continue
                cell = ticks.setdefault(r["policy"], [None] * 384)
                assert cell[r["launch_seed"]] is None, ("scored twice", f, r["policy"], r["launch_seed"])
                cell[r["launch_seed"]] = r["ticks"]
        first = next(iter(drifts.values()))
        out["checks"][f"{year} drift identical in all {len(drifts)} score files"] = all(d == first for d in drifts.values())
        ticks["drift"] = first
        planner = {}
        for f in ref_files:
            out["files"][str(f)] = _sha(f)
            for r in _rows(f):
                assert r["n_moves"] == 960 and r["window"].startswith(str(year)), (f, r)
                planner.setdefault(r["controller"], [None] * 384)[r["launch_seed"]] = r["ticks"]
        for name in ("mpc", "mpc_truth"):
            if name in planner:
                ticks[name] = planner[name]
        if "coast" in planner:
            out["checks"][f"{year} planner-path coast equals scorer drift on every launch"] = planner["coast"] == first
        for name, cell in ticks.items():
            assert all(t is not None for t in cell), (year, name, "missing launches")
        out["ticks"][str(year)] = ticks
    json.dump(out, sys.stdout, separators=(",", ":"))


# ---------------------------------------------------------------- report (local)

def report(path):
    import numpy as np

    data = json.loads(Path(path).read_text())
    nm = data["n_moves"]
    T = {int(y): {k: np.asarray(v, float) / nm * 48 for k, v in d.items()} for y, d in data["ticks"].items()}
    years = [y for y in YEARS if y in T]
    month = np.arange(384) // 32  # seed 32 (m-1) + i flies month m

    def seeds(year, arm):
        return [T[year][f"{arm}-s{s}"] for s in range(1, 6)]

    def arm_stats(year, arm, keep=slice(None)):
        means = np.array([x[keep].mean() for x in seeds(year, arm)])
        return means.mean(), means.std(ddof=1), means

    def pooled(arm):
        means = np.array([np.concatenate([T[y][f"{arm}-s{s}"] for y in years]).mean() for s in range(1, 6)])
        return means.mean(), means.std(ddof=1)

    idx_cache = {}

    def boot(values):
        n = len(values)
        if n not in idx_cache:
            idx_cache[n] = np.random.default_rng(0).integers(0, n, size=(2000, n))
        b = values[idx_cache[n]].mean(1)
        return values.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)

    def ranks(x):
        order = np.argsort(x, kind="stable")
        r = np.empty(len(x))
        r[order] = np.arange(len(x), dtype=float)
        for v in np.unique(x):  # average ties
            r[x == v] = r[x == v].mean()
        return r

    def spearman(a, b):
        ra, rb = ranks(np.asarray(a)), ranks(np.asarray(b))
        return round(float(np.corrcoef(ra, rb)[0, 1]), 9)  # ranks are discrete: 0.8999999999 is 0.9

    def check(arms, year):
        m22 = {a: arm_stats(2022, a) for a, _ in arms}
        my = {a: arm_stats(year, a) for a, _ in arms}
        rho = spearman([m22[a][0] for a, _ in arms], [my[a][0] for a, _ in arms])
        flips, tested = [], 0
        for i, (a, _) in enumerate(arms):
            for b, _ in arms[i + 1:]:
                gap = m22[a][0] - m22[b][0]
                if abs(gap) > max(m22[a][1], m22[b][1]):
                    tested += 1
                    new_gap = my[a][0] - my[b][0]
                    if np.sign(new_gap) != np.sign(gap):
                        flips.append((a, b, gap, new_gap))
        return rho, tested, flips

    name = dict(V2 + MATCHED + REFS)
    L = ["# Station keeping across test years: 2020, 2022, 2023, 2024", "",
         "Measured. Hours within 50 km of the station per 48-hour flight (TWR50 x 48) on the same 384 launches (seeds "
         "0-383, 32 per month, 240-h windows from 00 UTC on the 16th) in four years of ERA5 weather. 2022 is the "
         "original test (scored Dec 15-16, rows reused); 2020, 2023 and 2024 were built Dec 16-17 with the identical "
         "recipe (one 2022 window rebuilt bit-for-bit) and every policy was scored on them exactly once with the frozen "
         "scorer (`params_best.npz`, sigma 3.2 m/s, forecast = 24 h earlier). Nothing was trained, selected or tuned on "
         "the new years. Arms: mean ± sample SD over 5 seeds. Reference rows: mean over launches [95 % bootstrap "
         "interval over launches]. Historical weather, not real flight. Built by `years.py` from `years.json`; ledger "
         "\"Test years beyond 2022 · years1\".", "",
         "QBO at 50 hPa (NOAA CPC index, original series, <https://www.cpc.ncep.noaa.gov/data/indices/qbo.u50.index>): "
         "2022 easterly Jan-Sep, westerly Oct-Dec; 2020 easterly Feb-Aug, westerly Sep-Dec (close to 2022); 2023 "
         "westerly Jan-Oct, easterly Nov-Dec (the opposite phase); 2024 easterly Jan-Aug, westerly Sep-Dec (as 2022).", ""]
    checks = data.get("checks", {})
    if checks:
        L += ["Consistency checks (measured): " + "; ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in checks.items()) + ".", ""]

    def fmt(m, s):
        return f"{m:.2f} ± {s:.2f}"

    def table(arms, title):
        out = [f"## {title}", "", "| Arm | " + " | ".join(str(y) for y in years) + " | Pooled, 4 years |",
               "|---|" + "---|" * (len(years) + 1)]
        for a, label in arms:
            cells = [fmt(*arm_stats(y, a)[:2]) for y in years]
            out.append(f"| {label} | " + " | ".join(cells) + f" | {fmt(*pooled(a))} |")
        return out + [""]

    L += table(V2, "Arm means by year (v2 arms, global training)")
    L += table(MATCHED, "Arm means by year (matched2 design, local patches)")

    L += ["## Reference rows by year", "", "| Row | " + " | ".join(str(y) for y in years) + " | Pooled, 4 years |",
          "|---|" + "---|" * (len(years) + 1)]
    for r, label in REFS:
        cells = []
        for y in years:
            if r in T[y]:
                m, lo, hi = boot(T[y][r])
                cells.append(f"{m:.2f} [{lo:.2f}, {hi:.2f}]")
            else:
                cells.append("not scored")
        if all(r in T[y] for y in years):
            m, lo, hi = boot(np.concatenate([T[y][r] for y in years]))
            cells.append(f"{m:.2f} [{lo:.2f}, {hi:.2f}]")
        else:
            cells.append("n/a")
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    cells = []
    for y in years:
        if "mpc_truth" in T[y]:
            m, lo, hi = boot(T[y]["mpc_truth"] - T[y]["drift"])
            cells.append(f"{m:.2f} [{lo:.2f}, {hi:.2f}]")
        else:
            cells.append("n/a")
    if all("mpc_truth" in T[y] for y in years):
        m, lo, hi = boot(np.concatenate([T[y]["mpc_truth"] - T[y]["drift"] for y in years]))
        cells.append(f"{m:.2f} [{lo:.2f}, {hi:.2f}]")
    L += [f"| Headroom: true-wind planner minus drift (paired by launch) | " + " | ".join(cells) + " |", ""]
    best = []
    for y in years:
        top = max(V2, key=lambda a: arm_stats(y, a[0])[0])
        tm = arm_stats(y, top[0])[0]
        share = (tm - T[y]["drift"].mean()) / (T[y]["mpc_truth"].mean() - T[y]["drift"].mean()) if "mpc_truth" in T[y] else float("nan")
        best.append(f"{y}: best v2 arm {top[1]} {tm:.2f} h, {share:.0%} of the drift-to-true-wind-planner headroom")
    L += ["Share of headroom closed by the best v2 arm: " + "; ".join(best) + ".", ""]

    L += ["## Do the rankings hold? (ledger rule, applied literally)", "",
          "Pairs tested: arms whose 2022 gap exceeds the larger of the two arms' 2022 seed SDs. A flip is a tested pair "
          "whose order of means reverses in the new year (any size).", "",
          "| Arms | Year | Spearman with 2022 | Tested pairs | Flips | Verdict |", "|---|---|---|---|---|---|"]
    verdicts = {}
    for arms, label in ((V2, "v2 (11 arms)"), (MATCHED, "matched2 (5 arms)")):
        for y in [y for y in NEW if y in T]:
            rho, tested, flips = check(arms, y)
            ok = rho >= 0.9 and not flips
            verdicts[(label, y)] = ok
            fl = "; ".join(f"{name[a]} vs {name[b]} ({g:+.2f} → {n:+.2f})" for a, b, g, n in flips) or "none"
            L.append(f"| {label} | {y} | {rho:.3f} | {tested} | {fl} | {'rankings hold' if ok else 'the year matters'} |")
    L += ["", "Spearman values are exact rank statistics (no ties): 0.900 is the threshold itself and meets \"at least 0.9\".", ""]

    L += ["## The 2022 readings, year by year", "",
          "Gap = first arm minus second, hours; \"beats\" when the gap exceeds the larger of the two arms' seed SDs in that "
          "year (the 2022 ledger's operationalisation), else \"comparable\". Claims are those of the 2022 readings.", "",
          "| Comparison | " + " | ".join(str(y) for y in years) + " |", "|---|" + "---|" * len(years)]
    for a, b in CLAIMS:
        cells = []
        for y in years:
            (ma, sa, _), (mb, sb, _) = arm_stats(y, a), arm_stats(y, b)
            g = ma - mb
            cells.append(f"{g:+.2f} ({'beats' if g > max(sa, sb) else 'below' if -g > max(sa, sb) else 'comparable'})")
        L.append(f"| {name[a]} vs {name[b]} | " + " | ".join(cells) + " |")
    L += [""]

    L += READING
    L += ["## By month (mean over the 5 seeds, hours of 48; reference rows over launches)", ""]
    for y in years:
        L += [f"### {y} (QBO 50 hPa, m/s: " + ", ".join(f"{q:+.0f}" for q in QBO[y]) + ")", "",
              "| Arm | " + " | ".join(f"{m}" for m in range(1, 13)) + " |", "|---|" + "---|" * 12]
        for a, label in V2 + MATCHED:
            ms = np.mean([x.reshape(12, 32).mean(1) for x in seeds(y, a)], axis=0)
            L.append(f"| {label} | " + " | ".join(f"{v:.1f}" for v in ms) + " |")
        for r, label in REFS:
            if r in T[y]:
                L.append(f"| {label} | " + " | ".join(f"{v:.1f}" for v in T[y][r].reshape(12, 32).mean(1)) + " |")
        L += [""]

    L += ["## Per seed (hours of 48)", "", "| Arm | " + " | ".join(str(y) for y in years) + " |", "|---|" + "---|" * len(years)]
    for a, label in V2 + MATCHED:
        L.append(f"| {label} | " + " | ".join(", ".join(f"{v:.2f}" for v in arm_stats(y, a)[2]) for y in years) + " |")
    L += [""]
    Path(path).with_name("years.md").write_text("\n".join(L))

    # figure: arm means by year, one line per arm, plus drift and planner rows
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pal = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    groups = [("ERA5 training (v2)", V2[:5]), ("Generated training (v2)", V2[5:]), ("Matched design", MATCHED)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 6.2), sharey=True)
    x = np.arange(len(years))
    for ax, (title, arms) in zip(axes, groups):
        for r, label, style in (("drift", "drift", ":"), ("mpc", "planner, forecast", "--"), ("mpc_truth", "planner, true wind", "-.")):
            if all(r in T[y] for y in years):
                ax.plot(x, [T[y][r].mean() for y in years], color="#555555", lw=1.2, ls=style, label=label)
        for k, (a, label) in enumerate(arms):
            m = [arm_stats(y, a)[0] for y in years]
            s = [arm_stats(y, a)[1] for y in years]
            ax.errorbar(x, m, yerr=s, color=pal[k], lw=2, marker="o", ms=5, capsize=2, label=label)
        ax.set_xticks(x, [f"{y}\n(QBO {'E' if np.mean(QBO[y]) < 0 else 'W'}-leaning)" for y in years], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", color="#eeeeee")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    axes[0].set_ylabel("hours within 50 km of 48 (mean ± SD over 5 seeds)")
    fig.suptitle("Station keeping on the same 384 launches in four years of ERA5 (2022 = original test; others scored once)", fontsize=10)
    fig.tight_layout()
    fig.savefig(Path(path).with_name("years.png"), dpi=200)


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract()
    else:
        report(sys.argv[2])
