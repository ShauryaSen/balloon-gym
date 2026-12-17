"""Verify and build complete fidelity appendix CSVs and booktabs LaTeX tables."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

DATES = ["2021-04-16", "2021-07-16", "2021-09-16", "2021-10-16"]
MOVES = 960
N_LAUNCHES = 32
N_SEEDS = 5
BOOT_DRAWS = 10_000

STRUCT_COPIES = (
    [f"levels:{n}" for n in (10, 9, 6, 3, 2, 1)]
    + [f"frames:{k}" for k in (3, 6, 12, 24, "frozen")]
    + [f"grid:{k}" for k in (2, 4, 8)]
)
ERROR_MODELS = ("simplex", "gp_ble", "gp_fitted", "persistence_scaled")
ERROR_SIZES = ("0.5", "1", "2", "3.5", "5")
ERROR_COPIES = [f"{m}@{s}" for m in ERROR_MODELS for s in ERROR_SIZES]

PLANNER_REFS = ["coast", "forecast_blind", "forecast_assumed", "forecast_measured", "truth"]
PLANNER_ORDER = (
    PLANNER_REFS
    + STRUCT_COPIES
    + [f"on/{c}" for c in STRUCT_COPIES]
    + ERROR_COPIES
    + [f"on/{c}" for c in ERROR_COPIES]
)
LEARNER_ORDER = ["truth", "persistence"] + STRUCT_COPIES + ERROR_COPIES


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def load_planner():
    flights_path = ROOT / "paper" / "evidence" / "flights.csv"
    twr_path = ROOT / "paper" / "evidence" / "twr50.csv"

    with flights_path.open() as f:
        reader = csv.DictReader(f)
        conds = reader.fieldnames[4:]
        f_rows = list(reader)

    require(reader.fieldnames[:4] == ["date", "seed", "lat", "lon"], "Unexpected flights.csv header")
    require(len(f_rows) == len(DATES) * N_LAUNCHES, f"Expected {len(DATES) * N_LAUNCHES} flight rows")
    require(set(conds) == set(PLANNER_ORDER), f"Condition mismatch: {set(conds) ^ set(PLANNER_ORDER)}")

    pct = {c: np.empty((len(DATES), N_LAUNCHES), dtype=float) for c in conds}
    for di, d in enumerate(DATES):
        sub = [r for r in f_rows if r["date"] == d]
        require([int(r["seed"]) for r in sub] == list(range(N_LAUNCHES)), f"Missing seeds for {d}")
        for r in sub:
            s = int(r["seed"])
            for c in conds:
                cnt = int(r[c])
                require(0 <= cnt <= MOVES, f"Out-of-range count {cnt} for {d} {s} {c}")
                pct[c][di, s] = cnt * (100.0 / MOVES)

    with twr_path.open() as f:
        t_rows = list(csv.DictReader(f))
    require(len(t_rows) == len(PLANNER_ORDER), "Unexpected twr50.csv row count")
    for r in t_rows:
        c = r["condition"]
        date_means = pct[c].mean(axis=1)
        for di, d in enumerate(DATES):
            require(abs(date_means[di] - float(r[d])) < 1e-5, f"Date mean mismatch {c} {d}")
        require(abs(date_means.mean() - float(r["mean_pct"])) < 1e-5, f"Mean pct mismatch {c}")
        require(abs(date_means.mean() * 0.48 - float(r["mean_hours"])) < 1e-5, f"Mean hours mismatch {c}")

    return pct


def load_learner():
    qrdqn_dir = ROOT / "results" / "qrdqn"
    runs_txt = [line.strip().split() for line in (qrdqn_dir / "sweep" / "runs.txt").read_text().splitlines() if line.strip()]
    expected_sweep = {(int(s), c) for s, c in runs_txt}
    require(len(runs_txt) == 175 and len(expected_sweep) == 175, "Unexpected runs.txt entries")

    by_cond = defaultdict(dict)
    for seed in range(1, N_SEEDS + 1):
        d = json.loads((qrdqn_dir / f"r2-C{seed}" / "test.json").read_text())
        require(d["seed"] == seed and d.get("copy") is None, f"Unexpected r2-C{seed} metadata")
        by_cond["truth"][seed] = d

    found_sweep = set()
    for path in sorted((qrdqn_dir / "sweep").glob("*/test.json")):
        d = json.loads(path.read_text())
        key = (d["seed"], d["copy"])
        require(key not in found_sweep, f"Duplicate sweep key {key}")
        found_sweep.add(key)
        by_cond[d["copy"]][d["seed"]] = d

    require(found_sweep == expected_sweep, f"Sweep mismatch vs runs.txt: {found_sweep ^ expected_sweep}")
    require(set(by_cond) == set(LEARNER_ORDER), f"Learner condition mismatch: {set(by_cond) ^ set(LEARNER_ORDER)}")

    pct = {}
    val = {}
    for c in LEARNER_ORDER:
        require(sorted(by_cond[c]) == list(range(1, N_SEEDS + 1)), f"Missing seeds for {c}")
        arr = np.empty((N_SEEDS, N_LAUNCHES), dtype=float)
        v_arr = np.empty(N_SEEDS, dtype=float)
        for s in range(1, N_SEEDS + 1):
            d = by_cond[c][s]
            vals = np.asarray(d["test_twr50"], dtype=float)
            require(vals.shape == (N_LAUNCHES,), f"Expected 32 launches in {c} s{s}")
            require(abs(vals.mean() - d["test_mean"]) < 1e-6, f"Mean mismatch in {c} s{s}")
            steps = vals * MOVES
            require(np.all(np.abs(steps - np.round(steps)) < 2e-4), f"Non-integer steps in {c} s{s}")
            require(np.all((steps >= 0) & (steps <= MOVES)), f"Steps out of range in {c} s{s}")
            arr[s - 1] = np.round(steps) * (100.0 / MOVES)
            v_arr[s - 1] = d["best_validation_twr50"] * 100.0
        pct[c] = arr
        val[c] = v_arr

    return pct, val


def planner_group(cond: str) -> tuple[str, str]:
    if cond in PLANNER_REFS:
        readings = "on" if cond in ("forecast_assumed", "forecast_measured") else "off"
        return ("reference" if cond in ("coast", "truth") else "forecast"), readings
    readings = "on" if cond.startswith("on/") else "off"
    base = cond.removeprefix("on/")
    if base.startswith(("levels:", "frames:", "grid:")):
        return f"structural_{base.split(':')[0]}", readings
    return f"error_{base.split('@')[0]}", readings


def learner_group(cond: str) -> str:
    if cond == "truth":
        return "reference"
    if cond == "persistence":
        return "shifted_weather"
    if cond.startswith(("levels:", "frames:", "grid:")):
        return f"structural_{cond.split(':')[0]}"
    return f"error_{cond.split('@')[0]}"


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def build_planner_csv(mpc: dict[str, np.ndarray]) -> dict[str, dict]:
    rng = np.random.default_rng(20261118)
    picks = rng.integers(0, N_LAUNCHES, size=(BOOT_DRAWS, N_LAUNCHES))
    truth_mean_by_seed = mpc["truth"].mean(axis=0)  # (32,)

    stats = {}
    csv_rows = []
    for cond in PLANNER_ORDER:
        vals = mpc[cond]  # (4, 32)
        date_means = vals.mean(axis=1)
        mean_pct = float(date_means.mean())
        mean_hours = mean_pct * 0.48
        grp, readings = planner_group(cond)

        if cond == "truth":
            dt_pp, dt_lo, dt_hi = 0.0, 0.0, 0.0
        else:
            diff = vals.mean(axis=0) - truth_mean_by_seed
            dt_pp = float(diff.mean())
            dt_lo, dt_hi = [float(x) for x in np.quantile(diff[picks].mean(axis=1), [0.025, 0.975])]

        if cond.startswith("on/"):
            base = cond.removeprefix("on/")
            diff_on = vals.mean(axis=0) - mpc[base].mean(axis=0)
            on_pp = float(diff_on.mean())
            on_lo, on_hi = [float(x) for x in np.quantile(diff_on[picks].mean(axis=1), [0.025, 0.975])]
        elif cond in ("forecast_assumed", "forecast_measured"):
            diff_on = vals.mean(axis=0) - mpc["forecast_blind"].mean(axis=0)
            on_pp = float(diff_on.mean())
            on_lo, on_hi = [float(x) for x in np.quantile(diff_on[picks].mean(axis=1), [0.025, 0.975])]
        else:
            on_pp = on_lo = on_hi = None

        stats[cond] = {
            "date_means": date_means,
            "mean_pct": mean_pct,
            "mean_hours": mean_hours,
            "dt_pp": dt_pp,
            "dt_lo": dt_lo,
            "dt_hi": dt_hi,
            "on_pp": on_pp,
            "on_lo": on_lo,
            "on_hi": on_hi,
        }
        csv_rows.append([
            cond, grp, readings, len(DATES), N_LAUNCHES, len(DATES) * N_LAUNCHES,
            *[f"{x:.6f}" for x in date_means],
            f"{mean_pct:.6f}", f"{mean_hours:.6f}",
            f"{dt_pp:.6f}" if cond != "truth" else "0.000000",
            f"{dt_lo:.6f}" if cond != "truth" else "",
            f"{dt_hi:.6f}" if cond != "truth" else "",
            f"{dt_pp * 0.48:.6f}" if cond != "truth" else "0.000000",
            f"{on_pp:.6f}" if on_pp is not None else "",
            f"{on_lo:.6f}" if on_lo is not None else "",
            f"{on_hi:.6f}" if on_hi is not None else "",
            f"{on_pp * 0.48:.6f}" if on_pp is not None else "",
        ])

    write_csv(
        HERE / "planner.csv",
        [
            "condition", "group", "readings", "n_dates", "n_launches_per_date", "total_flights",
            *[f"{d}_pct" for d in DATES], "mean_pct", "mean_hours",
            "diff_vs_truth_pp", "diff_vs_truth_ci_low_pp", "diff_vs_truth_ci_high_pp", "diff_vs_truth_hours",
            "readings_gain_pp", "readings_gain_ci_low_pp", "readings_gain_ci_high_pp", "readings_gain_hours",
        ],
        csv_rows,
    )
    return stats


def build_learner_csv(rl_pct: dict[str, np.ndarray], rl_val: dict[str, np.ndarray], mpc: dict[str, np.ndarray]) -> dict[str, dict]:
    rng = np.random.default_rng(20261120)
    sites = rng.integers(0, N_LAUNCHES, size=(BOOT_DRAWS, N_LAUNCHES, 1))
    runs = rng.integers(0, N_SEEDS, size=(BOOT_DRAWS, 1, N_SEEDS))
    ref_t = rl_pct["truth"].T  # (32, 5)
    jul_mpc_fm = mpc["forecast_measured"][1]  # (32,)

    stats = {}
    csv_rows = []
    for cond in LEARNER_ORDER:
        arr = rl_pct[cond]  # (5, 32)
        seed_means = arr.mean(axis=1)  # (5,)
        mean_pct = float(seed_means.mean())
        sd_pct = float(seed_means.std(ddof=1))
        min_pct, max_pct = float(seed_means.min()), float(seed_means.max())
        mean_hours = mean_pct * 0.48
        val_mean = float(rl_val[cond].mean())
        val_sd = float(rl_val[cond].std(ddof=1))

        if cond == "truth":
            d_pp = d_lo = d_hi = 0.0
        else:
            diff = arr.T - ref_t  # (32, 5)
            d_pp = float(diff.mean())
            d_lo, d_hi = [float(x) for x in np.quantile(diff[sites, runs].mean(axis=(1, 2)), [0.025, 0.975])]

        if cond == "truth":
            mpc_cond = "forecast_measured"
        elif cond == "persistence":
            mpc_cond = None
        else:
            mpc_cond = f"on/{cond}"

        if mpc_cond is not None:
            mpc_jul = mpc[mpc_cond][1]  # (32,)
            mpc_pct = float(mpc_jul.mean())
            dm = arr.T - mpc_jul[:, None]
            dm_pp = float(dm.mean())
            dm_lo, dm_hi = [float(x) for x in np.quantile(dm[sites, runs].mean(axis=(1, 2)), [0.025, 0.975])]
        else:
            mpc_pct = dm_pp = dm_lo = dm_hi = None

        stats[cond] = {
            "seed_means": seed_means,
            "mean_pct": mean_pct,
            "sd_pct": sd_pct,
            "min_pct": min_pct,
            "max_pct": max_pct,
            "mean_hours": mean_hours,
            "val_mean": val_mean,
            "val_sd": val_sd,
            "d_pp": d_pp,
            "d_lo": d_lo,
            "d_hi": d_hi,
            "mpc_cond": mpc_cond,
            "mpc_pct": mpc_pct,
            "dm_pp": dm_pp,
            "dm_lo": dm_lo,
            "dm_hi": dm_hi,
        }
        csv_rows.append([
            cond, learner_group(cond), DATES[1], N_LAUNCHES, N_SEEDS, N_LAUNCHES * N_SEEDS,
            *[f"{x:.6f}" for x in seed_means],
            f"{mean_pct:.6f}", f"{sd_pct:.6f}", f"{min_pct:.6f}", f"{max_pct:.6f}", f"{mean_hours:.6f}",
            f"{val_mean:.6f}", f"{val_sd:.6f}",
            f"{d_pp:.6f}" if cond != "truth" else "0.000000",
            f"{d_lo:.6f}" if cond != "truth" else "",
            f"{d_hi:.6f}" if cond != "truth" else "",
            f"{d_pp * 0.48:.6f}" if cond != "truth" else "0.000000",
            mpc_cond or "",
            f"{mpc_pct:.6f}" if mpc_pct is not None else "",
            f"{dm_pp:.6f}" if dm_pp is not None else "",
            f"{dm_lo:.6f}" if dm_lo is not None else "",
            f"{dm_hi:.6f}" if dm_hi is not None else "",
        ])

    # Verify July QR-DQN truth vs July MPC forecast_measured explicitly
    diff_ref = rl_pct["truth"].T - jul_mpc_fm[:, None]
    require(abs(diff_ref.mean() - stats["truth"]["dm_pp"]) < 1e-6, "Reference MPC diff mismatch")

    write_csv(
        HERE / "learner.csv",
        [
            "condition", "group", "date", "n_launches", "n_seeds", "total_flights",
            *[f"seed_{s}_pct" for s in range(1, N_SEEDS + 1)],
            "mean_pct", "seed_sd_pct", "seed_min_pct", "seed_max_pct", "mean_hours",
            "best_val_mean_pct", "best_val_sd_pct",
            "diff_vs_18L_pp", "diff_vs_18L_ci_low_pp", "diff_vs_18L_ci_high_pp", "diff_vs_18L_hours",
            "jul_mpc_on_condition", "jul_mpc_on_pct",
            "learner_minus_jul_mpc_pp", "learner_minus_jul_mpc_ci_low_pp", "learner_minus_jul_mpc_ci_high_pp",
        ],
        csv_rows,
    )
    return stats


def fmt_tex_name(cond: str) -> str:
    return cond.replace("_", r"\_")


def fmt_ci(val: float, lo: float, hi: float) -> str:
    return rf"${val:+.1f}\;[{lo:+.1f}, {hi:+.1f}]$"


def planner_row(cond: str, s: dict) -> str:
    dates_str = " & ".join(f"{x:.1f}" for x in s["date_means"])
    diff_str = "Reference" if cond == "truth" else fmt_ci(s["dt_pp"], s["dt_lo"], s["dt_hi"])
    gain_str = "---" if s["on_pp"] is None else f"${s['on_pp']:+.1f}$"
    return (
        f"\\texttt{{{fmt_tex_name(cond)}}} & {dates_str} & {s['mean_pct']:.1f} & "
        f"{s['mean_hours']:.1f} & {diff_str} & {gain_str} \\\\"
    )


def build_appendix_tex(p_stats: dict[str, dict], l_stats: dict[str, dict]) -> None:
    fm_vs_fb = p_stats["forecast_measured"]
    lines = [
        r"% Auto-generated by paper/fidelity/build.py. Include via \input{fidelity/appendix.tex}.",
        r"\section{Complete fidelity results}\label{app:fidelity}",
        r"",
        r"This appendix reports raw time within 50 km (\textsc{twr50}, \% of 960 three-minute moves per 48-hour flight) across all 73 planner (\textsc{mpc}) conditions and all 36 learner (\textsc{qr-dqn}) conditions from the November 2026 fidelity sweeps.",
        r"",
        r"\paragraph{Separate protocols and counts.}",
        r"All flights take place in hourly $2^\circ$ \textsc{era5} winds across 18 altitude levels (14.33--20.22\,km) with tropical launches in $10^\circ\text{S}$--$10^\circ\text{N}$, a $1.1\text{\,km}/3\text{\,h}$ climb limit, and hour-zero starts.",
        r"The \textbf{planner sweep} evaluates 73 conditions on four 240-hour windows (16 Apr, 16 Jul, 16 Sep, 16 Oct 2021) $\times$ 32 paired launch seeds (0--31), yielding $73 \times 4 \times 32 = 9{,}344$ deduplicated flights (collapsed from 9{,}856 source rows after verifying identical \texttt{coast} and \texttt{truth} repeats).",
        r"The \textbf{learner sweep} trains \textsc{qr-dqn} (two 256-unit hidden layers, learning rate $5\times 10^{-5}$, 40M transitions, best-on-validation checkpoint over 64 validation launches) on 2021-07-16 for five training seeds (1--5) per condition and tests each policy on the 32 July launch seeds, yielding $36 \times 5 = 180$ policies and $5{,}760$ test flights.",
        r"Keep these November 2026 sweeps separate from the December 2026 BalloonGym reruns (\texttt{pilot} and \texttt{transfer}, commit \texttt{3fa87ae}), which used staggered start hours (25--174) in August--October and strict $<50\text{\,km}$ arrival scoring.",
        r"",
        r"\paragraph{Forecast errors versus training winds.}",
        r"In the planner sweep, the balloon always flies in true 18-level wind while only the 12-hour \textsc{mpc} prior (\texttt{copied}) and belief change during flight: without readings, \textsc{mpc} treats the degraded wind as exact; under \texttt{on/}, \textsc{mpc} updates that prior every 18 minutes using onboard readings and a copy-specific 8-week error kernel.",
        r"In the learner sweep, every policy is tested in the true 18-level July wind with the real day-old forecast and onboard readings (measured 8-week kernel, $\sigma = 5.01\text{\,m/s}$); what changes across the 36 conditions is only the \emph{training and validation simulator wind} (\texttt{sim\_truth}), while the real July day-old forecast error (\texttt{truth} minus \texttt{forecast}) subtracted from \texttt{sim\_truth} is held fixed.",
        r"Accordingly, \texttt{simplex@x}, \texttt{gp\_ble@x}, \texttt{gp\_fitted@x}, and \texttt{persistence\_scaled@x} test sensitivity to forecast-error models during flight for \textsc{mpc}, whereas in \textsc{qr-dqn} they test sensitivity to perturbations of the training winds.",
        r"In \textsc{mpc}, adding readings with the measured kernel to a day-old forecast (\texttt{forecast\_measured} vs.\ \texttt{forecast\_blind}) gains "
        + rf"${fm_vs_fb['on_pp']:+.1f}$ percentage points ($+{fm_vs_fb['on_pp'] * 0.48:.2f}$\,h, 95\% CI $[{fm_vs_fb['on_lo']:+.1f}, {fm_vs_fb['on_hi']:+.1f}]$), yet remains ${fm_vs_fb['dt_pp']:.1f}$\,pp below planning on the true wind.",
        r"",
        r"\paragraph{Missing and excluded data.}",
        r"Three gaps apply when reading Tables~\ref{tab:fidelity-planner-struct}--\ref{tab:fidelity-learner}:",
        r"(1)~\texttt{2021-08-16} is absent from the four-date planner tables because August helped fit the 8-week error covariance kernels;",
        r"(2)~July-only \textsc{mpc} ablation arms in raw logs---\texttt{climb=2} (7 conditions), \texttt{horizon=6/24\,h} (12), \texttt{base} error shapes (\texttt{offset}, \texttt{offset\_altitude}, \texttt{random}, \texttt{random\_altitude}, \texttt{persistence}), 3\,h \texttt{greedy} (\textsc{twr50} 27.1\%), \texttt{reach} (12), and \texttt{gap} (8)---are excluded from \texttt{twr50.csv};",
        r"(3)~33 of 36 \textsc{qr-dqn} conditions have July-only evaluation (only \texttt{levels:2}, \texttt{levels:6}, and \texttt{18}/\texttt{truth} were rerun on August--October in the December transfer experiment), \textsc{qr-dqn} has no \texttt{coast}, readings-off, or perfect-wind oracle sweep, \texttt{sweep/persistence-s1..5} (29.7\%) is omitted by \texttt{score\_fidelity\_on.py}, and setup~A (\texttt{r2-A1..5}, mean 33.5\% test, 31.0\% validation) was not selected over setup~C (31.5\% test, 31.5\% validation).",
        r"",
        # Table 1: Planner refs, forecasts, structural coarsenings
        r"\begin{table}[htbp]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Planner (\textsc{mpc}) raw \textsc{twr50} (\%) across four 2021 windows: references, day-old forecasts, and structural coarsenings (33 of 73 conditions; 32 paired launches per date, hour-zero starts). \texttt{On$-$Off} gives the paired gain from onboard readings (relative to \texttt{forecast\_blind} for \texttt{forecast\_assumed/measured}, and to the matching readings-off condition for \texttt{on/}). Intervals are 95\% paired bootstraps over the 32 launch seeds.}",
        r"\label{tab:fidelity-planner-struct}",
        r"\begin{tabular}{@{}lrrrrrrlr@{}}",
        r"\toprule",
        r"Condition & Apr & Jul & Sep & Oct & Mean & Hrs & $\Delta$ vs.\ \texttt{truth} [95\% CI] & \texttt{On$-$Off} \\",
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\emph{References and day-old forecasts}} \\",
    ]
    for c in PLANNER_REFS:
        lines.append(planner_row(c, p_stats[c]))
    lines.extend([
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\emph{Structural coarsenings, readings off}} \\",
    ])
    for c in STRUCT_COPIES:
        lines.append(planner_row(c, p_stats[c]))
    lines.extend([
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\emph{Structural coarsenings, readings on (copy-specific 8-week kernels)}} \\",
    ])
    for c in STRUCT_COPIES:
        lines.append(planner_row("on/" + c, p_stats["on/" + c]))
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"",
        # Table 2: Planner error models
        r"\begin{table}[htbp]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Planner (\textsc{mpc}) raw \textsc{twr50} (\%) across four 2021 windows: synthetic and scaled forecast error models (40 of 73 conditions; 32 paired launches per date). Error sizes are \textsc{rms} per component (m/s) in $10^\circ\text{S}$--$10^\circ\text{N}$. \texttt{On$-$Off} pairs each \texttt{on/} condition with its readings-off counterpart.}",
        r"\label{tab:fidelity-planner-err}",
        r"\begin{tabular}{@{}lrrrrrrlr@{}}",
        r"\toprule",
        r"Condition & Apr & Jul & Sep & Oct & Mean & Hrs & $\Delta$ vs.\ \texttt{truth} [95\% CI] & \texttt{On$-$Off} \\",
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\emph{Forecast error models, readings off}} \\",
    ])
    for c in ERROR_COPIES:
        lines.append(planner_row(c, p_stats[c]))
    lines.extend([
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\emph{Forecast error models, readings on (copy-specific 8-week kernels)}} \\",
    ])
    for c in ERROR_COPIES:
        lines.append(planner_row("on/" + c, p_stats["on/" + c]))
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"",
        # Table 3: Learner
        r"\begin{table}[htbp]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Learner (\textsc{qr-dqn}) raw \textsc{twr50} (\%) on July 2021 across all 36 training-wind conditions (5 training seeds $\times$ 32 test launches, hour-zero starts). Every policy trains in the listed simulator wind with the fixed real July day-old error subtracted and tests in true 18-level July wind with onboard readings. \textsc{sd} and Range summarize the five training seeds; Val is mean best-validation \textsc{twr50} inside the training simulator. $\Delta$ vs.\ \texttt{18L} gives the paired 95\% bootstrap interval over 32 launches $\times$ 5 seeds. \textsc{mpc}(on) shows July \textsc{mpc} with readings on for reference (\texttt{forecast\_measured} for \texttt{truth}; matching \texttt{on/} copy otherwise).}",
        r"\label{tab:fidelity-learner}",
        r"\begin{tabular}{@{}lrrrrrlr@{}}",
        r"\toprule",
        r"Training wind & Mean & \textsc{sd} & Seed range & Hrs & Val & $\Delta$ vs.\ \texttt{18L} [95\% CI] & \textsc{mpc}(on) \\",
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\emph{Reference (18-level ERA5, \texttt{r2-C1..5}) and shifted day-old training wind}} \\",
    ])

    def learner_row(cond: str) -> str:
        s = l_stats[cond]
        name = r"\texttt{truth} (18L)" if cond == "truth" else rf"\texttt{{{fmt_tex_name(cond)}}}"
        rng_str = f"{s['min_pct']:.1f}--{s['max_pct']:.1f}"
        diff_str = "Reference" if cond == "truth" else fmt_ci(s["d_pp"], s["d_lo"], s["d_hi"])
        mpc_str = "---" if s["mpc_pct"] is None else f"{s['mpc_pct']:.1f}"
        return (
            f"{name} & {s['mean_pct']:.1f} & {s['sd_pct']:.1f} & {rng_str} & "
            f"{s['mean_hours']:.1f} & {s['val_mean']:.1f} & {diff_str} & {mpc_str} \\\\"
        )

    for c in ["truth", "persistence"]:
        lines.append(learner_row(c))
    lines.extend([
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\emph{Structural coarsenings of training wind}} \\",
    ])
    for c in STRUCT_COPIES:
        lines.append(learner_row(c))
    lines.extend([
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\emph{Training-wind perturbations (forecast-error process unchanged)}} \\",
    ])
    for c in ERROR_COPIES:
        lines.append(learner_row(c))
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    (HERE / "appendix.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    mpc = load_planner()
    rl_pct, rl_val = load_learner()
    p_stats = build_planner_csv(mpc)
    l_stats = build_learner_csv(rl_pct, rl_val, mpc)
    build_appendix_tex(p_stats, l_stats)
    print(f"Verified {len(p_stats)} planner conditions (9,344 flights) and {len(l_stats)} learner conditions (5,760 flights).")
    print(f"Wrote {HERE / 'planner.csv'}, {HERE / 'learner.csv'}, and {HERE / 'appendix.tex'}.")


if __name__ == "__main__":
    main()
