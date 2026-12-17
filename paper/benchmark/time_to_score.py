"""Time to a stated 2021 validation score for v2 station keeping (ERA5 `limited` and `era5_1y` arms), from finished runs.

Reads only training curves (curve.jsonl validation rows on the 128 ERA5 2021 launches) and Slurm accounting. Nothing here
reads 2022. No training is run.

  # 1. on Unicorn (plain python3, no packages):
  ssh unicorn 'python3 - extract /share/dean/sps252/balloongym-transfer/v2/runs' < time_to_score.py > curves.json
  # 2. Slurm accounting of the final attempts and the preempted ones:
  ssh unicorn 'bash -lc "sacct -u sps252 --duplicates -X -P -S 2026-12-13 -j <raw ids> --format=JobID,JobIDRaw,State,Elapsed,ElapsedRaw,Start,End,NodeList,AllocTRES%70"' > sacct.psv
  # 3. locally: merge into time_to_score.json (the only input of step 4)
  python3 time_to_score.py build curves.json sacct.psv
  # 4. rebuild table and figure from the json
  python3 time_to_score.py report                  # writes time_to_score.md, .png, .pdf

Definitions. hours = validation_twr50 x 48 (hours within 50 km of 48), one evaluation every 640,000 transitions
(5,000 vector steps of 128 balloons), 63 evaluations. GPU minutes = the trainer's own `minutes` field in curve.jsonl:
wall-clock since the training loop started, compile and the periodic 2021 validation included. `minutes_no_val` removes
an estimate of the validation cost (per evaluation: the evaluation row's minutes jump minus the run's median
training-row jump), so it is derived, not logged. A threshold is "reached and kept" at the first evaluation from which
the curve stays at or above it at every later evaluation (63 points, so a resolution of 640,000 transitions).
"""
import json
import statistics
import sys
from pathlib import Path

ARMS = [("limited", "ERA5 limited (3 windows)", "#1f6feb"), ("era5_1y", "ERA5 1 y (24 windows)", "#e8710a")]
# Reference rows, 2021 validation, already measured: paper/sources/v2_test.md (planner rows) and v2_test_reference.json
# ["valid2021"] (per launch: mean of ticks/steps x 48 = 3.492, 12.471, 20.594; checked when this file was written).
REFERENCE = [("drift", "Drift (no control)", 3.49, "coast on 2021, v2_test_reference.json valid2021, EXPERIMENTS.md planner section"),
             ("planner", "Planner on day-old forecast + readings", 12.47, "v2_test.md reference row, 95% CI [10.59, 14.41]"),
             ("planner_truth", "Planner given the true wind", 20.59, "v2_test.md reference row, 95% CI [18.03, 23.18]")]
BLE_RATE = 23.2  # transitions/s, paper/benchmark/speed.md 2c, job 148011 (measured there, applied here: extrapolated)
HERE = Path(__file__).resolve().parent


def extract(root):
    out = []
    for run in sorted(Path(root).glob("full-*-s*")):
        if not (run / "trained.json").exists():
            continue
        manifest = json.loads((run / "manifest.json").read_text())
        if manifest["source"] not in {a for a, _, _ in ARMS}:
            continue
        rows = [json.loads(line) for line in (run / "curve.jsonl").open()]
        train_dt = [rows[i]["minutes"] - rows[i - 1]["minutes"] for i in range(1, len(rows))
                    if "validation_twr50" not in rows[i] and "validation_twr50" not in rows[i - 1]]
        dt = statistics.median(train_dt)
        val, cum = [], 0.0
        for i, r in enumerate(rows):
            if "validation_twr50" in r:
                cum += max(0.0, r["minutes"] - rows[i - 1]["minutes"] - dt)
                val.append([r["transitions"], r["validation_twr50"] * 48, r["minutes"], r["minutes"] - cum])
        out.append({"run": run.name, "arm": manifest["source"], "seed": manifest["seed"], "device": manifest.get("device"),
                    "steps": manifest["steps"], "evaluations": len(val), "median_train_row_minutes": dt,
                    "validation_minutes_total_estimate": cum, "final_logged_minutes": rows[-1]["minutes"],
                    "final_transitions": rows[-1]["transitions"], "val": val})
    json.dump(out, sys.stdout)


def build(curves_file, sacct_file):
    curves = json.loads(Path(curves_file).read_text())
    lines = [l.split("|") for l in Path(sacct_file).read_text().strip().splitlines()]
    head, rows = lines[0], [dict(zip(lines[0], l)) for l in lines[1:]]
    runs = []
    for c in curves:
        raw = c["run"].split("-s%d-" % c["seed"])[1].split("-")[0]
        mine = [r for r in rows if r["JobIDRaw"] == raw]
        final = [r for r in mine if r["State"] == "COMPLETED"]
        pre = [r for r in mine if r["State"] != "COMPLETED"]
        assert len(final) == 1, (c["run"], mine)
        f = final[0]
        gpu = f["AllocTRES"].split("gres/gpu:")[1].split("=")[0]
        runs.append(dict(c, job_array=f["JobID"], job_raw=raw, node=f["NodeList"], gpu=gpu, sacct_elapsed_s=int(f["ElapsedRaw"]),
                         preempted_attempts_excluded=[{"job": p["JobID"], "state": p["State"], "elapsed_s": int(p["ElapsedRaw"]),
                                                       "node": p["NodeList"], "gpu": p["AllocTRES"].split("gres/gpu:")[1].split("=")[0]}
                                                      for p in pre]))
    json.dump({"reference_2021": [{"key": k, "label": l, "hours": h, "source": s} for k, l, h, s in REFERENCE],
               "ble_transitions_per_s": BLE_RATE, "runs": runs},
              (HERE / "time_to_score.json").open("w"), indent=1)


def reach(curve, thr):
    """Index of the first evaluation from which `curve` stays >= thr to the end, or None."""
    k = None
    for i in range(len(curve) - 1, -1, -1):
        if curve[i] >= thr:
            k = i
        else:
            break
    return k


def mean(xs):
    return sum(xs) / len(xs)


def analyse(data):
    out = {}
    for arm, label, _ in ARMS:
        rs = sorted((r for r in data["runs"] if r["arm"] == arm), key=lambda r: r["seed"])
        T = [v[0] for v in rs[0]["val"]]
        assert all([v[0] for v in r["val"]] == T for r in rs)
        H = [[v[1] for v in r["val"]] for r in rs]
        M = [[v[2] for v in r["val"]] for r in rs]
        N = [[v[3] for v in r["val"]] for r in rs]
        n = len(T)
        mh = [mean([h[i] for h in H]) for i in range(n)]
        final_seed = [mean([v[1] for v in r["val"] if v[0] > 0.75 * r["steps"] * 128]) for r in rs]
        final = mean(final_seed)
        thr = [("planner", data["reference_2021"][1]["hours"], "planner on forecast + readings"),
               ("p90", 0.9 * final, "90 % of own final"), ("p95", 0.95 * final, "95 % of own final")]
        rows = []
        for key, t, desc in thr:
            k = reach(mh, t)
            ks = [reach(h, t) for h in H]
            row = {"key": key, "desc": desc, "threshold": t, "mean_index": k}
            if k is not None:
                tr = T[k]
                ada = [i for i, r in enumerate(rs) if "6000_ada" in r["gpu"]]
                row.update(transitions=tr, minutes_mean=mean([m[k] for m in M]), minutes_range=[min(m[k] for m in M), max(m[k] for m in M)],
                           minutes_ada_mean=mean([M[i][k] for i in ada]), minutes_ada_n=len(ada),
                           minutes_no_val_mean=mean([m[k] for m in N]), minutes_no_val_range=[min(m[k] for m in N), max(m[k] for m in N)],
                           ble_hours=tr / BLE_RATE / 3600, ble_days=tr / BLE_RATE / 86400)
            row["seed_transitions"] = [T[k] if k is not None else None for k in ks]
            row["seed_minutes"] = [M[i][k] if k is not None else None for i, k in enumerate(ks)]
            row["seed_minutes_no_val"] = [N[i][k] if k is not None else None for i, k in enumerate(ks)]
            rows.append(row)
        out[arm] = {"label": label, "seeds": [r["seed"] for r in rs], "T": T, "mean_h": mh,
                    "min_h": [min(h[i] for h in H) for i in range(n)], "max_h": [max(h[i] for h in H) for i in range(n)],
                    "mean_min": [mean([m[i] for m in M]) for i in range(n)], "mean_min_no_val": [mean([m[i] for m in N]) for i in range(n)],
                    "H": H, "M": M, "final": final, "final_seeds": final_seed, "rows": rows, "runs": rs}
    return out


def fmt_range(xs, f="{:.0f}"):
    xs = [x for x in xs if x is not None]
    return "n/a" if not xs else f.format(min(xs)) + "–" + f.format(max(xs)) if min(xs) != max(xs) else f.format(xs[0])


def report():
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads((HERE / "time_to_score.json").read_text())
    res = analyse(data)
    ref = {r["key"]: r for r in data["reference_2021"]}

    # ---- figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True, sharey=True)
    styles = {"drift": ("#8c8c8c", ":"), "planner": ("#2da44e", "--"), "planner_truth": ("#6e40c9", "--")}
    for ax, xkey, xlabel, scale in ((axes[0], "T", "Training transitions (millions, log scale)", 1e-6),
                                    (axes[1], "mean_min", "GPU minutes (log scale; validation included; mean of 5 seeds)", 1)):
        for arm, label, color in ARMS:
            a = res[arm]
            x = [v * scale for v in a[xkey]]
            ax.fill_between(x, a["min_h"], a["max_h"], color=color, alpha=0.18, lw=0)
            ax.plot(x, a["mean_h"], color=color, lw=1.8, label=f"{label}: mean, min–max of 5 seeds")
        for key, (color, ls) in styles.items():
            ax.axhline(ref[key]["hours"], color=color, ls=ls, lw=1.2)
            ax.text(0.99, ref[key]["hours"] + 0.25, f"{ref[key]['label']} {ref[key]['hours']:.2f} h", transform=ax.get_yaxis_transform(),
                    ha="right", va="bottom", fontsize=7.5, color=color)
        # where the limited-arm mean first reaches the planner and stays above
        row = res["limited"]["rows"][0]
        if row["mean_index"] is not None:
            xp = (row["transitions"] * scale) if xkey == "T" else row["minutes_mean"]
            ax.plot([xp], [res["limited"]["mean_h"][row["mean_index"]]], "o", color="#1f6feb", ms=5, zorder=4)
            ax.annotate("limited-arm mean first reaches\nand keeps the planner level", (xp, res["limited"]["mean_h"][row["mean_index"]]),
                        xytext=(xp * 1.6, 7.5), fontsize=7.5, arrowprops={"arrowstyle": "-", "color": "#8c8c8c", "lw": 0.7})
        ax.set_xlabel(xlabel, fontsize=8.5)
        ax.set_xscale("log")
        ax.set_xticks([0.64, 1, 2, 5, 10, 20, 40] if xkey == "T" else [2, 3, 5, 10, 20, 30, 60])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.minorticks_off()
        ax.grid(color="#eeeeee")
    axes[0].set_ylabel("2021 validation hours within 50 km (of 48)")
    axes[0].legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.42))
    axes[0].set_title("(a) against transitions", fontsize=10)
    axes[1].set_title("(b) against GPU wall-clock (seed 5 on an RTX A6000, others on an RTX 6000 Ada)", fontsize=9)
    fig.suptitle("Station keeping, QR-DQN setup C, 128 balloons: 2021 validation score during training (measured)", fontsize=10)
    fig.savefig(HERE / "time_to_score.png", dpi=200)
    fig.savefig(HERE / "time_to_score.pdf")

    # ---- markdown
    L = ["# Time to a stated score (v2 station keeping, QR-DQN setup C)", "",
         "Built from logs of runs that had already finished (training array 4899, Dec 15 2026, lab cluster `unicorn`): no new",
         "training, no GPU. **2021 validation only** (the 128 ERA5 2021 launches the trainer scored during training); no 2022",
         "score is used or plotted. Hours = validation TWR50 × 48. Everything is **measured** unless labelled",
         "**extrapolated, not run**. Built by `time_to_score.py` from `time_to_score.json`; figure `time_to_score.png` / `.pdf`.", "",
         "![time to score](time_to_score.png)", "",
         "## How the wall-clock was derived", "",
         "- Each run's `curve.jsonl` logs `minutes` with every row: wall-clock since the training loop started, so it **includes the",
         "  JIT compile and the 63 periodic 2021 validations** (every 640,000 transitions). The row at a validation carries a jump of",
         "  about 0.20 min against 0.005 min for an ordinary row (run 4955; the medians are in the json), so validation is part of the logged time. `minutes_no_val` in the",
         "  json removes an *estimate* of that cost (jump minus the run's median ordinary-row jump, summed): derived, not logged."]
    tot = [r["validation_minutes_total_estimate"] for a in res.values() for r in a["runs"]]
    L.append(f"  Estimated validation share: {min(tot):.1f}–{max(tot):.1f} min per run, "
             f"{100 * min(r['validation_minutes_total_estimate'] / r['final_logged_minutes'] for a in res.values() for r in a['runs']):.0f}–"
             f"{100 * max(r['validation_minutes_total_estimate'] / r['final_logged_minutes'] for a in res.values() for r in a['runs']):.0f} % of the logged run.")
    L += ["- Cross-check with Slurm (`sacct --duplicates`, JobIDRaw = the number in the run folder name): the logged minutes at 40M",
          "  transitions are 0.7–1.2 min below the job's elapsed time (process start-up and final saving), table below.",
          "- **Preempted attempts are excluded.** Jobs 5041 and 9873 each ran once on an RTX A6000, were preempted (23:12 and 48:19",
          "  of wall time) and restarted afresh (folders `-r1`); only the completed attempt's curve is used. The `-r1` curve starts from zero, so none of the",
          "  lost time enters the minutes.",
          "- **Hardware is mixed.** Seed 5 of both arms (jobs 15667, 15811) ran on an RTX A6000 (92 min); every other run on an",
          "  RTX 6000 Ada (57–68 min logged). The panel-(b) curve and the minutes columns therefore average over both; the table also gives",
          "  the mean over the RTX 6000 Ada runs alone (4 seeds). `speed.md`'s 59.8 min median is RTX 6000 Ada.", "",
          "| Arm | Run folder | Job (array_task) | GPU | node | logged min at 40M | Slurm elapsed (min) | est. validation (min) |", "|---|---|---|---|---|---|---|---|"]
    for arm, label, _ in ARMS:
        for r in res[arm]["runs"]:
            L.append(f"| {arm} | {r['run']} | {r['job_raw']} ({r['job_array']}) | {r['gpu'].replace('nvidia_', '').replace('_generation', '')} | {r['node']} | "
                     f"{r['final_logged_minutes']:.2f} | {r['sacct_elapsed_s'] / 60:.2f} | {r['validation_minutes_total_estimate']:.1f} |")
    pre = [(r["run"], p) for a in res.values() for r in a["runs"] for p in r["preempted_attempts_excluded"]]
    L.append("")
    L.append("Excluded preempted attempts: " + "; ".join(f"{run}: job {p['job']} {p['state'].lower()} after {p['elapsed_s'] // 60}:{p['elapsed_s'] % 60:02d} on {p['gpu'].replace('nvidia_', '')} ({p['node']})" for run, p in pre) + ".")
    L += ["", "## Reference lines (2021 validation, already measured, copied not recomputed)", "",
          "| Line | Hours of 48 | Source |", "|---|---|---|"]
    L += [f"| {r['label']} | {r['hours']:.2f} | {r['source']} |" for r in data["reference_2021"]]
    L += ["", "## Table: when the 5-seed mean reaches a score and stays there", "",
          "Rule: the first evaluation (one per 640,000 transitions) from which the 5-seed **mean** curve is at or above the threshold at",
          "every later evaluation. \"GPU min\" = the mean over the 5 seeds of each run's own logged minutes at that evaluation (range over",
          "seeds in brackets); \"Ada only\" = the same over the 4 RTX 6000 Ada runs; \"no val.\" = validation cost removed (estimate).",
          f"The last column is **extrapolated, not run**: the same number of transitions at BLE's measured {BLE_RATE} transitions/s",
          "(speed.md 2c, job 148011; one environment, 1 GPU + 4 busy cores, no validation time counted). It says nothing about whether BLE's trainer",
          "would learn as much per transition.", "",
          "| Arm | Threshold | Level (h) | Transitions (M) | GPU min, mean [range] | GPU min, Ada only | GPU min, no val., mean [range] | BLE at 23.2 transitions/s (extrapolated, not run) |",
          "|---|---|---|---|---|---|---|---|"]
    for arm, label, _ in ARMS:
        for row in res[arm]["rows"]:
            if row["mean_index"] is None:
                L.append(f"| {label} | {row['desc']} | {row['threshold']:.2f} | never stays above | n/a | n/a | n/a | n/a |")
                continue
            L.append(f"| {label} | {row['desc']} | {row['threshold']:.2f} | {row['transitions'] / 1e6:.2f} | {row['minutes_mean']:.1f} "
                     f"[{row['minutes_range'][0]:.1f}–{row['minutes_range'][1]:.1f}] | {row['minutes_ada_mean']:.1f} (n={row['minutes_ada_n']}) | "
                     f"{row['minutes_no_val_mean']:.1f} [{row['minutes_no_val_range'][0]:.1f}–{row['minutes_no_val_range'][1]:.1f}] | "
                     f"{row['ble_hours']:.1f} h ({row['ble_days']:.2f} days) |")
    L += ["", "Own final score per arm (the headline of `v2_validation.md`: mean over seeds of each run's last-quarter evaluations, 30M–40M): " +
          "; ".join(f"{res[a]['label']} {res[a]['final']:.2f} h (seeds " + ", ".join(f"{x:.2f}" for x in res[a]['final_seeds']) + ")" for a, _, _ in ARMS) + ".",
          "", "## Table: each seed on its own curve", "",
          "Each seed's first evaluation from which that seed's own curve stays at or above the threshold. Range over the seeds that do.", "",
          "| Arm | Threshold | Level (h) | Seeds that stay above | Transitions (M), range | GPU min, range | GPU min, no val., range |", "|---|---|---|---|---|---|---|"]
    for arm, label, _ in ARMS:
        for row in res[arm]["rows"]:
            ok = [t for t in row["seed_transitions"] if t is not None]
            L.append(f"| {label} | {row['desc']} | {row['threshold']:.2f} | {len(ok)} of {len(row['seed_transitions'])} | "
                     f"{fmt_range([t / 1e6 if t else None for t in row['seed_transitions']], '{:.2f}')} | "
                     f"{fmt_range(row['seed_minutes'], '{:.1f}')} | {fmt_range(row['seed_minutes_no_val'], '{:.1f}')} |")
    L += ["", "Per seed, first evaluation (M transitions) at which that seed stays at or above the threshold, in seed order 1–5:", ""]
    for arm, label, _ in ARMS:
        for row in res[arm]["rows"]:
            L.append(f"- {label}, {row['desc']} ({row['threshold']:.2f} h): " + ", ".join(
                "never" if t is None else f"{t / 1e6:.2f}" for t in row["seed_transitions"]))
    L += ["", "## Caveats", "",
          "- 2021 validation is the year the checkpoint was monitored on; a test-year number would need the 2022 scoring, which is not read here.",
          "  Nothing was selected on this figure.",
          "- The time axis is coarse (one evaluation per 640,000 transitions, about 1 min) and each point is the score on 128 launches, so a",
          "  threshold crossing is resolved to that step and noisy launches can move it by a few evaluations.",
          "- The mean-curve crossing is earlier than most seeds' own crossing at the 95 % level: averaging five seeds smooths the dips that",
          "  individual seeds keep having (second table). The first table is what the mean controller does, not what one run is guaranteed.",
          "- The planner is one controller and the 12.47 h is one score on the same 128 launches (95 % interval [10.59, 14.41]); the 90 %",
          "  threshold of the limited arm's own final score is 12.58 h, within 0.11 h of it.",
          "- GPU minutes mix two GPU types (seed 5 on an RTX A6000) and the cluster node load of the day; validation is included as logged.",
          "- The BLE column applies BLE's measured throughput to our transition counts. BLE's trainer was never run to these counts, uses",
          "  a different recipe and balloon model (see speed.md fairness notes), and no BLE score is implied.",
          "- Runs are the final attempts in `~/balloongym-transfer/v2/runs` (`/share/dean/sps252/balloongym-transfer/v2/runs`) with a `trained.json`."]
    (HERE / "time_to_score.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"extract": lambda: extract(sys.argv[2]), "build": lambda: build(*sys.argv[2:4]), "report": report}[cmd]()
