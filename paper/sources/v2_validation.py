"""2021 validation hours for the v2 station-keeping rerun (equal 41,728 launches per arm), next to the v1/v1b pilot.

Reads only training curves (curve.jsonl validation rows on the 128 ERA5 2021 launches). Nothing here reads 2022.

  # on Unicorn (plain python3, no packages), once per experiment folder:
  ssh unicorn 'python3 - extract ~/balloongym-transfer/runs/v2' < v2_validation.py > v2_curves.json
  ssh unicorn 'python3 - extract ~/balloongym-transfer/runs/v1 ~/balloongym-transfer/runs/v1b' < v2_validation.py > pilot_curves.json
  # locally:
  python3 v2_validation.py report v2_curves.json pilot_curves.json      # writes v2_validation.md and .png

Hours = validation_twr50 x 48 (48-hour flights), averaged over the evaluations in the last quarter of training
(vector_steps > 0.75 x steps), per run. Mean and sample SD are across seeds.
"""
import json
import sys
from pathlib import Path

# Arms ordered by amount of real data behind the training weather (windows of ERA5; generators last, by windows).
ARMS = [
    ("limited", "ERA5 limited", "3 ERA5 windows (Jan, Apr, Jul 2019)"),
    ("era5_1y", "ERA5 1 y", "24 ERA5 windows, 2019"),
    ("era5_3y", "ERA5 3 y", "72 ERA5 windows, 2017-2019"),
    ("era5_6y", "ERA5 6 y", "144 ERA5 windows, 2014-2019"),
    ("archive", "ERA5 archive", "312 ERA5 windows, 2007-2019"),
    ("gp_fitted_24", "GP fitted 24", "24 draws, GP fitted to 2007-2019"),
    ("gp_fitted_312", "GP fitted 312", "312 draws, GP fitted to 2007-2019"),
    ("original", "cBottle original", "3 windows"),
    ("tuned", "cBottle tuned", "3 windows, pre-calibration"),
    ("cbottle_calibrated", "cBottle calibrated", "3 windows, calibrated level noise (fast-loop round 2 cal)"),
    ("cbottle_calibrated_24", "cBottle calibrated, 24 windows", "24 windows on era5_1y's 2019 dates, calibrated level noise"),
]


def extract(roots):
    out = []
    for root in map(Path, roots):
        for run in sorted(root.glob("full-*-s*")):
            if not (run / "trained.json").exists():
                continue
            manifest = json.loads((run / "manifest.json").read_text())
            rows = [json.loads(line) for line in (run / "curve.jsonl").open()]
            rows = [r for r in rows if "validation_twr50" in r]
            steps = manifest["steps"]
            tail = [r["validation_twr50"] * 48 for r in rows if r["vector_steps"] > 0.75 * steps]
            launches = sum(len(w["launch_seeds"]) for w in manifest["train"])
            out.append({"experiment": root.name, "run": run.name, "arm": manifest["source"], "seed": manifest["seed"],
                        "windows": len(manifest["train"]), "train_launches": launches, "steps": steps,
                        "device": manifest.get("device"), "evaluations_last_quarter": len(tail),
                        "hours_last_quarter": sum(tail) / len(tail),
                        "hours_last": rows[-1]["validation_twr50"] * 48,
                        "hours_best": max(r["validation_twr50"] for r in rows) * 48})
    json.dump(out, sys.stdout, indent=1)


def stats(values):
    n = len(values)
    mean = sum(values) / n
    sd = (sum((v - mean) ** 2 for v in values) / (n - 1)) ** 0.5 if n > 1 else float("nan")
    return mean, sd


def report(v2_file, pilot_file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    here = Path(__file__).resolve().parent
    v2 = [r for r in json.loads(Path(v2_file).read_text())]
    pilot = [r for r in json.loads(Path(pilot_file).read_text()) if r["experiment"] in ("v1", "v1b")]
    arms = list(ARMS) + [(a, a, "added arm") for a in sorted({r["arm"] for r in v2} - {a for a, _, _ in ARMS})]

    def by_arm(rows, arm):
        return sorted((r for r in rows if r["arm"] == arm), key=lambda r: r["seed"])

    lines = ["# v2 station keeping: 2021 validation hours",
             "",
             "Measured. Hours within 50 km per 48-hour flight on the 128 ERA5 2021 validation launches",
             "(`validation_twr50` x 48), averaged over the evaluations in the last quarter of training (30M-40M",
             "transitions, 17 evaluations), per run. Mean and sample SD across seeds. v2 gives every arm 41,728",
             "training launches (at least 128 per window); the v1/v1b pilot gave every arm 2,184 (728 per window at 3",
             "windows, 7 at 312). Everything else is identical. No 2022 data was read. Built by `v2_validation.py`.",
             "",
             "| Arm | Training weather | Windows | v2 seeds 1-5 (h) | v2 mean ± SD | Pilot seeds 1-5 (h) | Pilot mean ± SD | v2 - pilot |",
             "|---|---|---|---|---|---|---|---|"]
    fig, ax = plt.subplots(figsize=(10, 4.4), constrained_layout=True)
    for i, (arm, label, what) in enumerate(arms):
        new, old = by_arm(v2, arm), by_arm(pilot, arm)
        nv = [r["hours_last_quarter"] for r in new]
        ov = [r["hours_last_quarter"] for r in old]
        windows = (new or old or [{"windows": "?"}])[0]["windows"]
        cell = lambda vs: ", ".join(f"{v:.2f}" for v in vs) or "n/a"
        ms = lambda vs: "{:.2f} ± {:.2f}".format(*stats(vs)) if vs else "n/a"
        diff = f"{stats(nv)[0] - stats(ov)[0]:+.2f}" if nv and ov else "n/a"
        if new and len(new) < 5:
            what += f" ({len(new)} of 5 seeds done)"
        lines.append(f"| {label} | {what} | {windows} | {cell(nv)} | {ms(nv)} | {cell(ov)} | {ms(ov)} | {diff} |")
        ax.scatter([i + 0.12] * len(nv), nv, s=22, color="#1f6feb", zorder=3, label="v2 (41,728 launches)" if i == 0 else None)
        ax.scatter([i - 0.12] * len(ov), ov, s=22, facecolors="none", edgecolors="#8c8c8c", zorder=2,
                   label="pilot v1/v1b (2,184 launches)" if i == 0 else None)
        if nv:
            ax.hlines(stats(nv)[0], i + 0.0, i + 0.24, color="#1f6feb", lw=2)
        if ov:
            ax.hlines(stats(ov)[0], i - 0.24, i - 0.0, color="#8c8c8c", lw=2)
    ax.set_xticks(range(len(arms)), [f"{label.replace(' ', chr(10), 1).replace(', ', chr(10))}\n({(by_arm(v2, a) or by_arm(pilot, a) or [{'windows': '?'}])[0]['windows']})"
                                     for a, label, _ in arms], fontsize=8)
    ax.set_ylabel("2021 validation hours within 50 km\n(of 48, last quarter of training)")
    ax.axvline(4.5, color="#d0d0d0", lw=0.8)
    ax.grid(axis="y", color="#eeeeee")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Station keeping by training weather, one dot per seed (windows in brackets)", fontsize=10)
    fig.savefig(here / "v2_validation.png", dpi=200)
    runs = ["", "Runs (v2): " + ", ".join(f"{r['run']} ({r['device']}, {r['evaluations_last_quarter']} evals)" for r in v2),
            "", "Pilot runs: " + ", ".join(r["run"] for r in pilot)]
    (here / "v2_validation.md").write_text("\n".join(lines + runs) + "\n")


if __name__ == "__main__":
    {"extract": lambda: extract(sys.argv[2:]), "report": lambda: report(*sys.argv[2:4])}[sys.argv[1]]()
