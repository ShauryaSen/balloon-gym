"""Training weather on fleet area coverage (fleet4): table, pre-registered check and figure from fleet_sources.json
(collected on Unicorn with fleet4/scripts/fleet4_collect.py). Writes fleet_sources.md and fleet_sources.png next to
this file. 2021 validation only; nothing here reads 2022.

    python paper/missions/fleet_sources.py
"""

import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
DATA = json.loads((HERE / "fleet_sources.json").read_text())
BASE = json.loads((HERE / "fleet_baselines.json").read_text())["area"]["2021"]  # fleet3: drift, steer, archive learned
ARMS = {  # name, windows, station keeping 2021 hours (v2_validation.md, 5-seed mean)
    "limited": ("ERA5 limited (2019)", 3, 13.98),
    "cbottle_calibrated": ("calibrated cBottle", 3, 13.30),
    "gp_fitted_24": ("fitted random wind", 24, 12.96),
    "original": ("cBottle original", 3, 8.11),
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"
DRIFT, STEER, LEARNED, REF = "#b0b0b0", "#257de0", "#f47230", "#9a9a9a"


def stats():
    s = {a: np.array(DATA["sources"][a]["best"]) for a in ARMS}
    pooled = float(np.sqrt(np.mean([v.var(ddof=1) for v in s.values()])))
    pairs = sorted(((abs(s[a].mean() - s[b].mean()), a, b) for a, b in itertools.combinations(ARMS, 2)), reverse=True)
    return s, pooled, pairs


def markdown() -> str:
    s, pooled, pairs = stats()
    src = DATA["sources"]
    fmt = lambda v: ", ".join(f"{x:.3f}" for x in v)
    out = [
        "# Training weather on fleet area coverage (fleet4, 2021 validation)",
        "",
        "Does the source of training weather change how well the learned fleet controller does on area coverage?",
        "Pre-registered in paper/EXPERIMENTS.md (\"Training weather on fleet area coverage · fleet4\") before any job ran.",
        "Weather is historical ERA5 reanalysis for scoring, not real flight. 2022 was not read or scored.",
        "",
        "![sources](fleet_sources.png)",
        "",
        "## Setup",
        "",
        "- Fleet3's code and settings unchanged; only the training files differ. Area coverage, pilot-default parameters",
        "  (assumed, not tuned): 4 balloons, 500 km disk, 48 h, 100 km footprint, 25 km cells.",
        "- Fleet PPO, 2,000 iterations of 64 fleet episodes, seeds 1–5 per source. The 3-window sources train on 39,936",
        "  launches (13,312 per window). Fitted random wind trains on 3,072 (128 per window, fleet3's per-window count). This",
        "  was amended before any result to keep within the GPU budget (ledger). So that arm also differs in launches per",
        "  window, a confound.",
        "- Score: time-mean share of the region covered on the 128 ERA5 2021 validation launches, best 2021 checkpoint",
        "  of 40 (fleet3's rule), re-scored in float64. All controllers fly the same launches.",
        "",
        "## Results (measured, 2021 validation, 128 launches)",
        "",
        "| Training weather | Windows × launches | Seeds 1–5 (best checkpoint) | Mean ± SD | Last checkpoint, mean ± SD | Mean of last 10 evals ± SD | Learned − steer, paired | Station keeping 2021 (h) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for a, (label, n, sk) in ARMS.items():
        b, last, late, ms = (np.array(src[a][k]) for k in ("best", "last", "late_mean", "minus_steer_paired"))
        per = src[a]["train_files"][0][2]
        out.append(f"| {label} | {n} × {per:,} | {fmt(b)} | {b.mean():.3f} ± {b.std(ddof=1):.3f} | {last.mean():.3f} ± {last.std(ddof=1):.3f} "
                   f"| {late.mean():.3f} ± {late.std(ddof=1):.3f} | {ms.mean():+.3f} | {sk:.2f} |")
    arch = np.array(BASE["learned"])
    out += [
        f"| *reference: ERA5 archive (fleet3)* | 312 × 128 | {fmt(arch)} | {arch.mean():.3f} ± {arch.std(ddof=1):.3f} | | | | 14.02 |",
        f"| drift (no control) | | | {DATA['drift']:.3f} | | | | |",
        f"| steer (hand-written) | | | {DATA['steer']:.3f} | | | | |",
        "",
        f"Per-seed best iteration: " + "; ".join(f"{ARMS[a][0]} {', '.join(str(i) for i in src[a]['best_iteration'])}" for a in ARMS) + ".",
        "",
        "## Pre-registered check",
        "",
        f"- Pooled seed SD (four sources, best checkpoint): {pooled:.4f}. Threshold = 2 × SD = {2 * pooled:.4f}.",
        "- Gaps between source means, largest first: " + "; ".join(
            f"{ARMS[a][0]} vs {ARMS[b][0]} {g:.4f}{' (exceeds)' if g > 2 * pooled else ''}" for g, a, b in pairs) + ".",
    ]
    order = sorted(ARMS, key=lambda a: -s[a].mean())
    sk_order = sorted(ARMS, key=lambda a: -ARMS[a][2])
    passed = [p for p in pairs if p[0] > 2 * pooled]
    out += [
        f"- Verdict rule: {'met' if passed else 'not met'} ({len(passed)} of 6 pairs exceed 2 × SD).",
        "- Ordering by fleet coverage: " + " > ".join(ARMS[a][0] for a in order) + ". Station keeping: "
        + " > ".join(ARMS[a][0] for a in sk_order) + f". {'Same' if order == sk_order else 'Different'} order.",
        "",
        "## Reproduce",
        "",
        "Cluster (Unicorn), snapshot `~/balloongym-transfer/fleet4` (fleet3 code byte-for-byte plus `scripts/fleet4_*` and `sets/`):",
        "",
        "```bash",
        "sbatch -p gpu,default_partition --requeue --array=1-4 --gres=gpu:nvidia_rtx_6000_ada_generation:1 \\",
        "  --cpus-per-task=10 --mem=40G --time=04:00:00 scripts/fleet4_seeds.sh   # tasks 1-3",
        "BG_MISSIONS=3072 sbatch --export=ALL ... --array=4 scripts/fleet4_seeds.sh   # gp_fitted_24, same flags",
        "sbatch -p default_partition --cpus-per-task=6 --mem=24G --time=02:00:00 scripts/fleet4_valid.sh",
        "python scripts/fleet4_collect.py ~/balloongym-transfer > fleet_sources.json",
        "```",
        "",
        "Locally: `python paper/missions/fleet_sources.py` writes this file and `fleet_sources.png` from `fleet_sources.json`",
        "(and fleet3's `fleet_baselines.json` for the archive reference). Runs: `/share/dean/sps252/balloongym-transfer/fleet4/runs`.",
        "",
    ]
    return "\n".join(out)


def figure(path: Path) -> None:
    s, pooled, _ = stats()
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, ax = plt.subplots(figsize=(7.6, 3.2), constrained_layout=True)
    labels = []
    for x, a in enumerate(ARMS):
        v = s[a]
        jitter = np.linspace(-0.16, 0.16, len(v))
        ax.scatter(x + jitter, v, s=30, color=LEARNED, edgecolor="white", linewidth=1.5, zorder=4)
        ax.plot([x - 0.28, x + 0.28], [v.mean()] * 2, color=TEXT, lw=1.5, zorder=5)
        labels.append(f"{ARMS[a][0]}\n{ARMS[a][1]} × {DATA['sources'][a]['train_files'][0][2]:,} launches\n(SK {ARMS[a][2]:.1f} h)")
    x = len(ARMS) + 0.3
    arch = np.array(BASE["learned"])
    ax.scatter(x + np.linspace(-0.16, 0.16, 5), arch, s=30, color=REF, edgecolor="white", linewidth=1.5, zorder=4)
    ax.plot([x - 0.28, x + 0.28], [arch.mean()] * 2, color=TEXT2, lw=1.5, zorder=5)
    labels.append("ERA5 archive\n312 × 128 launches\n(fleet3 ref.)")
    for name, style in (("steer", "-"), ("drift", ":")):
        ax.axhline(DATA[name], color=STEER if name == "steer" else DRIFT, ls=style, lw=1.2, zorder=2)
        ax.text(x + 0.45, DATA[name], f" {name} {DATA[name]:.3f}", va="bottom", ha="left", fontsize=7, color=TEXT2)
    ax.set_xticks(list(range(len(ARMS))) + [x], labels, fontsize=6.5)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.6, x + 1.2)
    ax.set_ylim(0.06, 0.12)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel("2021 coverage (time-mean share)")
    ax.set_title("Fleet area coverage by training weather (learned policy, best 2021 checkpoint)", fontsize=9, color=TEXT, loc="left")
    fig.text(0.01, -0.04, f"Dots: one per seed (5); line = mean. Pooled seed SD {pooled:.4f}. SK = station-keeping 2021 hours for the "
             "same source (v2). 128 ERA5 2021 validation launches; 2022 not read.", fontsize=6.5, color=TEXT2)
    fig.savefig(path, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    (HERE / "fleet_sources.md").write_text(markdown())
    figure(HERE / "fleet_sources.png")
    print((HERE / "fleet_sources.md").read_text())
