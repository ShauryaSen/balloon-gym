"""Time within 50 km (TWR50) on every wrong copy of the wind: MPC with readings off and on, and RL trained in the copy

    uv run scripts/plot_twr.py                      # figures/fidelity/twr-mpc.png and twr-mpc-rl.png

Plain TWR50, the field's own score (BLE, Pasetsky et al.): the share of the 48 h the balloon spends within 50 km of
its station, mean over the 32 test launches, with a 95% bootstrap interval over launches. Every flight is flown in
the true wind; what changes is the wind the controller plans on (MPC) or trained in (RL). The error-model panels show the real error (the wind 24 h
earlier, scaled) and BLE's simplex noise; the two GPs are left to the backup figures.
"""

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_fidelity_on import rows, twr

OFF, MPC, RL, COAST = "#9aa0a6", "#1a73e8", "#E69F00", "#5f6670"
SIZES = (0.5, 1, 2, 3.5, 5)


def interval(per_launch: np.ndarray, draws: int = 10_000) -> tuple[float, float, float]:
    picks = np.random.default_rng(0).integers(0, len(per_launch), (draws, len(per_launch)))
    low, high = np.percentile(per_launch[picks].mean(1), [2.5, 97.5])
    return float(per_launch.mean()), float(low), float(high)


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--out", default="figures/fidelity")
    a = ask.parse_args()
    sweep, errors = rows("results/rows-fidelity-2026-11-17.jsonl"), rows("results/rows-errors-2026-11-18.jsonl")
    readings, on = rows("results/rows-readings-2026-11-18.jsonl"), rows("results/rows-readings-on-2026-11-18.jsonl")
    base = [r for r in sweep if r["arm"] == "base" and r["climb_scale"] == 1.0 and r["horizon_hours"] == 12.0]

    def mpc_off(copy):
        name, _, size = copy.partition("@")
        if size:
            return twr(errors, lambda r: r["copy"] == name and abs(r["size"] - float(size)) < 1e-9)
        return twr(base, lambda r: r["controller"] == "mpc" and r["copy"] == name)

    runs = defaultdict(list)
    for path in glob.glob("results/qrdqn/sweep/*/test.json"):
        d = json.load(open(path))
        runs[d["copy"]].append(np.array(d["test_twr50"]))
    series = {"off": mpc_off, "on": lambda c: twr(on, lambda r: r["copy"] == c), "rl": lambda c: np.mean(runs[c], axis=0)}
    reference = {"mpc": twr(readings, lambda r: r["controller"] == "mpc" and r["copy"] == "truth").mean(),
                 "rl": np.mean([json.load(open(f"results/qrdqn/r2-C{i}/test.json"))["test_twr50"] for i in range(1, 6)]),
                 "coast": twr(readings, lambda r: r["controller"] == "coast").mean()}

    panels = [("Altitude levels kept (of 18)", [f"levels:{n}" for n in (10, 9, 6, 3, 2, 1)], ["10", "9", "6", "3", "2", "1"]),
              ("Hours between frames (truth: 1 h)", [f"frames:{k}" for k in (3, 6, 12, 24, "frozen")], ["3", "6", "12", "24", "frozen"]),
              ("Grid spacing (truth: 2°)", [f"grid:{k}" for k in (2, 4, 8)], ["4°", "8°", "16°"]),
              ("Real error: the wind 24 h earlier,\nscaled to each size", [f"persistence_scaled@{z:g}" for z in SIZES], [f"{z:g}" for z in SIZES]),
              ("BLE's simplex noise,\nscaled to each size", [f"simplex@{z:g}" for z in SIZES], [f"{z:g}" for z in SIZES])]
    lines = (("off", OFF, "MPC, readings off", "--"), ("on", MPC, "MPC, readings on", "-"), ("rl", RL, "RL trained in the copy", "-"))

    for name, keys in (("twr-mpc.png", ("off", "on")), ("twr-mpc-rl.png", ("off", "on", "rl"))):
        fig, axes = plt.subplots(1, 5, figsize=(19, 5), sharey=True, gridspec_kw={"width_ratios": [6, 5, 3, 5, 5]})
        for ax, (title, copies, labels) in zip(axes, panels):
            x = np.arange(len(copies))
            shown = [s for s in lines if s[0] in keys]
            for (key, colour, label, ls), dx in zip(shown, np.linspace(-0.08, 0.08, len(shown))):
                stats = [interval(series[key](c)) for c in copies]
                ax.errorbar(x + dx, [m for m, _, _ in stats], yerr=[[m - lo for m, lo, _ in stats], [hi - m for m, _, hi in stats]],
                            fmt="o" + ls, color=colour, lw=2.2, ms=6, elinewidth=1.1, label=label, alpha=0.8 if key == "off" else 1)
            ax.set_xticks(x, labels)
            ax.set_title(title, fontsize=11)
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylim(0, 0.52)
        for ax in axes[3:]:
            ax.set_xlabel("error size (m/s)")
        axes[0].set_ylabel("time within 50 km of the station (TWR50)", fontsize=11)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.0))
        who = "MPC" if "rl" not in keys else "MPC and RL"
        fig.suptitle(f"Time on station when the wind model is wrong: {who}", fontsize=14, fontweight="bold", x=0.01, ha="left")
        fig.text(0.01, 0.905, "Station keeping, 48 h, 32 launches, all flown in the true wind. Higher is better. Bars: 95% intervals over launches"
                 + (". RL: mean of 5 training seeds." if "rl" in keys else "."), fontsize=9.5, color="#555")
        fig.tight_layout(rect=(0, 0.07, 1, 0.9))
        fig.savefig(Path(a.out) / name, dpi=170)
        print(f"wrote {Path(a.out) / name}")
    print({k: round(float(v), 3) for k, v in reference.items()})


if __name__ == "__main__":
    main()
