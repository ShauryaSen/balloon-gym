"""Control lost per copy: MPC with readings off, MPC with readings on, RL trained in the copy (2026-11-20)

    uv run scripts/plot_rl_vs_mpc.py --out figures/fidelity/rl-vs-mpc.png
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

OFF, MPC, RL = "#9aa0a6", "#1a73e8", "#E69F00"
SIZES = (0.5, 1, 2, 3.5, 5)
MODELS = ("simplex", "gp_ble", "gp_fitted", "persistence_scaled")


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("--mpc", default="results/readings-on-scores-2026-11-18.json")
    ask.add_argument("--rl", default="results/rl-fidelity-scores-2026-11-20.json")
    ask.add_argument("--out", default="figures/fidelity/rl-vs-mpc.png")
    a = ask.parse_args()
    mpc = {r["copy"]: r for r in json.load(open(a.mpc))}
    rl = json.load(open(a.rl))
    series = {"off": lambda c: mpc[c]["off"], "on": lambda c: mpc[c]["on"], "rl": lambda c: rl[c]["rl"]}
    styles = (("off", OFF, "MPC, readings off", "--"), ("on", MPC, "MPC, readings on", "-"), ("rl", RL, "RL trained in the copy", "-"))

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True, gridspec_kw={"width_ratios": [6, 5, 3, 5]})
    ladders = [("Altitude levels kept (of 18)", [f"levels:{n}" for n in (10, 9, 6, 3, 2, 1)], ["10", "9", "6", "3", "2", "1"]),
               ("Hours between frames (truth: 1 h)", [f"frames:{k}" for k in (3, 6, 12, 24, "frozen")], ["3", "6", "12", "24", "frozen"]),
               ("Grid spacing (truth: 2°)", [f"grid:{k}" for k in (2, 4, 8)], ["4°", "8°", "16°"])]
    for ax, (title, copies, labels) in zip(axes, ladders):
        x = np.arange(len(copies))
        for (key, colour, name, ls), dx in zip(styles, (-0.1, 0.0, 0.1)):
            s = [series[key](c) for c in copies]
            ax.errorbar(x + dx, [v["score"] for v in s], yerr=[[v["score"] - v["low"] for v in s], [v["high"] - v["score"] for v in s]],
                        fmt="o" + ls, color=colour, capsize=0, elinewidth=1.2, lw=2.2, ms=6, label=name, alpha=0.75 if key == "off" else 1)
        ax.set_xticks(x, labels)
        ax.set_title(title, fontsize=11)
    ax = axes[3]
    for key, colour, name, ls in styles:  # mean over the four error models, shaded from the lowest to the highest
        per = np.array([[series[key](f"{m}@{z:g}")["score"] for z in SIZES] for m in MODELS])
        ax.fill_between(SIZES, per.min(0), per.max(0), color=colour, alpha=0.15, lw=0)
        ax.plot(SIZES, per.mean(0), "o" + ls, color=colour, lw=2.2, ms=6, alpha=0.75 if key == "off" else 1)
    ax.set_xticks(SIZES, ["0.5", "1", "2", "3.5", "5"])
    ax.set_xlabel("error size (m/s)")
    ax.set_title("Forecast error (4 models; band = their range)", fontsize=11)
    axes[0].set_ylabel("control lost\n(0 = nothing lost, 1 = no better than drifting)")
    for ax in axes:
        ax.axhline(0, color="black", lw=0.6)
        ax.axhline(1, color="black", lw=0.4, ls=":")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(-0.12, 1.08)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9.5)
    fig.suptitle("How much control a wrong wind model costs: MPC vs RL", fontsize=14, fontweight="bold", x=0.01, ha="left", y=0.99)
    fig.text(0.01, 0.905, "Station keeping, 32 launches. MPC plans on the copy; RL trains in the copy and flies the real wind. "
             "Bars: 95% intervals over launches. RL: mean of 5 training seeds.", fontsize=9.5, color="#555")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(a.out, dpi=170)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
