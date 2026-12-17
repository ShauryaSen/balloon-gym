"""Control lost per copy with readings off and on (2026-11-18)

    uv run scripts/plot_readings_on.py results/readings-on-scores-2026-11-18.json --out figures/fidelity/readings-on.png
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

OFF, ON = "#9aa0a6", "#1a73e8"


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("scores")
    ask.add_argument("--out", default="figures/fidelity/readings-on.png")
    a = ask.parse_args()
    rows = {r["copy"]: r for r in json.load(open(a.scores))}
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
    ladders = [("Altitude levels kept", [f"levels:{n}" for n in (10, 9, 6, 3, 2, 1)], ["10", "9", "6", "3", "2", "1"]),
               ("Hours between frames", [f"frames:{k}" for k in (3, 6, 12, 24, "frozen")], ["3", "6", "12", "24", "frozen"]),
               ("Grid spacing (degrees)", [f"grid:{k}" for k in (2, 4, 8)], ["4", "8", "16"])]
    for ax, (title, copies, labels) in zip(axes, ladders):
        x = np.arange(len(copies))
        for key, colour, dx, name in (("off", OFF, -0.08, "readings off"), ("on", ON, 0.08, "readings on")):
            s = [rows[c][key] for c in copies]
            ax.errorbar(x + dx, [v["score"] for v in s], yerr=[[v["score"] - v["low"] for v in s], [v["high"] - v["score"] for v in s]],
                        fmt="o-", color=colour, capsize=3, label=name)
        ax.set_xticks(x, labels)
        ax.set_title(title)
    ax = axes[3]
    sizes = (0.5, 1, 2, 3.5, 5)
    models = (("simplex", "o", "#E69F00"), ("gp_ble", "s", "#56B4E9"), ("gp_fitted", "^", "#009E73"), ("persistence_scaled", "D", "#CC79A7"))
    for model, marker, colour in models:  # one colour per model (Okabe-Ito, colour-blind safe); dashed off, solid on
        for key, ls, alpha in (("off", "--", 0.55), ("on", "-", 1.0)):
            ax.plot(sizes, [rows[f"{model}@{z:g}"][key]["score"] for z in sizes], ls, marker=marker, color=colour, ms=5, alpha=alpha,
                    label=f"{model.replace('_', ' ')}" if key == "on" else None)
    ax.plot([], [], "k-", label="readings on")
    ax.plot([], [], "k--", alpha=0.55, label="readings off")
    ax.set_xlabel("Error size (m/s RMS)")
    ax.set_title("Error models (dashed: off, solid: on)")
    ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("Control lost (0 none, 1 = coast)")
    axes[0].legend(loc="upper left")
    for ax in axes:
        ax.axhline(0, color="black", lw=0.6)
        ax.grid(alpha=0.3)
    fig.suptitle("MPC station keeping, 32 launches, 95% intervals", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
