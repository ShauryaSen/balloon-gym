"""Draw fidelity-transfer.pdf: station keeping in July 2021 as the training or planning winds lose detail.

    python paper/figures/fidelity-transfer.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tables import scores

PANELS = [
    ("Altitude levels", "levels", {10: "10", 9: "9", 6: "6", 3: "3", 2: "2", 1: "1"}),
    ("Time spacing", "hours", {3: "3 h", 6: "6 h", 12: "12 h", 24: "24 h", "frozen": "Frozen"}),
    ("Grid spacing", "degrees", {4: "4°", 8: "8°", 16: "16°"}),
]
CONTROLLERS = [
    ("mpc", "MPC without readings", "#667482", "s", "--"),
    ("mpc_measurements", "MPC with readings", "#235F96", "o", "-"),
    ("qrdqn", "QR-DQN", "#B44D13", "D", "-"),
]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 3, figsize=(6.45, 2.45), sharey=True, gridspec_kw={"width_ratios": [6, 5.6, 3.3]})
fig.subplots_adjust(top=.73, bottom=.13, left=.105, right=.978, wspace=.16)
draws = np.random.default_rng(0).integers(0, 32, (10000, 32))
for ax, (title, varied, settings) in zip(axes, PANELS, strict=True):
    for i, (controller, label, color, marker, style) in enumerate(CONTROLLERS):
        launches = 100 * np.array([scores("july_fidelity", controller=controller, varied=varied, setting=s).mean(axis=0)
                                   for s in settings])
        mean = launches.mean(axis=1)
        low, high = np.percentile(launches[:, draws].mean(axis=2), [2.5, 97.5], axis=1)
        ax.errorbar(np.arange(len(settings)) + .075 * (i - 1), mean, yerr=[mean - low, high - mean], label=label,
                    color=color, marker=marker, ms=3.5, ls=style, lw=1.35, elinewidth=.85, ecolor=color + "99")
    ax.set(ylim=(0, 55), xticks=range(len(settings)), xticklabels=settings.values(), xlim=(-.38, len(settings) - .45))
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", lw=.4, color="#CFD5D9")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=4, labelsize=8)
axes[0].set_yticks(range(0, 51, 10))
axes[0].set_ylabel("Time within 50 km (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=9, frameon=False)
fig.savefig(Path(__file__).with_suffix(".pdf"), metadata={"CreationDate": None})
