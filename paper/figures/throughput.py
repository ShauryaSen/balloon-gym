"""Draw throughput.pdf: steps per second against the number of parallel balloons, with the CPU rates of Table 4.

    python paper/figures/throughput.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tables import throughput

BLUE, GRAY = "#2a6fb0", "#777777"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42})

steps, batches = throughput()
fig, ax = plt.subplots(figsize=(4.2, 2.6))
ax.plot(list(batches), list(batches.values()), "-o", color=BLUE, lw=1.5, ms=4, label="BalloonGym, 1 GPU")
ax.axhline(steps["BalloonGym (JAX)", "kinematic", "CPU"], color=BLUE, ls=":", lw=1.2, label="BalloonGym, 1 CPU core")
ax.axhline(steps["BLE", "powered", "CPU"], color=GRAY, ls="--", lw=1.2, label="BLE, 1 CPU core")
ax.set(xscale="log", yscale="log", xlabel="Parallel balloons", ylabel="Balloon steps per second", ylim=(20, 3e8))
ax.set_xticks(list(batches), [f"{b:,}" for b in batches])
ax.minorticks_off()
ax.grid(True, which="major", lw=0.3, color="#dddddd")
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(Path(__file__).with_suffix(".pdf"), metadata={"CreationDate": None})
