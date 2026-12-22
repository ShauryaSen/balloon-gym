"""Figures 2 and 3, drawn from the values reported in Tables 3, 6 and 7."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6})
BLUE, ORANGE, GRAY = "#2a6fb0", "#c8641e", "#777777"

# Figure 2: throughput against batch size (Table 3)
fig, ax = plt.subplots(figsize=(4.2, 2.6))
b = [128, 1024, 4096, 16384]
gpu = [0.34e6, 2.8e6, 11.0e6, 57.8e6]
ax.plot(b, gpu, "-o", color=BLUE, lw=1.5, ms=4, label="BalloonGym, 1 GPU")
ax.axhline(373345, color=BLUE, ls=":", lw=1.2, label="BalloonGym, 1 CPU core")
ax.axhline(68, color=GRAY, ls="--", lw=1.2, label="BLE, 1 CPU core")
ax.set(xscale="log", yscale="log", xlabel="Parallel balloons", ylabel="Balloon steps per second",
       ylim=(20, 3e8))
ax.set_xticks(b, ["128", "1,024", "4,096", "16,384"])
ax.minorticks_off()
ax.grid(True, which="major", lw=0.3, color="#dddddd")
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig("figures/throughput.pdf")

# Figure 3: wind layers (Table 6) and forecast error (Table 7)
fig, (a, c) = plt.subplots(1, 2, figsize=(6.0, 2.4))
layers = [2, 6, 18]
hours = [6.66, 10.02, 10.87]
lo = [13.57, 18.47, 22.30]; hi = [14.39, 22.13, 23.00]  # TWR50 range, % of 48 h
lo_h = [x * 0.48 for x in lo]; hi_h = [x * 0.48 for x in hi]
a.errorbar(layers, hours, yerr=[[h - l for h, l in zip(hours, lo_h)], [u - h for h, u in zip(hours, hi_h)]],
           fmt="-o", color=BLUE, lw=1.5, ms=4, capsize=2.5)
a.set(xscale="log", xlabel="Training wind layers", ylabel="Hours within 50 km")
a.set_xticks(layers, ["2", "6", "18"]); a.minorticks_off()
a.set_title("(a) Vertical resolution", fontsize=9)
err = [1.0, 3.2, 5.0, 5.7]
c.plot(err, [19.9, 15.6, 13.4, 11.7], "-o", color=BLUE, lw=1.5, ms=4, label="Planner")
c.errorbar(err, [15.3, 14.9, 14.1, 14.0], yerr=0.4, fmt="-s", color=ORANGE, lw=1.5, ms=4, capsize=2.5,
           label="QR-DQN")
c.set(xlabel="Forecast error per component (m/s)", ylabel="Hours within 50 km")
c.set_title("(b) Forecast error", fontsize=9)
c.legend(frameon=False, fontsize=8)
for x in (a, c):
    x.grid(True, lw=0.3, color="#dddddd")
fig.tight_layout()
fig.savefig("figures/studies.pdf")
