"""Figure: the three BalloonGym missions, drawn from simulated flights in historical ERA5 winds (July 2021).

Reads tracks.npz (made by tracks.py) and writes missions.pdf and missions.png.
Run from the repo root: .venv/bin/python paper/suite/missions_figure.py
The flights shown were chosen as ones whose score is close to the controller's 2022 test mean, not the best.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

HERE = Path(__file__).parent
D = np.load(HERE / "tracks.npz")
STATION_SEED, FLEET_SEED = 4, 7
KM_PER_DEG = 111.32

INK, MUTED, GRID, SURFACE = "#1f1f1f", "#6b6b6b", "#d9d9d9", "#ffffff"
BLUE = "#257de0"
FLEET = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4, validated

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 7,
                     "axes.edgecolor": GRID, "axes.linewidth": 0.6, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "xtick.major.size": 2, "ytick.major.size": 2, "axes.titlesize": 8,
                     "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left", "pdf.fonttype": 42})


def get(seed, name, key):
    return D[f"{seed}/{name}/{key}"]


def local(lat, lon, lat0, lon0):
    """East and north km from (lat0, lon0), equirectangular; fine at these scales near the equator"""
    dlon = (np.asarray(lon) - lon0 + 180.0) % 360.0 - 180.0
    return dlon * KM_PER_DEG * np.cos(np.radians(lat0)), (np.asarray(lat) - lat0) * KM_PER_DEG


def tidy_map(ax, half):
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal")
    ax.set_xticks([-half / 2, 0, half / 2])
    ax.set_yticks([-half / 2, 0, half / 2])
    ax.tick_params(labelsize=6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)


def tidy_strip(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(0, 48)
    ax.set_xticks([0, 12, 24, 36, 48])
    ax.tick_params(labelsize=6)
    ax.set_xlabel("Hours after launch", fontsize=6)


fig = plt.figure(figsize=(5.5, 3.3))
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.42], hspace=0.36, wspace=0.32, left=0.07, right=0.99, top=0.94, bottom=0.12)
hours = np.arange(1, 961) * 0.05

# --- station keeping -------------------------------------------------------------------------------------------
lat0, lon0 = get(STATION_SEED, "station_mpc", "station")
x, y = local(get(STATION_SEED, "station_mpc", "lat"), get(STATION_SEED, "station_mpc", "lon"), lat0, lon0)
dx, dy = local(get(STATION_SEED, "station_drift", "lat"), get(STATION_SEED, "station_drift", "lon"), lat0, lon0)
inside = np.hypot(x, y) <= 50.0
ax = fig.add_subplot(gs[0, 0])
half = 50 * np.ceil(max(np.abs(x).max(), np.abs(y).max()) / 50 + 0.6)
ax.add_patch(Circle((0, 0), 50, facecolor="#e3effc", edgecolor=BLUE, linewidth=0.8, zorder=1))
ax.plot(dx, dy, color=MUTED, linewidth=1.0, linestyle=(0, (2, 1.5)))
ax.plot(x, y, color=BLUE, linewidth=1.4, solid_capstyle="round")
ax.plot(0, 0, marker="*", color=INK, markersize=7, markeredgecolor=SURFACE, markeredgewidth=0.6)
ax.annotate("50 km radius", (35, -35), xytext=(0.3 * half, 0.6 * half), fontsize=6, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
ex, ey = np.clip(dx[-1], -half + 20, half - 20), np.clip(dy[-1], -half + 20, half - 20)
ax.text(ex, ey, "drift", fontsize=6, color=MUTED, ha="center", va="bottom")
ax.text(x[-1], y[-1] + 0.04 * half, "planner", fontsize=6, color=BLUE, ha="center", va="bottom")
tidy_map(ax, half)
ax.set_ylabel("North (km)", fontsize=6)
ax.set_xlabel("East (km)", fontsize=6)
ax.set_title("Station keeping")

s = fig.add_subplot(gs[1, 0])
alt = get(STATION_SEED, "station_mpc", "alt")
s.fill_between(hours, 0, 1, where=inside, transform=s.get_xaxis_transform(), color=BLUE, alpha=0.12, linewidth=0, step="mid")
s.plot(hours, alt, color=BLUE, linewidth=1.0)
s.set_ylabel("Altitude (km)", fontsize=6)
tidy_strip(s)
s.text(0.99, 0.97, f"within 50 km {inside.mean():.0%}", transform=s.transAxes, ha="right", va="top", fontsize=6, color=INK)

# --- fleet area coverage -----------------------------------------------------------------------------------------
name = "area_steer"
lat0, lon0 = get(FLEET_SEED, name, "center")
la, lo = get(FLEET_SEED, name, "lat"), get(FLEET_SEED, name, "lon")
x, y = local(la, lo, lat0, lon0)
ax = fig.add_subplot(gs[0, 1])
half = 750
ax.add_patch(Circle((0, 0), 500, facecolor="none", edgecolor=INK, linewidth=0.8, linestyle=(0, (3, 2))))
snap = int(np.argmin(np.abs(hours - 24.0)))
for i in range(4):
    ax.add_patch(Circle((x[snap, i], y[snap, i]), 100, facecolor=FLEET[i], alpha=0.30, edgecolor=SURFACE, linewidth=1.0))
for i in range(4):
    sx, sy = local(get(FLEET_SEED, name, "start_lat")[i], get(FLEET_SEED, name, "start_lon")[i], lat0, lon0)
    ax.plot(x[:, i], y[:, i], color=FLEET[i], linewidth=1.0)
    ax.plot(sx, sy, marker="o", markersize=3.5, color=FLEET[i], markeredgecolor=SURFACE, markeredgewidth=0.6)
ax.text(0, 500 + 25, "region, 500 km", fontsize=6, color=INK, ha="center", va="bottom")
ax.text(0.02, 0.02, "discs: 100 km footprints at hour 24\ndots: launch", transform=ax.transAxes, fontsize=6, color=MUTED)
tidy_map(ax, half)
ax.set_xlabel("East (km)", fontsize=6)
ax.set_title("Fleet area coverage")

# coverage over time on the scorer's grid: 25 km cells inside the 500 km disk
g = np.arange(-500, 501, 25.0)
gx, gy = np.meshgrid(g, g)
keep = np.hypot(gx, gy) <= 500
gx, gy = gx[keep], gy[keep]
d = np.hypot(gx[None, None] - x[..., None], gy[None, None] - y[..., None])  # (T, N, cells)
covered = (d.min(axis=1) <= 100).mean(axis=1)
s = fig.add_subplot(gs[1, 1])
s.fill_between(hours, 0, covered * 100, color=FLEET[0], alpha=0.18, linewidth=0)
s.plot(hours, covered * 100, color=FLEET[0], linewidth=1.0)
s.set_ylim(0, max(20, covered.max() * 110))
s.set_ylabel("Region covered (%)", fontsize=6)
tidy_strip(s)
s.text(0.99, 0.97, f"mean {covered.mean():.1%}", transform=s.transAxes, ha="right", va="top", fontsize=6, color=INK)
assert abs(covered.mean() - float(get(FLEET_SEED, name, "score"))) < 0.02, (covered.mean(), get(FLEET_SEED, name, "score"))

# --- targeted observation ----------------------------------------------------------------------------------------
name = "targets_steer"
lat0, lon0 = get(FLEET_SEED, name, "center")
x, y = local(get(FLEET_SEED, name, "lat"), get(FLEET_SEED, name, "lon"), lat0, lon0)
sx, sy = local(get(FLEET_SEED, name, "site_lat"), get(FLEET_SEED, name, "site_lon"), lat0, lon0)
windows = get(FLEET_SEED, name, "windows")  # (sites, windows, 2) hours after launch
th = get(FLEET_SEED, name, "hours")
near = np.hypot(x[..., None] - sx, y[..., None] - sy) <= 50  # (T, N, sites)
done = np.zeros(windows.shape[:2], bool)
first = {}
for j in range(windows.shape[0]):
    for w in range(windows.shape[1]):
        a, b = windows[j, w]
        hit = near[(th >= a) & (th <= b), :, j]
        if hit.any():
            done[j, w] = True
            t_idx, i = np.argwhere(hit)[0]
            first[(j, w)] = (th[(th >= a) & (th <= b)][t_idx], i)
assert abs(done.mean() - float(get(FLEET_SEED, name, "score"))) < 1e-6, (done.mean(), get(FLEET_SEED, name, "score"))
labels = "ABCDEFGH"
ax = fig.add_subplot(gs[0, 2])
ax.add_patch(Circle((0, 0), 500, facecolor="none", edgecolor=INK, linewidth=0.8, linestyle=(0, (3, 2))))
for i in range(4):
    ax.plot(x[:, i], y[:, i], color=FLEET[i], linewidth=1.0)
for j in range(len(sx)):
    hit = done[j].any()
    ax.add_patch(Circle((sx[j], sy[j]), 50, facecolor=INK if hit else SURFACE, edgecolor=INK, linewidth=0.7, alpha=0.9 if hit else 1, zorder=3))
    ax.text(sx[j], sy[j], labels[j], fontsize=5.5, color=SURFACE if hit else INK, ha="center", va="center", zorder=4, fontweight="bold")
ax.text(0.02, 0.02, "filled: observed in an open window", transform=ax.transAxes, fontsize=6, color=MUTED)
tidy_map(ax, 750)
ax.set_xlabel("East (km)", fontsize=6)
ax.set_title("Targeted observation")

s = fig.add_subplot(gs[1, 2])
for j in range(windows.shape[0]):
    for w in range(windows.shape[1]):
        a, b = windows[j, w]
        s.barh(j, b - a, left=a, height=0.62, color=GRID, edgecolor=SURFACE, linewidth=0.6)
        if done[j, w]:
            t, i = first[(j, w)]
            s.plot(t, j, marker="o", markersize=3.2, color=FLEET[i], markeredgecolor=INK, markeredgewidth=0.4, zorder=3)
s.set_yticks(range(len(labels)))
s.set_yticklabels(labels, fontsize=5.5)
s.set_ylim(len(labels) - 0.4, -0.6)
s.set_ylabel("Site windows", fontsize=6)
tidy_strip(s)
s.spines["left"].set_visible(False)
s.tick_params(axis="y", length=0)

fig.savefig(HERE / "missions.pdf")
fig.savefig(HERE / "missions.png", dpi=220)
print(f"station {get(STATION_SEED, 'station_mpc', 'score'):.3f}, coverage {covered.mean():.3f}, observed {done.sum()}/{done.size}")
