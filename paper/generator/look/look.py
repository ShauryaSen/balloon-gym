"""Side-by-side pictures of one moment of wind: ERA5, original cBottle, tuned cBottle.

Run on Unicorn from ~/balloongym-transfer:  python look.py OUT_DIR
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
era = np.load("records/era5_train/era5_tropics_2019-07_l18_6h.npz")
print({k: era[k].shape for k in era.files})
src = {"cBottle original": np.load("cbottle/original/2019-07-16.npz"),
       "cBottle tuned (ours)": np.load("cbottle/tuned/2019-07-16.npz")}
tuned = src["cBottle tuned (ours)"]
alt, lat, lon = tuned["altitude_km"], tuned["latitude"], tuned["longitude"]
hour = 120
t_gen = int(np.argmin(np.abs(tuned["hours"] - hour)))
# ERA5 month record: find the time axis and the frame for July 16 + 120 h.
if "hours" in era.files:
    eh = era["hours"]
    t_era = int(np.argmin(np.abs(eh - (15 * 24 + hour)))) if eh.max() > 300 else int(np.argmin(np.abs(eh - hour)))
else:
    t_era = (15 * 24 + hour) // 6
fields = {"ERA5 (historical), July 2019": (era["u"][t_era].astype(float), era["v"][t_era].astype(float))}
for name, z in src.items():
    fields[name] = (z["u"][t_gen].astype(float), z["v"][t_gen].astype(float))
for name, (u, v) in fields.items():
    assert u.shape == (18, 61, 360), (name, u.shape)

eq = np.abs(lat) <= 5
lev = int(np.argmin(np.abs(alt - 18.0)))
fig, ax = plt.subplots(3, 3, figsize=(15, 9.5), constrained_layout=True)
kw = dict(cmap="RdBu_r", vmin=-25, vmax=25, shading="auto")
for j, (name, (u, v)) in enumerate(fields.items()):
    m = ax[0, j].pcolormesh(lon, alt, u[:, eq].mean(1), **kw)
    ax[0, j].set_title(name + "\neast-west wind by height, 5S-5N", fontsize=11)
    ax[1, j].pcolormesh(lon, alt, v[:, eq].mean(1), cmap="PuOr_r", vmin=-8, vmax=8, shading="auto")
    ax[1, j].set_title("north-south wind by height, 5S-5N", fontsize=11)
    ax[2, j].pcolormesh(lon, lat, u[lev], **kw)
    ax[2, j].set_title(f"east-west wind map at {alt[lev]:.1f} km", fontsize=11)
    ax[2, j].set_xlabel("longitude")
    for i in (0, 1):
        ax[i, j].set_ylabel("height (km)")
    ax[2, j].set_ylabel("latitude")
fig.colorbar(m, ax=ax[0, :], label="m/s, red = blowing east, blue = west", shrink=0.8)
fig.colorbar(ax[1, 0].collections[0], ax=ax[1, :], label="m/s, orange = north, purple = south", shrink=0.8)
fig.colorbar(m, ax=ax[2, :], label="m/s", shrink=0.8)
fig.suptitle(f"One moment of weather, {hour} h after July 16 (generated weather is a new sample, so patterns need not line up)", fontsize=12)
fig.savefig(f"{out}/snapshot.png", dpi=110)

# Six single columns on the equator: wind direction a balloon gets at each height.
fig, ax = plt.subplots(1, 6, figsize=(15, 3.6), sharey=True, constrained_layout=True)
colors = {"ERA5 (historical), July 2019": "k", "cBottle original": "tab:orange", "cBottle tuned (ours)": "tab:blue"}
la = int(np.argmin(np.abs(lat)))
for a, lo in zip(ax, range(0, 360, 60)):
    for name, (u, v) in fields.items():
        a.plot(u[:, la, lo], alt, color=colors[name], label=name, lw=1.8)
    a.axvline(0, color="grey", lw=0.6)
    a.set_title(f"equator, {lo}E", fontsize=10)
    a.set_xlabel("east-west wind (m/s)")
ax[0].set_ylabel("height (km)")
ax[0].legend(fontsize=7, loc="lower left")
fig.suptitle("Six single columns of air. A line crossing zero means the balloon can pick east or west by changing height.", fontsize=11)
fig.savefig(f"{out}/columns.png", dpi=110)
print("ok", t_era, t_gen, alt[lev])
