"""loon1 cross-check: is the benchmark's ERA5 copy (the pool: HEALPix-regridded, 1 deg, 6-hourly, float16) farther
from Loon than ERA5 itself? Reads native ERA5 (ARCO, 0.25 deg, hourly, model levels 49-66, anonymous public bucket)
at the same Loon samples measure.py used in one pool window, and writes both.

    python arco_check.py PARTS_DIR WINDOW_INDEX OUT_DIR

Interpolation as in the simulator: linear in time between hours, in altitude (the records' standard-atmosphere
altitude of each model level, era5.level_altitude_km), and bilinear in latitude and longitude.
Restartable: each hour's tropical slab is cached in OUT_DIR/cache-<w>/ until the window is done.
"""

import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from balloongym import era5  # noqa: E402  (copied unmodified from the repo, b0eb691)

LAT_BAND = 31.0


def main(parts_dir, w, out_dir):
    w = int(w)
    target = os.path.join(out_dir, f"arco-{w:03d}.npz")
    if os.path.exists(target):
        print("exists", target)
        return
    S = None
    for p in sorted(glob.glob(os.path.join(parts_dir, "part-*.npz"))):
        d = np.load(p)
        if d["s_window"].size and (d["s_window"] == w).any():
            m = d["s_window"] == w
            S = {k: d[k][m] for k in ["s_flight", "s_t", "s_lat", "s_lon", "s_p", "s_u", "s_v", "s_era_u", "s_era_v"]}
            break
    if S is None:
        print("no samples in window", w)
        return
    import xarray as xr

    src = xr.open_zarr(era5.ARCO_URL, consolidated=True, chunks=None, storage_options={"token": "anon"})
    lat_all = src["latitude"].values
    lat_idx = np.flatnonzero(np.abs(lat_all) <= LAT_BAND)
    lat = lat_all[lat_idx][::-1]  # ascending
    lon = np.append(src["longitude"].values, 360.0)
    alt_levels = np.array([era5.level_altitude_km(l) for l in era5.LEVELS])  # top-down
    order = np.argsort(alt_levels)
    alt = alt_levels[order]
    cache = os.path.join(out_dir, f"cache-{w:03d}")
    os.makedirs(cache, exist_ok=True)

    def slab(hour_s):
        path = os.path.join(cache, f"{hour_s}.npy")
        if os.path.exists(path):
            return np.load(path)
        when = np.datetime64(int(hour_s), "s").astype("datetime64[ns]")
        fr = src[["u_component_of_wind", "v_component_of_wind"]].sel(time=when, hybrid=list(era5.LEVELS)).isel(latitude=lat_idx).load()
        uv = np.stack([fr["u_component_of_wind"].values, fr["v_component_of_wind"].values], -1)  # (lev, lat, lon, 2)
        uv = uv[order][:, ::-1]  # ascending altitude, ascending latitude
        uv = np.concatenate([uv, uv[:, :, :1]], axis=2).astype(np.float32)  # wrap at 360
        np.save(path + ".tmp.npy", uv)
        os.replace(path + ".tmp.npy", path)
        return uv

    def bracket(axis, x):
        i = np.clip(np.searchsorted(axis, x) - 1, 0, len(axis) - 2)
        return i, np.clip((x - axis[i]) / (axis[i + 1] - axis[i]), 0, 1)

    t = S["s_t"]
    h0 = (t // 3600) * 3600
    wt = (t - h0) / 3600.0
    a_km = 11.0 + 6.3416 * np.log(22632.0 / (S["s_p"].astype(np.float64) * 100.0))
    ia, wa = bracket(alt, a_km)
    iy, wy = bracket(lat, S["s_lat"])
    ix, wx = bracket(lon, np.mod(S["s_lon"], 360.0))
    out = np.zeros((len(t), 2))
    for hour in np.unique(h0):
        sel = np.flatnonzero(h0 == hour)
        for dh, wgt in ((0, 1 - wt[sel]), (3600, wt[sel])):
            uv = slab(hour + dh)
            acc = np.zeros((len(sel), 2))
            for da, fa in ((0, 1 - wa[sel]), (1, wa[sel])):
                for dy, fy in ((0, 1 - wy[sel]), (1, wy[sel])):
                    for dx, fx in ((0, 1 - wx[sel]), (1, wx[sel])):
                        acc += (fa * fy * fx)[:, None] * uv[ia[sel] + da, iy[sel] + dy, ix[sel] + dx]
            out[sel] += wgt[:, None] * acc
        print(np.datetime64(int(hour), "s"), len(sel), flush=True)
    np.savez(target, **S, arco_u=out[:, 0], arco_v=out[:, 1], window=w)
    for f in glob.glob(os.path.join(cache, "*.npy")):
        os.remove(f)
    os.rmdir(cache)
    print("wrote", target)


if __name__ == "__main__":
    main(*sys.argv[1:4])
