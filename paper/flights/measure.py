"""loon1: ERA5 (the benchmark's archive pool) against real Loon flights. Writes per-sample and per-segment arrays.

    python measure.py ROWS.npz POOL_DIR OUT_DIR [--windows i:j]

ROWS.npz is prepare.py's output. POOL_DIR holds the 312 ten-day ERA5 windows (6-hourly, 1 deg, 18 levels). The wind
is read with the simulator's own code (balloongym.sim.wind.load_record / wind_at) and trajectories are flown with
balloongym.sim.dynamics.step, both copied unmodified from the repo (b0eb691) next to this script.

Writes OUT_DIR/part-<i>-<j>.npz (restartable: a finished part is skipped). summarize.py pools them.

Sample filter (fixed in the ledger before any error was computed):
    propeller_on == 0; velocity_u, velocity_v finite and |V| <= 100 m/s; 53.0 <= p <= 133.5 hPa; |lat| <= 30;
    |omega| <= 0.01 hPa/s; time inside a pool window. Part A thins to the first passing row per 10-min bin per flight.
Segment rule (B, amended after the smoke test, see the ledger): a segment starts on a row passing the sample filter
and continues while rows stay inside 53.0-133.5 hPa and |lat| <= 30 with no propeller and no gap over 30 min.
"""

import argparse
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # the stub balloongym package holding the repo's wind.py and dynamics.py, unmodified

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from balloongym.sim import dynamics  # noqa: E402
from balloongym.sim.wind import WindField, load_record, wind_at  # noqa: E402

jax.config.update("jax_enable_x64", False)

P_LO, P_HI = 53.0, 133.5
LAT_MAX = 30.0
OMEGA_MAX = 0.01
SPEED_MAX = 100.0
THIN_S = 600
GAP_MAX_S = 1800
STEP_S = 180  # the station-keeping task's 3-min step
SEG_EVERY_S = 24 * 3600
HORIZONS_H = (3, 6, 12, 24, 48)
WINDOW_H = 240.0
R_KM = 6371.0


def altitude_km(p_hpa):
    """The records' own pressure-altitude map (sim.degrade.pressure_pa inverse, era5.level_altitude_km)"""
    return 11.0 + 6.3416 * np.log(22632.0 / (np.asarray(p_hpa, np.float64) * 100.0))


def passes(d):
    speed = np.hypot(d["u"], d["v"])
    return ((d["prop"] == 0) & np.isfinite(speed) & (speed <= SPEED_MAX) & (d["p_hpa"] >= P_LO) & (d["p_hpa"] <= P_HI)
            & (np.abs(d["lat"]) <= LAT_MAX) & np.isfinite(d["omega"]) & (np.abs(d["omega"]) <= OMEGA_MAX))


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


@jax.jit
def _winds(field, lat, lon, alt, hours):
    return jax.vmap(lambda a, b, c, d: wind_at(field, a, b, c, d))(lat, lon, alt, hours)


def winds(field, lat, lon, alt, hours, block=65536):
    out = np.full((len(lat), 2), np.nan, np.float32)
    for s in range(0, len(lat), block):
        sl = slice(s, s + block)
        n = len(lat[sl])
        pad = block - n
        f = lambda a: jnp.asarray(np.pad(np.asarray(a, np.float32), (0, pad), mode="edge"))
        out[sl] = np.asarray(_winds(field, f(lat[sl]), f(np.mod(lon[sl], 360.0)), f(alt[sl]), f(hours[sl])))[:n]
    return out


N_STEPS = 48 * 3600 // STEP_S  # 960


@jax.jit
def _fly(field, lat0, lon0, alt_grid, hour0):
    """One shadow balloon per row: starts at the real position, altitude set to the real one at every 3-min step"""

    def one(la, lo, alts, h0):
        state = dynamics.State(la, lo % 360.0, alts[0], h0)
        climbs = alts[1:] - alts[:-1]
        visited = dynamics.rollout(field, state, climbs, STEP_S / 3600.0, 1)
        return visited.lat, visited.lon

    return jax.vmap(one)(lat0, lon0, alt_grid, hour0)


@jax.jit
def _fly_own(lat0, lon0, alt_grid, uv_grid):
    """The same advection code driven by Loon's own reported velocity (a constant-in-space field per balloon):
    checks units, signs and the integrator, not ERA5"""

    def one(la, lo, alts, uv):
        hours = jnp.arange(N_STEPS + 1, dtype=jnp.float32) * (STEP_S / 3600.0)
        field = WindField(hours, jnp.array([0.0, 100.0]), jnp.array([-90.0, 90.0]), jnp.array([0.0, 360.0]),
                          jnp.broadcast_to(uv[:, None, None, None, :], (N_STEPS + 1, 2, 2, 2, 2)))
        state = dynamics.State(la, lo % 360.0, alts[0], jnp.float32(0.0))
        visited = dynamics.rollout(field, state, alts[1:] - alts[:-1], STEP_S / 3600.0, 1)
        return visited.lat, visited.lon

    return jax.vmap(one)(lat0, lon0, alt_grid, uv_grid)


def pad_to(a, n):
    return np.concatenate([a, np.repeat(a[-1:], n - len(a), axis=0)]) if len(a) < n else a


def window_list(pool):
    paths = sorted(glob.glob(os.path.join(pool, "era5_tropics_*_l18_6h.npz")))
    starts = []
    for p in paths:
        with np.load(p) as r:
            starts.append(np.datetime64(str(r["start_time"]), "s").astype(np.int64))
    return paths, np.array(starts)


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("rows")
    ask.add_argument("pool")
    ask.add_argument("out")
    ask.add_argument("--windows", default=None, help="i:j slice of the sorted window list")
    a = ask.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paths, starts = window_list(a.pool)
    i0, i1 = (0, len(paths)) if a.windows is None else map(int, a.windows.split(":"))
    target = os.path.join(a.out, f"part-{i0:03d}-{i1:03d}.npz")
    if os.path.exists(target):
        print("exists", target)
        return
    d = dict(np.load(a.rows))
    ok = passes(d)
    # B's rule for continuing a segment: inside the band, no propeller (velocity and omega not needed; the shadow
    # balloon follows the real altitude whatever it does). A segment still starts only on a row passing `ok`.
    ok_b = ((d["prop"] == 0) & np.isfinite(d["lat"]) & np.isfinite(d["lon"]) & (d["p_hpa"] >= P_LO)
            & (d["p_hpa"] <= P_HI) & (np.abs(d["lat"]) <= LAT_MAX))
    t = d["t"]
    flight = d["flight"]
    samples = {k: [] for k in ["flight", "t", "lat", "lon", "p", "u", "v", "omega", "era_u", "era_v", "old_u", "old_v",
                               "window", "hours", "fd_u", "fd_v", "fd_dt"]}
    segs = {k: [] for k in ["flight", "window", "t0", "lat0", "lon0", "p0", "span_h", "sim_km", "real_km", "own_km",
                            "sim_out_lat"]}
    for w in range(i0, i1):
        t_clock = time.time()
        w0 = starts[w]
        inside = (t >= w0) & (t <= w0 + WINDOW_H * 3600)
        rows_w = np.flatnonzero(inside)
        if rows_w.size == 0:
            print(f"window {w} {os.path.basename(paths[w])}: no Loon rows", flush=True)
            continue
        field = load_record(paths[w])
        # --- A and C: thinned samples ---------------------------------------------------------------------------
        good = rows_w[ok[rows_w]]
        key = flight[good].astype(np.int64) * 10**9 + (t[good] - w0) // THIN_S
        _, first = np.unique(key, return_index=True)
        s = good[first]
        hours = (t[s] - w0) / 3600.0
        alt = altitude_km(d["p_hpa"][s])
        now = winds(field, d["lat"][s], d["lon"][s], alt, hours)
        old = np.full_like(now, np.nan)
        has_old = hours >= 24.0
        if has_old.any():
            old[has_old] = winds(field, d["lat"][s][has_old], d["lon"][s][has_old], alt[has_old], hours[has_old] - 24.0)
        # sanity 1: my own centred difference of GPS fixes ~5 min either side, any row of the same flight
        fd = np.full((len(s), 3), np.nan)
        f_start = np.searchsorted(flight, flight[s], side="left")  # rows are sorted by flight then time
        f_end = np.searchsorted(flight, flight[s], side="right")
        for j, r in enumerate(s):
            tt = t[f_start[j]:f_end[j]]
            a_ = f_start[j] + np.searchsorted(tt, t[r] - 300)
            b_ = f_start[j] + np.searchsorted(tt, t[r] + 300) - 1
            a_ = min(a_, r)
            b_ = max(b_, r)
            dt = t[b_] - t[a_]
            if dt < 240 or dt > 900:
                continue
            la = np.radians(d["lat"][r])
            dlon = (d["lon"][b_] - d["lon"][a_] + 180.0) % 360.0 - 180.0
            fd[j] = [np.radians(dlon) * np.cos(la) * R_KM * 1000 / dt,
                     np.radians(d["lat"][b_] - d["lat"][a_]) * R_KM * 1000 / dt, dt]
        for k, val in [("flight", flight[s]), ("t", t[s]), ("lat", d["lat"][s]), ("lon", d["lon"][s]),
                       ("p", d["p_hpa"][s]), ("u", d["u"][s]), ("v", d["v"][s]), ("omega", d["omega"][s]),
                       ("era_u", now[:, 0]), ("era_v", now[:, 1]), ("old_u", old[:, 0]), ("old_v", old[:, 1]),
                       ("window", np.full(len(s), w)), ("hours", hours), ("fd_u", fd[:, 0]), ("fd_v", fd[:, 1]),
                       ("fd_dt", fd[:, 2])]:
            samples[k].append(np.asarray(val))
        # --- B: segments ---------------------------------------------------------------------------------------
        seg_rows = []
        for f in np.unique(flight[rows_w]):
            rf = rows_w[flight[rows_w] == f]
            okf = ok_b[rf]
            # runs of consecutive rows inside the band (B's rule, below) with gaps <= 30 min
            brk = np.flatnonzero(~okf)
            start = 0
            bounds = []
            for b in list(brk) + [len(rf)]:
                if b > start:
                    bounds.append((start, b))
                start = b + 1
            for b0, b1 in bounds:
                rr = rf[b0:b1]
                gaps = np.flatnonzero(np.diff(t[rr]) > GAP_MAX_S)
                cut = [0] + list(gaps + 1) + [len(rr)]
                for c0, c1 in zip(cut[:-1], cut[1:]):
                    run = rr[c0:c1]
                    if t[run[-1]] - t[run[0]] < HORIZONS_H[0] * 3600:
                        continue
                    target_t = t[run[0]]
                    while True:
                        # a segment starts on the first row at or after target_t that passes A's full filter
                        k0 = np.searchsorted(t[run], target_t)
                        cand = np.flatnonzero(ok[run[k0:]])
                        if cand.size == 0:
                            break
                        k0 += cand[0]
                        if t[run[-1]] - t[run[k0]] < HORIZONS_H[0] * 3600:
                            break
                        seg_rows.append((f, run, k0))
                        target_t = t[run[k0]] + SEG_EVERY_S
        n = len(seg_rows)
        if n:
            lat0 = np.zeros(n, np.float32)
            lon0 = np.zeros(n, np.float32)
            h0 = np.zeros(n, np.float32)
            alt_grid = np.zeros((n, N_STEPS + 1), np.float32)
            uv_grid = np.zeros((n, N_STEPS + 1, 2), np.float32)
            real = np.full((n, len(HORIZONS_H), 2), np.nan)
            span = np.zeros(n)
            for i, (f, run, k0) in enumerate(seg_rows):
                tr = t[run[k0:]]
                t0 = tr[0]
                grid_t = t0 + STEP_S * np.arange(N_STEPS + 1)
                alts = altitude_km(d["p_hpa"][run[k0:]])
                alt_grid[i] = np.interp(grid_t, tr, alts)  # held at the last value after the run ends
                fin = np.isfinite(d["u"][run[k0:]]) & np.isfinite(d["v"][run[k0:]])
                uv_grid[i, :, 0] = np.interp(grid_t, tr[fin], d["u"][run[k0:]][fin])
                uv_grid[i, :, 1] = np.interp(grid_t, tr[fin], d["v"][run[k0:]][fin])
                lat0[i], lon0[i] = d["lat"][run[k0]], d["lon"][run[k0]]
                h0[i] = (t0 - w0) / 3600.0
                span[i] = (tr[-1] - t0) / 3600.0
                lon_unw = np.degrees(np.unwrap(np.radians(d["lon"][run[k0:]])))
                for hi, H in enumerate(HORIZONS_H):
                    if span[i] >= H and h0[i] + H <= WINDOW_H:
                        real[i, hi] = [np.interp(t0 + H * 3600, tr, d["lat"][run[k0:]]), np.interp(t0 + H * 3600, tr, lon_unw)]
            sim_lat = np.zeros((n, N_STEPS), np.float32)
            sim_lon = np.zeros((n, N_STEPS), np.float32)
            own_lat = np.zeros((n, N_STEPS), np.float32)
            own_lon = np.zeros((n, N_STEPS), np.float32)
            B = 64
            for b in range(0, n, B):
                sl = slice(b, b + B)
                m = len(lat0[sl])
                args = [pad_to(x[sl], B) for x in (lat0, lon0, alt_grid, h0)]
                la, lo = _fly(field, *map(jnp.asarray, args))
                sim_lat[sl], sim_lon[sl] = np.asarray(la)[:m], np.asarray(lo)[:m]
                args = [pad_to(x[sl], B) for x in (lat0, lon0, alt_grid, uv_grid)]
                la, lo = _fly_own(*map(jnp.asarray, args))
                own_lat[sl], own_lon[sl] = np.asarray(la)[:m], np.asarray(lo)[:m]
            idx = np.array([H * 3600 // STEP_S - 1 for H in HORIZONS_H])
            sim_km = haversine_km(sim_lat[:, idx], sim_lon[:, idx], real[..., 0], real[..., 1])
            own_km = haversine_km(own_lat[:, idx], own_lon[:, idx], real[..., 0], real[..., 1])
            real_km = haversine_km(lat0[:, None], lon0[:, None], real[..., 0], real[..., 1])
            out_lat = np.array([np.any(np.abs(sim_lat[i, :int(min(span[i], 48) * 3600 // STEP_S)]) > LAT_MAX) for i in range(n)])
            for k, val in [("flight", [r[0] for r in seg_rows]), ("window", np.full(n, w)),
                           ("t0", [t[r[1][r[2]]] for r in seg_rows]), ("lat0", lat0), ("lon0", lon0),
                           ("p0", [d["p_hpa"][r[1][r[2]]] for r in seg_rows]), ("span_h", span), ("sim_km", sim_km),
                           ("real_km", real_km), ("own_km", own_km), ("sim_out_lat", out_lat)]:
                segs[k].append(np.asarray(val))
        print(f"window {w} {os.path.basename(paths[w])}: {len(s)} samples, {n} segments, "
              f"{time.time() - t_clock:.0f} s", flush=True)
    cat = lambda dd: {k: (np.concatenate(v) if v else np.array([])) for k, v in dd.items()}
    out = {f"s_{k}": v for k, v in cat(samples).items()}
    out.update({f"g_{k}": v for k, v in cat(segs).items()})
    out["window_paths"] = np.array([os.path.basename(p) for p in paths])
    out["window_starts"] = starts
    out["horizons_h"] = np.array(HORIZONS_H)
    tmp = target + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, target)
    print("wrote", target, flush=True)


if __name__ == "__main__":
    main()
