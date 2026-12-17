"""loon1: pool measure.py's parts into flights.json, with 95 % bootstrap intervals over flights (1,000 resamples).

    python summarize.py PARTS_DIR ROWS.npz OUT.json
"""

import glob
import hashlib
import json
import os
import sys

import numpy as np

B = 1000
RNG = np.random.default_rng(20261216)
P_BANDS = [(53, 70), (70, 90), (90, 110), (110, 133.5)]
P_FINE = list(zip(np.arange(53, 133, 8.0), np.arange(61, 141, 8.0)))
LAT_BANDS = [(-30, -15), (-15, -5), (-5, 5), (5, 15), (15, 30.0001)]
SEP_BINS = [0, 25, 50, 100, 200, 400, 800, 1600]
MAX_LAG = 72 * 6  # 10-min steps


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def boot_weights(n_flights):
    """(B, n_flights) multiplicities: flights drawn with replacement"""
    return np.stack([np.bincount(RNG.integers(0, n_flights, n_flights), minlength=n_flights) for _ in range(B)])


def ci(point, draws):
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {"value": float(point), "lo": float(lo), "hi": float(hi)}


def error_stats(fid, e, W):
    """bias, s.d., RMS per component and vector RMS of e (n, 2), with flight-bootstrap intervals"""
    nf = W.shape[1]
    n = np.bincount(fid, minlength=nf).astype(float)
    s = np.stack([np.bincount(fid, e[:, c], minlength=nf) for c in range(2)])
    q = np.stack([np.bincount(fid, e[:, c] ** 2, minlength=nf) for c in range(2)])

    def stats(w):  # w: (nf,) or (nf, B)
        N = n @ w
        m = (s @ w) / N
        ms = (q @ w) / N
        sd = np.sqrt(np.maximum(ms - m ** 2, 0) * N / np.maximum(N - 1, 1))
        return m, sd, np.sqrt(ms), np.sqrt(ms.sum(0))

    ones = np.ones(nf)
    m, sd, rms, vec = stats(ones)
    mb, sdb, rmsb, _ = stats(W.T)  # (2, B)
    vecb = np.sqrt((rmsb ** 2).sum(0))
    out = {"n_samples": int(len(e)), "n_flights": int((n > 0).sum())}
    for c, name in enumerate("uv"):
        out[f"bias_{name}"] = ci(m[c], mb[c])
        out[f"sd_{name}"] = ci(sd[c], sdb[c])
        out[f"rms_{name}"] = ci(rms[c], rmsb[c])
    out["rms_vector"] = ci(vec, vecb)
    out["rms_per_component"] = ci(vec / np.sqrt(2), vecb / np.sqrt(2))
    return out


def weighted_pct(x, w, qs):
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w)
    if c[-1] == 0:
        return [np.nan] * len(qs)
    return [x[min(np.searchsorted(c, q / 100 * c[-1]), len(x) - 1)] for q in qs]


def autocorr(fid, window, t, e, W):
    """Error correlation along a flight vs time lag: per flight numerator and pair counts, pooled; e-folding time"""
    nf = W.shape[1]
    num = np.zeros((nf, 2, MAX_LAG + 1))
    cnt = np.zeros((nf, MAX_LAG + 1))
    key = fid.astype(np.int64) * 1000 + window
    for k in np.unique(key):
        sel = np.flatnonzero(key == k)
        idx = (t[sel] - t[sel].min()) // 600
        L = int(idx.max()) + 1
        x = np.zeros((2, L))
        m = np.zeros(L)
        x[:, idx] = e[sel].T
        m[idx] = 1
        f = fid[sel[0]]
        nl = min(L, MAX_LAG + 1)
        for lag in range(nl):
            cnt[f, lag] += np.dot(m[: L - lag], m[lag:])
            num[f, :, lag] += (x[:, : L - lag] * x[:, lag:]).sum(1)

    def curve(w):
        nn = np.tensordot(w, num, axes=(0, 0))  # (2, lags)
        cc = w @ cnt
        c = nn / np.maximum(cc, 1)
        return c / c[:, :1], cc

    def efold(r):
        below = np.flatnonzero(r < np.exp(-1))
        if below.size == 0:
            return np.nan
        j = below[0]
        r0, r1 = r[j - 1], r[j]
        return ((j - 1) + (r0 - np.exp(-1)) / (r0 - r1)) / 6.0

    rho, cc = curve(np.ones(nf))
    both = rho.mean(0)
    draws = []
    for w in W:
        r, _ = curve(w)
        draws.append([efold(r[0]), efold(r[1]), efold(r.mean(0))])
    draws = np.array(draws)
    lags_h = np.arange(MAX_LAG + 1) / 6.0
    return {
        "efold_h_u": ci(efold(rho[0]), draws[:, 0]), "efold_h_v": ci(efold(rho[1]), draws[:, 1]),
        "efold_h_mean": ci(efold(both), draws[:, 2]),
        "curve": {"lag_h": lags_h[::3].round(3).tolist(), "rho_u": rho[0, ::3].round(4).tolist(),
                  "rho_v": rho[1, ::3].round(4).tolist(), "pairs": cc[::3].astype(int).tolist()},
    }


def spatial(fid, t, p, lat, lon, e, var, W):
    """Error correlation between different balloons at the same hour, |dp| <= 5 hPa, vs horizontal separation"""
    nf = W.shape[1]
    hour = t // 3600
    key = fid.astype(np.int64) * 10**7 + hour
    _, first = np.unique(key, return_index=True)
    o = first[np.argsort(hour[first], kind="stable")]
    h = hour[o]
    cuts = np.flatnonzero(np.diff(h)) + 1
    agg = {}
    for grp in np.split(np.arange(len(o)), cuts):
        if len(grp) < 2:
            continue
        g = o[grp]
        i, j = np.triu_indices(len(g), 1)
        a, b = g[i], g[j]
        keep = np.abs(p[a] - p[b]) <= 5
        a, b = a[keep], b[keep]
        if a.size == 0:
            continue
        p1, p2 = np.radians(lat[a]), np.radians(lat[b])
        hv = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon[b] - lon[a]) / 2) ** 2
        dist = 2 * 6371 * np.arcsin(np.sqrt(np.clip(hv, 0, 1)))
        sb = np.digitize(dist, SEP_BINS) - 1
        ok = (sb >= 0) & (sb < len(SEP_BINS) - 1)
        for x, y, s_, pu, pv in zip(fid[a][ok], fid[b][ok], sb[ok], (e[a, 0] * e[b, 0])[ok], (e[a, 1] * e[b, 1])[ok]):
            k = (s_, x, y)
            r = agg.setdefault(k, [0, 0.0, 0.0])
            r[0] += 1
            r[1] += pu
            r[2] += pv
    if not agg:
        return {"note": "no pairs"}
    ks = np.array(list(agg.keys()))
    vals = np.array(list(agg.values()))
    out = []
    for s_ in range(len(SEP_BINS) - 1):
        m = ks[:, 0] == s_
        if not m.any():
            out.append(None)
            continue
        fx, fy, v = ks[m, 1], ks[m, 2], vals[m]

        def corr(w):
            ww = w[fx] * w[fy]
            n = ww @ v[:, 0]
            return (ww @ v[:, 1]) / max(n, 1) / var[0], (ww @ v[:, 2]) / max(n, 1) / var[1], n

        cu, cv, n = corr(np.ones(nf))
        dr = np.array([corr(w)[:2] for w in W])
        out.append({"sep_km": [SEP_BINS[s_], SEP_BINS[s_ + 1]], "pairs": int(n),
                    "balloon_pairs": int(len(set(zip(fx.tolist(), fy.tolist())))),
                    "rho_u": ci(cu, dr[:, 0]), "rho_v": ci(cv, dr[:, 1])})
    return out


def main(parts_dir, rows_path, out_json):
    parts = sorted(glob.glob(os.path.join(parts_dir, "part-*.npz")))
    loaded = [dict(np.load(p, allow_pickle=False)) for p in parts]
    S = {k[2:]: np.concatenate([d[k] for d in loaded if d[k].size]) for k in loaded[0] if k.startswith("s_")}
    G = {k[2:]: np.concatenate([d[k] for d in loaded if d[k].size]) for k in loaded[0] if k.startswith("g_")}
    with np.load(rows_path) as r:
        flight_ids = r["flight_ids"]
    # flights re-indexed to those with samples or segments
    used = np.unique(np.concatenate([S["flight"], G["flight"]]).astype(int))
    remap = {f: i for i, f in enumerate(used)}
    fid = np.array([remap[f] for f in S["flight"].astype(int)])
    gid = np.array([remap[f] for f in G["flight"].astype(int)])
    nf = len(used)
    W = boot_weights(nf)
    years = np.array([np.datetime64(int(x), "s").astype("datetime64[Y]").astype(int) + 1970 for x in S["t"]])
    res = {"inputs": {"parts": {os.path.basename(p): sha(p) for p in parts}, "rows": {os.path.basename(rows_path): sha(rows_path)}},
           "n_bootstrap": B}

    # coverage
    res["coverage"] = {
        "samples": int(len(fid)), "flights": int(len(np.unique(fid))),
        "flight_hours": float(len(fid) / 6.0),
        "windows": int(len(np.unique(S["window"]))),
        "years": {int(y): int((years == y).sum()) for y in np.unique(years)},
        "flight_classes": {c: int(len({f for f in np.unique(S["flight"].astype(int)) if flight_ids[f].split("-")[0] == c}))
                           for c in sorted({flight_ids[f].split("-")[0] for f in np.unique(S["flight"].astype(int))})},
        "pressure_hpa_pct": np.percentile(S["p"], [1, 10, 50, 90, 99]).round(1).tolist(),
        "lat_pct": np.percentile(S["lat"], [1, 10, 50, 90, 99]).round(1).tolist(),
    }

    # sanity 1: Loon's velocity against my own finite difference of the GPS fixes
    fd = np.stack([S["fd_u"], S["fd_v"]], 1)
    loon = np.stack([S["u"], S["v"]], 1)
    ok = np.isfinite(fd).all(1)
    d = fd[ok] - loon[ok]
    res["sanity_velocity"] = {
        "n": int(ok.sum()), "fd_dt_s_median": float(np.median(S["fd_dt"][ok])),
        **error_stats(fid[ok], d, W),
        "corr_u": float(np.corrcoef(fd[ok, 0], loon[ok, 0])[0, 1]), "corr_v": float(np.corrcoef(fd[ok, 1], loon[ok, 1])[0, 1]),
        "same_sign_where_abs_gt_2": float(np.mean(np.sign(fd[ok]) == np.sign(loon[ok]), where=np.abs(loon[ok]) > 2)),
        "loon_speed_rms": float(np.sqrt(np.mean(np.sum(loon ** 2, 1)) / 2)),
    }

    # A: ERA5 now minus Loon
    e = np.stack([S["era_u"] - S["u"], S["era_v"] - S["v"]], 1)
    A = {"all": error_stats(fid, e, W)}
    A["loon_rms_per_component"] = float(np.sqrt(np.mean(loon ** 2)))
    A["corr_u"] = float(np.corrcoef(S["era_u"], S["u"])[0, 1])
    A["corr_v"] = float(np.corrcoef(S["era_v"], S["v"])[0, 1])
    A["by_pressure"] = {f"{a:g}-{b:g}": error_stats(fid[m], e[m], W) for a, b in P_BANDS
                        if (m := (S["p"] >= a) & (S["p"] < b)).any()}
    A["by_pressure_fine"] = {f"{a:g}-{b:g}": error_stats(fid[m], e[m], W) for a, b in P_FINE
                             if (m := (S["p"] >= a) & (S["p"] < b)).sum() > 50}
    A["by_latitude"] = {f"{a:g}..{b:g}": error_stats(fid[m], e[m], W) for a, b in LAT_BANDS
                        if (m := (S["lat"] >= a) & (S["lat"] < b)).any()}
    A["by_year"] = {str(y): error_stats(fid[years == y], e[years == y], W) for y in np.unique(years)}
    an = e - e.mean(0)
    A["autocorr_time"] = autocorr(fid, S["window"].astype(int), S["t"], an, W)
    A["autocorr_space"] = spatial(fid, S["t"], S["p"], S["lat"], S["lon"], an, an.var(0), W)
    edges = np.arange(-20, 20.25, 0.5)
    A["hist"] = {"edges": edges.tolist(), "u": np.histogram(e[:, 0], edges)[0].tolist(),
                 "v": np.histogram(e[:, 1], edges)[0].tolist()}
    res["A"] = A

    # C: ERA5 24 h earlier minus Loon, on samples >= 24 h into a window; and ERA5(t-24h) - ERA5(t) there
    m = np.isfinite(S["old_u"])
    old = np.stack([S["old_u"] - S["u"], S["old_v"] - S["v"]], 1)[m]
    pers = np.stack([S["old_u"] - S["era_u"], S["old_v"] - S["era_v"]], 1)[m]
    res["C"] = {"day_old_minus_loon": error_stats(fid[m], old, W),
                "now_minus_loon_same_samples": error_stats(fid[m], e[m], W),
                "day_old_minus_era5_now": error_stats(fid[m], pers, W),
                "by_pressure": {f"{a:g}-{b:g}": error_stats(fid[m][k], old[k], W) for a, b in P_FINE
                                if (k := (S["p"][m] >= a) & (S["p"][m] < b)).sum() > 50},
                "hist": {"edges": edges.tolist(), "u": np.histogram(old[:, 0], edges)[0].tolist(),
                         "v": np.histogram(old[:, 1], edges)[0].tolist()}}

    # B: shadow balloons
    Bres = {"horizons_h": loaded[0]["horizons_h"].tolist(), "rows": []}
    for hi, H in enumerate(Bres["horizons_h"]):
        k = np.isfinite(G["sim_km"][:, hi])
        sim, real, own, g = G["sim_km"][k, hi], G["real_km"][k, hi], G["own_km"][k, hi], gid[k]
        ratio = sim / np.maximum(real, 1e-3)
        pts = {}
        for name, x in [("sim_km", sim), ("real_km", real), ("ratio", ratio), ("own_km", own)]:
            point = weighted_pct(x, np.ones(len(x)), [10, 50, 90])
            draws = np.array([weighted_pct(x, w[g], [10, 50, 90]) for w in W])
            pts[name] = {f"p{q}": ci(point[i], draws[:, i]) for i, q in enumerate([10, 50, 90])}
        months = {str(np.datetime64(int(x), "s").astype("datetime64[M]")) for x in G["t0"][k]}
        Bres["rows"].append({"h": H, "segments": int(k.sum()), "flights": int(len(np.unique(g))), "months": len(months),
                             "sim_left_lat_band": int(G["sim_out_lat"][k].sum()),
                             "own_km_p99": float(np.percentile(own, 99)), **pts})
    res["B"] = Bres

    # Balloons in one fleet share weather (errors correlate ~0.7 within 200 km), so flights are not independent.
    # Conservative intervals for the headline numbers: resample whole ERA5 windows (10-day periods) instead.
    wins = np.unique(np.concatenate([S["window"], G["window"]]).astype(int))
    wmap = {w: i for i, w in enumerate(wins)}
    sw = np.array([wmap[w] for w in S["window"].astype(int)])
    gw = np.array([wmap[w] for w in G["window"].astype(int)])
    WW = boot_weights(len(wins))
    hb = {"n_windows": int(len(wins)), "A": error_stats(sw, e, WW),
          "C_day_old_minus_loon": error_stats(sw[m], old, WW), "C_day_old_minus_era5_now": error_stats(sw[m], pers, WW),
          "B": []}
    for hi, H in enumerate(Bres["horizons_h"]):
        k = np.isfinite(G["sim_km"][:, hi])
        row = {"h": H}
        for name, x in [("sim_km", G["sim_km"][k, hi]), ("real_km", G["real_km"][k, hi]),
                        ("ratio", G["sim_km"][k, hi] / np.maximum(G["real_km"][k, hi], 1e-3))]:
            point = weighted_pct(x, np.ones(len(x)), [50])[0]
            draws = np.array([weighted_pct(x, w[gw[k]], [50])[0] for w in WW])
            row[name + "_p50"] = ci(point, draws)
        hb["B"].append(row)
    res["window_bootstrap"] = hb
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"coverage": res["coverage"], "A": res["A"]["all"], "C": res["C"]["day_old_minus_loon"]}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
