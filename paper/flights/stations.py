"""loon1 part D: real Loon segments that stayed near one point for 48 h, inside the ERA5 pool windows. A pointer for
later work, not a controller comparison.

    python stations.py ROWS.npz POOL_DIR OUT.json

A candidate is 48 h of one flight (starts every 48 h along a continuous run: in band 53.0-133.5 hPa, |lat| <= 30,
no propeller, no gap > 30 min) lying wholly inside one pool window. Its apparent station is the centroid of its
10-min positions (chosen after the fact, so the fraction is optimistic for a real station). Kept if every position
is within 300 km of the centroid. Reported: the fraction of 10-min points within 50 km of the centroid.
"""

import json
import sys

import numpy as np

from measure import GAP_MAX_S, LAT_MAX, P_HI, P_LO, WINDOW_H, haversine_km, window_list

SPAN_S = 48 * 3600
STEP_S = 600
MAX_KM = 300.0


def centroid(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    x, y, z = (np.cos(la) * np.cos(lo)).mean(), (np.cos(la) * np.sin(lo)).mean(), np.sin(la).mean()
    return np.degrees(np.arctan2(z, np.hypot(x, y))), np.degrees(np.arctan2(y, x))


def main(rows, pool, out):
    d = dict(np.load(rows))
    _, starts = window_list(pool)
    ok = ((d["prop"] == 0) & (d["p_hpa"] >= P_LO) & (d["p_hpa"] <= P_HI) & (np.abs(d["lat"]) <= LAT_MAX))
    t, flight = d["t"], d["flight"]
    found = []
    bounds = np.flatnonzero(np.diff(flight)) + 1
    for rf in np.split(np.arange(len(t)), bounds):
        rf = rf[ok[rf]]
        if len(rf) < 2:
            continue
        cut = np.flatnonzero(np.diff(t[rf]) > GAP_MAX_S) + 1
        for run in np.split(rf, cut):
            if len(run) < 2 or t[run[-1]] - t[run[0]] < SPAN_S:
                continue
            lon_unw = np.degrees(np.unwrap(np.radians(d["lon"][run])))
            s0 = t[run[0]]
            while s0 + SPAN_S <= t[run[-1]]:
                w = np.searchsorted(starts, s0, side="right") - 1
                if w >= 0 and s0 + SPAN_S <= starts[w] + WINDOW_H * 3600:
                    g = s0 + STEP_S * np.arange(SPAN_S // STEP_S + 1)
                    la = np.interp(g, t[run], d["lat"][run])
                    lo = np.interp(g, t[run], lon_unw)
                    clat, clon = centroid(la, lo)
                    dist = haversine_km(la, lo, clat, clon)
                    if dist.max() <= MAX_KM:
                        found.append({"flight": str(d["flight_ids"][flight[run[0]]]),
                                      "start_utc": str(np.datetime64(int(s0), "s")), "lat": round(float(clat), 2),
                                      "lon": round(float((clon + 180) % 360 - 180), 2),
                                      "max_km": round(float(dist.max()), 1),
                                      "within50": round(float(np.mean(dist <= 50)), 3),
                                      "p_hpa_median": round(float(np.median(d["p_hpa"][run][(t[run] >= s0) & (t[run] <= s0 + SPAN_S)])), 1)})
                s0 += SPAN_S
    w50 = np.array([f["within50"] for f in found]) if found else np.array([np.nan])
    res = {"rule": __doc__.strip(), "n_segments": len(found), "n_flights": len({f["flight"] for f in found}),
           "within50_pct": np.nanpercentile(w50, [10, 25, 50, 75, 90]).round(3).tolist(),
           "within50_mean": float(np.nanmean(w50)),
           "segments": sorted(found, key=lambda f: -f["within50"])}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "segments"}, indent=1))
    for f in res["segments"][:15]:
        print(f)


if __name__ == "__main__":
    main(*sys.argv[1:4])
