"""Sample the 6-hourly ERA5 record at each sonde wind level and summarise.

    python -I paper/sondes/compare.py /tmp/gym-hErpHj/july.npz
Writes data/matched.csv and data/summary.txt.
"""
import csv, hashlib, importlib.util, math, sys, datetime as dt
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("era5", HERE.parents[1] / "v2/balloongym/era5.py")
era5 = importlib.util.module_from_spec(spec)
sys.modules["era5"] = era5
spec.loader.exec_module(era5)

r = np.load(sys.argv[1])
U, V = r["u"].astype(float), r["v"].astype(float)
hours, lat, lon = r["hours"], r["latitude"], r["longitude"]
start = dt.datetime.fromisoformat(str(r["start_time"]))
logp = np.log([era5.level_pressure_pa(int(k)) / 100 for k in r["model_level"]])  # increasing
assert np.all(np.diff(logp) > 0) and lat[0] > lat[-1]


def sample(when, y, x, p):
    """ERA5 (u, v): the 6 h frame within 1 h of the nominal time, bilinear in lat/lon, linear in ln p; no extrapolation."""
    t = np.flatnonzero(np.abs(hours - (when - start).total_seconds() / 3600) <= 1)
    if not t.size or not logp[0] <= math.log(p) <= logp[-1]:
        return None
    fy = float(np.interp(y, lat[::-1], np.arange(len(lat))[::-1]))
    fx = ((x - lon[0]) % 360) / (lon[1] - lon[0])
    j, i = int(fy), int(fx)
    out = []
    for field in (U, V):
        column = sum(wy * wx * field[t[0], :, j + a, (i + b) % len(lon)]
                     for a, wy in ((0, 1 - fy + j), (1, fy - j)) for b, wx in ((0, 1 - fx + i), (1, fx - i)))
        out.append(float(np.interp(math.log(p), logp, column)))
    return out


rows = []
for s in csv.DictReader(open(HERE / "data/sondes.csv")):
    when, p = dt.datetime.fromisoformat(s["nominal_utc"]), float(s["p_hpa"])
    y, x = float(s["lat"]), float(s["lon"])
    at_site = sample(when, y, x, p)
    if at_site is None:
        continue
    y2 = y + float(s["drift_north_km"]) / 111.2
    x2 = x + float(s["drift_east_km"]) / (111.2 * math.cos(math.radians(y)))
    drifted = sample(when, y2, x2, p)
    d, speed = math.radians(float(s["wdir_deg"])), float(s["wspd_ms"])
    rows.append(dict(site=s["site"], time=s["nominal_utc"], p=p, source=s["p_source"],
                     u=-speed * math.sin(d), v=-speed * math.cos(d), eu=at_site[0], ev=at_site[1],
                     du=drifted[0], dv=drifted[1],
                     drift=math.hypot(float(s["drift_east_km"]), float(s["drift_north_km"]))))

with open(HERE / "data/matched.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow("site nominal_utc p_hpa p_source sonde_u sonde_v era5_u era5_v era5_drifted_u era5_drifted_v drift_km".split())
    for q in rows:
        w.writerow([q["site"], q["time"], q["p"], q["source"]] + [round(q[k], 2) for k in "u v eu ev du dv drift".split()])

lines = [f"ERA5 file sha256 {hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()}",
         f"model-level pressures {math.exp(logp[0]):.1f}-{math.exp(logp[-1]):.1f} hPa"]


def stats(q, a="eu", b="ev"):
    du = np.array([r[a] - r["u"] for r in q])
    dv = np.array([r[b] - r["v"] for r in q])
    e = np.hypot(du, dv)
    return e.mean(), np.median(e), math.sqrt((e**2).mean()), du.mean(), dv.mean()


sites = [s for s in ("Singapore", "Seychelles", "Manaus", "Nairobi") if any(r["site"] == s for r in rows)]
lines += ["", "Vector error, m/s (ERA5 - sonde), pooled over levels",
          "site        launches levels from_height  mean median  rmsve  bias_u bias_v  sonde_rms_speed  per-launch_rmsve_mean+-sd  rmsve_drifted  drift_km_median"]
for name in sites + ["All"]:
    q = [r for r in rows if name in (r["site"], "All")]
    launches = sorted({(r["site"], r["time"]) for r in q})
    per = [stats([r for r in q if (r["site"], r["time"]) == k])[2] for k in launches]
    m, med, rms, bu, bv = stats(q)
    speed = math.sqrt(np.mean([r["u"]**2 + r["v"]**2 for r in q]))
    lines.append(f"{name:11s} {len(launches):8d} {len(q):6d} {sum(r['source']=='from_height' for r in q):11d} "
                 f"{m:5.2f} {med:6.2f} {rms:6.2f} {bu:7.2f} {bv:6.2f} {speed:16.2f} "
                 f"{np.mean(per):20.2f} +- {np.std(per, ddof=1):.2f} {stats(q, 'du', 'dv')[2]:14.2f} {np.median([r['drift'] for r in q]):16.0f}")

# Reversal: a component is both > +T and < -T somewhere in the profile, read at the sonde's own levels.
# Profiles used: >= 4 wind levels, reaching p <= 70 hPa and p >= 100 hPa.
lines += ["", "Reversals in profiles with >=4 levels spanning <=70 to >=100 hPa (both = sonde and ERA5)",
          "site        comp  T  profiles  both  sonde_only  era5_only  neither"]
full = {}
for r in rows:
    full.setdefault((r["site"], r["time"]), []).append(r)
full = {k: q for k, q in full.items() if len(q) >= 4 and min(r["p"] for r in q) <= 70 and max(r["p"] for r in q) >= 100}
for name in sites + ["All"]:
    for comp, a, b in (("u", "u", "eu"), ("v", "v", "ev")):
        for T in (2, 5):
            c = [0, 0, 0, 0]
            for k, q in full.items():
                if name not in (k[0], "All"):
                    continue
                rev = lambda key: max(r[key] for r in q) > T and min(r[key] for r in q) < -T
                c[{(True, True): 0, (True, False): 1, (False, True): 2, (False, False): 3}[rev(a), rev(b)]] += 1
            lines.append(f"{name:11s} {comp:4s} {T:2d} {sum(c):9d} {c[0]:5d} {c[1]:11d} {c[2]:10d} {c[3]:8d}")

lines += ["", "Sign agreement at levels where the sonde component exceeds 2 m/s",
          "site        u_agree/n   v_agree/n   median_levels_per_profile  median_max_gap_km"]
for name in sites + ["All"]:
    q = [r for r in rows if name in (r["site"], "All")]
    out = []
    for a, b in (("u", "eu"), ("v", "ev")):
        big = [r for r in q if abs(r[a]) > 2]
        out.append(f"{sum(r[a]*r[b] > 0 for r in big)}/{len(big)}")
    sel = [v for k, v in full.items() if name in (k[0], "All")]
    gaps = [6.34 * max(np.diff(np.log(sorted(r["p"] for r in v)))) for v in sel]
    lines.append(f"{name:11s} {out[0]:11s} {out[1]:11s} {np.median([len(v) for v in sel]) if sel else 0:25.0f} {np.median(gaps) if gaps else float('nan'):18.1f}")

(HERE / "data/summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
