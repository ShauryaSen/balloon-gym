"""Compare the 2022 ERA5 test records with IGRA radiosondes in the launch band.

    python -I paper/sondes/2022/compare.py ERA5_EXTRACT.npz      (numpy and matplotlib)

ERA5_EXTRACT.npz comes from extract_era5.py run on the records the benchmark flies. Reads data/soundings.csv and
data/sondes.csv.gz (fetch.py). Writes data/matched.csv.gz, results.json, per_station.csv, per_month.csv, by_altitude.csv,
reversals.csv and fig/*.png|pdf.
"""
import csv, gzip, json, math, sys, importlib.util, datetime as dt
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
DATA, FIG = HERE / "data", HERE / "fig"
spec = importlib.util.spec_from_file_location("era5", HERE.parents[2] / "v2/balloongym/era5.py")
era5 = importlib.util.module_from_spec(spec)
sys.modules["era5"] = era5
spec.loader.exec_module(era5)

MIN_LEVELS = 3        # matched wind levels for a sounding to count
MIN_SOUNDINGS = 10    # usable soundings for a station to count
B = 2000              # bootstrap resamples
ALT_EDGES = np.array([14.3, 15, 16, 17, 18, 19, 20.25])
DENSE_MAX_GAP_KM = 0.5  # the denser check: no gap in the band over this (ERA5 levels are 0.32-0.39 km apart)
rng = np.random.default_rng(0)


def alt_km(p_hpa):
    """The benchmark's pressure altitude (sim.degrade.pressure_pa): 226.32 hPa at 11 km, scale height 6.3416 km"""
    return 11.0 + 6.3416 * np.log(226.32 / np.asarray(p_hpa, float))


# ---------------------------------------------------------------- ERA5 extract
ex = np.load(sys.argv[1])
levels = ex["model_level"]
P = np.array([era5.level_pressure_pa(int(k)) / 100 for k in levels])
LOGP = np.log(P)
assert np.all(np.diff(LOGP) > 0)
LAT0 = float(ex["latitude"][0])
blocks = {str(k): i for i, k in enumerate(ex["key"])}
EU, EV, J0, I0 = ex["u"].astype(float), ex["v"].astype(float), ex["j0"], ex["i0"]


def era5_at(i, lat, lon, p):
    """ERA5 (u, v) in extract block i at points (lat, lon, p hPa), bilinear horizontally, linear in ln p.
    NaN outside the block or outside the model levels' pressures (no extrapolation)."""
    lat, lon, p = (np.broadcast_to(np.asarray(a, float), np.shape(p)).copy() for a in (lat, lon, p))
    fy = (LAT0 - lat) - J0[i]
    fx = (lon - I0[i]) % 360.0
    lp = np.log(p)
    ok = (fy >= 0) & (fy < 7) & (fx >= 0) & (fx < 7) & (lp >= LOGP[0]) & (lp <= LOGP[-1])
    out = np.full((2,) + p.shape, np.nan)
    if not ok.any():
        return out
    fy, fx, lp = fy[ok], fx[ok], lp[ok]
    j, x = np.floor(fy).astype(int), np.floor(fx).astype(int)
    wy, wx = fy - j, fx - x
    k = np.clip(np.searchsorted(LOGP, lp) - 1, 0, len(LOGP) - 2)
    wz = (lp - LOGP[k]) / (LOGP[k + 1] - LOGP[k])
    for c, F in enumerate((EU[i], EV[i])):
        val = 0.0
        for dz, az in ((0, 1 - wz), (1, wz)):
            for dy, ay in ((0, 1 - wy), (1, wy)):
                for dx, ax in ((0, 1 - wx), (1, wx)):
                    val = val + az * ay * ax * F[k + dz, j + dy, x + dx]
        out[c][ok] = val
    return out


# ---------------------------------------------------------------- sondes and matching
meta = {s["key"]: s for s in csv.DictReader(open(DATA / "soundings.csv"))}
names = {s["station"]: s["name"] for s in csv.DictReader(open(DATA / "stations_listed.csv"))}
raw = defaultdict(list)
for r in csv.DictReader(gzip.open(DATA / "sondes.csv.gz", "rt")):
    raw[r["key"]].append(r)

profiles = {}  # key -> dict of arrays, sonde levels where ERA5 is defined
unmatched = defaultdict(int)
for key, rows in raw.items():
    if key not in blocks:
        unmatched["no ERA5 frame within 1 h"] += 1
        continue
    m = meta[key]
    lat, lon = float(m["lat"]), float(m["lon"])
    p = np.array([float(r["p_hpa"]) for r in rows])
    d = np.radians([float(r["wdir_deg"]) for r in rows])
    s = np.array([float(r["wspd_ms"]) for r in rows])
    u, v = -s * np.sin(d), -s * np.cos(d)
    dxe = np.array([float(r["drift_east_km"]) for r in rows])
    dyn = np.array([float(r["drift_north_km"]) for r in rows])
    i = blocks[key]
    eu, ev = era5_at(i, lat, lon, p)
    du, dv = era5_at(i, lat + dyn / 111.2, lon + dxe / (111.2 * math.cos(math.radians(lat))), p)
    keep = np.isfinite(eu)
    if keep.sum() < MIN_LEVELS:
        unmatched[f"fewer than {MIN_LEVELS} levels in 52.9-133.9 hPa"] += 1
        continue
    order = np.argsort(-p[keep])
    pick = lambda a: np.asarray(a)[keep][order]
    profiles[key] = dict(station=m["station"], window=int(m["window"]), when=m["nominal_utc"], p=pick(p), u=pick(u),
                         v=pick(v), eu=pick(eu), ev=pick(ev), du=pick(du), dv=pick(dv),
                         drift=pick(np.hypot(dxe, dyn)), source=pick([r["p_source"] for r in rows]))

count = defaultdict(int)
for q in profiles.values():
    count[q["station"]] += 1
stations = sorted(s for s, n in count.items() if n >= MIN_SOUNDINGS)
dropped_stations = sorted((s, n) for s, n in count.items() if n < MIN_SOUNDINGS)
profiles = {k: q for k, q in profiles.items() if q["station"] in stations}
keys = sorted(profiles)
print(len(keys), "soundings at", len(stations), "stations;", dict(unmatched))

with gzip.open(DATA / "matched.csv.gz", "wt", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow("key station window p_hpa alt_km p_source sonde_u sonde_v era5_u era5_v era5_drifted_u era5_drifted_v drift_km".split())
    for k in keys:
        q = profiles[k]
        for j in range(len(q["p"])):
            w.writerow([k, q["station"], q["window"], q["p"][j], round(float(alt_km(q["p"][j])), 3), q["source"][j]]
                       + [round(float(q[c][j]), 2) for c in "u v eu ev du dv drift".split()])


# ---------------------------------------------------------------- helpers
def ci(S, N, clusters, f=lambda x: x):
    """Percentile bootstrap over clusters of the ratio sum S / sum N (S, N per cluster)"""
    S, N = np.asarray(S, float), np.asarray(N, float)
    K = len(S)
    if K < 2 or N.sum() == 0:
        return [None, None]
    W = rng.multinomial(K, np.full(K, 1 / K), size=B).astype(float)
    num, den = W @ S, W @ N
    vals = f(num[den > 0] / den[den > 0])
    return [round(float(x), 3) for x in np.percentile(vals, [2.5, 97.5])]


def grouped(items, by):
    out = defaultdict(list)
    for x in items:
        out[by(x)].append(x)
    return out


def mse(q, a="eu", b="ev", sel=slice(None)):
    return float(np.mean((q[a][sel] - q["u"][sel]) ** 2 + (q[b][sel] - q["v"][sel]) ** 2))


def rms_summary(ks, cluster):
    """Sounding-weighted RMS vector error (each launch counts once) with a cluster bootstrap interval"""
    if not ks:
        return None
    groups = grouped(ks, cluster)
    S = [sum(mse(profiles[k]) for k in g) for g in groups.values()]
    N = [len(g) for g in groups.values()]
    lev = np.concatenate([(profiles[k]["eu"] - profiles[k]["u"]) ** 2 + (profiles[k]["ev"] - profiles[k]["v"]) ** 2 for k in ks])
    return dict(soundings=len(ks), levels=int(lev.size), clusters=len(groups),
                rmsve=round(math.sqrt(sum(S) / sum(N)), 3), ci95=ci(S, N, None, np.sqrt),
                rmsve_level_pooled=round(float(np.sqrt(lev.mean())), 3))


day = lambda k: k.split("_")[1][:8]
station_of = lambda k: profiles[k]["station"]


# ---------------------------------------------------------------- reversals
def has_rev(x, T):
    return bool(np.max(x) > T and np.min(x) < -T)


def full_column(q):
    return len(q["p"]) >= 4 and q["p"].min() <= 70 and q["p"].max() >= 100


def at_levels(q, comp):
    """The sonde's own values at the ERA5 model-level pressures inside its span (a perfect 18-level record)"""
    inside = (P >= q["p"].min()) & (P <= q["p"].max())
    return np.interp(LOGP[inside], np.log(q["p"][::-1]), q[comp][::-1])


def max_gap_km(q):
    return float(np.max(np.diff(alt_km(q["p"])))) if len(q["p"]) > 1 else float("inf")


rev_keys = [k for k in keys if full_column(profiles[k])]


def reversal_table(ks, cluster):
    rows = []
    for comp, e in (("u", "eu"), ("v", "ev")):
        for T in (2, 5):
            groups = grouped(ks, cluster)
            both, has, era_only, none = [], [], [], []
            for g in groups.values():
                c = [0, 0, 0, 0]
                for k in g:
                    q = profiles[k]
                    a, b = has_rev(q[comp], T), has_rev(q[e], T)
                    c[{(True, True): 0, (True, False): 1, (False, True): 2, (False, False): 3}[a, b]] += 1
                both.append(c[0]); has.append(c[0] + c[1]); era_only.append(c[2]); none.append(c[3])
            rows.append(dict(component=comp, T_ms=T, profiles=len(ks), sonde_has=sum(has), era5_keeps=sum(both),
                             era5_only=sum(era_only), neither=sum(none),
                             retention=round(sum(both) / sum(has), 3) if sum(has) else None,
                             retention_ci95=ci(both, has, None)))
    return rows


# ---------------------------------------------------------------- results
res = {"inputs": {"era5_source": str(ex["source"]), "era5_sha256": json.loads(str(ex["sha256"])),
                  "model_levels": levels.tolist(), "level_pressures_hpa": [round(float(x), 2) for x in P],
                  "level_altitudes_km": [round(float(x), 3) for x in alt_km(P)],
                  "launch_band_deg": [-10, 10], "min_levels": MIN_LEVELS, "min_soundings": MIN_SOUNDINGS,
                  "bootstrap": B, "unmatched_soundings": dict(unmatched),
                  "stations_below_threshold": dropped_stations}}

pooled = rms_summary(keys, station_of)
U = np.concatenate([profiles[k]["u"] for k in keys]); V = np.concatenate([profiles[k]["v"] for k in keys])
EUa = np.concatenate([profiles[k]["eu"] for k in keys]); EVa = np.concatenate([profiles[k]["ev"] for k in keys])
DU = np.concatenate([profiles[k]["du"] for k in keys]); DV = np.concatenate([profiles[k]["dv"] for k in keys])
DR = np.concatenate([profiles[k]["drift"] for k in keys])
okd = np.isfinite(DU)
pooled.update(
    bias_u=round(float(np.mean(EUa - U)), 3), bias_v=round(float(np.mean(EVa - V)), 3),
    corr_u=round(float(np.corrcoef(U, EUa)[0, 1]), 3), corr_v=round(float(np.corrcoef(V, EVa)[0, 1]), 3),
    sd_u_sonde=round(float(U.std()), 2), sd_u_era5=round(float(EUa.std()), 2),
    sd_v_sonde=round(float(V.std()), 2), sd_v_era5=round(float(EVa.std()), 2),
    rms_u_err=round(float(np.sqrt(np.mean((EUa - U) ** 2))), 3), rms_v_err=round(float(np.sqrt(np.mean((EVa - V) ** 2))), 3),
    sonde_rms_speed=round(float(np.sqrt(np.mean(U ** 2 + V ** 2))), 2),
    median_vector_err=round(float(np.median(np.hypot(EUa - U, EVa - V))), 3),
    levels_from_height=int(sum((profiles[k]["source"] == "from_height").sum() for k in keys)),
    drift_median_km=round(float(np.median(DR)), 1), drift_p90_km=round(float(np.percentile(DR, 90)), 1),
    rmsve_drifted_level_pooled=round(float(np.sqrt(np.mean((DU[okd] - U[okd]) ** 2 + (DV[okd] - V[okd]) ** 2))), 3),
    rmsve_at_site_same_levels=round(float(np.sqrt(np.mean((EUa[okd] - U[okd]) ** 2 + (EVa[okd] - V[okd]) ** 2))), 3),
    levels_with_drifted_sample=int(okd.sum()))
res["pooled"] = pooled
res["pooled_by_day_clusters_ci95"] = rms_summary(keys, lambda k: (station_of(k), day(k)))["ci95"]

# by altitude
alt_rows = []
for lo, hi in zip(ALT_EDGES[:-1], ALT_EDGES[1:]):
    S, N, lev, spd, eu2, ev2 = defaultdict(float), defaultdict(int), 0, [], [], []
    for k in keys:
        q = profiles[k]
        a = alt_km(q["p"])
        sel = (a >= lo) & (a < hi)
        if sel.any():
            S[q["station"]] += mse(q, sel=sel); N[q["station"]] += 1; lev += int(sel.sum())
            spd.append(np.mean(q["u"][sel] ** 2 + q["v"][sel] ** 2))
            eu2.append(np.mean((q["eu"][sel] - q["u"][sel]) ** 2)); ev2.append(np.mean((q["ev"][sel] - q["v"][sel]) ** 2))
    st = list(S)
    alt_rows.append(dict(alt_lo_km=float(lo), alt_hi_km=float(hi), p_hi_hpa=round(float(226.32 * math.exp(-(lo - 11) / 6.3416)), 1),
                         p_lo_hpa=round(float(226.32 * math.exp(-(hi - 11) / 6.3416)), 1), soundings=sum(N.values()),
                         levels=lev, stations=len(st), rmsve=round(math.sqrt(sum(S.values()) / sum(N.values())), 3),
                         ci95=ci([S[s] for s in st], [N[s] for s in st], None, np.sqrt),
                         rms_u_err=round(math.sqrt(np.mean(eu2)), 3), rms_v_err=round(math.sqrt(np.mean(ev2)), 3),
                         sonde_rms_speed=round(math.sqrt(np.mean(spd)), 2)))
res["by_altitude"] = alt_rows

# reversals: pooled (station clusters), per station (day clusters), per month (station clusters)
res["reversals_pooled"] = reversal_table(rev_keys, station_of)

# sources and likely assimilation, per station
src = defaultdict(lambda: defaultdict(int))
for k in keys:
    m = meta[k]
    src[m["station"]][(m["p_src"] or "-") + "/" + (m["np_src"] or "-")] += 1

per_station = []
for s in stations:
    ks = [k for k in keys if station_of(k) == s]
    rk = [k for k in rev_keys if station_of(k) == s]
    r = rms_summary(ks, day)
    revs = {f"{t['component']}{t['T_ms']}": t for t in reversal_table(rk, day)} if rk else {}
    lv = [len(profiles[k]["p"]) for k in ks]
    m = meta[ks[0]]
    per_station.append(dict(
        station=s, name=names.get(s, ""), lat=float(m["lat"]), lon=float(m["lon"]), soundings=r["soundings"],
        levels=r["levels"], median_levels=float(np.median(lv)), median_max_gap_km=round(float(np.median([max_gap_km(profiles[k]) for k in ks])), 2),
        months=len({profiles[k]["window"] for k in ks}), rmsve=r["rmsve"], ci95=r["ci95"],
        sonde_rms_speed=round(float(np.sqrt(np.mean(np.concatenate([profiles[k]["u"] ** 2 + profiles[k]["v"] ** 2 for k in ks])))), 2),
        full_columns=len(rk),
        **{f"{c}{T}_{x}": (revs[f"{c}{T}"][y] if revs else 0) for c in "uv" for T in (5,) for x, y in (("has", "sonde_has"), ("kept", "era5_keeps"), ("era5_only", "era5_only"))},
        sources=dict(src[s])))
res["per_station"] = per_station

per_month = []
for mth in range(1, 13):
    ks = [k for k in keys if profiles[k]["window"] == mth]
    rk = [k for k in rev_keys if profiles[k]["window"] == mth]
    r = rms_summary(ks, station_of)
    if r is None:
        continue
    revs = {f"{t['component']}{t['T_ms']}": t for t in reversal_table(rk, station_of)}
    per_month.append(dict(month=mth, window_start=f"2022-{mth:02d}-16T00", stations=r["clusters"], soundings=r["soundings"],
                          levels=r["levels"], rmsve=r["rmsve"], ci95=r["ci95"], full_columns=len(rk),
                          **{f"{c}5_{x}": revs[f"{c}5"][y] for c in "uv" for x, y in (("has", "sonde_has"), ("kept", "era5_keeps"), ("retention", "retention"), ("retention_ci95", "retention_ci95"))}))
res["per_month"] = per_month

# longitude sectors (stations cluster: 25 of them are Indonesian), and each station weighted equally
SECTORS = (("Americas", -120, -30), ("Africa", -30, 52), ("Indian Ocean", 52, 95), ("Maritime Continent", 95, 141),
           ("Pacific", 141, 240))
sector_of = lambda lon: next(n for n, a, b in SECTORS if a <= (lon % 360 - 360 if lon % 360 >= 240 else lon % 360) < b)
per_sector = []
for name, a, b in SECTORS:
    ss = {r["station"] for r in per_station if sector_of(r["lon"]) == name}
    ks = [k for k in keys if station_of(k) in ss]
    rk = [k for k in rev_keys if station_of(k) in ss]
    if not ks:
        continue
    r = rms_summary(ks, station_of)
    revs = {f"{t['component']}{t['T_ms']}": t for t in reversal_table(rk, station_of)}
    per_sector.append(dict(sector=name, lon_from=a, lon_to=b if b <= 180 else b - 360, stations=len(ss), soundings=r["soundings"],
                           rmsve=r["rmsve"], ci95=r["ci95"],
                           **{f"{c}5_{x}": revs[f"{c}5"][y] for c in "uv" for x, y in (("has", "sonde_has"), ("kept", "era5_keeps"), ("retention_ci95", "retention_ci95"))}))
res["per_sector"] = per_sector
mse_station = [np.mean([mse(profiles[k]) for k in keys if station_of(k) == s]) for s in stations]
res["pooled"]["rmsve_each_station_equal"] = round(float(np.sqrt(np.mean(mse_station))), 3)
res["pooled"]["v5_retention_each_station_equal_ge20"] = round(float(np.mean(
    [r["v5_kept"] / r["v5_has"] for r in per_station if r["v5_has"] >= 20])), 3)
res["pooled"]["u5_retention_each_station_equal_ge20"] = round(float(np.mean(
    [r["u5_kept"] / r["u5_has"] for r in per_station if r["u5_has"] >= 20])), 3)

# ---------------------------------------------------------------- between the ERA5 levels
# IGRA mostly holds significant levels, placed where the profile bends, so linear interpolation between reported
# levels is the sonde's own representation. Run on every full column and on the densest ones as a check.
dense = [k for k in rev_keys if max_gap_km(profiles[k]) <= DENSE_MAX_GAP_KM]


def alternations(x, T=2.0):
    """How many times a component swings from above +T to below -T or back (sign changes that clear +-T)"""
    state, n = 0, 0
    for val in x:
        s = 1 if val > T else -1 if val < -T else 0
        if s and state and s != state:
            n += 1
        if s:
            state = s
    return n


def between_levels(ks, rule):
    fs = defaultdict(list)
    S_sub, S_res, S_tot, N_cl = defaultdict(float), defaultdict(float), defaultdict(float), defaultdict(int)
    used = 0
    for k in ks:
        q = profiles[k]
        inside = (P >= q["p"].min()) & (P <= q["p"].max())
        lv = np.log(q["p"][::-1])
        at = {c: np.interp(LOGP[inside], lv, q[c][::-1]) for c in "uv"}
        # the sonde rebuilt from its own samples at the ERA5 levels, read back at its levels between them
        between = (q["p"] >= P[inside].min()) & (q["p"] <= P[inside].max())
        if inside.sum() < 2 or not between.any():
            continue
        used += 1
        rec = {c: np.interp(np.log(q["p"][between]), LOGP[inside], at[c]) for c in "uv"}
        sub = (q["u"][between] - rec["u"]) ** 2 + (q["v"][between] - rec["v"]) ** 2
        resid = (q["eu"][between] - rec["u"]) ** 2 + (q["ev"][between] - rec["v"]) ** 2
        tot = (q["eu"][between] - q["u"][between]) ** 2 + (q["ev"][between] - q["v"][between]) ** 2
        s = q["station"]
        S_sub[s] += sub.mean(); S_res[s] += resid.mean(); S_tot[s] += tot.mean(); N_cl[s] += 1
        era_lv = era5_at(blocks[k], float(meta[k]["lat"]), float(meta[k]["lon"]), P[inside])
        for i, (c, e) in enumerate((("u", "eu"), ("v", "ev"))):
            fs[f"alt_{c}_sonde"].append(alternations(q[c][::-1]))
            fs[f"alt_{c}_sonde18"].append(alternations(at[c][::-1]))
            fs[f"alt_{c}_era5"].append(alternations(era_lv[i][::-1]))
            for T in (2, 5):
                fs[f"rev_{c}{T}"].append((has_rev(q[c], T), has_rev(at[c], T), has_rev(q[e], T)))
        fs["levels"].append(len(q["p"]))
    st = sorted(N_cl)
    Ns = [N_cl[s] for s in st]
    rms = lambda S: (round(math.sqrt(sum(S.values()) / used), 3), ci([S[s] for s in st], Ns, None, np.sqrt))
    out = dict(rule=rule, profiles=used, stations=len(st), median_levels=float(np.median(fs["levels"])),
               rms_sub_level=rms(S_sub), rms_era5_vs_sonde_at_era5_levels=rms(S_res), rms_total=rms(S_tot),
               mean_alternations_T2={f"{c}_{w}": round(float(np.mean(fs[f"alt_{c}_{w}"])), 2)
                                     for c in "uv" for w in ("sonde", "sonde18", "era5")})
    out["reversals"] = {}
    for c in "uv":
        for T in (2, 5):
            x = fs[f"rev_{c}{T}"]
            out["reversals"][f"{c}{T}"] = dict(
                sonde_has=int(sum(a for a, b, e in x)), sonde_at_era5_levels_keeps=int(sum(a and b for a, b, e in x)),
                era5_keeps=int(sum(a and e for a, b, e in x)),
                era5_keeps_of_those_18_levels_keep=int(sum(a and b and e for a, b, e in x)))
    return out


res["between_levels"] = {
    "note": "rms values are [estimate, 95% interval over stations]; sonde_at_era5_levels = the sonde sampled at the 18 "
            "ERA5 level pressures, i.e. a perfect 18-level record",
    "era5_level_spacing_km": [round(float(x), 3) for x in -np.diff(alt_km(P))],
    "all_full_columns": between_levels(rev_keys, "profiles with >=4 levels spanning <=70 and >=100 hPa"),
    "dense": between_levels(dense, f"the same, and no gap over {DENSE_MAX_GAP_KM} km between wind levels"),
}

(HERE / "results.json").write_text(json.dumps(res, indent=1) + "\n")


def write_csv(name, rows):
    with open(HERE / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


write_csv("per_station.csv", per_station)
write_csv("per_month.csv", per_month)
write_csv("per_sector.csv", per_sector)
write_csv("by_altitude.csv", alt_rows)
write_csv("reversals.csv", res["reversals_pooled"])

# ---------------------------------------------------------------- figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#8c8c8c", "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 200})
FIG.mkdir(exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


# 1. error by altitude
fig, ax = plt.subplots(figsize=(3.4, 3.0))
mid = [(r["alt_lo_km"] + r["alt_hi_km"]) / 2 for r in alt_rows]
lo = [r["rmsve"] - r["ci95"][0] for r in alt_rows]; hi = [r["ci95"][1] - r["rmsve"] for r in alt_rows]
ax.errorbar([r["rmsve"] for r in alt_rows], mid, xerr=[lo, hi], color=BLUE, marker="o", ms=4, lw=1.5, capsize=2,
            label="ERA5 − sonde, vector RMS")
ax.plot([r["rms_u_err"] for r in alt_rows], mid, color=BLUE, lw=1, ls="--", label="east–west part")
ax.plot([r["rms_v_err"] for r in alt_rows], mid, color=ORANGE, lw=1, ls="--", label="north–south part")
ax.plot([r["sonde_rms_speed"] for r in alt_rows], mid, color=GREY, lw=1.5, label="sonde RMS speed")
ax.set_xlabel("m/s"); ax.set_ylabel("pressure altitude (km)"); ax.set_xlim(0, None)
ax.legend(loc="upper right", fontsize=7)
ax.set_title(f"{pooled['soundings']} soundings, {len(stations)} stations, 2022 test windows", fontsize=8, color=INK)
save(fig, "by_altitude")

# 2. per month: error and strong-reversal retention
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.6))
mo = [r["month"] for r in per_month]
a1.errorbar(mo, [r["rmsve"] for r in per_month], yerr=[[r["rmsve"] - r["ci95"][0] for r in per_month], [r["ci95"][1] - r["rmsve"] for r in per_month]],
            color=BLUE, marker="o", ms=4, lw=1.5, capsize=2)
a1.axhline(pooled["rmsve"], color=GREY, lw=1, ls=":")
a1.set_ylabel("RMS vector error (m/s)"); a1.set_ylim(0, None); a1.set_xticks(range(1, 13)); a1.set_xlabel("2022 window (month)")
for c, col, dx in (("u", BLUE, -0.12), ("v", ORANGE, 0.12)):
    r_ = [r[f"{c}5_retention"] for r in per_month]
    e_ = [[x - (r[f"{c}5_retention_ci95"][0] or x) for x, r in zip(r_, per_month)], [(r[f"{c}5_retention_ci95"][1] or x) - x for x, r in zip(r_, per_month)]]
    a2.errorbar(np.array(mo) + dx, r_, yerr=e_, color=col, marker="o", ms=4, lw=1.5, capsize=2,
                label={"u": "east–west", "v": "north–south"}[c])
a2.set_ylim(0, 1.05); a2.set_xticks(range(1, 13)); a2.set_xlabel("2022 window (month)")
a2.set_ylabel("share of sonde reversals (±5 m/s)\nthat ERA5 also has"); a2.legend(loc="lower left", fontsize=7)
save(fig, "by_month")

# 3. per station
ps = sorted(per_station, key=lambda r: r["rmsve"])
fig, ax = plt.subplots(figsize=(3.6, max(3, 0.13 * len(ps) + 0.8)))
y = np.arange(len(ps))
ax.errorbar([r["rmsve"] for r in ps], y, xerr=[[r["rmsve"] - (r["ci95"][0] or r["rmsve"]) for r in ps], [(r["ci95"][1] or r["rmsve"]) - r["rmsve"] for r in ps]],
            fmt="o", color=BLUE, ms=3, lw=1, capsize=0)
ax.set_yticks(y); ax.set_yticklabels([f"{(r['name'] or r['station'])[:18].title()} ({r['soundings']})" for r in ps], fontsize=5)
ax.axvline(pooled["rmsve"], color=GREY, lw=1, ls=":")
ax.set_xlabel("RMS vector error (m/s), 95% interval over launch days"); ax.grid(axis="y", visible=False); ax.set_ylim(-0.7, len(ps) - 0.3)
save(fig, "by_station")

# 4. map
fig, ax = plt.subplots(figsize=(6.8, 1.9))
sc = ax.scatter([r["lon"] if r["lon"] <= 180 else r["lon"] - 360 for r in per_station], [r["lat"] for r in per_station],
                s=[6 + r["soundings"] / 4 for r in per_station], c=[r["rmsve"] for r in per_station], cmap="Blues",
                vmin=3, vmax=6, edgecolors=INK2, linewidths=0.4)
ax.set_xlim(-180, 180); ax.set_ylim(-11, 11); ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
fig.colorbar(sc, ax=ax, label="RMS vector error (m/s)", pad=0.01)
save(fig, "map")

# 5. one dense profile where ERA5 loses a north-south reversal that 18 sonde samples keep
example = None
for k in dense:
    q = profiles[k]
    if has_rev(q["v"], 5) and has_rev(at_levels(q, "v"), 5) and not has_rev(q["ev"], 5):
        example = k
        break
if example:
    q = profiles[example]
    inside = (P >= q["p"].min()) & (P <= q["p"].max())
    e18 = era5_at(blocks[example], float(meta[example]["lat"]), float(meta[example]["lon"]), P[inside])
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 3.0), sharey=True)
    for ax, c, i in ((axes[0], "u", 0), (axes[1], "v", 1)):
        ax.plot(q[c], alt_km(q["p"]), color=GREY, lw=1, label="sonde, all levels")
        ax.plot(at_levels(q, c), alt_km(P[inside]), color=ORANGE, marker="o", ms=3, lw=1, label="sonde at ERA5 levels")
        ax.plot(e18[i], alt_km(P[inside]), color=BLUE, marker="s", ms=3, lw=1.5, label="ERA5 test record")
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_xlabel({"u": "east–west wind u (m/s)", "v": "north–south wind v (m/s)"}[c])
    axes[0].set_ylabel("pressure altitude (km)")
    axes[1].legend(fontsize=6, loc="best")
    fig.suptitle(f"{names.get(q['station'], q['station']).title()}, {q['when'][:13]} UTC", fontsize=8)
    save(fig, "example_profile")
    res["example_profile"] = example
    (HERE / "results.json").write_text(json.dumps(res, indent=1) + "\n")

print(json.dumps({k: res[k] for k in ("pooled", "reversals_pooled", "between_levels")}, indent=1))
