"""Pilot: the same soundings against ERA5 at its full 0.25 degree, hourly resolution, to separate ERA5 itself from the
benchmark's regridding (HEALPix nside 64, then a 1 degree grid).

    python -I paper/sondes/2022/native.py CACHE_DIR        (numpy and numcodecs; run compare.py first)

Reads ARCO ERA5 (Google's public copy, anonymous HTTPS) model levels 49-66 at 00 UTC on the 20th of each month of
2022, one hour per test window. Each hour needs four whole-globe chunks (u and v, two level chunks) of about 55 MB,
so the pilot downloads about 2.6 GB; chunks are deleted once the station columns are cut. Writes
data/native_columns.npz and native.json.
"""
import csv, gzip, json, math, sys, urllib.request, datetime as dt, importlib.util
from collections import defaultdict
from pathlib import Path
import numpy as np
import numcodecs

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("era5", HERE.parents[2] / "v2/balloongym/era5.py")
era5 = importlib.util.module_from_spec(spec)
sys.modules["era5"] = era5
spec.loader.exec_module(era5)

STORE = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1"
HOURS = [dt.datetime(2022, m, 20, 0) for m in range(1, 13)]
LEVELS = np.arange(49, 67)
P = np.array([era5.level_pressure_pa(int(k)) / 100 for k in LEVELS])
LOGP = np.log(P)
CHUNK = 18  # model levels per chunk; levels 49-66 are indices 48-65, chunks 2 (36-53) and 3 (54-71)
B = 2000
rng = np.random.default_rng(0)

cache = Path(sys.argv[1])
cache.mkdir(parents=True, exist_ok=True)
meta = json.loads(urllib.request.urlopen(f"{STORE}/.zmetadata").read())["metadata"]
spec_u = meta["u_component_of_wind/.zarray"]
assert spec_u["chunks"] == [1, CHUNK, 721, 1440] and spec_u["dtype"] == "<f4" and spec_u["order"] == "C"
codec = numcodecs.get_codec(spec_u["compressor"])


def codec_for(a):
    return numcodecs.get_codec(a["compressor"])


def array(name, index):
    a = meta[f"{name}/.zarray"]
    raw = urllib.request.urlopen(f"{STORE}/{name}/{index}").read()
    return np.frombuffer(codec_for(a).decode(raw), dtype=a["dtype"])


lat, lon = array("latitude", 0), array("longitude", 0)
assert lat[0] == 90 and lat[-1] == -90 and lon[0] == 0 and np.allclose(np.diff(lon), 0.25)
hyb = array("hybrid", 0)
assert np.array_equal(hyb[48:66], LEVELS)


def time_index(when):
    i = int((when - dt.datetime(1900, 1, 1)).total_seconds() // 3600)
    per = meta["time/.zarray"]["chunks"][0]
    t = array("time", i // per)
    assert int(t[i % per]) == i, "time axis is not hours since 1900"  # units: hours since 1900-01-01
    return i


def field(var, t):
    """(18, 721, 1440) for levels 49-66 at time index t"""
    parts = []
    for c in (2, 3):
        path = cache / f"{var}.{t}.{c}"
        if not path.exists():
            urllib.request.urlretrieve(f"{STORE}/{var}/{t}.{c}.0.0", path)
        block = np.frombuffer(codec.decode(path.read_bytes()), "<f4").reshape(CHUNK, 721, 1440)
        parts.append(block)
        path.unlink()
    full = np.concatenate(parts)  # model levels 37..72: level n is row n - 37
    return full[LEVELS[0] - 37:LEVELS[-1] - 37 + 1]


# sonde levels and the common record's values there, from compare.py
soundings = {s["key"]: s for s in csv.DictReader(open(HERE / "data/soundings.csv"))}
levels = defaultdict(list)
for r in csv.DictReader(gzip.open(HERE / "data/matched.csv.gz", "rt")):
    levels[r["key"]].append(r)
wanted = {h: [k for k in levels if soundings[k]["nominal_utc"] == h.isoformat()] for h in HOURS}

out = HERE / "data/native_columns.npz"
if out.exists():
    saved = np.load(out)
    assert saved["u"].shape[1] == len(LEVELS)
    cols = {str(k): (u, v) for k, u, v in zip(saved["key"], saved["u"], saved["v"])}
else:
    cols = {}
    for h in HOURS:
        t = time_index(h)
        U, V = field("u_component_of_wind", t), field("v_component_of_wind", t)
        for k in wanted[h]:
            y, x = float(soundings[k]["lat"]), float(soundings[k]["lon"]) % 360
            fy, fx = (90 - y) / 0.25, x / 0.25
            j, i = int(fy), int(fx)
            wy, wx = fy - j, fx - i
            ii = (i + 1) % 1440
            col = lambda F: ((1 - wy) * ((1 - wx) * F[:, j, i] + wx * F[:, j, ii]) + wy * ((1 - wx) * F[:, j + 1, i] + wx * F[:, j + 1, ii]))
            cols[k] = (col(U), col(V))
        print(h, len(wanted[h]), "soundings", flush=True)
    keys = sorted(cols)
    np.savez_compressed(out, key=np.array(keys), u=np.array([cols[k][0] for k in keys]), v=np.array([cols[k][1] for k in keys]),
                        model_level=LEVELS, hours=np.array([h.isoformat() for h in HOURS]), source=STORE)

# compare on the same soundings and levels
prof = {}
for k, (cu, cv) in cols.items():
    rows = levels[k]
    p = np.array([float(r["p_hpa"]) for r in rows])
    order = np.argsort(-p)
    get = lambda c: np.array([float(r[c]) for r in rows])[order]
    lp = np.log(p[order])
    prof[k] = dict(station=rows[0]["station"], p=p[order], u=get("sonde_u"), v=get("sonde_v"), cu=get("era5_u"), cv=get("era5_v"),
                   nu=np.interp(lp, LOGP, cu), nv=np.interp(lp, LOGP, cv))
keys = sorted(prof)


def mse(q, a, b):
    return float(np.mean((q[a] - q["u"]) ** 2 + (q[b] - q["v"]) ** 2))


by = defaultdict(list)
for k in keys:
    by[prof[k]["station"]].append(k)
st = sorted(by)
Sn = np.array([sum(mse(prof[k], "nu", "nv") for k in by[s]) for s in st])
Sc = np.array([sum(mse(prof[k], "cu", "cv") for k in by[s]) for s in st])
N = np.array([len(by[s]) for s in st], float)
W = rng.multinomial(len(st), np.full(len(st), 1 / len(st)), size=B).astype(float)
rn, rc = np.sqrt(W @ Sn / (W @ N)), np.sqrt(W @ Sc / (W @ N))
pct = lambda x: [round(float(a), 3) for a in np.percentile(x, [2.5, 97.5])]
result = dict(hours=[h.isoformat() for h in HOURS], soundings=len(keys), stations=len(st),
              levels=int(sum(len(prof[k]["p"]) for k in keys)),
              rmsve_native=round(float(np.sqrt(Sn.sum() / N.sum())), 3), rmsve_native_ci95=pct(rn),
              rmsve_benchmark_record=round(float(np.sqrt(Sc.sum() / N.sum())), 3), rmsve_benchmark_record_ci95=pct(rc),
              difference_native_minus_record=round(float(np.sqrt(Sn.sum() / N.sum()) - np.sqrt(Sc.sum() / N.sum())), 3),
              difference_ci95=pct(rn - rc), note="station-cluster bootstrap, paired; sounding-weighted RMS vector error")
full = [k for k in keys if len(prof[k]["p"]) >= 4 and prof[k]["p"].min() <= 70 and prof[k]["p"].max() >= 100]
rev = lambda x, T: bool(x.max() > T and x.min() < -T)
result["reversals"] = {f"{c}{T}": dict(profiles=len(full), sonde_has=sum(rev(prof[k][c], T) for k in full),
                                       native_keeps=sum(rev(prof[k][c], T) and rev(prof[k]["n" + c], T) for k in full),
                                       record_keeps=sum(rev(prof[k][c], T) and rev(prof[k]["c" + c], T) for k in full))
                       for c in "uv" for T in (2, 5)}
sd = lambda c: round(float(np.concatenate([prof[k][c] for k in keys]).std()), 2)
result["sd_v"] = dict(sonde=sd("v"), native=sd("nv"), record=sd("cv"))
result["sd_u"] = dict(sonde=sd("u"), native=sd("nu"), record=sd("cu"))
(HERE / "native.json").write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result, indent=1))
