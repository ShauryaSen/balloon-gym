"""Cut the ERA5 test records around each sounding: the benchmark's own 2022 records, read only.

    python -I extract_era5.py RECORDS_DIR soundings.csv OUT.npz
    (RECORDS_DIR is ~/balloongym-transfer/records/era5_test_coarse on Unicorn; needs numpy only)

For every sounding whose nominal time is within 1 h of a six-hourly frame, keeps an 8 x 8 block of grid points
(rows j-3..j+4, columns i-3..i+4 around the cell holding the launch point, longitudes wrapping) of u and v at all
18 model levels in that frame, exactly as stored (float16). That is enough for bilinear sampling up to 3 degrees
from the launch point, which covers drift through the balloon band. Also records each file's SHA-256 and source.
"""
import csv, hashlib, json, sys, datetime as dt
from pathlib import Path
import numpy as np

root, table, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
manifest = json.loads((root / "manifest.json").read_text())
rows = list(csv.DictReader(open(table)))
keys, frames, j0s, i0s, us, vs = [], [], [], [], [], []
files = {}
for seg in manifest["segments"]:
    window = int(seg["month"][5:7])
    path = root / seg["file"]
    files[seg["file"]] = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as r:
        U, V, hours, lat, lon = r["u"], r["v"], r["hours"], r["latitude"], r["longitude"]
        start = dt.datetime.fromisoformat(str(r["start_time"]))
        source, levels = str(r["source"]), r["model_level"].tolist()
    assert lat[0] > lat[-1] and np.allclose(np.diff(lat), -1) and np.allclose(np.diff(lon), 1) and lon[0] == 0
    for s in rows:
        if int(s["window"]) != window:
            continue
        h = (dt.datetime.fromisoformat(s["nominal_utc"]) - start).total_seconds() / 3600
        t = np.flatnonzero(np.abs(hours - h) <= 1)
        if not t.size:
            continue
        j = int(np.floor(lat[0] - float(s["lat"])))
        i = int(np.floor(float(s["lon"]) % 360 - lon[0]))
        rws = np.arange(j - 3, j + 5)
        if rws[0] < 0 or rws[-1] >= lat.size:
            continue
        cols = np.arange(i - 3, i + 5) % lon.size
        keys.append(s["key"]); frames.append(int(t[0])); j0s.append(j - 3); i0s.append(i - 3)
        us.append(U[t[0]][:, rws][:, :, cols]); vs.append(V[t[0]][:, rws][:, :, cols])
    print(seg["file"], len(keys), flush=True)
np.savez_compressed(out, key=np.array(keys), frame=np.array(frames), j0=np.array(j0s), i0=np.array(i0s),
                    u=np.stack(us), v=np.stack(vs), latitude=lat, longitude=lon, model_level=np.array(levels),
                    altitude_km=np.array(manifest["altitude_km"]), source=source,
                    sha256=json.dumps(files, sort_keys=True))
print(len(keys), "soundings ->", out)
