"""IGRA v2.2 soundings in the 2022 test windows, inside the benchmark's launch band, at balloon altitudes.

    python -I paper/sondes/2022/fetch.py CACHE_DIR

Downloads the IGRA station list and the period-of-record archive of every station within 10 degrees of the equator
whose record reaches 2022 (about 1.8 GB, kept in CACHE_DIR and reused), then writes into data/:

  soundings.csv  one row per sounding whose nominal time is in a test window (with header lat/lon and data sources)
  sondes.csv.gz  its wind levels between 50 and 136 hPa: pressure, wind, estimated drift from the launch point

Test windows (v2/scripts/transfer_records.py, split era5_test_coarse): 240 h from 00 UTC on the 16th of each month
of 2022, 41 six-hourly frames. Launch band (v2/balloongym/sim/fidelity.py LAUNCH_BAND): 10 S to 10 N.
"""
import csv, gzip, io, math, sys, urllib.request, zipfile, datetime as dt
from pathlib import Path
import numpy as np

BASE = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive"
LIST_URL = f"{BASE}/doc/igra2-station-list.txt"
DATA_URL = f"{BASE}/access/data-por/{{}}-data.txt.zip"
LAT_BAND = (-10.0, 10.0)
YEAR = 2022
P_LOW, P_HIGH = 5000, 13600  # Pa kept in sondes.csv.gz; ERA5 levels 49-66 span 52.9-133.9 hPa
WINDOWS = [(dt.datetime(YEAR, m, 16), dt.datetime(YEAR, m, 16) + dt.timedelta(hours=240)) for m in range(1, 13)]
OUT = Path(__file__).parent / "data"


def stations(cache):
    path = cache / "igra2-station-list.txt"
    if not path.exists():
        urllib.request.urlretrieve(LIST_URL, path)
    for line in path.read_text().splitlines():
        if not line[12:30].strip():  # a few entries give no position
            continue
        lat, lon, last = float(line[12:20]), float(line[21:30]), int(line[77:81])
        if LAT_BAND[0] <= lat <= LAT_BAND[1] and last >= YEAR:
            yield line[0:11], lat, lon, line[41:71].strip()


def window_of(when):
    for i, (a, b) in enumerate(WINDOWS):
        if a <= when <= b:
            return i + 1
    return None


def soundings(lines):
    """(header, levels) for each sounding whose nominal time falls in a test window"""
    head, levels = None, []
    for line in lines:
        if line[0] == "#":
            if head:
                yield head, levels
            head, levels = None, []
            if line[13:17] != str(YEAR) or line[24:26] == "99":
                continue
            when = dt.datetime(YEAR, int(line[18:20]), int(line[21:23]), int(line[24:26]))
            month = window_of(when)
            if month:
                head = dict(when=when, window=month, release=line[27:31].strip(), p_src=line[37:45].strip(),
                            np_src=line[46:54].strip(), lat=int(line[55:62]) / 1e4, lon=int(line[63:71]) / 1e4)
        elif head:
            etime = int(line[3:8])
            levels.append(dict(
                t=(etime // 100) * 60 + etime % 100 if etime >= 0 else None,
                p=int(line[9:15]), pflag=line[15].strip(), z=int(line[16:21]),
                wdir=int(line[40:45]), wspd=int(line[46:51])))
    if head:
        yield head, levels


def process(levels):
    """Wind levels with pressure (from height in ln p where only height is reported) and drift (as paper/sondes)"""
    ref = sorted({(l["z"], math.log(l["p"])) for l in levels if l["p"] > 0 and l["z"] > -1000})
    if len(ref) < 2:
        return []
    zs, lps = map(np.array, zip(*ref))
    winds = []
    for l in levels:
        if not (0 <= l["wdir"] <= 360 and l["wspd"] >= 0):  # -8888 removed by QA, -9999 missing
            continue
        p, z, source = l["p"], l["z"], "reported"
        if p <= 0:
            if not zs[0] <= z <= zs[-1]:
                continue
            p, source = math.exp(np.interp(z, zs, lps)), "from_height"
        elif z <= -1000:
            z = float(np.interp(math.log(p), lps[::-1], zs[::-1]))
        s, d = l["wspd"] / 10, math.radians(l["wdir"])  # direction the wind blows FROM, clockwise from north
        winds.append(dict(l, p=p, z=z, source=source, u=-s * math.sin(d), v=-s * math.cos(d)))
    winds.sort(key=lambda w: -w["p"])
    # one wind per pressure: a level reported twice (e.g. mandatory and significant) keeps its first entry
    seen, unique = set(), []
    for w in winds:
        key = round(w["p"])
        if key not in seen:
            seen.add(key)
            unique.append(w)
    winds = unique
    if not winds:
        return []
    z0, x, y, prev = winds[0]["z"], 0.0, 0.0, None
    for w in winds:
        sec = w["t"] if w["t"] is not None else max(w["z"] - z0, 0) / 5.0  # reported, else 5 m/s ascent assumed
        if prev:
            step = max(sec - prev[0], 0)
            x += step * (w["u"] + prev[1]["u"]) / 2
            y += step * (w["v"] + prev[1]["v"]) / 2
        w["dx_km"], w["dy_km"], w["sec"] = x / 1000, y / 1000, sec
        prev = (sec, w)
    return winds


def main(cache):
    cache.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    heads, rows, listed = [], [], []
    for station, lat, lon, name in stations(cache):
        path = cache / f"{station}-data.txt.zip"
        if not path.exists():
            try:
                urllib.request.urlretrieve(DATA_URL.format(station), path)
            except Exception as e:  # a listed station without an archive
                print("no archive", station, e)
                continue
        listed.append((station, name, lat, lon))
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
            for h, levels in soundings(io.TextIOWrapper(f, "ascii")):
                winds = process(levels)
                band = [w for w in winds if P_LOW <= w["p"] <= P_HIGH]
                key = f"{station}_{h['when']:%Y%m%d%H}"
                heads.append([key, station, h["window"], h["when"].isoformat(), h["release"], h["lat"], h["lon"],
                              h["p_src"], h["np_src"], len(levels), len(winds), len(band),
                              round(min((w["p"] for w in winds), default=float("nan")) / 100, 1)])
                for w in band:
                    rows.append([key, station, round(w["p"] / 100, 2), w["source"], w["pflag"],
                                 w["wdir"], w["wspd"] / 10, round(w["sec"]), round(w["dx_km"], 1), round(w["dy_km"], 1)])
    with open(OUT / "stations_listed.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow("station name lat lon".split())
        out.writerows(listed)
    with open(OUT / "soundings.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow("key station window nominal_utc release_hhmm lat lon p_src np_src levels wind_levels "
                     "band_wind_levels top_wind_hpa".split())
        out.writerows(heads)
    with gzip.open(OUT / "sondes.csv.gz", "wt", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow("key station p_hpa p_source pflag wdir_deg wspd_ms elapsed_s drift_east_km drift_north_km".split())
        out.writerows(rows)
    print(len(listed), "stations,", len(heads), "soundings in the windows,", len(rows), "wind levels at 50-136 hPa")


main(Path(sys.argv[1]))
