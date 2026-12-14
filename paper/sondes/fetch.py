"""IGRA v2.2 station archives -> data/sondes.csv (wind levels at 50-135 hPa, 2021-07-16 00Z to 07-26 00Z).

    python -I paper/sondes/fetch.py CACHE_DIR      (downloads ~113 MB into CACHE_DIR if not already there)
"""
import csv, io, math, sys, urllib.request, zipfile, datetime as dt
from pathlib import Path
import numpy as np

URL = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-por/{}-data.txt.zip"
SITES = {"SNM00048698": "Singapore", "SEM00063985": "Seychelles", "BRM00082332": "Manaus", "KEM00063741": "Nairobi"}
FIRST, LAST = dt.datetime(2021, 7, 16), dt.datetime(2021, 7, 26)


def soundings(lines):
    head, levels = None, []
    for line in lines:
        if line[0] == "#":
            if head:
                yield head, levels
            head, levels = None, []
            if line[13:17] == "2021" and line[18:20] == "07" and line[24:26] != "99":
                when = dt.datetime(2021, 7, int(line[21:23]), int(line[24:26]))
                if FIRST <= when <= LAST:
                    head = (when, line[27:31].strip(), int(line[55:62]) / 1e4, int(line[63:71]) / 1e4)
        elif head:
            etime = int(line[3:8])
            levels.append(dict(
                surface=line[1] == "1",
                t=(etime // 100) * 60 + etime % 100 if etime >= 0 else None,
                p=int(line[9:15]), pflag=line[15].strip(), z=int(line[16:21]),
                wdir=int(line[40:45]), wspd=int(line[46:51])))
    if head:
        yield head, levels


def process(levels):
    """Wind levels with pressure (filled from height in ln p where the level reports height only) and drift."""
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
    if not winds:
        return []
    z0, x, y, prev = winds[0]["z"], 0.0, 0.0, None
    gap = 0.0
    for w in winds:
        # time since launch: reported, else an assumed 5 m/s ascent
        sec = w["t"] if w["t"] is not None else max(w["z"] - z0, 0) / 5.0
        if prev:
            step = max(sec - prev[0], 0)
            x += step * (w["u"] + prev[1]["u"]) / 2
            y += step * (w["v"] + prev[1]["v"]) / 2
        w["dx_km"], w["dy_km"] = x / 1000, y / 1000
        prev = (sec, w)
    return winds


def main(cache):
    cache.mkdir(parents=True, exist_ok=True)
    out = Path(__file__).parent / "data" / "sondes.csv"
    rows = []
    for station, name in SITES.items():
        path = cache / f"{station}-data.txt.zip"
        if not path.exists():
            urllib.request.urlretrieve(URL.format(station), path)
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
            for (when, reltime, lat, lon), levels in soundings(io.TextIOWrapper(f, "ascii")):
                for w in process(levels):
                    if 5000 <= w["p"] <= 13500:
                        rows.append([name, station, when.isoformat(), reltime, lat, lon, round(w["p"] / 100, 2),
                                     w["source"], w["pflag"], w["wdir"], w["wspd"] / 10,
                                     round(w["dx_km"], 1), round(w["dy_km"], 1)])
    with open(out, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("site station nominal_utc release_hhmm lat lon p_hpa p_source pflag wdir_deg wspd_ms drift_east_km drift_north_km".split())
        writer.writerows(rows)
    print(len(rows), "wind levels ->", out)


main(Path(sys.argv[1]))
