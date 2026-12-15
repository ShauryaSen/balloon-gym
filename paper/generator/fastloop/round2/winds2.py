"""Launch-band wind statistics of each candidate's files, first third (frames 0-13, 0-78 h) vs last third
(frames 27-40, 162-240 h), with metrics.py (stratodiff calibrated-noise): opposing-wind share, u and v
correlation of departures from the zonal mean at 1/3/5 level separations, and the 24-h change (cos-lat weighted
RMS |V(t+24 h) - V(t)| over levels, as segments.py). Months pooled by plain mean. Reads no 2021/2022 file.

    python winds2.py OUT.json NAME=f1,f2,f3 ...
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import Band, departure_cov, lag_from_matrix, load, opposing, to_corr  # noqa: E402

SEG = {"first": (0, 14), "last": (27, 41)}


def change24(u, v, lat):
    b = Band(lat)
    du, dv = b(u)[4:] - b(u)[:-4], b(v)[4:] - b(v)[:-4]
    w = b.w[None, None, :, None]
    return float(np.sqrt(((du ** 2 + dv ** 2) * w).sum() / (w.sum() * du.shape[0] * du.shape[1] * du.shape[3])))


def one(path):
    assert not any(y in str(path) for y in ("2021", "2022")), path
    u, v, alt, lat = load(path)
    r = {}
    for s, (a, b) in SEG.items():
        if b > u.shape[0]:
            continue
        uu, vv = u[a:b], v[a:b]
        lag = lag_from_matrix(to_corr(departure_cov(uu, vv, lat)[0]), alt)
        r[s] = {"opp": opposing(uu, vv, lat), "u": [lag["u"][k] for k in (1, 3, 5)],
                "v": [lag["v"][k] for k in (1, 3, 5)], "chg24": change24(uu, vv, lat)}
    return r


def main(out, specs):
    out = Path(out)
    res = json.loads(out.read_text()) if out.exists() else {}
    for spec in specs:
        name, files = spec.split("=", 1)
        if name in res:
            continue
        per = {f: one(f) for f in files.split(",")}
        pooled = {}
        for s in SEG:
            rows = [p[s] for p in per.values() if s in p]
            if rows:
                pooled[s] = {k: (np.mean([r[k] for r in rows], 0).tolist()) for k in rows[0]}
        res[name] = {"files": per, "pooled": pooled}
        print(name, json.dumps(pooled), flush=True)
        out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
