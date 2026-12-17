"""Training-weather variants for the fast loop, made on CPU from existing records, plus their column statistics.

    python variants.py build  OUT_DIR [--months 01 04 07]   # writes OUT_DIR/<variant>/2019-MM-16.npz
    python variants.py stats  JSON RECORD.npz ...           # launch-band column statistics (stats.py), per record

Every variant keeps the grid, hours and metadata of its parent record. "Waves" are departures from the zonal
mean (mean over longitude); "mean" is the zonal mean. Covariances are 36 x 36 (18 levels x u, v) of the waves,
one per latitude row, pooled over rows within +/-2 degrees, all times and longitudes.

  b      tuned mean + tuned waves re-coloured to ERA5 2007-2019 covariance (same calendar month, the archive
         window starting nearest the 16th in each of 13 years). T = C_ref^1/2 C_gen^-1/2 per latitude.
  bv     tuned waves given ERA5 2007-2019 variances only (tuned level x (u, v) correlation kept)
  bc     tuned waves given ERA5 2007-2019 correlation only (tuned variances kept)
  bA     as b with the transform blended, (1 - A) I + A T, A in percent (hill-climb option --blend)
  c1     tuned mean + ERA5 2019 waves (same dates)
  c2     ERA5 2019 mean + tuned waves
  d      ERA5 2019 mean + ERA5 2019 waves whose level x (u, v) correlation is replaced by tuned's, keeping ERA5's
         variances: C* = S_e R_tuned S_e
  e      ERA5 2019 slowed in time (Catmull-Rom resampling at s x 6 h) so its launch-band 24-h change equals tuned's
No 2021 or 2022 record is read. Reference years: ERA5 2007-2019 (archive pool) and 2019 (training records).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats  # noqa: E402  (paper/generator/stats.py, copied alongside on the cluster)

ROOT = Path.home() / "balloongym-transfer"
POOL = Path("/scratch/sps252/balloongym-transfer/records/era5_pool")
ERA = ROOT / "records/era5_train/era5_tropics_2019-{m}_l18_6h.npz"
TUNED = ROOT / "cbottle/tuned/2019-{m}-16.npz"
POOL_ROWS = 2


def load(path):
    with np.load(path) as d:
        meta = {k: d[k] for k in d.files if k not in ("u", "v")}
        x = np.concatenate([d["u"], d["v"]], 1).astype(np.float32)  # (t, 36, lat, lon), file order
    assert x.shape == (41, 36, 61, 360) and np.isfinite(x).all(), path
    assert not any(y in str(path) for y in ("2021", "2022")), path
    return x, meta


def save(path, x, meta, note):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(meta, source=np.array(f"{meta['source']} | fastloop {note}"))
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, u=x[:, :18].astype(np.float16), v=x[:, 18:].astype(np.float16), **meta)
    tmp.replace(path)
    print("wrote", path, flush=True)


def split(x):
    m = x.mean(-1, keepdims=True)
    return m, x - m


def row_cov(a):
    """(lat, 36, 36) covariance of waves a (t, 36, lat, lon), pooled over +/-POOL_ROWS rows."""
    c = np.einsum("tilk,tjlk->lij", a, a, optimize=True) / (a.shape[0] * a.shape[-1])
    n = c.shape[0]
    return np.stack([c[max(0, j - POOL_ROWS):j + POOL_ROWS + 1].mean(0) for j in range(n)])


def msqrt(c, inv=False, eps=1e-6):
    e, v = np.linalg.eigh(c)
    e = np.maximum(e, eps * e.max(-1, keepdims=True))
    return (v * e[..., None, :] ** (-0.5 if inv else 0.5)) @ np.swapaxes(v, -1, -2)


def apply(t, a):
    return np.einsum("lij,tjlk->tilk", t, a, optimize=True).astype(np.float32)


def corr_swap(c_keep, c_corr):
    s = np.sqrt(np.einsum("lii->li", c_keep))
    d = np.sqrt(np.einsum("lii->li", c_corr))
    return c_corr / (d[:, :, None] * d[:, None, :]) * (s[:, :, None] * s[:, None, :])


def archive_cov(m, cache):
    f = cache / f"cov_era5_2007_2019_{m}.npz"
    if f.exists():
        return np.load(f)["cov"]
    covs, used = [], []
    for year in range(2007, 2020):
        files = sorted(POOL.glob(f"era5_tropics_{year}-{m}-*_l18_6h.npz"))
        best = min(files, key=lambda p: abs(int(p.name.split("-")[2].split("_")[0]) - 16))
        covs.append(row_cov(split(load(best)[0])[1]))
        used.append(best.name)
    cov = np.mean(covs, 0)
    np.savez(f, cov=cov, files=np.array(used))
    return cov


BAND = np.abs(np.arange(30, -31, -1)) <= 10  # file order: latitude 30 .. -30
WLAT = np.cos(np.deg2rad(np.arange(30, -31, -1)))[BAND]


def change24(x):
    """Launch-band, cos-weighted mean |V(t) - V(t - 24 h)| over levels and columns (x in file latitude order)."""
    y = x[:, :, BAND]
    d = np.hypot(y[4:, :18] - y[:-4, :18], y[4:, 18:] - y[:-4, 18:])
    return float((d.mean((0, 1, 3)) * WLAT).sum() / WLAT.sum())


def warp(x, s):
    """Frames at times s * 6 h * i, cubic (Catmull-Rom) in time."""
    p = s * np.arange(x.shape[0])
    i = np.clip(np.floor(p).astype(int), 0, x.shape[0] - 2)
    f = (p - i)[:, None, None, None]
    g = lambda k: x[np.clip(k, 0, x.shape[0] - 1)]
    p0, p1, p2, p3 = g(i - 1), g(i), g(i + 1), g(i + 2)
    return (p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)))).astype(np.float32)


def build(a):
    out = Path(a.out)
    blends = [int(b) for b in a.blend]
    for m in a.months:
        if not Path(str(TUNED).format(m=m)).exists():
            print("tuned not yet exported:", m, flush=True)
            continue
        tgt = lambda v: out / v / f"2019-{m}-16.npz"
        wanted = ["b", "bv", "bc", "c1", "c2", "d", "e"] + [f"b{b}" for b in blends]
        if all(tgt(v).exists() for v in wanted):
            continue
        g, gmeta = load(str(TUNED).format(m=m))
        e, emeta = load(str(ERA).format(m=m))
        assert str(gmeta["start_time"]) == str(emeta["start_time"]), m
        gm, ga = split(g)
        em, ea = split(e)
        cg, ce = row_cov(ga), row_cov(ea)
        ca = archive_cov(m, Path(a.cache))
        tb = msqrt(ca) @ msqrt(cg, inv=True)
        info = {}
        if not tgt("b").exists():
            save(tgt("b"), gm + apply(tb, ga), gmeta, "b: tuned waves recoloured to ERA5 2007-2019 covariance")
        if not tgt("bv").exists():
            t = msqrt(corr_swap(ca, cg)) @ msqrt(cg, inv=True)
            save(tgt("bv"), gm + apply(t, ga), gmeta, "bv: tuned waves with ERA5 2007-2019 variances, tuned correlation")
        if not tgt("bc").exists():
            t = msqrt(corr_swap(cg, ca)) @ msqrt(cg, inv=True)
            save(tgt("bc"), gm + apply(t, ga), gmeta, "bc: tuned waves with ERA5 2007-2019 correlation, tuned variances")
        for b in blends:
            if not tgt(f"b{b}").exists():
                t = (1 - b / 100) * np.eye(36) + b / 100 * tb
                save(tgt(f"b{b}"), gm + apply(t, ga), gmeta, f"b{b}: blend {b}% of the b transform")
        if not tgt("c1").exists():
            save(tgt("c1"), gm + ea, gmeta, "c1: tuned zonal mean + ERA5 2019 waves")
        if not tgt("c2").exists():
            save(tgt("c2"), em + ga, emeta, "c2: ERA5 2019 zonal mean + tuned waves")
        if not tgt("d").exists():
            td = msqrt(corr_swap(ce, cg)) @ msqrt(ce, inv=True)
            save(tgt("d"), em + apply(td, ea), emeta, "d: ERA5 2019 with tuned level x (u,v) wave correlation")
        if not tgt("e").exists():
            goal, lo, hi = change24(g), 0.3, 1.0
            for _ in range(14):
                s = 0.5 * (lo + hi)
                lo, hi = (s, hi) if change24(warp(e, s)) < goal else (lo, s)
            s = 0.5 * (lo + hi)
            info = {"month": m, "tuned_change24": goal, "era5_change24": change24(e), "s": s,
                    "warped_change24": change24(warp(e, s))}
            print(info, flush=True)
            save(tgt("e"), warp(e, s), emeta, f"e: ERA5 2019 slowed by s={s:.3f} to tuned 24-h change")
            with (out / "e" / f"warp-{m}.json").open("w") as f:
                json.dump(info, f)


def column_stats(path):
    o, _ = stats.file_stats(path)
    band = lambda k: o[k].reshape(stats.DAYS, stats.SECTORS, *o[k].shape[1:])[:, :12].sum((0, 1))
    w, wu, w24 = band("w"), band("w_usable"), band("w24")
    return {"opp": float(band("opp") / wu), "opp_den": float(wu), "w": float(w), "w24": float(w24.sum()),
            "urev_n": float(band("urev")), "vrev_n": float(band("vrev")), "opp_n": float(band("opp")),
            "shear_n": float(band("shear").sum()), "chg24_n": float(band("chg24").sum())}


def stats_cmd(a):
    out = Path(a.json)
    table = json.loads(out.read_text()) if out.exists() else {}
    for p in a.records:
        if p not in table:
            table[p] = column_stats(p)
            print(p, round(100 * table[p]["opp"], 1), flush=True)
            out.write_text(json.dumps(table, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("out")
    b.add_argument("--months", nargs="+", default=["01", "04", "07"])
    b.add_argument("--blend", nargs="*", default=[])
    b.add_argument("--cache", default=str(Path(__file__).resolve().parent))
    s = sub.add_parser("stats")
    s.add_argument("json")
    s.add_argument("records", nargs="+")
    a = ap.parse_args()
    build(a) if a.cmd == "build" else stats_cmd(a)


if __name__ == "__main__":
    main()
