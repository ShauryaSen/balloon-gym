"""Gaussian random wind fitted to tropical ERA5 2007-2019 ("gp_fitted_era5"). NumPy only.

fit       per-height mean of u and v, the 36 x 36 covariance of (u, v) over the 18 heights, and the
          anomaly correlation against time lag (6-72 h), longitude lag (1-30 deg) and latitude lag (1-12 deg),
          all over the station-keeping launch band |lat| <= 10. Each axis gets a powered-exponential
          correlation exp(-(d / l) ** p), p in (0, 2], fitted by least squares to those lags.
generate  windows on the transfer grid (41 x 18 x 61 x 360, 6 h, 1 deg, 30S-30N): mean plus a separable
          Gaussian field, time x latitude x longitude x (u, v, height), drawn jointly over the whole window.
          Same file format as records/gp.

    python transfer_gpfit.py fit --out fit.npz POOL_RECORD.npz ...      (refuses 2020 and later)
    python transfer_gpfit.py generate --fit fit.npz --template ERA5.npz --out DIR --first 0 --count 312
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

BAND = 10.0
TLAGS, XLAGS, YLAGS = np.arange(1, 13), np.arange(1, 31), np.arange(1, 13)   # 6 h steps, deg, deg
STEP_H = 6.0


def load(path):
    """u, v as float64 (time, level ascending, lat ascending, lon ascending) and the sorted axes."""
    with np.load(path) as d:
        ax = {k: np.asarray(d[k], float) for k in ("hours", "altitude_km", "latitude", "longitude")}
        u, v = d["u"].astype(np.float32), d["v"].astype(np.float32)
    ia, il, io = (np.argsort(ax[k]) for k in ("altitude_km", "latitude", "longitude"))
    u, v = (x[:, ia][:, :, il][:, :, :, io] for x in (u, v))
    return u, v, {k: np.sort(x) for k, x in ax.items()}


def empty():
    c = 36
    acc = dict(n=0, s1=np.zeros(c), s2=np.zeros((c, c)))
    for name, lags in (("t", TLAGS), ("y", YLAGS), ("x", XLAGS)):
        acc.update({name + "_p": np.zeros((len(lags), c)), name + "_a": np.zeros((len(lags), c)),
                    name + "_b": np.zeros((len(lags), c)), name + "_n": np.zeros(len(lags))})
    return acc


def accumulate(path):
    acc = empty()
    u, v, ax = load(path)
    keep = np.abs(ax["latitude"]) <= BAND
    x = np.concatenate([u[:, :, keep], v[:, :, keep]], axis=1).transpose(0, 2, 3, 1).astype(np.float64)  # t, y, x, 36
    flat = x.reshape(-1, x.shape[-1])
    acc["n"] += len(flat)
    acc["s1"] += flat.sum(0)
    acc["s2"] += flat.T @ flat
    for name, lags, axis in (("t", TLAGS, 0), ("y", YLAGS, 1), ("x", XLAGS, 2)):
        for i, k in enumerate(lags):
            if axis == 2:                                 # longitude is periodic
                a, b = x, np.roll(x, -k, axis=2)
            else:
                a, b = np.take(x, range(0, x.shape[axis] - k), axis), np.take(x, range(k, x.shape[axis]), axis)
            acc[name + "_p"][i] += (a * b).sum(axis=tuple(range(3)))
            acc[name + "_a"][i] += a.sum(axis=tuple(range(3)))
            acc[name + "_b"][i] += b.sum(axis=tuple(range(3)))
            acc[name + "_n"][i] += a[..., 0].size
    return acc, ax


def powexp(d, ell, p):
    return np.exp(-(np.abs(d) / ell) ** p)


def fit_axis(lags, rho):
    """Least squares for exp(-(d/l)**p) over a grid of p, l given p by a fine 1-D search. No outside targets."""
    best = None
    for p in np.linspace(0.25, 2.0, 71):
        for ell in np.geomspace(lags[0] / 20, lags[-1] * 200, 4000):
            r = np.sum((powexp(lags, ell, p) - rho) ** 2)
            if best is None or r < best[0]:
                best = (r, ell, p)
    return dict(length=float(best[1]), power=float(best[2]), rss=float(best[0]))


def fit(args):
    paths = sorted(Path(p) for p in args.records)
    for p in paths:
        m = re.search(r"(\d{4})-\d{2}", p.name)
        if not m or int(m[1]) > 2019:
            raise SystemExit(f"fit uses 2007-2019 only: {p}")
    from concurrent.futures import ProcessPoolExecutor
    acc = empty()
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (p, (part, ax)) in enumerate(zip(paths, pool.map(accumulate, paths))):
            for k in acc:
                acc[k] = acc[k] + part[k]
            print(f"{i + 1}/{len(paths)} {p.name}", flush=True)
    mu = acc["s1"] / acc["n"]
    cov = acc["s2"] / acc["n"] - np.outer(mu, mu)
    var = np.trace(cov)
    out = dict(mean=mu, cov=cov, altitude_km=ax["altitude_km"], n_records=len(paths), band_deg=BAND)
    report = dict(records=[p.name for p in paths], band_deg=BAND, n_columns_times=int(acc["n"]),
                  mean_u=mu[:18].tolist(), mean_v=mu[18:].tolist(), sd_u=np.sqrt(np.diag(cov)[:18]).tolist(),
                  sd_v=np.sqrt(np.diag(cov)[18:]).tolist(), kernels={})
    for name, lags, unit in (("t", TLAGS * STEP_H, "h"), ("y", YLAGS.astype(float), "deg"), ("x", XLAGS.astype(float), "deg")):
        n = acc[name + "_n"][:, None]
        lagcov = acc[name + "_p"] / n - mu * (acc[name + "_a"] + acc[name + "_b"]) / n + mu ** 2
        rho = lagcov.sum(1) / var
        k = fit_axis(lags, rho)
        out[f"{name}_length"], out[f"{name}_power"] = k["length"], k["power"]
        report["kernels"][name] = dict(unit=unit, lags=lags.tolist(), empirical=rho.tolist(),
                                       fitted=powexp(lags, k["length"], k["power"]).tolist(), **k)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report["kernels"].items()}, indent=1))


def root(kernel):
    """Symmetric square root of a correlation matrix; negative eigenvalues (round-off) are clipped."""
    w, q = np.linalg.eigh(kernel)
    clipped = float(-w[w < 0].sum() / w.sum())
    return (q * np.sqrt(np.clip(w, 0, None))) @ q.T, clipped


def generate(args):
    f = np.load(args.fit)
    _, _, ax = load(args.template)
    t, alt, lat, lon = ax["hours"], ax["altitude_km"], ax["latitude"], ax["longitude"]
    if not np.allclose(alt, f["altitude_km"], atol=2e-3):
        raise SystemExit("altitude grid differs from the fit")
    dt = np.abs(t[:, None] - t[None])
    dy = np.abs(lat[:, None] - lat[None])
    dx = np.abs(lon[:, None] - lon[None])
    dx = np.minimum(dx, 360 - dx)
    dx = 360 / np.pi * np.sin(np.pi * dx / 360)          # chordal distance on the circle, in degrees
    roots = {}
    for name, d in (("t", dt), ("y", dy), ("x", dx)):
        roots[name], clipped = root(powexp(d, float(f[f"{name}_length"]), float(f[f"{name}_power"])))
        if clipped > 1e-3:
            raise SystemExit(f"{name} kernel is not positive definite on this grid ({clipped:.2e})")
    w, q = np.linalg.eigh(f["cov"])
    croot = (q * np.sqrt(np.clip(w, 0, None))) @ q.T
    args.out.mkdir(parents=True, exist_ok=True)
    for i in range(args.first, args.first + args.count):
        out = args.out / f"gp_fitted_{i:04d}.npz"
        if out.exists():
            continue
        seed = 20190000 + i
        z = np.random.default_rng(seed).standard_normal((len(t), len(lat), len(lon), 36), dtype=np.float32)
        z = np.einsum("ab,bjkc->ajkc", roots["t"].astype(np.float32), z)
        z = np.einsum("ab,ibkc->iakc", roots["y"].astype(np.float32), z)
        z = np.einsum("ab,ijbc->ijac", roots["x"].astype(np.float32), z)
        z = z @ croot.T.astype(np.float32) + f["mean"].astype(np.float32)
        uv = z.transpose(0, 3, 1, 2)                     # t, 36, lat, lon
        if not np.isfinite(uv).all():
            raise SystemExit("non-finite wind")
        tmp = out.with_suffix(".part")
        with tmp.open("wb") as fh:
            np.savez(fh, hours=t.astype("f4"), altitude_km=alt.astype("f4"), latitude=lat.astype("f4"),
                     longitude=lon.astype("f4"), u=uv[:, :18].astype("f2"), v=uv[:, 18:].astype("f2"),
                     seed=seed, source="gp_fitted")
        tmp.replace(out)
        print(out, seed, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fit")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("records", nargs="+")
    b = sub.add_parser("generate")
    b.add_argument("--fit", type=Path, required=True)
    b.add_argument("--template", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--first", type=int, default=0)
    b.add_argument("--count", type=int, default=312)
    a_ = ap.parse_args()
    fit(a_) if a_.cmd == "fit" else generate(a_)
