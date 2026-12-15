"""Checks for the calibrated level noise (2026-12-14). Same definitions as ../diagnosis-2026-12-14/diagnose.py and
balloon-gym/paper/generator/stats.py. Records: export format, u, v (time, 18 levels, lat, lon) in m/s.

Launch band |lat| <= 10, cos-lat weights. "Departure" = minus the zonal mean (per time, level, latitude).
The 36 x 36 matrix is in band channel order 2L + c (L = model level 49..66 as stored, c = u, v), the order the
sampler's noise uses, so a correlation measured here can be fed straight back as a noise matrix.
"""
import numpy as np

BAND = 10
IU = np.triu_indices(18, k=1)


def load(path, times=None):
    """u, v (T, 18, lat, lon) float32 in stored level order, altitude km, latitude"""
    with np.load(path) as d:
        sl = slice(None) if times is None else slice(0, times)
        u, v = d["u"][sl].astype(np.float32), d["v"][sl].astype(np.float32)
        return u, v, np.asarray(d["altitude_km"], float), np.asarray(d["latitude"], float)


class Band:
    def __init__(self, lat):
        self.inb = np.abs(lat) <= BAND
        self.w = np.cos(np.deg2rad(lat[self.inb]))

    def __call__(self, x):
        return x[:, :, self.inb]


def departure_cov(u, v, lat):
    """sum of w x x^T over (time, lat, lon) of the 36-channel departure, and sum of w (for pooling across files)"""
    b = Band(lat)
    x = np.stack([b(u), b(v)], 2)  # T, 18, 2, lat, lon
    x = x - x.mean(-1, keepdims=True)
    T, _, _, Y, X = x.shape
    x = x.transpose(1, 2, 0, 3, 4).reshape(36, T, Y, X)
    xw = x * np.sqrt(b.w)[None, None, :, None]
    xw = xw.reshape(36, -1).astype(np.float64)
    return xw @ xw.T, float(b.w.sum() * T * X)


def to_corr(S):
    d = np.sqrt(np.diag(S))
    return S / np.outer(d, d)


def lag_from_matrix(C, alt):
    """mean correlation at level separation k = 0..17, for u and v (levels ordered by height)"""
    o = np.argsort(alt)
    out = {}
    for c, name in ((0, "u"), (1, "v")):
        M = C[2 * o + c][:, 2 * o + c]
        out[name] = [float(np.mean(np.diag(M, k))) for k in range(18)]
    return out


def opposing(u, v, lat):
    """share of usable launch-band columns with two levels > 90 deg apart, both >= 5 m/s (as stats.py)"""
    b = Band(lat)
    u, v = b(u), b(v)
    num = den = 0.0
    wcol = np.repeat(b.w, u.shape[-1])
    for t in range(u.shape[0]):
        U, V = u[t].reshape(18, -1).T, v[t].reshape(18, -1).T
        s, a = np.hypot(U, V), np.arctan2(V, U)
        d = np.abs(a[:, IU[0]] - a[:, IU[1]])
        d = np.minimum(d, 2 * np.pi - d)
        ok = (s[:, IU[0]] >= 5) & (s[:, IU[1]] >= 5)
        num += (wcol * ((d > np.pi / 2) & ok).any(1)).sum()
        den += (wcol * ok.any(1)).sum()
    return float(num / den)


def adjacent_change(u, v, lat, alt):
    """cos-lat weighted mean |V(l+1) - V(l)| between height-adjacent levels, launch band, m/s"""
    b, o = Band(lat), np.argsort(alt)
    u, v = b(u)[:, o], b(v)[:, o]
    s = np.hypot(np.diff(u, axis=1), np.diff(v, axis=1))
    w = b.w[None, None, :, None]
    return float((s * w).sum() / (w.sum() * s.shape[0] * s.shape[1] * s.shape[3]))


def zonal_spectrum(x, w):
    p = np.abs(np.fft.rfft(x, axis=-1)) ** 2
    return (p * w[None, :, None]).sum(axis=(0, 1)) / (w.sum() * x.shape[0])


def small_scale_power(u, v, lat, alt, lo=91, hi=181):
    """per level (by height), power at zonal wavenumbers lo..hi-1 of u and v, launch band"""
    b, o = Band(lat), np.argsort(alt)
    return {c: [float(zonal_spectrum(b(f)[:, L], b.w)[lo:hi].sum()) for L in o] for c, f in (("u", u), ("v", v))}


def zonal_mean_profile(u, lat, alt):
    """time- and launch-band mean u per level (by height), and the RMS second difference of that profile"""
    b, o = Band(lat), np.argsort(alt)
    p = np.array([float((b(u)[:, L].mean(-1) * b.w[None]).sum(-1).mean() / b.w.sum()) for L in o])
    return p, float(np.sqrt(np.mean(np.diff(p, 2) ** 2)))


def summary(u, v, alt, lat, ref_small=None):
    S, n = departure_cov(u, v, lat)
    C = to_corr(S)
    lag = lag_from_matrix(C, alt)
    prof, rough = zonal_mean_profile(u, lat, alt)
    small = small_scale_power(u, v, lat, alt)
    out = dict(opposing=opposing(u, v, lat), adjacent_change_ms=adjacent_change(u, v, lat, alt),
               lag_u=lag["u"], lag_v=lag["v"], zonal_mean_u=prof.tolist(), zonal_mean_u_rms_2nd_diff=rough,
               top_u_ms=float(prof[-3:].mean()), small_power=small)
    if ref_small is not None:
        out["small_power_ratio"] = {c: (np.array(small[c]) / np.array(ref_small[c])).tolist() for c in "uv"}
        out["small_power_ratio_mean"] = {c: float(np.sum(small[c]) / np.sum(ref_small[c])) for c in "uv"}
    return out, C


def nearest_corr(R, floor=1e-3, iters=50):
    """symmetric, unit diagonal, eigenvalues >= floor (alternating projections; enough for a 36 x 36 matrix)"""
    R = 0.5 * (R + R.T)
    for _ in range(iters):
        e, V = np.linalg.eigh(R)
        R = (V * np.maximum(e, floor)) @ V.T
        d = np.sqrt(np.diag(R))
        R = R / np.outer(d, d)
        if np.linalg.eigvalsh(R).min() >= floor * 0.5:
            break
    np.linalg.cholesky(R)
    return R
