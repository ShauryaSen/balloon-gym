"""Steering-relevant wind structure of the five BalloonGym training sources, against held-out ERA5.

A balloon steers only by changing height, so this measures, per vertical column of 18 levels (14.3-20.2 km):
how many directions are available, how wind changes between adjacent levels, where u and v reverse, how much
the wind changes in 24 h (the forecast is the wind 24 h earlier), and, for generated sources, jumps where
generated 66-hour blocks join. No controller results are read.

Two stages:
  compute  one cache file per record (rerunnable; skips records already cached with the same size and mtime)
  report   combines caches into stats.json and figures

    python stats.py compute --cache CACHE RECORD.npz ...
    python stats.py report  --cache CACHE --out paper/generator [--boot 1000]

Every record is a 1 degree, 6-hourly, 41 x 18 x 61 x 360 (time, level, lat, lon) u/v grid from 30S to 30N.
Columns are weighted by cos(latitude). Uncertainty: Poisson bootstrap over clusters of one day x 30 degrees of
longitude inside each record (120 clusters per 240 h record), so it reflects sampling within the given windows,
not the difference between weather years. Year-to-year spread is reported separately from the ERA5 archive.
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

L = 18
REF_ALT = np.array([14.327628587360246, 14.646551303109675, 14.968089003877695, 15.292272876314527,
                    15.619116838346566, 15.94867465709262, 16.280921160418394, 16.61588114452513,
                    16.95362174444498, 17.294326365629008, 17.638563651680663, 17.98717060591645,
                    18.341033831220678, 18.701015027713886, 19.068086934048548, 19.443276113395306,
                    19.827666921358873, 20.22207672829644])
T, NLAT, NLON = 41, 61, 360
DAYS, SECTORS = 10, 24                     # cluster = (day 0-9, 30 deg longitude sector x latitude band)
NCL = DAYS * SECTORS
INNER = 10                                 # launch band: |lat| <= 10 deg (station keeping launches)
OPP_DEG, OPP_MIN = 90.0, 5.0               # opposing pair: bearings > 90 deg apart, both speeds >= 5 m/s
HEADINGS = 36                              # every 10 degrees
HEAD_MIN = (2.0, 5.0)                      # headway needed in a heading, m/s
SECTOR_MIN = 2.0                           # a level counts toward a compass sector if speed >= 2 m/s
BINS = dict(shear=np.arange(0, 30.01, 0.5), chg24=np.arange(0, 50.01, 0.5), speed=np.arange(0, 60.01, 1.0),
            maxang=np.arange(0, 180.01, 5.0))
SCALARS = ['w', 'w_usable', 'opp', 'urev', 'vrev', 'head2', 'head5', 'sectors']
LEVELS = dict(shear=L - 1, uflip=L - 1, vflip=L - 1, chg24=L, w24=1, speed=L, u=L, v=L, absu=L)
VERSION = 2


def load(path):
    """u, v as float32 (time, level ascending, lat ascending, lon) plus metadata."""
    with np.load(path) as d:
        alt, lat, lon, hrs = (np.asarray(d[k], float) for k in ('altitude_km', 'latitude', 'longitude', 'hours'))
        u, v = d['u'].astype(np.float32), d['v'].astype(np.float32)
        start = str(d['start_time']) if 'start_time' in d.files else ''
        source = str(d['source']) if 'source' in d.files else ''
    ia, il, io = np.argsort(alt), np.argsort(lat), np.argsort(lon)
    u, v = (x[:, ia][:, :, il][:, :, :, io] for x in (u, v))
    if u.shape != (T, L, NLAT, NLON) or not np.allclose(alt[ia], REF_ALT, atol=2e-3):
        raise ValueError(f'unexpected grid in {path}: {u.shape}')
    if not (np.array_equal(hrs, np.arange(0, 241, 6)) and np.allclose(lat[il], np.arange(-30, 31))
            and np.allclose(lon[io], np.arange(360))):
        raise ValueError(f'unexpected axes in {path}')
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ValueError(f'non-finite wind in {path}')
    return u, v, dict(start_time=start, record_source=source)


def hist_levels(x, w, edges):
    """Weighted histogram per level of x (N, K) -> (K, nbins); values past the last edge go in the last bin."""
    nb = len(edges) - 1
    idx = np.clip(np.searchsorted(edges, x, side='right') - 1, 0, nb - 1)
    k = np.arange(x.shape[1])[None, :]
    flat = (k * nb + idx).ravel()
    return np.bincount(flat, weights=np.broadcast_to(w[:, None], x.shape).ravel(), minlength=x.shape[1] * nb
                       ).reshape(x.shape[1], nb)


def file_stats(path):
    u, v, meta = load(path)
    lat = np.arange(-30, 31, dtype=float)
    w = np.repeat(np.cos(np.deg2rad(lat)), NLON)                         # (N,) column weight
    sector = np.tile(np.arange(NLON) // 30, NLAT) + 12 * np.repeat(np.abs(lat) > INNER, NLON)  # (N,) 0-11 inner
    onehot = (sector[:, None] == np.arange(SECTORS)[None]).astype(np.float64)
    iu = np.triu_indices(L, k=1)
    ang = np.deg2rad(np.arange(HEADINGS) * 360 / HEADINGS)
    ch, sh = np.cos(ang), np.sin(ang)
    out = {k: np.zeros(NCL) for k in SCALARS}
    out.update({k: np.zeros((NCL, n)) for k, n in LEVELS.items()})
    out['step_jump'] = np.zeros((T - 1, SECTORS))                         # level-mean |V(t+1)-V(t)|, weighted sums
    out['step_w'] = np.zeros((T - 1, SECTORS))
    nb = lambda k: len(BINS[k]) - 1
    hists = dict(shear=np.zeros((2, L - 1, nb('shear'))), chg24=np.zeros((2, L, nb('chg24'))),
                 speed=np.zeros((2, L, nb('speed'))), maxang=np.zeros((2, nb('maxang'))),
                 head2=np.zeros((2, HEADINGS + 1)), sectors=np.zeros((2, 9)))
    masks = (np.repeat(np.abs(lat) <= INNER, NLON), np.ones(NLAT * NLON, bool))
    prev = []
    for t in range(T):
        U = np.ascontiguousarray(u[t].reshape(L, -1).T)                  # (N, L) float32
        V = np.ascontiguousarray(v[t].reshape(L, -1).T)
        day = min(t // 4, DAYS - 1)
        rows = slice(day * SECTORS, (day + 1) * SECTORS)

        def add(name, x):                                                 # x (N,) or (N, K)
            s = onehot.T @ (w[:, None] * (x if x.ndim == 2 else x[:, None]))
            out[name][rows] += s if x.ndim == 2 else s[:, 0]

        s = np.hypot(U, V)
        b = np.arctan2(V, U)
        d = np.abs(b[:, iu[0]] - b[:, iu[1]])
        d = np.minimum(d, 2 * np.pi - d)
        ok = (s[:, iu[0]] >= OPP_MIN) & (s[:, iu[1]] >= OPP_MIN)
        usable = ok.any(1)
        opp = ((d > np.deg2rad(OPP_DEG)) & ok).any(1)
        d[~ok] = -1
        maxang = d.max(1)
        add('w', np.ones(len(w)))
        add('w_usable', usable.astype(float))
        add('opp', opp.astype(float))
        add('urev', ((U.min(1) < 0) & (U.max(1) > 0)).astype(float))
        add('vrev', ((V.min(1) < 0) & (V.max(1) > 0)).astype(float))
        h2 = np.zeros(len(w), np.int64)
        h5 = np.zeros(len(w), np.int64)
        for k in range(HEADINGS):                                        # best headway in heading k
            best = (U * np.float32(ch[k]) + V * np.float32(sh[k])).max(1)
            h2 += best >= HEAD_MIN[0]
            h5 += best >= HEAD_MIN[1]
        add('head2', h2 / HEADINGS)
        add('head5', h5 / HEADINGS)
        sec = np.floor(((b % (2 * np.pi)) / (np.pi / 4))).astype(int) % 8
        occ = np.zeros((len(w), 8), bool)
        r, c = np.nonzero(s >= SECTOR_MIN)
        occ[r, sec[r, c]] = True
        nsec = occ.sum(1)
        add('sectors', nsec.astype(float))
        dU, dV = U[:, 1:] - U[:, :-1], V[:, 1:] - V[:, :-1]
        shear = np.hypot(dU, dV)
        add('shear', shear)
        add('uflip', (U[:, 1:] * U[:, :-1] < 0).astype(float))
        add('vflip', (V[:, 1:] * V[:, :-1] < 0).astype(float))
        add('speed', s)
        add('u', U)
        add('v', V)
        add('absu', np.abs(U))
        for bi, m in enumerate(masks):                                  # histograms: [0] launch band, [1] all
            hists['shear'][bi] += hist_levels(shear[m], w[m], BINS['shear'])
            hists['speed'][bi] += hist_levels(s[m], w[m], BINS['speed'])
            mu = m & usable
            hists['maxang'][bi] += hist_levels(np.degrees(maxang[mu])[:, None], w[mu], BINS['maxang'])[0]
            hists['head2'][bi] += np.bincount(h2[m], weights=w[m], minlength=HEADINGS + 1)
            hists['sectors'][bi] += np.bincount(nsec[m], weights=w[m], minlength=9)
        if t >= 4:
            U0, V0 = prev[-4]
            c24 = np.hypot(U - U0, V - V0)
            add('chg24', c24)
            add('w24', np.ones((len(w), 1)))
            for bi, m in enumerate(masks):
                hists['chg24'][bi] += hist_levels(c24[m], w[m], BINS['chg24'])
        if t >= 1:
            U0, V0 = prev[-1]
            jump = np.hypot(U - U0, V - V0).mean(1)
            out['step_jump'][t - 1] += onehot.T @ (w * jump)
            out['step_w'][t - 1] += onehot.T @ w
        prev = (prev + [(U, V)])[-4:]
    out.update({f'hist_{k}': np.asarray(h) for k, h in hists.items()})
    return out, meta


def cache_name(path):
    path = Path(path)
    return f'{path.parent.name}__{path.stem}.npz'


def compute(args):
    from concurrent.futures import ProcessPoolExecutor
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    todo = []
    for p in args.records:
        st = os.stat(p)
        target = cache / cache_name(p)
        if target.exists():
            with np.load(target) as c:
                if (int(c['size']) == st.st_size and float(c['mtime']) == st.st_mtime
                        and int(c['version']) == VERSION):
                    continue
        todo.append(p)
    print(f'{len(todo)} of {len(args.records)} records to compute', flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for p, (res, meta) in zip(todo, pool.map(file_stats, todo)):
            st = os.stat(p)
            tmp = cache / (cache_name(p) + '.part')
            with open(tmp, 'wb') as f:
                np.savez(f, **res, path=str(Path(p).resolve()), size=st.st_size, mtime=st.st_mtime,
                         version=VERSION, **meta)
            tmp.replace(cache / cache_name(p))
            print('cached', p, flush=True)


# ---------------------------------------------------------------- report

def window_info(c):
    """(group, year, month, day) from a cached record's path."""
    p = Path(str(c['path']))
    m = re.search(r'(\d{4})-(\d{2})(?:-(\d{2}))?', p.name)
    year, month = int(m[1]), int(m[2])
    day = int(m[3]) if m[3] else int(str(c['start_time'])[8:10])
    return p.parent.name, year, month, day


def band_view(d, band):
    """Restrict a cached record to the launch band ('launch', |lat| <= 10) or keep all latitudes ('full')."""
    out = dict(d)
    if band == 'full':
        return {k: (x[1] if k.startswith('hist_') else x) for k, x in d.items()}
    for k, x in d.items():
        if isinstance(x, np.ndarray) and x.ndim >= 1 and x.shape[0] == NCL:
            out[k] = x.reshape(DAYS, SECTORS, *x.shape[1:])[:, :12].reshape(DAYS * 12, *x.shape[1:])
        elif k in ('step_jump', 'step_w'):
            out[k] = x[:, :12]
    for k, x in d.items():
        if k.startswith('hist_'):
            out[k] = x[0 if band == 'launch' else 1]
    return out


def load_raw(cache):
    raw = []
    for f in sorted(Path(cache).glob('*.npz')):
        with np.load(f) as c:
            d = {k: c[k] for k in c.files}
        if int(d['version']) == VERSION:
            raw.append(d)
    return raw


def load_caches(raw, band):
    out = []
    for d in raw:
        d = band_view(d, band)
        d['group'], d['year'], d['month'], d['day'] = window_info(d)
        d['name'] = Path(str(d['path'])).name
        out.append(d)
    return out


ENV_SRC = 'ERA5 2007-2019, window nearest the 16th'
ENV = 'ERA5 year-to-year (window nearest the 16th, 2007-2019)'


def select(caches):
    """Source -> list of cached records. Month filters are applied later."""
    by = lambda g: [c for c in caches if c['group'] == g]
    pool = sorted(by('era5_pool'), key=lambda c: c['name'])
    train = []                                       # the archive arm: first and last window of each month
    for y in range(2007, 2020):
        for m in range(1, 13):
            mm = [c for c in pool if c['year'] == y and c['month'] == m]
            if len(mm) >= 2:
                train += [mm[0], mm[-1]]
    near16 = []                                      # one window per year and month: start nearest the 16th
    for y in range(2007, 2020):
        for m in range(1, 13):
            mm = [c for c in pool if c['year'] == y and c['month'] == m and abs(c['day'] - 16) <= 5]
            if mm:
                near16.append(min(mm, key=lambda c: (abs(c['day'] - 16), c['day'])))
    return {
        'ERA5 2021 (held out)': by('era5_val'),
        'ERA5 limited (2019)': by('era5_train'),
        'GP random wind': by('gp'),
        'cBottle original': by('original'),
        'cBottle tuned': by('tuned'),
        'ERA5 archive (312 train)': train,
        ENV_SRC: near16,
    }


def boot_ratio(recs, num, den, boot, rng, cols=None):
    """Ratio of weighted sums over clusters; Poisson bootstrap over clusters. Returns (est, lo, hi, draws)."""
    N = np.concatenate([r[num] if cols is None else r[num][:, cols] for r in recs])
    D = np.concatenate([r[den] for r in recs])
    if N.ndim == 1:
        N = N[:, None]
    if D.ndim == 1:
        D = D[:, None]
    est = N.sum(0) / D.sum(0)
    draws = []
    for start in range(0, boot, 50):                                     # chunks keep memory small
        W = rng.poisson(1.0, size=(min(50, boot - start), len(N))).astype(np.float64)
        draws.append((W @ N) / (W @ D))
    draws = np.concatenate(draws)
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return est, lo, hi, draws


def joins(recs, boot, rng, join_steps=(11, 21, 31)):
    """Ratio of the 6-h change across block joins to non-join steps at the same time of day."""
    J = np.stack([r['step_jump'] for r in recs])                          # (F, 40, 12) weighted sums
    W = np.stack([r['step_w'] for r in recs])
    J, W = J.transpose(0, 2, 1).reshape(-1, T - 1), W.transpose(0, 2, 1).reshape(-1, T - 1)  # clusters x steps

    def ratio(j, w):
        m = j.sum(0) / w.sum(0)
        rs = []
        for s in join_steps:
            same = [k for k in range(s % 4, T - 1, 4) if k not in join_steps]
            rs.append(m[s] / m[same].mean())
        return np.array(rs), m

    est, series = ratio(J, W)
    P = rng.poisson(1.0, size=(boot, len(J))).astype(np.float64)
    draws = np.array([ratio(p[:, None] * J, p[:, None] * W)[0] for p in P])
    mean_draw = draws.mean(1)
    return dict(per_join=est.tolist(), mean=float(est.mean()),
                mean_ci=np.percentile(mean_draw, [2.5, 97.5]).tolist(),
                per_join_ci=np.percentile(draws, [2.5, 97.5], axis=0).T.tolist(),
                step_change_ms=series.tolist(), clusters=len(J))


COLUMN = [('opp', 'w_usable', 'Opposing winds: columns with two levels > 90 deg apart, both >= 5 m/s'),
          ('opp', 'w', 'Opposing winds, counting columns without two levels >= 5 m/s as not opposing'),
          ('urev', 'w', 'East-west reversal: column has both u > 0 and u < 0'),
          ('vrev', 'w', 'North-south reversal: column has both v > 0 and v < 0'),
          ('head2', 'w', 'Share of 36 headings with >= 2 m/s headway at some level'),
          ('head5', 'w', 'Share of 36 headings with >= 5 m/s headway at some level'),
          ('sectors', 'w', 'Number of 45 deg compass sectors holding a level with >= 2 m/s wind (0-8)')]
COLUMN_KEYS = ['opposing', 'opposing_all_columns', 'u_reversal', 'v_reversal', 'headings_2ms', 'headings_5ms',
               'compass_sectors']
PROFILE = [('shear', 'w', 'Mean |V(l+1)-V(l)| between adjacent levels, m/s'),
           ('uflip', 'w', 'Share of columns where u changes sign between adjacent levels'),
           ('vflip', 'w', 'Share of columns where v changes sign between adjacent levels'),
           ('chg24', 'w24', 'Mean |V(t)-V(t-24 h)| at the level, m/s'),
           ('speed', 'w', 'Mean wind speed, m/s'), ('u', 'w', 'Mean u, m/s'), ('absu', 'w', 'Mean |u|, m/s')]
SCALAR_PROFILE = [('shear', 'w', 'mean_shear_ms'), ('chg24', 'w24', 'mean_change_24h_ms')]


def summarise(recs, boot, rng, ref=None):
    """Point estimates, cluster-bootstrap CIs, and differences against ref (independent bootstraps)."""
    res = dict(records=[r['name'] for r in recs], n_records=len(recs), n_clusters=sum(len(r['w']) for r in recs),
               column={}, profile={}, scalar={})
    draws = {}
    for key, (num, den, label) in zip(COLUMN_KEYS, COLUMN):
        est, lo, hi, d = boot_ratio(recs, num, den, boot, rng)
        res['column'][key] = dict(label=label, value=float(est[0]), ci95=[float(lo[0]), float(hi[0])],
                                  per_record=[float(r[num].sum() / r[den].sum()) for r in recs])
        draws[key] = d[:, 0]
    for num, den, key in SCALAR_PROFILE:
        N = [dict(n=r[num].sum(1), d=np.asarray(r[den]).reshape(len(r[num]), -1)[:, 0] * r[num].shape[1]) for r in recs]
        est, lo, hi, d = boot_ratio(N, 'n', 'd', boot, rng)
        res['scalar'][key] = dict(value=float(est[0]), ci95=[float(lo[0]), float(hi[0])],
                                  per_record=[float(x['n'].sum() / x['d'].sum()) for x in N])
        draws[key] = d[:, 0]
    for num, den, label in PROFILE:
        est, lo, hi, _ = boot_ratio(recs, num, den, boot, rng)
        res['profile'][num] = dict(label=label, value=est.tolist(), ci95=[lo.tolist(), hi.tolist()])
    for k in ('shear', 'chg24', 'speed'):
        h = sum(r[f'hist_{k}'] for r in recs)
        res['profile'][k]['quantiles'] = {q: hist_quantile(h, BINS[k], q).tolist() for q in ('0.1', '0.5', '0.9')}
    for k in ('maxang', 'head2', 'sectors'):
        h = sum(r[f'hist_{k}'] for r in recs)
        res[f'dist_{k}'] = (h / h.sum()).tolist()
    if ref is not None:
        res['minus_yardstick'] = {}
        for k, d in draws.items():
            diff = d - ref[1][k]
            point = (res['column'][k]['value'] if k in res['column'] else res['scalar'][k]['value']) - \
                    (ref[0]['column'][k]['value'] if k in ref[0]['column'] else ref[0]['scalar'][k]['value'])
            res['minus_yardstick'][k] = dict(value=point, ci95=np.percentile(diff, [2.5, 97.5]).tolist())
    return res, draws


def hist_quantile(h, edges, q):
    """Quantile per level from a weighted histogram (linear inside a bin)."""
    q = float(q)
    h = np.atleast_2d(h)
    c = np.cumsum(h, 1) / h.sum(1, keepdims=True)
    out = []
    for row in c:
        i = int(np.searchsorted(row, q))
        lo = row[i - 1] if i else 0.0
        frac = (q - lo) / max(row[i] - lo, 1e-12)
        out.append(edges[i] + frac * (edges[i + 1] - edges[i]))
    return np.array(out)


def year_envelope(recs, months):
    """Per-year values over the given months for the archive windows nearest the 16th (year-to-year spread)."""
    years = sorted({r['year'] for r in recs})
    rows = {}
    for y in years:
        rr = [r for r in recs if r['year'] == y and r['month'] in months]
        if len(rr) != len(months):
            continue
        v = {k: float(sum(r[n].sum() for r in rr) / sum(r[d].sum() for r in rr))
             for k, (n, d, _) in zip(COLUMN_KEYS, COLUMN)}
        for n, d, k in SCALAR_PROFILE:
            v[k] = float(sum(r[n].sum() for r in rr) / sum(r[d].sum() * r[n].shape[1] for r in rr))
        for n, d, _ in PROFILE:
            v['profile_' + n] = (sum(r[n].sum(0) for r in rr) / sum(r[d].sum(0) for r in rr)).tolist()
        rows[y] = v
    return rows


def build_sets(sources, boot):
    sets = {}
    for tag, months in {'jul': [7], 'jan_apr_jul': [1, 4, 7]}.items():
        rng = np.random.default_rng(20261214)
        ref_recs = [r for r in sources['ERA5 2021 (held out)'] if r['month'] in months]
        if len(ref_recs) != len(months):
            continue
        ref, ref_draws = summarise(ref_recs, boot, rng)
        block = {'ERA5 2021 (held out)': ref}
        for name in ['ERA5 limited (2019)', 'GP random wind', 'cBottle original', 'cBottle tuned']:
            recs = [r for r in sources[name] if r['month'] in months and r['year'] == 2019]
            if len(recs) != len(months):
                block[name] = dict(missing=f'{len(recs)} of {len(months)} windows available')
                continue
            block[name], _ = summarise(recs, boot, rng, (ref, ref_draws))
        arch = [r for r in sources['ERA5 archive (312 train)'] if r['month'] in months]
        if arch:
            block['ERA5 archive (312 train), same months'], _ = summarise(arch, boot, rng, (ref, ref_draws))
        env = year_envelope(sources[ENV_SRC], months)
        if env:
            block[ENV] = dict(per_year=env, n_years=len(env),
                              range={k: [min(v[k] for v in env.values()), max(v[k] for v in env.values())]
                                     for k in COLUMN_KEYS + [k for _, _, k in SCALAR_PROFILE]})
        block['qbo_analogs'] = qbo_analogs(sources, block, months)
        jj = {}                                  # joins: generated sources, with ERA5 as controls on the same steps
        for name in ['ERA5 2021 (held out)', 'ERA5 limited (2019)', 'GP random wind', 'cBottle original',
                     'cBottle tuned']:
            recs = [r for r in sources[name] if r['month'] in months]
            if name != 'ERA5 2021 (held out)':
                recs = [r for r in recs if r['year'] == 2019]
            if len(recs) == len(months):
                jj[name] = joins(recs, boot, rng)
        block['joins'] = jj
        sets[tag] = dict(months=months, sources=block)
    rng = np.random.default_rng(20261215)        # all months: the archive arm against all of 2021
    all21 = sources['ERA5 2021 (held out)']
    if len(all21) == 12 and sources['ERA5 archive (312 train)']:
        ref, ref_draws = summarise(all21, boot, rng)
        arch, _ = summarise(sources['ERA5 archive (312 train)'], boot, rng, (ref, ref_draws))
        sets['all_months'] = dict(months=list(range(1, 13)), sources={
            'ERA5 2021 (held out)': ref, 'ERA5 archive (312 train)': arch})
    return sets


TOP = slice(L - 3, L)                    # top three levels, 19.4-20.2 km: the QBO-dominated part of the band


def column_value(rr, key):
    n, d, _ = COLUMN[COLUMN_KEYS.index(key)]
    return float(sum(r[n].sum() for r in rr) / sum(r[d].sum() for r in rr))


def top_u(r):
    return float(r['u'][:, TOP].sum() / (r['w'].sum() * 3))


def qbo_analogs(sources, block, months, tol=5.0):
    """Per month: each source's upper-level mean u, and ERA5 years (window nearest the 16th) within tol m/s of it.

    The QBO sets the sign of the upper-band wind and with it much of the reversal statistics, and a generator
    window draws one QBO state. This compares a source only with ERA5 years in a similar state."""
    out = {}
    env = sources[ENV_SRC]
    for name in ['ERA5 2021 (held out)', 'ERA5 limited (2019)', 'GP random wind', 'cBottle original',
                 'cBottle tuned']:
        for m in months:
            rr = [r for r in sources[name] if r['month'] == m and
                  (r['year'] == 2019 if name != 'ERA5 2021 (held out)' else True)]
            if len(rr) != 1:
                continue
            u0 = top_u(rr[0])
            era = [e for e in env if e['month'] == m]
            near = [e for e in era if abs(top_u(e) - u0) <= tol and e['year'] != rr[0]['year']]
            out.setdefault(name, {})[str(m)] = dict(
                top_u_ms=u0, opposing=column_value(rr, 'opposing'), u_reversal=column_value(rr, 'u_reversal'),
                v_reversal=column_value(rr, 'v_reversal'),
                era5_all_years={str(e['year']): dict(top_u_ms=top_u(e), opposing=column_value([e], 'opposing'),
                                                     u_reversal=column_value([e], 'u_reversal'))
                                for e in era},
                analog_years=[int(e['year']) for e in near],
                analog_opposing_range=[min(column_value([e], 'opposing') for e in near),
                                       max(column_value([e], 'opposing') for e in near)] if near else None,
                analog_u_reversal_range=[min(column_value([e], 'u_reversal') for e in near),
                                         max(column_value([e], 'u_reversal') for e in near)] if near else None)
    return out


def report(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = dict(description=__doc__.strip().split('\n')[0], version=VERSION, boot=args.boot,
                  altitude_km=REF_ALT.tolist(),
                  definitions=dict(opposing=f'bearing difference > {OPP_DEG} deg, both speeds >= {OPP_MIN} m/s '
                                            '(windeval / Schuler et al. 2025)',
                                   weights='cos(latitude) per column, every 1 deg grid column at all 41 times',
                                   bands='launch: |lat| <= 10 deg (where station-keeping launches are drawn); '
                                         'full: 30S-30N (the whole record)',
                                   clusters='one day x 30 deg of longitude x latitude band per record; '
                                            'Poisson bootstrap over clusters',
                                   joins='6-h change across steps 66->72, 126->132, 186->192 h divided by the '
                                         'mean of non-join steps at the same time of day'),
                  bands={})
    raw = load_raw(args.cache)
    for band in ('launch', 'full'):
        result['bands'][band] = build_sets(select(load_caches(raw, band)), args.boot)
    with open(out / 'stats.json', 'w') as f:
        json.dump(result, f, indent=1, allow_nan=False)
    figures(result['bands']['launch'], result['altitude_km'], out, '')
    figures(result['bands']['full'], result['altitude_km'], out, '_30deg')
    for band, sets in result['bands'].items():
        print(f'#### band {band}')
        print(text_summary(sets))


# ---------------------------------------------------------------- figures

ORDER = ['ERA5 2021 (held out)', 'ERA5 limited (2019)', 'GP random wind', 'cBottle original', 'cBottle tuned',
         'ERA5 archive (312 train), same months']
SHORT = {'ERA5 2021 (held out)': 'ERA5 2021 (yardstick)', 'ERA5 limited (2019)': 'ERA5 limited 2019',
         'GP random wind': 'GP random', 'cBottle original': 'cBottle original', 'cBottle tuned': 'cBottle tuned',
         'ERA5 archive (312 train), same months': 'ERA5 archive'}
# Categorical slots checked with a colour-vision validator (adjacent pairs pass); line styles add a second cue.
COLOR = {'ERA5 2021 (held out)': '#000000', 'cBottle tuned': '#257de0', 'cBottle original': '#f47230',
         'ERA5 limited (2019)': '#00b894', 'GP random wind': '#f2a600',
         'ERA5 archive (312 train), same months': '#ee7fac'}
DASH = {'ERA5 2021 (held out)': '-', 'cBottle tuned': '-', 'cBottle original': '--', 'ERA5 limited (2019)': '-.',
        'GP random wind': ':', 'ERA5 archive (312 train), same months': (0, (5, 1, 1, 1, 1, 1))}


def figures(sets, altitude, out, suffix):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    alt = np.array(altitude)
    mid = (alt[1:] + alt[:-1]) / 2
    for tag, s in sets.items():
        if tag == 'all_months':
            continue
        src = s['sources']
        names = [n for n in ORDER if n in src and 'missing' not in src[n]]
        months = '/'.join(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov',
                           'Dec'][m - 1] for m in s['months'])
        env = src.get(ENV, {}).get('per_year', {})
        # 1. column metrics
        keys = [('opposing', 'Opposing winds\n(% of columns)', 100), ('u_reversal', 'East-west reversal\n(% of columns)', 100),
                ('v_reversal', 'North-south reversal\n(% of columns)', 100),
                ('headings_2ms', 'Headings with 2 m/s\nheadway (% of 36)', 100),
                ('mean_shear_ms', 'Adjacent-level change\n(m/s)', 1), ('mean_change_24h_ms', '24-h change\n(m/s)', 1)]
        fig, axes = plt.subplots(1, len(keys), figsize=(13, 3.4))
        for ax, (k, label, scale) in zip(axes, keys):
            if env:
                vals = np.array([v[k] for v in env.values()]) * scale
                ax.axhspan(vals.min(), vals.max(), color='0.88', zorder=0)
            ref = src['ERA5 2021 (held out)']
            r0 = (ref['column'] if k in ref['column'] else ref['scalar'])[k]['value'] * scale
            ax.axhline(r0, color='k', lw=0.8, ls='--', zorder=1)
            for i, n in enumerate(names):
                e = (src[n]['column'] if k in src[n]['column'] else src[n]['scalar'])[k]
                ax.errorbar(i, e['value'] * scale, yerr=[[e['value'] * scale - e['ci95'][0] * scale],
                                                         [e['ci95'][1] * scale - e['value'] * scale]],
                            fmt='o', color=COLOR[n], ms=5, capsize=2)
                ax.plot([i] * len(e['per_record']), np.array(e['per_record']) * scale, '_', color=COLOR[n], ms=8)
            ax.set_xticks(range(len(names)), [SHORT[n] for n in names], rotation=60, ha='right')
            ax.set_title(label, fontsize=9)
        fig.suptitle(f'Column structure, {months} windows. Dot: estimate with 95% cluster interval. Dashes: '
                     'single windows. Grey band: ERA5 2007-2019 range of yearly values. Dashed line: ERA5 2021.',
                     fontsize=8.5)
        fig.tight_layout()
        save(fig, out / f'columns_{tag}{suffix}')
        # 2. profiles by altitude
        panels = [('u', 'Mean u (m/s)', alt, 1), ('speed', 'Mean speed (m/s)', alt, 1),
                  ('shear', 'Adjacent-level\nchange |dV| (m/s)', mid, 1),
                  ('uflip', 'u sign change between\nadjacent levels (%)', mid, 100),
                  ('vflip', 'v sign change between\nadjacent levels (%)', mid, 100),
                  ('chg24', '24-h change |dV| (m/s)', alt, 1)]
        fig, axes = plt.subplots(1, len(panels), figsize=(14, 4.2), sharey=True)
        for ax, (k, label, y, scale) in zip(axes, panels):
            if env:
                vals = np.array([v['profile_' + k] for v in env.values()]) * scale
                ax.fill_betweenx(y, vals.min(0), vals.max(0), color='0.88', lw=0)
            for n in names:
                p = src[n]['profile'][k]
                ax.plot(np.array(p['value']) * scale, y, color=COLOR[n], ls=DASH[n],
                        lw=2.2 if n.startswith('ERA5 2021') else 1.3, label=SHORT[n])
            ax.set_xlabel(label)
            if k == 'u':
                ax.axvline(0, color='0.5', lw=0.6)
        axes[0].set_ylabel('Altitude (km)')
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, fontsize=8, frameon=False, loc='lower center', ncol=len(names))
        fig.suptitle(f'By altitude, {months} windows. Grey: ERA5 2007-2019 range of yearly values '
                     '(window nearest the 16th).', fontsize=9)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        save(fig, out / f'altitude_{tag}{suffix}')
        # 3. joins
        jj = src['joins']
        fig, ax = plt.subplots(figsize=(7.5, 3.4))
        hours = np.arange(1, T) * 6
        for n, j in jj.items():
            ax.plot(hours, j['step_change_ms'], color=COLOR[n], ls=DASH[n], lw=2.2 if n.startswith('ERA5 2021') else 1.2,
                    label=f"{SHORT[n]} (join/same-hour ratio {j['mean']:.2f})")
        for h in (72, 132, 192):
            ax.axvline(h, color='0.6', ls=':', lw=1)
        ax.set_xlabel('Hour of window (end of 6-h step); dotted: cBottle block joins')
        ax.set_ylabel('Mean 6-h change |dV| (m/s)')
        ax.legend(fontsize=7, frameon=False, ncol=2, loc='upper left', bbox_to_anchor=(0, -0.22))
        ax.set_title(f'Change per 6-h step, {months} windows', fontsize=9)
        fig.tight_layout()
        save(fig, out / f'joins_{tag}{suffix}')
        # 4. distributions
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
        for n in names:
            lw = 2.2 if n.startswith('ERA5 2021') else 1.2
            e = BINS['maxang']
            axes[0].plot(e, np.r_[0, np.cumsum(src[n]['dist_maxang'])], color=COLOR[n], lw=lw, ls=DASH[n],
                         label=SHORT[n])
            axes[1].plot(np.arange(HEADINGS + 1) * 10, np.cumsum(src[n]['dist_head2']), color=COLOR[n], lw=lw,
                         ls=DASH[n])
            axes[2].plot(np.arange(9), np.array(src[n]['dist_sectors']) * 100, marker='o', color=COLOR[n], lw=lw, ms=3, ls=DASH[n])
        axes[0].axvline(90, color='0.6', ls=':')
        axes[0].set_xlabel('Largest angle between two levels >= 5 m/s (deg)')
        axes[0].set_ylabel('Cumulative share of usable columns')
        axes[1].set_xlabel('Degrees of heading with >= 2 m/s headway (of 360)')
        axes[1].set_ylabel('Cumulative share of columns')
        axes[2].set_xlabel('45 deg compass sectors with a level >= 2 m/s')
        axes[2].set_ylabel('% of columns')
        axes[0].legend(fontsize=7, frameon=False, loc='upper left')
        fig.suptitle(f'Distributions over columns, {months} windows. Left: right of the dotted line is opposing.',
                     fontsize=9)
        fig.tight_layout()
        save(fig, out / f'distributions_{tag}{suffix}')
        plt.close('all')


def save(fig, stem):
    fig.savefig(f'{stem}.png', dpi=160)
    fig.savefig(f'{stem}.pdf')


def text_summary(sets):
    lines = []
    for tag, s in sets.items():
        lines.append(f'== {tag} (months {s["months"]})')
        for n, r in s['sources'].items():
            if n == 'qbo_analogs':
                for an, per in r.items():
                    for m, a in per.items():
                        lines.append(f'  qbo {an:28s} month {m} top u {a["top_u_ms"]:.1f} opposing {a["opposing"]:.3f}'
                                     f' analog years {a["analog_years"]} opposing {a["analog_opposing_range"]}')
                continue
            if n == 'joins':
                for jn, j in r.items():
                    lines.append(f'  joins {jn:28s} mean ratio {j["mean"]:.3f} '
                                 f'[{j["mean_ci"][0]:.3f}, {j["mean_ci"][1]:.3f}] per join '
                                 + ' '.join(f'{x:.3f}' for x in j['per_join']))
                continue
            if 'missing' in r:
                lines.append(f'  {n:40s} {r["missing"]}')
                continue
            if 'range' in r:
                lines.append(f'  {n} ({r["n_years"]} years): ' +
                             ', '.join(f'{k} {v[0]:.3f}-{v[1]:.3f}' for k, v in r['range'].items()))
                continue
            vals = {**{k: v for k, v in r['column'].items()}, **r['scalar']}
            lines.append(f'  {n:40s} n={r["n_records"]} ' + ', '.join(
                f'{k} {v["value"]:.3f} [{v["ci95"][0]:.3f},{v["ci95"][1]:.3f}]' for k, v in vals.items()))
    return '\n'.join(lines)


def pool_needed(pool):
    """Archive windows this analysis reads: the 312 the archive arm trains on, plus the window nearest the 16th."""
    files = sorted(Path(pool).glob('era5_tropics_*_l18_6h.npz'))
    keep = set()
    for y in range(2007, 2020):
        for m in range(1, 13):
            mm = [f for f in files if f.name.startswith(f'era5_tropics_{y}-{m:02d}-')]
            if len(mm) >= 2:
                keep |= {mm[0], mm[-1]}
            keep |= {f for f in mm if abs(int(f.name[21:23]) - 16) <= 5}
    return sorted(keep)


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ask.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('compute')
    c.add_argument('--cache', required=True)
    c.add_argument('--workers', type=int, default=1)
    c.add_argument('records', nargs='+')
    r = sub.add_parser('report')
    r.add_argument('--cache', required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--boot', type=int, default=1000)
    p = sub.add_parser('pool')
    p.add_argument('pool')
    a = ask.parse_args()
    if a.cmd == 'pool':
        print('\n'.join(map(str, pool_needed(a.pool))))
    else:
        compute(a) if a.cmd == 'compute' else report(a)


if __name__ == '__main__':
    main()
