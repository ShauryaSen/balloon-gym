"""Column statistics of gp_fitted_era5 (the v1b random wind fitted to ERA5 2007-2019) against ERA5, and its gate.

Reuses stats.py's caches and summaries. Gate, fixed before training (paper/EXPERIMENTS.md, v1b): in the launch band,
the mean 24 h change must lie in ERA5's Jan/Apr/Jul year-to-year range and the mean adjacent-level change in the
July range. Exit status 1 if the gate fails. No controller result is read.

    python gp_fitted.py --stats stats.py --era5 ERA5_CACHE --gp GP_CACHE --out gp_fitted/stats.json
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

GATE = dict(mean_change_24h_ms=(5.912, 6.541), mean_shear_ms=(2.579, 3.042))   # stats.json, launch band
KEYS = ['opposing', 'u_reversal', 'v_reversal', 'headings_5ms', 'mean_shear_ms', 'mean_change_24h_ms']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stats', default=str(Path(__file__).with_name('stats.py')))
    ap.add_argument('--era5', required=True)
    ap.add_argument('--gp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--boot', type=int, default=200)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location('stats', a.stats)
    S = importlib.util.module_from_spec(spec)
    sys.modules['stats'] = S
    spec.loader.exec_module(S)
    raw_era, raw_gp = S.load_raw(a.era5), S.load_raw(a.gp)
    raw_gp.sort(key=lambda d: str(d['path']))
    result = dict(description=__doc__.strip().split('\n')[0], gate=GATE, boot=a.boot, bands={})
    for band in ('launch', 'full'):
        src = S.select(S.load_caches(raw_era, band))
        gp = [dict(S.band_view(d, band), name=Path(str(d['path'])).name) for d in raw_gp]
        rng = np.random.default_rng(20261214)
        rows = {}
        for name, recs in [('ERA5 2021 (held out), all months', src['ERA5 2021 (held out)']),
                           ('ERA5 archive (312 train)', src['ERA5 archive (312 train)']),
                           ('gp_fitted_24', gp[:24]), ('gp_fitted_312', gp)]:
            r, _ = S.summarise(recs, a.boot, rng)
            rows[name] = {k: (r['column'].get(k) or r['scalar'].get(k))['value'] for k in KEYS}
            rows[name]['n_records'] = r['n_records']
            rows[name]['profile_chg24'] = r['profile']['chg24']['value']
            rows[name]['profile_shear'] = r['profile']['shear']['value']
            rows[name]['profile_u'] = r['profile']['u']['value']
            rows[name]['profile_speed'] = r['profile']['speed']['value']
        env = {}
        for tag, months in (('jan_apr_jul', [1, 4, 7]), ('jul', [7]), ('all_months', list(range(1, 13)))):
            e = S.year_envelope(src[S.ENV_SRC], months)
            env[tag] = {k: [min(v[k] for v in e.values()), max(v[k] for v in e.values())] for k in KEYS}
        result['bands'][band] = dict(sources=rows, era5_year_range=env)
    gp = result['bands']['launch']['sources']
    checks = {f'{arm} {k}': dict(value=gp[arm][k], range=r, ok=bool(r[0] <= gp[arm][k] <= r[1]))
              for arm in ('gp_fitted_24', 'gp_fitted_312') for k, r in GATE.items()}
    result['gate_checks'] = checks
    result['gate_passed'] = all(c['ok'] for c in checks.values())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1))
    for band, b in result['bands'].items():
        print(f'== {band}')
        for n, r in b['sources'].items():
            print(f'  {n:36s} n={r["n_records"]:3d} ' + ' '.join(f'{k} {r[k]:.3f}' for k in KEYS))
        for t, e in b['era5_year_range'].items():
            print(f'  ERA5 year range {t:12s} ' + ' '.join(f'{k} {v[0]:.3f}-{v[1]:.3f}' for k, v in e.items()))
    print(json.dumps(checks, indent=1))
    print('GATE', 'PASSED' if result['gate_passed'] else 'FAILED')
    sys.exit(0 if result['gate_passed'] else 1)


if __name__ == '__main__':
    main()
