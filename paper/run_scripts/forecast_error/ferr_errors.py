"""ferr1: one stored forecast-error field per record, drawn once from the simulator's GP kernel at sigma 3.2 m/s.

    JAX_PLATFORMS=cpu python scripts/ferr_errors.py --out ERRORS_DIR RECORD.npz ...

For record i (in the order given) the error is e_i = belief.error_draws(BeliefConfig(), key_i, truth, 1)[0] with
key_i = fold_in(key(20261216), i): Matern 5/2 over 544 km and 1.3 km, Matern 3/2 over 9.1 h, sigma 3.2, 256 random
Fourier features, on the record's own grid as wind.load_record reads it (lon 0..360 with the seam column). It reads
no wind values. A forecast at error size s is then  truth - (s / 3.2) * e_i, so every sigma shares one pattern.

Also measures, on the 2021 validation records only, the RMS per wind component of (a) the 24 h persistence error
and (b) the stored error, in the launch band (10S-10N, all levels, all frames) and along the 128 validation launches
(frames covering each launch's 48 h, grid points within 5 degrees of its station, all levels).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import make_task, wind as winds  # noqa: E402
from balloongym.env import missions_for  # noqa: E402
from balloongym.sim.belief import error_draws  # noqa: E402
from balloongym.sim.config import BeliefConfig  # noqa: E402
from balloongym.train import VALIDATION_SEED_OFFSET, transfer_seeds  # noqa: E402

KEY = 20261216


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("records", nargs="+", type=Path)
    x = a.parse_args()
    x.out.mkdir(parents=True, exist_ok=True)
    config = BeliefConfig()
    assert config.sigma == 3.2
    entries, valid = [], []
    for i, path in enumerate(x.records):
        assert "2022" not in path.name, "never 2022"
        truth = winds.load_record(str(path))
        e = np.asarray(error_draws(config, jax.random.fold_in(jax.random.key(KEY), i), truth, 1)[0], np.float32)
        assert e.shape == truth.uv.shape and np.isfinite(e).all()
        out = x.out / (path.stem + ".npy")
        np.save(out, e)
        lat = np.asarray(truth.lat)
        band = (lat >= -10) & (lat <= 10)
        entry = {"index": i, "record": str(path), "record_sha256": sha(path), "file": out.name, "sha256": sha(out),
                 "key": [KEY, i], "shape": list(e.shape), "rms_all": float(np.sqrt(np.mean(e[:, :, :, :-1] ** 2))),
                 "rms_band": float(np.sqrt(np.mean(e[:, :, band, :-1] ** 2)))}
        if "2021" in path.name:
            p = np.asarray(truth.uv - winds.persistence(truth).uv)
            entry["persistence_rms_band"] = float(np.sqrt(np.mean(p[:, :, band, :-1] ** 2)))
            entry["persistence_rms_band_after_24h"] = float(np.sqrt(np.mean(p[4:, :, band, :-1] ** 2)))
            valid.append((path, truth, e, p))
        entries.append(entry)
        print(json.dumps(entry), flush=True)

    # along the 128 validation launches, exactly as train_transfer draws them
    task = make_task("station_keeping")
    groups = transfer_seeds(VALIDATION_SEED_OFFSET, 128, len(valid))
    sq_p, sq_e, n = 0.0, 0.0, 0
    per_launch = []
    for (path, truth, e, p), seeds in zip(sorted(valid, key=lambda v: v[0].name), groups):
        m = missions_for(task, winds.Wind(truth, winds.persistence(truth)), seeds)
        hours, lat, lon = (np.asarray(v) for v in (truth.hours, truth.lat, truth.lon))
        for j in range(len(seeds)):
            h0 = float(m.start.hours[j])
            t = (hours >= h0 - 6) & (hours <= h0 + 48 + 6)
            slat, slon = float(m.station_lat[j]), float(m.station_lon[j]) % 360
            dlon = (lon - slon + 180) % 360 - 180
            ys, xs = np.abs(lat - slat) <= 5, (np.abs(dlon) <= 5) & (lon < 360)
            sp = p[t][:, :, ys][:, :, :, xs]
            se = e[t][:, :, ys][:, :, :, xs]
            sq_p += float(np.sum(sp ** 2)); sq_e += float(np.sum(se ** 2)); n += sp.size
            per_launch.append({"record": path.name, "seed": int(seeds[j]), "start_hours": h0,
                               "persistence_rms": float(np.sqrt(np.mean(sp ** 2))), "stored_rms": float(np.sqrt(np.mean(se ** 2)))})
    summary = {"key": KEY, "config": {k: getattr(config, k) for k in ("sigma", "horizontal_km", "altitude_km", "hours", "n_features")},
               "records": entries, "launches": len(per_launch),
               "along_launches": {"persistence_rms": float(np.sqrt(sq_p / n)), "stored_rms_at_3.2": float(np.sqrt(sq_e / n)),
                                  "persistence_rms_launch_median": float(np.median([r["persistence_rms"] for r in per_launch]))},
               "per_launch": per_launch}
    (x.out / "manifest.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["along_launches"]), flush=True)


if __name__ == "__main__":
    main()
