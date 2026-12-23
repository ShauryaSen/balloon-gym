"""Score station-keeping QR-DQN policies on the monthly 2022 test records, one JSON line per policy and launch.

    python scripts/transfer_eval.py --manifest test2022/manifest.json \
        --policy era5-s1=runs/era5-s1/params_best.npz --policy c1=r2-C1/params_best.npz --coast --out rows/test.jsonl

The manifest (file paths relative to it) holds one segment per month of 2022, one to twelve of them:

    {"source": "era5", "grid_deg": 1.0, "step_hours": 1.0, "altitude_km": [the record's levels],
     "segments": [{"file": "era5_2022-01.npz", "start_time": "2021-12-31T00:00:00", "year": 2022, "month": 1,
                   "launch_seeds": [0, ..., 31], "start_hours": [32 numbers]}]}

A segment's record is one contiguous window: the whole month, or part of it (scripts/transfer_records.py's ten days
from the 16th). month is 1 or "2022-01". start_time is the record's first frame (its hour 0); start_hours count from
it, and every launch must start inside the month. Month m (1 to 12) flies seeds
32 * (m - 1) + i, i = 0..31. Each launch is missions_for's: 48 h, its station, start place and start time fixed by
the seed and the record. The manifest is checked against the records before anything flies, and nothing about a
launch depends on the policy.

Policies are setup C's (3 layers of 256, the July 2021 models and any trained the same way). --coast also flies
"coast", which never changes altitude. The flight is compiled once: the weights, the month's wind (held at its last
frame up to the longest record's length) and its forecast-error size are inputs.
"""

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import records  # noqa: E402
from balloongym import wind as winds  # noqa: E402
from balloongym.env import StationEnv, missions_for  # noqa: E402
from balloongym.sim import qrdqn, station_env  # noqa: E402
from balloongym.tasks import make_task  # noqa: E402
from scripts.evaluate import load_params  # noqa: E402

TASK = make_task("station_keeping", starts="spread")
CONFIG = qrdqn.QRConfig(layers=3, hidden=256, learning_rate=5e-5)
YEAR = 2022
LAUNCHES_PER_MONTH = 32


def month_seeds(month: int) -> list[int]:
    return [LAUNCHES_PER_MONTH * (month - 1) + i for i in range(LAUNCHES_PER_MONTH)]


def _utc(text: str) -> dt.datetime:
    when = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    return when.astimezone(dt.timezone.utc).replace(tzinfo=None) if when.tzinfo else when


def _need(ok, message: str) -> None:
    if not ok:
        raise ValueError(message)


def read_manifest(path: str | Path) -> dict:
    """The manifest, checked against its records' axes. Each segment gains "path" and "hours" (the record's)"""
    path = Path(path)
    manifest = json.loads(path.read_text())
    missing = {"source", "grid_deg", "step_hours", "altitude_km", "segments"} - set(manifest)
    _need(not missing, f"manifest lacks {sorted(missing)}")
    segments = manifest["segments"]
    _need(segments, "manifest has no segments")
    grid, step = float(manifest["grid_deg"]), float(manifest["step_hours"])
    altitude = np.sort(np.asarray(manifest["altitude_km"], float))
    months, first_grid = set(), None
    for n, seg in enumerate(segments):
        missing = {"file", "start_time", "year", "month", "launch_seeds", "start_hours"} - set(seg)
        _need(not missing, f"segment {n} lacks {sorted(missing)}")
        year, month = seg["year"], seg["month"]
        if isinstance(month, str):  # "2022-01"
            _need(month.startswith(f"{year}-"), f"segment {n}: month {month!r} is not in year {year}")
            seg["month"] = month = int(month.partition("-")[2])
        name = f"segment {n} ({year}-{month:02d}, {seg['file']})"
        _need(year == YEAR and 1 <= month <= 12, f"{name}: not a month of {YEAR}")
        _need(month not in months, f"{name}: month listed twice")
        months.add(month)
        _need(list(seg["launch_seeds"]) == month_seeds(month),
              f"{name}: launch_seeds must be {month_seeds(month)[0]}..{month_seeds(month)[-1]}")
        seg["path"] = path.parent / seg["file"]
        with np.load(seg["path"]) as record:
            hours = np.asarray(record["hours"], float)
            levels = np.sort(np.asarray(record["altitude_km"], float))
            lat, lon = np.asarray(record["latitude"], float), np.asarray(record["longitude"], float)
            recorded = str(record["start_time"]) if "start_time" in record.files else None
        seg["hours"] = hours
        _need(hours[0] == 0 and np.allclose(np.diff(hours), step, atol=1e-6, rtol=0),
              f"{name}: record hours must start at 0 and step by step_hours={step:g}")
        _need(levels.shape == altitude.shape and np.allclose(levels, altitude, atol=0.01, rtol=0),
              f"{name}: record levels differ from the manifest's altitude_km")
        for axis, values in (("latitude", lat), ("longitude", lon)):
            _need(np.allclose(np.abs(np.diff(values)), grid, atol=1e-4, rtol=0), f"{name}: {axis} spacing is not grid_deg={grid:g}")
        if first_grid is None:
            first_grid = (lat, lon)
        _need(all(np.array_equal(a, b) for a, b in zip((lat, lon), first_grid)), f"{name}: grid differs from the first segment's")
        start = _utc(seg["start_time"])
        _need(recorded is None or _utc(recorded) == start, f"{name}: start_time is {seg['start_time']}, the record says {recorded}")
        opens = dt.datetime(year, month, 1)
        closes = dt.datetime(year + month // 12, month % 12 + 1, 1)
        drawn = [records.start_hours(s, TASK.episode_hours, hours) for s in seg["launch_seeds"]]
        _need(len(seg["start_hours"]) == len(drawn) and np.allclose(seg["start_hours"], drawn, atol=1e-3, rtol=0),
              f"{name}: start_hours differ from the ones the seeds draw on this record: {drawn}")
        _need(all(opens <= start + dt.timedelta(hours=h) < closes for h in drawn), f"{name}: a launch starts outside the month")
    return manifest


def pad_time(field: winds.WindField, frames: int, step_hours: float) -> winds.WindField:
    """The field with its last frame repeated up to `frames`: reads the same everywhere, since a time past the end
    already reads the last frame"""
    extra = frames - field.hours.shape[0]
    if extra == 0:
        return field
    later = field.hours[-1] + step_hours * jnp.arange(1, extra + 1, dtype=field.hours.dtype)
    return field._replace(hours=jnp.concatenate([field.hours, later]),
                          uv=jnp.pad(field.uv, ((0, extra), (0, 0), (0, 0), (0, 0), (0, 0)), mode="edge"))


def _shapes(params) -> list:
    return [tuple(x.shape for x in layer) for layer in params]


def load_policy(path: str, template: list) -> list:
    params = load_params(path)[0]
    _need(isinstance(params, list) and _shapes(params) == _shapes(template),
          f"{path}: not a setup C policy for this many levels (want weight and bias shapes {_shapes(template)})")
    return [tuple(jnp.asarray(x, jnp.float32) for x in layer) for layer in params]


def coast_params(template: list) -> list:
    """Weights whose greedy action is always STAY, so coast flies through the same compiled flight as the policies"""
    params = [tuple(jnp.zeros(x.shape, jnp.float32) for x in layer) for layer in template]
    w, b = params[-1]
    params[-1] = (w, b.at[station_env.STAY * CONFIG.atoms:(station_env.STAY + 1) * CONFIG.atoms].set(1.0))
    return params


def make_scorer(config: station_env.EnvConfig):
    """(score(params, sigma, truth, forecast, missions) -> TWR50 per launch, a list that grows once per compilation)"""
    compiled = []

    @jax.jit
    def score(params, sigma, truth, forecast, missions):
        compiled.append(True)  # runs only while JAX traces
        return qrdqn.evaluate(params, CONFIG, config._replace(sigma=sigma), truth, forecast, missions)

    return score, compiled


def run(manifest_path: str, policies: dict[str, str], out: str, coast: bool = False, log=print, *, sigma_ms=3.2) -> dict:
    """Fly every policy on every month's launches and write the rows to `out`. Returns counts, compilations included"""
    # None is reserved for regression checks against the original per-record benchmark.
    _need(sigma_ms is None or (np.isfinite(sigma_ms) and sigma_ms > 0), "invalid forecast scale")
    _need(policies or coast, "give a --policy or --coast")
    _need(not (coast and "coast" in policies), "--coast already names a row 'coast'")
    manifest = read_manifest(manifest_path)
    segments = sorted(manifest["segments"], key=lambda s: s["month"])
    step = float(manifest["step_hours"])
    frames = max(s["hours"].size for s in segments)
    template = jax.eval_shape(lambda k: qrdqn.init_params(k, station_env.obs_size(len(manifest["altitude_km"])), CONFIG), jax.random.key(0))
    flown = {name: (path, load_policy(path, template)) for name, path in policies.items()}
    if coast:
        flown["coast"] = (None, coast_params(template))

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    score, compiled, rows, began = None, [], 0, time.time()
    with tmp.open("w") as f:
        for seg in segments:
            wind = winds.load(str(seg["path"]))
            _need(bool(jnp.isfinite(wind.truth.uv).all() and jnp.isfinite(wind.earlier.uv).all()), f"{seg['file']}: non-finite wind")
            # launches and the error size come from the record as it is, before padding
            env = StationEnv.build(TASK, wind)
            launches = missions_for(TASK, wind, seg["launch_seeds"])
            start_hours = np.asarray(launches.start.hours, float)
            _need(np.allclose(start_hours, seg["start_hours"], atol=1e-3, rtol=0), f"{seg['file']}: missions_for starts differ from the manifest")
            if score is None:
                score, compiled = make_scorer(env.config)
            truth, forecast = (pad_time(x, frames, step) for x in wind)
            scale = env.config.sigma if sigma_ms is None else sigma_ms
            sigma = jnp.asarray(scale, jnp.float32)
            where = {k: np.asarray(v, float) for k, v in (
                ("station_lat", launches.station_lat), ("station_lon", launches.station_lon), ("start_lat", launches.start.lat),
                ("start_lon", launches.start.lon), ("start_altitude_km", launches.start.altitude_km))}
            start = _utc(seg["start_time"])
            for name, (path, params) in flown.items():
                twr = np.asarray(score(params, sigma, truth, forecast, launches))
                ticks = np.rint(twr * env.config.n_moves).astype(int)
                _need(np.allclose(ticks / env.config.n_moves, twr, atol=1e-6, rtol=0), "TWR50 is not a whole number of steps")
                for i, seed in enumerate(seg["launch_seeds"]):
                    row = {"policy": name, "params": path, "source": manifest["source"], "grid_deg": manifest["grid_deg"],
                           "step_hours": step, "file": seg["file"], "year": seg["year"], "month": seg["month"], "launch": i,
                           "launch_seed": seed, "start_hours": float(start_hours[i]),
                           "start_time": (start + dt.timedelta(hours=float(start_hours[i]))).isoformat(),
                           **{k: float(v[i]) for k, v in where.items()}, "sigma_ms": float(scale),
                           "ticks": int(ticks[i]), "n_moves": env.config.n_moves, "twr50": int(ticks[i]) / env.config.n_moves}
                    f.write(json.dumps(row) + "\n")
                    rows += 1
                f.flush()
                log(f"{seg['year']}-{seg['month']:02d} {name}: TWR50 {ticks.mean() / env.config.n_moves:.4f}")
    tmp.rename(out)  # a row file exists only once it is whole
    return {"rows": rows, "months": len(segments), "policies": len(flown), "compilations": len(compiled),
            "minutes": round((time.time() - began) / 60, 2)}


def main(argv: list[str] | None = None) -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--manifest", required=True, help="the monthly records and their launches (JSON)")
    ask.add_argument("--policy", action="append", default=[], metavar="NAME=PATH", help="params_best.npz of a setup C policy; repeatable")
    ask.add_argument("--coast", action="store_true", help="also fly 'coast', which never changes altitude")
    ask.add_argument("--sigma-ms", type=float, default=3.2, help="fixed training-time scale in m/s")
    ask.add_argument("--out", required=True, help="JSONL, one line per policy and launch")
    a = ask.parse_args(argv)
    policies = {}
    for item in a.policy:
        name, _, path = item.partition("=")
        if not name or not path or name in policies:
            ask.error(f"--policy takes NAME=PATH with a new NAME, not {item!r}")
        policies[name] = path
    if not policies and not a.coast:
        ask.error("give a --policy or --coast")
    if a.coast and "coast" in policies:
        ask.error("--coast already names a row 'coast'")
    print(json.dumps(run(a.manifest, policies, a.out, a.coast, sigma_ms=a.sigma_ms, log=lambda m: print(m, flush=True))), flush=True)


if __name__ == "__main__":
    main()
