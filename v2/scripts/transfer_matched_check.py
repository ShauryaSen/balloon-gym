"""Checks on a built matched set and its smoke runs, on the real records. Prints one JSON report.

    python scripts/transfer_matched_check.py --data records/matched --ble-run smoke/ble --era5-run smoke/era5

Both arms must carry the same GP forecast error, their runs must differ only in the training winds, and every early
end of a flight must be at the box edge.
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

from balloongym import make_task, wind  # noqa: E402
from balloongym.env import StationEnv  # noqa: E402
from balloongym.sim import station_env  # noqa: E402
from scripts import transfer_local as local  # noqa: E402
from scripts import transfer_matched as matched  # noqa: E402

SHARED = ("seed", "data_sha256", "error_sha256", "patches", "valid", "steps", "chunk", "eval_every", "config", "sigma_ms",
          "train_forecast", "valid_forecast")


def environment(patches):
    first = wind.Wind(*(local.one(f, 0) for f in patches))
    return StationEnv.build(make_task("station_keeping"), first).config._replace(sigma=local.SIGMA_MS)


def same_error(data: Path) -> tuple[dict, dict]:
    """(each arm's patches, what was measured): truth - forecast is the one stored GP draw in both arms"""
    arms, manifest = {}, None
    for source in matched.SOURCES:
        arms[source], manifest = matched.load_arm(data, source)
    n = manifest["patches"]
    error = matched.forecast_errors(n, manifest["error_seed"])
    assert hashlib.sha256(error.tobytes()).hexdigest() == manifest["error_sha256"], "error is not the GP draw"
    gap = {s: float(np.abs(np.asarray(w.truth.uv - w.earlier.uv) - error).max()) for s, w in arms.items()}
    assert max(gap.values()) < 1e-4, gap
    rms = float(np.sqrt(np.mean(error.astype(np.float64) ** 2)))
    assert abs(rms / local.SIGMA_MS - 1) < (0.05 if n >= 64 else 0.3), rms
    return arms, {"patches": n, "error_sha256": manifest["error_sha256"], "error_rms_ms": rms, "max_departure_ms": gap}


def same_start(arms: dict) -> None:
    """One seed gives both arms the same initial weights, training launches and exploration"""
    config = local.SETUP_C._replace(replay=1280)
    starts = []
    for w in arms.values():
        missions = local.patch_missions(w.truth.uv.shape[0])
        start = local.local_qrdqn().make(config, environment(w), *w, missions, dynamic=True)[0]
        carry = start(jax.random.fold_in(jax.random.key(1), 0), w.earlier, missions)
        s, _, explorer = carry[2]
        starts.append(jax.tree.leaves((carry[0].params, s.env.balloon, s.env.station_lat, s.env.station_lon, s.patch, explorer)))
    assert all(np.array_equal(x, y) for x, y in zip(*starts)), "the arms do not start alike"


def drift(patches) -> dict:
    """Hold altitude from every launch for a whole episode in the training environment: where it is truncated"""
    env = environment(patches)
    n = patches.truth.uv.shape[0]
    missions = local.patch_missions(n)

    def one(args):
        start, patch = args

        def move(s, _):
            s, _, _, done = local.env_step(env, *patches, s, station_env.STAY)
            return s, (done, s.balloon.lat, s.balloon.lon)

        return jax.lax.scan(move, local.reset(env, start, patch, 0.0), None, length=env.n_moves)[1]

    done, lat, lon = (np.asarray(x) for x in jax.lax.map(one, (missions.start, missions.station_lat), batch_size=16))
    box = patches.truth
    assert done.any(1).all(), "an episode never ended"
    assert lat.min() >= box.lat[0] and lat.max() <= box.lat[-1] and lon.min() >= box.lon[0] and lon.max() <= box.lon[-1]
    first = done.argmax(1)
    rows = np.arange(n)
    edge = (np.isin(lat[rows, first], np.asarray(box.lat[jnp.array([0, -1])]))
            | np.isin(lon[rows, first], np.asarray(box.lon[jnp.array([0, -1])])))
    assert np.all(edge | (first == env.n_moves - 1)), "an early end away from the box edge"
    hours = (first[edge] + 1) * 48.0 / env.n_moves
    return {"box_exits": int(edge.sum()), "patches": n, "fraction": float(edge.mean()),
            "median_exit_hour": float(np.median(hours)) if edge.any() else None}


def runs(paths: dict) -> dict:
    """The arms' runs share everything but the winds; their truncation counts"""
    manifests = {s: json.loads((p / "manifest.json").read_text()) for s, p in paths.items()}
    for key in SHARED:
        assert manifests["ble"][key] == manifests["era5"][key], key
    errors = [m["train_forecast_error_rms_ms"] for m in manifests.values()]
    assert abs(errors[0] - errors[1]) < 1e-4, errors
    out = {}
    for source, path in paths.items():
        assert manifests[source]["source"] == f"{source}_matched"
        trained = json.loads((path / "trained.json").read_text())
        out[source] = {k: trained[k] for k in ("transitions", "episode_ends", "box_exits", "best_twr50")}
        out[source]["train_forecast_error_rms_ms"] = manifests[source]["train_forecast_error_rms_ms"]
    return out


def check(data: Path, ble_run: Path | None = None, era5_run: Path | None = None) -> dict:
    arms, error = same_error(data)
    same_start(arms)
    report = {"error": error, "coast": {s: drift(w) for s, w in arms.items()}}
    if ble_run and era5_run:
        report["runs"] = runs({"ble": ble_run, "era5": era5_run})
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ble-run", type=Path)
    parser.add_argument("--era5-run", type=Path)
    a = parser.parse_args(argv)
    print(json.dumps(check(a.data, a.ble_run, a.era5_run), indent=2))
    print("PASS")


if __name__ == "__main__":
    main()
