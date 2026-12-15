"""Score fleet policies (area coverage or targeted observation) and the two reference rules on the 2022 test launches.
Each policy and launch gets one JSON line.

    python scripts/transfer_fleet_eval.py --task area --manifest test2022/manifest.json \
        --policy limited-s1=runs/fleet-area-full-limited-s1-1/params_best.npz ... --out rows/limited.jsonl
    python scripts/transfer_fleet_eval.py --task area --manifest test2022/manifest.json --baselines --out rows/baselines.jsonl

The manifest is station keeping's (scripts/transfer_eval.py, checked by its read_manifest). It has twelve 2022
months and seeds 32 (m - 1) + i in month m. Each seed fixes mission_pilot.draw's launch: the start hour (the same as
station keeping's), the region centre, the balloons' ring and altitudes, and the sites and their windows. Nothing
about a launch depends on the policy or the task.

Every controller flies the true wind in the pilot's 3 min steps, and mission_scores scores every track in float64.
A learned policy acts on its mean every decide_minutes, from the persistence forecast corrected at 3.2 m/s
(scripts/transfer_fleet_train.py). --baselines flies mission_pilot's "drift" (holds its launch altitude) and
"steer" (greedy hourly rule on the uncorrected persistence forecast). Neither depends on the training source, so
they are scored once per task, in their own file.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import wind as winds
from scripts import mission_pilot as pilot
from scripts import transfer_eval as te
from scripts import transfer_fleet_train as ft

BASELINES = pilot.CONTROLLERS  # ("drift", "steer")


def _need(ok, message: str) -> None:
    if not ok:
        raise ValueError(message)


def load_policy(path: str, size: int) -> dict:
    params = ft.load_params(path)
    _need(len(params["pi"]) == 3 and params["pi"][0]["w"].shape[0] == size,
          f"{path}: not a fleet policy for this task and record (want {size} inputs)")
    return params


def _row(launch: dict, name: str, path, kind: str, values: dict, metrics, failed: int = 0) -> str:
    row = {"policy": name, "kind": kind, "params": path, **launch, "failed": int(failed), **{k: float(values[k]) for k in metrics}}
    return json.dumps(row) + "\n"


def run(task: str, manifest_path: str, policies: dict[str, str], out: str, baselines: bool = False, log=print, *,
        sigma_ms: float = ft.SIGMA_MS, action: str = "rate", features: str = "base") -> dict:
    """Fly every policy (and with baselines, drift and steer) on every month's launches and write the rows to `out`"""
    _need(policies or baselines, "give a --policy or --baselines")
    _need(not set(policies) & set(BASELINES), f"{BASELINES} name the baselines")
    mission = ft.Mission(task, sigma_ms=sigma_ms, action=action, features=features).check()
    cfg, metrics, headline = mission.cfg, ft.METRICS[task], ft.HEADLINE[task]
    manifest = te.read_manifest(manifest_path)
    segments = sorted(manifest["segments"], key=lambda s: s["month"])
    step = float(manifest["step_hours"])
    frames = max(s["hours"].size for s in segments)
    size = ft.make_env(mission).obs_size(len(manifest["altitude_km"]))
    flown = {name: (path, load_policy(path, size)) for name, path in policies.items()}
    evaluate = ft.make_evaluate(mission)
    hours = mission.step_hours * np.arange(1, mission.samples + 1)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    rows, worst, gaps, began = 0, 0.0, 0, time.time()
    with tmp.open("w") as f:
        for seg in segments:
            wind = winds.load(str(seg["path"]))  # as transfer_eval: the record's own forecast if it carries one
            _need(bool(jnp.isfinite(wind.truth.uv).all() and jnp.isfinite(wind.earlier.uv).all()), f"{seg['file']}: non-finite wind")
            launches, drawn = ft.draw_launches(mission, wind, seg["launch_seeds"])
            starts = np.array([float(d.start.hours[0]) for d in drawn])
            _need(np.allclose(starts, seg["start_hours"], atol=1e-3), f"{seg['file']}: launch starts differ from the manifest")
            truth, forecast = (te.pad_time(x, frames, step) for x in wind)
            start = te._utc(seg["start_time"])
            launch_fields = [{"task": task, "source": manifest["source"], "grid_deg": manifest["grid_deg"], "step_hours": step,
                              "file": seg["file"], "year": seg["year"], "month": seg["month"], "launch": i,
                              "launch_seed": seg["launch_seeds"][i], "start_hours": float(starts[i]),
                              "start_time": (start + dt.timedelta(hours=float(starts[i]))).isoformat(),
                              "region_lat": float(d.lat0), "region_lon": float(d.lon0), "n_balloons": cfg.n_balloons,
                              "sigma_ms": float(sigma_ms), "headline": headline} for i, d in enumerate(drawn)]

            for name, (path, params) in flown.items():
                accounted, lat, lon = evaluate(params, truth, forecast, launches)
                lat, lon = np.asarray(lat, float), np.asarray(lon, float)
                for i, launch in enumerate(drawn):
                    values = pilot.score(task, cfg, launch, {"lat": lat[i], "lon": lon[i], "hours": hours})
                    gap = abs(values[headline] - float(accounted[headline][i]))
                    worst, gaps = max(worst, gap), gaps + (gap > 1e-5)
                    f.write(_row(launch_fields[i], name, path, "learned", values, metrics))
                    rows += 1
                f.flush()
                log(f"{seg['year']}-{seg['month']:02d} {name}: {headline} {np.mean(np.asarray(accounted[headline])):.4f}")
            if baselines:
                for name in BASELINES:
                    got = []
                    for i, launch in enumerate(drawn):
                        flight = pilot.fly(task, name, cfg, wind, launch)
                        values = pilot.score(task, cfg, launch, flight)
                        got.append(values[headline])
                        f.write(_row(launch_fields[i], name, None, "baseline", values, metrics, flight["failed"]))
                        rows += 1
                    f.flush()
                    log(f"{seg['year']}-{seg['month']:02d} {name}: {headline} {np.mean(got):.4f}")
    # The rows hold mission_scores' float64 scores. The in-JAX float32 score (the training reward) can differ only
    # where a track passes within metres of a footprint's edge; report how often it did.
    tmp.rename(out)  # a row file exists only once it is whole
    return {"rows": rows, "months": len(segments), "policies": len(flown) + (len(BASELINES) if baselines else 0),
            "max_reward_gap": worst, "launches_with_reward_gap": gaps, "minutes": round((time.time() - began) / 60, 2)}


def main(argv: list[str] | None = None) -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--task", required=True, choices=ft.TASKS)
    ask.add_argument("--manifest", required=True, help="station keeping's monthly test records and launches (JSON)")
    ask.add_argument("--policy", action="append", default=[], metavar="NAME=PATH", help="params_best.npz of a fleet policy; repeatable")
    ask.add_argument("--baselines", action="store_true", help=f"also fly {' and '.join(BASELINES)}")
    ask.add_argument("--sigma-ms", type=float, default=ft.SIGMA_MS, help="fixed correction scale in m/s, as in training")
    ask.add_argument("--action", choices=ft.ACTIONS, default="rate", help="the policy's action, as in its training manifest")
    ask.add_argument("--features", choices=ft.FEATURES, default="base", help="the policy's features, as in its training manifest")
    ask.add_argument("--out", required=True, help="JSONL, one line per controller and launch")
    a = ask.parse_args(argv)
    policies = {}
    for item in a.policy:
        name, _, path = item.partition("=")
        if not name or not path or name in policies or name in BASELINES:
            ask.error(f"--policy takes NAME=PATH with a new NAME (not {BASELINES}), not {item!r}")
        policies[name] = path
    if not policies and not a.baselines:
        ask.error("give a --policy or --baselines")
    print(json.dumps(run(a.task, a.manifest, policies, a.out, a.baselines, sigma_ms=a.sigma_ms, action=a.action, features=a.features, log=lambda m: print(m, flush=True))),
          flush=True)


if __name__ == "__main__":
    main()
