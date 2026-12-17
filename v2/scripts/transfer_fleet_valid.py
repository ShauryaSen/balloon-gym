"""Score a trained fleet run and the drift and steer references on its own 2021 ERA5 validation launches. Never
2022: it reads only the run's manifest.json "valid" panel, re-checks each file with transfer_train.describe as
validation (ERA5 2021 only) and writes <run>/validation.json. This is the pilot's check of whether the learned
policy beats steer before the full queue (v2/FLEET_TRANSFER.md, open decision 1).

    python scripts/transfer_fleet_valid.py runs/fleet1/fleet-targets-pilot-limited-s1-<job>

Every controller flies the launches the trainer validated on, with the trainer's forecast (24 h persistence rebuilt
from the record), and is scored by mission_pilot.score in float64, as transfer_fleet_eval scores the test.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from balloongym import wind as winds
from scripts import mission_pilot as pilot
from scripts import transfer_fleet_train as ft
from scripts.transfer_train import describe


def main(argv=None) -> dict:
    run = Path((argv or sys.argv[1:])[0])
    manifest = json.loads((run / "manifest.json").read_text())
    task, headline = manifest["task"], manifest["headline"]
    mission = ft.Mission(task, sigma_ms=manifest["sigma_ms"], action=manifest.get("action", "rate"), features=manifest.get("features", "base")).check()
    cfg, metrics = mission.cfg, ft.METRICS[task]
    evaluate = ft.make_evaluate(mission)
    hours = mission.step_hours * np.arange(1, mission.samples + 1)
    policies = {name: ft.load_params(run / f"params_{name}.npz") for name in ("best", "last") if (run / f"params_{name}.npz").exists()}
    began, scores = time.time(), {}
    for info in manifest["valid"]:
        path = Path(info["file"])
        if "2022" in path.name or describe(path, True)["sha256"] != info["sha256"]:
            raise ValueError(f"{path}: not the run's 2021 validation file")
        truth = winds.load_record(str(path))
        wind = winds.Wind(truth, winds.persistence(truth))
        launches, drawn = ft.draw_launches(mission, wind, info["launch_seeds"])
        if not np.allclose([float(d.start.hours[0]) for d in drawn], info["start_hours"], atol=1e-3):
            raise ValueError(f"{path}: launch starts differ from the manifest")
        for name, params in policies.items():
            _, lat, lon = evaluate(params, wind.truth, wind.earlier, launches)
            lat, lon = np.asarray(lat, float), np.asarray(lon, float)
            for i, launch in enumerate(drawn):
                values = pilot.score(task, cfg, launch, {"lat": lat[i], "lon": lon[i], "hours": hours})
                scores.setdefault(f"learned_{name}", []).append({k: float(values[k]) for k in metrics})
        for name in pilot.CONTROLLERS:
            for launch in drawn:
                values = pilot.score(task, cfg, launch, pilot.fly(task, name, cfg, wind, launch))
                scores.setdefault(name, []).append({k: float(values[k]) for k in metrics})
        print(path.name, {k: round(float(np.mean([r[headline] for r in v[-len(drawn):]])), 4) for k, v in scores.items()}, flush=True)
    summary = {"task": task, "source": manifest["source"], "seed": manifest["seed"], "headline": headline,
               "launches": len(scores["drift"]), "minutes": round((time.time() - began) / 60, 2),
               "mean": {name: {k: float(np.mean([r[k] for r in rows])) for k in metrics} for name, rows in scores.items()},
               "sd_over_launches": {name: float(np.std([r[headline] for r in rows], ddof=1)) for name, rows in scores.items()},
               "learned_best_minus_steer_paired": float(np.mean([a[headline] - b[headline] for a, b in zip(scores.get("learned_best", []), scores["steer"])]))
               if "learned_best" in scores else None}
    with (run / "validation.json").open("x") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    main()
