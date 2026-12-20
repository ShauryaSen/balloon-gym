"""balloongym: stratospheric balloon control on historical wind with realistic forecasts, built on the project's
simulator (balloongym.sim).

    import balloongym as bg
    task = bg.task("station_keeping")                  # or "area_coverage", "targeted_observation"
    wind = bg.synthetic()                              # or bg.load("record.npz")
    res = bg.evaluate(task, wind, "drift", seeds=range(4))
    print(bg.summary(res["score"]))
    res = bg.evaluate_split(task, my_policy, "test2022", records="records/era5_test_coarse")   # the paper's test

    cfg = bg.reference("area_coverage")                # the reference configuration (balloongym.config)
    two = bg.config("area_coverage", n_balloons=2)     # a custom copy: two.label == "custom", two.diff(cfg)
    out = bg.evaluate_config(two, "steer", records="records/era5_test_coarse", out="steer.json")   # with provenance

Importing the package also registers the Gymnasium environments: BalloonGym/StationKeeping-v0 (balloongym.gym_env),
BalloonGym/AreaCoverage-v0 and BalloonGym/TargetedObservation-v0 (balloongym.mission_env), and, on hold for the
benchmark, Reach-v0, MaxDistance-v0 and Waypoints-v0, each with a Fleet-v0 of four balloons (balloongym.gym_env).
"""

import dataclasses

from gymnasium.envs.registration import register

from balloongym import missions, splits
from balloongym.benchmark import evaluate, evaluate_split, summary
from balloongym.config import Config, config, reference
from balloongym.env import FleetEnv, StationEnv, StationFleetEnv, make_env, missions_for, station_features
from balloongym.missions import Mission
from balloongym.provenance import evaluate_config
from balloongym.sim.station_env import DOWN, STAY, UP
from balloongym.tasks import TASKS, Task, make_task
from balloongym.wind import Wind, from_arrays, load, save, synthetic

__version__ = "0.3.0"

BENCHMARK = ("station_keeping", "area_coverage", "targeted_observation")
_MISSIONS = {"area_coverage": "area", "targeted_observation": "targets"}


def task(name: str, **settings) -> Task | Mission:
    """The benchmark task `name` (one of BENCHMARK, or an on-hold task of TASKS); settings go to make_task for station
    keeping and, for the fleet tasks, to missions.Mission (sharing, forecast, energy, ...) or missions.PilotConfig"""
    if name in _MISSIONS:
        own = {f.name for f in dataclasses.fields(Mission)} - {"task", "cfg"}
        mission = {k: v for k, v in settings.items() if k in own}
        pilot = {k: v for k, v in settings.items() if k not in own}
        return Mission(_MISSIONS[name], cfg=missions.PilotConfig(**pilot), **mission).check()
    return make_task(name, **settings)

ENV_IDS = {"station_keeping": "StationKeeping", "area_coverage": "AreaCoverage", "targeted_observation": "TargetedObservation",
           "reach": "Reach", "max_distance": "MaxDistance", "waypoints": "Waypoints"}

_ENTRY = "balloongym.gym_env:BalloonGymEnv"
_VECTOR = "balloongym.vector_env:BalloonGymVectorEnv"  # gym.make_vec(id, num_envs, vectorization_mode="vector_entry_point")
_MISSION_ENTRY = "balloongym.mission_env:MissionGymEnv"

for _task, _name in ENV_IDS.items():
    if _task in _MISSIONS:
        register(id=f"BalloonGym/{_name}-v0", entry_point=_MISSION_ENTRY, kwargs={"task": _task})
        continue
    register(id=f"BalloonGym/{_name}-v0", entry_point=_ENTRY, vector_entry_point=_VECTOR, kwargs={"task": _task})
    register(id=f"BalloonGym/{_name}Fleet-v0", entry_point=_ENTRY, vector_entry_point=_VECTOR, kwargs={"task": _task, "n_balloons": 4})

__all__ = ["BENCHMARK", "DOWN", "STAY", "TASKS", "UP", "Config", "FleetEnv", "Mission", "StationEnv", "StationFleetEnv", "Task", "Wind",
           "config", "evaluate", "evaluate_config", "evaluate_split", "from_arrays", "load", "make_env", "make_task", "missions_for",
           "reference", "save", "splits", "station_features", "summary", "synthetic", "task"]
