"""balloongym: stratospheric balloon control on historical wind with realistic forecasts, built on the project's
simulator (balloongym.sim).

    import balloongym as bg
    task = bg.task("station_keeping")                  # or "area_coverage", "targeted_observation"
    wind = bg.synthetic()                              # or bg.load("record.npz")
    res = bg.evaluate(task, wind, "drift", seeds=range(4))
    print(bg.summary(res["score"]))
    res = bg.evaluate_split(task, my_policy, "test2022", records="records/era5_test_coarse")   # the paper's test

Importing the package also registers the Gymnasium environments (balloongym.gym_env): BalloonGym/StationKeeping-v0
and, on hold for the benchmark, Reach-v0, MaxDistance-v0 and Waypoints-v0, each with a Fleet-v0 of four balloons.
"""

from gymnasium.envs.registration import register

from balloongym import missions, splits
from balloongym.benchmark import evaluate, evaluate_split, summary
from balloongym.env import FleetEnv, StationEnv, StationFleetEnv, make_env, missions_for, station_features
from balloongym.missions import Mission
from balloongym.sim.station_env import DOWN, STAY, UP
from balloongym.tasks import TASKS, Task, make_task
from balloongym.wind import Wind, from_arrays, load, save, synthetic

__version__ = "0.3.0"

BENCHMARK = ("station_keeping", "area_coverage", "targeted_observation")
_MISSIONS = {"area_coverage": "area", "targeted_observation": "targets"}


def task(name: str, **settings) -> Task | Mission:
    """The benchmark task `name` (one of BENCHMARK, or an on-hold task of TASKS); settings go to make_task for station
    keeping and to missions.PilotConfig for the fleet tasks"""
    if name in _MISSIONS:
        return Mission(_MISSIONS[name], cfg=missions.PilotConfig(**settings)).check()
    return make_task(name, **settings)

ENV_IDS = {"station_keeping": "StationKeeping", "reach": "Reach", "max_distance": "MaxDistance", "waypoints": "Waypoints"}

_ENTRY = "balloongym.gym_env:BalloonGymEnv"
_VECTOR = "balloongym.vector_env:BalloonGymVectorEnv"  # gym.make_vec(id, num_envs, vectorization_mode="vector_entry_point")

for _task, _name in ENV_IDS.items():
    register(id=f"BalloonGym/{_name}-v0", entry_point=_ENTRY, vector_entry_point=_VECTOR, kwargs={"task": _task})
    register(id=f"BalloonGym/{_name}Fleet-v0", entry_point=_ENTRY, vector_entry_point=_VECTOR, kwargs={"task": _task, "n_balloons": 4})

__all__ = ["BENCHMARK", "DOWN", "STAY", "TASKS", "UP", "FleetEnv", "Mission", "StationEnv", "StationFleetEnv", "Task", "Wind", "evaluate",
           "evaluate_split", "from_arrays", "load", "make_env", "make_task", "missions_for", "save", "splits", "station_features", "summary",
           "synthetic", "task"]
