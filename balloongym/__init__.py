"""BalloonGym: a benchmark for controlling stratospheric balloons that steer only by changing altitude.

    import balloongym as bg

    wind = bg.synthetic()                                                # or bg.load("record.npz"), bg.from_arrays(...)
    res = bg.evaluate("station_keeping", wind, "drift", seeds=8)         # or your own function of an observation
    print(bg.summary(res["score"]))

    policy = bg.pretrained("area_coverage", "ppo")                       # a published policy
    bg.evaluate_split("area_coverage", "ppo", "test2022", params=policy)  # the 384 test launches

    bg.task("area_coverage", n_balloons=2, sharing="private")            # a variation, accepted wherever a mission is

Importing the package registers BalloonGym/StationKeeping-v0, BalloonGym/AreaCoverage-v0 and
BalloonGym/TargetedObservation-v0 with Gymnasium. The trainers are in balloongym.train, and the environments as pure JAX
functions in balloongym.env (station keeping) and balloongym.missions (the fleet missions).
"""

from gymnasium.envs.registration import register

from balloongym import missions, splits
from balloongym.benchmark import compare, evaluate, evaluate_split, summary
from balloongym.config import BENCHMARK, Config, config, reference
from balloongym.env import station_features
from balloongym.missions import Mission, fleet_features
from balloongym.policies import load_policy, pretrained, save_policy
from balloongym.provenance import evaluate_config
from balloongym.sim.station_env import DOWN, STAY, UP
from balloongym.tasks import Task, make_task
from balloongym.wind import Wind, from_arrays, load, save, synthetic, with_forecast, with_forecast_error, with_levels

__version__ = "0.3.0"

__all__ = ["BENCHMARK", "DOWN", "STAY", "UP", "Config", "Wind", "compare", "config", "evaluate", "evaluate_config", "evaluate_split",
           "fleet_features", "from_arrays", "load", "load_policy", "pretrained", "reference", "save", "save_policy", "splits",
           "station_features", "summary", "synthetic", "task", "with_forecast", "with_forecast_error", "with_levels"]


def task(name: str, **settings) -> Task | Mission:
    """The benchmark mission `name` (one of BENCHMARK) with any of its settings changed. balloongym.tasks.make_task lists
    station keeping's settings, and missions.FleetConfig and missions.Mission the fleet missions'."""
    if name not in BENCHMARK:
        raise ValueError(f"no mission {name!r}: one of {', '.join(BENCHMARK)}")
    return missions.make_mission(name, **settings) if name in missions.FLEET else make_task(name, **settings)


for _mission, _id, _module, _env in (
        ("station_keeping", "StationKeeping", "gym_env:BalloonGymEnv", "vector_env:BalloonGymVectorEnv"),
        ("area_coverage", "AreaCoverage", "mission_env:MissionGymEnv", "mission_vector_env:MissionGymVectorEnv"),
        ("targeted_observation", "TargetedObservation", "mission_env:MissionGymEnv", "mission_vector_env:MissionGymVectorEnv")):
    register(id=f"BalloonGym/{_id}-v0", entry_point=f"balloongym.{_module}", vector_entry_point=f"balloongym.{_env}", kwargs={"task": _mission})
