"""A task of your own: a score of the flown tracks. Every controller flies the benchmark's launches as before.

    python examples/my_task.py
"""

import jax.numpy as jnp
import numpy as np

import balloongym as bg
from balloongym import mission_scores, missions


def time_in_region(launch: missions.Launch, flight: dict) -> float:
    """The new task's score: the share of samples with some balloon within the 500 km region"""
    inside = mission_scores.within(flight["lat"], flight["lon"], [launch.lat0], [launch.lon0], 500.0)[..., 0]  # (samples, balloons)
    return float(inside.any(axis=1).mean())


def stay_low(obs):
    """A policy: every balloon to the bottom of the band"""
    return -jnp.ones(obs.shape[0])


wind = bg.synthetic(hours=120, step_hours=6, levels=18, lat=(-30, 30), resolution_deg=10)
fleet = bg.task("area_coverage")  # the fleet tasks' launches, flight and observation; only the score is new
for controller in ("drift", "steer", stay_low):  # steer chases area coverage, not this score
    launches, flown = missions.flights(fleet, wind, controller, seeds=range(8))
    scores = [time_in_region(launch, flight) for launch, flight in zip(launches, flown)]
    print(f"{getattr(controller, '__name__', controller):8s} time in region {np.mean(scores):.3f}")
