"""The benchmark in brief: three tasks, controllers of your own against drift, scored as the paper scores them.
Synthetic wind, so no download; a minute on a laptop CPU.

    python examples/quickstart.py
"""

import jax.numpy as jnp

import balloongym as bg

wind = bg.synthetic(hours=120, step_hours=6, levels=18, lat=(-30, 30), resolution_deg=10)  # shaped like the test records


def toward_station(obs):
    """Station keeping: one observation (bg.station_features names it) -> 0 up, 1 stay, 2 down"""
    angle = obs[7:].reshape(-1, 3)[:, 1]  # per level, below to above the balloon: 0 if its wind blows to the station
    best = jnp.argmin(angle) - angle.shape[0] // 2  # levels up (+) or down (-) to the best wind
    return jnp.where(best > 0, bg.UP, jnp.where(best < 0, bg.DOWN, bg.STAY))


def spread_out(obs):
    """The fleet tasks: one row per balloon -> a climb per balloon in [-1, 1] of the climb rate"""
    altitude = obs[:, 0]  # -1 at the bottom of the band, 1 at the top
    target = jnp.linspace(-1.0, 1.0, obs.shape[0])  # each balloon its own level, so the fleet fans out
    return jnp.clip(4.0 * (target - altitude), -1.0, 1.0)


for name, mine in [("station_keeping", toward_station), ("area_coverage", spread_out), ("targeted_observation", spread_out)]:
    task = bg.task(name)
    for controller in ("drift", mine):
        res = bg.evaluate(task, wind, controller, seeds=range(8))  # the same 8 launches for both
        s = bg.summary(res["score"])
        print(f"{name:21s} {getattr(controller, '__name__', controller):15s} {s['mean']:.3f} [{s['low']:.3f}, {s['high']:.3f}]")

# The paper's test, 384 launches of 2022, once the records are built (balloongym.splits):
#   bg.evaluate_split(task, mine, "test2022", records="records/era5_test_coarse")
