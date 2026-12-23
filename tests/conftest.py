"""The experimental travel tasks, registered with Gymnasium for these tests only: they are not part of the benchmark."""

from gymnasium.envs.registration import register

import balloongym  # noqa: F401  the benchmark's own environments

for name, env_id in (("reach", "Reach"), ("max_distance", "MaxDistance"), ("waypoints", "Waypoints")):
    for suffix, fleet in (("", {}), ("Fleet", {"n_balloons": 4})):
        register(id=f"BalloonGym/{env_id}{suffix}-v0", entry_point="balloongym.gym_env:BalloonGymEnv",
                 vector_entry_point="balloongym.vector_env:BalloonGymVectorEnv", kwargs={"task": name, **fleet})
