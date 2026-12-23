"""Many episodes of a fleet mission stepped together, in one compiled call.

    import gymnasium as gym
    import balloongym  # registers the environments

    envs = gym.make_vec("BalloonGym/AreaCoverage-v0", num_envs=256, vectorization_mode="vector_entry_point")
    obs, info = envs.reset(seed=0)                                  # (256, balloons, features)
    obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())
    obs, info = envs.reset(options={"launch": range(256)})          # launch seeds, one per environment or one for all

It takes the single environment's keyword arguments (balloongym.mission_env), and its info holds the same entries, one
per environment. Every episode lasts as long, so the environments start and end together. Autoreset is Gymnasium's
default, next-step: the step after the episodes end starts new ones on newly drawn launches and returns their first
observations and reset()'s info, with reward 0 and neither flag set.

With several winds or a generator, every environment flies the same wind, and the batch moves to the next after
wind_every episodes each.
"""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

from balloongym import missions
from balloongym.gym_env import check_action, positions
from balloongym.mission_env import MissionGymEnv, clipped, place


class MissionGymVectorEnv(VectorEnv):
    metadata = {"autoreset_mode": AutoresetMode.NEXT_STEP, "render_modes": []}

    def __init__(self, num_envs: int = 1, task: str = "area_coverage", **kwargs: Any):
        self.single = MissionGymEnv(task=task, **kwargs)
        self.num_envs, self.mission = num_envs, self.single.mission
        self.single_observation_space = self.single.observation_space
        self.single_action_space = self.single.action_space
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        self.action_space = batch_space(self.single_action_space, num_envs)
        self._reset = jax.jit(jax.vmap(self.single.core.reset, in_axes=(None, None, 0)))
        self._advance = jax.jit(jax.vmap(self.single.advance, in_axes=(None, None, 0, 0, 0)))
        self._metrics = jax.jit(jax.vmap(self.single.core.metrics))
        self._states = None
        self._ended = False

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """(obs, info). options={"launch": s} flies launch seed s, or one per environment; otherwise each environment
        draws one from the environment's seeds"""
        super().reset(seed=seed)
        self.single.count_episode()
        if options and "launch" in options:
            self._seeds = np.broadcast_to(np.asarray(options["launch"], int), self.num_envs)
        else:
            self._seeds = self.np_random.choice(self.single.seeds, self.num_envs)
        self._current = jax.tree.map(lambda *xs: np.stack(xs), *(self.single.launch(int(s)) for s in self._seeds))
        obs, self._states = self._reset(self.single.wind.truth, self.single.forecast, self._current)
        self._ended = False
        return clipped(obs), {"score": np.zeros(self.num_envs), "launch": self._seeds, **positions(self._states),
                              **place(self.mission, self._current)}

    def step(self, actions):
        if self._states is None:
            raise RuntimeError("call reset() before step()")
        flags = np.zeros((2, self.num_envs), bool)  # terminated, truncated
        if self._ended:
            obs, info = self.reset()
            return obs, np.zeros(self.num_envs, np.float32), *flags, info
        actions = check_action(actions, self.action_space.shape, discrete=False).astype(np.float32)
        obs, self._states, reward, _ = self._advance(self.single.wind.truth, self.single.forecast, self._current, self._states, actions)
        values = {k: np.asarray(v) for k, v in self._metrics(self._current, self._states).items()}
        self._ended = int(self._states.move[0]) >= self.mission.n_decisions
        flags[1] = self._ended
        info = {"score": values[missions.HEADLINE[self.mission.task]], "launch": self._seeds, **positions(self._states)}
        return clipped(obs), np.asarray(reward), *flags, {**info, **(values if self._ended else {})}
