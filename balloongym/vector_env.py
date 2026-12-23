"""Many episodes of station keeping stepped together, in one compiled call.

    import gymnasium as gym
    import balloongym  # registers the environments

    envs = gym.make_vec("BalloonGym/StationKeeping-v0", num_envs=256, vectorization_mode="vector_entry_point")
    obs, info = envs.reset(seed=0)                                  # (256, 112)
    obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())
    obs, info = envs.reset(options={"launch": range(256)})          # launch seeds, one per environment or one for all

It takes the single environment's keyword arguments (balloongym.gym_env) except render_mode, and its info holds the
same entries, one per environment. Each environment draws its own launches. Autoreset is Gymnasium's default,
next-step: the step after an episode ends resets that environment to a newly drawn launch and returns its first
observation, with reward 0 and neither flag set.

With several winds or a generator, the batch moves to the next wind once num_envs * wind_every episodes have ended
in the current one. Episodes still running then are cut short: that step returns them truncated, and the next step
starts every environment in the new wind.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

from balloongym.gym_env import OBS_BOUND, BalloonGymEnv, check_action, positions


class BalloonGymVectorEnv(VectorEnv):
    metadata = {"autoreset_mode": AutoresetMode.NEXT_STEP, "render_modes": []}

    def __init__(self, num_envs: int = 1, task: str = "station_keeping", **kwargs: Any):
        kwargs.pop("render_mode", None)
        self.single = BalloonGymEnv(task=task, **kwargs)
        self.num_envs = num_envs
        self.single_observation_space = self.single.observation_space
        self.single_action_space = self.single.action_space
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        self.action_space = batch_space(self.single_action_space, num_envs)
        self.task = self.single.task
        core = self.single.core

        def step_all(arg, missions, states, actions, needs_reset, keys):
            obs, new, reward, terminated, truncated, info = jax.vmap(lambda s, a: core.step(arg, s, a))(states, actions)
            fresh_obs, fresh = jax.vmap(lambda k: core.reset(arg, missions, k))(keys)
            pick = lambda a, b: jnp.where(needs_reset.reshape((-1,) + (1,) * (jnp.ndim(a) - 1)), a, b)
            info = {k: jnp.where(needs_reset, 0.0, v) for k, v in info.items()}
            return (pick(fresh_obs, obs), jax.tree.map(pick, fresh, new), jnp.where(needs_reset, 0.0, reward),
                    terminated & ~needs_reset, truncated & ~needs_reset, info)

        self._reset = jax.jit(jax.vmap(core.reset, in_axes=(None, None, 0)))
        self._step = jax.jit(step_all)
        self._states = None
        self._needs_reset = np.zeros(num_envs, bool)
        self._key = jax.random.key(0)
        self._ended = 0  # episodes ended in the current wind

    def _keys(self) -> jax.Array:
        self._key, k = jax.random.split(self._key)
        return jax.random.split(k, self.num_envs)

    def _obs(self, obs) -> np.ndarray:
        obs = np.clip(np.asarray(obs, np.float32), -OBS_BOUND, OBS_BOUND)
        return obs.reshape(self.num_envs, -1) if self.task.n_balloons == 1 else obs

    def _positions(self) -> dict[str, np.ndarray]:
        shape = (self.num_envs,) if self.task.n_balloons == 1 else (self.num_envs, self.task.n_balloons)
        return {k: v.reshape(shape) for k, v in positions(self._states).items()}

    def reset(self, *, seed: int | list[int] | None = None, options: dict[str, Any] | None = None):
        """(obs, info). `seed` is one seed for the batch or one per environment. options={"launch": s} flies launch seed
        s, or one per environment, in the first episode; the episodes after it draw theirs"""
        keys = None
        if seed is not None:
            seeds = np.atleast_1d(np.asarray(seed, int))
            self._key = jax.random.key(int(seeds[0]))
            if np.ndim(seed):
                if len(seeds) != self.num_envs:
                    raise ValueError(f"{len(seeds)} seeds for {self.num_envs} environments")
                keys = jax.vmap(jax.random.key)(jnp.asarray(seeds))
        if options and "launch" in options:
            launches = np.asarray(options["launch"], int)
            if launches.shape not in ((), (self.num_envs,)):
                raise ValueError(f"launch is one launch seed or {self.num_envs}, one per environment")
            started = {s: self.single.start_launch(s) for s in np.unique(launches).tolist()}
            obs, self._states = jax.tree.map(lambda *xs: jnp.stack(xs), *(started[s] for s in np.broadcast_to(launches, self.num_envs).tolist()))
        else:
            obs, self._states = self._reset(self.single._arg(), self.single.missions, self._keys() if keys is None else keys)
        self._needs_reset[:] = False
        return self._obs(obs), {"score": np.zeros(self.num_envs), **self._positions()}

    def step(self, actions):
        if self._states is None:
            raise RuntimeError("call reset() before step()")
        single = self.single
        shape = (self.num_envs,) if single.station and self.task.n_balloons == 1 else (self.num_envs, self.task.n_balloons)
        actions = single.to_core(jnp.asarray(check_action(actions, shape, single.discrete)))
        obs, self._states, reward, terminated, truncated, info = self._step(
            single._arg(), single.missions, self._states, actions, jnp.asarray(self._needs_reset), self._keys())
        terminated, truncated = np.asarray(terminated), np.array(truncated)
        info = {k: np.asarray(v) for k, v in info.items()}
        if single.station and terminated.any():
            final = jax.vmap(single.core.final_score, in_axes=(None, 0))(single.wind, self._states)
            info["score"] = np.where(terminated, np.asarray(final), info["score"])
        info |= self._positions()
        self._ended += int((terminated | truncated).sum())
        if single.source.rotates and self._ended >= self.num_envs * single.wind_every:
            truncated |= ~terminated  # cut short in the old wind; the next step starts all in the new one
            single.advance_wind()
            self._ended = 0
        self._needs_reset = terminated | truncated
        return self._obs(obs), np.asarray(reward, np.float32), terminated, truncated, info
