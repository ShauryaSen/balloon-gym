"""A Gymnasium vector environment: num_envs episodes of one task stepped together in one jitted, vmapped call.

    import gymnasium as gym
    import balloongym

    envs = gym.make_vec("BalloonGym/Reach-v0", num_envs=256, vectorization_mode="vector_entry_point", wind="train")
    obs, info = envs.reset(seed=0)                       # (256, obs_size)
    obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())

Takes the same keyword arguments as the single environment (balloongym.gym_env), except render_mode. Each
environment draws its own launch from the same pool and its own forecast error. Autoreset is Gymnasium's
default, next-step: the step after an episode ends resets that environment, returning its first observation
with reward 0 and neither flag set.

With a pool or a generator, the batch moves to the next wind once num_envs * wind_every episodes have ended
in the current one (wind_every episodes per environment on average). Episodes still running then are cut short:
that step returns them truncated, and the next step starts every environment in the new wind.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

from balloongym.gym_env import OBS_BOUND, BalloonGymEnv


class BalloonGymVectorEnv(VectorEnv):
    metadata = {"autoreset_mode": AutoresetMode.NEXT_STEP, "render_modes": []}

    def __init__(self, num_envs: int = 1, task: str = "reach", **kwargs: Any):
        kwargs.pop("render_mode", None)
        self.single = BalloonGymEnv(task=task, **kwargs)
        self.num_envs = num_envs
        self.single_observation_space = self.single.observation_space
        self.single_action_space = self.single.action_space
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        self.action_space = batch_space(self.single_action_space, num_envs)
        self.task = self.single.task
        core = self.single.core

        def reset_one(arg, missions, key):
            return core.reset(arg, missions, key)

        def step_all(arg, missions, states, actions, needs_reset, keys):
            obs, new, reward, terminated, truncated, info = jax.vmap(lambda s, a: core.step(arg, s, a))(states, actions)
            fresh_obs, fresh = jax.vmap(lambda k: reset_one(arg, missions, k))(keys)
            pick = lambda a, b: jnp.where(needs_reset.reshape((-1,) + (1,) * (jnp.ndim(a) - 1)), a, b)
            return (pick(fresh_obs, obs), jax.tree.map(pick, fresh, new), jnp.where(needs_reset, 0.0, reward),
                    terminated & ~needs_reset, truncated & ~needs_reset, info)

        self._reset = jax.jit(jax.vmap(reset_one, in_axes=(None, None, 0)))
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

    def _actions(self, actions) -> jax.Array:
        a = jnp.asarray(np.asarray(actions))
        n = self.task.n_balloons
        if self.single.station:
            return a.astype(jnp.int32).reshape((self.num_envs,) if n == 1 else (self.num_envs, n))
        a = (1.0 - a.astype(jnp.float32)) if self.single.discrete else a.astype(jnp.float32)  # 0 up, 1 stay, 2 down
        return a.reshape(self.num_envs, n)

    def reset(self, *, seed: int | list[int] | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self._key = jax.random.key(int(seed if np.isscalar(seed) else seed[0]))
        obs, self._states = self._reset(self.single._arg(), self.single.missions, self._keys())
        self._needs_reset[:] = False
        return self._obs(obs), {}

    def step(self, actions):
        if self._states is None:
            raise RuntimeError("call reset() before step()")
        obs, self._states, reward, terminated, truncated, info = self._step(
            self.single._arg(), self.single.missions, self._states, self._actions(actions), jnp.asarray(self._needs_reset), self._keys())
        terminated, truncated = np.asarray(terminated), np.array(truncated)
        self._ended += int((terminated | truncated).sum())
        if self.single.source.rotates and self._ended >= self.num_envs * self.single.wind_every:
            truncated |= ~terminated  # cut short in the old wind; the next step starts all in the new one
            self.single.advance_wind()
            self._ended = 0
        self._needs_reset = terminated | truncated
        return self._obs(obs), np.asarray(reward, np.float32), terminated, truncated, {k: np.asarray(v) for k, v in info.items()}
