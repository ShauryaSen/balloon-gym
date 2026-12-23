"""The Gymnasium interface to the two fleet missions, area coverage and targeted observation.

    import gymnasium as gym
    import balloongym  # registers the environments

    env = gym.make("BalloonGym/AreaCoverage-v0")              # or "BalloonGym/TargetedObservation-v0"
    obs, info = env.reset(seed=0)                             # obs (balloons, features)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    obs, info = env.reset(options={"launch": 7})              # launch seed 7, as balloongym.evaluate flies it

The environment is missions.make_env's, stepped one decision at a time:

    observation  (n_balloons, features) float32, one row per balloon, as missions.make_env's docstring lists them,
                 clipped to +-OBS_BOUND (gym_env's). features = env.unwrapped.core.obs_size(levels)
    action       (n_balloons,) in [-1, 1]: each balloon's climb for the next decision, through missions.rate with
                 u = artanh(a). With action "rate" (the reference) that is a * the climb cap (1.1 km per 3 h), as
                 balloongym.evaluate flies a policy function; with "target" it picks an altitude across the band
    step         one decision (decide_minutes, 60 in the reference): the balloons fly 3 min steps of the true wind
    reward       the decision's increment of the headline score (coverage, or visit_fraction), so an episode's
                 return equals the headline balloongym.evaluate reports for the same launch (up to float32 sums)
    end          truncated after the episode's decisions (48 in the reference); never terminated
    info         "score" (the headline so far) and "launch" (the seed); at the end every mission metric
                 (missions.METRICS: coverage, ever_covered, overlap; or visit_fraction, visits, sites_seen)
    memory       reset() clears the fleet's reading buffer and takes the first readings at the launch

Keyword arguments to gym.make:

    wind         "synthetic" (default, no download), a path to a record (.npz), a balloongym.wind.Wind, or a
                 split or month name (balloongym.records)
    wind_seed    which synthetic field
    launches     how many training launches reset() draws from (default 256, seeds from env.TRAIN_SEED_OFFSET)
    seeds        the launch seeds reset() draws from, in place of the training launches
    config       a balloongym.Config (or a path to a saved one) for this mission; else the reference
    any setting  of the mission's configuration, e.g. n_balloons=2, decide_minutes=30 (Config.replace)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces

from balloongym import missions, records
from balloongym import wind as winds
from balloongym.config import FLEET, Config, config, reference
from balloongym.env import TRAIN_SEED_OFFSET
from balloongym.gym_env import OBS_BOUND


def _wind(wind, seed: int) -> winds.Wind:
    if isinstance(wind, winds.Wind):
        return wind
    if wind == "synthetic":
        return winds.synthetic(seed)
    if isinstance(wind, (str, Path)) and records.months(str(wind)) is None:
        return winds.load(str(wind))
    return records.open_wind("area_coverage", str(wind))[0]


class MissionGymEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, task: str = "area_coverage", wind: str | winds.Wind = "synthetic", wind_seed: int = 0, launches: int = 256,
                 seeds=None, config: Config | str | Path | None = None, render_mode: str | None = None, **settings: Any):
        if task not in FLEET:
            raise ValueError(f"task is one of {tuple(FLEET)}, not {task!r}")
        base = reference(task) if config is None else (config if isinstance(config, Config) else _load(config))
        if base.mission != task:
            raise ValueError(f"the configuration is {base.mission}'s, not {task}'s")
        if "weather" not in settings:  # what this environment flies, for its configuration's record
            settings["weather"] = f"synthetic:{wind_seed}" if isinstance(wind, str) and wind == "synthetic" else (
                Path(wind).name if isinstance(wind, (str, Path)) else "user")
        self.config = base.replace(**settings)
        self.mission = self.config.build()
        self.core = missions.make_env(self.mission)
        self.wind = _wind(wind, wind_seed)
        self.seeds = tuple(int(s) for s in seeds) if seeds is not None else tuple(range(TRAIN_SEED_OFFSET, TRAIN_SEED_OFFSET + launches))
        if not self.seeds:
            raise ValueError("at least one launch seed")
        self.render_mode = render_mode
        self.levels = jnp.asarray(self.wind.earlier.altitude_km)
        n = self.mission.cfg.n_balloons
        size = self.core.obs_size(int(self.levels.shape[0]))
        self.observation_space = spaces.Box(-OBS_BOUND, OBS_BOUND, (n, size), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (n,), np.float32)
        self._reset = jax.jit(self.core.reset)
        self._advance = jax.jit(self.core.advance)
        self._metrics = jax.jit(self.core.metrics)
        self._launches: dict[int, missions.Launches] = {}
        self._state = None

    def launch(self, seed: int) -> missions.Launches:
        """Launch `seed` in the environment's wind, as balloongym.evaluate draws it"""
        if seed not in self._launches:
            stacked, _ = missions.draw_launches(self.mission, self.wind, [seed])
            self._launches[seed] = missions.take(stacked, 0)
        return self._launches[seed]

    def _obs(self, obs) -> np.ndarray:
        return np.clip(np.asarray(obs, np.float32), -OBS_BOUND, OBS_BOUND)

    def _info(self) -> dict[str, Any]:
        values = self._metrics(self._current, self._state)
        return {"score": float(values[missions.HEADLINE[self.mission.task]]), "launch": self._seed}

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """(obs, info). options={"launch": s} flies launch seed s; otherwise one drawn from the environment's seeds"""
        super().reset(seed=seed)
        if options and "launch" in options:
            self._seed = int(options["launch"])
        else:
            self._seed = self.seeds[int(self.np_random.integers(len(self.seeds)))]
        self._current = self.launch(self._seed)
        obs, self._state = self._reset(self.wind.truth, self.wind.earlier, self._current)
        return self._obs(obs), self._info()

    def rates(self, action) -> jax.Array:
        """Each balloon's climb rate (km/h) for an action in [-1, 1]"""
        a = jnp.clip(jnp.asarray(np.asarray(action), jnp.float32).reshape(-1), -1.0, 1.0)
        if self.mission.action == "rate":
            return self.mission.rate_cap * a  # missions.rate of artanh(a), exactly
        return missions.rate(self.mission, jnp.arctanh(a), self._state.balloons.altitude_km, self.levels)

    def step(self, action):
        if self._state is None:
            raise RuntimeError("call reset() before step()")
        if int(self._state.move) >= self.mission.n_decisions:
            raise RuntimeError("the episode has ended: call reset()")
        obs, self._state, reward, _ = self._advance(self.wind.truth, self.wind.earlier, self._current, self._state, self.rates(action))
        truncated = int(self._state.move) >= self.mission.n_decisions
        info = self._info()
        if truncated:
            info.update({k: float(v) for k, v in self._metrics(self._current, self._state).items()})
        return self._obs(obs), float(reward), False, truncated, info


def _load(path) -> Config:
    return config(Path(path))
