"""The two fleet missions, area coverage and targeted observation, as Gymnasium environments.

    import gymnasium as gym
    import balloongym  # registers the environments

    env = gym.make("BalloonGym/AreaCoverage-v0")              # or "BalloonGym/TargetedObservation-v0"
    obs, info = env.reset(seed=0)                             # obs (balloons, features)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    obs, info = env.reset(options={"launch": 7})              # launch seed 7, as balloongym.evaluate flies it

    action       (n_balloons,) in [-1, 1], every hour: each balloon's climb rate as a share of the 1.1 km per 3 h cap;
                 with the setting action="target", an altitude from the bottom of the band to the top
    observation  (n_balloons, features), one row per balloon; balloongym.fleet_features names the columns
    reward       what the hour added to the score, so an episode's return is its score; or your own `reward`
    info         score         the score so far (area coverage's `coverage`, targeted observation's `visit_fraction`)
                 launch        the launch seed
                 lat, lon, altitude_km   each balloon's position
                 hours         the time, in hours into the wind record
                 region        (lat, lon) of the region's centre, from reset() only
                 sites         targeted observation: (sites, 2) lat, lon, from reset() only
                 windows       targeted observation: (sites, windows, 2) opening and closing times on the clock of
                               `hours`, from reset() only
                 and at the episode's end every metric balloongym.evaluate reports (missions.METRICS)
    end          truncated after 48 h; never terminated

Keyword arguments to gym.make:

    wind         "synthetic" (default, no download); "gp", "gp_ble" or "simplex", a random wind (balloongym.wind.random_field);
                 a path to a record (.npz); a balloongym.wind.Wind; a month or split of balloongym.records; a list of
                 these, flown in turn; or a balloongym.sources.WindSource, e.g. a Generator around a generative model
    wind_seed    which synthetic or random wind
    wind_every   with a list or a generator: episodes flown in one wind before moving to the next (64)
    launches     how many training launches reset() draws from (256)
    seeds        the launch seeds reset() draws from, in place of the training launches
    reward       a JAX function of a dict, in place of the default reward (missions.make_env lists what it holds)
    config       a balloongym.Config, or the path of a saved one; default the reference configuration
    any setting  of missions.FleetConfig or missions.Mission, e.g. n_balloons=2, physics="powered", window_hours=3

Each step is one compiled JAX call. To step many environments at once use gym.make_vec (balloongym.mission_vector_env)
or the pure functions of missions.make_env.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import gymnasium as gym
import jax
import numpy as np
from gymnasium import spaces

from balloongym import missions, records
from balloongym.config import Config, reference
from balloongym.env import TRAIN_SEED_OFFSET
from balloongym.gym_env import OBS_BOUND, check_action, positions, wind_source
from balloongym.sources import WindSource
from balloongym.wind import Wind


class MissionGymEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, task: str = "area_coverage", wind: str | Path | Wind | WindSource | list | tuple = "synthetic", wind_seed: int = 0,
                 wind_every: int = 64, launches: int = 256, seeds=None, reward: Callable[[dict[str, Any]], Any] | None = None,
                 config: Config | str | Path | None = None, render_mode: str | None = None, **settings: Any):
        if render_mode is not None:
            raise ValueError("the fleet missions have no rendering: leave render_mode out")
        if wind_every < 1:
            raise ValueError("wind_every is at least 1")
        if config is None:
            base = reference(task)
            day = records.day_of_year(wind) if isinstance(wind, str) else None
            if day is not None:
                settings.setdefault("day_of_year", day)
        else:
            base = config if isinstance(config, Config) else Config.load(config)
        if base.mission != task or task not in missions.FLEET:
            raise ValueError(f"the configuration is {base.mission}'s; this environment flies {task!r}, one of {tuple(missions.FLEET)}")
        self.source, self.wind_every, self._episodes = wind_source(wind, wind_seed), wind_every, 0
        name = f"{wind}:{wind_seed}" if wind == "synthetic" else self.source.label
        self.config = base.replace(**{"weather": Path(name).name, **settings})
        self.mission = self.config.build()
        self.core = missions.make_env(self.mission, reward)
        self.seeds = tuple(int(s) for s in seeds) if seeds is not None else tuple(range(TRAIN_SEED_OFFSET, TRAIN_SEED_OFFSET + launches))
        if not self.seeds:
            raise ValueError("at least one launch seed")
        self._fly_in(self.source.first())
        n = self.mission.cfg.n_balloons
        self.observation_space = spaces.Box(-OBS_BOUND, OBS_BOUND, (n, self.core.obs_size(len(self.levels))), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (n,), np.float32)
        self._reset = jax.jit(self.core.reset)
        self._advance = jax.jit(self.advance)
        self._metrics = jax.jit(self.core.metrics)
        self._state = None

    def _fly_in(self, wind: Wind) -> None:
        self.wind, self.forecast = wind, missions.seen_forecast(self.mission, wind)
        self.levels = self.forecast.altitude_km
        self._launches: dict[int, missions.Launches] = {}

    def count_episode(self) -> None:
        """Count an episode, moving to the source's next wind first when wind_every have been flown in this one"""
        if self.source.rotates and self._episodes and self._episodes % self.wind_every == 0:
            self._fly_in(self.source.next())
        self._episodes += 1

    def launch(self, seed: int) -> missions.Launches:
        """Launch `seed` in the environment's wind, as balloongym.evaluate draws it"""
        if seed not in self._launches:
            stacked, _ = missions.draw_launches(self.mission, self.wind, [seed])
            self._launches[seed] = missions.take(stacked, 0)
        return self._launches[seed]

    def advance(self, truth, forecast, launch, state, action):
        """core.advance for an action in [-1, 1] per balloon"""
        rate = missions.action_rate(self.mission, action, state.balloons.altitude_km, forecast.altitude_km)
        return self.core.advance(truth, forecast, launch, state, rate)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """(obs, info). options={"launch": s} flies launch seed s; otherwise one drawn from the environment's seeds"""
        super().reset(seed=seed)
        self.count_episode()
        drawn = self.seeds[int(self.np_random.integers(len(self.seeds)))]
        self._seed = int((options or {}).get("launch", drawn))
        self._current = self.launch(self._seed)
        obs, self._state = self._reset(self.wind.truth, self.forecast, self._current)
        return clipped(obs), {"score": 0.0, "launch": self._seed, **positions(self._state), **place(self.mission, self._current)}

    def step(self, action):
        if self._state is None:
            raise RuntimeError("call reset() before step()")
        if int(self._state.move) >= self.mission.n_decisions:
            raise RuntimeError("the episode has ended: call reset()")
        action = check_action(action, self.action_space.shape, discrete=False).astype(np.float32)
        obs, self._state, reward, _ = self._advance(self.wind.truth, self.forecast, self._current, self._state, action)
        values = {k: float(v) for k, v in self._metrics(self._current, self._state).items()}
        truncated = int(self._state.move) >= self.mission.n_decisions
        info = {"score": values[missions.HEADLINE[self.mission.task]], "launch": self._seed, **positions(self._state)}
        return clipped(obs), float(reward), False, truncated, {**info, **(values if truncated else {})}


def clipped(obs) -> np.ndarray:
    return np.clip(np.asarray(obs, np.float32), -OBS_BOUND, OBS_BOUND)


def place(mission: missions.Mission, launch: missions.Launches) -> dict[str, np.ndarray]:
    """reset()'s info on where a launch's mission is; `launch` may be a stack, one launch per environment"""
    out = {"region": np.stack([launch.lat0, launch.lon0], -1)}
    if mission.task == "targets":
        out["sites"] = np.stack([launch.site_lat, launch.site_lon], -1)
        out["windows"] = np.asarray(launch.windows) + np.asarray(launch.start.hours)[..., 0, None, None, None]
    return out
