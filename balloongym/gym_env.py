"""Station keeping as a Gymnasium environment.

    import gymnasium as gym
    import balloongym  # registers the environments

    env = gym.make("BalloonGym/StationKeeping-v0")
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    obs, info = env.reset(options={"launch": 7})      # launch seed 7, as balloongym.evaluate flies it

    action       0 up, 1 stay, 2 down, every 3 min; one per balloon for a fleet
    observation  the entries balloongym.station_features names (112 for the default wind); a fleet has one row per balloon
    reward       1 within 50 km of the station, decaying outside, or your own `reward`
    info         score         the fraction of the steps so far that ended within 50 km; at the end of the episode, the
                               score balloongym.evaluate gives the launch
                 lat, lon, altitude_km   each balloon's position
                 hours         the time, in hours into the wind record
                 station       (lat, lon), from reset() only
    end          truncated after 48 h; terminated if the powered balloon fails. Its score then counts the failed balloon
                 drifting on to the end of the 48 h

Keyword arguments to gym.make:

    wind         "synthetic" (default, no download); "gp", "gp_ble" or "simplex", a random wind (balloongym.wind.random_field);
                 a path to a record (.npz); a balloongym.wind.Wind; a month or split of balloongym.records; a list of
                 records, flown in turn; or a balloongym.sources.WindSource, e.g. a Generator around a generative model
    wind_seed    which synthetic or random wind
    wind_every   with a list or a generator: episodes flown in one wind before moving to the next (64)
    kernel       the covariance of the forecast correction: "default" (fitted to ERA5) or "fit" (fitted to this wind,
                 with the assumed error size unless sigma_ms is given)
    launches     how many training launches reset() draws from (256)
    seeds        the launch seeds reset() draws from, in place of the training launches
    reward       a JAX function of a dict, in place of the default reward (balloongym.env lists what it holds)
    config       a balloongym.Config, or the path of a saved one; default the reference configuration
    any setting  of balloongym.tasks.make_task, e.g. n_balloons=4, physics="powered", station=(2.0, 120.0)

Each step is one compiled JAX call. To step many environments at once use gym.make_vec (balloongym.vector_env) or
the pure functions in balloongym.env.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces

from balloongym import kernels, records, splits
from balloongym import wind as winds
from balloongym.config import Config
from balloongym.env import TRAIN_SEED_OFFSET, StationEnv, StationFleetEnv, StationState, make_env, missions_for
from balloongym.sim import rl
from balloongym.sim.cells import keys
from balloongym.sources import Fixed, Pool, WindSource
from balloongym.tasks import make_task

OBS_BOUND = 50.0  # observations are clipped here; every entry is scaled to about [-1, 1]
LEVELS = 18  # the synthetic and random winds' altitude levels, as the ERA5 records have


@functools.lru_cache(maxsize=4)
def _cached_wind(wind: str, seed: int, family: str) -> tuple[winds.Wind, str]:
    """(the wind, how launches start in it) for "synthetic", a random wind, a split, a month or a path"""
    if wind == "synthetic":
        return winds.synthetic(seed, levels=LEVELS), "spread"
    if wind in winds.RANDOM:
        return winds.random_field(wind, seed, levels=LEVELS), "spread"
    if wind in splits.SPLITS:
        raise ValueError(f"{wind} is a benchmark split: score a controller on it with balloongym.evaluate_split")
    loaded, _, starts = records.open_wind("station_keeping" if family == "station" else "reach", wind)
    return loaded, starts


def wind_source(wind, seed: int = 0, task: str = "station_keeping") -> WindSource:
    """The source gym.make's `wind` names: `seed` chooses the synthetic or random wind, `task` which monthly records"""
    if isinstance(wind, WindSource):
        return wind
    if isinstance(wind, winds.Wind):
        return Fixed(wind)
    if isinstance(wind, (list, tuple)):
        return Pool([str(records.need(task, w)[0]) if isinstance(w, str) and records.months(w) else w for w in wind])
    if not isinstance(wind, (str, Path)):
        raise TypeError(f"wind is a name, a path, a Wind, a list of them or a WindSource, not {type(wind).__name__}")
    wind = str(wind)
    if len(records.months(wind) or ()) > 1:
        return Pool([str(p) for p in records.need(task, wind)])
    return Fixed(_cached_wind(wind, seed, records.family(task))[0], label=wind)


@functools.lru_cache(maxsize=16)
def _cached_missions(task, wind_name: str, wind_seed: int, seeds: tuple[int, ...]):
    return missions_for(task, _cached_wind(wind_name, wind_seed, records.family(task.name))[0], seeds)


def check_action(action, shape: tuple[int, ...], discrete: bool) -> np.ndarray:
    """`action` as an array of `shape`; ValueError if it is not a valid one"""
    a = np.asarray(action)
    if a.size != np.prod(shape, dtype=int):
        raise ValueError(f"an action has shape {shape}, not {a.shape}")
    if discrete and not np.isin(a, (0, 1, 2)).all():
        raise ValueError(f"an action is 0 (up), 1 (stay) or 2 (down), not {action}")
    if not discrete and not np.isfinite(a).all():
        raise ValueError(f"an action is finite, not {action}")
    return a.reshape(shape)


def positions(state) -> dict[str, np.ndarray]:
    """Where the balloons of an environment's state are, and the time in hours into the record"""
    b = state.env.balloon if isinstance(state, StationState) else state.balloons
    return {"lat": np.asarray(b.lat), "lon": np.asarray(b.lon), "altitude_km": np.asarray(b.altitude_km), "hours": np.asarray(b.hours)}


class BalloonGymEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 8}

    def __init__(self, task: str = "station_keeping", wind: str | Path | winds.Wind | WindSource | list | tuple = "synthetic",
                 wind_seed: int = 0, wind_every: int = 64, kernel: str = "default", launches: int = 256, seeds=None,
                 reward: Callable[[dict[str, Any]], Any] | None = None, config: Config | str | Path | None = None,
                 action: str | None = None, render_mode: str | None = None, **settings: Any):
        self.source = wind_source(wind, wind_seed, task)
        named = isinstance(wind, (str, Path)) and not self.source.rotates
        implied = {}  # the settings a named wind implies, unless given
        if named:
            implied["starts"] = _cached_wind(str(wind), wind_seed, records.family(task))[1]
        if isinstance(wind, str) and records.months(wind):
            implied["day_of_year"] = records.day_of_year(wind)
        if wind_every < 1:
            raise ValueError("wind_every is at least 1")
        self.wind, self.wind_every, self._episodes = self.source.first(), wind_every, 0

        if config is None:
            self.task = make_task(task, **{**implied, **settings})
        else:
            config = config if isinstance(config, Config) else Config.load(config)
            if config.mission != task:
                raise ValueError(f"the configuration is {config.mission}'s, not {task}'s")
            self.task = config.replace(**settings).build()
        self.task = kernels.fit_task(self.task, self.wind, kernel, keep_sigma="sigma_ms" in settings)
        self.seeds = tuple(int(s) for s in seeds) if seeds is not None else tuple(range(TRAIN_SEED_OFFSET, TRAIN_SEED_OFFSET + launches))
        if not self.seeds:
            raise ValueError("at least one launch seed")
        self.missions = _cached_missions(self.task, str(wind), wind_seed, self.seeds) if named else missions_for(self.task, self.wind, self.seeds)
        self.core = make_env(self.task, self.wind, reward=reward)
        self.station = isinstance(self.core, (StationEnv, StationFleetEnv))
        self.render_mode = render_mode

        if action not in (None, "discrete", "continuous"):
            raise ValueError("action is 'discrete' or 'continuous'")
        if self.station and action == "continuous":
            raise ValueError("station keeping's actions are discrete: 0 up, 1 stay, 2 down")
        self.discrete = self.station or action == "discrete"
        n = self.task.n_balloons
        size = self.core.obs_size(self.wind.truth.altitude_km.shape[0])
        self.observation_space = spaces.Box(-OBS_BOUND, OBS_BOUND, (size,) if n == 1 else (n, size), np.float32)
        if self.discrete:
            self.action_space = spaces.Discrete(3) if n == 1 else spaces.MultiDiscrete([3] * n)
        else:
            self.action_space = spaces.Box(-1.0, 1.0, (n,), np.float32)
        self._state = None
        self._score = 0.0
        self._path: list[dict[str, np.ndarray]] = []

    # --- the loop ---------------------------------------------------------------------------------------------------

    def _obs(self, obs) -> np.ndarray:
        obs = np.clip(np.asarray(obs, np.float32), -OBS_BOUND, OBS_BOUND)
        return obs.reshape(-1) if self.task.n_balloons == 1 else obs

    def _arg(self):
        return self.wind if self.station else self.wind.truth

    def _info(self) -> dict[str, Any]:
        """The score and positions now, the position kept for render()"""
        where = positions(self._state)
        self._path.append(where)
        return {"score": self._score, **({k: float(v.reshape(())) for k, v in where.items()} if self.task.n_balloons == 1 else where)}

    def advance_wind(self) -> None:
        """Move to the source's next wind and draw the launches in it (a fixed source keeps its wind)"""
        if self.source.rotates:
            self.wind = self.source.next()
            self.missions = missions_for(self.task, self.wind, self.seeds)

    def _count_episode(self) -> None:
        if self._episodes and self._episodes % self.wind_every == 0:
            self.advance_wind()
        self._episodes += 1

    def start_launch(self, launch: int):
        """(observation, state) at the start of launch seed `launch`"""
        one = missions_for(self.task, self.wind, [launch])
        if self.station:
            return self.core.reset(self.wind, one, jax.random.key(0))
        return self.core.reset_to(self.wind.truth, jax.tree.map(lambda a: a[0], one), rl.noise_from_key(self.task.belief, keys(launch)[1]))

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """(obs, info). options={"launch": s} flies launch seed s, as balloongym.evaluate flies it; otherwise a launch is
        drawn from the environment's seeds"""
        super().reset(seed=seed)
        self._count_episode()
        key = jax.random.key(int(self.np_random.integers(2**31 - 1)))
        if options and "launch" in options:
            obs, self._state = self.start_launch(int(options["launch"]))
        else:
            obs, self._state = self.core.reset(self._arg(), self.missions, key)
        self._score, self._path = 0.0, []
        info = self._info()
        if self.station:
            info["station"] = np.array([x[0] for x in self._points()])
        return self._obs(obs), info

    def step(self, action):
        if self._state is None:
            raise RuntimeError("call reset() before step()")
        a = jnp.asarray(check_action(action, () if self.station and self.task.n_balloons == 1 else (self.task.n_balloons,), self.discrete))
        obs, self._state, reward, terminated, truncated, info = self.core.step(self._arg(), self._state, self.to_core(a))
        if self.station and terminated:
            info["score"] = self.core.final_score(self.wind, self._state)
        self._score = float(info.pop("score"))
        return self._obs(obs), float(reward), bool(terminated), bool(truncated), {**self._info(), **{k: float(v) for k, v in info.items()}}

    def to_core(self, action: jax.Array) -> jax.Array:
        """A Gymnasium action as the pure environment takes it"""
        if self.station:
            return action.astype(jnp.int32)
        return 1.0 - action.astype(jnp.float32) if self.discrete else action.astype(jnp.float32)  # 0 up, 1 stay, 2 down

    # --- pictures ---------------------------------------------------------------------------------------------------

    def _points(self) -> tuple[np.ndarray, np.ndarray]:
        if self.station:
            e = self._state.env if isinstance(self.core, StationEnv) else self._state
            return np.atleast_1d(np.asarray(e.station_lat)), np.atleast_1d(np.asarray(e.station_lon))
        m = self._state.mission
        if self.task.objective == "escape":
            return np.zeros(0), np.zeros(0)
        return np.asarray(m.targets_lat), np.asarray(m.targets_lon)

    def render(self):
        """The balloons' paths so far on a map and their altitudes, as an (H, W, 3) image"""
        if self.render_mode != "rgb_array" or self._state is None:
            return None
        from balloongym.render import draw

        path = np.stack([np.stack([np.atleast_1d(p[k]) for k in ("lat", "lon", "altitude_km")]) for p in self._path])
        return draw(self.task, self.wind.truth, path, *self._points(), self._score)
