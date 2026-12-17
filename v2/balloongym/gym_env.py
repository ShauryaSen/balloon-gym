"""The Gymnasium interface.

    import gymnasium as gym
    import balloongym  # registers the environments

    env = gym.make("BalloonGym/Reach-v0")
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

Keyword arguments to gym.make:

    wind         "synthetic" (default, no download); "gp", "gp_ble" or "simplex" (a random wind, the simplest
                 baseline: balloongym.wind.random_field, seeded by wind_seed); a split, "train", "test" or "season" (the task's record for that
                 month, balloongym.records) or "sweep" (the sweeps' July 2021 records, every launch at hour 0); a
                 path to an ERA5 .npz record; a balloongym.wind.Wind; a list of splits or paths (a pool, flown in
                 turn); or a balloongym.sources.WindSource, e.g. a Generator around a generative model
    wind_every   with a pool or a generator: episodes flown in one wind before moving to the next (default 64)
    kernel       the belief's kernel: "default" (fitted to ERA5) or "fit" (fitted to this wind's own day-old
                 error, balloongym.kernels; on the fleet tasks this sets the error's size too unless sigma_ms is given)
    wind_seed    which synthetic field
    n_balloons   a fleet with one reward; on station keeping the station is held while any balloon is within 50 km
    physics      the balloon: "kinematic" (default: climbs as asked, up to a cap) or "ble" (BLE's superpressure balloon:
                 vent to rise, pump to sink, solar battery, safety layers; balloongym.physics). With "ble" the
                 observation gains battery charge, superpressure and day, and a failed balloon ends a station episode
    day_of_year  with physics="ble": the day of the year at the wind's hour 0, for the sun (default: a split's own,
                 else 181, the end of June)
    sharing      a fleet's belief: "shared" (default, the cooperative belief: every balloon's readings correct every
                 balloon's belief) or "own" (each balloon's readings correct its own belief only)
    step_minutes the time between actions (default: 3 for station keeping, 180 for the others; 60 works for all)
    sigma_ms     the forecast error's size on the fleet tasks, m/s per component (default 3.2: a day-old forecast)
    learns       whether the belief takes the balloons' readings (default True)
    view         what of the field a fleet task's observation shows: "column", "patch" or "ahead"
    action       fleet tasks: "continuous" (default; a climb in [-1, 1] of the cap per move) or "discrete"
                 (0 up, 1 stay, 2 down, as station keeping)
    launches     how many training launches reset() draws from (default 256)
    test         reset() draws from the 32 July test launches instead (the earlier pipeline's); reset(options={"launch": s})
                 flies any one launch, e.g. the benchmark's test launches (balloongym.splits)
    starts       "spread" (default: each launch at its own time in the record) or "zero" (all at hour 0, as the sweeps)
    task_kwargs  overrides of the task's settings, e.g. {"distance_km": 1000, "n_moves": 30}

One balloon gets a flat observation; a fleet gets (n_balloons, obs_size), one row per balloon.
info: "score" (the task's score so far) and, on the fleet tasks, "cost_km" (the summed objective so far).

Each step is one compiled JAX call. For thousands of episodes at once, use balloongym.env directly.
"""

from __future__ import annotations

import functools
from typing import Any

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces

from balloongym import kernels, records
from balloongym import wind as winds
from balloongym.env import TEST_SEEDS, TRAIN_SEED_OFFSET, StationEnv, StationFleetEnv, make_env, missions_for
from balloongym.sim import rl
from balloongym.sim.cells import keys
from balloongym.sources import Fixed, Pool, WindSource
from balloongym.tasks import make_task

OBS_BOUND = 50.0  # every feature is scaled to about [-1, 1]; offsets per 1,000 km can reach a few, never this


@functools.lru_cache(maxsize=4)
def _cached_wind(wind: str, seed: int, family: str) -> tuple[winds.Wind, str]:
    """(the wind, the starts it is flown with) for "synthetic", a split or a path"""
    if wind == "synthetic":
        return winds.synthetic(seed), "spread"
    if wind in winds.RANDOM:
        return winds.random_field(wind, seed), "spread"
    loaded, _, starts = records.open_wind("station_keeping" if family == "station" else "reach", wind)
    return loaded, starts


@functools.lru_cache(maxsize=16)
def _cached_missions(task, wind_name: str, wind_seed: int, seeds: tuple[int, ...]):
    return missions_for(task, _cached_wind(wind_name, wind_seed, records.family(task.name))[0], seeds)


class BalloonGymEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 8}

    def __init__(
        self,
        task: str = "reach",
        wind: str | winds.Wind | WindSource | list | tuple = "synthetic",
        wind_seed: int = 0,
        n_balloons: int = 1,
        sigma_ms: float | None = None,
        learns: bool = True,
        view: str = "column",
        action: str = "continuous",
        launches: int = 256,
        test: bool = False,
        starts: str | None = None,
        step_minutes: float | None = None,
        kernel: str = "default",
        sharing: str = "shared",
        physics: str = "kinematic",
        day_of_year: float | None = None,
        wind_every: int = 64,
        task_kwargs: dict[str, Any] | None = None,
        render_mode: str | None = None,
    ):
        default_starts, named = "spread", isinstance(wind, str)
        span = records.months(wind) if named else None
        if span and len(span) > 1:  # a range or list of months: a pool of their records, flown in turn
            self.source, named = Pool([str(p) for p in records.need(task, wind)]), False
        elif named:
            self.source = Fixed(*_cached_wind(wind, wind_seed, records.family(task))[:1], label=wind)
            default_starts = _cached_wind(wind, wind_seed, records.family(task))[1]
        elif isinstance(wind, winds.Wind):
            self.source = Fixed(wind)
        elif isinstance(wind, WindSource):
            self.source = wind
        elif isinstance(wind, (list, tuple)):
            self.source = Pool([str(records.need(task, w)[0]) if records.months(w) else w for w in wind])
        else:
            raise TypeError(f"wind is a name, a path, a Wind, a list of them or a WindSource, not {type(wind).__name__}")
        if wind_every < 1:
            raise ValueError("wind_every is at least 1")
        self.wind, self.wind_every, self._episodes = self.source.first(), wind_every, 0
        self.task = make_task(task, n_balloons=n_balloons, sigma_ms=sigma_ms, starts=starts or default_starts,
                              step_minutes=step_minutes, sharing=sharing,
                              physics=physics,
                              day_of_year=day_of_year or (records.day_of_year(wind) if isinstance(wind, str) else None) or 181.0,
                              **(task_kwargs or {}))
        self.task = kernels.fit_task(self.task, self.wind, kernel, keep_sigma=sigma_ms is not None)
        self.seeds = TEST_SEEDS if test else tuple(range(TRAIN_SEED_OFFSET, TRAIN_SEED_OFFSET + launches))
        if named:
            self.missions = _cached_missions(self.task, wind, wind_seed, self.seeds)
        else:
            self.missions = missions_for(self.task, self.wind, self.seeds)
        self.core = make_env(self.task, self.wind, learns, view)
        self.station = isinstance(self.core, (StationEnv, StationFleetEnv))
        self.render_mode = render_mode
        if action not in ("continuous", "discrete"):
            raise ValueError("action is 'continuous' or 'discrete'")
        self.discrete = self.station or action == "discrete"

        n = self.task.n_balloons
        size = self.core.obs_size(self.wind.truth.altitude_km.shape[0])
        self.observation_space = spaces.Box(-OBS_BOUND, OBS_BOUND, (size,) if n == 1 else (n, size), np.float32)
        if self.discrete:
            self.action_space = spaces.Discrete(3) if n == 1 else spaces.MultiDiscrete([3] * n)
        else:
            self.action_space = spaces.Box(-1.0, 1.0, (n,), np.float32)
        self._state = None
        self._path: list[np.ndarray] = []

    # --- the loop ---------------------------------------------------------------------------------------------------

    def _obs(self, obs) -> np.ndarray:
        obs = np.clip(np.asarray(obs, np.float32), -OBS_BOUND, OBS_BOUND)
        return obs.reshape(-1) if self.task.n_balloons == 1 else obs

    def _arg(self):
        return self.wind if self.station else self.wind.truth

    def advance_wind(self) -> None:
        """Move to the source's next wind and draw the launches in it (a fixed source keeps its wind)"""
        if self.source.rotates:
            self.wind = self.source.next()
            self.missions = missions_for(self.task, self.wind, self.seeds)

    def _count_episode(self) -> None:
        if self._episodes and self._episodes % self.wind_every == 0:
            self.advance_wind()
        self._episodes += 1

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """(obs, info). options={"launch": s} flies launch seed s, as balloongym.evaluate flies it (a test launch: s in
        balloongym.splits); otherwise a launch drawn from the training launches"""
        super().reset(seed=seed)
        self._count_episode()
        key = jax.random.key(int(self.np_random.integers(2**31 - 1)))
        if options and "launch" in options:
            launch = int(options["launch"])
            one = missions_for(self.task, self.wind, [launch])
            if self.station:
                obs, self._state = self.core.reset(self._arg(), one, key)
            else:
                noise = rl.noise_from_key(self.task.belief, keys(launch)[1])
                obs, self._state = self.core.reset_to(self.wind.truth, jax.tree.map(lambda a: a[0], one), noise)
        else:
            obs, self._state = self.core.reset(self._arg(), self.missions, key)
        self._path = [self._position()]
        return self._obs(obs), {"score": 0.0}

    def _to_core(self, action) -> jax.Array:
        a = jnp.asarray(np.asarray(action))
        if self.station:
            return a.astype(jnp.int32).reshape(()) if self.task.n_balloons == 1 else a.astype(jnp.int32).reshape(-1)
        if self.discrete:  # 0 up, 1 stay, 2 down -> +1, 0, -1 of the cap
            return 1.0 - a.astype(jnp.float32)
        return a.astype(jnp.float32)

    def step(self, action):
        if self._state is None:
            raise RuntimeError("call reset() before step()")
        obs, self._state, reward, terminated, truncated, info = self.core.step(self._arg(), self._state, self._to_core(action))
        self._path.append(self._position())
        return self._obs(obs), float(reward), bool(terminated), bool(truncated), {k: float(v) for k, v in info.items()}

    # --- pictures ---------------------------------------------------------------------------------------------------

    def _position(self) -> np.ndarray:
        b = self._state.env.balloon if isinstance(self.core, StationEnv) else self._state.balloons
        return np.stack([np.atleast_1d(np.asarray(x)) for x in (b.lat, b.lon, b.altitude_km)])  # (3, N)

    def _points(self) -> tuple[np.ndarray, np.ndarray]:
        if self.station:
            e = self._state.env if isinstance(self.core, StationEnv) else self._state
            return np.atleast_1d(np.asarray(e.station_lat)), np.atleast_1d(np.asarray(e.station_lon))
        m = self._state.mission
        if self.task.objective == "escape":
            return np.zeros(0), np.zeros(0)
        return np.asarray(m.targets_lat), np.asarray(m.targets_lon)

    def render(self):
        if self.render_mode != "rgb_array" or self._state is None:
            return None
        from balloongym.render import draw

        lat, lon = self._points()
        if isinstance(self.core, StationEnv):
            score = float(self._state.inside / max(int(self._state.env.move), 1))
        else:
            score = float(self.core.score(self._state))
        return draw(self.task, self.wind.truth, np.stack(self._path), lat, lon, score)
