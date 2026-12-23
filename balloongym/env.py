"""The environments as pure JAX functions (reset and step), so episodes can be jitted, vmapped and scanned.

Both are thin shells round the simulator's own code, so a policy trained here is scored by the same simulator
as every controller in the sweeps.

FleetEnv (reach, max_distance, waypoints; one balloon or a fleet). One step is one 3 h move, exactly as
balloongym.sim.rl.episode flies it:

    the balloons move in the true wind by the climbs chosen
    reward = -(the objective's cost for that move) / 1000 km, so the return is -fleet_cost / 1000
    each balloon reads the true wind where it now is
    the belief is updated with those readings, and the next observation is built (rl.observe)

The observation (rl.observe), one row per balloon: altitude, time left, the error size, the vector to the
task's point and its length, a progress flag, the mean offset to the other balloons, the last reading minus
the forecast there, and the belief's mean wind at the balloon at every level.

What "the belief" means. The forecast is the truth minus a smooth random error (a Gaussian process with the
kernel fitted to a day-old forecast's error: 544 km, 1.3 km, 9.1 h). With `learns=True` the belief is that
forecast corrected by every reading the fleet has taken, the GP posterior mean

    belief(x) = forecast(x) + k(x, X) K^-1 (reading(X) - forecast(X))

so the wind near where a balloon has been is close to the truth and the correction fades over the kernel's
lengths. With `learns=False` the readings are set aside and the belief is the forecast.

StationEnv (station keeping, one balloon). One step is 3 min, exactly balloongym.sim.station_env.env_step:
up, stay or down; BLE's reward (1 inside 50 km, decaying outside); BLE's observation, whose wind features
come from the persistence forecast corrected by the latest 48 readings with the *measured* kernel
(decision 57), each level's posterior mean and standard deviation.
"""

from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from balloongym import launches, physics, records
from balloongym.cooperation import add_each, stacked_readings
from balloongym.sim import fleet, rl, station_env
from balloongym.sim.belief import MeasuredKernel, Readings, read
from balloongym.sim.cells import keys
from balloongym.sim.config import TaskConfig
from balloongym.sim.dynamics import State, clip, distance_km, step
from balloongym.sim.fleet import Mission, draw_mission
from balloongym.sim.qrdqn import Missions as StationMissions
from balloongym.sim.qrdqn import missions as station_missions
from balloongym.sim.wind import WindField, wind_at
from balloongym.tasks import Task
from balloongym.wind import Wind

MEASURED_KERNEL = str(Path(__file__).parent / "sim" / "data" / "measured-kernel-2026-11-18.json")
TEST_SEEDS = tuple(range(32))  # the sweeps' seeds: every result so far is on these
TRAIN_SEED_OFFSET = 100_000  # RLConfig.seed_offset and QR-DQN's: training never sees a test launch
REWARD_KM = 1000.0


def launch_config(task: Task, truth: WindField, seed: int) -> TaskConfig:
    """The simulator's task settings for launch `seed`: the task's own, starting at the launch's time (the task's
    explicit launch_hours or launch_utc if it sets one)"""
    explicit = launches.start_hours(task.launch_hours, task.launch_utc, task.record_utc)
    if explicit is not None:
        t0 = launches.check_start(explicit, task.episode_hours, np.asarray(truth.hours), "launch_utc" if task.launch_utc else "launch_hours")
        return dataclasses.replace(task.task, start_hours=t0)
    if task.starts == "zero":
        return task.task
    return dataclasses.replace(task.task, start_hours=records.start_hours(int(seed), task.episode_hours, np.asarray(truth.hours)))


def place_mission(task: Task, truth: WindField, mission: Mission) -> Mission:
    """A drawn station-keeping mission with the task's explicit station and launch put in, each checked against
    the record. A station alone puts the balloons on it (a fleet on the TaskConfig ring about it, at the drawn
    altitude); a launch alone puts the station on balloon 0"""
    if task.station is None and not task.launch:
        return mission
    n, like = task.n_balloons, mission.starts.lat.dtype
    starts = mission.starts
    if task.launch:
        lat, lon = zip(*[launches.place(la, lo, truth, f"launch[{i}]") for i, (la, lo, _) in enumerate(task.launch)])
        alt = [launches.check_altitude(al, truth, f"launch[{i}]") for i, (_, _, al) in enumerate(task.launch)]
        starts = starts._replace(lat=jnp.asarray(lat, like), lon=jnp.asarray(lon, like), altitude_km=jnp.asarray(alt, like))
    if task.station is not None:
        slat, slon = launches.place(*task.station, truth, "station")
        if not task.launch:
            lat, lon = fleet._ring(jnp.asarray(slat, like), jnp.asarray(slon, like), n, task.task.spread_km)
            starts = starts._replace(lat=jnp.asarray(lat, like), lon=jnp.asarray(lon, like) % 360.0)
    else:
        slat, slon = float(starts.lat[0]), float(starts.lon[0])
    for i in range(n):
        launches.place(float(starts.lat[i]), float(starts.lon[i]), truth, f"balloon {i}'s launch")
    point = lambda x: jnp.full(mission.targets_lat.shape, x, mission.targets_lat.dtype)
    return Mission(starts, point(slat), point(slon))


def draw_mission_for(task: Task, truth: WindField, seed: int) -> Mission:
    """Launch `seed`'s mission, drawn as the sweeps draw it from the seed's key, at the launch's start time, with
    the task's explicit station and launch put in (place_mission)"""
    return place_mission(task, truth, draw_mission(launch_config(task, truth, seed), keys(int(seed))[0], truth)[0])


def draw_missions(task: Task, truth: WindField, seeds) -> Mission:
    """The launches (and goals) for these seeds, stacked on a leading axis"""
    drawn = [draw_mission_for(task, truth, s) for s in seeds]
    return jax.tree.map(lambda *xs: jnp.stack(xs), *drawn)


# --- reach, max distance, waypoints ------------------------------------------------------------------------------


class FleetState(NamedTuple):
    balloons: State  # (N,) each
    readings: Readings  # shared; with sharing="own", one buffer per balloon stacked (N, ...)
    flags: rl.Flags
    mission: Mission
    noise: rl.Noise
    sigma: jax.Array
    residual: jax.Array  # (N, 2) the latest reading minus the forecast there
    move: jax.Array
    done: jax.Array
    cost_km: jax.Array  # the objective so far
    physics: Any = None  # balloongym.physics.Physics (N,) with physics="ble"


@dataclass(frozen=True)
class FleetEnv:
    task: Task
    learns: bool = True  # the belief takes the readings
    view: str = "column"  # rl.VIEWS: what of the field the observation shows

    @property
    def spec(self) -> rl.Spec:
        t = self.task
        return rl.Spec(t.objective, t.n_balloons, self.learns, t.n_moves, t.radius_km, t.balloon, t.belief, self.view)

    def obs_size(self, n_levels: int) -> int:
        return rl.obs_size(n_levels, self.view) + (physics.FEATURES if self.ble else 0)

    @property
    def ble(self) -> bool:
        return self.task.physics == "ble"

    def _with_physics(self, obs: jax.Array, s: FleetState) -> jax.Array:
        return jnp.concatenate([obs, physics.features(s.physics, s.balloons, self.task.day_of_year)], axis=1) if self.ble else obs

    @property
    def own(self) -> bool:
        """Each balloon's belief from its own readings only (sharing="own")"""
        return self.task.sharing == "own" and self.task.n_balloons > 1

    def _sense(self, truth: WindField, s: FleetState) -> tuple[jax.Array, FleetState]:
        """Flags, a reading at every balloon, the belief updated, and the observation: the start of a move"""
        spec, b = self.spec, s.balloons
        flags = rl.update_flags(spec, s.mission, b, s.flags)
        reading = jax.vmap(lambda one: read(truth, one))(b)
        forecast = jax.vmap(lambda la, lo, al, h: rl.forecast_at(truth, spec.belief, s.noise, s.sigma, la, lo, al, h))(b.lat, b.lon, b.altitude_km, b.hours)
        residual = reading - forecast
        if not self.learns:
            readings = s.readings
        else:
            readings = add_each(s.readings, b, residual) if self.own else rl._add_all(s.readings, b, residual)
        s = s._replace(flags=flags, readings=readings, residual=residual)
        if self.own:  # balloon i's row of the observation, built from balloon i's readings
            row = lambda r, i: rl.observe(spec, truth, s.noise, s.sigma, s.mission, b, r, flags, residual, s.move)[i]
            return self._with_physics(jax.vmap(row)(readings, jnp.arange(self.task.n_balloons)), s), s
        return self._with_physics(rl.observe(spec, truth, s.noise, s.sigma, s.mission, b, readings, flags, residual, s.move), s), s

    @functools.partial(jax.jit, static_argnums=0)
    def reset(self, truth: WindField, missions: Mission, key: jax.Array) -> tuple[jax.Array, FleetState]:
        """A launch picked from `missions` (draw_missions) and a forecast error drawn from `key`"""
        k_pick, k_noise = jax.random.split(key)
        pool = missions.targets_lat.shape[0]
        mission = jax.tree.map(lambda a: a[jax.random.randint(k_pick, (), 0, pool)], missions)
        return self.reset_to(truth, mission, rl.noise_from_key(self.task.belief, k_noise))

    def reset_to(self, truth: WindField, mission: Mission, noise: rl.Noise) -> tuple[jax.Array, FleetState]:
        """A given launch and forecast error"""
        n, k = self.task.n_balloons, mission.targets_lat.shape[0]
        if self.own:
            readings = stacked_readings(n, self.task.n_moves if self.learns else 1)
        else:
            readings = Readings.empty(self.task.n_moves * n if self.learns else 1)
        starts, ph = physics.start_fleet(mission.starts, self.task.day_of_year) if self.ble else (mission.starts, None)
        s = FleetState(starts, readings, rl.Flags(jnp.zeros(n, bool), jnp.zeros(k, bool)), mission, noise,
                       jnp.asarray(self.task.belief.sigma, jnp.float32), jnp.zeros((n, 2)), jnp.array(0), jnp.array(False), jnp.array(0.0), ph)
        return self._sense(truth, s)

    def climbs(self, action: jax.Array) -> jax.Array:
        """An action in [-1, 1] per balloon, as km climbed this move"""
        return self.task.balloon.climb_cap_km * jnp.clip(jnp.broadcast_to(action, (self.task.n_balloons,)), -1.0, 1.0)

    @functools.partial(jax.jit, static_argnums=0)
    def step(self, truth: WindField, s: FleetState, action: jax.Array):
        """(obs, state, reward, terminated, truncated, info). Steps after the end change nothing."""
        spec, balloon = self.spec, self.task.balloon
        move_one = jax.vmap(lambda one, c: clip(truth, step(truth, one, c, balloon.step_hours, balloon.substeps)))
        if self.ble:
            fly = jax.vmap(lambda one, p, c: physics.climb(truth, one, p, c, balloon.step_hours, self.task.day_of_year))
            moved, ph = fly(s.balloons, s.physics, self.climbs(action))
        else:
            moved, ph = move_one(s.balloons, self.climbs(action)), None
        cost = rl.move_cost(spec, s.mission, moved, s.flags)
        new = s._replace(balloons=moved, move=s.move + 1, cost_km=s.cost_km + cost, physics=ph)
        obs, new = self._sense(truth, new)
        if spec.objective == "reach":
            finished = jnp.all(new.flags.arrived)
        elif spec.objective == "targets":
            finished = jnp.all(new.flags.visited)
        else:
            finished = jnp.array(False)
        truncated = (new.move >= spec.n_moves) & ~finished
        new = new._replace(done=finished | truncated)
        new = jax.tree.map(lambda old, now: jnp.where(s.done, old, now), s, new)
        reward = jnp.where(s.done, 0.0, -cost / REWARD_KM)
        info = {"cost_km": new.cost_km, "score": self.score(new)}
        return obs, new, reward, finished & ~s.done, truncated & ~s.done, info

    def score(self, s: FleetState) -> jax.Array:
        """reach: balloons arrived (fraction); waypoints: points visited (fraction); max distance: mean km from
        launch now. The sweeps' headline is the cost, info["cost_km"]."""
        if self.task.objective == "reach":
            return jnp.mean(s.flags.arrived.astype(jnp.float32))
        if self.task.objective == "targets":
            return jnp.mean(s.flags.visited.astype(jnp.float32))
        return jnp.mean(distance_km(s.balloons.lat, s.balloons.lon, s.mission.starts.lat, s.mission.starts.lon))


# --- station keeping --------------------------------------------------------------------------------------------

READING_EVERY_MINUTES = 18.0  # station_env's defaults at 3 min: a reading every 6 steps,
READINGS_SPAN_HOURS = 14.4  # the latest 48 of them


def station_config(task: Task, wind: Wind, per_balloon: bool = True) -> station_env.EnvConfig:
    """station_env's settings for a task: its defaults at 3 min steps; at another step the same reading interval
    and the same span of readings in hours. A fleet keeps that many readings per balloon in one shared buffer. The
    correction's scale is the task's fixed sigma, never the wind's own error."""
    thin = max(1, round(READING_EVERY_MINUTES / task.step_minutes))
    memory = max(4, round(READINGS_SPAN_HOURS * 60.0 / (thin * task.step_minutes)))
    return station_env.EnvConfig(task.balloon, MeasuredKernel.load(task.kernel or MEASURED_KERNEL), sigma=task.belief.sigma, radius_km=task.radius_km,
                                 n_moves=task.n_moves, thin=thin, memory=memory * (task.n_balloons if per_balloon else 1))


def station_features(n_levels: int) -> list[str]:
    """The names of station keeping's observation entries, in order (station_env.observe; 112 for 18 levels).

    altitude                 the balloon's altitude across the record's band, 0 at the bottom, 1 at the top
    sin_heading, cos_heading the bearing to the station
    distance                 the distance to the station squashed, d / (d + 250 km)
    last_up, _stay, _down    the previous action
    level<k>_sd, _angle, _speed   per level k relative to the balloon's (0 its own, +1 the next above): the
                             belief's sd / sigma, the angle between its wind and the bearing to the station / pi
                             (0 blows straight toward it), and its speed s / (s + 30 m/s). Beyond the band: 0, 1, 1
    """
    ambient = ["altitude", "sin_heading", "cos_heading", "distance", "last_up", "last_stay", "last_down"]
    return ambient + [f"level{k:+d}_{x}" for k in range(1 - n_levels, n_levels) for x in ("sd", "angle", "speed")]


class StationState(NamedTuple):
    env: station_env.EnvState
    inside: jax.Array  # steps ended within the radius
    done: jax.Array
    physics: Any = None  # balloongym.physics.Physics with physics="ble"


def _after_move(config: station_env.EnvConfig, truth: WindField, forecast: WindField, s: station_env.EnvState, b: State,
                action: jax.Array) -> station_env.EnvState:
    """station_env.env_step from the balloon's new position on: the reading into the buffer, the step counted. The
    same lines as the simulator's, for a balloon moved by balloongym.physics"""
    reading = wind_at(truth, b.lat, b.lon, b.altitude_km, b.hours) - wind_at(forecast, b.lat, b.lon, b.altitude_km, b.hours)
    take = (s.move % config.thin) == 0
    i = jnp.where(take, s.count % config.memory, 0)
    put = lambda buffer, value: jnp.where(take, buffer.at[i].set(value), buffer)
    return station_env.EnvState(b, s.station_lat, s.station_lon, s.move + 1, action, put(s.lat, b.lat), put(s.lon, b.lon),
                                put(s.altitude_km, b.altitude_km), put(s.hours, b.hours), put(s.residual, reading), s.count + take)


@dataclass(frozen=True, eq=False)  # the kernel holds arrays: hashed by identity, so jit keys on the instance
class StationEnv:
    task: Task
    config: station_env.EnvConfig

    @staticmethod
    def build(task: Task, wind: Wind) -> StationEnv:
        return StationEnv(task, station_config(task, wind))

    def obs_size(self, n_levels: int) -> int:
        return station_env.obs_size(n_levels) + (physics.FEATURES if self.ble else 0)

    @property
    def ble(self) -> bool:
        return self.task.physics == "ble"

    def _observe(self, forecast: WindField, e: station_env.EnvState, ph) -> jax.Array:
        obs = station_env.observe(self.config, forecast, e)
        return jnp.concatenate([obs, physics.features(ph, e.balloon, self.task.day_of_year)]) if self.ble else obs

    @functools.partial(jax.jit, static_argnums=0)
    def reset(self, wind: Wind, missions: StationMissions, key: jax.Array) -> tuple[jax.Array, StationState]:
        i = jax.random.randint(key, (), 0, missions.station_lat.shape[0])
        start = State(*(f[i] for f in missions.start))
        ph = None
        if self.ble:
            ph = physics.start(start.altitude_km, start.lat, start.lon, start.hours, self.task.day_of_year)
            start = start._replace(altitude_km=physics.height_at_pressure(ph.pressure) / 1000.0)
        s = station_env.reset(self.config, start, missions.station_lat[i], missions.station_lon[i])
        return self._observe(wind.earlier, s, ph), StationState(s, jnp.array(0), jnp.array(False), ph)

    @functools.partial(jax.jit, static_argnums=0)
    def step(self, wind: Wind, s: StationState, action: jax.Array):
        """action: 0 up, 1 stay, 2 down (station_env.UP, STAY, DOWN). With physics="ble" an action is BLE's (UP vents,
        DOWN pumps, held for the step) and the episode ends early, terminated, if the balloon fails, as BLE's does"""
        action = jnp.asarray(action).reshape(())
        failed = jnp.array(False)
        if self.ble:
            b, ph = physics.act(wind.truth, s.env.balloon, s.physics, action, self.task.balloon.step_hours, self.task.day_of_year)
            e = _after_move(self.config, wind.truth, wind.earlier, s.env, b, action)
            obs, reward = self._observe(wind.earlier, e, ph), station_env.reward(self.config, e)
            failed = ph.status != physics.OK
            end = (e.move >= self.config.n_moves) | failed
        else:
            e, obs, reward, end = station_env.env_step(self.config, wind.truth, wind.earlier, s.env, action)
            ph = None
        inside = distance_km(e.balloon.lat, e.balloon.lon, e.station_lat, e.station_lon) <= self.config.radius_km
        new = StationState(e, s.inside + inside, end, ph)
        new = jax.tree.map(lambda old, now: jnp.where(s.done, old, now), s, new)
        info = {"score": new.inside / jnp.maximum(new.env.move, 1)}
        return obs, new, jnp.where(s.done, 0.0, reward), failed & ~s.done, end & ~failed & ~s.done, info


# --- station keeping with a fleet -------------------------------------------------------------------------------


class StationFleetState(NamedTuple):
    balloons: State  # (N,) each
    station_lat: jax.Array
    station_lon: jax.Array
    move: jax.Array
    last: jax.Array  # (N,) each balloon's last command
    lat: jax.Array  # (M,) the fleet's shared reading buffer, oldest overwritten first; (N, M) with sharing="own"
    lon: jax.Array
    altitude_km: jax.Array
    hours: jax.Array
    residual: jax.Array  # (M, 2)
    count: jax.Array  # readings taken so far, all balloons; (N,) each balloon's own with sharing="own"
    covered: jax.Array  # steps ended with some balloon within the radius
    done: jax.Array
    physics: Any = None  # balloongym.physics.Physics (N,) with physics="ble"


@dataclass(frozen=True, eq=False)
class StationFleetEnv:
    """Station keeping with N balloons covering one station, at the task's step.

    The station counts as held while any balloon is within the radius: the simulator's fleet station objective
    (fleet.fleet_cost, FleetFlight.covered_fraction), so the score is the same number fleet.fly gives a
    controller. Each balloon acts (up, stay, down) and moves as station_env moves one. Every balloon's readings
    go into one buffer that holds station_env's span of readings for each of them, so each balloon's belief is
    the forecast corrected by the whole fleet's readings (the measured kernel). The reward, shared, is BLE's
    reward for the balloon nearest the station.

    Observation, one row per balloon: station_env.observe for that balloon (BLE's features, its belief column),
    then the nearest other balloon's distance to the station squashed as BLE squashes distance, d / (d + 250 km),
    and whether some other balloon is already within the radius.

    With task.sharing == "own" each balloon keeps its own buffer of station_env's span and its belief is
    corrected by its own readings only (positions are still shared: the last two features).
    """

    task: Task
    config: station_env.EnvConfig

    @staticmethod
    def build(task: Task, wind: Wind) -> StationFleetEnv:
        return StationFleetEnv(task, station_config(task, wind, per_balloon=task.sharing != "own"))

    @property
    def own(self) -> bool:
        return self.task.sharing == "own"

    def obs_size(self, n_levels: int) -> int:
        return station_env.obs_size(n_levels) + 2 + (physics.FEATURES if self.task.physics == "ble" else 0)

    def _view(self, s: StationFleetState, i: jax.Array) -> station_env.EnvState:
        one = State(*(f[i] for f in s.balloons))
        if self.own:
            return station_env.EnvState(one, s.station_lat, s.station_lon, s.move, s.last[i], s.lat[i], s.lon[i], s.altitude_km[i],
                                        s.hours[i], s.residual[i], s.count[i])
        return station_env.EnvState(one, s.station_lat, s.station_lon, s.move, s.last[i], s.lat, s.lon, s.altitude_km, s.hours,
                                    s.residual, s.count)

    def _distances(self, s: StationFleetState) -> jax.Array:
        return distance_km(s.balloons.lat, s.balloons.lon, s.station_lat, s.station_lon)

    def _observe(self, forecast: WindField, s: StationFleetState) -> jax.Array:
        n = self.task.n_balloons
        own = jax.vmap(lambda i: station_env.observe(self.config, forecast, self._view(s, i)))(jnp.arange(n))
        d = self._distances(s)
        others = jnp.min(jnp.where(jnp.eye(n, dtype=bool), jnp.inf, d[None, :]), axis=1)  # (N,) the nearest other balloon's
        others = jnp.where(jnp.isfinite(others), others, 1e6)  # a fleet of one has no other balloon
        extra = jnp.stack([others / (others + 250.0), (others <= self.config.radius_km).astype(jnp.float32)], axis=1)
        if self.task.physics == "ble":
            extra = jnp.concatenate([extra, physics.features(s.physics, s.balloons, self.task.day_of_year)], axis=1)
        return jnp.concatenate([own, extra], axis=1).astype(jnp.float32)

    def reset_to(self, wind: Wind, mission: Mission) -> tuple[jax.Array, StationFleetState]:
        n, m = self.task.n_balloons, self.config.memory
        lead = (n, m) if self.own else (m,)
        z = jnp.zeros(lead)
        starts, ph = physics.start_fleet(mission.starts, self.task.day_of_year) if self.task.physics == "ble" else (mission.starts, None)
        s = StationFleetState(starts, mission.targets_lat[0], mission.targets_lon[0], jnp.array(0), jnp.full(n, station_env.STAY),
                              z, z, z, z, jnp.zeros((*lead, 2)), jnp.zeros(n, jnp.int32) if self.own else jnp.array(0), jnp.array(0),
                              jnp.array(False), ph)
        return self._observe(wind.earlier, s), s

    @functools.partial(jax.jit, static_argnums=0)
    def reset(self, wind: Wind, missions: Mission, key: jax.Array) -> tuple[jax.Array, StationFleetState]:
        pool = missions.targets_lat.shape[0]
        mission = jax.tree.map(lambda a: a[jax.random.randint(key, (), 0, pool)], missions)
        return self.reset_to(wind, mission)

    @functools.partial(jax.jit, static_argnums=0)
    def step(self, wind: Wind, s: StationFleetState, action: jax.Array):
        """action (N,): 0 up, 1 stay, 2 down per balloon"""
        c, n, truth, forecast = self.config, self.task.n_balloons, wind.truth, wind.earlier
        action = jnp.broadcast_to(jnp.asarray(action, jnp.int32), (n,))
        cap = c.balloon.climb_cap_km
        climb = jnp.where(action == station_env.UP, cap, jnp.where(action == station_env.DOWN, -cap, 0.0))
        if self.task.physics == "ble":
            fly = jax.vmap(lambda one, p, a: physics.act(truth, one, p, a, c.balloon.step_hours, self.task.day_of_year))
            b, ph = fly(s.balloons, s.physics, action)
        else:
            b, ph = jax.vmap(lambda one, k: clip(truth, step(truth, one, k, c.balloon.step_hours, c.balloon.substeps)))(s.balloons, climb), None
        at = lambda field: jax.vmap(lambda la, lo, al, h: wind_at(field, la, lo, al, h))(b.lat, b.lon, b.altitude_km, b.hours)
        reading = at(truth) - at(forecast)  # (N, 2)
        take = (s.move % c.thin) == 0
        if self.own:  # balloon i's reading into row i
            slots = s.count % c.memory
            put = lambda buffer, value: jnp.where(take, buffer.at[jnp.arange(n), slots].set(value), buffer)
        else:
            slots = (s.count + jnp.arange(n)) % c.memory
            put = lambda buffer, value: jnp.where(take, buffer.at[slots].set(value), buffer)
        new = StationFleetState(b, s.station_lat, s.station_lon, s.move + 1, action, put(s.lat, b.lat), put(s.lon, b.lon),
                                put(s.altitude_km, b.altitude_km), put(s.hours, b.hours), put(s.residual, reading),
                                s.count + (take if self.own else n * take), s.covered, s.done, ph)
        d = jnp.min(self._distances(new))
        inside = d <= c.radius_km
        reward = jnp.where(inside, 1.0, 0.4 * jnp.exp2(-(d - c.radius_km) / 100.0))
        end = new.move >= c.n_moves
        new = new._replace(covered=s.covered + inside, done=end)
        obs = self._observe(forecast, new)
        new = jax.tree.map(lambda old, now: jnp.where(s.done, old, now), s, new)
        info = {"score": self.score(new)}
        return obs, new, jnp.where(s.done, 0.0, reward), jnp.array(False), end & ~s.done, info

    def score(self, s: StationFleetState) -> jax.Array:
        """The fraction of steps so far that ended with some balloon within the radius (TWR50 for a fleet)"""
        return s.covered / jnp.maximum(s.move, 1)


def missions_for(task: Task, wind: Wind, seeds):
    """The launches for these seeds in the form the task's environment takes, each at its own start time"""
    if task.name == "station_keeping" and task.n_balloons == 1:
        if task.placed:  # draw_mission_for's launch, in station_missions' form
            drawn = [draw_mission_for(task, wind.truth, s) for s in seeds]
            return StationMissions(State(*(jnp.stack([getattr(m.starts, f)[0] for m in drawn]) for f in State._fields)),
                                   jnp.stack([m.targets_lat[0] for m in drawn]), jnp.stack([m.targets_lon[0] for m in drawn]))
        if task.starts == "zero":
            return station_missions(task.task, wind.truth, seeds)
        drawn = [station_missions(launch_config(task, wind.truth, s), wind.truth, [s]) for s in seeds]
        return jax.tree.map(lambda *xs: jnp.concatenate(xs), *drawn)
    return draw_missions(task, wind.truth, seeds)


def make_env(task: Task, wind: Wind, learns: bool = True, view: str = "column"):
    """The task's pure-JAX environment: StationEnv, StationFleetEnv or FleetEnv"""
    if task.name == "station_keeping":
        return StationEnv.build(task, wind) if task.n_balloons == 1 else StationFleetEnv.build(task, wind)
    return FleetEnv(task, learns, view)
