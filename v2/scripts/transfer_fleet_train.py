"""Train one fleet policy for area coverage or targeted observation on one wind source, pick its checkpoint on 2021
ERA5, and leave 2022 to scripts/transfer_fleet_eval.py. v2/FLEET_TRANSFER.md describes the experiment.

    python scripts/transfer_fleet_train.py --task area --source limited --seed 1 --out runs/area-limited-s1 \
        --train records/era5_train/*.npz --valid records/era5_val/*.npz

This mirrors scripts/transfer_train.py for the fleet tasks. It uses the same record checks (describe), launch-seed
panels (panel), manifest and record cycle. Each window rebuilds the 24 h persistence forecast, and the correction
scale stays fixed at 3.2 m/s. Two things change. The mission is scripts/mission_pilot.py's, with its defaults
(v2/MISSIONS.md). The learner is PPO with one policy shared by the fleet, using balloongym.sim.rl's network,
advantages and loss.

The environment, in JAX:
    launch     mission_pilot.draw(seed): region centre, ring of N balloons, sites and windows, start hour
               (records.start_hours, as station keeping). Drift and steer fly these same launches.
    decision   every decide_minutes (60), each balloon picks a climb rate cap * tanh(u), cap = 1.1 km per 3 h.
               It holds that rate for the block. The balloons fly the block in 3 min Euler steps of the true wind
               (the simulator's step and clip, the pilot's flight).
    reward     the block's exact increment of the headline score. Area coverage adds the block's covered
               cell-samples / (all samples x cells). Targeted observation adds the newly observed slots / all slots.
               The return of an episode equals the headline.
    sensing    after each block, every balloon reads truth minus forecast where it is. The fleet shares one ring
               buffer of the latest `memory` readings.
    belief     the persistence forecast corrected by the fleet's readings under the measured kernel at sigma 3.2
               m/s (station_env._column, as station keeping's QR-DQN sees it). Each balloon gets the posterior
               mean and sd at every level of its column.
    observation, one row per balloon: altitude, time left, the vector to the region's centre and its length,
               the vectors to the other balloons, the belief column (mean / 20 m/s, sd / sigma), the latest
               reading's residual / 10 m/s, then per task:
                 area     the region's share covered now by the fleet, and by this balloon alone
                 targets  per site: the vector to it and its length, whether an unseen window is open, the time
                          to the next unseen opening / period, the time to the open window's close / open_hours
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import mission_scores as scores
from balloongym import wind as winds
from balloongym.env import MEASURED_KERNEL, TRAIN_SEED_OFFSET
from balloongym.sim import rl, station_env
from balloongym.sim.belief import MeasuredKernel
from balloongym.sim.config import BalloonConfig, RLConfig
from balloongym.sim.dynamics import State, clip, step
from balloongym.sim.wind import WindField, wind_at
from balloongym.train import VALIDATION_SEED_OFFSET
from scripts import mission_pilot as pilot
from scripts.transfer_train import panel

TASKS = pilot.TASKS  # ("area", "targets")
HEADLINE = pilot.HEADLINE  # {"area": "coverage", "targets": "visit_fraction"}
METRICS = {"area": ("coverage", "ever_covered", "overlap"), "targets": ("visit_fraction", "visits", "sites_seen")}
SIGMA_MS = 3.2
MEMORY = 48  # shared readings: 12 h of hourly readings from four balloons
ACTIONS = ("rate", "target")
FEATURES = ("base", "drift")
DRIFT_HOURS = (6.0, 12.0)  # "drift" features: forecast positions this far ahead, in half-hour Euler steps
FLEET_RL = RLConfig(envs=64)  # PPO's usual settings (balloongym.sim.rl), untuned; envs = fleet episodes per iteration


@functools.lru_cache(maxsize=1)
def measured_kernel() -> MeasuredKernel:
    return MeasuredKernel.load(MEASURED_KERNEL)


@dataclass(frozen=True)
class Mission:
    """A fleet task, its mission (the pilot's settings) and the belief's fixed settings"""

    task: str
    cfg: pilot.PilotConfig = dataclasses.field(default_factory=pilot.PilotConfig)
    sigma_ms: float = SIGMA_MS
    memory: int = MEMORY
    action: str = "rate"  # "rate": climb rate cap * tanh(u); "target": a target altitude across the band, approached at cap
    features: str = "base"  # "drift" adds, per level, where the forecast carries the balloon in 6 h and 12 h at that level

    def check(self) -> Mission:
        if self.task not in TASKS:
            raise ValueError(f"task is one of {TASKS}, not {self.task!r}")
        self.cfg.check()
        if self.cfg.physics != "kinematic" or self.cfg.planner_wind != "forecast":
            raise ValueError("the fleet transfer flies the kinematic balloon and plans on the forecast")
        if not (np.isfinite(self.sigma_ms) and self.sigma_ms > 0):
            raise ValueError("sigma_ms must be positive and finite")
        if self.action not in ACTIONS or self.features not in FEATURES:
            raise ValueError(f"action is one of {ACTIONS}, features one of {FEATURES}")
        if self.memory < self.cfg.n_balloons:
            raise ValueError("the reading buffer must hold at least one reading per balloon")
        return self

    @property
    def per_block(self) -> int:
        return round(self.cfg.decide_minutes / self.cfg.step_minutes)

    @property
    def n_decisions(self) -> int:
        return round(self.cfg.episode_hours * 60.0 / self.cfg.decide_minutes)

    @property
    def samples(self) -> int:
        return self.per_block * self.n_decisions

    @property
    def step_hours(self) -> float:
        return self.cfg.step_minutes / 60.0

    @property
    def decide_hours(self) -> float:
        return self.cfg.decide_minutes / 60.0

    @property
    def rate_cap(self) -> float:
        """The fastest climb or sink, km per hour"""
        return self.cfg.climb_km_per_3h / 3.0

    @property
    def footprint_km(self) -> float:
        return self.cfg.area_footprint_km if self.task == "area" else self.cfg.target_footprint_km


# --- launches ---------------------------------------------------------------------------------------------------


class Launches(NamedTuple):
    """mission_pilot.draw's launches, stacked on a leading (P,) axis, with area coverage's cells"""

    lat0: jax.Array  # (P,)
    lon0: jax.Array
    start: State  # (P, N) each
    site_lat: jax.Array  # (P, S)
    site_lon: jax.Array
    windows: jax.Array  # (P, S, W, 2) hours after launch
    cell_lat: jax.Array  # (P, C)
    cell_lon: jax.Array


def draw_launches(mission: Mission, wind: winds.Wind, seeds) -> tuple[Launches, list]:
    """(stacked launches, mission_pilot.Launch per seed). Every task and controller flies these same launches"""
    cfg = mission.cfg
    drawn, rows = [], []
    for seed in seeds:
        launch = pilot.draw(int(seed), cfg, wind)
        cell_lat, cell_lon = scores.region_cells(launch.lat0, launch.lon0, cfg.region_radius_km, cfg.cell_km)
        drawn.append(launch)
        rows.append(Launches(launch.lat0, launch.lon0, launch.start, launch.site_lat, launch.site_lon, launch.windows, cell_lat, cell_lon))
    stacked = jax.tree.map(lambda *xs: jnp.stack([jnp.asarray(x, jnp.float32) for x in xs]), *rows)
    return stacked, drawn


def take(launches: Launches, index) -> Launches:
    return jax.tree.map(lambda a: a[index], launches)


# --- the environment --------------------------------------------------------------------------------------------


class FleetState(NamedTuple):
    balloons: State  # (N,) each
    lat: jax.Array  # (M,) the fleet's shared reading buffer, oldest overwritten first
    lon: jax.Array
    altitude_km: jax.Array
    hours: jax.Array
    residual: jax.Array  # (M, 2) reading minus forecast
    count: jax.Array  # readings taken so far
    last: jax.Array  # (N, 2) each balloon's latest reading minus forecast
    move: jax.Array  # decisions made
    covered: jax.Array  # area: cell-samples under some footprint so far
    overlap: jax.Array  # area: cell-samples under two or more
    ever: jax.Array  # area: (C,) cells covered at some sample
    seen: jax.Array  # targets: (S, W) slots observed


def _unit(lat, lon) -> jax.Array:
    phi, lam = jnp.radians(lat), jnp.radians(lon)
    return jnp.stack([jnp.cos(phi) * jnp.cos(lam), jnp.cos(phi) * jnp.sin(lam), jnp.sin(phi)], axis=-1)


def within(lat, lon, point_lat, point_lon, radius_km: float) -> jax.Array:
    """mission_scores.within in float32 JAX, by chord length (exact to metres at these distances): shape lat.shape + (P,)"""
    a = _unit(lat, lon)[..., None, :]
    b = _unit(point_lat, point_lon)
    chord = 2.0 * np.sin(radius_km / scores.EARTH_RADIUS_KM / 2.0)
    return jnp.sum((a - b) ** 2, axis=-1) <= chord**2


class Env(NamedTuple):
    """The environment's pure functions for one mission; build with make_env"""

    reset: object  # (truth, forecast, launch) -> (obs, state)
    advance: object  # (truth, forecast, launch, state, rate (N,)) -> (obs, state, reward, (lat, lon) (per_block, N))
    metrics: object  # (launch, state) -> {metric: value}
    obs_size: object  # (levels) -> int


@functools.cache
def make_env(mission: Mission) -> Env:
    m = mission.check()
    cfg, n = m.cfg, m.cfg.n_balloons
    belief = station_env.EnvConfig(BalloonConfig(), measured_kernel(), sigma=m.sigma_ms, memory=m.memory)
    region = cfg.region_radius_km

    def sense(truth: WindField, forecast: WindField, s: FleetState) -> FleetState:
        b = s.balloons
        at = lambda f: jax.vmap(lambda la, lo, al, h: wind_at(f, la, lo, al, h))(b.lat, b.lon, b.altitude_km, b.hours)
        residual = at(truth) - at(forecast)
        slots = (s.count + jnp.arange(n)) % m.memory
        put = lambda buffer, value: buffer.at[slots].set(value)
        return s._replace(lat=put(s.lat, b.lat), lon=put(s.lon, b.lon), altitude_km=put(s.altitude_km, b.altitude_km),
                          hours=put(s.hours, b.hours), residual=put(s.residual, residual), count=s.count + n, last=residual)

    def drift(forecast: WindField, b: State) -> jax.Array:
        """(N, L, len(DRIFT_HOURS), 2) km (east, north) from each balloon to where the forecast wind carries it if it
        holds each level (the simulator's step and clip): the forecast's wind toward any goal, without a planner"""
        half, steps = 0.5, round(max(DRIFT_HOURS) / 0.5)
        pick = jnp.array([round(h / half) - 1 for h in DRIFT_HOURS])

        def one(lat, lon, hours, level):
            def move(x, _):
                x = clip(forecast, step(forecast, x, jnp.float32(0.0), half))
                return x, (x.lat, x.lon)

            _, (la, lo) = jax.lax.scan(move, State(lat, lon, level, hours), None, length=steps)
            return rl._offset(lat, lon, la[pick], lo[pick])

        per_level = lambda la, lo, h: jax.vmap(lambda level: one(la, lo, h, level))(forecast.altitude_km)
        return jax.vmap(per_level)(b.lat, b.lon, b.hours)

    def observe(forecast: WindField, launch: Launches, s: FleetState) -> jax.Array:
        b, levels = s.balloons, forecast.altitude_km

        def column(i):
            one = State(*(f[i] for f in b))
            e = station_env.EnvState(one, jnp.float32(0), jnp.float32(0), s.move, jnp.array(station_env.STAY), s.lat, s.lon,
                                     s.altitude_km, s.hours, s.residual, s.count)
            return station_env._column(belief, forecast, e)

        mean, sd = jax.vmap(column)(jnp.arange(n))  # (N, L, 2), (N, L)
        altitude = (2.0 * b.altitude_km - levels[0] - levels[-1]) / (levels[-1] - levels[0])
        left = jnp.full(n, 1.0 - s.move / m.n_decisions)
        centre = rl._offset(b.lat, b.lon, launch.lat0, launch.lon0) / region  # (N, 2) toward the region's centre
        pair = jax.vmap(lambda la, lo: rl._offset(la, lo, b.lat, b.lon))(b.lat, b.lon) / region  # (N, N, 2) i to j
        rotate = (jnp.arange(n)[:, None] + jnp.arange(1, n)[None]) % n  # balloon i sees i+1, ..., i+N-1
        others = jnp.take_along_axis(pair, rotate[:, :, None], axis=1).reshape(n, 2 * (n - 1))
        parts = [altitude[:, None], left[:, None], centre, jnp.linalg.norm(centre, axis=1, keepdims=True), others,
                 mean.reshape(n, -1) / 20.0, sd, s.last / 10.0]
        if m.features == "drift":
            parts.append(drift(forecast, b).reshape(n, -1) / region)
        if m.task == "area":
            under = within(b.lat, b.lon, launch.cell_lat, launch.cell_lon, cfg.area_footprint_km)  # (N, C)
            total = under.sum(0)
            alone = (under & (total[None] == 1)).mean(1)
            parts += [jnp.full((n, 1), (total > 0).mean()), alone[:, None]]
        else:
            now = s.move * m.decide_hours
            opens, closes = launch.windows[..., 0], launch.windows[..., 1]  # (S, W)
            unseen = ~s.seen
            live = (opens <= now) & (now < closes) & unseen
            soon = jnp.min(jnp.where((opens > now) & unseen, opens - now, cfg.period_hours), axis=1) / cfg.period_hours
            ends = jnp.max(jnp.where(live, closes - now, 0.0), axis=1) / cfg.open_hours
            status = jnp.stack([live.any(1).astype(jnp.float32), soon, ends], axis=1)  # (S, 3)
            to_site = jax.vmap(lambda la, lo: rl._offset(la, lo, launch.site_lat, launch.site_lon))(b.lat, b.lon) / region  # (N, S, 2)
            sites = jnp.concatenate([to_site, jnp.linalg.norm(to_site, axis=2, keepdims=True),
                                     jnp.broadcast_to(status[None], (n, *status.shape))], axis=2)
            parts.append(sites.reshape(n, -1))
        return jnp.concatenate(parts, axis=1).astype(jnp.float32)

    def reset(truth: WindField, forecast: WindField, launch: Launches):
        z = jnp.zeros(m.memory, jnp.float32)
        c, (sites, windows) = launch.cell_lat.shape[0], launch.windows.shape[:2]
        s = FleetState(launch.start, z, z, z, z, jnp.zeros((m.memory, 2), jnp.float32), jnp.array(0), jnp.zeros((n, 2), jnp.float32),
                       jnp.array(0), jnp.array(0), jnp.array(0), jnp.zeros(c, bool), jnp.zeros((sites, windows), bool))
        s = sense(truth, forecast, s)
        return observe(forecast, launch, s), s

    def fly(truth: WindField, balloons: State, rate: jax.Array):
        climb = rate * m.step_hours

        def move(b, _):
            b = jax.vmap(lambda one, k: clip(truth, step(truth, one, k, m.step_hours)))(b, climb)
            return b, (b.lat, b.lon)

        return jax.lax.scan(move, balloons, None, length=m.per_block)

    def account(launch: Launches, s: FleetState, lat, lon, t):
        if m.task == "area":
            count = within(lat, lon, launch.cell_lat, launch.cell_lon, cfg.area_footprint_km).sum(1)  # (T, C)
            covered = (count > 0).sum()
            s = s._replace(covered=s.covered + covered, overlap=s.overlap + (count > 1).sum(), ever=s.ever | (count > 0).any(0))
            return s, covered / (m.samples * launch.cell_lat.shape[0])
        seen = within(lat, lon, launch.site_lat, launch.site_lon, cfg.target_footprint_km).any(1)  # (T, S)
        inside = (t[:, None, None] >= launch.windows[None, ..., 0]) & (t[:, None, None] < launch.windows[None, ..., 1])
        hits = (inside & seen[:, :, None]).any(0)
        new = hits & ~s.seen
        return s._replace(seen=s.seen | hits), new.sum() / s.seen.size

    def advance(truth: WindField, forecast: WindField, launch: Launches, s: FleetState, rate: jax.Array):
        balloons, (lat, lon) = fly(truth, s.balloons, jnp.clip(rate, -m.rate_cap, m.rate_cap))
        t = m.decide_hours * s.move + m.step_hours * jnp.arange(1, m.per_block + 1)
        s, reward = account(launch, s, lat, lon, t)
        s = sense(truth, forecast, s._replace(balloons=balloons, move=s.move + 1))
        return observe(forecast, launch, s), s, reward, (lat, lon)

    def metrics(launch: Launches, s: FleetState) -> dict:
        if m.task == "area":
            total = m.samples * launch.cell_lat.shape[0]
            return {"coverage": s.covered / total, "ever_covered": s.ever.mean(), "overlap": s.overlap / total}
        return {"visit_fraction": s.seen.mean(), "visits": s.seen.sum(), "sites_seen": s.seen.any(1).mean()}

    def obs_size(levels: int) -> int:
        extra = 2 if m.task == "area" else 6 * cfg.n_sites
        drifts = 2 * len(DRIFT_HOURS) * levels if m.features == "drift" else 0
        return 5 + 2 * (n - 1) + 3 * levels + 2 + extra + drifts

    return Env(reset, advance, metrics, obs_size)


# --- policies ---------------------------------------------------------------------------------------------------


def rate(mission: Mission, u: jax.Array, altitude_km: jax.Array, levels: jax.Array) -> jax.Array:
    """The hour's climb rate (km/h) for pre-squash action u: cap * tanh(u), or with action "target" the rate toward
    the altitude tanh(u) picks across the record's band (steer's action space, without its planner)"""
    if mission.action == "rate":
        return mission.rate_cap * jnp.tanh(u)
    target = levels[0] + (levels[-1] - levels[0]) * (jnp.tanh(u) + 1.0) / 2.0
    return jnp.clip((target - altitude_km) / mission.decide_hours, -mission.rate_cap, mission.rate_cap)


@functools.cache
def make_evaluate(mission: Mission):
    """evaluate(params, truth, forecast, launches) -> (metrics per launch, lat, lon (P, samples, N)), acting on the
    policy's mean. One compilation per record shape and launch count. params=None flies drift (zero climb)"""
    env = make_env(mission)

    def one(params, truth, forecast, launch):
        obs, s = env.reset(truth, forecast, launch)

        def body(carry, _):
            obs, s = carry
            u = jnp.zeros(obs.shape[0]) if params is None else rl.policy(params, obs)[0]
            obs, s, reward, track = env.advance(truth, forecast, launch, s, rate(mission, u, s.balloons.altitude_km, forecast.altitude_km))
            return (obs, s), (reward, track)

        (_, s), (reward, (lat, lon)) = jax.lax.scan(body, (obs, s), None, length=mission.n_decisions)
        values = env.metrics(launch, s)
        values["return"] = reward.sum()
        return values, lat.reshape(-1, lat.shape[-1]), lon.reshape(-1, lon.shape[-1])

    return jax.jit(jax.vmap(one, in_axes=(None, None, None, 0)))


def save_params(path: Path, params: dict) -> None:
    flat = {"log_std": np.asarray(params["log_std"])}
    for net in ("pi", "v"):
        for i, layer in enumerate(params[net]):
            flat[f"{net}_{i}_w"], flat[f"{net}_{i}_b"] = np.asarray(layer["w"]), np.asarray(layer["b"])
    tmp = path.with_name("." + path.name)
    np.savez(tmp, **flat)
    tmp.replace(path)


def load_params(path) -> dict:
    with np.load(path) as f:
        def net(name):
            layers, i = [], 0
            while f"{name}_{i}_w" in f.files:
                layers.append({"w": jnp.asarray(f[f"{name}_{i}_w"]), "b": jnp.asarray(f[f"{name}_{i}_b"])})
                i += 1
            return layers

        return {"pi": net("pi"), "v": net("v"), "log_std": jnp.asarray(f["log_std"])}


# --- PPO --------------------------------------------------------------------------------------------------------


@functools.cache
def make_ppo(mission: Mission, config: RLConfig):
    """(collect, update): balloongym.sim.rl.train's PPO, its episodes flown in this environment"""
    env = make_env(mission)
    optimiser = optax.chain(optax.clip_by_global_norm(config.max_grad_norm), optax.adam(config.learning_rate))

    def episode(params, truth, forecast, launch, key):
        obs, s = env.reset(truth, forecast, launch)

        def body(carry, key):
            obs, s = carry
            mean, value = rl.policy(params, obs)
            u = mean + jnp.exp(params["log_std"]) * jax.random.normal(key, mean.shape)
            nxt, s, reward, _ = env.advance(truth, forecast, launch, s, rate(mission, u, s.balloons.altitude_km, forecast.altitude_km))
            return (nxt, s), rl.Step(obs, u, rl._log_prob(u, mean, params["log_std"]), value, reward)

        (_, s), steps = jax.lax.scan(body, (obs, s), jax.random.split(key, mission.n_decisions))
        return steps, env.metrics(launch, s)[HEADLINE[mission.task]]

    @jax.jit
    def collect(params, key, truth, forecast, launches):
        keys = jax.random.split(key, launches.lat0.shape[0])
        steps, headline = jax.vmap(episode, in_axes=(None, None, None, 0, 0))(params, truth, forecast, launches, keys)
        return jax.tree.map(lambda a: jnp.swapaxes(a, 0, 1), steps), headline  # (T, B, ...)

    def loss(params, batch):
        obs, u, old, adv, ret = batch
        mean, value = rl.policy(params, obs)
        ratio = jnp.exp(rl._log_prob(u, mean, params["log_std"]) - old)
        clipped = jnp.clip(ratio, 1 - config.clip, 1 + config.clip)
        pg = -jnp.mean(jnp.minimum(ratio * adv, clipped * adv))
        entropy = params["log_std"] + 0.5 * jnp.log(2 * jnp.pi * jnp.e)
        return pg + config.value_coef * jnp.mean((value - ret) ** 2) - config.entropy_coef * entropy

    @jax.jit
    def update(params, opt_state, steps, key, scale):
        adv, ret = rl._advantages(config, steps, scale)
        flat = lambda a: a.reshape(-1, *a.shape[3:])
        data = (flat(steps.obs), flat(steps.u), flat(steps.log_prob), flat(adv), flat(ret))
        size = data[0].shape[0]
        per = size // config.minibatches

        def epoch(carry, k):
            order = jax.random.permutation(k, size)

            def minibatch(carry, i):
                params, opt_state = carry
                batch = tuple(d[jax.lax.dynamic_slice(order, (i * per,), (per,))] for d in data)
                a = batch[3]
                batch = batch[:3] + ((a - a.mean()) / (a.std() + 1e-8),) + batch[4:]
                updates, opt_state = optimiser.update(jax.grad(loss)(params, batch), opt_state, params)
                return (optax.apply_updates(params, updates), opt_state), None

            return jax.lax.scan(minibatch, carry, jnp.arange(config.minibatches))[0], None

        return jax.lax.scan(epoch, (params, opt_state), jax.random.split(key, config.epochs))[0]

    return collect, update, optimiser


def train_fleet(mission: Mission, training, validation, config: RLConfig, *, seed: int, iterations: int, eval_every: int,
                log=print, checkpoint=None) -> tuple[dict, list[dict]]:
    """PPO on one fleet task with an independent weather panel for checkpoint selection.

    training and validation are sequences of (Wind, Launches). Each iteration flies config.envs fleet episodes, all
    on one training window: the next in a shuffled cycle that visits every window once. Launches are drawn with
    replacement from that window's own pool. Every eval_every iterations, and after the last one, the policy's
    mean action flies every validation launch. checkpoint("best", params) runs whenever the validation headline
    improves, and checkpoint("last", params) runs at the end. Returns (best params, curve)."""
    if min(iterations, eval_every, config.envs) <= 0:
        raise ValueError("invalid training budget")
    if (config.envs * mission.n_decisions * mission.cfg.n_balloons) % config.minibatches:
        raise ValueError("the minibatches must divide each iteration's samples")
    headline = HEADLINE[mission.task]
    env = make_env(mission)
    collect, update, optimiser = make_ppo(mission, config)
    evaluate = make_evaluate(mission)
    levels = int(training[0][0].truth.altitude_km.shape[0])
    key = jax.random.key(seed)
    k_init, key = jax.random.split(key)
    params = rl.init_params(k_init, env.obs_size(levels), config)
    opt_state = optimiser.init(params)
    rng = np.random.default_rng([seed, 0xF1EE7])
    discount = config.gamma ** jnp.arange(mission.n_decisions)
    order, curve, best, best_params, spread = [], [], -1.0, None, None
    began = time.monotonic()
    for iteration in range(1, iterations + 1):
        if not order:
            order = rng.permutation(len(training)).tolist()
        index = order.pop()
        wind, pool = training[index]
        picks = jnp.asarray(rng.integers(pool.lat0.shape[0], size=config.envs))
        key, k_collect, k_update = jax.random.split(key, 3)
        steps, scored = collect(params, k_collect, wind.truth, wind.earlier, take(pool, picks))
        returns = jnp.cumsum((steps.reward * discount[:, None])[::-1], axis=0)[::-1] / discount[:, None]
        now = float(jnp.std(returns)) + 1e-8
        spread = now if spread is None else 0.99 * spread + 0.01 * now
        params, opt_state = update(params, opt_state, steps, k_update, jnp.float32(spread))
        row = {"iteration": iteration, "episodes": iteration * config.envs, "record_index": index,
               f"train_{headline}": float(jnp.mean(scored)), "log_std": float(params["log_std"])}
        if not np.isfinite([row[f"train_{headline}"], row["log_std"]]).all():
            raise FloatingPointError("nonfinite training score or policy spread")
        if iteration % eval_every == 0 or iteration == iterations:
            values = np.concatenate([np.asarray(evaluate(params, w.truth, w.earlier, launches)[0][headline]) for w, launches in validation])
            if not np.all((values >= 0) & (values <= 1)):
                raise FloatingPointError("invalid validation scores")
            row[f"validation_{headline}"] = float(values.mean(dtype=np.float64))
            row["validation_by_launch"] = values.tolist()
            if row[f"validation_{headline}"] > best:
                best = row[f"validation_{headline}"]
                best_params = jax.tree.map(lambda x: np.array(x, copy=True), params)
                if checkpoint is not None:
                    checkpoint("best", best_params)
        row["minutes"] = (time.monotonic() - began) / 60
        curve.append(row)
        log(row)
    if checkpoint is not None:
        checkpoint("last", jax.device_get(params))
    return best_params, curve


class RecordSet:
    """(Wind, launches) per record, at most twelve resident, the forecast always rebuilt as transfer_train's"""

    def __init__(self, mission: Mission, paths, groups, start_hours):
        self.mission, self.paths, self.groups, self.start_hours = mission, paths, groups, start_hours
        self.read = functools.lru_cache(maxsize=12)(self._read)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.read(i)

    def _read(self, i):
        truth = winds.load_record(str(self.paths[i]))
        if not bool(jnp.isfinite(truth.uv).all()):
            raise ValueError(f"invalid wind values in {self.paths[i]}")
        wind = winds.Wind(truth, winds.persistence(truth))
        launches, drawn = draw_launches(self.mission, wind, self.groups[i])
        starts = [float(d.start.hours[0]) for d in drawn]
        if not np.allclose(starts, self.start_hours[i], atol=1e-3):
            raise ValueError(f"{self.paths[i]}: launch starts differ from the manifest")
        return wind, launches


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--source", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--valid", nargs="+", type=Path, required=True)
    parser.add_argument("--sigma-ms", type=float, default=SIGMA_MS, help="fixed correction scale shared with evaluation")
    parser.add_argument("--iterations", type=int, default=FLEET_RL.iterations)
    parser.add_argument("--envs", type=int, default=FLEET_RL.envs, help="fleet episodes per PPO iteration")
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--train-missions", type=int, default=2184)
    parser.add_argument("--valid-missions", type=int, default=128)
    parser.add_argument("--action", choices=ACTIONS, default="rate", help="what the policy's output sets (Mission.action)")
    parser.add_argument("--features", choices=FEATURES, default="base", help="observation features (Mission.features)")
    parser.add_argument("--entropy-coef", type=float, default=FLEET_RL.entropy_coef)
    parser.add_argument("--hidden", type=int, default=FLEET_RL.hidden)
    a = parser.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        parser.error(f"refusing to overwrite {a.out}")
    mission = Mission(a.task, sigma_ms=a.sigma_ms, action=a.action, features=a.features).check()
    config = dataclasses.replace(FLEET_RL, envs=a.envs, iterations=a.iterations, entropy_coef=a.entropy_coef, hidden=a.hidden)
    training, validation = [sorted(p.resolve(strict=True) for p in paths) for paths in (a.train, a.valid)]
    if len(set(training + validation)) != len(training) + len(validation):
        parser.error("repeated record or training/validation overlap")
    if a.train_missions > VALIDATION_SEED_OFFSET - TRAIN_SEED_OFFSET:
        parser.error("training seeds would reach the validation seeds")
    try:
        train_info = panel(training, False, a.train_missions)
        valid_info = panel(validation, True, a.valid_missions)
    except ValueError as error:
        parser.error(str(error))
    entries = train_info + valid_info
    if len({x["sha256"] for x in entries}) != len(entries):
        parser.error("duplicate weather file contents")
    if any(info["altitude_km"] != valid_info[0]["altitude_km"] for info in entries):
        parser.error("altitude grid differs from the validation panel")
    manifest = {"source": a.source, "seed": a.seed, "task": a.task, "headline": HEADLINE[a.task], "train": train_info, "valid": valid_info,
                "iterations": a.iterations, "eval_every": a.eval_every, "rl": dataclasses.asdict(config),
                "mission": dataclasses.asdict(mission.cfg), "memory": mission.memory, "action": mission.action, "features": mission.features, "device": str(jax.devices()[0]),
                "jax_version": jax.__version__, "sigma_ms": a.sigma_ms, "forecast": "24h persistence rebuilt per window",
                "episode_hours": mission.cfg.episode_hours, "decisions": mission.n_decisions,
                "record_schedule": "one shuffled window per PPO iteration, cycle without replacement"}
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)

    def records(info):
        return RecordSet(mission, [Path(x["file"]) for x in info], [x["launch_seeds"] for x in info], [x["start_hours"] for x in info])

    def checkpoint(name, params):
        save_params(a.out / f"params_{name}.npz", params)

    print(f"{a.task} {a.source} seed {a.seed}, {len(training)} training and {len(validation)} validation records on {manifest['device']}",
          flush=True)
    headline = HEADLINE[a.task]
    with (a.out / "curve.jsonl").open("x") as output:
        def log(row):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
            if f"validation_{headline}" in row or row["iteration"] == 1:
                print({k: v for k, v in row.items() if k != "validation_by_launch"}, flush=True)

        _, curve = train_fleet(mission, records(train_info), records(valid_info), config, seed=a.seed, iterations=a.iterations,
                               eval_every=a.eval_every, log=log, checkpoint=checkpoint)
    scored = [r for r in curve if f"validation_{headline}" in r]
    best = max(scored, key=lambda r: r[f"validation_{headline}"])
    summary = {"task": a.task, "source": a.source, "seed": a.seed, "headline": headline, "best_iteration": best["iteration"],
               f"best_{headline}": best[f"validation_{headline}"], f"last_{headline}": scored[-1][f"validation_{headline}"],
               "iterations": curve[-1]["iteration"], "episodes": curve[-1]["episodes"],
               "records_used": len({r["record_index"] for r in curve}), "minutes": curve[-1]["minutes"]}
    (a.out / "trained.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
