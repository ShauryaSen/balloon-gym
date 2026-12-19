"""targetdistance1: targeted observation (fleet3's task) trained on matched2's BLE or calibrated cBottle patches, then
scored per site and window on the global ERA5 2021 validation and 2022 test launches.

    python scripts/target_distance.py check --data MATCHED2_RECORDS --out boundary.json
    python scripts/target_distance.py train --data MATCHED2_RECORDS --source ble --valid VAL/*.npz --seed 1 --out RUN
    python scripts/target_distance.py score --split test2022 --manifest TEST/manifest.json --policy NAME=RUN/params_best.npz \
        --baselines --out rows.jsonl

Runs from a frozen copy of fleet3 (scripts/transfer_fleet_train.py is the environment, learner and validation that
trained the fleet3 targets baseline). paper/missions/distance_runs.md documents the design and the output schema.

Task, unchanged from fleet3: 4 balloons launched on a 250 km ring, 8 sites uniform in the 500 km disk, each open 6 h
in every 12 h, a hit within 50 km, 48 h, hourly climb-rate decisions, belief = forecast corrected at 3.2 m/s.

Training weather (new): matched2's 324 patches of one source (truth) and truth minus matched1's stored error e
(forecast), the same patch index -> e in both sources. A patch is a 1,000 km box (21 x 21 nodes, 18 levels, hours
0-48). Each training launch is pilot.draw's geometry for its seed (ring bearing, altitudes, site offsets, windows,
in that order from the same random stream) placed at the patch centre with start hour 0. Launch seeds are
TRAIN_SEED_OFFSET + 128 p + j for patch p, j < 128 (fleet3's 128 launches per window).

Finite patches. No wind is read outside a patch. A balloon whose next 3 min step would reach the box edge is retired
for the rest of the episode: it stays at its last position inside the box, its readings are taken there, its
action has no effect and it cannot hit a site. The others fly on, so every episode lasts 48 h. Same rule for both
sources; retirements are logged per iteration and per patch. Validation (2021) and test (2022) fly fleet3's global
environment unchanged, with no box.

Learner, budget, checkpoint, unchanged from fleet3: transfer_fleet_train's PPO update (FLEET_RL), 2,000 iterations
of 64 fleet episodes, validation every 50 on the 128 ERA5 2021 launches (persistence forecast), params_best = best
2021 visit fraction. Each iteration's 64 episodes take the next 64 patches of a shuffled cycle over the 324 (one
patch per episode) and a random launch of that patch; the order depends only on --seed, so both sources see the
same patches, launches and error draws in the same order.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import functools
import json
import re
import sys
import time
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import mission_scores as scores  # noqa: E402
from balloongym import wind as winds  # noqa: E402
from balloongym.env import TRAIN_SEED_OFFSET  # noqa: E402
from balloongym.sim import rl, station_env  # noqa: E402
from balloongym.sim.config import BalloonConfig  # noqa: E402
from balloongym.sim.dynamics import State, step  # noqa: E402
from balloongym.sim.wind import WindField, wind_at  # noqa: E402
from balloongym.train import VALIDATION_SEED_OFFSET  # noqa: E402
from scripts import mission_pilot as pilot  # noqa: E402
from scripts import transfer_eval as te  # noqa: E402
from scripts import transfer_fleet_train as ft  # noqa: E402
from scripts import transfer_local as local  # noqa: E402
from scripts import transfer_matched as tm  # noqa: E402

TASK = "targets"
SOURCES = ("ble", "cbottle_calibrated")
PER_PATCH = 128
MATCHED2_DATA_SHA = "679da3efc13f377edb60ee6efb925c509dcc3ad57d205c7e30f43bb9159b70ae"
MATCHED1_ERROR_SHA = "c5ff67d03160040d76f9f18c4a79dedd5e76d05f123a15d641b9ada8aba4019e"
SCHEMA = 1


def mission() -> ft.Mission:
    return ft.Mission(TASK).check()


# --- launches on patches --------------------------------------------------------------------------------------------


def _draw(seed: int, cfg, levels_km, lat0: float, lon0: float):
    """pilot.draw's random stream for `seed`, in its order, placed at (lat0, lon0): numpy arrays"""
    rng = np.random.default_rng([int(seed), 0x4D15])
    rng.uniform(cfg.lat_min, cfg.lat_max)  # pilot.draw's region centre on a global record: drawn, not used
    rng.uniform(0.0, 360.0)
    n = cfg.n_balloons
    bearing = rng.uniform(0, 2 * np.pi) + 2 * np.pi * np.arange(n) / n
    blat, blon = scores.offset(lat0, lon0, cfg.spread_km * np.sin(bearing), cfg.spread_km * np.cos(bearing))
    alt = rng.uniform(float(levels_km[0]), float(levels_km[-1]), n)
    r = cfg.region_radius_km * np.sqrt(rng.uniform(size=cfg.n_sites))
    a = rng.uniform(0, 2 * np.pi, cfg.n_sites)
    site_lat, site_lon = scores.offset(lat0, lon0, r * np.sin(a), r * np.cos(a))
    windows = scores.draw_windows(rng, cfg.n_sites, cfg.episode_hours, cfg.period_hours, cfg.open_hours)
    return blat, blon, alt, site_lat, site_lon, windows


def patch_draw(seed: int, cfg, levels_km, lat0: float = 0.0, lon0: float = local.CENTRE_LON) -> pilot.Launch:
    """pilot.draw(seed)'s mission placed at (lat0, lon0), starting at hour 0: the same random stream, in pilot.draw's
    order, so the ring bearing, altitudes, site offsets (km) and windows are pilot.draw's for that seed"""
    blat, blon, alt, site_lat, site_lon, windows = _draw(seed, cfg, levels_km, lat0, lon0)
    start = State(*(jnp.asarray(a, jnp.float32) for a in (blat, blon, alt, np.zeros(len(alt)))))
    return pilot.Launch(lat0, lon0, start, site_lat, site_lon, windows)


def patch_seeds(patches: int, per_patch: int = PER_PATCH) -> np.ndarray:
    """(patches, per_patch) training launch seeds, below the validation seeds"""
    seeds = TRAIN_SEED_OFFSET + np.arange(patches * per_patch).reshape(patches, per_patch)
    if seeds.max() >= VALIDATION_SEED_OFFSET:
        raise ValueError("training seeds would reach the validation seeds")
    return seeds


def stack_launches(drawn) -> ft.Launches:
    """ft.Launches of patch launches; targets needs no cells, so each launch carries one dummy cell"""
    rows = [ft.Launches(d.lat0, d.lon0, d.start, d.site_lat, d.site_lon, d.windows, np.zeros(1), np.zeros(1)) for d in drawn]
    return jax.tree.map(lambda *xs: jnp.stack([jnp.asarray(x, jnp.float32) for x in xs]), *rows)


def patch_pool(m: ft.Mission, patches: int, per_patch: int = PER_PATCH) -> ft.Launches:
    seeds = patch_seeds(patches)[:, :per_patch]  # the first per_patch of each patch's training launches
    rows = [_draw(int(s), m.cfg, local.ALTITUDE_KM, 0.0, local.CENTRE_LON) for s in seeds.ravel()]
    f = lambda i: jnp.asarray(np.stack([r[i] for r in rows]), jnp.float32)  # noqa: E731
    count, n = len(rows), m.cfg.n_balloons
    full = lambda x, *shape: jnp.full((count, *shape), x, jnp.float32)  # noqa: E731
    start = State(f(0), f(1), f(2), full(0.0, n))
    return ft.Launches(full(0.0), full(local.CENTRE_LON), start, f(3), f(4), f(5), full(0.0, 1), full(0.0, 1))


# --- the environment inside a patch -------------------------------------------------------------------------------


class PatchState(NamedTuple):
    fleet: ft.FleetState
    active: jax.Array  # (N,) not yet retired at the box edge
    exit_hour: jax.Array  # (N,) hour of retirement, -1 if none


@functools.cache
def make_patch_env(m: ft.Mission):
    """ft.make_env's targets environment, line for line, except that the flight stops at the box edge: a balloon
    whose next step reaches the edge is retired (held at its last inside position, no hits). With no edge reached
    it equals ft.make_env exactly (tested). Returns (reset, advance, metrics)."""
    cfg, n = m.cfg, m.cfg.n_balloons
    belief = station_env.EnvConfig(BalloonConfig(), ft.measured_kernel(), sigma=m.sigma_ms, memory=m.memory)
    region = cfg.region_radius_km
    if m.task != TASK or m.features != "base":
        raise ValueError("targets with base features only (fleet3's setting)")

    def sense(truth, forecast, s: ft.FleetState) -> ft.FleetState:
        b = s.balloons
        at = lambda f: jax.vmap(lambda la, lo, al, h: wind_at(f, la, lo, al, h))(b.lat, b.lon, b.altitude_km, b.hours)
        residual = at(truth) - at(forecast)
        slots = (s.count + jnp.arange(n)) % m.memory
        put = lambda buffer, value: buffer.at[slots].set(value)
        return s._replace(lat=put(s.lat, b.lat), lon=put(s.lon, b.lon), altitude_km=put(s.altitude_km, b.altitude_km),
                          hours=put(s.hours, b.hours), residual=put(s.residual, residual), count=s.count + n, last=residual)

    def observe(forecast, launch, s: ft.FleetState) -> jax.Array:
        b, levels = s.balloons, forecast.altitude_km

        def column(i):
            one = State(*(f[i] for f in b))
            e = station_env.EnvState(one, jnp.float32(0), jnp.float32(0), s.move, jnp.array(station_env.STAY), s.lat, s.lon,
                                     s.altitude_km, s.hours, s.residual, s.count)
            return station_env._column(belief, forecast, e)

        mean, sd = jax.vmap(column)(jnp.arange(n))
        altitude = (2.0 * b.altitude_km - levels[0] - levels[-1]) / (levels[-1] - levels[0])
        left = jnp.full(n, 1.0 - s.move / m.n_decisions)
        centre = rl._offset(b.lat, b.lon, launch.lat0, launch.lon0) / region
        pair = jax.vmap(lambda la, lo: rl._offset(la, lo, b.lat, b.lon))(b.lat, b.lon) / region
        rotate = (jnp.arange(n)[:, None] + jnp.arange(1, n)[None]) % n
        others = jnp.take_along_axis(pair, rotate[:, :, None], axis=1).reshape(n, 2 * (n - 1))
        parts = [altitude[:, None], left[:, None], centre, jnp.linalg.norm(centre, axis=1, keepdims=True), others,
                 mean.reshape(n, -1) / 20.0, sd, s.last / 10.0]
        now = s.move * m.decide_hours
        opens, closes = launch.windows[..., 0], launch.windows[..., 1]
        unseen = ~s.seen
        live = (opens <= now) & (now < closes) & unseen
        soon = jnp.min(jnp.where((opens > now) & unseen, opens - now, cfg.period_hours), axis=1) / cfg.period_hours
        ends = jnp.max(jnp.where(live, closes - now, 0.0), axis=1) / cfg.open_hours
        status = jnp.stack([live.any(1).astype(jnp.float32), soon, ends], axis=1)
        to_site = jax.vmap(lambda la, lo: rl._offset(la, lo, launch.site_lat, launch.site_lon))(b.lat, b.lon) / region
        sites = jnp.concatenate([to_site, jnp.linalg.norm(to_site, axis=2, keepdims=True),
                                 jnp.broadcast_to(status[None], (n, *status.shape))], axis=2)
        parts.append(sites.reshape(n, -1))
        return jnp.concatenate(parts, axis=1).astype(jnp.float32)

    def reset(truth, forecast, launch):
        z = jnp.zeros(m.memory, jnp.float32)
        c, (sites, windows) = launch.cell_lat.shape[0], launch.windows.shape[:2]
        s = ft.FleetState(launch.start, z, z, z, z, jnp.zeros((m.memory, 2), jnp.float32), jnp.array(0), jnp.zeros((n, 2), jnp.float32),
                          jnp.array(0), jnp.array(0), jnp.array(0), jnp.zeros(c, bool), jnp.zeros((sites, windows), bool))
        s = sense(truth, forecast, s)
        return observe(forecast, launch, s), PatchState(s, jnp.ones(n, bool), jnp.full(n, -1.0, jnp.float32))

    def fly(truth: WindField, balloons: State, active, rate):
        climb = rate * m.step_hours
        lo_lat, hi_lat, lo_lon, hi_lon = truth.lat[0], truth.lat[-1], truth.lon[0], truth.lon[-1]

        def move(carry, _):
            b, on = carry
            nxt = jax.vmap(lambda one, k: step(truth, one, k, m.step_hours))(b, climb)  # reads the wind at b, inside the box
            edge = (nxt.lat <= lo_lat) | (nxt.lat >= hi_lat) | (nxt.lon <= lo_lon) | (nxt.lon >= hi_lon)
            keep = on & ~edge
            b = State(jnp.where(keep, nxt.lat, b.lat), jnp.where(keep, nxt.lon, b.lon), jnp.where(keep, nxt.altitude_km, b.altitude_km), nxt.hours)
            return (b, keep), (b.lat, b.lon, keep)

        (balloons, active), track = jax.lax.scan(move, (balloons, active), None, length=m.per_block)
        return balloons, active, track

    def account(launch, s: ft.FleetState, lat, lon, on, t):
        seen = (ft.within(lat, lon, launch.site_lat, launch.site_lon, cfg.target_footprint_km) & on[..., None]).any(1)  # (T, S)
        inside = (t[:, None, None] >= launch.windows[None, ..., 0]) & (t[:, None, None] < launch.windows[None, ..., 1])
        hits = (inside & seen[:, :, None]).any(0)
        new = hits & ~s.seen
        return s._replace(seen=s.seen | hits), new.sum() / s.seen.size

    def advance(truth, forecast, launch, ps: PatchState, rate):
        s = ps.fleet
        balloons, active, (lat, lon, on) = fly(truth, s.balloons, ps.active, jnp.clip(rate, -m.rate_cap, m.rate_cap))
        t = m.decide_hours * s.move + m.step_hours * jnp.arange(1, m.per_block + 1)
        first = jnp.argmin(on, axis=0)  # first sample a balloon is off, where it retires this block
        newly = ps.active & ~active
        exit_hour = jnp.where(newly, t[first], ps.exit_hour)
        s, reward = account(launch, s, lat, lon, on, t)
        s = sense(truth, forecast, s._replace(balloons=balloons, move=s.move + 1))
        return observe(forecast, launch, s), PatchState(s, active, exit_hour), reward, (lat, lon, on)

    def metrics(launch, ps: PatchState) -> dict:
        s = ps.fleet
        return {"visit_fraction": s.seen.mean(), "visits": s.seen.sum(), "sites_seen": s.seen.any(1).mean(),
                "retired": (~ps.active).sum(), "exit_hour": ps.exit_hour}

    return reset, advance, metrics


@functools.cache
def make_patch_collect(m: ft.Mission):
    """collect(params, key, truth_all, forecast_all, patch (B,), launches (B)) -> (rl.Step (T, B, N), metrics (B)):
    ft.make_ppo's episode, each episode in its own patch"""
    reset, advance, metrics = make_patch_env(m)

    def episode(params, truth, forecast, launch, key):
        obs, s = reset(truth, forecast, launch)

        def body(carry, key):
            obs, s = carry
            mean, value = rl.policy(params, obs)
            u = mean + jnp.exp(params["log_std"]) * jax.random.normal(key, mean.shape)
            nxt, s, reward, _ = advance(truth, forecast, launch, s, ft.rate(m, u, s.fleet.balloons.altitude_km, forecast.altitude_km))
            return (nxt, s), rl.Step(obs, u, rl._log_prob(u, mean, params["log_std"]), value, reward)

        (_, s), steps = jax.lax.scan(body, (obs, s), jax.random.split(key, m.n_decisions))
        return steps, metrics(launch, s)

    @jax.jit
    def collect(params, key, truth_all, forecast_all, patch, launches):
        keys = jax.random.split(key, patch.shape[0])
        one = lambda p, launch, k: episode(params, local.one(truth_all, p), local.one(forecast_all, p), launch, k)
        steps, values = jax.vmap(one)(patch, launches, keys)
        return jax.tree.map(lambda a: jnp.swapaxes(a, 0, 1), steps), values

    return collect


@functools.cache
def make_patch_fly(m: ft.Mission):
    """fly(params, truth_all, forecast_all, patch (B,), launches (B)) -> metrics (B): the policy's mean action in each
    episode's patch; params=None flies drift (zero climb)"""
    reset, advance, metrics = make_patch_env(m)

    def build(drift: bool):
        @jax.jit
        def fly(params, truth_all, forecast_all, patch, launches):
            def one(p, launch):
                truth, forecast = local.one(truth_all, p), local.one(forecast_all, p)
                obs, s = reset(truth, forecast, launch)

                def body(carry, _):
                    obs, s = carry
                    u = jnp.zeros(obs.shape[0]) if drift else rl.policy(params, obs)[0]
                    obs, s, _, _ = advance(truth, forecast, launch, s, ft.rate(m, u, s.fleet.balloons.altitude_km, forecast.altitude_km))
                    return (obs, s), None

                (_, s), _ = jax.lax.scan(body, (obs, s), None, length=m.n_decisions)
                return metrics(launch, s)

            return jax.vmap(one)(patch, launches)

        return fly

    drift, learned = build(True), build(False)
    return lambda params, *rest: drift(0, *rest) if params is None else learned(params, *rest)


# --- data ---------------------------------------------------------------------------------------------------------


def load_source(data: Path, source: str, strict: bool = True):
    """(truth, forecast) WindFields over all patches, and matched2's manifest; refuses anything but matched2's data"""
    if source not in SOURCES and strict:
        raise ValueError(f"source is one of {SOURCES}")
    wind, built = tm.load_arm(data, source)
    if strict and (built["data_sha256"] != MATCHED2_DATA_SHA or built["error_sha256"] != MATCHED1_ERROR_SHA):
        raise ValueError(f"not matched2's records: data {built['data_sha256']}, error {built['error_sha256']}")
    return wind.truth, wind.earlier, built


def boundary_summary(values: dict, patch: np.ndarray, patches: int, n: int) -> dict:
    retired = np.asarray(values["retired"])
    hours = np.asarray(values["exit_hour"]).ravel()
    hours = hours[hours >= 0]
    per_patch = np.bincount(patch, weights=retired, minlength=patches) / np.maximum(np.bincount(patch, minlength=patches), 1) / n
    q = lambda x, p: float(np.quantile(x, p)) if x.size else None  # noqa: E731
    return {"episodes": int(retired.size), "retired_share": float(retired.mean() / n), "episodes_any_retired": float((retired > 0).mean()),
            "episodes_all_retired": float((retired == n).mean()), "exit_hour_q10_50_90": [q(hours, 0.1), q(hours, 0.5), q(hours, 0.9)],
            "patch_retired_share_q10_50_90": [q(per_patch, 0.1), q(per_patch, 0.5), q(per_patch, 0.9)],
            "visit_fraction": float(np.asarray(values["visit_fraction"]).mean())}


# --- check: boundary behaviour before training --------------------------------------------------------------------


def check(a) -> dict:
    """Drift on every patch with the first --per-patch launches, both sources: retirements and in-box visit fraction"""
    m = mission()
    pool = patch_pool(m, 324, a.per_patch)
    patch = np.repeat(np.arange(324), a.per_patch)
    report = {"per_patch": a.per_patch, "rule": "retire at the box edge", "sources": {}}
    for source in SOURCES:
        truth, forecast, built = load_source(a.data, source, a.strict)
        values = make_patch_fly(m)(None, truth, forecast, jnp.asarray(patch), pool)
        report["sources"][source] = boundary_summary(values, patch, 324, m.cfg.n_balloons)
        report["data_sha256"] = built["data_sha256"]
        print(source, json.dumps(report["sources"][source]), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2))
    return report


# --- train --------------------------------------------------------------------------------------------------------


def train_patches(m, truth, forecast, validation, config, *, seed, iterations, eval_every, log, checkpoint):
    """ft.train_fleet with one patch per episode (module docstring). Returns (best params, curve, per-patch counts)"""
    if min(iterations, eval_every, config.envs) <= 0:
        raise ValueError("invalid training budget")
    if (config.envs * m.n_decisions * m.cfg.n_balloons) % config.minibatches:
        raise ValueError("the minibatches must divide each iteration's samples")
    patches = int(truth.uv.shape[0])
    pool = patch_pool(m, patches)
    collect = make_patch_collect(m)
    _, update, optimiser = ft.make_ppo(m, config)
    evaluate = ft.make_evaluate(m)
    env = ft.make_env(m)
    key = jax.random.key(seed)
    k_init, key = jax.random.split(key)
    params = rl.init_params(k_init, env.obs_size(int(truth.altitude_km.shape[0])), config)
    opt_state = optimiser.init(params)
    rng = np.random.default_rng([seed, 0xF1EE7])
    discount = config.gamma ** jnp.arange(m.n_decisions)
    order, curve, best, best_params, spread = [], [], -1.0, None, None
    episodes, retired = np.zeros(patches, np.int64), np.zeros(patches, np.int64)
    began = time.monotonic()
    for iteration in range(1, iterations + 1):
        while len(order) < config.envs:
            order += rng.permutation(patches).tolist()
        patch, order = np.array(order[:config.envs]), order[config.envs:]
        pick = patch * PER_PATCH + rng.integers(PER_PATCH, size=config.envs)
        key, k_collect, k_update = jax.random.split(key, 3)
        steps, values = collect(params, k_collect, truth, forecast, jnp.asarray(patch), ft.take(pool, jnp.asarray(pick)))
        returns = jnp.cumsum((steps.reward * discount[:, None])[::-1], axis=0)[::-1] / discount[:, None]
        now = float(jnp.std(returns)) + 1e-8
        spread = now if spread is None else 0.99 * spread + 0.01 * now
        params, opt_state = update(params, opt_state, steps, k_update, jnp.float32(spread))
        values = jax.device_get(values)
        np.add.at(episodes, patch, 1)
        np.add.at(retired, patch, np.asarray(values["retired"]))
        b = boundary_summary(values, patch, patches, m.cfg.n_balloons)
        row = {"iteration": iteration, "episodes": iteration * config.envs, "patches": patch[:4].tolist(),
               "train_visit_fraction": b["visit_fraction"], "log_std": float(params["log_std"]),
               "retired_share": b["retired_share"], "episodes_any_retired": b["episodes_any_retired"],
               "exit_hour_median": b["exit_hour_q10_50_90"][1]}
        if not np.isfinite([row["train_visit_fraction"], row["log_std"]]).all():
            raise FloatingPointError("nonfinite training score or policy spread")
        if iteration % eval_every == 0 or iteration == iterations:
            got = np.concatenate([np.asarray(evaluate(params, w.truth, w.earlier, launches)[0]["visit_fraction"]) for w, launches in validation])
            if not np.all((got >= 0) & (got <= 1)):
                raise FloatingPointError("invalid validation scores")
            row["validation_visit_fraction"] = float(got.mean(dtype=np.float64))
            row["validation_by_launch"] = got.tolist()
            if row["validation_visit_fraction"] > best:
                best = row["validation_visit_fraction"]
                best_params = jax.tree.map(lambda x: np.array(x, copy=True), params)
                checkpoint("best", best_params)
        row["minutes"] = (time.monotonic() - began) / 60
        curve.append(row)
        log(row)
    checkpoint("last", jax.device_get(params))
    return best_params, curve, {"episodes": episodes.tolist(), "retired_balloons": retired.tolist()}


def train(a) -> dict:
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError(f"refusing to overwrite {a.out}")
    m = mission()
    config = dataclasses.replace(ft.FLEET_RL, envs=a.envs, iterations=a.iterations)
    validation = sorted(p.resolve(strict=True) for p in a.valid)
    if a.valid_missions == 128 and len(validation) != 12:
        raise ValueError("the 128 validation launches need all 12 records of 2021")
    valid_info = ft.panel(validation, True, a.valid_missions)
    truth, forecast, built = load_source(a.data, a.source, a.strict)
    error = float(jnp.sqrt(jnp.mean((truth.uv - forecast.uv) ** 2)))
    manifest = {"experiment": "targetdistance1", "task": TASK, "source": a.source, "seed": a.seed, "data": str(a.data.resolve()),
                "data_sha256": built["data_sha256"], "error_sha256": built["error_sha256"], "patches": int(truth.uv.shape[0]),
                "launches_per_patch": PER_PATCH, "launch_seeds": f"{TRAIN_SEED_OFFSET} + {PER_PATCH} p + j",
                "train_forecast": "truth minus matched1's error e, the same per patch index in both sources",
                "train_forecast_error_rms_ms": error, "valid": valid_info, "valid_forecast": "24h persistence (fleet3)",
                "iterations": a.iterations, "eval_every": a.eval_every, "rl": dataclasses.asdict(config),
                "mission": dataclasses.asdict(m.cfg), "memory": m.memory, "action": m.action, "features": m.features,
                "sigma_ms": m.sigma_ms, "episode_hours": m.cfg.episode_hours, "decisions": m.n_decisions,
                "boundary": "a balloon whose next step reaches the patch edge is retired: held inside, no hits; validation and test unboxed",
                "patch_schedule": "64 patches per iteration from a shuffled cycle over all patches, one random launch of each",
                "device": str(jax.devices()[0]), "jax_version": jax.__version__}
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)
    records = ft.RecordSet(m, [Path(x["file"]) for x in valid_info], [x["launch_seeds"] for x in valid_info], [x["start_hours"] for x in valid_info])
    print(f"targets {a.source} seed {a.seed}: {manifest['patches']} patches, {len(validation)} validation records on {manifest['device']}", flush=True)
    with (a.out / "curve.jsonl").open("x") as output:
        def log(row):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
            if "validation_visit_fraction" in row or row["iteration"] == 1:
                print({k: v for k, v in row.items() if k != "validation_by_launch"}, flush=True)

        _, curve, per_patch = train_patches(m, truth, forecast, records, config, seed=a.seed, iterations=a.iterations, eval_every=a.eval_every,
                                            log=log, checkpoint=lambda name, p: ft.save_params(a.out / f"params_{name}.npz", p))
    (a.out / "boundary.json").write_text(json.dumps(per_patch))
    scored = [r for r in curve if "validation_visit_fraction" in r]
    best = max(scored, key=lambda r: r["validation_visit_fraction"])
    eps = np.asarray(per_patch["episodes"])
    summary = {"task": TASK, "source": a.source, "seed": a.seed, "headline": "visit_fraction", "best_iteration": best["iteration"],
               "best_visit_fraction": best["validation_visit_fraction"], "last_visit_fraction": scored[-1]["validation_visit_fraction"],
               "iterations": curve[-1]["iteration"], "episodes": curve[-1]["episodes"], "minutes": curve[-1]["minutes"],
               "retired_share": float(np.sum(per_patch["retired_balloons"]) / (eps.sum() * m.cfg.n_balloons)),
               "patches_used": int((eps > 0).sum()), "patch_episodes_min_max": [int(eps.min()), int(eps.max())]}
    (a.out / "trained.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    return summary


# --- score: per site and window -----------------------------------------------------------------------------------


def km(cos) -> np.ndarray:
    return scores.EARTH_RADIUS_KM * np.arccos(np.clip(cos, -1.0, 1.0))


def site_rows(base: dict, cfg, launch: pilot.Launch, lat, lon, hours) -> list[dict]:
    """One row per site: its windows, hits, closest approach per window and the nearest launch distance"""
    lat, lon, hours = np.asarray(lat, float), np.asarray(lon, float), np.asarray(hours, float)
    hits = scores.slot_hits(lat, lon, hours, launch.site_lat, launch.site_lon, launch.windows, cfg.target_footprint_km)  # (S, W)
    dist = km(scores.closeness(lat, lon, launch.site_lat, launch.site_lon)).min(axis=1)  # (T, S) nearest balloon at each sample
    start = km(scores.closeness(np.asarray(launch.start.lat, float), np.asarray(launch.start.lon, float), launch.site_lat, launch.site_lon))  # (N, S)
    centre = km(scores.closeness(np.array([launch.lat0]), np.array([launch.lon0]), launch.site_lat, launch.site_lon))[0]
    rows = []
    for s in range(len(launch.site_lat)):
        w = launch.windows[s]
        inside = (hours[:, None] >= w[None, :, 0]) & (hours[:, None] < w[None, :, 1])  # (T, W)
        closest = [float(dist[inside[:, k], s].min()) if inside[:, k].any() else None for k in range(w.shape[0])]
        hit_hours = [float(hours[inside[:, k] & (dist[:, s] <= cfg.target_footprint_km)][0]) if hits[s, k] else None for k in range(w.shape[0])]
        rows.append({**base, "site": s, "site_lat": float(launch.site_lat[s]), "site_lon": float(launch.site_lon[s]),
                     "site_centre_km": float(centre[s]), "nearest_start_km": float(start[:, s].min()),
                     "nearest_start_balloon": int(start[:, s].argmin()), "start_km": start[:, s].tolist(),
                     "windows_hours": w.tolist(), "hits": hits[s].astype(int).tolist(), "closest_km": closest,
                     "first_hit_hour": hit_hours, "site_hits": int(hits[s].sum())})
    return rows


def parse_policies(items, parser) -> dict:
    out = {}
    for item in items:
        name, _, path = item.partition("=")
        if not name or not path or name in out or name in pilot.CONTROLLERS:
            parser.error(f"--policy takes NAME=PATH with a new NAME, not {item!r}")
        out[name] = path
    return out


def policy_meta(name: str, path: str) -> dict:
    """source and seed from NAME = SOURCE-sSEED, the training run's manifest when present"""
    meta = {"controller": name, "kind": "learned", "params": path, "source": None, "seed": None}
    run = Path(path).parent / "manifest.json"
    if run.exists():
        m = json.loads(run.read_text())
        meta.update(source=m.get("source"), seed=m.get("seed"), experiment=m.get("experiment", "fleet3"))
    if "-s" in name:
        src, _, seed = name.rpartition("-s")
        meta["source"] = meta["source"] or src
        meta["seed"] = meta["seed"] if meta["seed"] is not None else int(seed)
    return meta


def segments_for(a, m):
    """[(meta, wind, seeds, start_hours, start_time or None, frames, step)] for the split"""
    if a.split == "test2022":
        manifest = te.read_manifest(a.manifest)
        segs = sorted(manifest["segments"], key=lambda s: s["month"])
        frames, stepped = max(s["hours"].size for s in segs), float(manifest["step_hours"])
        for seg in segs:
            wind = winds.load(str(seg["path"]))
            yield ({"file": seg["file"], "year": seg["year"], "month": seg["month"]}, wind, seg["launch_seeds"], seg["start_hours"],
                   te._utc(seg["start_time"]), (frames, stepped))
    else:
        validation = sorted(Path(p).resolve(strict=True) for p in a.valid)
        if len(validation) != 12:
            raise ValueError("valid2021 needs the 12 records of 2021")
        for info in ft.panel(validation, True, 128):
            truth = winds.load_record(info["file"])
            wind = winds.Wind(truth, winds.persistence(truth))
            found = re.search(r"2021-(\d{2})", Path(info["file"]).name)
            month = int(found.group(1)) if found else None
            yield ({"file": info["file"], "year": 2021, "month": month}, wind, info["launch_seeds"], info["start_hours"], None, None)


def score(a, parser) -> dict:
    m = mission()
    cfg = m.cfg
    policies = parse_policies(a.policy, parser)
    if not policies and not a.baselines:
        parser.error("give --policy or --baselines")
    evaluate = ft.make_evaluate(m)
    size = None
    hours = m.step_hours * np.arange(1, m.samples + 1)
    out = Path(a.out)
    if out.exists():
        raise ValueError(f"refusing to overwrite {out}")
    tmp = out.with_name(out.name + ".tmp")
    summary, began, gate = {}, time.time(), {"max_launch_gap": 0.0, "launches": 0}
    with tmp.open("w") as f:
        for meta, wind, seeds, start_hours, start_time, pad in segments_for(a, m):
            if not bool(jnp.isfinite(wind.truth.uv).all() and jnp.isfinite(wind.earlier.uv).all()):
                raise ValueError(f"{meta['file']}: non-finite wind")
            launches, drawn = ft.draw_launches(m, wind, seeds)
            starts = np.array([float(d.start.hours[0]) for d in drawn])
            if not np.allclose(starts, start_hours, atol=1e-3):
                raise ValueError(f"{meta['file']}: launch starts differ from the manifest")
            truth, forecast = (te.pad_time(x, *pad) for x in wind) if pad else (wind.truth, wind.earlier)
            if size is None:
                size = ft.make_env(m).obs_size(int(truth.altitude_km.shape[0]))
                loaded = {name: ft.load_params(path) for name, path in policies.items()}
                for name, p in loaded.items():
                    if len(p["pi"]) != 3 or p["pi"][0]["w"].shape[0] != size:
                        raise ValueError(f"{name}: not a fleet targets policy ({size} inputs)")
            flights = []
            for name, path in policies.items():
                values, lat, lon = evaluate(loaded[name], truth, forecast, launches)
                flights.append((policy_meta(name, path), np.asarray(lat, float), np.asarray(lon, float), np.asarray(values["visit_fraction"])))
            if a.baselines:
                for name in pilot.CONTROLLERS:
                    fl = [pilot.fly(TASK, name, cfg, wind, d) for d in drawn]
                    flights.append(({"controller": name, "kind": "baseline", "params": None, "source": None, "seed": None},
                                    np.stack([x["lat"] for x in fl]), np.stack([x["lon"] for x in fl]), None))
            for meta_c, lat, lon, accounted in flights:
                got = []
                for i, d in enumerate(drawn):
                    base = {"schema": SCHEMA, "split": a.split, **meta_c, **meta, "launch": i, "launch_seed": int(seeds[i]),
                            "start_hours": float(starts[i]),
                            "start_time": (start_time + dt.timedelta(hours=float(starts[i]))).isoformat() if start_time else None,
                            "region_lat": float(d.lat0), "region_lon": float(d.lon0)}
                    rows = site_rows(base, cfg, d, lat[i], lon[i], hours)
                    vf = pilot.score(TASK, cfg, d, {"lat": lat[i], "lon": lon[i], "hours": hours})["visit_fraction"]
                    mean = np.mean([r["hits"] for r in rows])
                    if abs(mean - vf) > 1e-12:
                        raise AssertionError(f"{meta_c['controller']} {meta['file']} {i}: site rows {mean} vs score {vf}")
                    if accounted is not None:
                        gate["max_launch_gap"] = max(gate["max_launch_gap"], abs(float(accounted[i]) - vf))
                    gate["launches"] += 1
                    got.append(vf)
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                summary.setdefault(meta_c["controller"], []).extend(got)
            f.flush()
            print(meta["file"], {k: round(float(np.mean(v)), 4) for k, v in summary.items()}, flush=True)
    tmp.rename(out)
    result = {"rows": sum(len(v) for v in summary.values()) * cfg.n_sites, "controllers": len(summary), "gate": gate,
              "visit_fraction": {k: float(np.mean(v)) for k, v in summary.items()}, "minutes": round((time.time() - began) / 60, 2)}
    print(json.dumps(result), flush=True)
    return result


def gate(a) -> dict:
    """Per launch, the site rows' visit fraction against fleet3's own rows (transfer_fleet_eval) for every controller
    both files hold: drift and steer (baselines.jsonl), archive-sN (archive.jsonl)"""
    mine = {}
    for line in open(a.rows):
        r = json.loads(line)
        k = (r["controller"], r["month"], r["launch"])
        mine.setdefault(k, []).append(r["hits"])
    theirs = {}
    for path in a.fleet3:
        for line in open(path):
            r = json.loads(line)
            theirs[(r["policy"], r["month"], r["launch"])] = r["visit_fraction"]
    common = sorted(set(mine) & set(theirs))
    worst = max((abs(float(np.mean(mine[k])) - theirs[k]) for k in common), default=None)
    controllers = sorted({k[0] for k in common})
    result = {"launches_compared": len(common), "controllers": controllers, "max_abs_diff": worst}
    print(json.dumps(result), flush=True)
    if not common or worst > 1e-9:
        raise SystemExit("gate failed: site rows differ from fleet3's rows")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="boundary behaviour of drift on every patch, both sources")
    c.add_argument("--data", type=Path, required=True)
    c.add_argument("--per-patch", type=int, default=8)
    c.add_argument("--out")
    c.add_argument("--no-strict", dest="strict", action="store_false")
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True, help="matched2's records (matched.npz, manifest.json)")
    t.add_argument("--source", required=True)
    t.add_argument("--valid", nargs="+", type=Path, required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--iterations", type=int, default=ft.FLEET_RL.iterations)
    t.add_argument("--envs", type=int, default=ft.FLEET_RL.envs)
    t.add_argument("--eval-every", type=int, default=50)
    t.add_argument("--valid-missions", type=int, default=128)
    t.add_argument("--no-strict", dest="strict", action="store_false", help="accept data other than matched2's (tests)")
    s = sub.add_parser("score")
    s.add_argument("--split", required=True, choices=("valid2021", "test2022"))
    s.add_argument("--manifest", help="test2022: station keeping's 384-launch manifest")
    s.add_argument("--valid", nargs="+", help="valid2021: the 12 ERA5 2021 records")
    s.add_argument("--policy", action="append", default=[], metavar="NAME=PATH")
    s.add_argument("--baselines", action="store_true")
    s.add_argument("--out", required=True)
    g = sub.add_parser("gate", help="site rows against fleet3's rows, launch by launch")
    g.add_argument("--rows", required=True)
    g.add_argument("--fleet3", nargs="+", required=True)
    a = parser.parse_args(argv)
    if a.command == "gate":
        return gate(a)
    if a.command == "check":
        return check(a)
    if a.command == "train":
        if a.strict and a.source not in SOURCES:
            parser.error(f"--source is one of {SOURCES}")
        return train(a)
    if (a.split == "test2022") != bool(a.manifest) or (a.split == "valid2021") != bool(a.valid):
        parser.error("test2022 takes --manifest, valid2021 takes --valid")
    return score(a, parser)


if __name__ == "__main__":
    main()
