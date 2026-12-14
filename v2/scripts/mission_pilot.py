"""Pilot of the two extra fleet missions, area coverage and targeted observation: drifting against one simple
steering rule on the same launches (v2/MISSIONS.md). Nothing is trained.

    python scripts/mission_pilot.py --wind synthetic --seeds 0-3
    python scripts/mission_pilot.py --wind test --seeds 0-31 --out results/missions_test.json
    python scripts/mission_pilot.py --wind /path/era5_tropics_2022-07_l18_1h.npz --seeds 0-31

Balloons move in the record's true wind by the simulator's own step (or BLE's balloon, --physics ble). The
steering rule predicts with the persistence forecast only.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import benchmark, physics, records  # noqa: E402
from balloongym import mission_scores as scores  # noqa: E402
from balloongym.sim.dynamics import State, clip, step  # noqa: E402
from balloongym.sim.wind import is_global  # noqa: E402
from balloongym.wind import Wind  # noqa: E402

TASKS = ("area", "targets")
CONTROLLERS = ("drift", "steer")
HEADLINE = {"area": "coverage", "targets": "visit_fraction"}


@dataclass(frozen=True)
class PilotConfig:
    """Every default here is an assumption of this pilot, not a benchmark decision"""

    episode_hours: float = 48.0
    step_minutes: float = 3.0  # flight step, also how often the scores sample positions
    decide_minutes: float = 60.0  # how often the steering rule picks each balloon's target altitude
    n_balloons: int = 4
    spread_km: float = 250.0  # balloons launch evenly on a ring this far from the region's centre
    lat_min: float = -10.0  # the region centre's latitude is drawn from here
    lat_max: float = 10.0
    climb_km_per_3h: float = 1.1  # kinematic climb and sink rate (the simulator's station-keeping rate)
    physics: str = "kinematic"  # or "ble"
    day_of_year: float = 181.0  # physics="ble" only: the day at the record's hour 0

    region_radius_km: float = 500.0  # both missions happen inside this disk
    cell_km: float = 25.0  # area coverage's grid
    area_footprint_km: float = 100.0  # what one balloon covers below it
    n_sites: int = 8
    target_footprint_km: float = 50.0  # how close a balloon must be to observe a site
    period_hours: float = 12.0  # each site opens once per period
    open_hours: float = 6.0

    lookahead_hours: float = 12.0  # the steering rule's horizon
    plan_step_minutes: float = 30.0  # its prediction step
    n_altitudes: int = 6  # candidate target altitudes across the band, besides staying put
    proximity_km: float = 200.0  # tie-break only: how fast closeness stops mattering
    proximity_weight: float = 0.01  # tie-break only; 0 turns it off
    planner_wind: str = "forecast"  # "truth" is an oracle diagnostic, not a baseline

    def check(self) -> None:
        def whole(a, b):
            return b > 0 and a / b >= 1 - 1e-6 and abs(a / b - round(a / b)) < 1e-6

        if not whole(self.decide_minutes, self.step_minutes) or not whole(self.episode_hours * 60, self.decide_minutes):
            raise ValueError("step_minutes must divide decide_minutes, and decide_minutes the episode")
        if not whole(self.lookahead_hours * 60, self.plan_step_minutes):
            raise ValueError("plan_step_minutes must divide lookahead_hours")
        if self.physics not in ("kinematic", "ble") or self.planner_wind not in ("forecast", "truth"):
            raise ValueError("physics is kinematic or ble; planner_wind is forecast or truth")
        if self.n_balloons < 1 or self.n_sites < 1 or self.n_altitudes < 2:
            raise ValueError("need at least 1 balloon, 1 site and 2 candidate altitudes")


class Launch(NamedTuple):
    """One seed's mission: both missions and both controllers fly the same one"""

    lat0: float
    lon0: float
    start: State  # (N,) each
    site_lat: np.ndarray
    site_lon: np.ndarray
    windows: np.ndarray  # (sites, windows, 2) hours after launch


def draw(seed: int, cfg: PilotConfig, wind: Wind) -> Launch:
    field = wind.truth
    hours, lat, lon = (np.asarray(a, float) for a in (field.hours, field.lat, field.lon))
    need = records.HISTORY_HOURS + cfg.episode_hours + records.MARGIN_HOURS
    if hours[-1] - hours[0] < need:
        raise ValueError(f"the record spans {hours[-1] - hours[0]:.0f} h; need {need:.0f} h so the forecast has history")
    reach = np.degrees(cfg.region_radius_km / scores.EARTH_RADIUS_KM)
    if cfg.lat_min - reach < lat[0] or cfg.lat_max + reach > lat[-1]:
        raise ValueError(f"the record's latitudes {lat[0]:g} to {lat[-1]:g} do not hold the region")

    rng = np.random.default_rng([int(seed), 0x4D15])
    lat0 = float(rng.uniform(cfg.lat_min, cfg.lat_max))
    if is_global(lon):
        lon0 = float(rng.uniform(0.0, 360.0))
    else:
        margin = reach / np.cos(np.radians(abs(lat0) + reach))
        if lon[-1] - lon[0] < 2 * margin:
            raise ValueError("the record's longitudes do not hold the region")
        lon0 = float(rng.uniform(lon[0] + margin, lon[-1] - margin))
    n = cfg.n_balloons
    bearing = rng.uniform(0, 2 * np.pi) + 2 * np.pi * np.arange(n) / n
    blat, blon = scores.offset(lat0, lon0, cfg.spread_km * np.sin(bearing), cfg.spread_km * np.cos(bearing))
    alt = rng.uniform(float(field.altitude_km[0]), float(field.altitude_km[-1]), n)
    t0 = records.start_hours(seed, cfg.episode_hours, hours)
    start = State(*(jnp.asarray(a, jnp.float32) for a in (blat, blon, alt, np.full(n, t0))))

    r = cfg.region_radius_km * np.sqrt(rng.uniform(size=cfg.n_sites))  # uniform in area
    a = rng.uniform(0, 2 * np.pi, cfg.n_sites)
    site_lat, site_lon = scores.offset(lat0, lon0, r * np.sin(a), r * np.cos(a))
    windows = scores.draw_windows(rng, cfg.n_sites, cfg.episode_hours, cfg.period_hours, cfg.open_hours)
    return Launch(lat0, lon0, start, site_lat, site_lon, windows)


@functools.partial(jax.jit, static_argnames=("n", "step_hours", "cap"))
def _predict(field, balloons: State, targets: jax.Array, *, n: int, step_hours: float, cap: float):
    """(N, C, n) lat and lon if each balloon headed for each of its candidate altitudes (N, C) in `field`"""

    def one(b: State, target):
        def move(s, _):
            s = clip(field, step(field, s, jnp.clip(target - s.altitude_km, -cap, cap), step_hours))
            return s, (s.lat, s.lon)

        return jax.lax.scan(move, b, None, length=n)[1]

    return jax.vmap(lambda b, t: jax.vmap(lambda one_t: one(b, one_t))(t))(balloons, targets)


@functools.partial(jax.jit, static_argnames=("n", "step_hours", "cap"))
def _fly(truth, balloons: State, targets: jax.Array, *, n: int, step_hours: float, cap: float):
    """n flight steps toward `targets` (N,) in the true wind: the balloons after, and (n, N) lat and lon"""

    def move(b, _):
        climb = jnp.clip(targets - b.altitude_km, -cap, cap)
        b = jax.vmap(lambda one, c: clip(truth, step(truth, one, c, step_hours)))(b, climb)
        return b, (b.lat, b.lon)

    return jax.lax.scan(move, balloons, None, length=n)


@functools.partial(jax.jit, static_argnames=("n", "step_hours", "day_of_year", "hold"))
def _fly_ble(truth, balloons: State, ph, targets: jax.Array, *, n: int, step_hours: float, day_of_year: float, hold: bool):
    """As _fly with BLE's balloon: up, stay or down toward the target; `hold` commands stay throughout"""
    act = jax.vmap(lambda one, p, a: physics.act(truth, one, p, a, step_hours, day_of_year))

    def move(carry, _):
        b, p = carry
        gap = targets - b.altitude_km
        action = jnp.where(gap > 0.05, physics.UP, jnp.where(gap < -0.05, physics.DOWN, physics.STAY))
        b, p = act(b, p, jnp.full_like(action, physics.STAY) if hold else action)
        return (b, p), (b.lat, b.lon, p.status)

    return jax.lax.scan(move, (balloons, ph), None, length=n)


def steer(task: str, cfg: PilotConfig, field, launch: Launch, balloons: State, now: float, seen: np.ndarray | None, cells) -> np.ndarray:
    """The simple steering rule: one greedy pass over the fleet. Each balloon in turn takes the target altitude
    whose predicted track adds the most to the mission score over the horizon, given what the others' current
    choices already give (so overlap earns nothing). `field` is the only wind it sees. Ties keep altitude."""
    plan_hours = cfg.plan_step_minutes / 60.0
    horizon = min(cfg.lookahead_hours, cfg.episode_hours - now)
    n = round(cfg.lookahead_hours / plan_hours)
    times = now + plan_hours * np.arange(1, n + 1)
    use = times <= now + max(horizon, plan_hours) + 1e-6
    alt = np.asarray(balloons.altitude_km, float)
    levels = np.linspace(float(field.altitude_km[0]), float(field.altitude_km[-1]), cfg.n_altitudes)
    targets = np.concatenate([alt[:, None], np.tile(levels, (len(alt), 1))], axis=1)  # (N, C); column 0 stays
    cap = cfg.climb_km_per_3h * plan_hours / 3.0
    lat, lon = _predict(field, balloons, jnp.asarray(targets, jnp.float32), n=n, step_hours=plan_hours, cap=cap)
    lat, lon, times = np.asarray(lat)[:, :, use], np.asarray(lon)[:, :, use], times[use]  # (N, C, H)
    N = len(alt)

    def near(distance_cos):  # 1 at a point, fading with distance beyond it
        km = scores.EARTH_RADIUS_KM * np.arccos(np.clip(distance_cos, -1.0, 1.0))
        return np.exp(-km / cfg.proximity_km)

    if task == "area":
        cover = scores.within(lat, lon, *cells, cfg.area_footprint_km)  # (N, C, H, cells)
        centre = scores.closeness(lat, lon, [launch.lat0], [launch.lon0])[..., 0]
        outside = np.maximum(scores.EARTH_RADIUS_KM * np.arccos(np.clip(centre, -1.0, 1.0)) - cfg.region_radius_km, 0.0)
        home = np.exp(-outside / cfg.proximity_km).max(axis=2)  # (N, C), 1 for any track touching the region
    else:
        windows = launch.windows
        is_open = (times[:, None, None] >= windows[None, :, :, 0]) & (times[:, None, None] < windows[None, :, :, 1])  # (H, S, K)
        close = scores.closeness(lat, lon, launch.site_lat, launch.site_lon)  # (N, C, H, S)
        hit = ((close >= np.cos(cfg.target_footprint_km / scores.EARTH_RADIUS_KM))[..., None] & is_open).any(axis=2)  # (N, C, S, K)
        pull = (near(close)[..., None] * is_open).max(axis=2)  # (N, C, S, K)

    choice = np.zeros(N, int)
    for i in range(N):
        others = [j for j in range(N) if j != i]
        if task == "area":
            taken = cover[others, choice[others]].any(axis=0) if others else np.zeros(cover.shape[2:], bool)
            gain = (cover[i] & ~taken).mean(axis=(1, 2)) + cfg.proximity_weight * home[i]
        else:
            taken = seen | hit[others, choice[others]].any(axis=0) if others else seen
            gain = (hit[i] & ~taken).sum(axis=(1, 2)) + cfg.proximity_weight * (pull[i] * ~taken).sum(axis=(1, 2))
        choice[i] = int(np.argmax(gain))
    return targets[np.arange(N), choice]


def fly(task: str, controller: str, cfg: PilotConfig, wind: Wind, launch: Launch) -> dict:
    """One episode. Returns lat, lon (steps, balloons), their hours after launch, the targets at each decision
    and, with BLE's balloon, how many balloons failed"""
    cfg.check()
    ble = cfg.physics == "ble"
    balloons, ph = physics.start_fleet(launch.start, cfg.day_of_year) if ble else (launch.start, None)
    per_block = round(cfg.decide_minutes / cfg.step_minutes)
    step_hours = cfg.step_minutes / 60.0
    cap = cfg.climb_km_per_3h * step_hours / 3.0
    cells = scores.region_cells(launch.lat0, launch.lon0, cfg.region_radius_km, cfg.cell_km) if task == "area" else None
    seen = np.zeros(launch.windows.shape[:2], bool) if task == "targets" else None
    lats, lons, all_targets, hours = [], [], [], []
    failed = np.zeros(cfg.n_balloons, bool)
    planner = wind.earlier if cfg.planner_wind == "forecast" else wind.truth

    for block in range(round(cfg.episode_hours * 60.0 / cfg.decide_minutes)):
        now = block * per_block * step_hours
        if controller == "steer":
            targets = steer(task, cfg, planner, launch, balloons, now, seen, cells)
        elif controller == "drift":
            targets = np.asarray(launch.start.altitude_km, float)  # never asks to move
        else:
            raise ValueError(f"controller is one of {CONTROLLERS}")
        goal = jnp.asarray(targets, jnp.float32)
        if ble:
            (balloons, ph), (lat, lon, status) = _fly_ble(wind.truth, balloons, ph, goal, n=per_block, step_hours=step_hours,
                                                          day_of_year=cfg.day_of_year, hold=controller == "drift")
            failed |= (np.asarray(status) != physics.OK).any(axis=0)
        else:
            balloons, (lat, lon) = _fly(wind.truth, balloons, goal, n=per_block, step_hours=step_hours, cap=cap)
        lat, lon = np.asarray(lat), np.asarray(lon)
        t = now + step_hours * np.arange(1, per_block + 1)
        if seen is not None:
            seen |= scores.slot_hits(lat, lon, t, launch.site_lat, launch.site_lon, launch.windows, cfg.target_footprint_km)
        lats.append(lat)
        lons.append(lon)
        hours.append(t)
        all_targets.append(targets)
    return {"lat": np.concatenate(lats), "lon": np.concatenate(lons), "hours": np.concatenate(hours),
            "targets": np.stack(all_targets), "failed": int(failed.sum())}


def score(task: str, cfg: PilotConfig, launch: Launch, flight: dict) -> dict:
    if task == "area":
        cells = scores.region_cells(launch.lat0, launch.lon0, cfg.region_radius_km, cfg.cell_km)
        return scores.area_score(flight["lat"], flight["lon"], *cells, cfg.area_footprint_km)
    return scores.targeted_score(flight["lat"], flight["lon"], flight["hours"], launch.site_lat, launch.site_lon, launch.windows,
                                 cfg.target_footprint_km)


def run(cfg: PilotConfig, wind: Wind, seeds, tasks=TASKS) -> dict:
    """Rows (one per task, seed and controller) and, per task, the paired steer minus drift on the headline score"""
    cfg.check()
    rows = []
    for seed in seeds:
        launch = draw(seed, cfg, wind)
        for task in tasks:
            for controller in CONTROLLERS:
                flight = fly(task, controller, cfg, wind, launch)
                rows.append({"task": task, "seed": int(seed), "controller": controller, "start_hours": float(launch.start.hours[0]),
                             "failed": flight["failed"], **score(task, cfg, launch, flight)})
    summary = {}
    for task in tasks:
        metric = HEADLINE[task]
        value = {c: np.array([r[metric] for r in rows if r["task"] == task and r["controller"] == c]) for c in CONTROLLERS}
        summary[task] = {"metric": metric, "drift": benchmark.summary(value["drift"]), "steer": benchmark.summary(value["steer"]),
                         "steer_minus_drift": benchmark.summary(value["steer"] - value["drift"])}
    return {"config": dataclasses.asdict(cfg), "rows": rows, "summary": summary}


def parse_seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += range(int(lo), int(hi or lo) + 1)
    return out


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wind", default="synthetic", help="synthetic, train, test, season, sweep, or a record .npz")
    p.add_argument("--task", default="both", choices=[*TASKS, "both"])
    p.add_argument("--seeds", default="0-3")
    p.add_argument("--out", help="write config, rows and summary as JSON")
    for f in dataclasses.fields(PilotConfig):
        p.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    args = p.parse_args(argv)
    values = {f.name: getattr(args, f.name) for f in dataclasses.fields(PilotConfig)}
    values["day_of_year"] = records.day_of_year(args.wind) or values["day_of_year"]
    cfg = PilotConfig(**values)
    wind, name, _ = records.open_wind("station_keeping", args.wind)  # the splits' tropical records
    seeds = parse_seeds(args.seeds)
    result = {"wind": name, **run(cfg, wind, seeds, TASKS if args.task == "both" else (args.task,))}
    print(f"wind {name}, {len(seeds)} launches, {cfg.physics} balloon, planner sees the {cfg.planner_wind}")
    for task, s in result["summary"].items():
        d = s["steer_minus_drift"]
        print(f"{task:8s} {s['metric']:15s} drift {s['drift']['mean']:.3f}  steer {s['steer']['mean']:.3f}  "
              f"paired difference {d['mean']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1))
        print(f"wrote {args.out}")
    return result


if __name__ == "__main__":
    main()
