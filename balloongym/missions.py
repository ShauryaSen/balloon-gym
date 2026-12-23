"""The two fleet tasks, area coverage and targeted observation: launches, the two reference controllers (drift and
steer), the scores, and the environment a policy flies in JAX.

    launch     draw(seed): a region centre between 10S and 10N, a ring of N balloons 250 km from it, sites and their
               open windows, a start hour (records.start_hours, as station keeping). Every controller flies the same.
               PilotConfig can fix any of these instead (centre, formation, launch, launch_hours, sites, windows).
    drift      every balloon holds its launch altitude.
    steer      every hour, each balloon in turn takes the target altitude whose predicted 12 h track (in the
               uncorrected 24 h persistence forecast) adds most to the score, given the others' choices.
    score      area coverage: the share of the region under the fleet's footprints, averaged over time.
               targeted observation: the share of (site, open window) slots some balloon saw. Both in float64 by
               balloongym.mission_scores, from the flown tracks.

The environment (make_env), in JAX:
    decision   every decide_minutes (60), each balloon picks a climb rate. It holds that rate for the block. The
               balloons fly the block in 3 min Euler steps of the true wind (the simulator's step and clip).
    reward     the block's exact increment of the headline score, so an episode's return equals the headline.
    sensing    after each block (or every measure_minutes along the flown track), every balloon reads truth minus
               forecast where it is. The fleet keeps one ring buffer of the latest `memory` readings, each with
               the balloon that took it.
    belief     the forecast (Mission.forecast) corrected by the readings the balloon may use (Mission.sharing:
               the fleet's, after latency_hours for the others'; its own; none) under the measured kernel at a
               fixed forecast-error scale (FORECAST_SIGMA_MS), as station keeping's. Each balloon gets the
               posterior mean and sd at every level of its column.
    vehicle    the kinematic balloon, or BLE's (PilotConfig.physics="ble"): the climb rate flown by physics'
               tracker every step, physics.FEATURES appended to each row, energy in the metrics, and the opt-in
               energy_weight, soc_floor and start_soc.
    observation, one row per balloon: altitude, time left, the vector to the region's centre and its length,
               the vectors to the other balloons, the belief column (mean / 20 m/s, sd / sigma), the latest
               reading's residual / 10 m/s, then per task:
                 area     the region's share covered now by the fleet, and by this balloon alone
                 targets  per site: the vector to it and its length, whether an unseen window is open, the time
                          to the next unseen opening / period, the time to the open window's close / open_hours
"""

from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from balloongym import mission_scores as scores
from balloongym import launches, physics, records
from balloongym import wind as winds
from balloongym.env import MEASURED_KERNEL
from balloongym.sim import rl, station_env
from balloongym.sim.belief import MeasuredKernel
from balloongym.sim.config import BalloonConfig
from balloongym.sim.dynamics import State, clip, step
from balloongym.sim.wind import WindField, is_global, wind_at
from balloongym.tasks import FORECAST_SIGMA_MS
from balloongym.wind import Wind

TASKS = ("area", "targets")
CONTROLLERS = ("drift", "steer")
HEADLINE = {"area": "coverage", "targets": "visit_fraction"}
FORMATIONS = ("ring", "colocated", "explicit")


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

    # explicit launches (balloongym.launches). Unset, each is drawn from the seed as above; set, it replaces only
    # its own part, and the rest are drawn as they would be by default
    centre: tuple[float, float] | None = None  # the region's centre (lat, lon); None draws it in lat_min..lat_max
    formation: str = "ring"  # "ring" (spread_km about launch_centre), "colocated" (all on launch_centre), "explicit" (launch)
    launch_centre: tuple[float, float] | None = None  # ring or colocated: the point launched about; None is the region's centre
    launch: tuple[tuple[float, float, float], ...] = ()  # formation "explicit": (lat, lon, altitude_km) per balloon
    launch_hours: float | None = None  # the start, on the record's hour axis; None draws it (records.start_hours)
    launch_utc: str = ""  # or the start in UTC (ISO 8601), with record_utc
    record_utc: str = ""  # the record's hour 0 in UTC (launches.hour_zero); a Wind carries no time origin
    sites: tuple[tuple[float, float], ...] = ()  # explicit sites (lat, lon), n_sites of them; () draws them in the region
    windows: tuple = ()  # explicit (open, close) hours after launch: ((o, c), ...) for every site, or one such per site

    def __post_init__(self):
        for name in ("centre", "launch_centre", "launch", "sites", "windows"):
            object.__setattr__(self, name, launches.as_tuple(getattr(self, name)))  # lists in, hashable tuples kept

    def site_windows(self) -> np.ndarray | None:
        """The explicit windows as (n_sites, windows, 2) hours after launch; None if drawn"""
        if not self.windows:
            return None
        if not all(isinstance(w, tuple) and w for w in self.windows):
            raise ValueError("windows is ((open, close), ...) for every site, or one such per site")
        per_site = isinstance(self.windows[0][0], tuple)
        rows = self.windows if per_site else (self.windows,) * self.n_sites
        if per_site and len(rows) != self.n_sites:
            raise ValueError(f"windows gives {len(rows)} sites' windows for n_sites={self.n_sites}")
        if len({len(r) for r in rows}) != 1 or not rows[0]:
            raise ValueError("every site needs the same number of windows, at least one (the slots form one array)")
        if any(len(w) != 2 for r in rows for w in r):
            raise ValueError("a window is (open, close) hours after launch")
        out = np.array(rows, float)
        if not (np.isfinite(out).all() and (out[..., 0] >= 0).all() and (out[..., 0] < out[..., 1]).all()
                and (out[..., 1] <= self.episode_hours).all()):
            raise ValueError(f"every window needs 0 <= open < close <= episode_hours ({self.episode_hours:g})")
        return out

    def check_launch(self) -> None:
        """Reject explicit launch settings that are malformed or ambiguous (the wind's own checks are draw's)"""
        if self.formation not in FORMATIONS:
            raise ValueError(f"formation is one of {FORMATIONS}, not {self.formation!r}")
        if self.centre is not None:
            launches.check_pair(self.centre, "centre")
        if self.formation == "explicit":
            if self.launch_centre is not None:
                raise ValueError("launch_centre places a ring or a colocated fleet; formation 'explicit' places each balloon by launch")
            if len(self.launch) != self.n_balloons:
                raise ValueError(f"launch gives {len(self.launch)} balloons for n_balloons={self.n_balloons}")
            for i, point in enumerate(self.launch):
                launches.check_triple(point, f"launch[{i}]")
        else:
            if self.launch:
                raise ValueError(f"launch positions are read only with formation='explicit', not {self.formation!r}")
            if self.launch_centre is not None:
                launches.check_pair(self.launch_centre, "launch_centre")
        launches.check_time(self.launch_hours, self.launch_utc, self.record_utc)
        if self.sites:
            if len(self.sites) != self.n_sites:
                raise ValueError(f"sites gives {len(self.sites)} sites for n_sites={self.n_sites}")
            for i, point in enumerate(self.sites):
                launches.check_pair(point, f"sites[{i}]")
        self.site_windows()

    def check(self) -> None:
        def whole(a, b):
            return b > 0 and a / b >= 1 - 1e-6 and abs(a / b - round(a / b)) < 1e-6

        if not whole(self.decide_minutes, self.step_minutes) or not whole(self.episode_hours * 60, self.decide_minutes):
            raise ValueError("step_minutes must divide decide_minutes, and decide_minutes the episode")
        if not whole(self.lookahead_hours * 60, self.plan_step_minutes):
            raise ValueError("plan_step_minutes must divide lookahead_hours")
        if self.physics not in ("kinematic", "ble"):
            raise ValueError("physics is kinematic or ble")
        if self.n_balloons < 1 or self.n_sites < 1 or self.n_altitudes < 2:
            raise ValueError("need at least 1 balloon, 1 site and 2 candidate altitudes")
        self.check_launch()


class Launch(NamedTuple):
    """One seed's mission: both missions and both controllers fly the same one"""

    lat0: float
    lon0: float
    start: State  # (N,) each
    site_lat: np.ndarray
    site_lon: np.ndarray
    windows: np.ndarray  # (sites, windows, 2) hours after launch


def draw(seed: int, cfg: PilotConfig, wind: Wind) -> Launch:
    """Launch seed's mission in `wind`: region centre, the balloons' ring and altitudes, sites, windows, start hour.
    Each part cfg fixes (centre, formation and launch, launch_hours or launch_utc, sites, windows) replaces the drawn
    one after it is checked against the record; the seed still draws every other part exactly as by default"""
    cfg.check_launch()
    field = wind.truth
    hours, lat, lon = (np.asarray(a, float) for a in (field.hours, field.lat, field.lon))
    need = records.HISTORY_HOURS + cfg.episode_hours + records.MARGIN_HOURS
    if hours[-1] - hours[0] < need:
        raise ValueError(f"the record spans {hours[-1] - hours[0]:.0f} h; need {need:.0f} h so the forecast has history")
    reach = np.degrees(cfg.region_radius_km / scores.EARTH_RADIUS_KM)
    if cfg.centre is None and (cfg.lat_min - reach < lat[0] or cfg.lat_max + reach > lat[-1]):
        raise ValueError(f"the record's latitudes {lat[0]:g} to {lat[-1]:g} do not hold the region")

    rng = np.random.default_rng([int(seed), 0x4D15])
    if cfg.centre is not None:
        rng.uniform(), rng.uniform()  # the two draws the centre replaces, so the rest of the seed's draw is unchanged
        lat0, lon0 = launches.region(*cfg.centre, cfg.region_radius_km, field, "centre")
    else:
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
    alt = rng.uniform(float(field.altitude_km[0]), float(field.altitude_km[-1]), n)
    if cfg.formation == "explicit":
        points = [launches.check_triple(p, f"launch[{i}]") for i, p in enumerate(cfg.launch)]
        blat, blon = (np.array(x) for x in zip(*[launches.place(la, lo, field, f"launch[{i}]") for i, (la, lo, _) in enumerate(points)]))
        alt = np.array([launches.check_altitude(al, field, f"launch[{i}]") for i, (_, _, al) in enumerate(points)])
    else:
        about = (lat0, lon0) if cfg.launch_centre is None else launches.place(*cfg.launch_centre, field, "launch_centre")
        if cfg.formation == "ring":
            blat, blon = scores.offset(*about, cfg.spread_km * np.sin(bearing), cfg.spread_km * np.cos(bearing))
        else:  # colocated
            blat, blon = np.full(n, about[0]), np.full(n, about[1])
        if cfg.centre is not None or cfg.launch_centre is not None or cfg.formation != "ring":
            for i in range(n):
                launches.place(blat[i], blon[i], field, f"balloon {i}'s launch")
    explicit = launches.start_hours(cfg.launch_hours, cfg.launch_utc, cfg.record_utc)
    if explicit is None:
        t0 = records.start_hours(seed, cfg.episode_hours, hours)
    else:
        t0 = launches.check_start(explicit, cfg.episode_hours, hours, "launch_utc" if cfg.launch_utc else "launch_hours")
    start = State(*(jnp.asarray(a, jnp.float32) for a in (blat, blon, alt, np.full(n, t0))))

    r = cfg.region_radius_km * np.sqrt(rng.uniform(size=cfg.n_sites))  # uniform in area
    a = rng.uniform(0, 2 * np.pi, cfg.n_sites)
    site_lat, site_lon = scores.offset(lat0, lon0, r * np.sin(a), r * np.cos(a))
    if cfg.sites:
        site_lat, site_lon = (np.array(x) for x in zip(*[launches.place(*p, field, f"sites[{i}]") for i, p in enumerate(cfg.sites)]))
    windows = cfg.site_windows()
    if windows is None:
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


@functools.partial(jax.jit, static_argnames=("n", "step_hours", "day_of_year", "hold", "soc_floor"))
def _fly_ble(truth, balloons: State, ph, targets: jax.Array, *, n: int, step_hours: float, day_of_year: float, hold: bool,
             soc_floor: float = 0.0):
    """As _fly with BLE's balloon: up, stay or down toward the target; `hold` commands stay throughout. Returns the
    balloons, their physics and the Wh each pump drew, then per step lat, lon, status, battery (Wh) and power pause"""
    act = jax.vmap(lambda one, p, a: physics.act_metered(truth, one, p, a, step_hours, day_of_year, soc_floor))

    def move(carry, _):
        b, p, wh = carry
        gap = targets - b.altitude_km
        action = jnp.where(gap > 0.05, physics.UP, jnp.where(gap < -0.05, physics.DOWN, physics.STAY))
        b, p, used = act(b, p, jnp.full_like(action, physics.STAY) if hold else action)
        return (b, p, wh + used), (b.lat, b.lon, p.status, p.battery_wh, p.paused)

    return jax.lax.scan(move, (balloons, ph, jnp.zeros_like(ph.battery_wh)), None, length=n)


def energy(start_wh, end_wh, pump_wh, battery_wh, status, paused, step_hours: float) -> dict:
    """A BLE flight's energy: Wh drawn by the pumps and net battery change (per balloon, averaged over the fleet), the
    lowest charge any balloon reached (fraction of capacity, sampled each step), the balloons whose control ended,
    and the balloon-hours flown failed and with the power layer holding the pump off. Per-step arrays are (steps, N)"""
    status = np.asarray(status)
    return {"pump_wh": float(np.mean(pump_wh)), "battery_change_wh": float(np.mean(np.asarray(end_wh) - np.asarray(start_wh))),
            "min_soc": float(min(np.min(start_wh), np.min(battery_wh)) / physics.BATTERY_WH), "failed": int((status[-1] != physics.OK).sum()),
            "failed_hours": float((status != physics.OK).sum() * step_hours), "paused_hours": float(np.asarray(paused).sum() * step_hours)}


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


def fly(task: str, controller: str, cfg: PilotConfig, wind: Wind, launch: Launch, *, forecast: WindField | None = None,
        soc_floor: float = 0.0, start_soc: float | None = None) -> dict:
    """One episode. Returns lat, lon (steps, balloons), their hours after launch, the targets at each decision
    and, with BLE's balloon, how many balloons failed and the flight's `energy`. Steer plans in `forecast` (default
    wind.earlier); the balloons fly the truth. soc_floor and start_soc as Mission's (BLE only)"""
    cfg.check()
    ble = cfg.physics == "ble"
    if not ble and (soc_floor > 0 or start_soc is not None):
        raise ValueError("soc_floor and start_soc need physics='ble'")
    balloons, ph = physics.start_fleet(launch.start, cfg.day_of_year) if ble else (launch.start, None)
    if ble and start_soc is not None:
        ph = ph._replace(battery_wh=jnp.full_like(ph.battery_wh, start_soc * physics.BATTERY_WH))
    start_wh = None if ph is None else np.asarray(ph.battery_wh, float)
    field = wind.earlier if forecast is None else forecast
    per_block = round(cfg.decide_minutes / cfg.step_minutes)
    step_hours = cfg.step_minutes / 60.0
    cap = cfg.climb_km_per_3h * step_hours / 3.0
    cells = scores.region_cells(launch.lat0, launch.lon0, cfg.region_radius_km, cfg.cell_km) if task == "area" else None
    seen = np.zeros(launch.windows.shape[:2], bool) if task == "targets" else None
    lats, lons, all_targets, hours, power = [], [], [], [], []
    pump_wh = np.zeros(cfg.n_balloons)

    for block in range(round(cfg.episode_hours * 60.0 / cfg.decide_minutes)):
        now = block * per_block * step_hours
        if controller == "steer":
            targets = steer(task, cfg, field, launch, balloons, now, seen, cells)
        elif controller == "drift":
            targets = np.asarray(launch.start.altitude_km, float)  # never asks to move
        else:
            raise ValueError(f"controller is one of {CONTROLLERS}")
        goal = jnp.asarray(targets, jnp.float32)
        if ble:
            (balloons, ph, used), (lat, lon, *state) = _fly_ble(wind.truth, balloons, ph, goal, n=per_block, step_hours=step_hours,
                                                                day_of_year=cfg.day_of_year, hold=controller == "drift", soc_floor=soc_floor)
            pump_wh += np.asarray(used, float)
            power.append([np.asarray(x) for x in state])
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
    out = {"lat": np.concatenate(lats), "lon": np.concatenate(lons), "hours": np.concatenate(hours), "targets": np.stack(all_targets), "failed": 0}
    if ble:
        status, battery, paused = (np.concatenate(x) for x in zip(*power))
        out.update(energy(start_wh, np.asarray(ph.battery_wh, float), pump_wh, battery, status, paused, step_hours))
    return out


def score(task: str, cfg: PilotConfig, launch: Launch, flight: dict) -> dict:
    """The task's scores of a flown flight (mission_scores, float64): area coverage's or targeted observation's metrics"""
    if task == "area":
        cells = scores.region_cells(launch.lat0, launch.lon0, cfg.region_radius_km, cfg.cell_km)
        return scores.area_score(flight["lat"], flight["lon"], *cells, cfg.area_footprint_km)
    return scores.targeted_score(flight["lat"], flight["lon"], flight["hours"], launch.site_lat, launch.site_lon, launch.windows,
                                 cfg.target_footprint_km)



METRICS = {"area": ("coverage", "ever_covered", "overlap"), "targets": ("visit_fraction", "visits", "sites_seen")}
ENERGY = ("pump_wh", "battery_change_wh", "min_soc", "failed_hours", "paused_hours")  # with BLE's balloon, besides "failed"
SIGMA_MS = FORECAST_SIGMA_MS
MEMORY = 48  # shared readings: 12 h of hourly readings from four balloons
ACTIONS = ("rate", "target")
FEATURES = ("base", "drift")
SHARING = ("fleet", "own", "none")
FORECASTS = ("given", "truth")
DRIFT_HOURS = (6.0, 12.0)  # "drift" features: forecast positions this far ahead, in half-hour Euler steps


@functools.lru_cache(maxsize=1)
def measured_kernel() -> MeasuredKernel:
    """The measured forecast-error kernel the belief uses (env.MEASURED_KERNEL)"""
    return MeasuredKernel.load(MEASURED_KERNEL)


@dataclass(frozen=True)
class Mission:
    """A fleet task, its mission (the pilot's settings) and the belief's fixed settings"""

    task: str
    cfg: PilotConfig = dataclasses.field(default_factory=PilotConfig)
    sigma_ms: float = SIGMA_MS
    memory: int = MEMORY
    action: str = "rate"  # "rate": climb rate cap * tanh(u); "target": a target altitude across the band, approached at cap
    features: str = "base"  # "drift" adds, per level, where the forecast carries the balloon in 6 h and 12 h at that level

    # information: what each balloon's controller may use
    sharing: str = "fleet"  # readings that correct a balloon's forecast: "fleet" (every balloon's), "own", "none" (forecast only)
    latency_hours: float = 0.0  # sharing="fleet": another balloon's reading is usable this long after it was taken
    measure_minutes: float | None = None  # a reading by every balloon each this many minutes of flight; None: one per decision
    forecast: str = "given"  # the forecast controllers see: "given" (wind.earlier; see wind.with_forecast), "truth" (diagnostic)

    # energy, physics="ble" only
    energy_weight: float = 0.0  # reward minus this per Wh the fleet's pumps draw (headline-score units per Wh)
    soc_floor: float = 0.0  # no pumping while a balloon's battery is below this fraction of its capacity
    start_soc: float | None = None  # the battery at launch, a fraction of capacity; None: BLE's 95%

    def check(self) -> Mission:
        if self.task not in TASKS:
            raise ValueError(f"task is one of {TASKS}, not {self.task!r}")
        self.cfg.check()
        if not (np.isfinite(self.sigma_ms) and self.sigma_ms > 0):
            raise ValueError("sigma_ms must be positive and finite")
        if self.action not in ACTIONS or self.features not in FEATURES:
            raise ValueError(f"action is one of {ACTIONS}, features one of {FEATURES}")
        if self.memory < self.cfg.n_balloons:
            raise ValueError("the reading buffer must hold at least one reading per balloon")
        if self.sharing not in SHARING or self.forecast not in FORECASTS:
            raise ValueError(f"sharing is one of {SHARING}, forecast one of {FORECASTS}")
        if not (np.isfinite(self.latency_hours) and self.latency_hours >= 0):
            raise ValueError("latency_hours must be non-negative and finite")
        if self.latency_hours > 0 and self.sharing != "fleet":
            raise ValueError("latency_hours delays other balloons' readings: it needs sharing='fleet'")
        if self.measure_minutes is not None:
            q = self.measure_minutes / self.cfg.step_minutes
            if not (np.isfinite(q) and q >= 1 - 1e-6 and abs(q - round(q)) < 1e-6):
                raise ValueError("measure_minutes must be a whole number of flight steps (step_minutes)")
        ble = self.cfg.physics == "ble"
        if not (np.isfinite(self.energy_weight) and self.energy_weight >= 0 and 0 <= self.soc_floor < 1):
            raise ValueError("energy_weight must be non-negative and finite, soc_floor in [0, 1)")
        if self.start_soc is not None and not 0 < self.start_soc <= 1:
            raise ValueError("start_soc is a fraction of the battery's capacity, in (0, 1]")
        if not ble and (self.energy_weight > 0 or self.soc_floor > 0 or self.start_soc is not None):
            raise ValueError("energy_weight, soc_floor and start_soc need physics='ble': the kinematic balloon has no battery")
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

    @property
    def ble(self) -> bool:
        return self.cfg.physics == "ble"


def seen_forecast(mission: Mission, wind: Wind) -> WindField:
    """The forecast `mission`'s controllers see in `wind`: wind.earlier, or the truth with forecast="truth" (a
    diagnostic of what the forecast costs, not a baseline). The balloons always fly wind.truth"""
    return wind.truth if mission.forecast == "truth" else wind.earlier


# --- launches ---------------------------------------------------------------------------------------------------


class Launches(NamedTuple):
    """draw's launches, stacked on a leading (P,) axis, with area coverage's cells"""

    lat0: jax.Array  # (P,)
    lon0: jax.Array
    start: State  # (P, N) each
    site_lat: jax.Array  # (P, S)
    site_lon: jax.Array
    windows: jax.Array  # (P, S, W, 2) hours after launch
    cell_lat: jax.Array  # (P, C)
    cell_lon: jax.Array


def draw_launches(mission: Mission, wind: winds.Wind, seeds) -> tuple[Launches, list]:
    """(stacked launches, a Launch per seed). Every task and controller flies these same launches"""
    cfg = mission.cfg
    drawn, rows = [], []
    for seed in seeds:
        launch = draw(int(seed), cfg, wind)
        cell_lat, cell_lon = scores.region_cells(launch.lat0, launch.lon0, cfg.region_radius_km, cfg.cell_km)
        drawn.append(launch)
        rows.append(Launches(launch.lat0, launch.lon0, launch.start, launch.site_lat, launch.site_lon, launch.windows, cell_lat, cell_lon))
    stacked = jax.tree.map(lambda *xs: jnp.stack([jnp.asarray(x, jnp.float32) for x in xs]), *rows)
    return stacked, drawn


def take(launches: Launches, index) -> Launches:
    """The launches at `index` of the stacked axis"""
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
    source: jax.Array  # (M,) the balloon that took each reading
    ph: object  # physics="ble": each balloon's physics.Physics (N,); else None
    pump_wh: jax.Array  # (N,) Wh each balloon's pump has drawn
    low_soc: jax.Array  # the lowest battery charge any balloon has had, a fraction of capacity (1 without a battery)
    failed_hours: jax.Array  # balloon-hours flown with control ended (burst, zero pressure, flat battery)
    paused_hours: jax.Array  # balloon-hours with the power layer holding the pump off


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
    """Env(reset, advance, metrics, obs_size): the task's environment as pure JAX functions (the module docstring lists the observation)"""
    m = mission.check()
    cfg, n = m.cfg, m.cfg.n_balloons
    belief = station_env.EnvConfig(BalloonConfig(), measured_kernel(), sigma=m.sigma_ms, memory=m.memory)
    region = cfg.region_radius_km
    day = cfg.day_of_year

    def sense(truth: WindField, forecast: WindField, s: FleetState) -> FleetState:
        b = s.balloons
        at = lambda f: jax.vmap(lambda la, lo, al, h: wind_at(f, la, lo, al, h))(b.lat, b.lon, b.altitude_km, b.hours)
        residual = at(truth) - at(forecast)
        slots = (s.count + jnp.arange(n)) % m.memory
        put = lambda buffer, value: buffer.at[slots].set(value)
        return s._replace(lat=put(s.lat, b.lat), lon=put(s.lon, b.lon), altitude_km=put(s.altitude_km, b.altitude_km),
                          hours=put(s.hours, b.hours), residual=put(s.residual, residual), count=s.count + n, last=residual,
                          source=put(s.source, jnp.arange(n)))

    def sense_along(truth: WindField, forecast: WindField, s: FleetState, track: State, first: jax.Array) -> FleetState:
        """measure_minutes: every balloon reads at each step of `track` (per_block, N) that falls on the cadence;
        `first` is the flight steps flown before the track"""
        every = round(m.measure_minutes / cfg.step_minutes)

        def one(s, x):
            b, j = x
            read = sense(truth, forecast, s._replace(balloons=b))._replace(balloons=s.balloons)
            return jax.tree.map(lambda new, old: jnp.where(j % every == 0, new, old), read, s), None

        return jax.lax.scan(one, s, (track, first + jnp.arange(1, m.per_block + 1)))[0]

    def permitted(s: FleetState, i, now) -> tuple[tuple, jax.Array]:
        """The reading buffer as balloon i may use it at hour `now`: its permitted readings moved to the front, in
        order, and how many there are (station_env._column takes the first `count` as the real ones)"""
        buffers = (s.lat, s.lon, s.altitude_km, s.hours, s.residual)
        if m.sharing == "fleet" and m.latency_hours == 0:
            return buffers, s.count
        filled = jnp.arange(m.memory) < jnp.minimum(s.count, m.memory)
        if m.sharing == "none":
            allowed = jnp.zeros(m.memory, bool)
        else:
            allowed = filled & (s.source == i)
            if m.sharing == "fleet":
                allowed = allowed | (filled & (s.hours <= now - m.latency_hours + 1e-3))
        order = jnp.argsort(~allowed, stable=True)
        return tuple(a[order] for a in buffers), allowed.sum()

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
            (lat, lon, altitude_km, hours, residual), count = permitted(s, i, one.hours)
            e = station_env.EnvState(one, jnp.float32(0), jnp.float32(0), s.move, jnp.array(station_env.STAY), lat, lon,
                                     altitude_km, hours, residual, count)
            return station_env._column(belief, forecast, e)

        mean, sd = jax.vmap(column)(jnp.arange(n))  # (N, L, 2), (N, L)
        altitude = (2.0 * b.altitude_km - levels[0] - levels[-1]) / (levels[-1] - levels[0])
        left = jnp.full(n, 1.0 - s.move / m.n_decisions)
        centre = rl._offset(b.lat, b.lon, launch.lat0, launch.lon0) / region  # (N, 2) toward the region's centre
        pair = jax.vmap(lambda la, lo: rl._offset(la, lo, b.lat, b.lon))(b.lat, b.lon) / region  # (N, N, 2) i to j
        rotate = (jnp.arange(n)[:, None] + jnp.arange(1, n)[None]) % n  # balloon i sees i+1, ..., i+N-1
        others = jnp.take_along_axis(pair, rotate[:, :, None], axis=1).reshape(n, 2 * (n - 1))
        last = jnp.zeros_like(s.last) if m.sharing == "none" else s.last
        parts = [altitude[:, None], left[:, None], centre, jnp.linalg.norm(centre, axis=1, keepdims=True), others,
                 mean.reshape(n, -1) / 20.0, sd, last / 10.0]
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
        if m.ble:
            parts.append(physics.features(s.ph, b, day))
        return jnp.concatenate(parts, axis=1).astype(jnp.float32)

    def reset(truth: WindField, forecast: WindField, launch: Launches):
        z = jnp.zeros(m.memory, jnp.float32)
        c, (sites, windows) = launch.cell_lat.shape[0], launch.windows.shape[:2]
        balloons, ph, low = launch.start, None, jnp.float32(1.0)
        if m.ble:
            balloons, ph = physics.start_fleet(launch.start, day)
            if m.start_soc is not None:
                ph = ph._replace(battery_wh=jnp.full_like(ph.battery_wh, m.start_soc * physics.BATTERY_WH))
            low = jnp.min(ph.battery_wh) / physics.BATTERY_WH
        s = FleetState(balloons, z, z, z, z, jnp.zeros((m.memory, 2), jnp.float32), jnp.array(0), jnp.zeros((n, 2), jnp.float32),
                       jnp.array(0), jnp.array(0), jnp.array(0), jnp.zeros(c, bool), jnp.zeros((sites, windows), bool),
                       jnp.full(m.memory, -1), ph, jnp.zeros(n, jnp.float32), low, jnp.float32(0), jnp.float32(0))
        s = sense(truth, forecast, s)
        return observe(forecast, launch, s), s

    def fly(truth: WindField, balloons: State, rate: jax.Array):
        climb = rate * m.step_hours

        def move(b, _):
            b = jax.vmap(lambda one, k: clip(truth, step(truth, one, k, m.step_hours)))(b, climb)
            return b, b

        return jax.lax.scan(move, balloons, None, length=m.per_block)

    def fly_ble(truth: WindField, balloons: State, ph, rate: jax.Array):
        """The block with BLE's balloon: each 3 min step, the tracker (physics.climb) heads for where the kinematic
        balloon would be at the step's end (the block's start altitude plus rate times the time flown, held inside
        the record's levels), with steer's 50 m dead band, so a balloon asked to hold floats without pumping until
        it strays; returns the balloons, their physics, each pump's Wh and per step the State, status, battery and
        power pause"""
        levels = truth.altitude_km
        start = balloons.altitude_km
        go = jax.vmap(lambda b, p, c: physics.climb_metered(truth, b, p, c, m.step_hours, day, m.soc_floor, physics.DEADBAND_KM[1]))

        def move(carry, k):
            b, p, wh = carry
            target = jnp.clip(start + rate * m.step_hours * k, levels[0], levels[-1])
            b, p, used = go(b, p, target - b.altitude_km)
            return (b, p, wh + used), (b, p.status, p.battery_wh, p.paused)

        (b, p, wh), track = jax.lax.scan(move, (balloons, ph, jnp.zeros(n, jnp.float32)), jnp.arange(1, m.per_block + 1))
        return b, p, wh, track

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
        rate = jnp.clip(rate, -m.rate_cap, m.rate_cap)
        if m.ble:
            balloons, ph, wh, (track, status, battery, paused) = fly_ble(truth, s.balloons, s.ph, rate)
            s = s._replace(ph=ph, pump_wh=s.pump_wh + wh, low_soc=jnp.minimum(s.low_soc, battery.min() / physics.BATTERY_WH),
                           failed_hours=s.failed_hours + (status != physics.OK).sum() * m.step_hours,
                           paused_hours=s.paused_hours + paused.sum() * m.step_hours)
        else:
            balloons, track = fly(truth, s.balloons, rate)
        lat, lon = track.lat, track.lon
        t = m.decide_hours * s.move + m.step_hours * jnp.arange(1, m.per_block + 1)
        s, reward = account(launch, s, lat, lon, t)
        if m.ble and m.energy_weight > 0:
            reward = reward - m.energy_weight * wh.sum()
        first = s.move * m.per_block
        s = s._replace(balloons=balloons, move=s.move + 1)
        s = sense(truth, forecast, s) if m.measure_minutes is None else sense_along(truth, forecast, s, track, first)
        return observe(forecast, launch, s), s, reward, (lat, lon)

    def metrics(launch: Launches, s: FleetState) -> dict:
        if m.task == "area":
            total = m.samples * launch.cell_lat.shape[0]
            out = {"coverage": s.covered / total, "ever_covered": s.ever.mean(), "overlap": s.overlap / total}
        else:
            out = {"visit_fraction": s.seen.mean(), "visits": s.seen.sum(), "sites_seen": s.seen.any(1).mean()}
        if m.ble:
            start_wh = physics.START_SOC * physics.BATTERY_WH if m.start_soc is None else m.start_soc * physics.BATTERY_WH
            out.update(pump_wh=s.pump_wh.mean(), battery_change_wh=(s.ph.battery_wh - start_wh).mean(), min_soc=s.low_soc,
                       failed=(s.ph.status != physics.OK).sum(), failed_hours=s.failed_hours, paused_hours=s.paused_hours)
        return out

    def obs_size(levels: int) -> int:
        extra = 2 if m.task == "area" else 6 * cfg.n_sites
        drifts = 2 * len(DRIFT_HOURS) * levels if m.features == "drift" else 0
        return 5 + 2 * (n - 1) + 3 * levels + 2 + extra + drifts + (physics.FEATURES if m.ble else 0)

    return Env(reset, advance, metrics, obs_size)


# --- policies ---------------------------------------------------------------------------------------------------


def rate(mission: Mission, u: jax.Array, altitude_km: jax.Array, levels: jax.Array) -> jax.Array:
    """The hour's climb rate (km/h) for pre-squash action u: cap * tanh(u), or with action "target" the rate toward
    the altitude tanh(u) picks across the record's band (steer's action space, without its planner)"""
    if mission.action == "rate":
        return mission.rate_cap * jnp.tanh(u)
    target = levels[0] + (levels[-1] - levels[0]) * (jnp.tanh(u) + 1.0) / 2.0
    return jnp.clip((target - altitude_km) / mission.decide_hours, -mission.rate_cap, mission.rate_cap)


def ppo_rates(mission: Mission, params, obs: jax.Array, altitude_km: jax.Array, levels: jax.Array) -> jax.Array:
    """Each balloon's climb rate (km/h) from a fleet PPO policy's mean action; params=None gives zero (drift)"""
    u = jnp.zeros(obs.shape[0]) if params is None else rl.policy(params, obs)[0]
    return rate(mission, u, altitude_km, levels)


@functools.cache
def make_evaluate(mission: Mission, act=ppo_rates):
    """evaluate(params, truth, forecast, launches) -> (metrics per launch, lat, lon (P, samples, N)), each balloon
    climbing at act(mission, params, obs, altitude_km, levels) km/h. One compilation per record shape and launch count"""
    env = make_env(mission)

    def one(params, truth, forecast, launch):
        obs, s = env.reset(truth, forecast, launch)

        def body(carry, _):
            obs, s = carry
            obs, s, reward, track = env.advance(truth, forecast, launch, s, act(mission, params, obs, s.balloons.altitude_km, forecast.altitude_km))
            return (obs, s), (reward, track)

        (_, s), (reward, (lat, lon)) = jax.lax.scan(body, (obs, s), None, length=mission.n_decisions)
        values = env.metrics(launch, s)
        values["return"] = reward.sum()
        return values, lat.reshape(-1, lat.shape[-1]), lon.reshape(-1, lon.shape[-1])

    return jax.jit(jax.vmap(one, in_axes=(None, None, None, 0)))


@functools.cache
def policy_rates(policy):
    """make_evaluate's `act` for policy(obs (balloons, features)) -> a climb per balloon in [-1, 1] of the rate cap"""
    return lambda mission, params, obs, altitude_km, levels: mission.rate_cap * jnp.clip(jnp.broadcast_to(policy(obs), obs.shape[:1]), -1.0, 1.0)


def flights(mission: Mission, wind: Wind, controller, seeds, params=None) -> tuple[list[Launch], list[dict]]:
    """(each seed's Launch, its flight {lat, lon (samples, balloons), hours after launch}) flown in the true wind by
    "drift", "steer", "ppo" (a fleet PPO policy, params=) or a policy function (policy_rates). Every controller sees
    seen_forecast(mission, wind). With BLE's balloon each flight also carries `energy`'s metrics"""
    mission.check()
    launches, drawn = draw_launches(mission, wind, seeds)
    forecast = seen_forecast(mission, wind)
    if controller in CONTROLLERS:
        return drawn, [fly(mission.task, controller, mission.cfg, wind, d, forecast=forecast, soc_floor=mission.soc_floor,
                           start_soc=mission.start_soc) for d in drawn]
    if controller != "ppo" and not callable(controller):
        raise ValueError(f"no controller {controller!r} on {mission.task}: one of {(*CONTROLLERS, 'ppo')} or a policy function")
    flight = make_evaluate(mission) if controller == "ppo" else make_evaluate(mission, policy_rates(controller))
    values, lat, lon = flight(params, wind.truth, forecast, launches)
    hours = mission.step_hours * np.arange(1, mission.samples + 1)
    out = [{"lat": np.asarray(lat[i], float), "lon": np.asarray(lon[i], float), "hours": hours} for i in range(len(drawn))]
    if mission.ble:
        for i, flown in enumerate(out):
            flown.update({k: float(values[k][i]) for k in ENERGY})
            flown["failed"] = int(values["failed"][i])
    return drawn, out


def save_params(path: Path, params: dict) -> None:
    """Write a fleet PPO policy's weights to an .npz, atomically; returns nothing"""
    flat = {"log_std": np.asarray(params["log_std"])}
    for net in ("pi", "v"):
        for i, layer in enumerate(params[net]):
            flat[f"{net}_{i}_w"], flat[f"{net}_{i}_b"] = np.asarray(layer["w"]), np.asarray(layer["b"])
    tmp = path.with_name("." + path.name)
    np.savez(tmp, **flat)
    tmp.replace(path)


def load_params(path) -> dict:
    """A fleet PPO policy's weights {pi, v, log_std} from save_params's .npz"""
    with np.load(path) as f:
        def net(name):
            layers, i = [], 0
            while f"{name}_{i}_w" in f.files:
                layers.append({"w": jnp.asarray(f[f"{name}_{i}_w"]), "b": jnp.asarray(f[f"{name}_{i}_b"])})
                i += 1
            return layers

        return {"pi": net("pi"), "v": net("v"), "log_std": jnp.asarray(f["log_std"])}


