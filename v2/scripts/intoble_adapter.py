"""A BalloonGym-trained station-keeping policy as a BLE agent (paper/benchmark/into_ble.md, part B).

NumPy only, so it runs in BLE's own venv (Python 3.9, jax 0.3) next to BLE's unmodified source. It rebuilds, each
step, the observation BalloonGym's StationEnv gives its policy (balloongym.sim.station_env.observe, plus
balloongym.physics.features for a policy trained with BLE's balloon) and runs the trained QR-DQN network
(balloongym.sim.qrdqn.act).

What it reads from BLE, and only this (all of it is what BLE's own feature constructor reads, or less):
    balloon state      x, y (m from the station), pressure, battery charge and capacity, superpressure, time
                       elapsed, and BLE's own solar elevation at the balloon (BLE's solar calculator) for day/night
    wind at balloon    arena.get_measurements().wind_at_balloon: the wind the balloon measures where it is
    forecast           the arena's forecast (BLE's PerciatelliFeatureConstructor is built on the same object) at the
                       balloon's x, y and time, on the policy's levels
Not read: the true wind anywhere but at the balloon, the noise model, future times, BLE's atmosphere object.

Coordinates as in training (scripts/intoble_train.py, transfer_ble.py): the station at 0 N 180 E, x east and y
north in km mapped to degrees at 111.19 km per degree; altitude = the height of BLE's pressure in physics.py's
atmosphere (the midpoint of BLE's two lapse rates). Level k of the policy's column is the forecast at the pressure
of the level's height in that atmosphere. Actions: BalloonGym UP 0 / STAY 1 / DOWN 2 = BLE UP 2 / STAY 1 / DOWN 0.
"""
from __future__ import annotations

import json
import math

import numpy as np

EARTH_RADIUS_KM = 6371.0
KM_PER_DEG = math.radians(1.0) * EARTH_RADIUS_KM
STATION_LAT, STATION_LON = 0.0, 180.0
BATTERY_WH, SP_MAX, MIN_SOLAR_EL = 3058.56, 2380.0, -4.242
UP, STAY, DOWN = 0, 1, 2

# physics.py's atmosphere (BLE's standard atmosphere at the midpoint of its two lapse-rate profiles)
_G, _R, _M_AIR = 9.80665, 8.3144621, 0.028964922481160
_R_AIR = _R / _M_AIR
_H = np.array([-610.0, 17000.0, 21000.0, 32000.0, 47000.0, 51000.0, 71000.0, 85000.0])
_LAPSE = 0.5 * (np.array([-0.007, 0.006, 0.001, 0.0028, 0.0, -0.0028, -0.002]) + np.array([-0.0058, 0.005, 0.001, 0.0028, 0.0, -0.0028, -0.002]))


def _bases():
    t, p = [300.0], [108870.8213]
    for i, lapse in enumerate(_LAPSE):
        dh = _H[i + 1] - _H[i]
        top = t[-1] + lapse * dh
        p.append(p[-1] * (top / t[-1]) ** (-_G / (_R_AIR * lapse)) if lapse != 0 else p[-1] * np.exp(-_G * dh / (_R_AIR * t[-1])))
        t.append(top)
    return np.array(t), np.array(p)


_T, _P = _bases()


def height_at_pressure(p: float) -> float:
    i = int(np.clip(np.sum(_P >= p) - 1, 0, len(_LAPSE) - 1))
    lapse, t0, p0, h0 = _LAPSE[i], _T[i], _P[i], _H[i]
    if lapse == 0:
        return -_R_AIR * t0 / _G * math.log(p / p0) + h0
    return ((p / p0) ** (-_R_AIR * lapse / _G) - 1.0) * t0 / lapse + h0


def pressure_at_height(h: float) -> float:
    i = int(np.clip(np.searchsorted(_H, h) - 1, 0, len(_LAPSE) - 1))
    lapse, t0, p0, h0 = _LAPSE[i], _T[i], _P[i], _H[i]
    if lapse == 0:
        return p0 * math.exp(-_G * (h - h0) / (_R_AIR * t0))
    return p0 * ((t0 + lapse * (h - h0)) / t0) ** (-_G / (_R_AIR * lapse))


# --- balloongym.sim.belief's measured kernel and station_env.observe, in NumPy --------------------------------------


def _matern32(r):
    return (1 + math.sqrt(3.0) * r) * np.exp(-math.sqrt(3.0) * r)


def _matern(nu, r):
    if nu == 0.5:
        return np.exp(-r)
    if nu == 1.5:
        return _matern32(r)
    return (1 + math.sqrt(5.0) * r + 5 * r**2 / 3) * np.exp(-math.sqrt(5.0) * r)


def _level_weights(levels_km, z):
    z = np.asarray(z, float)
    n = len(levels_km)
    i = np.clip(np.searchsorted(levels_km, z, side="right") - 1, 0, n - 2)
    w = np.clip((z - levels_km[i]) / (levels_km[i + 1] - levels_km[i]), 0.0, 1.0)
    j = np.arange(n)
    return (j == i[..., None]) * (1 - w)[..., None] + (j == (i + 1)[..., None]) * w[..., None]


def _sideways(k, lat1, lon1, lat2, lon2):
    x1, y1 = EARTH_RADIUS_KM * np.radians(lon1), EARTH_RADIUS_KM * np.radians(lat1)
    x2, y2 = EARTH_RADIUS_KM * np.radians(lon2), EARTH_RADIUS_KM * np.radians(lat2)
    c = 2 * math.pi * EARTH_RADIUS_KM
    dx = (x2 - x1 + c / 2) % c - c / 2
    return _matern(k["nu"], np.sqrt((dx / k["east_km"]) ** 2 + ((y2 - y1) / k["north_km"]) ** 2))


def distance_km(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    h = math.sin((phi2 - phi1) / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(h + 1e-12))


class Observer:
    """BalloonGym's station-keeping observation for one balloon, fed step by step.

    levels_km: the policy's level grid (bottom to top); kernel: the measured kernel's JSON; sigma: the correction
    scale the policy was trained with; physics_features: append battery, superpressure, day (BLE-balloon policies).
    Defaults are station_config's at 3 min: a reading every 6 steps, the latest 48, reading noise 0.5 m/s."""

    def __init__(self, levels_km, kernel, sigma, physics_features, thin=6, memory=48, reading_noise=0.5, station=(STATION_LAT, STATION_LON)):
        self.levels = np.asarray(levels_km, float)
        self.k = kernel
        self.k_levels = np.asarray(kernel["levels_km"], float)
        self.k_matrix = np.asarray(kernel["level_matrix"], float)
        self.sigma, self.physics, self.thin, self.memory, self.noise = float(sigma), bool(physics_features), thin, memory, reading_noise
        self.station = station
        self.level_pa = np.array([pressure_at_height(1000.0 * z) for z in self.levels])  # where each level is, in BLE

    def reset(self):
        m = self.memory
        self.move, self.last, self.count = 0, STAY, 0
        self.buf = {k: np.zeros(m) for k in ("lat", "lon", "alt", "hours")}
        self.residual = np.zeros((m, 2))

    def record(self, lat, lon, alt_km, hours, reading, action):
        """station_env.env_step's lines after the move: the reading (truth - forecast at the balloon) into the buffer"""
        if self.move % self.thin == 0:
            i = self.count % self.memory
            self.buf["lat"][i], self.buf["lon"][i], self.buf["alt"][i], self.buf["hours"][i] = lat, lon, alt_km, hours
            self.residual[i] = reading
            self.count += 1
        self.move += 1
        self.last = action

    def column(self, lat, lon, hours, prior):
        """The belief's mean (L, 2) and sd / sigma (L,) at every level at the balloon (station_env._column)"""
        k, s2 = self.k, self.sigma**2
        real = np.arange(self.memory) < min(self.count, self.memory)
        wr = _level_weights(self.k_levels, self.buf["alt"])
        side = _sideways(k, self.buf["lat"][:, None], self.buf["lon"][:, None], self.buf["lat"][None], self.buf["lon"][None])
        time = _matern32(np.abs(self.buf["hours"][:, None] - self.buf["hours"][None]) / k["hours"])
        K = s2 * side * (wr @ self.k_matrix @ wr.T) * time
        K = np.where(real[:, None] & real[None], K, 0.0) + np.diag(np.where(real, self.noise**2, 1.0))
        wq = _level_weights(self.k_levels, self.levels)
        kq = s2 * (wq @ self.k_matrix @ wr.T) * _sideways(k, lat, lon, self.buf["lat"], self.buf["lon"])[None] \
            * _matern32(np.abs(hours - self.buf["hours"]) / k["hours"])[None]
        kq = np.where(real[None], kq, 0.0)
        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, np.where(real[:, None], self.residual, 0.0)))
        mean = prior + kq @ alpha
        v = np.linalg.solve(L, kq.T)
        variance = np.clip(s2 - np.sum(v * v, axis=0), 0.0, None)
        return mean, np.sqrt(variance) / self.sigma

    def observe(self, lat, lon, alt_km, hours, prior, battery_wh=None, superpressure=None, day=None):
        """prior (L, 2): the forecast at every level at the balloon. Returns the policy's observation (float32)"""
        levels, n = self.levels, len(self.levels)
        slat, slon = self.station
        east = EARTH_RADIUS_KM * math.radians((slon - lon + 180.0) % 360.0 - 180.0) * math.cos(math.radians(lat))
        north = EARTH_RADIUS_KM * math.radians(slat - lat)
        d = distance_km(lat, lon, slat, slon)
        heading = math.atan2(east, north)
        ambient = np.array([(alt_km - levels[0]) / (levels[-1] - levels[0]), math.sin(heading), math.cos(heading), d / (d + 250.0),
                            self.last == UP, self.last == STAY, self.last == DOWN], float)
        mean, sd = self.column(lat, lon, hours, prior)
        to_station = np.array([east, north]) / (d + 1e-6)
        speed = np.linalg.norm(mean, axis=1)
        cos_error = np.clip(mean @ to_station / (speed + 1e-6), -1.0, 1.0)
        angle = (0.0 if d < 1e-3 else 1.0) * np.arccos(cos_error) / math.pi
        per_level = np.stack([sd, angle, speed / (speed + 30.0)], axis=1)
        here = int(np.argmin(np.abs(levels - alt_km)))
        pad = np.tile(np.array([0.0, 1.0, 1.0]), (n - 1, 1))
        window = np.concatenate([pad, per_level, pad])[here:here + 2 * n - 1]
        parts = [ambient, window.reshape(-1)]
        if self.physics:
            parts.append(np.array([battery_wh / BATTERY_WH, superpressure / SP_MAX, float(day)]))
        return np.concatenate(parts).astype(np.float32)


class Network:
    """balloongym.sim.qrdqn.act: ReLU MLP, 3 actions x 51 quantiles, the arg max of the quantiles' mean"""

    def __init__(self, path, atoms=51):
        with np.load(path) as f:
            n = 1 + max(int(k.split("_")[0]) for k in f.files)
            self.layers = [(np.asarray(f[f"{i}_0"], np.float32), np.asarray(f[f"{i}_1"], np.float32)) for i in range(n)]
        self.atoms = atoms
        self.n_in = self.layers[0][0].shape[0]

    def act(self, obs):
        x = obs.astype(np.float32)
        for w, b in self.layers[:-1]:
            x = np.maximum(x @ w + b, 0.0)
        w, b = self.layers[-1]
        q = (x @ w + b).reshape(3, self.atoms).mean(-1)
        return int(np.argmax(q))


def to_ble(action: int) -> int:
    """BalloonGym's UP 0 / STAY 1 / DOWN 2 as BLE's AltitudeControlCommand (DOWN 0, STAY 1, UP 2)"""
    return 2 - int(action)


def from_ble(command: int) -> int:
    return 2 - int(command)


def make_agent_class(base_agent):
    """A subclass of BLE's agents.agent.Agent (passed in, so this module imports nothing of BLE). bind(env) before
    begin_episode: the agent reads the arena's state, measurement and forecast as listed at the top of this file"""

    class BalloonGymAgent(base_agent.Agent):
        def __init__(self, num_actions, observation_shape, policy=None, observer=None, log=None):
            super().__init__(num_actions, observation_shape)
            self.policy, self.observer, self.env, self.log = policy, observer, None, log

        def get_name(self):
            return "balloongym"

        def bind(self, env):
            self.env = env

        def _inputs(self):
            """Everything the adapter reads from BLE this step"""
            from balloon_learning_environment.env.balloon import solar  # BLE's own sun, as its feature constructor
            m = self.env.arena.get_measurements()
            b = m.balloon_observation
            x_km, y_km = b.x.km, b.y.km
            hours = b.time_elapsed.total_seconds() / 3600.0
            el = solar.solar_calculator(b.latlng, b.date_time)[0]
            ob = self.observer
            col = self.env.arena._wind_field.get_forecast_column(b.x, b.y, list(ob.level_pa), b.time_elapsed)
            prior = np.array([[w.u.meters_per_second, w.v.meters_per_second] for w in col])
            alt = height_at_pressure(b.pressure) / 1000.0
            # the forecast at the balloon, as training reads it: the column interpolated in height at the balloon
            fu = np.interp(alt, ob.levels, prior[:, 0])
            fv = np.interp(alt, ob.levels, prior[:, 1])
            meas = np.array([m.wind_at_balloon.u.meters_per_second, m.wind_at_balloon.v.meters_per_second])
            f32 = lambda v: float(np.float32(v))  # positions as BalloonGym holds them (float32: 1.7 m at 180 E)
            return dict(lat=f32(y_km / KM_PER_DEG + STATION_LAT), lon=f32(STATION_LON + x_km / KM_PER_DEG), alt=f32(alt),
                        hours=f32(hours), prior=prior, reading=meas - np.array([fu, fv]), battery=float(b.battery_charge.watt_hours),
                        sp=float(b.superpressure), day=bool(el > MIN_SOLAR_EL), x_km=float(x_km), y_km=float(y_km),
                        pressure=float(b.pressure), measured=meas, solar_el=float(el))

        def _act(self, first):
            z = self._inputs()
            ob = self.observer
            if not first:
                ob.record(z["lat"], z["lon"], z["alt"], z["hours"], z["reading"], self._last)
            obs = ob.observe(z["lat"], z["lon"], z["alt"], z["hours"], z["prior"], z["battery"], z["sp"], z["day"])
            a = self.policy.act(obs[:self.policy.n_in])
            if self.log is not None:
                self.log.append({**{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in z.items()}, "obs": obs.tolist(), "action": a})
            self._last = a
            return to_ble(a)

        def begin_episode(self, observation):
            self.observer.reset()
            return self._act(True)

        def step(self, reward, observation):
            return self._act(False)

        def end_episode(self, reward, terminal=True):
            pass

    return BalloonGymAgent


def load_kernel(path):
    with open(path) as f:
        return json.load(f)
