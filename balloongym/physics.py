# Derived from the Balloon Learning Environment (https://github.com/google/balloon-learning-environment),
# Copyright 2022 The Balloon Learning Environment Authors, licensed under the Apache License, Version 2.0.
# Its balloon model (env/balloon/*.py) is re-implemented here in JAX; "What differs from BLE" below lists the changes.
"""The powered balloon, `physics="powered"`: a superpressure balloon with a pump, a valve, a battery and safety layers.

The default balloon is kinematic: it climbs or sinks at the rate asked, up to a cap, and drifts with the wind.
BLE's balloon (Greaves et al. 2021) is a superpressure
balloon with an air ballonet: it rises by venting air through a valve, sinks by pumping air in with a compressor
(the ACS) that draws power from a solar-charged battery, and its height is wherever its buoyancy balances. This
module re-implements that model in JAX, equation for equation, so every task can be flown with it:

    vertical    quasi-steady ascent: dh/dt = sign(L) sqrt(|2 L g / (rho_air Cd V^(2/3))|), L = rho_air V - M_total,
                and dp/dt = -rho_air g dh/dt (hydrostatic, the derivative BLE takes by finite difference)
    envelope    volume and superpressure from the gas in it (n_He + n_air) at the gas temperature: free volume
                n R T / p up to 1,804 m^3, then the envelope stretches 0.0199 m^3 per Pa of superpressure
    ACS         UP vents air through a 4 cm valve (Cd 0.62) at sqrt(2 sp rho_gas); DOWN pumps at a power set by the
                pressure ratio (100 to 400 W) and BLE's efficiency table, eta P / 3600 kg/s; STAY does neither
    thermal     the gas temperature from solar and earth infrared absorbed, infrared emitted and convection (BLE's
                thermal.py: absorptivities, view factors, Nusselt correlation)
    power       solar panels (BLE's two-panel model with atmospheric attenuation and balloon shadow) charge a
                3,058.56 Wh battery; loads 120.4 W by day, 183.7 W by night, plus the compressor
    safety      BLE's three layers, in its order: power (no pumping at night when the battery would not last to
                sunrise), envelope (superpressure bands: forced vent below 150 Pa and above 2,230 Pa, no pumping
                in the bands next to them) and altitude (forced vent below 50,000 ft, no pumping within 500 ft
                above it)
    failure     superpressure above 2,380 Pa (burst), at or below 0 (zero pressure), or a flat battery end the
                balloon's control; it then drifts at its last height

Ten-second substeps, explicit Euler on the state at the start of each, as BLE. A station-keeping action is BLE's:
UP, STAY or DOWN held for the whole step, with the safety layers applied once per step. Any other controller asks
for a climb in km, and a tracker turns that into UP, STAY or DOWN every substep (vent while more than 50 m below
the target, pump while more than 50 m above it), with the safety layers applied each substep; so MPC and the
fleet tasks fly the same physics without knowing it, and the planner's kinematic model becomes a model mismatch.

What differs from BLE, all deliberate or unavoidable:
- the atmosphere is BLE's standard atmosphere at the midpoint of its two lapse-rate profiles (BLE draws a mix
  per episode); height from pressure through it, so altitude_km is that atmosphere's
- the sun: declination and hour angle (Cooper's formula) in place of NOAA's full algorithm, from `day_of_year` at
  the record's hour 0 (records start at 00 UTC) and the record's hours; top-of-atmosphere flux 1,366 W/m^2 with
  the orbit's 3.3% swing. No equation of time and no refraction: up to 2.7 degrees from BLE's elevation, sunrise and
  sunset up to about 15 min off (measured, paper/benchmark/physics.md); the largest source of difference from BLE
- the power layer's sunrise is computed from that sun each step (BLE searches for it once, at 3 min resolution, and
  adds a day at a time)
- BLE takes the ambient temperature for buoyancy and convection from the pressure one substep earlier; here from the
  current pressure
- float32 by default (BLE is float64): the battery drifts by a few Wh over 48 h
- upwelling infrared fixed at BLE's default, 250 W/m^2
- the wind is read every substep (BLE holds the step's first wind); the balloon is held inside the
  record, as the kinematic balloon is
- the balloon starts in balance (BLE's stable_init: air for neutral buoyancy at the launch pressure, gas at its
  thermal equilibrium) at the launch altitude, raised to the lowest pressure it can float at if the launch is
  above its ceiling (about 19.5 km: with BLE's masses, a lighter balloon is not buildable from air alone)
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from balloongym.sim.dynamics import EARTH_RADIUS_M, State
from balloongym.sim.wind import WindField, on_axis, wind_at

UP, STAY, DOWN = 0, 1, 2  # the simulator's convention (station_env); BLE's enum numbers them DOWN 0, STAY 1, UP 2
OK, OUT_OF_POWER, BURST, ZERO_PRESSURE = 0, 1, 2, 3

G = 9.80665
R = 8.3144621
M_AIR = 0.028964922481160
M_HE = 0.004002602
R_AIR = R / M_AIR

V0 = 1804.0  # envelope_volume_base, m^3
DV_DP = 0.0199  # envelope_volume_dv_pressure, m^3 / Pa
M_ENVELOPE = 68.5
M_PAYLOAD = 92.5
SP_MAX = 2380.0  # envelope_max_superpressure, Pa
COD = 0.25
N_HE = 6830.0
NIGHT_LOAD_W, DAY_LOAD_W = 183.7, 120.4
VALVE_D = 0.04
VALVE_CD = 0.62
BATTERY_WH = 3058.56
START_SOC = 0.95
STRIDE_S = 10.0
MIN_SOLAR_EL = -4.242
UPWELLING_IR = 250.0

# BLE's standard atmosphere, the midpoint of its low and high lapse-rate profiles
_H = np.array([-610.0, 17000.0, 21000.0, 32000.0, 47000.0, 51000.0, 71000.0, 85000.0])
_LAPSE = 0.5 * (np.array([-0.007, 0.006, 0.001, 0.0028, 0.0, -0.0028, -0.002]) + np.array([-0.0058, 0.005, 0.001, 0.0028, 0.0, -0.0028, -0.002]))


def _bases():
    t, p = [300.0], [108870.8213]
    for i, lapse in enumerate(_LAPSE):
        dh = _H[i + 1] - _H[i]
        top = t[-1] + lapse * dh
        p.append(p[-1] * (top / t[-1]) ** (-G / (R_AIR * lapse)) if lapse != 0 else p[-1] * np.exp(-G * dh / (R_AIR * t[-1])))
        t.append(top)
    return np.array(t), np.array(p)


_T, _P = _bases()

# ACS: pump power by pressure ratio, and efficiency by (power, pressure ratio)
_PR_POWER = (jnp.array([1.0, 1.05, 1.2, 1.25, 1.35]), jnp.array([100.0, 100.0, 300.0, 400.0, 400.0]))
_EFF_PR = jnp.linspace(1.05, 1.35, 13)
_EFF_W = jnp.linspace(100.0, 400.0, 4)
# BLE's 52 efficiencies (acs.py) as BLE's scipy.interpolate.interp2d actually reads them: ratio-major, four powers per
# pressure ratio (reshape(13, 4)), not the four rows of thirteen its layout suggests. Measured against BLE's
# acs.get_fan_efficiency on its grid (paper/benchmark/physics.md); BLE's balloon, and every BLE agent, pumps with this
_EFF = jnp.array([0.4, 0.4, 0.3, 0.2, 0.2, 0, 0, 0, 0, 0, 0, 0, 0, 0.4, 0.3, 0.3, 0.30, 0.25, 0.23, 0.20, 0.15, 0.12, 0.10, 0, 0, 0,
                  0, 0.3, 0.25, 0.25, 0.25, 0.20, 0.20, 0.20, 0.2, 0.15, 0.13, 0.12, 0.11, 0, 0.23, 0.23, 0.23, 0.23, 0.23, 0.20,
                  0.20, 0.20, 0.18, 0.16, 0.15, 0.13]).reshape(13, 4).T

# safety layers
SOC_MIN, SOC_RESTART = 0.025, 0.05
SUNRISE_HYSTERESIS_H = 0.5  # the power layer's night lasts until 30 min after sunrise
SP_LOW_CRITICAL, SP_LOW, SP_BUFFER_TOP = 150.0, 250.0, 300.0
SP_HIGH_CRITICAL, SP_HIGH, SP_HIGH_BOTTOM = SP_MAX - 150.0, SP_MAX - 250.0, SP_MAX - 300.0
MIN_ALTITUDE_M, ALT_BUFFER_M = 50_000 * 0.3048, 500 * 0.3048
NOMINAL, LOW, HIGH = 0, 1, 2


class Physics(NamedTuple):
    """Each balloon's physical state, alongside its State (position, altitude, time)"""

    pressure: jax.Array  # Pa
    n_air: jax.Array  # mol of air in the ballonet
    gas_k: jax.Array  # gas temperature, K
    volume: jax.Array  # m^3
    superpressure: jax.Array  # Pa
    battery_wh: jax.Array
    envelope: jax.Array  # NOMINAL, LOW, HIGH: the envelope layer's state, for its hysteresis
    altitude_low: jax.Array  # the altitude layer's state (bool), for its hysteresis
    paused: jax.Array  # the power layer is holding the pump off
    status: jax.Array  # OK, OUT_OF_POWER, BURST, ZERO_PRESSURE


# --- atmosphere and sun ---------------------------------------------------------------------------------------------


def temperature_at_height(h: jax.Array) -> jax.Array:
    i = jnp.clip(jnp.searchsorted(jnp.asarray(_H), h) - 1, 0, len(_LAPSE) - 1)
    return jnp.asarray(_T)[i] + jnp.asarray(_LAPSE)[i] * (h - jnp.asarray(_H)[i])


def pressure_at_height(h: jax.Array) -> jax.Array:
    i = jnp.clip(jnp.searchsorted(jnp.asarray(_H), h) - 1, 0, len(_LAPSE) - 1)
    lapse, t0, p0, h0 = jnp.asarray(_LAPSE)[i], jnp.asarray(_T)[i], jnp.asarray(_P)[i], jnp.asarray(_H)[i]
    t = t0 + lapse * (h - h0)
    safe = jnp.where(lapse == 0, 1.0, lapse)
    return jnp.where(lapse == 0, p0 * jnp.exp(-G * (h - h0) / (R_AIR * t0)), p0 * (t / t0) ** (-G / (R_AIR * safe)))


def height_at_pressure(p: jax.Array) -> jax.Array:
    i = jnp.clip(jnp.sum(jnp.asarray(_P)[None] >= jnp.atleast_1d(p)[:, None], axis=1) - 1, 0, len(_LAPSE) - 1).reshape(jnp.shape(p))
    lapse, t0, p0, h0 = jnp.asarray(_LAPSE)[i], jnp.asarray(_T)[i], jnp.asarray(_P)[i], jnp.asarray(_H)[i]
    safe = jnp.where(lapse == 0, 1.0, lapse)
    return jnp.where(lapse == 0, -R_AIR * t0 / G * jnp.log(p / p0) + h0, ((p / p0) ** (-R_AIR * safe / G) - 1.0) * t0 / safe + h0)


def sun(lat: jax.Array, lon: jax.Array, hours: jax.Array, day_of_year: float) -> tuple[jax.Array, jax.Array, jax.Array]:
    """(elevation in degrees, top-of-atmosphere flux W/m^2, hours to the next sunrise at MIN_SOLAR_EL)"""
    day = day_of_year + hours / 24.0
    decl = jnp.radians(23.44) * jnp.sin(2 * jnp.pi * (284.0 + day) / 365.0)
    # a fractional day_of_year carries the UTC time of day at hour 0; a whole one means 00 UTC, as records start
    whole = isinstance(day_of_year, (int, float)) and float(day_of_year).is_integer()
    utc = hours if whole else hours + 24.0 * (day_of_year % 1.0)
    angle = jnp.radians(15.0 * ((utc % 24.0) + lon / 15.0 - 12.0))  # hour angle
    phi = jnp.radians(lat)
    elevation = jnp.degrees(jnp.arcsin(jnp.sin(phi) * jnp.sin(decl) + jnp.cos(phi) * jnp.cos(decl) * jnp.cos(angle)))
    flux = 1366.0 * (1.0 + 0.033 * jnp.cos(2 * jnp.pi * day / 365.0))
    rise = jnp.arccos(jnp.clip((jnp.sin(jnp.radians(MIN_SOLAR_EL)) - jnp.sin(phi) * jnp.sin(decl)) / (jnp.cos(phi) * jnp.cos(decl)), -1, 1))
    to_rise = ((-rise - angle) % (2 * jnp.pi)) / jnp.radians(15.0)  # the hour angle grows 15 degrees an hour
    return elevation, flux, to_rise


def _attenuation(elevation: jax.Array, pressure: jax.Array) -> jax.Array:
    t = 614.0 * jnp.sin(jnp.radians(elevation))
    m = 0.34764 * (pressure / 101325.0) * (jnp.sqrt(1229.0 + t * t) - t)
    return jnp.where(elevation < MIN_SOLAR_EL, 0.0, 0.5 * (jnp.exp(-0.65 * m) + jnp.exp(-0.95 * m)))


def _shadow(elevation: jax.Array, depth: float) -> jax.Array:
    edge = jnp.degrees(jnp.arctan2(jnp.sqrt(depth * (10.41603 + depth)), 8.69275))
    return jnp.where(elevation >= edge, 0.4392, 1.0)


def solar_power(elevation: jax.Array, pressure: jax.Array) -> jax.Array:
    """BLE's panels: 210 W each, four at 35 degrees and two at 65, attenuated, shaded by the balloon"""
    el = jnp.radians(elevation)
    panels = 4 * jnp.cos(el - jnp.radians(35.0)) * _shadow(elevation, 3.3) + 2 * jnp.cos(el - jnp.radians(65.0)) * _shadow(elevation, 2.7)
    return jnp.where(elevation < MIN_SOLAR_EL, 0.0, 210.0 * _attenuation(elevation, pressure) * panels)


# --- envelope, gas temperature, compressor --------------------------------------------------------------------------


def envelope(n_air: jax.Array, gas_k: jax.Array, pressure: jax.Array) -> tuple[jax.Array, jax.Array]:
    """(volume, superpressure): free until the envelope is full, then stretched by the superpressure"""
    free = (N_HE + n_air) * R * gas_k / pressure
    b = DV_DP * pressure - V0
    c = -DV_DP * free * pressure
    stretched = 0.5 * (-b + jnp.sqrt(b * b - 4 * c))
    full = free > V0
    volume = jnp.where(full, stretched, free)
    return volume, jnp.where(full, pressure * free / stretched - pressure, 0.0)


def _absorbed(a: jax.Array, reflectivity: float = 0.0291) -> jax.Array:
    tau = 1.0 - a - reflectivity
    return a * (1.0 + tau / (1.0 - reflectivity))


def gas_heating(gas_k, ambient_k, pressure, volume, elevation, flux) -> jax.Array:
    """dT/dt of the gas, K/s (BLE's thermal.d_balloon_temperature_dt)"""
    sigma = 5.6704e-8
    radius = (3 * volume / (4 * jnp.pi)) ** (1 / 3)
    area = 4 * jnp.pi * radius**2
    ir = lambda t: 0.04587 + 0.000232 * (t - 210.0)
    q_sun = flux * _attenuation(elevation, pressure) * 0.25 * area * _absorbed(jnp.asarray(0.01435))
    earth_k = (UPWELLING_IR / sigma) ** 0.25
    q_earth = UPWELLING_IR * 0.4605 * area * _absorbed(ir(earth_k))
    q_emit = sigma * gas_k**4 * area * _absorbed(ir(gas_k))
    mu = 1.458e-6 * ambient_k**1.5 / (ambient_k + 110.4)
    k = 0.0241 * (ambient_k / 273.15) ** 0.9
    prandtl = 0.804 - 3.25e-4 * ambient_k
    rho = pressure * M_AIR / (R * ambient_k)
    grashof = G * rho**2 * (2 * radius) ** 3 / (ambient_k * mu**2) * jnp.abs(ambient_k - gas_k)
    rayleigh = prandtl * grashof
    nusselt = 2.0 + 0.457 * rayleigh**0.25 + (1.0 + 2.69e-8 * rayleigh) ** (1 / 12)
    q_conv = area * nusselt * k / (2 * radius) * (ambient_k - gas_k)
    return (q_sun + q_earth + q_conv - q_emit) / (1500.0 * M_ENVELOPE)


def _efficiency(ratio: jax.Array, watts: jax.Array) -> jax.Array:
    """BLE's table, bilinear in (power, pressure ratio)"""
    x = jnp.clip((ratio - _EFF_PR[0]) / (_EFF_PR[1] - _EFF_PR[0]), 0, len(_EFF_PR) - 1.000001)
    y = jnp.clip((watts - _EFF_W[0]) / (_EFF_W[1] - _EFF_W[0]), 0, len(_EFF_W) - 1.000001)
    i, j = jnp.floor(y).astype(int), jnp.floor(x).astype(int)
    fy, fx = y - i, x - j
    return ((1 - fy) * (1 - fx) * _EFF[i, j] + (1 - fy) * fx * _EFF[i, j + 1] + fy * (1 - fx) * _EFF[i + 1, j] + fy * fx * _EFF[i + 1, j + 1])


# --- starting in balance --------------------------------------------------------------------------------------------


def ceiling_pa() -> float:
    """The lowest pressure (highest point) the balloon can float at: no air in the ballonet"""
    mass = M_HE * N_HE + M_ENVELOPE + M_PAYLOAD
    p = np.geomspace(3000.0, 20000.0, 4000)
    rho_v = np.array([float(pi * M_AIR / (R * temperature_at_height(height_at_pressure(jnp.asarray(pi)))) * V0) for pi in p[::40]])
    return float(np.interp(mass, rho_v, p[::40]))


CEILING_PA = None  # set on first use


def start(altitude_km: jax.Array, lat: jax.Array, lon: jax.Array, hours: jax.Array, day_of_year: float) -> Physics:
    """BLE's stable_init at the launch altitude: air for neutral buoyancy with the envelope at its base volume, the gas
    at its thermal balance (bisection on dT/dt), battery at 95%"""
    global CEILING_PA
    if CEILING_PA is None:
        with jax.ensure_compile_time_eval():  # a constant: computed eagerly even when first called inside jit or vmap
            CEILING_PA = ceiling_pa()
    p = jnp.maximum(pressure_at_height(altitude_km * 1000.0), CEILING_PA * 1.03)
    ambient = temperature_at_height(height_at_pressure(p))
    n_air = jnp.maximum((p * M_AIR * V0 / (R * ambient) - M_ENVELOPE - M_PAYLOAD - M_HE * N_HE) / M_AIR, 0.0)
    elevation, flux, _ = sun(lat, lon, hours, day_of_year)

    def balance(_, bounds):
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        heating = gas_heating(mid, ambient, p, jnp.full_like(mid, V0), elevation, flux)
        return jnp.where(heating > 0, mid, lo), jnp.where(heating > 0, hi, mid)

    lo, hi = jax.lax.fori_loop(0, 40, balance, (jnp.full_like(p, 150.0), jnp.full_like(p, 350.0)))
    gas = 0.5 * (lo + hi)
    volume, sp = envelope(n_air, gas, p)
    z = jnp.zeros_like(p)
    return Physics(p, n_air, gas, volume, sp, jnp.full_like(p, START_SOC * BATTERY_WH), z.astype(int), z.astype(bool), z.astype(bool), z.astype(int))


# --- safety layers --------------------------------------------------------------------------------------------------


def safety(ph: Physics, action: jax.Array, lat, lon, hours, day_of_year: float) -> tuple[jax.Array, Physics]:
    """BLE's power, envelope and altitude layers, in that order, each overriding the one before"""
    elevation, _, to_rise = sun(lat, lon, hours, day_of_year)
    just_risen = to_rise > 24.0 - SUNRISE_HYSTERESIS_H  # within 30 min after sunrise: still night to the power layer
    night = (elevation <= MIN_SOLAR_EL) | just_risen
    to_restart = jnp.where(just_risen, to_rise - 24.0, to_rise) + SUNRISE_HYSTERESIS_H
    soc = ph.battery_wh / BATTERY_WH
    would_last = (ph.battery_wh - NIGHT_LOAD_W * to_restart) / BATTERY_WH >= SOC_MIN
    paused = jnp.where(night, ph.paused | ~would_last, ph.paused & (soc < SOC_RESTART))
    action = jnp.where(paused & (action == DOWN), STAY, action)

    sp = ph.superpressure
    was_low, was_high = ph.envelope == LOW, ph.envelope == HIGH
    state = jnp.where(sp < SP_LOW, LOW, jnp.where(sp < SP_BUFFER_TOP, jnp.where(was_low, LOW, NOMINAL),
                      jnp.where(sp < SP_HIGH_BOTTOM, NOMINAL, jnp.where(sp < SP_HIGH, jnp.where(was_high, HIGH, NOMINAL), HIGH))))
    critical = (sp < SP_LOW_CRITICAL) | (sp >= SP_HIGH_CRITICAL)
    action = jnp.where(critical, UP, jnp.where((state != NOMINAL) & (action == DOWN), STAY, action))

    h = height_at_pressure(ph.pressure)
    low = jnp.where(h < MIN_ALTITUDE_M + ALT_BUFFER_M, True, jnp.where(h < MIN_ALTITUDE_M + 2 * ALT_BUFFER_M, ph.altitude_low, False))
    action = jnp.where(h < MIN_ALTITUDE_M, UP, jnp.where(low & (action == DOWN), STAY, action))
    return action, ph._replace(envelope=state, altitude_low=low, paused=paused)


# --- one substep, one step ------------------------------------------------------------------------------------------


def substep(truth: WindField, b: State, ph: Physics, action: jax.Array, day_of_year: float, dt: float = STRIDE_S) -> tuple[State, Physics]:
    """BLE's _simulate_step_internal: every rate from the state at the start of the substep"""
    alive = ph.status == OK
    action = jnp.where(alive, action, STAY)
    u, v = wind_at(truth, b.lat, b.lon, b.altitude_km, b.hours)
    lat = jnp.clip(b.lat + jnp.degrees(v * dt / EARTH_RADIUS_M), truth.lat[0], truth.lat[-1])
    lon = on_axis(truth.lon, b.lon + jnp.degrees(u * dt / (EARTH_RADIUS_M * jnp.cos(jnp.radians(b.lat)))))

    p = ph.pressure
    ambient = temperature_at_height(height_at_pressure(p))
    rho = p * M_AIR / (R * ambient)
    mass = M_HE * N_HE + M_AIR * ph.n_air + M_ENVELOPE + M_PAYLOAD
    lift = rho * ph.volume - mass
    dh = jnp.sign(lift) * jnp.sqrt(jnp.abs(2 * lift * G / (rho * COD * ph.volume ** (2 / 3))))
    dh = jnp.where(alive, dh, 0.0)
    p_new = p - rho * G * dh * dt

    elevation, flux, _ = sun(b.lat, b.lon, b.hours, day_of_year)
    gas = ph.gas_k + gas_heating(ph.gas_k, ambient, p, ph.volume, elevation, flux) * dt
    volume, sp = envelope(ph.n_air, ph.gas_k, p)

    ratio = (p + jnp.maximum(ph.superpressure, 0.0)) / p
    gas_density = (ph.superpressure + p) * M_AIR / (R * ph.gas_k)
    vent = -VALVE_CD * jnp.pi * VALVE_D**2 / 4 * jnp.sqrt(2.0 * jnp.maximum(ph.superpressure, 0.0) * gas_density)
    pump_w = jnp.interp(ratio, *_PR_POWER)
    pump = _efficiency(ratio, pump_w) * pump_w / 3600.0
    flow = jnp.where(action == UP, vent, jnp.where(action == DOWN, pump, 0.0))
    acs_w = jnp.where(action == DOWN, pump_w, 0.0)
    n_air = jnp.maximum(ph.n_air + flow / M_AIR * dt, 0.0)

    day = elevation > MIN_SOLAR_EL
    charge = jnp.where(day, solar_power(elevation, p), 0.0)
    load = jnp.where(day, DAY_LOAD_W, NIGHT_LOAD_W) + acs_w
    battery = jnp.clip(ph.battery_wh + (charge - load) * dt / 3600.0, 0.0, BATTERY_WH)

    status = jnp.where(~alive, ph.status, jnp.where(sp > SP_MAX, BURST, jnp.where(sp <= 0.0, ZERO_PRESSURE,
                       jnp.where(battery <= 0.0, OUT_OF_POWER, OK))))
    hold = lambda new, old: jnp.where(alive, new, old)
    out = Physics(hold(p_new, p), hold(n_air, ph.n_air), hold(gas, ph.gas_k), hold(volume, ph.volume), hold(sp, ph.superpressure),
                  hold(battery, ph.battery_wh), ph.envelope, ph.altitude_low, ph.paused, status)
    altitude = jnp.where(alive, height_at_pressure(out.pressure) / 1000.0, b.altitude_km)
    return State(lat, lon, altitude, b.hours + dt / 3600.0), out


def act(truth: WindField, b: State, ph: Physics, action: jax.Array, step_hours: float, day_of_year: float) -> tuple[State, Physics]:
    """One agent step of BLE's: the action through the safety layers once, then held for every substep"""
    return act_applied(truth, b, ph, action, step_hours, day_of_year)[:2]


def act_applied(truth: WindField, b: State, ph: Physics, action: jax.Array, step_hours: float,
                day_of_year: float) -> tuple[State, Physics, jax.Array]:
    """`act`, also returning the action the safety layers let through (what BLE's balloon actually did)"""
    action, ph = safety(ph, action, b.lat, b.lon, b.hours, day_of_year)
    n = max(1, round(step_hours * 3600.0 / STRIDE_S))

    def one(carry, _):
        return substep(truth, *carry, action, day_of_year), None

    (b, ph), _ = jax.lax.scan(one, (b, ph), None, length=n)
    return b, ph, action


def ble_reward_factor(ph: Physics, b: State, commanded: jax.Array, applied: jax.Array, day_of_year) -> jax.Array:
    """The power penalty of BLE's perciatelli_reward_function, as a factor on the distance reward: when DOWN was
    commanded and the balloon has no excess energy (BLE: solar power above the day load and the battery over 99%),
    0.95 - 0.3 * the compressor's power rescaled from 100-300 W to 0-1, else 1. BLE reads the power of the step's
    last substep; here the pump power at the pressure ratio at the end of the step, 0 if the pump did not run"""
    elevation, _, _ = sun(b.lat, b.lon, b.hours, day_of_year)
    excess = (solar_power(elevation, ph.pressure) > DAY_LOAD_W) & (ph.battery_wh / BATTERY_WH > 0.99)
    ratio = (ph.pressure + jnp.maximum(ph.superpressure, 0.0)) / ph.pressure
    watts = jnp.where((applied == DOWN) & (ph.status == OK), jnp.interp(ratio, *_PR_POWER), 0.0)
    scale = jnp.clip((watts - 100.0) / 200.0, 0.0, 1.0)
    return jnp.where((commanded == DOWN) & ~excess, 0.95 - 0.3 * scale, 1.0)


DEADBAND_KM = (0.005, 0.05)  # the tracker's dead band: half the climb asked, between 5 m and 50 m


def climb(truth: WindField, b: State, ph: Physics, climb_km: jax.Array, step_hours: float, day_of_year: float) -> tuple[State, Physics]:
    """One step asked as a climb in km: vent while below the target by more than the dead band, pump while above it,
    the safety layers each substep. The dead band is half the climb (5 to 50 m), so a station-keeping step's few
    metres are flown too, not held as close enough"""
    target = b.altitude_km + climb_km
    band = jnp.clip(0.5 * jnp.abs(climb_km), *DEADBAND_KM)
    n = max(1, round(step_hours * 3600.0 / STRIDE_S))

    def one(carry, _):
        s, p = carry
        want = jnp.where(s.altitude_km < target - band, UP, jnp.where(s.altitude_km > target + band, DOWN, STAY))
        want, p = safety(p, want, s.lat, s.lon, s.hours, day_of_year)
        return substep(truth, s, p, want, day_of_year), None

    (b, ph), _ = jax.lax.scan(one, (b, ph), None, length=n)
    return b, ph


# --- energy ---------------------------------------------------------------------------------------------------------


def pump_watts(ph: Physics, action: jax.Array) -> jax.Array:
    """The compressor's draw in a substep that starts at `ph` with `action` (substep's acs_w): its power at the
    pressure ratio while pumping a balloon still under control, else 0"""
    ratio = (ph.pressure + jnp.maximum(ph.superpressure, 0.0)) / ph.pressure
    return jnp.where((action == DOWN) & (ph.status == OK), jnp.interp(ratio, *_PR_POWER), 0.0)


def _floor(ph: Physics, action: jax.Array, soc_floor: float) -> jax.Array:
    """DOWN held to STAY while the battery is below soc_floor of its capacity (no pumping); 0 leaves the action"""
    return jnp.where((action == DOWN) & (ph.battery_wh < soc_floor * BATTERY_WH), STAY, action) if soc_floor > 0 else action


def act_metered(truth: WindField, b: State, ph: Physics, action: jax.Array, step_hours: float, day_of_year: float,
                soc_floor: float = 0.0) -> tuple[State, Physics, jax.Array]:
    """`act`, also returning the Wh the compressor drew over the step. soc_floor > 0 commands STAY in place of DOWN
    while the battery is below that fraction (a constraint the controller keeps, before the safety layers)"""
    action, ph = safety(ph, _floor(ph, action, soc_floor), b.lat, b.lon, b.hours, day_of_year)
    n = max(1, round(step_hours * 3600.0 / STRIDE_S))

    def one(carry, _):
        s, p, wh = carry
        wh = wh + pump_watts(p, action) * STRIDE_S / 3600.0
        return (*substep(truth, s, p, action, day_of_year), wh), None

    (b, ph, wh), _ = jax.lax.scan(one, (b, ph, jnp.zeros_like(ph.battery_wh)), None, length=n)
    return b, ph, wh


def climb_metered(truth: WindField, b: State, ph: Physics, climb_km: jax.Array, step_hours: float, day_of_year: float,
                  soc_floor: float = 0.0, band_km: float | None = None) -> tuple[State, Physics, jax.Array]:
    """`climb`, also returning the Wh the compressor drew over the step; soc_floor as in act_metered, each substep.
    band_km fixes the dead band (default climb's: half the climb, 5 to 50 m)"""
    target = b.altitude_km + climb_km
    band = jnp.clip(0.5 * jnp.abs(climb_km), *DEADBAND_KM) if band_km is None else band_km
    n = max(1, round(step_hours * 3600.0 / STRIDE_S))

    def one(carry, _):
        s, p, wh = carry
        want = jnp.where(s.altitude_km < target - band, UP, jnp.where(s.altitude_km > target + band, DOWN, STAY))
        want, p = safety(p, _floor(p, want, soc_floor), s.lat, s.lon, s.hours, day_of_year)
        wh = wh + pump_watts(p, want) * STRIDE_S / 3600.0
        return (*substep(truth, s, p, want, day_of_year), wh), None

    (b, ph, wh), _ = jax.lax.scan(one, (b, ph, jnp.zeros_like(ph.battery_wh)), None, length=n)
    return b, ph, wh


# --- flying a controller --------------------------------------------------------------------------------------------


def start_fleet(starts: State, day_of_year: float) -> tuple[State, Physics]:
    """Every balloon in balance at its launch (raised to the ceiling if launched above it)"""
    ph = jax.vmap(lambda a, la, lo, h: start(a, la, lo, h, day_of_year))(starts.altitude_km, starts.lat, starts.lon, starts.hours)
    return starts._replace(altitude_km=height_at_pressure(ph.pressure) / 1000.0), ph


FEATURES = 3


def features(ph: Physics, b: State, day_of_year: float) -> jax.Array:
    """What a BLE agent also sees of its balloon: battery charge, superpressure over its limit, and day or night"""
    elevation, _, _ = sun(b.lat, b.lon, b.hours, day_of_year)
    return jnp.stack([ph.battery_wh / BATTERY_WH, ph.superpressure / SP_MAX, (elevation > MIN_SOLAR_EL).astype(jnp.float32)], -1)


class Flight(NamedTuple):
    cost_km: jax.Array
    covered_fraction: jax.Array
    arrived_count: jax.Array
    visited_count: jax.Array
    escape_final_km: jax.Array
    failed: jax.Array  # balloons whose control ended (burst, zero pressure, flat battery)
    visited: State  # (N, T)


def fly(balloon, controller, truth: WindField, mission, objective: str, n_moves: int, key: jax.Array, radius_km: float,
        day_of_year: float) -> Flight:
    """fleet.fly with BLE's balloon: each move the controller's climbs are flown by the tracker (`climb`), and the
    same scores are taken from the path"""
    from balloongym.sim.belief import read
    from balloongym.sim.dynamics import distance_km
    from balloongym.sim.fleet import fleet_cost

    k_begin, k_moves = jax.random.split(key)
    starts, ph = start_fleet(mission.starts, day_of_year)
    move_all = jax.vmap(lambda s, p, c: climb(truth, s, p, c, balloon.step_hours, day_of_year))

    def one_move(carry, inputs):
        state, p, memory = carry
        move, k = inputs
        c, memory = controller.act(memory, k, state, move, jax.vmap(lambda s: read(truth, s))(state))
        state, p = move_all(state, p, jnp.broadcast_to(c, state.lat.shape))
        return (state, p, memory), state

    memory = controller.begin(k_begin, starts)
    (_, p, _), flown = jax.lax.scan(one_move, (starts, ph, memory), (jnp.arange(n_moves), jax.random.split(k_moves, n_moves)))
    flown = State(*(f.T for f in flown))
    lat, lon = flown.lat, flown.lon
    k = mission.targets_lat.shape[0]
    cost = fleet_cost(objective, lat, lon, mission, radius_km, jnp.array(n_moves), jnp.zeros(k, bool))
    to_point = distance_km(lat, lon, mission.targets_lat[0], mission.targets_lon[0])
    to_targets = jnp.min(distance_km(lat[None], lon[None], mission.targets_lat[:, None, None], mission.targets_lon[:, None, None]), axis=1)
    from_start = distance_km(lat[:, -1], lon[:, -1], mission.starts.lat, mission.starts.lon)
    return Flight(cost, jnp.mean(jnp.min(to_point, axis=0) < radius_km), jnp.sum(jnp.any(to_point < radius_km, axis=1)),
                  jnp.sum(jnp.any(to_targets < radius_km, axis=1)), jnp.mean(from_start), jnp.sum(p.status != OK), flown)
