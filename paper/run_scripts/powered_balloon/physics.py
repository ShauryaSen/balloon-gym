"""BalloonGym's BLE balloon (balloongym/physics.py) against BLE itself: faithfulness, speed, and transfer.

One file, several commands; every number in benchmark/physics.md comes from the JSON these write.

    # 1 faithfulness: BLE's own Balloon class (BLE venv, Python 3.9, source unmodified), then ours, then the comparison
    python physics.py ble-traces  out/ble_traces.json          # BLE venv
    python physics.py bg-traces   out/bg_traces.json           # BalloonGym venv (PYTHONPATH=REPO)
    python physics.py compare     out/ble_traces.json out/bg_traces.json physics.json
    # 2 speed, both balloon models in one process
    python physics.py speed       out/speed_cpu.json cpu       # one core
    python physics.py speed       out/speed_gpu.json gpu       # one GPU, 128..16,384 balloons
    python physics.py train-speed out/train.json RECORDS...    # QR-DQN learner, BLE balloon, 10 min
    # 3 transfer: the ERA5 `limited` arm on 2021 validation under both balloons
    python physics.py transfer    out/transfer.json RUNS_DIR VALID_RECORDS...

The faithfulness check drives BLE's balloon.Balloon directly (simulate_step with BLE's safety layers), in zero wind, with
BLE's atmosphere pinned to the midpoint of its two lapse-rate profiles (BalloonGym's) through the Atmosphere object's own
attributes and upwelling infrared pinned to 250 W/m^2 (BalloonGym's fixed value; BLE samples it per episode). No BLE
source file is edited.
"""
import json
import sys
import time

# --- the shared design: launches and action sequences (plain Python, both venvs) -------------------------------------

N_STEPS = 960  # 48 h of 3-min steps
CASES = [  # name, UTC launch (y, m, d, h), latitude, longitude east, pressure Pa
    ("jul-5N-30E-9000Pa", (2021, 7, 1, 0), 5.0, 30.0, 9000.0),
    ("jan-8S-100E-7000Pa", (2021, 1, 15, 12), -8.0, 100.0, 7000.0),
    ("apr-0N-250E-11000Pa", (2021, 4, 10, 6), 0.0, 250.0, 11000.0),
]
NAMES = ("UP", "STAY", "DOWN")


def sequence(name):
    """A list of N_STEPS of 'UP', 'STAY', 'DOWN'"""
    if name in ("stay", "up", "down"):
        return [name.upper()] * N_STEPS
    if name == "blocks":  # 40 steps (2 h) each of DOWN, STAY, UP, repeated
        return [("DOWN", "STAY", "UP")[(i // 40) % 3] for i in range(N_STEPS)]
    if name.startswith("random"):
        import random
        rng = random.Random(int(name[6:]))
        return [rng.choice(NAMES) for _ in range(N_STEPS)]
    raise ValueError(name)


SEQUENCES = ("stay", "up", "down", "blocks", "random0", "random1", "random2")


def _dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f)


# --- BLE side --------------------------------------------------------------------------------------------------------


def ble_traces(out):
    import datetime as dt

    import jax
    import numpy as np
    import s2sphere as s2
    from balloon_learning_environment.env import wind_field
    from balloon_learning_environment.env.balloon import balloon, control, solar, stable_init, standard_atmosphere
    from balloon_learning_environment.utils import units

    atm = standard_atmosphere.Atmosphere(jax.random.PRNGKey(0))
    atm._lapse_rates = 0.5 * (atm._LAPSE_RATES_LOW + atm._LAPSE_RATES_HIGH)  # pin the midpoint (BalloonGym's atmosphere)
    atm._initialize_temperature_transitions()
    atm._initialize_pressure_transitions()
    calm = wind_field.WindVector(units.Velocity(mps=0.0), units.Velocity(mps=0.0))
    cmd = {"UP": control.AltitudeControlCommand.UP, "STAY": control.AltitudeControlCommand.STAY,
           "DOWN": control.AltitudeControlCommand.DOWN}
    result = {"cases": {}, "atmosphere_lapse": atm._lapse_rates.tolist()}
    for name, (y, m, d, h), lat, lon, p0 in CASES:
        lon_signed = lon - 360.0 if lon > 180 else lon
        for seq_name in SEQUENCES:
            began = time.perf_counter()
            state = balloon.BalloonState(center_latlng=s2.LatLng.from_degrees(lat, lon_signed),
                                         date_time=units.datetime(y, m, d, h), pressure=p0, upwelling_infrared=250.0)
            stable_init.cold_start_to_stable_params(state, atm)
            b = balloon.Balloon(state)
            s = b.state
            rows = {"pressure": [s.pressure], "altitude_m": [atm.at_pressure(s.pressure).height.meters],
                    "superpressure": [s.superpressure], "battery_wh": [s.battery_charge.watt_hours],
                    "mols_air": [s.mols_air], "gas_k": [s.internal_temperature], "applied": [], "status": [],
                    "solar_el": [solar.solar_calculator(s.latlng, s.date_time)[0]]}
            for a in sequence(seq_name):
                b.simulate_step(calm, atm, cmd[a], dt.timedelta(minutes=3))
                s = b.state
                # the action after the safety layers, read off the last substep: power drawn = pump, outflow = vent
                applied = "DOWN" if s.acs_power.watts > 0 else ("UP" if s.acs_mass_flow < 0 or a == "UP" and s.acs_mass_flow == 0
                                                                 and s.acs_power.watts == 0 and _vent_attempted(s) else "STAY")
                rows["pressure"].append(s.pressure)
                rows["altitude_m"].append(atm.at_pressure(s.pressure).height.meters)
                rows["superpressure"].append(s.superpressure)
                rows["battery_wh"].append(s.battery_charge.watt_hours)
                rows["mols_air"].append(s.mols_air)
                rows["gas_k"].append(s.internal_temperature)
                rows["applied"].append(applied)
                rows["status"].append(s.status.name)
                rows["solar_el"].append(solar.solar_calculator(s.latlng, s.date_time)[0])
                if s.status != balloon.BalloonStatus.OK:
                    break  # BLE stops the episode at a failure
            rows["seconds"] = time.perf_counter() - began
            result["cases"][f"{name}|{seq_name}"] = rows
            print(name, seq_name, len(rows["applied"]), "steps", rows["status"][-1], f"{rows['seconds']:.1f} s", flush=True)
    _dump(result, out)


def _vent_attempted(s):
    return False  # an UP with zero superpressure moves no air: counted as STAY (no effect), as in BalloonGym's log


# --- BalloonGym side -------------------------------------------------------------------------------------------------


def _calm_field():
    import jax.numpy as jnp
    from balloongym.sim.wind import WindField

    return WindField(hours=jnp.arange(0.0, 73.0, 6.0), altitude_km=jnp.linspace(14.0, 21.0, 8), lat=jnp.linspace(-30.0, 30.0, 13),
                     lon=jnp.arange(0.0, 360.0, 5.0), uv=jnp.zeros((13, 8, 13, 72, 2)))


def _noaa_sun(base_jd):
    """Diagnostic only (PHYS_SUN=noaa): BLE's solar.solar_calculator (NOAA) ported to JAX, for a record whose hour 0 is
    Julian day base_jd; the next sunrise from NOAA's declination and equation of time. Not used by the package"""
    import jax.numpy as jnp
    from balloongym import physics

    def sun(lat, lon, hours, day_of_year):
        jd = base_jd + hours / 24.0
        frac = (hours % 24.0) / 24.0
        jc = (jd - 2451545.0) / 36525.0
        l0 = jnp.radians((280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360.0)
        m = jnp.radians(357.52911 + jc * (35999.05029 - 0.0001537 * jc))
        e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
        obl = jnp.radians(23.0 + (26.0 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60.0) / 60.0)
        obl = obl + jnp.radians(0.00256 * jnp.cos(jnp.radians(125.04 - 1934.136 * jc)))
        y = jnp.tan(obl / 2.0) ** 2
        eot = 4.0 * jnp.degrees(y * jnp.sin(2 * l0) - 2 * e * jnp.sin(m) + 4 * e * y * jnp.sin(m) * jnp.cos(2 * l0)
                                - 0.5 * y * y * jnp.sin(4 * l0) - 1.25 * e * e * jnp.sin(2 * m))
        lon_s = jnp.where(lon > 180.0, lon - 360.0, lon)
        ha = jnp.radians(((1440.0 * frac + eot + 4.0 * lon_s) % 1440.0) / 4.0)
        ha = jnp.where(ha < 0, ha + jnp.pi, ha - jnp.pi)
        c = jnp.radians(jnp.sin(m) * (1.914602 - jc * (0.004817 + 0.000014 * jc)) + jnp.sin(2 * m) * (0.019993 - 0.000101 * jc)
                        + jnp.sin(3 * m) * 0.000289)
        app = l0 + c - jnp.radians(0.00569 - 0.00478 * jnp.sin(jnp.radians(125.04 - 1934.136 * jc)))
        decl = jnp.arcsin(jnp.sin(obl) * jnp.sin(app))
        phi = jnp.radians(lat)
        zen = jnp.arccos(jnp.sin(phi) * jnp.sin(decl) + jnp.cos(phi) * jnp.cos(decl) * jnp.cos(ha))
        el0 = 90.0 - jnp.degrees(zen)
        t = jnp.tan(jnp.radians(el0))
        refr = jnp.where(el0 > 85.0, 0.0, jnp.where(el0 > 5.0, 58.1 / t - 0.07 / t**3 + 0.000086 / t**5,
                         jnp.where(el0 > -0.575, 1735.0 + el0 * (-518.2 + el0 * (103.4 + el0 * (-12.79 + el0 * 0.711))), -20.772 / t)))
        el = el0 + refr / 3600.0
        flux = 1366.0 * (1 + 0.5 * (((1 + e) / (1 - e)) ** 2 - 1) * jnp.cos(m))
        rise = jnp.arccos(jnp.clip((jnp.sin(jnp.radians(physics.MIN_SOLAR_EL)) - jnp.sin(phi) * jnp.sin(decl)) / (jnp.cos(phi) * jnp.cos(decl)), -1, 1))
        to_rise = ((-rise - ha) % (2 * jnp.pi)) / jnp.radians(15.0)
        return el, flux, to_rise

    return sun


def bg_traces(out):
    import datetime as dt
    import os

    import jax
    import jax.numpy as jnp
    from balloongym import physics
    from balloongym.sim.dynamics import State

    cooper = physics.sun

    field = _calm_field()
    code = {"UP": physics.UP, "STAY": physics.STAY, "DOWN": physics.DOWN}
    back = {physics.UP: "UP", physics.STAY: "STAY", physics.DOWN: "DOWN"}
    status = {physics.OK: "OK", physics.OUT_OF_POWER: "OUT_OF_POWER", physics.BURST: "BURST", physics.ZERO_PRESSURE: "ZEROPRESSURE"}
    result = {"cases": {}}
    for name, (y, m, d, h), lat, lon, p0 in CASES:
        day = float(dt.date(y, m, d).timetuple().tm_yday)
        km = physics.height_at_pressure(jnp.asarray(p0)) / 1000.0
        if os.environ.get("PHYS_SUN") == "noaa":  # diagnostic: the module's sun swapped in this process only
            physics.sun = _noaa_sun(dt.date(y, m, d).toordinal() + 1721424.5)
        else:
            physics.sun = cooper

        @jax.jit
        def flight(actions, km=km, day=day, lat=lat, lon=lon, h=h):
            b = State(jnp.asarray(lat), jnp.asarray(lon), km, jnp.asarray(float(h)))
            ph = physics.start(b.altitude_km, b.lat, b.lon, b.hours, day)
            b = b._replace(altitude_km=physics.height_at_pressure(ph.pressure) / 1000.0)

            def step(carry, a):  # physics.act, with the action after the safety layers kept
                b, ph = carry
                applied, ph = physics.safety(ph, a, b.lat, b.lon, b.hours, day)
                (b, ph), _ = jax.lax.scan(lambda c, _: (physics.substep(field, *c, applied, day), None), (b, ph), None, length=18)
                el = physics.sun(b.lat, b.lon, b.hours, day)[0]
                return (b, ph), (ph.pressure, b.altitude_km * 1000.0, ph.superpressure, ph.battery_wh, ph.n_air, ph.gas_k, applied, ph.status, el)

            el0 = physics.sun(b.lat, b.lon, b.hours, day)[0]
            _, rows = jax.lax.scan(step, (b, ph), actions)
            first = (ph.pressure, b.altitude_km * 1000.0, ph.superpressure, ph.battery_wh, ph.n_air, ph.gas_k, el0)
            return first, rows

        for seq_name in SEQUENCES:
            first, rows = flight(jnp.array([code[a] for a in sequence(seq_name)]))
            keys = ("pressure", "altitude_m", "superpressure", "battery_wh", "mols_air", "gas_k")
            rec = {k: [float(first[i])] + [float(x) for x in rows[i]] for i, k in enumerate(keys)}
            rec["solar_el"] = [float(first[6])] + [float(x) for x in rows[8]]
            rec["applied"] = [back[int(x)] for x in rows[6]]
            rec["status"] = [status[int(x)] for x in rows[7]]
            # an UP that moves no air (zero superpressure) is no action, as read off BLE's state
            rec["applied"] = [("STAY" if a == "UP" and sp <= 0 else a) for a, sp in zip(rec["applied"], rec["superpressure"][:-1])]
            result["cases"][f"{name}|{seq_name}"] = rec
            print(name, seq_name, rec["status"][-1], flush=True)
    _dump(result, out)


# --- the comparison --------------------------------------------------------------------------------------------------

VARIABLES = (("pressure", "Pa"), ("altitude_m", "m"), ("superpressure", "Pa"), ("battery_wh", "Wh"), ("mols_air", "mol"), ("gas_k", "K"),
             ("solar_el", "deg"))


def compare(ble_path, bg_path, out, fig_prefix=None):
    import numpy as np

    ble, bg = json.load(open(ble_path))["cases"], json.load(open(bg_path))["cases"]
    rows, per_case = {}, {}
    for key, a in ble.items():
        b = bg[key]
        n = len(a["pressure"])  # BLE stops at a failure: compare up to there
        case = {"steps": n - 1, "ble_status": a["status"][-1], "bg_status": b["status"][n - 2] if n > 1 else "OK",
                "bg_first_failure": next((i + 1 for i, s in enumerate(b["status"]) if s != "OK"), None),
                "ble_first_failure": next((i + 1 for i, s in enumerate(a["status"]) if s != "OK"), None),
                "applied_agree": float(np.mean([x == y for x, y in zip(a["applied"], b["applied"])])) if n > 1 else 1.0}
        for v, _ in VARIABLES:
            x, y = np.asarray(a[v][:n], float), np.asarray(b[v][:n], float)
            d = y - x
            span = max(float(np.ptp(x)), 1e-9)
            case[v] = {"max_abs": float(np.max(np.abs(d))), "rms": float(np.sqrt(np.mean(d * d))), "range_ble": float(np.ptp(x)),
                       "max_pct_range": 100 * float(np.max(np.abs(d))) / span, "rms_pct_range": 100 * float(np.sqrt(np.mean(d * d))) / span,
                       "initial_diff": float(d[0])}
        per_case[key] = case
    for v, unit in VARIABLES:
        cs = [c[v] for c in per_case.values()]
        rows[v] = {"unit": unit, "max_abs": max(c["max_abs"] for c in cs), "rms_median": float(np.median([c["rms"] for c in cs])),
                   "rms_max": max(c["rms"] for c in cs), "max_pct_range_median": float(np.median([c["max_pct_range"] for c in cs])),
                   "rms_pct_range_median": float(np.median([c["rms_pct_range"] for c in cs])),
                   "max_pct_range_max": max(c["max_pct_range"] for c in cs)}
    result = {"variables": rows, "cases": per_case,
              "applied_agree_mean": float(np.mean([c["applied_agree"] for c in per_case.values()])),
              "failures": {k: (c["ble_first_failure"], c["bg_first_failure"], c["ble_status"]) for k, c in per_case.items()
                           if c["ble_first_failure"] or c["bg_first_failure"]}}
    merged = json.load(open(out)) if out and _exists(out) else {}
    merged["faithfulness"] = result
    _dump(merged, out)
    if fig_prefix:
        _plot(ble, bg, fig_prefix)
    return result


def _exists(path):
    import os
    return os.path.exists(path)


def _plot(ble, bg, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    show = (("altitude_m", "altitude (km)", 1e-3), ("superpressure", "superpressure (Pa)", 1), ("battery_wh", "battery (Wh)", 1),
            ("gas_k", "gas temperature (K)", 1))
    for case_name, *_ in CASES:
        fig, axes = plt.subplots(len(show), len(SEQUENCES), figsize=(2.6 * len(SEQUENCES), 2.0 * len(show)), sharex=True, squeeze=False)
        for j, seq in enumerate(SEQUENCES):
            a, b = ble[f"{case_name}|{seq}"], bg[f"{case_name}|{seq}"]
            for i, (v, label, scale) in enumerate(show):
                ax = axes[i, j]
                t = np.arange(len(b[v])) * 0.05
                ax.plot(t, np.asarray(b[v]) * scale, color="#3b6fb6", lw=1.6, label="BalloonGym physics='ble'")
                ta = np.arange(len(a[v])) * 0.05
                ax.plot(ta, np.asarray(a[v]) * scale, color="#d9822b", lw=1.0, ls="--", label="BLE (balloon.py)")
                if i == 0:
                    ax.set_title(seq, fontsize=9)
                if j == 0:
                    ax.set_ylabel(label, fontsize=8)
                if i == len(show) - 1:
                    ax.set_xlabel("hours", fontsize=8)
                ax.tick_params(labelsize=7)
        axes[0, 0].legend(fontsize=7, loc="best")
        fig.suptitle(f"BLE's balloon vs BalloonGym physics='ble', zero wind, {case_name}", fontsize=10)
        fig.tight_layout()
        fig.savefig(f"{prefix}_{case_name}.png", dpi=110)
        plt.close(fig)


# --- speed -----------------------------------------------------------------------------------------------------------


def speed(out, device, record):
    """speed/bg_speed.py's measurement (same missions, pre-drawn random actions, one 960-step episode per lax.scan,
    StationEnv.reset/step), for both balloon models in this one process. device "cpu": one balloon; "gpu": vmapped"""
    import os
    import platform

    import jax
    import numpy as np
    import balloongym as bg
    from balloongym.env import StationEnv, missions_for

    wind = bg.load(record)
    res = {"record": record, "host": platform.node(), "jax": jax.__version__, "device": str(jax.devices()[0]), "rows": []}
    sizes = (1,) if device == "cpu" else (128, 1024, 4096, 16384)
    for model in ("kinematic", "ble"):
        task = bg.task("station_keeping", physics=model)
        core = StationEnv.build(task, wind)
        missions = missions_for(task, wind, range(100_000, 100_256))
        n_moves = core.config.n_moves
        for B in sizes:
            if B == 1:
                @jax.jit
                def episodes(key):
                    k0, k1 = jax.random.split(key)
                    obs, s = core.reset(wind, missions, k0)
                    acts = jax.random.randint(k1, (n_moves,), 0, 3)

                    def body(s, a):
                        obs, s, r, term, trunc, info = core.step(wind, s, a)
                        return s, r

                    s, rs = jax.lax.scan(body, s, acts)
                    return rs.sum(), obs.sum(), s.env.move, s.inside
            else:
                @jax.jit
                def episodes(key, B=B):
                    k0, k1 = jax.random.split(key)
                    obs, s = jax.vmap(core.reset, in_axes=(None, None, 0))(wind, missions, jax.random.split(k0, B))
                    acts = jax.random.randint(k1, (n_moves, B), 0, 3)
                    step = jax.vmap(core.step, in_axes=(None, 0, 0))

                    def body(s, a):
                        obs, s, r, term, trunc, info = step(wind, s, a)
                        return s, r.sum()

                    s, rs = jax.lax.scan(body, s, acts)
                    return rs.sum(), obs.sum(), s.env.move.mean(), s.inside.mean()
            t = time.perf_counter()
            jax.block_until_ready(episodes(jax.random.key(0)))
            compile_s = time.perf_counter() - t
            times = []
            for i in range(int(os.environ.get("PHYS_REPS", "5"))):
                t = time.perf_counter()
                jax.block_until_ready(episodes(jax.random.key(i + 1)))
                times.append(time.perf_counter() - t)
            check = [float(x) for x in episodes(jax.random.key(99))]
            row = {"model": model, "balloons": B, "compile_plus_first_s": compile_s, "episode_s": times, "check": check,
                   "steps_per_s_median": B * n_moves / float(np.median(times))}
            res["rows"].append(row)
            print(json.dumps(row), flush=True)
    _dump(res, out)


def train_speed(out, records, minutes=10.0):
    """Setup C's QR-DQN learner (balloongym.sim.qrdqn.make, unchanged) with BLE's balloon as its environment: qrdqn's
    module-level station env is swapped, in this process only, for a shim that flies balloongym.physics. Real ERA5
    training records, one per 960 vector steps. Throughput only: nothing is trained to completion or scored"""
    import types

    import jax
    import jax.numpy as jnp
    import numpy as np
    from balloongym import make_task, physics
    from balloongym.env import TRAIN_SEED_OFFSET, StationEnv, missions_for
    from balloongym.sim import qrdqn, station_env
    from balloongym.train import qr_for_step, transfer_seeds
    from balloongym.wind import Wind, load_record, persistence
    from typing import NamedTuple, Any

    model = sys.argv[-1] if sys.argv[-1] in ("ble", "kinematic") else "ble"
    task = make_task("station_keeping", physics=model)
    config = qr_for_step(qrdqn.QRConfig(layers=3, hidden=256, learning_rate=5e-5), task.step_minutes)
    winds = []
    for path in records:
        truth = load_record(path)
        winds.append(Wind(truth, persistence(truth)))
    groups = transfer_seeds(TRAIN_SEED_OFFSET, 2048, len(winds))
    cases = [missions_for(task, w, s) for w, s in zip(winds, groups)]
    env = StationEnv.build(task, winds[0])
    cfg = env.config._replace(sigma=3.2)
    env = StationEnv(task, cfg)
    day, hours = task.day_of_year, task.balloon.step_hours

    class S(NamedTuple):  # station_env.EnvState with the balloon's physics alongside
        e: Any
        ph: Any

        @property
        def balloon(self):
            return self.e.balloon

    def reset(config, start, slat, slon):
        ph = physics.start(start.altitude_km, start.lat, start.lon, start.hours, day)
        return S(station_env.reset(config, start._replace(altitude_km=physics.height_at_pressure(ph.pressure) / 1000.0), slat, slon), ph)

    def observe(config, forecast, s):
        return env._observe(forecast, s.e, s.ph)

    def env_step(config, truth, forecast, s, action):
        b, ph = physics.act(truth, s.e.balloon, s.ph, action, hours, day)
        e = station_env.after_move(config, truth, forecast, s.e, b, action)
        done = (e.move >= config.n_moves) | (ph.status != physics.OK)
        return S(e, ph), env._observe(forecast, e, ph), station_env.reward(config, e), done

    shim = types.SimpleNamespace(**{k: getattr(station_env, k) for k in dir(station_env) if not k.startswith("_")})
    shim.__dict__.update(reset=reset, observe=observe, env_step=env_step,
                                 obs_size=lambda n: station_env.obs_size(n) + physics.FEATURES)
    if model == "ble":
        qrdqn.env = shim  # this process only
    start, run, refresh = qrdqn.make(config, cfg, winds[0].truth, winds[0].earlier, cases[0], dynamic=True)
    key = jax.random.key(0)
    carry = start(key, winds[0].earlier, cases[0])
    rows, done, began, first = [], 0, time.monotonic(), None
    rng = np.random.default_rng(0)
    while time.monotonic() - began < minutes * 60:
        if done % 960 == 0:
            i = int(rng.integers(len(winds)))
            if done:
                carry = (carry[0], carry[1], refresh(jax.random.fold_in(key, done), winds[i].earlier, cases[i]), *carry[3:])
        t = time.monotonic()
        carry, (reward, loss) = run(carry, jax.random.fold_in(key, done + 1), 40, *winds[i], cases[i])
        jax.block_until_ready(loss)
        done += 40
        rows.append({"vector_steps": done, "transitions": done * config.envs, "seconds": time.monotonic() - t,
                     "wall": time.monotonic() - began, "reward": float(jnp.mean(reward))})
        if first is None:
            first = rows[-1]["wall"]
            print("first chunk (incl. compile)", first, flush=True)
    steady = [r for r in rows if r["wall"] > min(60.0, minutes * 30)] or rows
    rate = sum(40 * config.envs for _ in steady) / sum(r["seconds"] for r in steady)
    res = {"model": model, "device": str(jax.devices()[0]), "envs": config.envs, "records": [str(p) for p in records],
           "minutes": minutes, "vector_steps": done, "transitions": done * config.envs, "first_chunk_s": first,
           "transitions_per_s_after_first_minute": rate, "transitions_per_s_overall": done * config.envs / rows[-1]["wall"],
           "finite_rewards": bool(np.isfinite([r["reward"] for r in rows]).all())}
    print(res, flush=True)
    _dump(res, out)


# --- transfer --------------------------------------------------------------------------------------------------------


def transfer(out, runs_dir, valid_records):
    """The ERA5 `limited` arm's 5 seeds (params_best.npz) and drift on the 128 launches of 2021 validation, flown with
    the kinematic balloon and with BLE's (the 3 physics features dropped for the policies). 2021 only"""
    import dataclasses
    import datetime as dt
    import glob
    import os

    import jax
    import jax.numpy as jnp
    import numpy as np
    from balloongym import benchmark, make_task, physics
    from balloongym.sim import qrdqn
    from balloongym.train import VALIDATION_SEED_OFFSET, transfer_seeds
    from balloongym.wind import Wind, load_record, persistence

    paths = sorted(valid_records)
    for p in paths:
        if "2022" in os.path.basename(p):
            raise SystemExit(f"refusing a 2022 file: {p}")
    groups = transfer_seeds(VALIDATION_SEED_OFFSET, 128, len(paths))
    config = qrdqn.QRConfig(layers=3, hidden=256, learning_rate=5e-5)
    runs = sorted(glob.glob(os.path.join(runs_dir, "*", "params_best.npz")))
    policies = {"drift": None}
    for r in runs:
        with np.load(r) as f:
            n = 1 + max(int(k.split("_")[0]) for k in f.files)
            params = [[jnp.asarray(f[f"{i}_{j}"]) for j in range(2)] for i in range(n)]
        policies[os.path.basename(os.path.dirname(r))] = params
    res = {"runs": runs, "records": paths, "launches": sum(len(g) for g in groups), "by_policy": {}}
    loaded = {}
    for path in paths:
        truth = load_record(path)
        with np.load(path) as f:
            stamp = str(f["start_time"]) if "start_time" in f else os.environ["PHYS_START"]  # PHYS_START: local smoke only
        if not stamp.startswith("2021"):
            raise SystemExit(f"not 2021: {path} {stamp}")
        loaded[path] = (Wind(truth, persistence(truth)), float(dt.datetime.fromisoformat(stamp[:19]).timetuple().tm_yday), stamp)
    res["start_times"] = [loaded[p][2] for p in paths]
    for name, params in policies.items():
        for model in ("kinematic", "ble"):
            scores, failed, low = [], [], []
            for path, seeds in zip(paths, groups):
                w, day, _ = loaded[path]
                task = make_task("station_keeping", physics=model, day_of_year=day)
                if params is None:
                    pol = benchmark._stay
                elif model == "ble":
                    pol = (lambda p: lambda obs: qrdqn.act(p, obs[:-physics.FEATURES], config))(params)
                else:
                    pol = (lambda p: lambda obs: qrdqn.act(p, obs, config))(params)
                env_sigma = 3.2
                r = _evaluate_fixed_sigma(task, w, pol, seeds, env_sigma)
                scores += list(r["score"])
                failed += list(r.get("failed", np.zeros(len(seeds))))
                low += list(r.get("battery_min_wh", np.full(len(seeds), np.nan)))
            res["by_policy"].setdefault(name, {})[model] = {"twr50": scores, "failed": failed, "battery_min_wh": low}
            print(name, model, f"TWR50 {np.mean(scores):.4f} failed {int(np.sum(failed))} battery min {np.nanmin(low) if model == 'ble' else float('nan'):.0f}",
                  flush=True)
    _dump(res, out)


def _evaluate_fixed_sigma(task, w, policy, seeds, sigma):
    """benchmark.evaluate's policy flight with the forecast-correction scale fixed at training's 3.2 m/s"""
    import numpy as np
    from balloongym import benchmark
    from balloongym.env import StationEnv, missions_for

    env = StationEnv.build(task, w)
    env = StationEnv(task, env.config._replace(sigma=sigma))
    m = missions_for(task, w, seeds)
    n = env.config.n_moves
    if task.physics == "ble":
        twr, failed, low = (np.asarray(x, float) for x in benchmark.fly_station_ble(policy, env, w.truth, w.earlier, m))
        return {"score": np.rint(twr * n) / n, "failed": failed, "battery_min_wh": low}
    twr = np.asarray(benchmark.fly_station(policy, env.config, w.truth, w.earlier, m), float)
    return {"score": np.rint(twr * n) / n}


def summarize(out, speed_cpu, speed_gpu, train_kin, train_ble, transfer_path):
    """Merge the measured JSON into physics.json and add the transfer table: hours of 48 within 50 km, mean +- SD over
    the 5 seeds, and a 95% bootstrap interval over launches (launches resampled, the seed mean per resample)"""
    import numpy as np

    res = json.load(open(out)) if _exists(out) else {}
    res["speed"] = {"cpu_one_core": json.load(open(speed_cpu)), "gpu": json.load(open(speed_gpu)),
                    "ble_as_shipped_steps_per_s": 68.0, "ble_as_shipped_training_transitions_per_s": 23.2}
    res["training"] = {"kinematic": json.load(open(train_kin)), "ble": json.load(open(train_ble))}
    t = json.load(open(transfer_path))
    rng = np.random.default_rng(0)
    table = {}
    for model in ("kinematic", "ble"):
        seeds = [k for k in t["by_policy"] if k != "drift"]
        x = 48 * np.array([t["by_policy"][k][model]["twr50"] for k in seeds])  # (seeds, launches)
        per_seed = x.mean(1)
        idx = rng.integers(0, x.shape[1], (2000, x.shape[1]))
        boots = x[:, idx].mean(2).mean(0)
        failed = np.array([t["by_policy"][k][model]["failed"] for k in seeds])
        low = np.array([t["by_policy"][k][model]["battery_min_wh"] for k in seeds], float)
        d = 48 * np.array(t["by_policy"]["drift"][model]["twr50"])
        dboot = d[idx].mean(1)
        table[model] = {"policy_hours_mean": float(per_seed.mean()), "policy_hours_sd": float(per_seed.std(ddof=1)),
                        "policy_hours_by_seed": per_seed.tolist(), "policy_boot95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                        "policy_failed_launches": int(failed.sum()), "policy_battery_min_wh": float(np.nanmin(low)) if model == "ble" else None,
                        "policy_battery_min_wh_median_launch": float(np.nanmedian(low)) if model == "ble" else None,
                        "drift_hours": float(d.mean()), "drift_boot95": [float(np.percentile(dboot, 2.5)), float(np.percentile(dboot, 97.5))],
                        "drift_failed": int(np.sum(t["by_policy"]["drift"][model]["failed"])),
                        "drift_battery_min_wh": float(np.nanmin(t["by_policy"]["drift"][model]["battery_min_wh"])) if model == "ble" else None}
    seeds = [k for k in t["by_policy"] if k != "drift"]
    diff = 48 * (np.array([t["by_policy"][k]["ble"]["twr50"] for k in seeds]) - np.array([t["by_policy"][k]["kinematic"]["twr50"] for k in seeds]))
    idx = rng.integers(0, diff.shape[1], (2000, diff.shape[1]))
    table["ble_minus_kinematic"] = {"mean": float(diff.mean()), "by_seed": diff.mean(1).tolist(),
                                    "boot95": [float(np.percentile(diff[:, idx].mean(2).mean(0), 2.5)), float(np.percentile(diff[:, idx].mean(2).mean(0), 97.5))]}
    res["transfer"] = {"table": table, "seeds": seeds, "launches": t["launches"], "records": t["records"], "start_times": t.get("start_times")}
    _dump(res, out)
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "ble-traces":
        ble_traces(sys.argv[2])
    elif cmd == "bg-traces":
        bg_traces(sys.argv[2])
    elif cmd == "compare":
        r = compare(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else None)
        print(json.dumps(r["variables"], indent=1))
        print("applied agree", r["applied_agree_mean"], "failures", r["failures"])
    elif cmd == "speed":
        speed(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "train-speed":
        import os
        train_speed(sys.argv[2], [a for a in sys.argv[3:] if a.endswith(".npz")], float(os.environ.get("PHYS_MINUTES", "10")))
    elif cmd == "summarize":
        summarize(*sys.argv[2:8])
    elif cmd == "transfer":
        transfer(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        raise SystemExit(__doc__)
