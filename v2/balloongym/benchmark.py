"""Scoring: every controller, built in or your own, flown on the same launches and scored the paper's way.

    import balloongym as bg
    res = bg.evaluate(bg.task("station_keeping"), wind, "drift", seeds=range(4))
    res = bg.evaluate(task, wind, my_policy, seeds=range(4))     # my_policy(obs) -> action, in JAX
    res = bg.evaluate_split(task, my_policy, "test2022", records="records/era5_test_coarse")   # the paper's 384 launches
    bg.summary(res["score"])                                     # mean, IQM, 95% bootstrap interval

res["score"] is the task's headline score per launch: station keeping, the fraction of time within 50 km (TWR50);
area coverage, the time-mean share of the region covered; targeted observation, the share of (site, open window)
slots seen.

A policy is a function of one observation that JAX can trace (jax.numpy, no Python branching on values):
    station keeping           obs (112,) -> 0 up, 1 stay, 2 down (UP, STAY, DOWN); env.station_features names obs
                              with physics="ble", obs (115,): physics.FEATURES appended; BLE's actions (UP vents)
    area coverage, targeted   obs (balloons, features) -> a climb per balloon in [-1, 1] of the 1.1 km per 3 h rate
    observation               (missions.make_env describes obs)
It is flown on the paper's flight: station keeping's is qrdqn.evaluate's (3 min steps, the measured-kernel belief at
the fixed forecast scale), the fleet tasks' is missions.make_evaluate's (hourly decisions), scored in float64 by
balloongym.mission_scores.

Built-in controllers on station keeping and the fleet tasks:

    drift        never changes altitude: the floor (every task)
    steer        the fleet tasks' hand-written hourly rule on the uncorrected forecast (missions.steer)
    qrdqn        station keeping: a trained QR-DQN policy; pass params= and qr_config= (train.SETUP_C for the paper's)
    ppo          the fleet tasks: a trained fleet PPO policy (train.train_fleet); pass params=

The rest are the sweeps' controllers on station keeping and the on-hold reach, max_distance and waypoints tasks
(balloongym.sim.fleet unless noted):

    coast        never changes altitude: the floor
    fixed_plan   plans the whole flight once on the forecast, then flies it blind (fleet tasks)
    mpc          replans every move (station keeping: every 72 min) on the belief, the forecast corrected by the
                 readings: the GP belief on the fleet tasks, the measured kernel on station keeping
    mpc_blind    the same, readings set aside: plans on the forecast alone
    mpc_truth    plans on the true wind with the same horizon: what MPC would do with a perfect forecast
    hindsight    knows the true wind and plans the whole remaining flight every move: the ceiling (fleet tasks)
    greedy       MPC that looks only 3 h ahead (one move on the fleet tasks; balloongym.sim.fidelity.GREEDY_HOURS),
                 on the same belief and readings, replanning as often
    ppo          a trained PPO policy (balloongym.sim.rl.controller), acting on its mean; pass params=
    qrdqn        a trained QR-DQN policy (station keeping, balloongym.sim.qrdqn.evaluate); pass params=

Each launch uses the sweeps' keys for its seed (balloongym.sim.cells.keys) and starts at the seed's own time in
the record (balloongym.records.start_hours), so launch, start, forecast error and flight are the same for every
controller. With starts="zero" every launch is at hour 0, as the sweeps, and results compare with their rows.

The benchmark ranks controllers by raw `value` (higher is better). Station keeping uses the fraction of time
within 50 km (TWR50), and travel tasks use minus the summed cost (km).
"""

from __future__ import annotations

import dataclasses
import time

import jax
import jax.numpy as jnp
import numpy as np

from balloongym import missions, physics, splits
from balloongym.cooperation import fleet_mpc, ppo_controller
from balloongym.env import MEASURED_KERNEL, TEST_SEEDS, StationEnv, _after_move, draw_mission_for, missions_for
from balloongym.sim import fleet, qrdqn, rl, station_env
from balloongym.sim.belief import GPBelief, KernelBelief, MeasuredKernel, Truth, forecast
from balloongym.sim.cells import keys
from balloongym.sim.config import BeliefConfig
from balloongym.sim.dynamics import distance_km
from balloongym.sim.fidelity import GREEDY_HOURS
from balloongym.tasks import Task
from balloongym.wind import Wind, load

CONTROLLERS = ("drift", "coast", "greedy", "fixed_plan", "mpc", "mpc_blind", "mpc_truth", "hindsight", "ppo", "qrdqn")


def greedy(task: Task) -> Task:
    """The task with its reference MPC's horizon cut to 3 h"""
    return dataclasses.replace(task, planner=dataclasses.replace(task.planner, horizon=max(1, round(GREEDY_HOURS / task.balloon.step_hours))))


def _controller(task: Task, wind: Wind, name: str, mission, k_noise, params=None, policy_spec=None):
    if name == "greedy":
        return _controller(greedy(task), wind, "mpc", mission, k_noise)
    t = task
    truth = wind.truth
    if name == "coast":
        return fleet.coast(mission)
    if name == "mpc_truth":
        return fleet_mpc(t.balloon, t.planner, Truth(truth), t.objective, mission, 0, t.n_moves, t.radius_km, False, t.sharing, t.planning)
    if t.name == "station_keeping":
        sigma = StationEnv.build(t, wind).config.sigma
        believed = KernelBelief(wind.earlier, "measured", sigma, BeliefConfig(), MeasuredKernel.load(t.kernel or MEASURED_KERNEL))
        if name in ("mpc", "mpc_blind"):
            belief = believed if name == "mpc" else Truth(wind.earlier)
            return fleet_mpc(t.balloon, t.planner, belief, "station", mission, 0, t.n_moves, t.radius_km, name == "mpc", t.sharing, t.planning)
        raise ValueError(f"{name} is not run on station keeping")
    believed = GPBelief(t.belief, forecast(t.belief, k_noise, truth))
    if name in ("mpc", "mpc_blind"):
        return fleet_mpc(t.balloon, t.planner, believed, t.objective, mission, 0, t.n_moves, t.radius_km, name == "mpc", t.sharing, t.planning)
    if name == "fixed_plan":
        return fleet.fixed_plan(t.balloon, t.planner, believed, t.objective, mission, t.n_moves, 0, t.radius_km)
    if name == "hindsight":
        if t.planning == "joint":
            return fleet.hindsight(t.balloon, t.planner, truth, t.objective, mission, t.n_moves, t.radius_km)
        whole = dataclasses.replace(t.planner, horizon=t.n_moves)  # fleet.hindsight with each balloon planning alone
        return fleet_mpc(t.balloon, whole, Truth(truth), t.objective, mission, 0, t.n_moves, t.radius_km, True, "shared", "own")
    if name == "ppo":
        spec = policy_spec or rl.Spec(t.objective, t.n_balloons, True, t.n_moves, t.radius_km, t.balloon, t.belief)
        return ppo_controller(spec, truth, params, mission, rl.noise_from_key(t.belief, k_noise), jnp.asarray(t.belief.sigma), t.sharing)
    raise ValueError(f"no controller {name!r}; one of {CONTROLLERS}")


def evaluate(task: Task | missions.Mission, wind: Wind, controller, seeds=TEST_SEEDS, params=None, policy_spec=None, qr_config=None,
             log=None, out=None, controller_version: str | None = None) -> dict[str, np.ndarray]:
    """Per-launch arrays from flying `controller` (a name or a policy function) on launches `seeds`: score (the task's
    headline), value (higher is better), start_hours (when in the record each launch started), and per task more.
    With `out`, also writes the run's provenance there (balloongym.provenance), naming `controller_version`"""
    res = _evaluate(task, wind, controller, seeds, params, policy_spec, qr_config, log)
    if out is not None:
        from balloongym import provenance

        prov = provenance.make(task, controller, [provenance.piece(task, wind, seeds, res)], None, params, controller_version,
                               policy_spec=policy_spec, qr_config=qr_config)
        provenance.write(out, prov)
    return res


def _evaluate(task: Task | missions.Mission, wind: Wind, controller, seeds, params, policy_spec, qr_config, log) -> dict[str, np.ndarray]:
    if isinstance(task, missions.Mission):
        return _evaluate_mission(task, wind, controller, seeds, params)
    if callable(controller) or controller == "drift":
        return _evaluate_policy(task, wind, _stay if controller == "drift" else controller, seeds)
    if controller == "qrdqn":
        return _evaluate_qrdqn(task, wind, params, seeds, qr_config or qrdqn.QRConfig())
    out = {"value": [], "cost_km": [], "score": [], "start_hours": [], "seconds": []}
    for seed in seeds:
        _, k_noise, k_fly = keys(int(seed))
        mission = draw_mission_for(task, wind.truth, int(seed))
        c = _controller(task, wind, controller, mission, k_noise, params, policy_spec)
        began = time.perf_counter()
        if task.physics == "ble":  # BLE's balloon flies the controller's climbs (balloongym.physics)
            f = physics.fly(task.balloon, c, wind.truth, mission, task.objective, task.n_moves, k_fly, task.radius_km, task.day_of_year)
            out.setdefault("failed", []).append(float(f.failed))
        else:
            f = fleet.fly(task.balloon, c, wind.truth, mission, task.objective, task.n_moves, k_fly, task.radius_km)
        cost = float(f.cost_km)
        score = {"station": f.covered_fraction, "reach": f.arrived_count / task.n_balloons,
                 "targets": f.visited_count / task.task.n_targets, "escape": f.escape_final_km}[task.objective]
        out["cost_km"].append(cost)
        out["score"].append(float(score))
        out["value"].append(float(f.covered_fraction) if task.objective == "station" else -cost)  # a fleet: some balloon within
        out["start_hours"].append(float(mission.starts.hours[0]))
        out["seconds"].append(time.perf_counter() - began)
        if log:
            log(f"{task.name} {controller} seed {seed}: cost {cost:.0f} km, score {float(score):.3f}")
    return {k: np.array(v) for k, v in out.items()}


def _stay(obs: jax.Array) -> jax.Array:
    return jnp.array(station_env.STAY)


def fly_station(policy, config: station_env.EnvConfig, truth, forecast, m) -> jax.Array:
    """The fraction of steps ending within the radius (TWR50) per launch of `m`, flown by `policy(obs) -> action`:
    qrdqn.evaluate's flight with any policy"""

    def one(start, slat, slon):
        s = station_env.reset(config, start, slat, slon)

        def stepper(carry, _):
            s, obs = carry
            s, obs, _, _ = station_env.env_step(config, truth, forecast, s, jnp.asarray(policy(obs)).reshape(()))
            inside = distance_km(s.balloon.lat, s.balloon.lon, slat, slon) < config.radius_km
            return (s, obs), inside

        _, inside = jax.lax.scan(stepper, (s, station_env.observe(config, forecast, s)), None, length=config.n_moves)
        return jnp.mean(inside)

    return jax.jit(jax.vmap(one))(m.start, m.station_lat, m.station_lon)


def fly_station_ble(policy, env: StationEnv, truth, forecast, m, energy: bool = False) -> tuple[jax.Array, ...]:
    """fly_station with BLE's balloon (balloongym.physics), StationEnv's step: (TWR50, failed, lowest battery Wh) per
    launch, and with energy=True also the Wh the pump drew and the battery's net change. The policy sees the
    observation with physics.FEATURES appended. A balloon that fails flies on to the end of the episode, drifting at
    its last height, so every launch is scored over the same steps"""
    config, day, hours = env.config, env.task.day_of_year, env.task.balloon.step_hours

    def one(start, slat, slon):
        ph = physics.start(start.altitude_km, start.lat, start.lon, start.hours, day)
        s = station_env.reset(config, start._replace(altitude_km=physics.height_at_pressure(ph.pressure) / 1000.0), slat, slon)
        start_wh = ph.battery_wh

        def stepper(carry, _):
            s, ph, obs, low, wh = carry
            action = jnp.asarray(policy(obs)).reshape(())
            b, ph, used = physics.act_metered(truth, s.balloon, ph, action, hours, day)
            s = _after_move(config, truth, forecast, s, b, action)
            inside = distance_km(s.balloon.lat, s.balloon.lon, slat, slon) < config.radius_km
            return (s, ph, env._observe(forecast, s, ph), jnp.minimum(low, ph.battery_wh), wh + used), inside

        first = (s, ph, env._observe(forecast, s, ph), ph.battery_wh, jnp.zeros_like(ph.battery_wh))
        (_, ph, _, low, wh), inside = jax.lax.scan(stepper, first, None, length=config.n_moves)
        out = (jnp.mean(inside), ph.status != physics.OK, low)
        return (*out, wh, ph.battery_wh - start_wh) if energy else out

    return jax.jit(jax.vmap(one))(m.start, m.station_lat, m.station_lon)


def _evaluate_policy(task: Task, wind: Wind, policy, seeds) -> dict[str, np.ndarray]:
    if task.name != "station_keeping" or task.n_balloons != 1:
        raise ValueError("a policy function flies station keeping with one balloon, or a fleet task (balloongym.task); "
                         "use the Gymnasium environment for the others")
    if task.physics == "ble":
        return _evaluate_policy_ble(task, wind, policy, seeds)
    env = StationEnv.build(task, wind)
    m = missions_for(task, wind, seeds)
    began = time.perf_counter()
    n = env.config.n_moves
    twr = np.rint(np.asarray(fly_station(policy, env.config, wind.truth, wind.earlier, m), float) * n) / n  # steps inside / steps, exactly
    seconds = np.full(len(twr), (time.perf_counter() - began) / len(twr))
    return {"value": twr, "score": twr, "cost_km": np.full(len(twr), np.nan), "start_hours": np.asarray(m.start.hours), "seconds": seconds}


def _evaluate_policy_ble(task: Task, wind: Wind, policy, seeds) -> dict[str, np.ndarray]:
    env = StationEnv.build(task, wind)
    m = missions_for(task, wind, seeds)
    began = time.perf_counter()
    n = env.config.n_moves
    twr, failed, low, pump, change = (np.asarray(x, float) for x in fly_station_ble(policy, env, wind.truth, wind.earlier, m, energy=True))
    twr = np.rint(twr * n) / n
    seconds = np.full(len(twr), (time.perf_counter() - began) / len(twr))
    return {"value": twr, "score": twr, "cost_km": np.full(len(twr), np.nan), "start_hours": np.asarray(m.start.hours), "seconds": seconds,
            "failed": failed, "battery_min_wh": low, "pump_wh": pump, "battery_change_wh": change}


def _evaluate_qrdqn(task: Task, wind: Wind, params, seeds, c: qrdqn.QRConfig) -> dict[str, np.ndarray]:
    if task.name != "station_keeping" or task.n_balloons != 1:
        raise ValueError("QR-DQN is trained and scored on station keeping, one balloon")
    if task.physics != "kinematic":
        raise ValueError("QR-DQN is scored by the simulator's station_env, the kinematic balloon; fly it through the env for BLE's")
    params = jax.tree.map(jnp.asarray, params)
    return _evaluate_policy(task, wind, lambda obs: qrdqn.act(params, obs, c), seeds)


def _evaluate_mission(m: missions.Mission, wind: Wind, controller, seeds, params=None) -> dict[str, np.ndarray]:
    began = time.perf_counter()
    drawn, flown = missions.flights(m, wind, controller, seeds, params)
    rows = [missions.score(m.task, m.cfg, d, f) for d, f in zip(drawn, flown)]
    out = {k: np.array([r[k] for r in rows], float) for k in missions.METRICS[m.task]}
    out["score"] = out["value"] = out[missions.HEADLINE[m.task]]
    if m.ble:
        out.update({k: np.array([f[k] for f in flown], float) for k in (*missions.ENERGY, "failed")})
    out["start_hours"] = np.array([float(d.start.hours[0]) for d in drawn])
    out["seconds"] = np.full(len(drawn), (time.perf_counter() - began) / len(drawn))
    return out


def evaluate_split(task: Task | missions.Mission, controller, split: str = "test2022", records=None, out=None,
                   controller_version: str | None = None, **kwargs) -> dict[str, np.ndarray]:
    """evaluate's per-launch arrays over every window of a benchmark split (splits.TEST: the paper's 384 launches of
    2022), plus each launch's seed and its window's start; `records` is the folder holding the split's records.
    With `out`, also writes the run's provenance there (balloongym.provenance), naming `controller_version`"""
    if records is None:
        raise ValueError("records= is the folder holding the split's records (balloongym.splits)")
    res, pieces = _evaluate_windows(task, controller, split, records, keep=out is not None, **kwargs)
    if out is not None:
        from balloongym import provenance

        settings = {k: v for k, v in kwargs.items() if k not in ("params", "log")}
        provenance.write(out, provenance.make(task, controller, pieces, list(splits.get(split).windows), kwargs.get("params"),
                                              controller_version, **settings))
    return res


def _evaluate_windows(task: Task | missions.Mission, controller, split, records, keep: bool = False, **kwargs):
    """(evaluate_split's arrays, each window's provenance piece if `keep`), one record loaded at a time"""
    parts, pieces = [], []
    for window in splits.get(split).windows:
        path = splits.record_path(records, window)
        wind = load(str(path))
        res = evaluate(task, wind, controller, seeds=window.seeds, **kwargs)
        res["seed"] = np.array(window.seeds)
        res["window"] = np.array([window.start.isoformat()] * len(window.seeds))
        parts.append(res)
        if keep:
            from balloongym import provenance

            pieces.append(provenance.piece(task, wind, window.seeds, res, record=path, start=window.start))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, pieces


def summary(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """{mean, iqm (interquartile mean, Agarwal et al. 2021), low and high (a 95% bootstrap interval of the mean), n}"""
    x = np.sort(np.asarray(values, float))
    q = len(x) // 4
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, (n_boot, len(x))).mean(axis=1)
    return {"mean": float(x.mean()), "iqm": float(x[q: len(x) - q].mean()),
            "low": float(np.percentile(boots, 2.5)), "high": float(np.percentile(boots, 97.5)), "n": len(x)}
