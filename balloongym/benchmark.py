"""Scoring: every controller, built in or your own, flown on the same launches and scored the same way.

    import balloongym as bg
    res = bg.evaluate("station_keeping", wind, "drift", seeds=4)
    res = bg.evaluate("station_keeping", wind, my_policy, seeds=4)                # my_policy(obs) -> action, in JAX
    res = bg.evaluate_split("area_coverage", "greedy_steering", "test2022")       # the 384 test launches of 2022
    bg.summary(res["score"])                                                      # mean, IQM, 95% bootstrap interval
    bg.compare(res, other)                                                        # paired difference, launch by launch

res["score"] is the mission's score per launch: station keeping, the fraction of time within 50 km (TWR50); area
coverage, the time-mean share of the region covered; targeted observation, the share of (site, open window) pairs seen.

Controllers (CONTROLLERS lists them by mission):

    drift             holds its launch altitude (every mission)
    fompc             station keeping: replans every 72 min over a 12 h horizon on the corrected forecast
    greedy_steering   fleet missions: each hour, each balloon in turn takes the altitude whose forecast track adds
                      most to the score
    qrdqn             station keeping: a trained QR-DQN policy, params=
    ppo               every mission: a trained PPO policy, params=. Station keeping's holds each command for 10 steps

balloongym.policies has the published params. Station keeping also takes two diagnostics: mpc_truth is fompc planning
on the true wind, mpc_blind is fompc without its wind readings.

A policy function maps one observation to an action, in JAX (jax.numpy, no Python branching on values):

    station keeping   obs (features,) -> an integer: 0 up, 1 stay, 2 down (UP, STAY, DOWN). A fleet of N on one
                      station: obs (N, features) -> N integers
    fleet missions    obs (balloons, features) -> a climb per balloon in [-1, 1] of the climb rate

It is asked at every decision (3 min on station keeping, 1 h on the fleet missions), or with repeat=k at every k-th,
its action held in between. Scoring is every 3 min either way.

A launch is fixed by its seed and the wind: start time, positions and sites are the same for every controller.
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from balloongym import missions, physics, policies, provenance, splits
from balloongym.config import Config, reference
from balloongym.cooperation import fleet_mpc, ppo_controller
from balloongym.env import MEASURED_KERNEL, TEST_SEEDS, StationEnv, StationFleetEnv, draw_mission_for, missions_for, seen_forecast
from balloongym.sim import fleet, ppo_station, qrdqn, rl, station_env
from balloongym.sim.belief import GPBelief, KernelBelief, MeasuredKernel, Truth, forecast
from balloongym.sim.cells import keys
from balloongym.sim.config import BeliefConfig
from balloongym.sim.dynamics import distance_km
from balloongym.sim.fidelity import GREEDY_HOURS
from balloongym.tasks import Task
from balloongym.wind import Wind, load

CONTROLLERS = {"station_keeping": ("drift", "fompc", "qrdqn", "ppo"),
               "area_coverage": ("drift", "greedy_steering", "ppo"),
               "targeted_observation": ("drift", "greedy_steering", "ppo")}
ALIASES = {"fompc": "mpc", **missions.ALIASES}  # documented name: the simulator's
DIAGNOSTICS = ("coast", "greedy", "mpc_blind", "mpc_truth")  # further planners station keeping flies
OTHER_TASKS = ("coast", "greedy", "fixed_plan", "mpc", "mpc_blind", "mpc_truth", "hindsight", "ppo")  # reach, max_distance, waypoints

Policy = Callable[[jax.Array], jax.Array]


def evaluate(task: str | Config | Task | missions.Mission, wind: Wind, controller: str | Policy, seeds: int | Iterable[int] = TEST_SEEDS,
             params=None, repeat: int | None = None, *, policy_spec: rl.Spec | None = None, qr_config: qrdqn.QRConfig | None = None,
             log=None, out: str | Path | None = None, controller_version: str | None = None) -> dict[str, np.ndarray]:
    """Fly `controller` (a name or a policy function) from each launch seed in `wind`. An integer `seeds` means range(n).

    `task` is a mission's name, a Config, or what bg.task builds. `params` are a trained policy's weights. `repeat` holds
    a policy's action for that many decisions (default 1; station keeping's ppo, 10).

    Returns arrays with one entry per launch: score, seed, start_hours (when in the record it started) and the
    mission's further metrics. With `out`, also writes the run's provenance there (balloongym.provenance), naming
    `controller_version`. qr_config defaults to what the weights' shapes say; policy_spec is for the policies of
    train.train_ppo."""
    task, seeds = resolve(task), seed_list(seeds)
    res = _evaluate(task, wind, controller, seeds, params, repeat, policy_spec, qr_config, log)
    res["seed"] = np.array(seeds)
    if out is not None:
        pieces = [provenance.piece(task, wind, seeds, res)]
        provenance.write(out, provenance.make(task, controller, pieces, None, params, controller_version, repeat=repeat,
                                              policy_spec=policy_spec, qr_config=qr_config))
    return res


def evaluate_split(task: str | Config | Task | missions.Mission, controller: str | Policy, split: str | splits.Split = "test2022",
                   records: str | Path | None = None, out: str | Path | None = None, controller_version: str | None = None,
                   **settings) -> dict[str, np.ndarray]:
    """evaluate's arrays over every launch of a benchmark split: "test2022" (384 launches) or "valid2021" (128), plus the
    start of each launch's weather window. The split's records are downloaded on first use
    (balloongym.splits), or read from the folder `records`. `settings` are evaluate's params, repeat and the rest.

    The powered balloon flies under each window's own date unless the task sets day_of_year."""
    task = resolve(task)
    res, pieces = _evaluate_windows(task, controller, split, records, keep=out is not None, **settings)
    if out is not None:
        given = {k: v for k, v in settings.items() if k not in ("params", "log")}
        provenance.write(out, provenance.make(task, controller, pieces, list(splits.get(split).windows), settings.get("params"),
                                              controller_version, **given))
    return res


def resolve(task: str | Config | Task | missions.Mission) -> Task | missions.Mission:
    """The Task or Mission that a mission's name or a Config describes"""
    if isinstance(task, str):
        task = reference(task)
    return task.build() if isinstance(task, Config) else task


def seed_list(seeds: int | Iterable[int]) -> list[int]:
    """Launch seeds as a list; an integer n means 0 to n - 1"""
    return list(range(seeds)) if isinstance(seeds, (int, np.integer)) else [int(s) for s in seeds]


def _evaluate_windows(task: Task | missions.Mission, controller, split, records, keep: bool = False, **settings):
    """(evaluate_split's arrays, each window's provenance piece if `keep`), one record loaded at a time"""
    split = splits.get(split)
    parts, pieces = [], []
    for window in split.windows:
        path = splits.record_path(split, window, records)
        wind = load(str(path))
        here = _on_day(task, window.start.timetuple().tm_yday)
        res = evaluate(here, wind, controller, seeds=window.seeds, **settings)
        res["window"] = np.array([window.start.isoformat()] * len(window.seeds))
        parts.append(res)
        if keep:
            pieces.append(provenance.piece(here, wind, window.seeds, res, record=path, start=window.start))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, pieces


def _on_day(task: Task | missions.Mission, day: int) -> Task | missions.Mission:
    """The powered balloon's task with the sun of `day` of the year, unless it sets a day itself"""
    fleet_mission = isinstance(task, missions.Mission)
    holder = task.cfg if fleet_mission else task
    if holder.physics != "ble" or holder.day_of_year is not None:
        return task
    dated = dataclasses.replace(holder, day_of_year=float(day))
    return dataclasses.replace(task, cfg=dated) if fleet_mission else dated


# --- choosing the flight ------------------------------------------------------------------------------------------------


def _evaluate(task: Task | missions.Mission, wind: Wind, controller, seeds: list[int], params, repeat, policy_spec, qr_config, log):
    if callable(controller):
        policy, name = controller, None
    else:
        policy, name = None, _known(task, controller)
        if name in ("qrdqn", "ppo") and params is None:
            raise ValueError(f"{controller} needs params=, a trained policy's weights: bg.pretrained(mission, {controller!r}, seed=1), "
                             "or your own from balloongym.train")
        if repeat is not None and name not in ("qrdqn", "ppo"):
            raise ValueError(f"repeat holds a policy's action; {controller} keeps its own schedule")
    if repeat is not None and repeat < 1:
        raise ValueError("repeat is at least 1")

    if isinstance(task, missions.Mission):
        return _evaluate_mission(task, wind, policy or name, seeds, params, repeat or 1)
    if task.name != "station_keeping":
        if policy:
            raise ValueError(f"a policy function flies station keeping or a fleet mission, not {task.name}; step its Gymnasium environment")
        return _evaluate_planner(task, wind, name, seeds, params, policy_spec, log)

    if name == "drift":
        policy = _stay
    elif name in ("qrdqn", "ppo"):
        _check_weights(params, "qrdqn" if name == "qrdqn" else "station ppo", _station(task, wind), wind)
        params = jax.tree.map(jnp.asarray, params)
        if name == "qrdqn":
            c = qr_config or qrdqn.QRConfig(atoms=params[-1][0].shape[1] // qrdqn.N_ACTIONS)
            policy = lambda obs: qrdqn.act(params, obs, c)
        else:
            policy, repeat = lambda obs: ppo_station.act(params, obs), repeat or ppo_station.STATION_PPO.repeat
    if policy:
        return _evaluate_policy(task, wind, policy, seeds, repeat or 1)
    return _evaluate_planner(task, wind, name, seeds, params, policy_spec, log)


def _known(task: Task | missions.Mission, name: str) -> str:
    """The simulator's name for a controller, checked against the mission; "drift" is "coast" off the three missions"""
    mission = task.name
    if mission not in CONTROLLERS:
        if name not in OTHER_TASKS and name != "drift":
            raise ValueError(f"no controller {name!r} on {mission}: one of {', '.join(('drift', *OTHER_TASKS))}")
        return "coast" if name == "drift" else name
    documented = CONTROLLERS[mission]
    known = {*documented, *(ALIASES[n] for n in documented if n in ALIASES), *(DIAGNOSTICS if mission == "station_keeping" else ())}
    if name not in known:
        hint = "; the hand-written steering rule is 'greedy_steering'" if name == "greedy" else ""
        raise ValueError(f"no controller {name!r} on {mission}: one of {', '.join(documented)}, or a policy function{hint}")
    return ALIASES.get(name, name)


def _check_weights(params, want: str, env, wind: Wind) -> None:
    """The weights are the right learner's and read as many entries as the observation has"""
    if policies.learner(params) != want:
        raise ValueError(f"these are {policies.learner(params)} weights, not {want} weights")
    size = env.obs_size(wind.truth.altitude_km.shape[0])
    if policies.n_inputs(params) != size:
        raise ValueError(f"the policy reads {policies.n_inputs(params)} observation entries and this configuration gives {size}: "
                         "match the wind's levels and the task's settings to its training (physics_features=False gives the "
                         "powered balloon the kinematic observation)")


def _check_policy(policy: Policy, obs_shape: tuple[int, ...], integer: bool) -> None:
    """The policy function returns one number per balloon, an integer where the actions are up, stay and down"""
    out = jax.eval_shape(policy, jax.ShapeDtypeStruct(obs_shape, jnp.float32))
    want = "one number" if len(obs_shape) == 1 else f"{obs_shape[0]} numbers, one per balloon"
    allowed = ((), (1,)) if len(obs_shape) == 1 else ((), (obs_shape[0],))
    if not hasattr(out, "shape") or out.shape not in allowed:
        got = getattr(out, "shape", type(out).__name__)
        raise ValueError(f"the policy returned shape {got} for an observation of shape {obs_shape}; it must return {want}")
    if integer and not jnp.issubdtype(out.dtype, jnp.integer):
        raise ValueError(f"the policy returned {out.dtype}; station keeping's actions are integers: 0 up, 1 stay, 2 down")


# --- flying -------------------------------------------------------------------------------------------------------------


def _stay(obs: jax.Array) -> jax.Array:
    return jnp.full(obs.shape[:-1], station_env.STAY)


def _view(obs: jax.Array, held: jax.Array, move: jax.Array, repeat: int) -> jax.Array:
    """What the policy sees at step `move`: the observation every `repeat` steps, else the last one seen, which leaves
    its action unchanged"""
    return obs if repeat == 1 else jnp.where(move % repeat == 0, obs, held)


def fly_station(policy: Policy, config: station_env.EnvConfig, truth, forecast, m, repeat: int = 1) -> jax.Array:
    """The share of steps ending within the radius (TWR50) per launch of `m`, flown by the policy"""

    def one(start, slat, slon):
        s = station_env.reset(config, start, slat, slon)
        obs = station_env.observe(config, forecast, s)

        def stepper(carry, move):
            s, obs, view = carry
            view = _view(obs, view, move, repeat)
            s, obs, _, _ = station_env.env_step(config, truth, forecast, s, jnp.asarray(policy(view)).reshape(()))
            return (s, obs, view), distance_km(s.balloon.lat, s.balloon.lon, slat, slon) < config.radius_km

        return jnp.mean(jax.lax.scan(stepper, (s, obs, obs), jnp.arange(config.n_moves))[1])

    return jax.jit(jax.vmap(one))(m.start, m.station_lat, m.station_lon)


def fly_station_ble(policy: Policy, env: StationEnv, truth, forecast, m, energy: bool = False, repeat: int = 1) -> tuple[jax.Array, ...]:
    """fly_station with the powered balloon (balloongym.physics): (TWR50, failed, lowest battery Wh) per launch, and with
    energy=True also the Wh the pump drew and the battery's net change. A balloon that fails flies on to the end of the
    episode, drifting at its last height, so every launch is scored over the same steps"""
    config, day, hours = env.config, env.task.sun_day, env.task.balloon.step_hours

    def one(start, slat, slon):
        ph = physics.start(start.altitude_km, start.lat, start.lon, start.hours, day)
        s = station_env.reset(config, start._replace(altitude_km=physics.height_at_pressure(ph.pressure) / 1000.0), slat, slon)
        start_wh, obs = ph.battery_wh, env._observe(forecast, s, ph)

        def stepper(carry, move):
            s, ph, obs, view, low, wh = carry
            view = _view(obs, view, move, repeat)
            action = jnp.asarray(policy(view)).reshape(())
            b, ph, used = physics.act_metered(truth, s.balloon, ph, action, hours, day)
            s = station_env.after_move(config, truth, forecast, s, b, action)
            inside = distance_km(s.balloon.lat, s.balloon.lon, slat, slon) < config.radius_km
            return (s, ph, env._observe(forecast, s, ph), view, jnp.minimum(low, ph.battery_wh), wh + used), inside

        first = (s, ph, obs, obs, ph.battery_wh, jnp.zeros_like(ph.battery_wh))
        (_, ph, _, _, low, wh), inside = jax.lax.scan(stepper, first, jnp.arange(config.n_moves))
        out = (jnp.mean(inside), ph.status != physics.OK, low)
        return (*out, wh, ph.battery_wh - start_wh) if energy else out

    return jax.jit(jax.vmap(one))(m.start, m.station_lat, m.station_lon)


def fly_station_fleet(policy: Policy, env: StationFleetEnv, wind: Wind, m, repeat: int = 1) -> tuple[jax.Array, jax.Array]:
    """A fleet on one station: (the share of steps ending with some balloon within the radius, the balloons that
    failed) per launch"""

    def one(mission):
        obs, s = env.reset_to(wind, mission)

        def stepper(carry, move):
            s, obs, view = carry
            view = _view(obs, view, move, repeat)
            obs, s, *_ = env.step(wind, s, policy(view))
            return (s, obs, view), None

        (s, _, _), _ = jax.lax.scan(stepper, (s, obs, obs), jnp.arange(env.config.n_moves))
        return env.score(s), jnp.sum(s.physics.status != physics.OK) if env.task.physics == "ble" else jnp.array(0)

    return jax.jit(jax.vmap(one))(m)


# --- the per-launch arrays ------------------------------------------------------------------------------------------------


def _station(task: Task, wind: Wind) -> StationEnv | StationFleetEnv:
    return (StationEnv if task.n_balloons == 1 else StationFleetEnv).build(task, wind)


def _evaluate_policy(task: Task, wind: Wind, policy: Policy, seeds: list[int], repeat: int) -> dict[str, np.ndarray]:
    env, m = _station(task, wind), missions_for(task, wind, seeds)
    seen, n = seen_forecast(task, wind), task.n_moves
    size = env.obs_size(wind.truth.altitude_km.shape[0])
    _check_policy(policy, (size,) if task.n_balloons == 1 else (task.n_balloons, size), integer=True)
    began = time.perf_counter()
    if task.n_balloons > 1:
        twr, failed = fly_station_fleet(policy, env, wind, m, repeat)
        extra = {"failed": np.asarray(failed, float)} if task.physics == "ble" else {}
        start_hours = m.starts.hours[:, 0]
    else:
        start_hours, extra = m.start.hours, {}
        if task.physics == "ble":
            twr, *rest = fly_station_ble(policy, env, wind.truth, seen, m, energy=True, repeat=repeat)
            extra = dict(zip(("failed", "battery_min_wh", "pump_wh", "battery_change_wh"), (np.asarray(x, float) for x in rest)))
        else:
            twr = fly_station(policy, env.config, wind.truth, seen, m, repeat)
    twr = np.rint(np.asarray(twr, float) * n) / n  # steps inside / steps, exactly
    seconds = np.full(len(twr), (time.perf_counter() - began) / len(twr))
    return {"value": twr, "score": twr, "start_hours": np.asarray(start_hours), "seconds": seconds, **extra}


def _evaluate_mission(m: missions.Mission, wind: Wind, controller, seeds: list[int], params, repeat: int) -> dict[str, np.ndarray]:
    env = missions.make_env(m)
    if callable(controller):
        _check_policy(controller, (m.cfg.n_balloons, env.obs_size(wind.truth.altitude_km.shape[0])), integer=False)
    elif controller == "ppo":
        _check_weights(params, "fleet ppo", env, wind)
    began = time.perf_counter()
    drawn, flown = missions.flights(m, wind, controller, seeds, params, repeat=repeat)
    rows = [missions.score(m.task, m.cfg, d, f) for d, f in zip(drawn, flown)]
    out = {k: np.array([r[k] for r in rows], float) for k in missions.METRICS[m.task]}
    out["score"] = out["value"] = out[missions.HEADLINE[m.task]]
    if m.ble:
        out.update({k: np.array([f[k] for f in flown], float) for k in (*missions.ENERGY, "failed")})
    out["start_hours"] = np.array([float(d.start.hours[0]) for d in drawn])
    out["seconds"] = np.full(len(drawn), (time.perf_counter() - began) / len(drawn))
    return out


def _evaluate_planner(task: Task, wind: Wind, name: str, seeds: list[int], params, policy_spec, log) -> dict[str, np.ndarray]:
    """The controllers that choose a climb per move from the simulator's planner (balloongym.sim.fleet)"""
    out = {"value": [], "cost_km": [], "score": [], "start_hours": [], "seconds": []}
    for seed in seeds:
        _, k_noise, k_fly = keys(seed)
        mission = draw_mission_for(task, wind.truth, seed)
        c = _controller(task, wind, name, mission, k_noise, params, policy_spec)
        began = time.perf_counter()
        if task.physics == "ble":
            f = physics.fly(task.balloon, c, wind.truth, mission, task.objective, task.n_moves, k_fly, task.radius_km, task.sun_day)
            out.setdefault("failed", []).append(float(f.failed))
        else:
            f = fleet.fly(task.balloon, c, wind.truth, mission, task.objective, task.n_moves, k_fly, task.radius_km)
        cost = float(f.cost_km)
        score = {"station": f.covered_fraction, "reach": f.arrived_count / task.n_balloons,
                 "targets": f.visited_count / task.task.n_targets, "escape": f.escape_final_km}[task.objective]
        out["cost_km"].append(cost)
        out["score"].append(float(score))
        out["value"].append(float(f.covered_fraction) if task.objective == "station" else -cost)
        out["start_hours"].append(float(mission.starts.hours[0]))
        out["seconds"].append(time.perf_counter() - began)
        if log:
            log(f"{task.name} {name} seed {seed}: score {float(score):.3f}")
    return {k: np.array(v) for k, v in out.items()}


def _controller(task: Task, wind: Wind, name: str, mission, k_noise, params=None, policy_spec=None):
    if name == "greedy":  # the MPC with its horizon cut to 3 h
        short = dataclasses.replace(task.planner, horizon=max(1, round(GREEDY_HOURS / task.balloon.step_hours)))
        return _controller(dataclasses.replace(task, planner=short), wind, "mpc", mission, k_noise)
    t = task
    truth = wind.truth
    if name == "coast":
        return fleet.coast(mission)
    if name == "mpc_truth":
        return fleet_mpc(t.balloon, t.planner, Truth(truth), t.objective, mission, 0, t.n_moves, t.radius_km, False, t.sharing, t.planning)
    if t.name == "station_keeping":
        seen = seen_forecast(t, wind)
        sigma = StationEnv.build(t, wind).config.sigma
        believed = KernelBelief(seen, "measured", sigma, BeliefConfig(), MeasuredKernel.load(t.kernel or MEASURED_KERNEL))
        reads = name == "mpc" and t.sharing != "none"
        return fleet_mpc(t.balloon, t.planner, believed if reads else Truth(seen), "station", mission, 0, t.n_moves, t.radius_km, reads,
                         t.sharing if reads else "shared", t.planning)
    believed = GPBelief(t.belief, forecast(t.belief, k_noise, truth))
    if name in ("mpc", "mpc_blind"):
        return fleet_mpc(t.balloon, t.planner, believed, t.objective, mission, 0, t.n_moves, t.radius_km, name == "mpc",
                         t.sharing, t.planning)
    if name == "fixed_plan":
        return fleet.fixed_plan(t.balloon, t.planner, believed, t.objective, mission, t.n_moves, 0, t.radius_km)
    if name == "hindsight":
        if t.planning == "joint":
            return fleet.hindsight(t.balloon, t.planner, truth, t.objective, mission, t.n_moves, t.radius_km)
        whole = dataclasses.replace(t.planner, horizon=t.n_moves)  # fleet.hindsight with each balloon planning alone
        return fleet_mpc(t.balloon, whole, Truth(truth), t.objective, mission, 0, t.n_moves, t.radius_km, True, "shared", "own")
    spec = policy_spec or rl.Spec(t.objective, t.n_balloons, True, t.n_moves, t.radius_km, t.balloon, t.belief)
    return ppo_controller(spec, truth, params, mission, rl.noise_from_key(t.belief, k_noise), jnp.asarray(t.belief.sigma), t.sharing)


# --- summaries ------------------------------------------------------------------------------------------------------------


def summary(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """{mean, iqm (interquartile mean, Agarwal et al. 2021), low and high (a 95% bootstrap interval of the mean), n}"""
    x = np.sort(np.asarray(values, float))
    q = len(x) // 4
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, (n_boot, len(x))).mean(axis=1)
    return {"mean": float(x.mean()), "iqm": float(x[q: len(x) - q].mean()),
            "low": float(np.percentile(boots, 2.5)), "high": float(np.percentile(boots, 97.5)), "n": len(x)}


def compare(a: dict | str | Path, b: dict | str | Path) -> dict[str, float]:
    """The paired difference in score, a minus b, over the same launches: {mean, low, high, n}, with a 95% bootstrap
    interval. Each side is what evaluate or evaluate_split returned, or a provenance file (or its contents). Raises
    ValueError unless both flew the same launches."""
    a, b = _launches(a), _launches(b)
    if set(a) != set(b):
        odd = sorted(set(a) ^ set(b), key=str)
        raise ValueError(f"the two runs flew different launches: {len(odd)} are in only one of them, such as seed {odd[0][1]}")
    for key, (_, launch) in a.items():
        differ = [k for k in launch if k in b[key][1] and launch[k] != b[key][1][k]]
        if differ:
            raise ValueError(f"the two runs flew different launches: seed {key[1]} differs in {', '.join(differ)}")
    s = summary(np.array([a[key][0] - b[key][0] for key in a]))
    return {k: s[k] for k in ("mean", "low", "high", "n")}


def _launches(run: dict | str | Path) -> dict[tuple, tuple[float, dict]]:
    """{(start of the weather window, seed): (score, what else is known of the launch)}"""
    if not isinstance(run, dict):
        run = json.loads(Path(run).read_text())
    run = run.get("provenance", run)
    if "launches" in run:  # a provenance file describes each launch in full
        records = {r["file"]: r for r in run["records"]}
        rows = []
        for launch in run["launches"]:
            record = records[launch["record"]]
            known = {k: v for k, v in launch.items() if k not in ("seed", "results", "record", "start_utc")}
            rows.append(((record["start_time"], launch["seed"]), launch["results"]["score"], {**known, "record": record["sha256"]}))
    else:
        windows = run.get("window", [None] * len(run["score"]))
        rows = [((None if w is None else str(w), int(seed)), float(score), {"start_hours": float(hours)})
                for w, seed, score, hours in zip(windows, run["seed"], run["score"], run["start_hours"])]
    out = {key: (score, launch) for key, score, launch in rows}
    if len(out) < len(rows):
        raise ValueError("a launch appears twice in one run")
    return out
