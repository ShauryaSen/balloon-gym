"""Trainers for the benchmark's learned baselines.

    params, curve = train_qrdqn(bg.task("station_keeping"), wind)               # QR-DQN, SETUP_C
    params, curve = train_station_ppo(bg.task("station_keeping"), wind)         # PPO, STATION_PPO
    params, curve = train_fleet(bg.task("area_coverage"), wind)                 # PPO shared by the fleet, FLEET_RL

SETUP_C, STATION_PPO and FLEET_RL are the published policies' settings. Each trainer takes one Wind or a sequence of
them, flies its training launches there, scores the policy on validation launches every `eval_every` updates (in
`validation`, a Wind or several, else the training winds) and returns the weights that validated best and the training
curve, a dict per logged step. bg.evaluate flies the weights as "qrdqn" or "ppo"; bg.save_policy writes them.

`reward`, a JAX function of a dict, replaces the training reward; balloongym.env lists the dict for station keeping
and missions.make_env for the fleet missions. The score, and so the choice of checkpoint, never changes.

Training launches use seeds from TRAIN_SEED_OFFSET (100,000) and validation launches seeds from VALIDATION_SEED_OFFSET
(200,000), so neither meets a test launch. A sequence of winds may load each on demand: only its length and items are
read.
"""

from __future__ import annotations

import functools
import pickle
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from balloongym import missions
from balloongym.env import TRAIN_SEED_OFFSET, StationEnv, draw_missions, missions_for, seen_forecast
from balloongym.missions import HEADLINE, Launches, Mission, draw_launches, make_env, make_evaluate, rate, take
from balloongym.sim import ppo_station, qrdqn, rl, station_env
from balloongym.sim.config import RLConfig
from balloongym.sim.ppo_station import STATION_PPO, PPOConfig
from balloongym.sim.qrdqn import QRConfig
from balloongym.tasks import FORECAST_SIGMA_MS, Task
from balloongym.wind import Wind

VALIDATION_SEED_OFFSET = 200_000
SETUP_C = QRConfig(layers=3, hidden=256, learning_rate=5e-5)  # two hidden layers of 256; QRConfig() is BLE's own network
FLEET_RL = RLConfig(envs=64)


# --- station keeping: shared by both learners -----------------------------------------------------------------------------


def transfer_seeds(offset: int, count: int, records: int) -> list[list[int]]:
    """A nonempty, disjoint seed range per record, in the order given."""
    if not 0 < records <= count:
        raise ValueError("need at least one mission per record")
    return [group.tolist() for group in np.array_split(np.arange(offset, offset + count), records)]


def _several(winds: Wind | Sequence[Wind]) -> Sequence[Wind]:
    return [winds] if isinstance(winds, Wind) else winds


class _StationPanel:
    """Winds with station keeping's launches in each: panel[i] is (the Wind as the task's controllers see it, its launches).
    Every wind must share the first one's altitude levels and hold the forecast's history, the flight and a margin"""

    def __init__(self, task: Task, winds: Sequence[Wind], levels: np.ndarray, offset: int, count: int, days=None):
        self.task, self.winds, self.levels = task, winds, levels
        self.seeds, self.days, self.drawn = transfer_seeds(offset, count, len(winds)), days, {}

    def __len__(self) -> int:
        return len(self.winds)

    def __getitem__(self, i: int):
        wind = self.winds[i]
        if i not in self.drawn:
            self.drawn[i] = self._draw(wind, i)
        return Wind(wind.truth, seen_forecast(self.task, wind)), self.drawn[i]

    def _draw(self, wind: Wind, i: int):
        if not np.array_equal(self.levels, np.asarray(wind.truth.altitude_km)):
            raise ValueError("every training and validation record must share the altitude grid")
        if float(wind.truth.hours[-1] - wind.truth.hours[0]) < self.task.episode_hours + 36:
            raise ValueError("each record needs 24h history, the episode and 12h margin")
        m = missions_for(self.task, wind, self.seeds[i])
        if self.task.physics != "ble":
            return m
        day = self.task.sun_day if self.days is None else self.days[i]
        return station_env.PhysMissions(m.start, m.station_lat, m.station_lon, jnp.full(m.station_lat.shape, day, jnp.float32))


def _twr50(values) -> dict:
    """A curve row's validation entries from each panel record's scores"""
    values = np.concatenate([np.asarray(v) for v in values])
    if not np.all((values >= 0) & (values <= 1)):
        raise FloatingPointError("invalid validation scores")
    return {"validation_twr50": float(values.mean(dtype=np.float64)), "validation_by_launch": values.tolist()}


def _check_budget(train_missions: int, sigma_ms: float, *budget: int) -> None:
    if min(budget) <= 0 or train_missions > VALIDATION_SEED_OFFSET - TRAIN_SEED_OFFSET:
        raise ValueError("invalid training budget or overlapping mission seeds")
    if not np.isfinite(sigma_ms) or sigma_ms <= 0:
        raise ValueError("sigma_ms must be positive and finite")


# --- station keeping: QR-DQN ------------------------------------------------------------------------------------------------


def qr_for_step(config: QRConfig, step_minutes: float) -> QRConfig:
    """BLE's settings are per 3 min step. At another step keep their meaning in time: the discount per hour and
    the exploration phases' lengths in hours"""
    ratio = step_minutes / 3.0
    if ratio == 1.0:
        return config
    return config._replace(gamma=config.gamma**ratio, policy_phase=max(1, round(config.policy_phase / ratio)),
                           explore_phase=max(1, round(config.explore_phase / ratio)))


def train_qrdqn(task: Task, wind: Wind | Sequence[Wind], config: QRConfig = SETUP_C, seed: int = 0, steps: int = 200_000, chunk: int = 480,
                eval_every: int = 5000, train_missions: int = 2048, log=print, *, validation: Wind | Sequence[Wind] | None = None,
                valid_missions: int = 64, reward: Callable | None = None) -> tuple[list, list[dict]]:
    """QR-DQN on station keeping for `steps` steps of config.envs balloons flying together: (best weights, curve)"""
    training = _several(wind)
    validation = training if validation is None else _several(validation)
    return train_transfer(task, training, validation, config, seed=seed, steps=steps, chunk=chunk, eval_every=eval_every,
                          train_missions=train_missions, valid_missions=valid_missions, sigma_ms=task.belief.sigma, reward=reward, log=log)


def train_transfer(task: Task, training: Sequence[Wind], validation: Sequence[Wind], config: QRConfig, *, seed: int, steps: int,
                   chunk: int = 40, eval_every: int = 5000, train_missions: int = 2048, valid_missions: int = 128,
                   sigma_ms: float = FORECAST_SIGMA_MS, reward: Callable | None = None,
                   days: tuple[Sequence[float], Sequence[float]] | None = None, ble_reward: bool = False, log=print,
                   checkpoint=None) -> tuple[list, list[dict]]:
    """train_qrdqn's loop with every setting open: (best weights, curve).

    One training wind is flown at a time and changes only between episodes, in a shuffled cycle that visits each once.
    The learner, target network, optimiser and replay carry over. `chunk` is the steps compiled as one call and `sigma_ms`
    the forecast error the correction assumes. checkpoint(name, params) runs with "best" when validation improves and
    with "last" at the end.

    For the powered balloon, `days` gives the day of the year at each record's hour 0, for training and validation
    (default: the task's), and ble_reward multiplies the reward by BLE's power penalty. A balloon that fails
    in validation drifts on, so every launch counts in full."""
    ble = task.physics == "ble"
    if task.name != "station_keeping" or task.n_balloons != 1:
        raise ValueError("QR-DQN trains one station-keeping balloon; use the Gymnasium environment and any RL library for a fleet")
    if ble and not task.physics_features:
        raise ValueError("training on the powered balloon needs physics_features=True")
    if not ble and (days is not None or ble_reward):
        raise ValueError("days and ble_reward are for physics='powered'")
    _check_budget(train_missions, sigma_ms, steps, chunk, eval_every)
    config = qr_for_step(config, task.step_minutes)
    anchor = training[0]
    levels = np.asarray(anchor.truth.altitude_km)
    env = StationEnv.build(task, anchor, reward).config._replace(sigma=sigma_ms)  # one scale throughout, read from no record
    train_panel = _StationPanel(task, training, levels, TRAIN_SEED_OFFSET, train_missions, days and days[0])
    valid_panel = _StationPanel(task, validation, levels, VALIDATION_SEED_OFFSET, valid_missions, days and days[1])
    env_fns = station_env.ble_fns(ble_reward) if ble else None
    start, run, reset = qrdqn.make(config, env, anchor.truth, anchor.earlier, train_panel[0][1], dynamic=True, env_fns=env_fns)

    @jax.jit
    def score(params, wind, launches):
        return qrdqn.evaluate(params, config, env, wind.truth, wind.earlier, launches, env_fns=env_fns)

    rng = np.random.default_rng([seed, 0xCAFE])
    order = []
    key = jax.random.key(seed)
    curve, best, best_params = [], -1.0, None
    began, done = time.monotonic(), 0
    while done < steps:
        if done % task.n_moves == 0:
            if not order:
                order = rng.permutation(len(training)).tolist()
            index = order.pop()
            wind, launches = train_panel[index]
            if done == 0:
                carry = start(jax.random.fold_in(key, 0), wind.earlier, launches)
            elif len(training) > 1:
                # Replay marks the last transition as an episode's end, so only the freshly reset episodes are replaced.
                # A powered balloon that failed earlier is mid-episode here: its last transition is not marked.
                launch_key = jax.random.fold_in(jax.random.fold_in(key, 0), done)
                episodes = reset(launch_key, wind.earlier, launches)
                carry = (carry[0], carry[1], episodes, *carry[3:])
        size = min(chunk, steps - done, eval_every - done % eval_every, task.n_moves - done % task.n_moves)
        carry, (rewards, loss) = run(carry, jax.random.fold_in(key, done + 1), size, *wind, launches)
        done += size
        row = {"vector_steps": done, "transitions": done * config.envs, "record_index": index,
               "reward": float(jnp.mean(rewards)), "loss": float(loss[-1])}
        if not np.isfinite([row["reward"], row["loss"]]).all():
            raise FloatingPointError("nonfinite training reward or loss")
        if done % eval_every == 0 or done == steps:
            row |= _twr50(score(carry[0].params, *valid_panel[i]) for i in range(len(valid_panel)))
            if row["validation_twr50"] > best:
                best = row["validation_twr50"]
                best_params = jax.tree.map(lambda x: np.array(x, copy=True), carry[0].params)
                if checkpoint is not None:
                    checkpoint("best", best_params)
        row["minutes"] = (time.monotonic() - began) / 60
        curve.append(row)
        log(row)
    if checkpoint is not None:
        checkpoint("last", jax.device_get(carry[0].params))
    return best_params, curve


# --- station keeping: PPO ---------------------------------------------------------------------------------------------------


def train_station_ppo(task: Task, wind: Wind | Sequence[Wind], config: PPOConfig = STATION_PPO, seed: int = 0, steps: int = 312_500,
                      eval_every: int = 5000, train_missions: int = 2048, log=print, *, validation: Wind | Sequence[Wind] | None = None,
                      valid_missions: int = 128, sigma_ms: float | None = None, reward: Callable | None = None, checkpoint=None,
                      state_path: Path | None = None) -> tuple[dict, list[dict]]:
    """PPO on station keeping for `steps` steps of config.envs balloons flying together: (best weights, curve).

    The winds, launches, validation and checkpoints are train_transfer's; the learner is balloongym.sim.ppo_station.
    With `state_path`, every validation saves the run there and a later call with the same arguments continues it exactly,
    logging the saved rows again first."""
    if task.name != "station_keeping" or task.n_balloons != 1 or task.physics != "kinematic":
        raise ValueError("this PPO trains one kinematic station-keeping balloon; train_fleet trains the fleet missions")
    if (task.n_moves % config.rollout or config.rollout % config.repeat or steps % config.repeat
            or (config.rollout // config.repeat * config.envs) % config.minibatches):
        raise ValueError("the rollout must divide an episode, the repeat the rollout, and the minibatches a rollout")
    sigma_ms = task.belief.sigma if sigma_ms is None else sigma_ms
    _check_budget(train_missions, sigma_ms, steps, eval_every)
    training = _several(wind)
    validation = training if validation is None else _several(validation)
    levels = np.asarray(training[0].truth.altitude_km)
    env = StationEnv.build(task, training[0], reward).config._replace(sigma=sigma_ms)
    train_panel = _StationPanel(task, training, levels, TRAIN_SEED_OFFSET, train_missions)
    valid_panel = _StationPanel(task, validation, levels, VALIDATION_SEED_OFFSET, valid_missions)
    episodes, rollout, update, optimiser = ppo_station.make(config, env)
    score = jax.jit(lambda params, wind, launches: ppo_station.evaluate(params, env, wind.truth, wind.earlier, launches, config.repeat))
    key = jax.random.key(seed)
    fold = lambda stage, done: jax.random.fold_in(jax.random.fold_in(key, stage), done)

    if state_path is not None and state_path.exists():
        with state_path.open("rb") as f:
            st = pickle.load(f)
        params, opt_state, s, obs = (jax.device_put(st[k]) for k in ("params", "opt_state", "s", "obs"))
        done, order, index, curve, best, best_params = (st[k] for k in ("done", "order", "index", "curve", "best", "best_params"))
        rng = np.random.default_rng()
        rng.bit_generator.state = st["rng"]
        elapsed = st["minutes"]
        for row in curve:
            log(row)
    else:
        params = ppo_station.init_params(jax.random.fold_in(key, 0), station_env.obs_size(levels.shape[0]), config)
        opt_state, s, obs = optimiser.init(params), None, None
        done, order, index, curve, best, best_params = 0, [], None, [], -1.0, None
        rng = np.random.default_rng([seed, 0xCAFE])
        elapsed = 0.0
    began = time.monotonic() - 60 * elapsed
    while done < steps:
        if done % task.n_moves == 0:
            if not order:
                order = rng.permutation(len(training)).tolist()
            index = order.pop()
            here, launches = train_panel[index]
            s, obs = episodes(fold(1, done), here.earlier, launches)
        size = min(config.rollout, steps - done)
        s, obs, traj, last_value = rollout(params, s, obs, fold(2, done), train_panel[index][0], size)
        lr = config.learning_rate * (1.0 - done / steps if config.anneal else 1.0)
        params, opt_state, stats = update(params, opt_state, traj, last_value, fold(3, done), jnp.float32(lr))
        before, done = done, done + size
        row = {"vector_steps": done, "transitions": done * config.envs, "record_index": index, "reward": float(jnp.mean(traj[4])),
               **{k: float(v) for k, v in stats.items()}}
        if not np.isfinite(list(row.values())).all():
            raise FloatingPointError("nonfinite training reward or loss")
        validated = done // eval_every > before // eval_every or done == steps
        if validated:
            row |= _twr50(score(params, *valid_panel[i]) for i in range(len(valid_panel)))
            if row["validation_twr50"] > best:
                best = row["validation_twr50"]
                best_params = jax.tree.map(lambda x: np.array(x, copy=True), params)
                if checkpoint is not None:
                    checkpoint("best", best_params)
        row["minutes"] = (time.monotonic() - began) / 60
        curve.append(row)
        log(row)
        if validated and state_path is not None and done < steps:
            st = {**{k: jax.device_get(v) for k, v in (("params", params), ("opt_state", opt_state), ("s", s), ("obs", obs))},
                  "done": done, "order": list(order), "index": index, "curve": curve, "best": best, "best_params": best_params,
                  "rng": rng.bit_generator.state, "minutes": row["minutes"]}
            tmp = state_path.with_name(state_path.name + ".tmp")
            with tmp.open("wb") as f:
                pickle.dump(st, f)
            tmp.replace(state_path)
    if checkpoint is not None:
        checkpoint("last", jax.device_get(params))
    return best_params, curve


# --- the fleet missions: PPO --------------------------------------------------------------------------------------------------


@functools.cache
def make_ppo(mission: Mission, config: RLConfig, reward: Callable | None = None):
    """(collect, update, optimiser): one iteration's episodes, and PPO's update on them"""
    env = make_env(mission, reward)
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


class _FleetPanel:
    """Winds with a mission's launches in each: panel[i] is (Wind, Launches). An item may already be such a pair"""

    def __init__(self, mission: Mission, winds: Wind | Sequence, offset: int, count: int):
        self.mission, self.winds, self.offset, self.count, self.drawn = mission, _several(winds), offset, count, {}

    def __len__(self) -> int:
        return len(self.winds)

    def __getitem__(self, i: int) -> tuple[Wind, Launches]:
        item = self.winds[i]
        if not isinstance(item, Wind):
            return item
        if i not in self.drawn:
            seeds = transfer_seeds(self.offset, self.count, len(self.winds))[i]
            self.drawn[i] = draw_launches(self.mission, item, seeds)[0]
        return item, self.drawn[i]


def train_fleet(mission: Mission, wind: Wind | Sequence, validation: Wind | Sequence | None = None, config: RLConfig = FLEET_RL, *,
                seed: int = 0, iterations: int | None = None, eval_every: int = 50, train_missions: int = 2048, valid_missions: int = 128,
                reward: Callable | None = None, log=print, checkpoint=None) -> tuple[dict, list[dict]]:
    """PPO on a fleet mission, one policy shared by its balloons and a value estimate per balloon: (best weights, curve).

    Each of the `iterations` (config's unless given) flies config.envs fleet episodes in one training wind, the next in a
    shuffled cycle that visits each once, from launches drawn with replacement among that wind's own. Validation flies the
    policy's mean action. A wind may come with its launches, as (Wind, missions.draw_launches(...)[0]).
    checkpoint(name, params) runs with "best" when validation improves and with "last" at the end."""
    iterations = config.iterations if iterations is None else iterations
    if min(iterations, eval_every, config.envs) <= 0:
        raise ValueError("invalid training budget")
    if (config.envs * mission.n_decisions * mission.cfg.n_balloons) % config.minibatches:
        raise ValueError("the minibatches must divide each iteration's samples")
    training = _FleetPanel(mission, wind, TRAIN_SEED_OFFSET, train_missions)
    validation = _FleetPanel(mission, wind if validation is None else validation, VALIDATION_SEED_OFFSET, valid_missions)
    headline = HEADLINE[mission.task]
    env = make_env(mission, reward)
    collect, update, optimiser = make_ppo(mission, config, reward)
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
        here, pool = training[index]
        picks = jnp.asarray(rng.integers(pool.lat0.shape[0], size=config.envs))
        key, k_collect, k_update = jax.random.split(key, 3)
        steps, scored = collect(params, k_collect, here.truth, missions.seen_forecast(mission, here), take(pool, picks))
        returns = jnp.cumsum((steps.reward * discount[:, None])[::-1], axis=0)[::-1] / discount[:, None]
        now = float(jnp.std(returns)) + 1e-8
        spread = now if spread is None else 0.99 * spread + 0.01 * now
        params, opt_state = update(params, opt_state, steps, k_update, jnp.float32(spread))
        row = {"iteration": iteration, "episodes": iteration * config.envs, "record_index": index,
               f"train_{headline}": float(jnp.mean(scored)), "log_std": float(params["log_std"])}
        if not np.isfinite([row[f"train_{headline}"], row["log_std"]]).all():
            raise FloatingPointError("nonfinite training score or policy spread")
        if iteration % eval_every == 0 or iteration == iterations:
            panel = (validation[i] for i in range(len(validation)))
            values = np.concatenate([np.asarray(evaluate(params, w.truth, missions.seen_forecast(mission, w), launches)[0][headline])
                                     for w, launches in panel])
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


# --- the travel tasks: PPO ----------------------------------------------------------------------------------------------------


def train_ppo(task: Task, wind: Wind, config: RLConfig | None = None, seed: int = 0, learns: bool = True,
              view: str = "column", sigmas: tuple[float, ...] | None = None, log=print) -> tuple[dict, rl.Spec, list[dict]]:
    """PPO on one of the experimental travel tasks (balloongym.tasks). Each training episode draws a launch from
    config.train_seeds seeds and a forecast error at one of `sigmas` (default: the task's own). Returns (params, spec,
    curve)."""
    config = config or RLConfig()
    if task.name == "station_keeping":
        raise ValueError("train_ppo is for the travel tasks: station keeping trains with train_station_ppo or train_qrdqn")
    if task.physics != "kinematic" or task.sharing != "shared":
        raise ValueError("train_ppo flies the kinematic balloon with shared readings; use the Gymnasium environment and any RL library "
                         "for the rest")
    spec = rl.Spec(task.objective, task.n_balloons, learns, task.n_moves, task.radius_km, task.balloon, task.belief, view)
    launches = draw_missions(task, wind.truth, range(TRAIN_SEED_OFFSET, TRAIN_SEED_OFFSET + config.train_seeds))
    params, curve = rl.train(spec, wind.truth, launches, sigmas or (task.belief.sigma,), config, jax.random.key(seed), log=log)
    return params, spec, curve
