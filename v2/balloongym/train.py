"""The reference learners:

    QR-DQN   station keeping: balloongym.sim.qrdqn, BLE's recipe (decision 57). The paper's network is SETUP_C (3 layers
             of 256, learning rate 5e-5); QRConfig() is BLE's own (8 layers of 600). train_transfer is the paper's loop:
             many weather windows, checkpoints chosen on a validation panel.
    PPO      the fleet tasks, one policy shared by every balloon (MAPPO with parameter sharing). train_fleet trains it on
             area coverage or targeted observation (balloongym.missions), FLEET_RL its settings (PPO's usual, untuned);
             train_ppo on the on-hold reach, max_distance and waypoints tasks (balloongym.sim.rl.train).

Training launches come from seeds TRAIN_SEED_OFFSET (100,000) up and never meet the test seeds.
"""

from __future__ import annotations

import functools
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from balloongym.env import TRAIN_SEED_OFFSET, StationEnv, draw_missions, missions_for
from balloongym.missions import HEADLINE, Mission, make_env, make_evaluate, rate, seen_forecast, take
from balloongym.sim import qrdqn, rl, station_env
from balloongym.sim.config import RLConfig
from balloongym.sim.qrdqn import QRConfig
from balloongym.tasks import FORECAST_SIGMA_MS, Task
from balloongym.wind import Wind

VALIDATION_SEED_OFFSET = 200_000  # checkpoints are chosen on these, never on the test seeds
SETUP_C = QRConfig(layers=3, hidden=256, learning_rate=5e-5)  # the paper's station-keeping network
FLEET_RL = RLConfig(envs=64)  # PPO's usual settings (balloongym.sim.rl), untuned; envs = fleet episodes per iteration


def train_ppo(task: Task, wind: Wind, config: RLConfig = RLConfig(), seed: int = 0, learns: bool = True,
              view: str = "column", sigmas: tuple[float, ...] | None = None, log=print) -> tuple[dict, rl.Spec, list[dict]]:
    """PPO on a fleet task. Each training episode draws a launch from config.train_seeds training seeds and a
    forecast error at one of `sigmas` (default: the task's own). Returns (params, spec, training curve)."""
    if task.name == "station_keeping":
        raise ValueError("station keeping trains QR-DQN (train_qrdqn); PPO is for the fleet tasks")
    if task.physics != "kinematic" or task.sharing != "shared":
        raise ValueError("the simulator's trainers fly the kinematic balloon with the shared belief; train on the Gymnasium "
                         "environment (balloongym.gym_env, any RL library) for physics='ble' or sharing='own'")
    spec = rl.Spec(task.objective, task.n_balloons, learns, task.n_moves, task.radius_km, task.balloon, task.belief, view)
    missions = draw_missions(task, wind.truth, range(TRAIN_SEED_OFFSET, TRAIN_SEED_OFFSET + config.train_seeds))
    params, curve = rl.train(spec, wind.truth, missions, sigmas or (task.belief.sigma,), config, jax.random.key(seed), log=log)
    return params, spec, curve


def qr_for_step(config: QRConfig, step_minutes: float) -> QRConfig:
    """BLE's settings are per 3 min step. At another step keep their meaning in time: the discount per hour and
    the exploration phases' lengths in hours"""
    ratio = step_minutes / 3.0
    if ratio == 1.0:
        return config
    return config._replace(gamma=config.gamma**ratio, policy_phase=max(1, round(config.policy_phase / ratio)),
                           explore_phase=max(1, round(config.explore_phase / ratio)))


def train_qrdqn(task: Task, wind: Wind, config: QRConfig = QRConfig(), seed: int = 0, steps: int = 200_000, chunk: int = 480,
                eval_every: int = 5000, train_missions: int = 2048, log=print) -> tuple[list, list[dict]]:
    """(the best-on-validation weights, the curve): train_transfer on one wind, validated on 64 launches of the same
    wind every `eval_every` of `steps` vector steps of config.envs balloons"""
    return train_transfer(task, [wind], [wind], config, seed=seed, steps=steps, chunk=chunk, eval_every=eval_every,
                          train_missions=train_missions, valid_missions=64, sigma_ms=task.belief.sigma, log=log)


def transfer_seeds(offset: int, count: int, records: int) -> list[list[int]]:
    """A nonempty, disjoint seed range per record, in the order given."""
    if not 0 < records <= count:
        raise ValueError("need at least one mission per record")
    return [group.tolist() for group in np.array_split(np.arange(offset, offset + count), records)]


def train_transfer(task: Task, training, validation, config: QRConfig, *, seed: int, steps: int, chunk: int = 40,
                   eval_every: int = 5000, train_missions: int = 2048, valid_missions: int = 128,
                   sigma_ms: float = FORECAST_SIGMA_MS, log=print, checkpoint=None, launch_table=None, days=None,
                   launches=None, ble_reward: bool = False, validate=None) -> tuple[list, list[dict]]:
    """(the best-on-validation weights, the curve): QR-DQN on station keeping with an independent weather panel for
    model selection, the paper's loop.

    Training and validation are sequences of Wind objects. Only the active training record
    participates in a step. Change records at episode boundaries, never between a launch and
    its landing. A full shuffled cycle visits every training window once. Keep the learner,
    target network, optimizer and replay across windows. Save weights via checkpoint(name,
    params) on validation improvement and at the final step. The caller checks record dates.

    launch_table(i, seeds), if given, returns training window i's launches drawn ahead of time from those seeds (v2).
    With task.physics == "ble" the balloon is BLE's (station_env.ble_fns): `days` = (training days, validation days),
    one day of the year per record at its hour 0 for the sun; `launches` = (train(i, seeds), valid(i, seeds)) may
    supply station_env.PhysMissions in place of missions_for's (each launch with its own day; e.g. BLE's start
    draw); ble_reward adds BLE's power penalty to the reward. Validation then flies every launch to the end, a
    failed balloon drifting on. validate(params), if given, returns the validation TWR50 per launch in place of
    flying each validation record in turn (e.g. all records stacked in one call). Without these, the kinematic
    path is unchanged.
    """
    ble = task.physics == "ble"
    if (task.name != "station_keeping" or task.n_balloons != 1 or task.physics not in ("kinematic", "ble")
            or task.sharing != "shared"):
        raise ValueError("QR-DQN trains one station-keeping balloon with the shared belief; train on the Gymnasium "
                         "environment (any RL library) for a fleet")
    if not ble and (days is not None or launches is not None or ble_reward):
        raise ValueError("days, launches and ble_reward are for physics='ble'")
    if ble and days is None and launches is None:
        raise ValueError("physics='ble' needs each record's day of the year (days) or launches carrying their own")
    if min(steps, chunk, eval_every) <= 0 or train_missions > VALIDATION_SEED_OFFSET - TRAIN_SEED_OFFSET:
        raise ValueError("invalid training budget or overlapping mission seeds")
    config = qr_for_step(config, task.step_minutes)
    train_groups = transfer_seeds(TRAIN_SEED_OFFSET, train_missions, len(training))
    valid_groups = transfer_seeds(VALIDATION_SEED_OFFSET, valid_missions, len(validation))
    anchor = training[0]
    levels = np.asarray(anchor.truth.altitude_km)
    # The correction must not use the error scale of a future validation or test window.
    if not np.isfinite(sigma_ms) or sigma_ms <= 0:
        raise ValueError("sigma_ms must be positive and finite")
    env = StationEnv.build(task, anchor).config._replace(sigma=sigma_ms)

    def prepare(wind, seeds, split=None, i=None):
        if not np.array_equal(levels, np.asarray(wind.truth.altitude_km)):
            raise ValueError("every training and validation record must share the altitude grid")
        if float(wind.truth.hours[-1] - wind.truth.hours[0]) < task.episode_hours + 36:
            raise ValueError("each record needs 24h history, the episode and 12h margin")
        if not ble:
            return missions_for(task, wind, seeds) if launch_table is None or split else launch_table(i, seeds)
        if launches is not None:
            m = launches[1 if split else 0](i, seeds)
            if isinstance(m, station_env.PhysMissions):
                return m
        elif launch_table is not None and not split:
            m = launch_table(i, seeds)
        else:
            m = missions_for(task, wind, seeds)
        day = days[1 if split else 0][i]
        return station_env.PhysMissions(m.start, m.station_lat, m.station_lon, jnp.full(m.station_lat.shape, day, jnp.float32))

    train_cases = [prepare(wind, seeds, None, i) for i, (wind, seeds) in enumerate(zip(training, train_groups))]
    valid_cases = [] if validate else [prepare(wind, seeds, "valid", i) for i, (wind, seeds) in enumerate(zip(validation, valid_groups))]
    env_fns = station_env.ble_fns(ble_reward) if ble else None
    start, run, reset = qrdqn.make(config, env, anchor.truth, anchor.earlier, train_cases[0], dynamic=True, env_fns=env_fns)

    @jax.jit
    def score(params, wind, missions):
        return qrdqn.evaluate(params, config, env, wind.truth, wind.earlier, missions, env_fns=env_fns)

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
            wind = training[index]
            missions = train_cases[index]
            if done == 0:
                carry = start(jax.random.fold_in(key, 0), wind.earlier, missions)
            elif len(training) > 1:
                # Replay marks the preceding transition as terminal. Replace only the freshly
                # reset episodes; the preceding observation already used the old wind.
                launch_key = jax.random.fold_in(jax.random.fold_in(key, 0), done)
                episodes = reset(launch_key, wind.earlier, missions)
                carry = (carry[0], carry[1], episodes, *carry[3:])
        size = min(chunk, steps - done, eval_every - done % eval_every, task.n_moves - done % task.n_moves)
        carry, (reward, loss) = run(carry, jax.random.fold_in(key, done + 1), size, *wind, missions)
        done += size
        row = {"vector_steps": done, "transitions": done * config.envs, "record_index": index,
               "reward": float(jnp.mean(reward)), "loss": float(loss[-1])}
        if not np.isfinite([row["reward"], row["loss"]]).all():
            raise FloatingPointError("nonfinite training reward or loss")
        if done % eval_every == 0 or done == steps:
            if validate is not None:
                values = np.asarray(validate(carry[0].params))
            else:
                values = np.concatenate([np.asarray(score(carry[0].params, w, m)) for w, m in zip(validation, valid_cases)])
            if not np.all((values >= 0) & (values <= 1)):
                raise FloatingPointError("invalid validation scores")
            row["validation_twr50"] = float(values.mean(dtype=np.float64))
            row["validation_by_launch"] = values.tolist()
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
        steps, scored = collect(params, k_collect, wind.truth, seen_forecast(mission, wind), take(pool, picks))
        returns = jnp.cumsum((steps.reward * discount[:, None])[::-1], axis=0)[::-1] / discount[:, None]
        now = float(jnp.std(returns)) + 1e-8
        spread = now if spread is None else 0.99 * spread + 0.01 * now
        params, opt_state = update(params, opt_state, steps, k_update, jnp.float32(spread))
        row = {"iteration": iteration, "episodes": iteration * config.envs, "record_index": index,
               f"train_{headline}": float(jnp.mean(scored)), "log_std": float(params["log_std"])}
        if not np.isfinite([row[f"train_{headline}"], row["log_std"]]).all():
            raise FloatingPointError("nonfinite training score or policy spread")
        if iteration % eval_every == 0 or iteration == iterations:
            values = np.concatenate([np.asarray(evaluate(params, w.truth, seen_forecast(mission, w), launches)[0][headline]) for w, launches in validation])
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
