"""Training the two RL baselines, each the simulator's own trainer:

    PPO      balloongym.sim.rl.train: one policy shared by every balloon (MAPPO with parameter sharing; plain PPO
             for one balloon), the fleet tasks. Settings: RLConfig (PPO's usual, untuned).
    QR-DQN   balloongym.sim.qrdqn: BLE's published recipe (decision 57), station keeping. Settings: QRConfig.

Training launches come from seeds TRAIN_SEED_OFFSET (100,000) up and never meet the test seeds.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from balloongym.env import TRAIN_SEED_OFFSET, StationEnv, draw_missions, missions_for
from balloongym.sim import qrdqn, rl
from balloongym.sim.config import RLConfig
from balloongym.sim.qrdqn import QRConfig
from balloongym.tasks import Task
from balloongym.wind import Wind

VALIDATION_SEED_OFFSET = 200_000  # QR-DQN picks its best weights on these, never on the test seeds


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


def train_qrdqn(task: Task, wind: Wind, config: QRConfig = QRConfig(), seed: int = 0, steps: int = 200_000, chunk: int = 500,
                eval_every: int = 5000, train_missions: int = 2048, log=print) -> tuple[list, list[dict]]:
    """QR-DQN on station keeping, as scripts/train_qrdqn.py runs it: `steps` vector steps of config.envs
    balloons, validated on 64 launches every `eval_every`. Returns the best-on-validation weights and the curve."""
    if task.name != "station_keeping" or task.n_balloons != 1:
        raise ValueError("QR-DQN is BLE's station-keeping agent, one balloon")
    if task.physics != "kinematic" or task.sharing != "shared":
        raise ValueError("the simulator's trainers fly the kinematic balloon with the shared belief; train on the Gymnasium "
                         "environment (balloongym.gym_env, any RL library) for physics='ble' or sharing='own'")
    config = qr_for_step(config, task.step_minutes)
    env = StationEnv.build(task, wind)
    train = missions_for(task, wind, range(TRAIN_SEED_OFFSET, TRAIN_SEED_OFFSET + train_missions))
    valid = missions_for(task, wind, range(VALIDATION_SEED_OFFSET, VALIDATION_SEED_OFFSET + 64))
    start, run = qrdqn.make(config, env.config, wind.truth, wind.earlier, train)
    key = jax.random.key(seed)
    carry = start(jax.random.fold_in(key, 0))
    curve, best, best_params, began = [], -1.0, None, time.time()
    for done in range(0, steps, chunk):
        carry, (reward, loss) = run(carry, jax.random.fold_in(key, done + 1), chunk)
        row = {"vector_steps": done + chunk, "transitions": (done + chunk) * config.envs, "reward": float(jnp.mean(reward)),
               "loss": float(loss[-1]), "minutes": (time.time() - began) / 60}
        if (done + chunk) % eval_every == 0 or done + chunk >= steps:
            v = float(jnp.mean(qrdqn.evaluate(carry[0].params, config, env.config, wind.truth, wind.earlier, valid)))
            row["validation_twr50"] = v
            if v > best:
                best, best_params = v, jax.tree.map(np.asarray, carry[0].params)
        curve.append(row)
        log(row)
    return best_params, curve


def transfer_seeds(offset: int, count: int, records: int) -> list[list[int]]:
    """A nonempty, disjoint seed range per record, in the order given."""
    if not 0 < records <= count:
        raise ValueError("need at least one mission per record")
    return [group.tolist() for group in np.array_split(np.arange(offset, offset + count), records)]


def train_transfer(task: Task, training, validation, config: QRConfig, *, seed: int, steps: int, chunk: int = 40,
                   eval_every: int = 5000, train_missions: int = 2048, valid_missions: int = 128,
                   sigma_ms: float = 3.2, log=print, checkpoint=None) -> tuple[list, list[dict]]:
    """Single-balloon station keeping with an independent weather panel for model selection.

    Training and validation are sequences of Wind objects. Only the active training record
    participates in a step. Change records at episode boundaries, never between a launch and
    its landing. A full shuffled cycle visits every training window once. Keep the learner,
    target network, optimizer and replay across windows. Save weights via checkpoint(name,
    params) on validation improvement and at the final step. The caller checks record dates.
    """
    if (task.name != "station_keeping" or task.n_balloons != 1 or task.physics != "kinematic"
            or task.sharing != "shared" or task.starts != "spread"):
        raise ValueError("transfer requires a single kinematic station balloon with spread starts")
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

    def prepare(wind, seeds):
        if not np.array_equal(levels, np.asarray(wind.truth.altitude_km)):
            raise ValueError("every training and validation record must share the altitude grid")
        if float(wind.truth.hours[-1] - wind.truth.hours[0]) < task.episode_hours + 36:
            raise ValueError("each record needs 24h history, the episode and 12h margin")
        return missions_for(task, wind, seeds)

    train_cases = [prepare(wind, seeds) for wind, seeds in zip(training, train_groups)]
    valid_cases = [prepare(wind, seeds) for wind, seeds in zip(validation, valid_groups)]
    start, run, reset = qrdqn.make(config, env, anchor.truth, anchor.earlier, train_cases[0], dynamic=True)

    @jax.jit
    def score(params, wind, missions):
        return qrdqn.evaluate(params, config, env, wind.truth, wind.earlier, missions)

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
