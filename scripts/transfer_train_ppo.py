"""PPO on station keeping, the paper's second learner: the same environment, launches, validation and outputs as
scripts/transfer_train.py (QR-DQN setup C), with only the learner changed.

python scripts/transfer_train_ppo.py --source limited --seed 1 --out runs/ppo-limited-s1 \
    --train records/era5_train/*.npz --valid records/era5_val/*.npz --train-missions 41728 --launch-table tables/limited

Kept from transfer_train.py: station_env (BLE's observation and reward, 3 actions, 3 min steps, 960-step episodes),
128 balloons stepping together, sigma 3.2 m/s, the training launch seeds and v2's launch tables, one shuffled
training window per 960 vector steps (a cycle without replacement), the 128 validation launches of 2021 flown
greedily for the whole episode, params_best.npz (best 2021 validation TWR50) and params_last.npz, curve.jsonl,
manifest.json and trained.json. The budget counts environment transitions (vector steps x 128).

The learner (PPOConfig): separate actor and critic MLPs, tanh, orthogonal init; a categorical policy over up, stay,
down; rollouts of `rollout` vector steps that never cross an episode's end; GAE(lambda) bootstrapped from the
critic at the rollout's last observation, also at an episode's end (the episode ends on time and the observation
has no clock, as QR-DQN's return bootstraps through the end); rewards scaled by (1 - gamma) so values lie in
[0, 1]; clipped surrogate, value MSE, entropy bonus; Adam with global-norm clipping and a learning rate annealed
linearly to zero over the run's steps when `anneal`. Validation and test fly the arg max of the logits.

Preemption: every validation writes state.pkl (weights, optimiser, balloons in flight, the window cycle, the
curve). Rerunning with the same --out continues from it bit-for-bit on the same device type.
"""
import argparse
import functools
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import make_task  # noqa: E402
from balloongym.env import TRAIN_SEED_OFFSET, StationEnv, missions_for  # noqa: E402
from balloongym.sim import station_env as senv  # noqa: E402
from balloongym.sim.dynamics import State, distance_km  # noqa: E402
from balloongym.sim.qrdqn import N_ACTIONS, Missions  # noqa: E402
from balloongym.train import VALIDATION_SEED_OFFSET, transfer_seeds  # noqa: E402
from scripts.transfer_train import RecordSet, panel  # noqa: E402


class PPOConfig(NamedTuple):
    hidden_layers: int = 2  # with the output layer, 3 linear layers of 256 per network, as setup C
    hidden: int = 256
    learning_rate: float = 3e-4
    anneal: bool = True
    rollout: int = 240  # vector steps per update (divides 960)
    epochs: int = 4
    minibatches: int = 8
    gamma: float = 0.993  # QR-DQN's (BLE's) discount per 3 min step
    lam: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    adam_eps: float = 1e-5
    envs: int = 128
    repeat: int = 1  # env steps per decision: the action is held this long (divides the rollout and 20)


# --- the networks -------------------------------------------------------------------------------------------------


def _mlp(key, sizes, gain_out):
    keys = jax.random.split(key, len(sizes) - 1)
    layers = []
    for i, (k, a, b) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        gain = gain_out if i == len(sizes) - 2 else jnp.sqrt(2.0)
        layers.append((jax.nn.initializers.orthogonal(gain)(k, (a, b), jnp.float32), jnp.zeros(b, jnp.float32)))
    return layers


def init_params(key, n_in: int, c: PPOConfig) -> dict:
    ka, kc = jax.random.split(key)
    body = [n_in] + [c.hidden] * c.hidden_layers
    return {"actor": _mlp(ka, body + [N_ACTIONS], 0.01), "critic": _mlp(kc, body + [1], 1.0)}


def _forward(layers, x):
    for w, b in layers[:-1]:
        x = jnp.tanh(x @ w + b)
    w, b = layers[-1]
    return x @ w + b


def logits_of(params, obs):
    return _forward(params["actor"], obs)


def value_of(params, obs):
    return _forward(params["critic"], obs)[..., 0]


def act(params, obs):
    """The greedy action, as validation and the test fly it"""
    return jnp.argmax(logits_of(params, obs), axis=-1)


def flatten(params) -> dict:
    return {f"{net}_{i}_{j}": np.asarray(x) for net in ("actor", "critic") for i, layer in enumerate(params[net]) for j, x in enumerate(layer)}


def unflatten(arrays) -> dict:
    out = {}
    for net in ("actor", "critic"):
        n = 1 + max(int(k.split("_")[1]) for k in arrays if k.startswith(net + "_"))
        out[net] = [(jnp.asarray(arrays[f"{net}_{i}_0"]), jnp.asarray(arrays[f"{net}_{i}_1"])) for i in range(n)]
    return out


# --- flying -------------------------------------------------------------------------------------------------------


def evaluate(params, config: senv.EnvConfig, truth, forecast, m: Missions, repeat: int = 1) -> jax.Array:
    """qrdqn.evaluate with PPO's greedy action, held for `repeat` steps: time within the radius, per mission"""

    def one(start, slat, slon):
        s = senv.reset(config, start, slat, slon)

        def decide(carry, _):
            s, obs = carry
            a = act(params, obs)

            def stepper(carry, _):
                s, obs = carry
                s, obs, _, _ = senv.env_step(config, truth, forecast, s, a)
                inside = distance_km(s.balloon.lat, s.balloon.lon, slat, slon) < config.radius_km
                return (s, obs), inside

            return jax.lax.scan(stepper, (s, obs), None, length=repeat)

        _, inside = jax.lax.scan(decide, (s, senv.observe(config, forecast, s)), None, length=config.n_moves // repeat)
        return jnp.mean(inside)

    return jax.vmap(one)(m.start, m.station_lat, m.station_lon)


def make(c: PPOConfig, config: senv.EnvConfig):
    """(episodes, rollout, update): new episodes for every balloon, a rollout of `size` steps, and one PPO update"""
    optimiser = optax.chain(optax.clip_by_global_norm(c.max_grad_norm), optax.scale_by_adam(eps=c.adam_eps))

    @jax.jit
    def episodes(key, forecast, missions):
        n = missions.station_lat.shape[0]
        i = jax.random.randint(key, (c.envs,), 0, n)
        start = State(*(f[i] for f in missions.start))
        s = jax.vmap(lambda st, la, lo: senv.reset(config, st, la, lo))(start, missions.station_lat[i], missions.station_lon[i])
        return s, jax.vmap(lambda x: senv.observe(config, forecast, x))(s)

    def body(params, truth, forecast, carry, key):
        s, obs = carry
        logits = logits_of(params, obs)
        value = value_of(params, obs)
        a = jax.random.categorical(key, logits)
        logp = jnp.take_along_axis(jax.nn.log_softmax(logits), a[:, None], axis=1)[:, 0]

        def hold(s, _):  # the decision's env steps; its reward is their discounted sum
            s, obs, reward, _ = jax.vmap(lambda si, ai: senv.env_step(config, truth, forecast, si, ai))(s, a)
            return s, (obs, reward)

        s2, (obs2, rewards) = jax.lax.scan(hold, s, None, length=c.repeat)
        reward = jnp.sum(rewards * (c.gamma ** jnp.arange(c.repeat))[:, None], axis=0)
        return (s2, obs2[-1]), (obs, a, logp, value, reward)

    @functools.partial(jax.jit, static_argnums=5, donate_argnums=(1, 2))
    def rollout(params, s, obs, key, wind, size):
        truth, forecast = wind
        (s, obs), traj = jax.lax.scan(lambda carry, k: body(params, truth, forecast, carry, k), (s, obs),
                                      jax.random.split(key, size // c.repeat))
        return s, obs, traj, value_of(params, obs)

    def loss(params, batch):
        obs, a, old, adv, ret = batch
        logits = logits_of(params, obs)
        every = jax.nn.log_softmax(logits)
        logp = jnp.take_along_axis(every, a[:, None], axis=1)[:, 0]
        ratio = jnp.exp(logp - old)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        pg = -jnp.mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - c.clip, 1 + c.clip) * adv))
        vf = 0.5 * jnp.mean((value_of(params, obs) - ret) ** 2)
        entropy = -jnp.mean(jnp.sum(jnp.exp(every) * every, axis=1))
        stats = {"pg": pg, "vf": vf, "entropy": entropy, "kl": jnp.mean((ratio - 1) - (logp - old)),
                 "clipped": jnp.mean(jnp.abs(ratio - 1) > c.clip)}
        return pg + c.value_coef * vf - c.entropy_coef * entropy, stats

    @jax.jit
    def update(params, opt_state, traj, last_value, key, lr):
        obs, a, logp, value, reward = traj
        reward = reward * (1.0 - c.gamma)
        g = c.gamma ** c.repeat  # discount per decision

        def gae(carry, x):
            adv_next, v_next = carry
            r, v = x
            adv = r + g * v_next - v + g * c.lam * adv_next
            return (adv, v), adv

        _, adv = jax.lax.scan(gae, (jnp.zeros_like(last_value), last_value), (reward, value), reverse=True)
        ret = adv + value
        data = tuple(x.reshape((-1,) + x.shape[2:]) for x in (obs, a, logp, adv, ret))
        size = data[0].shape[0]
        per = size // c.minibatches

        def epoch(carry, k):
            order = jax.random.permutation(k, size)

            def minibatch(carry, i):
                params, opt_state = carry
                pick = jax.lax.dynamic_slice(order, (i * per,), (per,))
                (_, stats), grads = jax.value_and_grad(loss, has_aux=True)(params, tuple(d[pick] for d in data))
                steps, opt_state = optimiser.update(grads, opt_state, params)
                params = optax.apply_updates(params, jax.tree.map(lambda g: -lr * g, steps))
                return (params, opt_state), stats

            return jax.lax.scan(minibatch, carry, jnp.arange(c.minibatches))

        (params, opt_state), stats = jax.lax.scan(epoch, (params, opt_state), jax.random.split(key, c.epochs))
        stats = jax.tree.map(jnp.mean, stats)
        stats["explained_variance"] = 1 - jnp.var(ret - value) / (jnp.var(ret) + 1e-12)
        return params, opt_state, stats

    return episodes, rollout, update, optimiser


# --- the paper's loop ---------------------------------------------------------------------------------------------


def train_transfer_ppo(task, training, validation, c: PPOConfig, *, seed: int, steps: int, eval_every: int, train_missions: int,
                       valid_missions: int, sigma_ms: float, launch_table=None, log=print, checkpoint=None, state_path=None):
    """train_transfer's schedule (windows, launches, validation, checkpoints) with PPO as the learner"""
    if task.name != "station_keeping" or task.n_balloons != 1 or task.physics != "kinematic" or task.starts != "spread":
        raise ValueError("transfer requires a single kinematic station balloon with spread starts")
    if (task.n_moves % c.rollout or c.rollout % c.repeat or 20 % c.repeat or steps % c.repeat or min(steps, eval_every) <= 0
            or (c.rollout // c.repeat * c.envs) % c.minibatches):
        raise ValueError("the rollout must divide an episode, the repeat the rollout, and the minibatches a rollout")
    if train_missions > VALIDATION_SEED_OFFSET - TRAIN_SEED_OFFSET or not np.isfinite(sigma_ms) or sigma_ms <= 0:
        raise ValueError("invalid launches or forecast scale")
    train_groups = transfer_seeds(TRAIN_SEED_OFFSET, train_missions, len(training))
    valid_groups = transfer_seeds(VALIDATION_SEED_OFFSET, valid_missions, len(validation))
    anchor = training[0]
    levels = np.asarray(anchor.truth.altitude_km)
    config = StationEnv.build(task, anchor).config._replace(sigma=sigma_ms)

    def prepare(wind, seeds, table=None):
        if not np.array_equal(levels, np.asarray(wind.truth.altitude_km)):
            raise ValueError("every training and validation record must share the altitude grid")
        if float(wind.truth.hours[-1] - wind.truth.hours[0]) < task.episode_hours + 36:
            raise ValueError("each record needs 24h history, the episode and 12h margin")
        return missions_for(task, wind, seeds) if table is None else table

    drawn = {}

    def train_case(i):
        if i not in drawn:
            drawn[i] = prepare(training[i], train_groups[i], None if launch_table is None else launch_table(i, train_groups[i]))
        return drawn[i]

    valid_cases = [prepare(wind, seeds) for wind, seeds in zip(validation, valid_groups)]
    episodes, rollout, update, optimiser = make(c, config)
    score = jax.jit(lambda params, wind, missions: evaluate(params, config, wind.truth, wind.earlier, missions, c.repeat))
    key = jax.random.key(seed)
    n_obs = senv.obs_size(levels.shape[0])

    if state_path is not None and state_path.exists():
        with state_path.open("rb") as f:
            st = pickle.load(f)
        params, opt_state = jax.device_put(st["params"]), jax.device_put(st["opt_state"])
        s, obs = jax.device_put(st["s"]), jax.device_put(st["obs"])
        done, order, index, curve, best = st["done"], st["order"], st["index"], st["curve"], st["best"]
        best_params = st["best_params"]
        rng = np.random.default_rng()
        rng.bit_generator.state = st["rng"]
        elapsed = st["minutes"]
        log(None, resumed=done)
    else:
        params = init_params(jax.random.fold_in(key, 0), n_obs, c)
        opt_state = optimiser.init(params)
        s = obs = None
        done, order, index, curve, best, best_params = 0, [], None, [], -1.0, None
        rng = np.random.default_rng([seed, 0xCAFE])
        elapsed = 0.0
    began = time.monotonic() - 60 * elapsed
    while done < steps:
        if done % task.n_moves == 0:
            if not order:
                order = rng.permutation(len(training)).tolist()
            index = order.pop()
            s, obs = episodes(jax.random.fold_in(jax.random.fold_in(key, 1), done), training[index].earlier, train_case(index))
        wind = training[index]
        size = min(c.rollout, steps - done)
        s, obs, traj, last_value = rollout(params, s, obs, jax.random.fold_in(jax.random.fold_in(key, 2), done), wind, size)
        lr = c.learning_rate * (1.0 - done / steps if c.anneal else 1.0)
        params, opt_state, stats = update(params, opt_state, traj, last_value, jax.random.fold_in(jax.random.fold_in(key, 3), done),
                                          jnp.float32(lr))
        before, done = done, done + size
        row = {"vector_steps": done, "transitions": done * c.envs, "record_index": index, "reward": float(jnp.mean(traj[4])),
               **{k: float(v) for k, v in stats.items()}}
        if not np.isfinite(list(row.values())).all():
            raise FloatingPointError("nonfinite training reward or loss")
        if done // eval_every > before // eval_every or done == steps:
            values = np.concatenate([np.asarray(score(params, w, m)) for w, m in zip(validation, valid_cases)])
            if not np.all((values >= 0) & (values <= 1)):
                raise FloatingPointError("invalid validation scores")
            row["validation_twr50"] = float(values.mean(dtype=np.float64))
            row["validation_by_launch"] = values.tolist()
            if row["validation_twr50"] > best:
                best = row["validation_twr50"]
                best_params = jax.tree.map(lambda x: np.array(x, copy=True), params)
                if checkpoint is not None:
                    checkpoint("best", best_params)
        row["minutes"] = (time.monotonic() - began) / 60
        curve.append(row)
        log(row)
        if "validation_twr50" in row and state_path is not None and done < steps:
            st = {"params": jax.device_get(params), "opt_state": jax.device_get(opt_state), "s": jax.device_get(s),
                  "obs": jax.device_get(obs), "done": done, "order": list(order), "index": index, "curve": curve, "best": best,
                  "best_params": best_params, "rng": rng.bit_generator.state, "minutes": row["minutes"]}
            tmp = state_path.with_name(state_path.name + ".tmp")
            with tmp.open("wb") as f:
                pickle.dump(st, f)
            tmp.replace(state_path)
    if checkpoint is not None:
        checkpoint("last", jax.device_get(params))
    return best_params, curve


def launch_table(directory, train_info):
    """v2's launch table (as transfer_train.py on the cluster snapshot): window i's launches, checked against the
    record, its launch seeds and the file hashes"""
    raw = (directory / "index.json").read_bytes()
    index = json.loads(raw)
    if len(index["windows"]) != len(train_info):
        raise ValueError("launch table has a different number of windows")

    def load(i, seeds):
        entry = index["windows"][i]
        if entry["record_sha256"] != train_info[i]["sha256"] or entry["seeds"] != [int(x) for x in seeds]:
            raise ValueError(f"launch table window {i} does not match the record or its launch seeds")
        path = directory / entry["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["file_sha256"]:
            raise ValueError(f"launch table file changed: {path}")
        with np.load(path) as f:
            leaves = [jnp.asarray(f[f"leaf{k}"]) for k in range(len(f.files))]
        return Missions(State(*leaves[:-2]), leaves[-2], leaves[-1])

    load.index_sha256 = hashlib.sha256(raw).hexdigest()
    return load


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--valid", nargs="+", type=Path, required=True)
    parser.add_argument("--sigma-ms", type=float, default=3.2)
    parser.add_argument("--steps", type=int, default=312500)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--train-missions", type=int, default=2048)
    parser.add_argument("--valid-missions", type=int, default=128)
    parser.add_argument("--launch-table", type=Path)
    parser.add_argument("--config", default="{}", help="JSON object of PPOConfig fields to change")
    a = parser.parse_args(argv)
    c = PPOConfig()._replace(**json.loads(a.config))
    state_path = a.out / "state.pkl"
    if (a.out / "trained.json").exists():
        print(f"already finished: {a.out}")
        return
    resume = state_path.exists()
    if a.out.exists() and any(a.out.iterdir()) and not resume:
        if set(p.name for p in a.out.iterdir()) - {"manifest.json", "config.json", "curve.jsonl"}:
            parser.error(f"refusing to overwrite {a.out}")
        for p in a.out.iterdir():  # preempted before the first validation: nothing to keep
            p.unlink()
    training, validation = [sorted(p.resolve(strict=True) for p in paths) for paths in (a.train, a.valid)]
    if len(set(training + validation)) != len(training) + len(validation):
        parser.error("repeated record or training/validation overlap")
    train_info = panel(training, False, a.train_missions)
    valid_info = panel(validation, True, a.valid_missions)
    entries = train_info + valid_info
    if len({x["sha256"] for x in entries}) != len(entries):
        parser.error("duplicate weather file contents")
    if any(info["altitude_km"] != valid_info[0]["altitude_km"] for info in entries):
        parser.error("altitude grid differs from the validation panel")
    manifest = {"source": a.source, "seed": a.seed, "learner": "ppo", "train": train_info, "valid": valid_info, "steps": a.steps,
                "eval_every": a.eval_every, "config": c._asdict(), "device": str(jax.devices()[0]), "jax_version": jax.__version__,
                "task": "station_keeping", "sigma_ms": a.sigma_ms, "forecast": "24h persistence rebuilt per window", "score": "TWR50",
                "episode_hours": 48, "record_schedule": "one shuffled window per 960 vector steps, cycle without replacement"}
    table = None
    if a.launch_table is not None:
        table = launch_table(a.launch_table, train_info)
        manifest["launch_table"] = {"dir": str(a.launch_table.resolve()), "index_sha256": table.index_sha256}
    a.out.mkdir(parents=True, exist_ok=True)
    if resume:
        old = json.loads((a.out / "manifest.json").read_text())
        keep = ("source", "seed", "train", "valid", "steps", "eval_every", "config", "sigma_ms", "launch_table")
        if any(old.get(k) != manifest.get(k) for k in keep):
            parser.error("resuming with different settings")
        with (a.out / "resumes.jsonl").open("a") as f:
            print(json.dumps({"device": manifest["device"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}), file=f)
    else:
        (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
        (a.out / "config.json").write_text(json.dumps(c._asdict()))

    def checkpoint(name, params):
        tmp = a.out / f".params_{name}.npz"
        np.savez(tmp, **flatten(params))
        tmp.replace(a.out / f"params_{name}.npz")

    print(f"PPO {a.source} seed {a.seed}, {len(training)} training and {len(validation)} validation records on {manifest['device']}"
          f"{' (resuming)' if resume else ''}", flush=True)
    output = (a.out / "curve.jsonl").open("w" if resume else "x")

    def log(row, resumed=None):
        if row is None:  # rewrite the curve as the saved state has it, dropping rows after it
            with state_path.open("rb") as f:
                for r in pickle.load(f)["curve"]:
                    print(json.dumps(r, allow_nan=False), file=output, flush=True)
            print(f"resumed at {resumed} vector steps", flush=True)
            return
        print(json.dumps(row, allow_nan=False), file=output, flush=True)
        if "validation_twr50" in row:
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "validation_by_launch"}, flush=True)

    with output:
        _, curve = train_transfer_ppo(make_task("station_keeping"), RecordSet(training), RecordSet(validation), c, seed=a.seed,
                                      steps=a.steps, eval_every=a.eval_every, train_missions=a.train_missions,
                                      valid_missions=a.valid_missions, sigma_ms=a.sigma_ms, launch_table=table, log=log,
                                      checkpoint=checkpoint, state_path=state_path)
    best = max((r for r in curve if "validation_twr50" in r), key=lambda r: r["validation_twr50"])
    summary = {"source": a.source, "seed": a.seed, "learner": "ppo", "best_step": best["vector_steps"], "best_twr50": best["validation_twr50"],
               "last_twr50": curve[-1]["validation_twr50"], "transitions": curve[-1]["transitions"],
               "records_used": len({r["record_index"] for r in curve})}
    (a.out / "trained.json").write_text(json.dumps(summary, indent=2))
    state_path.unlink(missing_ok=True)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
