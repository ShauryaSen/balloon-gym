"""duration1: BLE and calibrated cBottle trained in lockstep so that every episode lasts equally long in both arms.

python scripts/duration.py train --data MATCHED2_RECORDS --valid VAL/*.npz --seed 1 --out RUN
python scripts/duration.py check --data MATCHED2_RECORDS --steps 40    # unpaired mode equals matched2's trainer

matched2 trained each arm alone: an episode ended when its own balloon reached the box edge or at 48 h, so the
arms saw different episode lengths (calibrated cBottle leaves the box more often than BLE). Here the two arms run
side by side, one environment per index in each arm. When either arm's balloon in environment i reaches the edge,
or both reach 48 h, environment i ends in both arms: each stores that step as a truncation and bootstraps from its
own next observation (as matched2's box-edge ends), and both restart on the same patch at hour 0 from its centre.
Everything else is matched2's, line for line: the patches, the error e, setup C, the per-arm learner, exploration,
replay and validation. The arms share random keys (as two matched2 runs with the same --seed do) but no weights,
replay or observation: arm A's balloon only changes when arm B's episode is cut.

`check` flies both arms unpaired and paired for a few steps from the real data, compares the unpaired run with
transfer_local's trainer bit for bit, and confirms in the paired run that durations, patches and ends are equal.
"""

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import make_task  # noqa: E402
from balloongym.env import StationEnv, missions_for  # noqa: E402
from balloongym.sim import qrdqn  # noqa: E402
from balloongym.sim.degrade import pressure_pa  # noqa: E402
from balloongym.train import VALIDATION_SEED_OFFSET, qr_for_step, transfer_seeds  # noqa: E402
from scripts import transfer_local as local  # noqa: E402
from scripts import transfer_matched as tm  # noqa: E402

ARMS = ("ble", "cbottle_calibrated")
MATCHED2_DATA_SHA = "679da3efc13f377edb60ee6efb925c509dcc3ad57d205c7e30f43bb9159b70ae"
MATCHED1_ERROR_SHA = "c5ff67d03160040d76f9f18c4a79dedd5e76d05f123a15d641b9ada8aba4019e"
STATS = ("ends", "time_ends", "edge_a", "edge_b", "edge_both", "cut_a", "cut_b", "steps_ended_a", "steps_ended_b",
         "patch_mismatch", "move_mismatch", "start_mismatch")


def make(c: qrdqn.QRConfig, config, patches_a, patches_b, train: qrdqn.Missions, *, paired: bool = True):
    """start(key) and run(carry, key, steps) for two learners. Arm a flies patches_a, arm b patches_b (each a
    Wind of truth and forecast, the same patch grid). paired=False is two independent matched2 runs; paired=True
    cuts environment i in both arms whenever it ends in either. The per-arm code is qrdqn.make's."""
    truth_a, forecast_a = patches_a
    truth_b, forecast_b = patches_b
    for x, y in ((truth_a, truth_b), (forecast_a, truth_a)):
        for f in ("hours", "altitude_km", "lat", "lon"):
            if not np.array_equal(np.asarray(getattr(x, f)), np.asarray(getattr(y, f))):
                raise ValueError(f"arms must share the patch grid ({f})")
    n_obs = qrdqn.env.obs_size(truth_a.altitude_km.shape[0])
    optimizer = optax.adam(c.learning_rate, eps=c.adam_eps)
    band_pa = (float(pressure_pa(truth_a.altitude_km[-1])), float(pressure_pa(truth_a.altitude_km[0])))

    def new_episode(key, forecast, train):
        n_missions = train.station_lat.shape[0]
        k1, k2 = jax.random.split(key)
        start, slat, slon = qrdqn._pick(train, jax.random.randint(k1, (), 0, n_missions))
        s = local.reset(config, start, slat, slon)
        return s, local.observe(config, forecast, s), qrdqn.explorer_reset(k2, c, band_pa)

    def episodes_for(key, forecast, train):
        return jax.vmap(functools.partial(new_episode, forecast=forecast, train=train))(jax.random.split(key, c.envs))

    def loss(params, target, batch):
        obs, action, rewards, next_obs, discount, weights = batch
        theta = jax.vmap(lambda q, a: q[a])(qrdqn.quantiles(params, obs, c), action)
        next_q = qrdqn.quantiles(target, next_obs, c)
        best = jnp.argmax(jnp.mean(next_q, -1), -1)
        bootstrap = jax.vmap(lambda q, a: q[a])(next_q, best)
        goal = jax.lax.stop_gradient(rewards[:, None] + discount[:, None] * bootstrap)
        each = jax.vmap(lambda th, g: qrdqn.quantile_huber(th, g, c))(theta, goal)
        return jnp.mean(weights * each), each

    def update(learner, replay, key):
        batch, (t, e) = qrdqn.replay_sample(key, replay, c)
        (value, each), grads = jax.value_and_grad(loss, has_aux=True)(learner.params, learner.target, batch)
        steps, opt = optimizer.update(grads, learner.opt, learner.params)
        params = optax.apply_updates(learner.params, steps)
        n = learner.updates + 1
        target = jax.tree.map(lambda a, b: jnp.where(n % c.target_every == 0, a, b), params, learner.target)
        new_priority = jnp.sqrt(each + 1e-10)
        replay = replay._replace(priority=replay.priority.at[t, e].set(new_priority),
                                 max_priority=jnp.maximum(replay.max_priority, jnp.max(new_priority)))
        return qrdqn.Learner(params, target, opt, n), replay, value

    def start_one(key, forecast, train):
        k1, k2 = jax.random.split(key)
        params = qrdqn.init_params(k1, n_obs, c)
        return (qrdqn.Learner(params, params, optimizer.init(params), jnp.array(0)), qrdqn.replay_init(c, n_obs),
                episodes_for(k2, forecast, train), jnp.zeros(c.envs), jnp.array(0.0))

    @jax.jit
    def start_jit(key, forecast_a, forecast_b, train):
        return start_one(key, forecast_a, train), start_one(key, forecast_b, train)

    def start(key):
        return start_jit(key, forecast_a, forecast_b, train)

    def move(carry, k_walk, truth, forecast):
        """one arm's act and environment step, before any reset"""
        learner, replay, (s, obs, x), returns, last_loss = carry
        policy = qrdqn.act(learner.params, obs, c)
        x, action = jax.vmap(lambda k, xi, a, al: qrdqn.explorer_step(k, xi, c, al, a))(
            jax.random.split(k_walk, c.envs), x, policy, s.balloon.altitude_km)
        s2, obs2, reward, done = jax.vmap(lambda si, ai: local.env_step(config, truth, forecast, si, ai))(s, action)
        b = s2.balloon
        edge = (b.lat <= truth.lat[0]) | (b.lat >= truth.lat[-1]) | (b.lon <= truth.lon[0]) | (b.lon >= truth.lon[-1])
        return (s2, obs2, x), action, reward, done, edge

    def finish(carry, after, action, reward, end, k_reset, k_upd, forecast, train):
        """store the step with `end` as its episode end, restart ended environments, learn: qrdqn's lines"""
        learner, replay, (s, obs, x), returns, last_loss = carry
        s2, obs2, x = after
        replay = qrdqn.replay_add(replay, obs, action, reward, obs2, end)  # own next observation: bootstrap from it
        fresh = episodes_for(k_reset, forecast, train)
        keep = lambda new, old: jax.tree.map(lambda n, o: jnp.where(end.reshape((-1,) + (1,) * (n.ndim - 1)), n, o), new, old)
        s, obs, x = keep(fresh, (s2, obs2, x))
        returns = returns + reward
        ready = (replay.written - (c.n_step - 1)) * c.envs >= jnp.maximum(c.warmup, 1)

        def learn(args):
            learner, replay = args

            def one(carry, k):
                learner, replay, _ = carry
                learner, replay, value = update(learner, replay, k)
                return (learner, replay, value), None

            (learner, replay, value), _ = jax.lax.scan(one, (learner, replay, jnp.array(0.0)),
                                                       jax.random.split(k_upd, c.envs // c.update_every))
            return learner, replay, value

        learner, replay, last_loss = jax.lax.cond(ready, learn, lambda a: (a[0], a[1], last_loss), (learner, replay))
        return (learner, replay, (s, obs, x), returns, last_loss), (jnp.mean(reward), last_loss)

    def vector_step(carry, key, data):
        (truth_a, forecast_a), (truth_b, forecast_b), train = data
        carry_a, carry_b = carry
        k_walk, k_reset, k_upd = jax.random.split(key, 3)  # qrdqn's split; the same keys in both arms
        after_a, act_a, rew_a, done_a, edge_a = move(carry_a, k_walk, truth_a, forecast_a)
        after_b, act_b, rew_b, done_b, edge_b = move(carry_b, k_walk, truth_b, forecast_b)
        if paired:
            end_a = end_b = done_a | done_b
        else:
            end_a, end_b = done_a, done_b
        moves_a, moves_b = after_a[0].env.move, after_b[0].env.move
        time_end = (moves_a >= config.n_moves) & (moves_b >= config.n_moves)
        carry_a, out_a = finish(carry_a, after_a, act_a, rew_a, end_a, k_reset, k_upd, forecast_a, train)
        carry_b, out_b = finish(carry_b, after_b, act_b, rew_b, end_b, k_reset, k_upd, forecast_b, train)
        s_a, s_b = carry_a[2][0], carry_b[2][0]
        ends = end_a | end_b
        count = lambda m: jnp.sum(m.astype(jnp.int32))
        stats = {"ends": count(ends), "time_ends": count(ends & time_end), "edge_a": count(end_a & edge_a),
                 "edge_b": count(end_b & edge_b), "edge_both": count(end_a & end_b & edge_a & edge_b),
                 "cut_a": count(end_a & ~done_a), "cut_b": count(end_b & ~done_b),
                 "steps_ended_a": jnp.sum(jnp.where(end_a, moves_a, 0)), "steps_ended_b": jnp.sum(jnp.where(end_b, moves_b, 0)),
                 "patch_mismatch": count(s_a.patch != s_b.patch), "move_mismatch": count(s_a.env.move != s_b.env.move),
                 "start_mismatch": count(((s_a.balloon.lat != s_b.balloon.lat) | (s_a.balloon.lon != s_b.balloon.lon)
                                          | (s_a.balloon.altitude_km != s_b.balloon.altitude_km)
                                          | (s_a.balloon.hours != s_b.balloon.hours)) & (s_a.env.move == 0))}
        return (carry_a, carry_b), (out_a, out_b, stats)

    @functools.partial(jax.jit, static_argnums=2, donate_argnums=0)
    def run_jit(carry, key, steps: int, data):
        return jax.lax.scan(functools.partial(vector_step, data=data), carry, jax.random.split(key, steps))

    def run(carry, key, steps: int):
        """the patches go in as arguments, as qrdqn.make(dynamic=True) takes them, never as compiled constants"""
        return run_jit(carry, key, steps, ((truth_a, forecast_a), (truth_b, forecast_b), train))

    return start, run


def load(data: Path) -> dict:
    """Both arms' patches from matched2's records, refusing anything but matched2's exact data"""
    arms, built = {}, None
    for source in ARMS:
        arms[source], built = tm.load_arm(data, source)
    return arms, built


def check_data(built: dict, strict: bool) -> None:
    if strict and (built["data_sha256"] != MATCHED2_DATA_SHA or built["error_sha256"] != MATCHED1_ERROR_SHA):
        raise ValueError(f"not matched2's records: data {built['data_sha256']}, error {built['error_sha256']}")


def train(a: argparse.Namespace) -> None:
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError(f"refusing to overwrite {a.out}")
    validation = sorted(p.resolve(strict=True) for p in a.valid)
    if a.valid_missions == 128 and len(validation) != 12:
        raise ValueError("the global arms' 128 launches need all 12 records of 2021")
    valid_info = local.panel(validation, True, a.valid_missions)
    arms, built = load(a.data)
    check_data(built, a.strict)
    task = make_task("station_keeping")
    config = qr_for_step(local.SETUP_C, task.step_minutes)
    records = local.RecordSet(validation)
    env = StationEnv.build(task, records[0]).config._replace(sigma=local.SIGMA_MS)  # train_local's lines
    groups = transfer_seeds(VALIDATION_SEED_OFFSET, a.valid_missions, len(records))
    for record in records:
        if not np.allclose(np.asarray(record.truth.altitude_km), local.ALTITUDE_KM, atol=1e-3):
            raise ValueError("validation records must share the patches' altitude grid")
    cases = [missions_for(task, record, seeds) for record, seeds in zip(records, groups)]
    missions = local.patch_missions(arms[ARMS[0]].truth.uv.shape[0])
    start, run = make(config, env, arms[ARMS[0]], arms[ARMS[1]], missions, paired=True)

    @jax.jit
    def score(params, record, launches):
        return qrdqn.evaluate(params, config, env, record.truth, record.earlier, launches)

    a.out.mkdir(parents=True, exist_ok=True)
    errors = {s: float(jnp.sqrt(jnp.mean((arms[s].truth.uv - arms[s].earlier.uv) ** 2))) for s in ARMS}
    manifest = {
        "experiment": "duration1", "arms": [f"{s}_duration" for s in ARMS], "seed": a.seed, "data": str(a.data.resolve()),
        "data_sha256": built["data_sha256"], "error_sha256": built["error_sha256"], "patches": built["patches"],
        "valid": valid_info, "steps": a.steps, "chunk": a.chunk, "eval_every": a.eval_every, "config": local.SETUP_C._asdict(),
        "device": str(jax.devices()[0]), "jax_version": jax.__version__, "task": "station_keeping", "sigma_ms": local.SIGMA_MS,
        "train_forecast": "truth minus matched2's GP draw e, the same per patch index in both arms",
        "train_forecast_error_rms_ms": errors, "valid_forecast": "24h persistence", "score": "TWR50", "episode_hours": 48,
        "pairing": "environment i ends in both arms when either arm's balloon reaches the box edge, or at 48 h; "
                   "both store a truncation (bootstrap from own next observation) and restart on the same patch at hour 0",
    }
    with (a.out / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)
    dirs = {s: a.out / s for s in ARMS}
    for s, d in dirs.items():
        d.mkdir()
        (d / "config.json").write_text(json.dumps(local.SETUP_C._asdict()))

    def checkpoint(source, which, params):
        tmp = dirs[source] / f".params_{which}.npz"
        np.savez(tmp, **{f"{i}_{j}": x for i, layer in enumerate(params) for j, x in enumerate(layer)})
        tmp.replace(dirs[source] / f"params_{which}.npz")

    print(f"duration1 seed {a.seed}, {built['patches']} patches, errors {errors}, on {manifest['device']}", flush=True)
    key = jax.random.key(a.seed)
    carry = start(jax.random.fold_in(key, 0))
    curve, best, done, began = [], {s: -1.0 for s in ARMS}, 0, time.monotonic()
    totals = {k: 0 for k in STATS}
    with (a.out / "curve.jsonl").open("x") as output:
        while done < a.steps:
            size = min(a.chunk, a.steps - done, a.eval_every - done % a.eval_every)
            carry, (out_a, out_b, stats) = run(carry, jax.random.fold_in(key, done + 1), size)
            done += size
            stats = {k: int(np.sum(np.asarray(v))) for k, v in stats.items()}
            for k in STATS:
                totals[k] += stats[k]
            if stats["patch_mismatch"] or stats["move_mismatch"] or stats["start_mismatch"] or stats["steps_ended_a"] != stats["steps_ended_b"]:
                raise RuntimeError(f"paired environments diverged: {stats}")
            row = {"vector_steps": done, "transitions": done * config.envs, **stats}
            for s, (reward, loss) in zip(ARMS, (out_a, out_b)):
                row[f"reward_{s}"], row[f"loss_{s}"] = float(jnp.mean(reward)), float(loss[-1])
            if not np.isfinite([v for k, v in row.items() if k.startswith(("reward", "loss"))]).all():
                raise FloatingPointError(f"nonfinite training reward or loss: {row}")
            if done % a.eval_every == 0 or done == a.steps:
                for s, arm in zip(ARMS, carry):
                    values = np.concatenate([np.asarray(score(arm[0].params, w, m)) for w, m in zip(records, cases)])
                    if not np.all((values >= 0) & (values <= 1)):
                        raise FloatingPointError("invalid validation scores")
                    row[f"validation_twr50_{s}"] = float(values.mean(dtype=np.float64))
                    row[f"validation_by_launch_{s}"] = values.tolist()
                    if row[f"validation_twr50_{s}"] > best[s]:
                        best[s] = row[f"validation_twr50_{s}"]
                        checkpoint(s, "best", jax.device_get(arm[0].params))
            row["minutes"] = (time.monotonic() - began) / 60
            curve.append(row)
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
            if f"validation_twr50_{ARMS[0]}" in row or done == size:
                print({k: v for k, v in row.items() if "by_launch" not in k}, flush=True)
    for s, arm in zip(ARMS, carry):
        checkpoint(s, "last", jax.device_get(arm[0].params))
    for n, s in enumerate(ARMS):
        rows = [r for r in curve if f"validation_twr50_{s}" in r]
        top = max(rows, key=lambda r: r[f"validation_twr50_{s}"])
        own, other = ("a", "b") if n == 0 else ("b", "a")
        summary = {"source": f"{s}_duration", "seed": a.seed, "best_step": top["vector_steps"],
                   "best_twr50": top[f"validation_twr50_{s}"], "last_twr50": curve[-1][f"validation_twr50_{s}"],
                   "transitions": curve[-1]["transitions"], "episode_ends": totals["ends"], "time_ends": totals["time_ends"],
                   "own_edge_exits": totals[f"edge_{own}"], "partner_edge_exits": totals[f"edge_{other}"],
                   "both_edge_exits": totals["edge_both"], "cut_by_partner": totals[f"cut_{own}"],
                   "mean_episode_steps": totals[f"steps_ended_{own}"] / max(totals["ends"], 1),
                   "patch_mismatch": totals["patch_mismatch"], "move_mismatch": totals["move_mismatch"],
                   "start_mismatch": totals["start_mismatch"]}
        (dirs[s] / "trained.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary), flush=True)


def check(a: argparse.Namespace) -> None:
    """Real-data gate: unpaired == transfer_local's trainer bit for bit; paired keeps durations and patches equal"""
    arms, built = load(a.data)
    check_data(built, a.strict)
    task = make_task("station_keeping")
    config = qr_for_step(local.SETUP_C, task.step_minutes)._replace(**({"envs": a.envs} if a.envs else {}))
    first = local.wind.Wind(*(local.one(f, 0) for f in arms[ARMS[0]]))
    env = StationEnv.build(task, first).config._replace(sigma=local.SIGMA_MS)
    missions = local.patch_missions(arms[ARMS[0]].truth.uv.shape[0])
    key = jax.random.key(a.seed)
    report = {"data_sha256": built["data_sha256"], "error_sha256": built["error_sha256"], "steps": a.steps,
              "envs": config.envs, "device": str(jax.devices()[0])}
    start, run = make(config, env, arms[ARMS[0]], arms[ARMS[1]], missions, paired=False)
    mine, _ = run(start(jax.random.fold_in(key, 0)), jax.random.fold_in(key, 1), a.steps)
    for n, s in enumerate(ARMS):
        ref_start, ref_run, _ = local.local_qrdqn().make(config, env, *arms[s], missions, dynamic=True)
        ref = ref_start(jax.random.fold_in(key, 0), arms[s].earlier, missions)
        ref, _ = ref_run(ref, jax.random.fold_in(key, 1), a.steps, *arms[s], missions)
        same = all(bool(jnp.array_equal(x, y)) for x, y in zip(jax.tree.leaves(mine[n]), jax.tree.leaves(ref)))
        report[f"unpaired_equals_matched2_trainer_{s}"] = same
    start, run = make(config, env, arms[ARMS[0]], arms[ARMS[1]], missions, paired=True)
    began = time.monotonic()
    carry, (out_a, out_b, stats) = run(start(jax.random.fold_in(key, 0)), jax.random.fold_in(key, 1), a.paired_steps or a.steps)
    report["paired_finite"] = bool(all(np.isfinite(np.asarray(x)).all() for x in (*out_a, *out_b)))
    stats = {k: int(np.sum(np.asarray(v))) for k, v in stats.items()}
    report["paired_minutes"] = (time.monotonic() - began) / 60
    report["paired"] = stats
    ends_a, ends_b = (np.asarray(arm[1].end[: a.paired_steps or a.steps]) for arm in carry)
    report["replay_ends_equal"] = bool(np.array_equal(ends_a, ends_b))
    report["ok"] = (report["paired_finite"] and all(report[f"unpaired_equals_matched2_trainer_{s}"] for s in ARMS) and report["replay_ends_equal"]
                    and stats["patch_mismatch"] == 0 and stats["move_mismatch"] == 0 and stats["start_mismatch"] == 0
                    and stats["steps_ended_a"] == stats["steps_ended_b"])
    print(json.dumps(report, indent=2), flush=True)
    if a.report:
        a.report.write_text(json.dumps(report, indent=2))
    if not report["ok"]:
        raise SystemExit("duration check failed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train", help="train both arms in lockstep for one seed")
    t.add_argument("--data", type=Path, required=True, help="matched2's records (matched.npz, manifest.json)")
    t.add_argument("--valid", nargs="+", type=Path, required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--steps", type=int, default=312500)
    t.add_argument("--chunk", type=int, default=40)
    t.add_argument("--eval-every", type=int, default=5000)
    t.add_argument("--valid-missions", type=int, default=128)
    t.add_argument("--no-strict", dest="strict", action="store_false", help="accept data other than matched2's (tests)")
    k = commands.add_parser("check", help="real-data gate before training")
    k.add_argument("--data", type=Path, required=True)
    k.add_argument("--seed", type=int, default=1)
    k.add_argument("--steps", type=int, default=40)
    k.add_argument("--paired-steps", type=int, default=0, help="steps of the paired run (0: --steps)")
    k.add_argument("--envs", type=int, default=0, help="override setup C's 128 environments (0: keep)")
    k.add_argument("--report", type=Path)
    k.add_argument("--no-strict", dest="strict", action="store_false")
    a = parser.parse_args(argv)
    try:
        train(a) if a.command == "train" else check(a)
    except ValueError as problem:
        parser.error(str(problem))


if __name__ == "__main__":
    main()
