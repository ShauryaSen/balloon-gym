"""BalloonGym station-keeping speed: Gymnasium env on one CPU core, and StationEnv vmapped on a GPU.

    python bg_speed.py single RECORD OUT.json      # one env, random actions (run on one core, JAX on CPU)
    python bg_speed.py batched RECORD OUT.json 128,1024,4096,16384
"""
import json, sys, time, platform, os
import numpy as np


def median(xs):
    return float(np.median(xs))


def single(record, out):
    import gymnasium as gym
    import jax
    import balloongym as bg  # registers the env
    from balloongym.env import StationEnv, missions_for
    t = time.perf_counter()
    env = gym.make("BalloonGym/StationKeeping-v0", wind=record)
    make_s = time.perf_counter() - t
    rng = np.random.default_rng(0)
    # warm-up: compile reset and step
    t = time.perf_counter(); env.reset(seed=0); first_reset = time.perf_counter() - t
    t = time.perf_counter(); env.step(int(rng.integers(3))); first_step = time.perf_counter() - t
    resets = []
    for i in range(20):
        t = time.perf_counter(); env.reset(seed=1000 + i); resets.append(time.perf_counter() - t)
    env.reset(seed=1999)  # one warm-up episode, not counted
    while True:
        _, _, term, trunc, _ = env.step(int(rng.integers(3)))
        if term or trunc:
            break
    eps = []
    for i in range(10):
        env.reset(seed=2000 + i)
        n = 0; t = time.perf_counter()
        while True:
            _, _, term, trunc, info = env.step(int(rng.integers(3))); n += 1
            if term or trunc:
                break
        eps.append({"steps": n, "seconds": time.perf_counter() - t, "score": float(info["score"])})
    # the pure-JAX path on the same core: StationEnv, one balloon, a whole episode in one lax.scan
    import jax.numpy as jnp
    task = bg.task("station_keeping")
    wind = bg.load(record)
    core = StationEnv.build(task, wind)
    missions = missions_for(task, wind, range(100_000, 100_064))
    n_moves = core.config.n_moves

    @jax.jit
    def episode(key):
        k0, k1 = jax.random.split(key)
        obs, s = core.reset(wind, missions, k0)
        acts = jax.random.randint(k1, (n_moves,), 0, 3)
        def body(s, a):
            obs, s, r, term, trunc, info = core.step(wind, s, a)
            return s, r
        s, rs = jax.lax.scan(body, s, acts)
        return rs.sum()
    t = time.perf_counter(); episode(jax.random.key(0)).block_until_ready(); compile_s = time.perf_counter() - t
    scan = []
    for i in range(5):
        t = time.perf_counter(); episode(jax.random.key(i + 1)).block_until_ready(); scan.append(time.perf_counter() - t)
    res = {
        "mode": "single", "record": record, "host": platform.node(), "jax": jax.__version__, "backend": jax.default_backend(),
        "make_s": make_s, "first_reset_s": first_reset, "first_step_s": first_step,
        "reset_median_s": median(resets), "resets_s": resets,
        "episodes": eps, "gym_steps_per_s_median": median([e["steps"] / e["seconds"] for e in eps]),
        "scan_compile_s": compile_s, "scan_episode_s": scan, "n_moves": n_moves,
        "scan_steps_per_s_median": median([n_moves / x for x in scan]),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
    }
    json.dump(res, open(out, "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k not in ("resets_s",)}, indent=1))


def batched(record, out, sizes):
    import jax, jax.numpy as jnp
    import balloongym as bg
    task = bg.task("station_keeping")
    wind = bg.load(record)
    core = StationEnv.build(task, wind)
    missions = missions_for(task, wind, range(100_000, 100_256))
    n_moves = core.config.n_moves
    rows = []
    for B in sizes:
        @jax.jit
        def episodes(key):
            k0, k1 = jax.random.split(key)
            obs, s = jax.vmap(core.reset, in_axes=(None, None, 0))(wind, missions, jax.random.split(k0, B))
            acts = jax.random.randint(k1, (n_moves, B), 0, 3)
            step = jax.vmap(core.step, in_axes=(None, 0, 0))
            def body(s, a):
                obs, s, r, term, trunc, info = step(wind, s, a)
                return s, r.sum()
            s, rs = jax.lax.scan(body, s, acts)
            return rs.sum(), obs.sum(), s.env.move.mean(), s.inside.mean()
        t = time.perf_counter(); jax.block_until_ready(episodes(jax.random.key(0))); compile_s = time.perf_counter() - t
        times = []
        for i in range(5):
            t = time.perf_counter(); jax.block_until_ready(episodes(jax.random.key(i + 1))); times.append(time.perf_counter() - t)
        check = [float(x) for x in episodes(jax.random.key(99))]
        row = {"check_reward_obs_moves_inside": check, "balloons": B, "compile_plus_first_s": compile_s, "episode_s": times,
               "steps_per_s_median": B * n_moves / median(times)}
        rows.append(row); print(json.dumps(row), flush=True)
    dev = jax.devices()[0]
    res = {"mode": "batched", "record": record, "host": platform.node(), "jax": jax.__version__, "device": str(dev),
           "device_kind": getattr(dev, "device_kind", None), "n_moves": n_moves, "rows": rows}
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    mode, record, out = sys.argv[1:4]
    if mode == "single":
        single(record, out)
    else:
        batched(record, out, [int(x) for x in sys.argv[4].split(",")])
