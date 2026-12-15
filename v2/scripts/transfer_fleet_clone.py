"""Diagnostic, not part of the experiment: can the fleet policy's network, on its own observation, imitate steer?
Steer flies in the trainer's environment (its target turned into the hour's climb rate) on training launches, the
policy network is fitted to its rates, and the clone's mean action flies the run's 2021 validation launches. If the
clone cannot get near steer, the observation or the network is the limit, not PPO. Never reads 2022.

    python scripts/transfer_fleet_clone.py --task targets --train records/era5_train/*.npz \
        --valid records/era5_val/*.npz --out runs/clone-targets [--per-window 192] [--hidden 64 256]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import mission_scores as scores
from balloongym.sim import rl
from scripts import mission_pilot as pilot
from scripts import transfer_fleet_train as ft
from scripts.transfer_train import panel


def steer_in_env(mission: ft.Mission, wind, launches, drawn, sample=None):
    """Fly steer through ft.make_env: (obs (D, N, F), steer's action as tanh(u) would give it (D, N), headline per launch)"""
    env, cfg = ft.make_env(mission), mission.cfg
    reset, advance = jax.jit(env.reset), jax.jit(env.advance)
    obs_all, act_all, scored = [], [], []
    for i in range(len(drawn)) if sample is None else sample:
        launch, d = ft.take(launches, i), drawn[i]
        cells = scores.region_cells(d.lat0, d.lon0, cfg.region_radius_km, cfg.cell_km) if mission.task == "area" else None
        obs, s = reset(wind.truth, wind.earlier, launch)
        for k in range(mission.n_decisions):
            seen = np.asarray(s.seen) if mission.task == "targets" else None
            target = pilot.steer(mission.task, cfg, wind.earlier, d, s.balloons, k * mission.decide_hours, seen, cells)
            rate = np.clip((target - np.asarray(s.balloons.altitude_km)) / mission.decide_hours, -mission.rate_cap, mission.rate_cap)
            obs_all.append(np.asarray(obs))
            if mission.action == "rate":
                act_all.append(rate / mission.rate_cap)
            else:  # the target altitude, as tanh(u) spans the band (ft.rate)
                lo, hi = float(wind.earlier.altitude_km[0]), float(wind.earlier.altitude_km[-1])
                act_all.append(np.clip(2.0 * (target - lo) / (hi - lo) - 1.0, -0.999, 0.999))
            obs, s, _, _ = advance(wind.truth, wind.earlier, launch, s, jnp.asarray(rate, jnp.float32))
        scored.append(float(env.metrics(launch, s)[ft.HEADLINE[mission.task]]))
    return np.stack(obs_all), np.stack(act_all), scored


def fit(obs, act, size, hidden, *, seed=0, epochs=60, batch=1024, lr=1e-3):
    """The policy network (rl.init_params) fitted so cap * tanh(mean) matches steer's rate: least squares"""
    params = rl.init_params(jax.random.key(seed), size, dataclasses.replace(ft.FLEET_RL, hidden=hidden))
    x, y = jnp.asarray(obs.reshape(-1, size)), jnp.asarray(act.reshape(-1))
    opt = optax.adam(lr)
    state = opt.init(params["pi"])
    loss = lambda pi, xb, yb: jnp.mean((jnp.tanh(rl._mlp(pi, xb)) - yb) ** 2)

    @jax.jit
    def epoch(pi, state, key):
        order = jax.random.permutation(key, x.shape[0])[: (x.shape[0] // batch) * batch].reshape(-1, batch)

        def one(carry, idx):
            pi, state = carry
            g = jax.grad(loss)(pi, x[idx], y[idx])
            u, state = opt.update(g, state, pi)
            return (optax.apply_updates(pi, u), state), None

        return jax.lax.scan(one, (pi, state), order)[0]

    key, pi = jax.random.key(seed + 1), params["pi"]
    for _ in range(epochs):
        key, k = jax.random.split(key)
        pi, state = epoch(pi, state, k)
    params["pi"] = pi
    return params, float(loss(pi, x, y)), float(jnp.mean(jnp.sign(jnp.round(jnp.tanh(rl._mlp(pi, x)))) == jnp.sign(jnp.round(y))))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=ft.TASKS)
    p.add_argument("--train", nargs="+", type=Path, required=True)
    p.add_argument("--valid", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-window", type=int, default=192, help="steer episodes per training window")
    p.add_argument("--hidden", type=int, nargs="+", default=[64, 256])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--action", choices=ft.ACTIONS, default="rate")
    p.add_argument("--features", choices=ft.FEATURES, default="base")
    a = p.parse_args(argv)
    if any("2022" in path.name for path in a.train + a.valid):
        p.error("never 2022")
    mission = ft.Mission(a.task, action=a.action, features=a.features).check()
    sets = {name: ft.RecordSet(mission, [Path(x["file"]) for x in info], [x["launch_seeds"] for x in info], [x["start_hours"] for x in info])
            for name, info in (("train", panel(sorted(a.train), False, 2184)), ("valid", panel(sorted(a.valid), True, 128)))}
    a.out.mkdir(parents=True, exist_ok=True)
    began, rng = time.time(), np.random.default_rng(0)
    obs, act, steer_train = [], [], []
    for i in range(len(sets["train"])):
        wind, launches = sets["train"][i]
        drawn = ft.draw_launches(mission, wind, sets["train"].groups[i])[1]
        o, u, s = steer_in_env(mission, wind, launches, drawn, rng.choice(len(drawn), a.per_window, replace=False))
        obs.append(o)
        act.append(u)
        steer_train += s
        print(f"train window {i}: steer in env {np.mean(s):.4f}, {(time.time() - began) / 60:.1f} min", flush=True)
    obs, act = np.concatenate(obs), np.concatenate(act)
    size = obs.shape[-1]
    evaluate, headline = ft.make_evaluate(mission), ft.HEADLINE[a.task]
    clones = {h: fit(obs, act, size, h, epochs=a.epochs) for h in a.hidden}
    result = {"task": a.task, "samples": int(act.size), "steer_in_env_train": float(np.mean(steer_train)),
              "action_share": {"climb": float((act > 0.5).mean()), "sink": float((act < -0.5).mean())},
              "fit": {h: {"mse": c[1], "agree": c[2]} for h, c in clones.items()}, "valid": {}}
    rows = {name: [] for name in ["drift", "steer_in_env", *[f"clone_h{h}" for h in a.hidden]]}
    for i in range(len(sets["valid"])):
        wind, launches = sets["valid"][i]
        drawn = ft.draw_launches(mission, wind, sets["valid"].groups[i])[1]
        rows["steer_in_env"] += steer_in_env(mission, wind, launches, drawn)[2]
        rows["drift"] += np.asarray(evaluate(None, wind.truth, wind.earlier, launches)[0][headline]).tolist()
        for h, c in clones.items():
            rows[f"clone_h{h}"] += np.asarray(evaluate(c[0], wind.truth, wind.earlier, launches)[0][headline]).tolist()
        print(f"valid window {i}", {k: round(float(np.mean(v)), 4) for k, v in rows.items()}, flush=True)
    result["valid"] = {k: {"mean": float(np.mean(v)), "se": float(np.std(v, ddof=1) / np.sqrt(len(v)))} for k, v in rows.items()}
    result["minutes"] = (time.time() - began) / 60
    for h, c in clones.items():
        ft.save_params(a.out / f"clone_h{h}.npz", c[0])
    (a.out / "clone.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
