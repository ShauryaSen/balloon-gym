"""Fly BalloonGym-trained policies inside BLE (72082fe, source unmodified), through scripts/intoble_adapter.py.
Runs in BLE's venv (speed1/ble-pip3, as blereal1). One JSON per flight, written atomically, skipped if it exists.

    python intoble_fly.py score    ROWS NAME PARAMS.npz LEVELS.json START COUNT     # BLE's generated suite, seed = index
    python intoble_fly.py validate OUT  NAME PARAMS.npz LEVELS.json SEED [SEED ...]  # logged flights + their forecast

LEVELS.json: {"levels_km": [...], "sigma": s, "physics_features": bool} (the policy's level grid, correction scale,
and whether it was trained with BLE's balloon features). The flight loop is blereal1's fly.py (eval_lib.eval_agent's):
env.seed(i), env.reset(), up to 960 steps, ended early by BLE's terminal flags; TWR50 by eval_lib's own test,
divided by the steps flown, and also over all 960 steps.
"""
import datetime as dt
import json
import os
import sys
import time

import numpy as np
from balloon_learning_environment.env import balloon_env  # noqa: F401  (eval.py's import order)
from balloon_learning_environment.env import generative_wind_field
from balloon_learning_environment.eval import eval_lib
from balloon_learning_environment.agents import agent as base_agent
from balloon_learning_environment.agents import agent_registry
from balloon_learning_environment.utils import units

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intoble_adapter as ad  # noqa: E402

MAX_STEPS = 960
KERNEL = os.environ.get("BG_KERNEL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "measured-kernel-2026-11-18.json"))
Agent = ad.make_agent_class(base_agent)
agent_registry.REGISTRY["balloongym"] = (Agent, None)  # registered from this script; BLE's files untouched

mode, out_root, name, params, levels_path = sys.argv[1:6]
spec = json.load(open(levels_path))
policy = ad.Network(params)
observer = ad.Observer(spec["levels_km"], ad.load_kernel(KERNEL), spec["sigma"], spec["physics_features"])
ENV = balloon_env.BalloonEnv(wind_field_factory=generative_wind_field.generative_wind_field_factory, seed=0)


def fly(index, log=None):
    env = ENV
    agent = Agent(env.action_space.n, env.observation_space.shape, policy=policy, observer=observer, log=log)
    agent.set_mode(base_agent.AgentMode.EVAL)
    agent.bind(env)
    t = time.time()
    env.seed(index)
    obs = env.reset()
    s0 = env.get_simulator_state().balloon_state
    start = {"start_offset_km": units.relative_distance(s0.x, s0.y).km, "start_pressure_pa": float(s0.pressure),
             "start_time": str(s0.date_time)}
    action = agent.begin_episode(obs)
    steps = inside = 0
    dist, press, low = [], [], float(s0.battery_charge.watt_hours)
    info, done, reward = {}, False, 0.0
    commands = [0, 0, 0]
    while steps < MAX_STEPS:
        commands[action] += 1
        obs, reward, done, info = env.step(action)
        b = env.get_simulator_state().balloon_state
        inside += eval_lib._balloon_is_within_radius(b, env.radius)
        dist.append(units.relative_distance(b.x, b.y).km)
        press.append(b.pressure)
        low = min(low, b.battery_charge.watt_hours)
        steps += 1
        if done:
            break
        action = agent.step(reward, obs)
    agent.end_episode(reward, done)
    return {"name": name, "index": index, "seed": index, "twr50": inside / steps, "twr50_of_960": inside / MAX_STEPS,
            "inside_steps": inside, "steps": steps, "ended_early": bool(done),
            "out_of_power": bool(info.get("out_of_power", False)), "envelope_burst": bool(info.get("envelope_burst", False)),
            "zeropressure": bool(info.get("zeropressure", False)), "mean_distance_km": float(np.mean(dist)),
            "pressure_min_pa": float(np.min(press)), "pressure_max_pa": float(np.max(press)), "battery_min_wh": low,
            "commands_ble_down_stay_up": commands, **start, "wall_s": time.time() - t}


def write(path, row):
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(row, f)
    os.replace(tmp, path)


def forecast_grid(env, pressures):
    """The episode's forecast on BLE's own 21 x 21 nodes (+-500 km), the given pressures, 0-60 h every 6 h"""
    km = np.arange(-500.0, 501.0, 50.0)
    hours = np.arange(0.0, 61.0, 6.0)
    uv = np.empty((len(hours), len(pressures), len(km), len(km), 2))
    for t, h in enumerate(hours):
        for j, y in enumerate(km):
            for i, x in enumerate(km):
                col = env.arena._wind_field.get_forecast_column(units.Distance(km=x), units.Distance(km=y), list(pressures),
                                                                dt.timedelta(hours=float(h)))
                uv[t, :, j, i] = [(w.u.meters_per_second, w.v.meters_per_second) for w in col]
    return {"km": km.tolist(), "hours": hours.tolist(), "pressures": list(map(float, pressures)), "uv": uv.tolist()}


if mode == "score":
    first, count = int(sys.argv[6]), int(sys.argv[7])
    out = os.path.join(out_root, name)
    os.makedirs(out, exist_ok=True)
    for index in range(first, min(first + count, 384)):
        path = os.path.join(out, f"{index:04d}.json")
        if os.path.exists(path):
            continue
        row = fly(index)
        write(path, row)
        print(name, index, f"twr {row['twr50']:.3f} steps {row['steps']} dist {row['mean_distance_km']:.0f} "
              f"p {row['pressure_min_pa']:.0f}-{row['pressure_max_pa']:.0f} bat {row['battery_min_wh']:.0f} {row['wall_s']:.0f}s", flush=True)
elif mode == "validate":
    os.makedirs(out_root, exist_ok=True)
    for seed in map(int, sys.argv[6:]):
        if seed < 1000:
            raise SystemExit("validation flights must not use BLE's test seeds 0-383")
        log = []
        row = fly(seed, log)
        row["log"] = log
        row["forecast"] = forecast_grid(ENV, observer.level_pa)
        row["levels_km"], row["sigma"], row["physics_features"] = spec["levels_km"], spec["sigma"], spec["physics_features"]
        write(os.path.join(out_root, f"{name}-{seed}.json"), row)
        print(name, seed, f"twr {row['twr50']:.3f} steps {row['steps']}", flush=True)
else:
    raise SystemExit(f"unknown mode {mode}")
