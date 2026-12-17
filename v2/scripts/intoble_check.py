"""Adapter validation (into_ble.md): on flights recorded inside BLE (intoble_fly.py validate), does the observation the
adapter built equal the one BalloonGym's own environment builds for the same state and winds?

    python scripts/intoble_check.py OUT.json LOG.json [LOG.json ...]

For each logged step: the balloon's place, height and time, the readings taken so far (the adapter's logged
measurement minus forecast, into station_env's buffer by its own rule) and the episode's forecast exported from BLE
on its 21 x 21 nodes are handed to balloongym.sim.station_env.observe (and the logged battery, superpressure and BLE
day flag to physics.features' formula). Reports the max |difference| per feature group, and how BLE's applied
command lines up with the policy's action (BalloonGym UP 0 -> BLE UP 2, DOWN 2 -> BLE DOWN 0).
"""
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import make_task, physics  # noqa: E402
from balloongym.env import StationEnv  # noqa: E402
from balloongym.sim import station_env  # noqa: E402
from balloongym.sim.dynamics import State  # noqa: E402
from balloongym.sim.wind import WindField  # noqa: E402
from balloongym.wind import Wind  # noqa: E402

KM_PER_DEG = float(np.radians(1.0) * 6371.0)


def forecast_field(f, levels):
    km = np.asarray(f["km"])
    uv = np.asarray(f["uv"], np.float32)  # (t, level, y, x, 2)
    return WindField(jnp.asarray(f["hours"], jnp.float32), jnp.asarray(levels, jnp.float32), jnp.asarray(km / KM_PER_DEG, jnp.float32),
                     jnp.asarray(180.0 + km / KM_PER_DEG, jnp.float32), jnp.asarray(uv))


def check(row):
    levels = np.asarray(row["levels_km"])
    field = forecast_field(row["forecast"], levels)
    task = make_task("station_keeping", physics="ble")
    config = StationEnv.build(task, Wind(field, field)).config._replace(sigma=row["sigma"])
    observe = jax.jit(lambda s: station_env.observe(config, field, s))
    m = config.memory
    buf = {k: np.zeros(m, np.float32) for k in ("lat", "lon", "alt", "hours")}
    res, count, last = np.zeros((m, 2), np.float32), 0, station_env.STAY
    diffs, mine_all, theirs_all = [], [], []
    for t, z in enumerate(row["log"]):
        if t:  # station_env.env_step's rule, with the move counter before the step
            if (t - 1) % config.thin == 0:
                i = count % m
                buf["lat"][i], buf["lon"][i], buf["alt"][i], buf["hours"][i] = z["lat"], z["lon"], z["alt"], z["hours"]
                res[i] = z["reading"]
                count += 1
            last = row["log"][t - 1]["action"]
        b = State(*(jnp.asarray(z[k], jnp.float32) for k in ("lat", "lon", "alt", "hours")))
        s = station_env.EnvState(b, jnp.asarray(0.0, jnp.float32), jnp.asarray(180.0, jnp.float32), jnp.asarray(t), jnp.asarray(last),
                                 *(jnp.asarray(buf[k]) for k in ("lat", "lon", "alt", "hours")), jnp.asarray(res), jnp.asarray(count))
        theirs = np.asarray(observe(s))
        if row["physics_features"]:
            theirs = np.concatenate([theirs, [z["battery"] / physics.BATTERY_WH, z["sp"] / physics.SP_MAX, float(z["day"])]])
        mine = np.asarray(z["obs"], np.float32)
        diffs.append(np.abs(mine - theirs))
        mine_all.append(mine)
        theirs_all.append(theirs)
    d = np.array(diffs)
    n = len(levels)
    w = slice(7, 7 + 3 * (2 * n - 1))
    groups = {"altitude": d[:, 0], "heading": d[:, 1:3], "distance": d[:, 3], "last_action": d[:, 4:7],
              "wind_sd": d[:, w][:, 0::3], "wind_angle": d[:, w][:, 1::3], "wind_speed": d[:, w][:, 2::3]}
    if row["physics_features"]:
        groups.update(battery=d[:, -3], superpressure=d[:, -2], day=d[:, -1])
    out = {k: float(np.max(v)) for k, v in groups.items()}
    worst = int(np.argmax(d[:, 1:3].max(1)))
    dist = [z["x_km"] ** 2 + z["y_km"] ** 2 for z in row["log"]]
    out["heading_worst_at_distance_km"] = float(np.sqrt(dist[worst]))
    return out, d.shape[0]


def main():
    out, logs = sys.argv[1], sys.argv[2:]
    result = {"flights": {}}
    for p in logs:
        row = json.load(open(p))
        groups, steps = check(row)
        # BLE applies BLE command (2 - action); a vent (BLE UP) at positive superpressure lowers the air in the ballonet
        acts = [z["action"] for z in row["log"]]
        # BLE's pressure over the step that followed each policy action (BalloonGym UP must vent and rise: dp < 0)
        dp = {a: [] for a in (0, 1, 2)}
        for z0, z1 in zip(row["log"][:-1], row["log"][1:]):
            dp[z0["action"]].append(z1["pressure"] - z0["pressure"])
        meaning = {name: {"steps": len(dp[a]), "mean_dp_pa": float(np.mean(dp[a])) if dp[a] else None,
                          "share_rising": float(np.mean(np.array(dp[a]) < 0)) if dp[a] else None}
                   for a, name in ((0, "UP"), (1, "STAY"), (2, "DOWN"))}
        result["flights"][Path(p).name] = {"steps": steps, "max_abs_diff": groups, "twr50": row["twr50"],
                                           "policy_actions_up_stay_down": [acts.count(0), acts.count(1), acts.count(2)],
                                           "ble_commands_down_stay_up": row["commands_ble_down_stay_up"], "action_meaning": meaning}
        print(Path(p).name, steps, json.dumps(groups), json.dumps(meaning), flush=True)
    worst = {}
    for f in result["flights"].values():
        for k, v in f["max_abs_diff"].items():
            worst[k] = max(worst.get(k, 0.0), v)
    result["worst"] = worst
    print("worst", json.dumps(worst))
    Path(out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
