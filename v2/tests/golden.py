"""Numbers the refactor must not move: scores of the built-in controllers on fixed launches for each task, and a few
training losses at a fixed seed. `python tests/golden.py` rewrites tests/golden.json; tests/test_golden.py checks them."""

import json
import sys
from pathlib import Path

import jax
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from balloongym import benchmark, make_task  # noqa: E402
from balloongym import wind as winds  # noqa: E402
from balloongym.env import StationEnv, missions_for  # noqa: E402
from balloongym.sim import qrdqn, rl, station_env  # noqa: E402
from balloongym.sim.config import RLConfig  # noqa: E402
from balloongym.train import train_qrdqn, train_transfer  # noqa: E402

SETUP_C = qrdqn.QRConfig(layers=3, hidden=256, learning_rate=5e-5)


def station_wind():
    return winds.synthetic(seed=1, hours=120, step_hours=1, levels=18, lat=(-30.0, 30.0), resolution_deg=5.0)


def window_wind(seed=2):
    """A record shaped like the benchmark's: 240 h, 6-hourly, 18 levels"""
    return winds.synthetic(seed=seed, hours=240, step_hours=6, levels=18, lat=(-30.0, 30.0), resolution_deg=10.0)


def fleet_wind():
    return winds.synthetic(seed=3, hours=120, step_hours=6, levels=18, resolution_deg=10.0, lat=(-30.0, 30.0))


def station_scores() -> dict:
    task, wind = make_task("station_keeping"), station_wind()
    out = {c: benchmark.evaluate(task, wind, c, seeds=range(3))["value"].tolist() for c in ("coast", "mpc")}
    # the paper's flight: qrdqn.evaluate at the fixed forecast scale 3.2 m/s, setup C weights
    w = window_wind()
    env = StationEnv.build(task, w).config._replace(sigma=3.2)
    m = missions_for(task, w, range(4))
    params = qrdqn.init_params(jax.random.key(0), station_env.obs_size(18), SETUP_C)
    out["setup_c_random"] = np.asarray(qrdqn.evaluate(params, SETUP_C, env, w.truth, w.earlier, m)).tolist()
    out["start_hours"] = np.asarray(m.start.hours).tolist()
    return out


def legacy_scores() -> dict:
    task, wind = make_task("reach"), winds.synthetic()
    return {"reach_coast": benchmark.evaluate(task, wind, "coast", seeds=range(2))["value"].tolist()}


def fleet_scores() -> dict:
    from balloongym import missions as ft
    from balloongym import missions as pilot
    from balloongym.train import FLEET_RL

    wind, out = fleet_wind(), {}
    for task in ("area", "targets"):
        m = ft.Mission(task)
        launches, drawn = ft.draw_launches(m, wind, [0, 1])
        for c in ("drift", "steer"):
            out[f"{task}_{c}"] = [pilot.score(task, m.cfg, d, pilot.fly(task, c, m.cfg, wind, d))[ft.HEADLINE[task]] for d in drawn]
        params = rl.init_params(jax.random.key(1), ft.make_env(m).obs_size(18), FLEET_RL)
        params["pi"][-1]["w"] = params["pi"][-1]["w"] * 300.0
        values, _, _ = ft.make_evaluate(m)(params, wind.truth, wind.earlier, launches)
        out[f"{task}_policy"] = np.asarray(values[ft.HEADLINE[task]]).tolist()
    return out


def training_losses() -> dict:
    task = make_task("station_keeping")
    small = qrdqn.QRConfig(layers=2, hidden=32, envs=4, warmup=16, replay=2000, batch=8, learning_rate=1e-3)
    _, curve = train_qrdqn(task, station_wind(), small, seed=0, steps=40, chunk=20, eval_every=40, train_missions=8, log=lambda r: None)
    out = {"qrdqn_loss": [r["loss"] for r in curve], "qrdqn_valid": curve[-1]["validation_twr50"]}
    _, curve = train_transfer(task, [window_wind(4), window_wind(5)], [window_wind(6)], small, seed=0, steps=40, chunk=20, eval_every=40,
                              train_missions=8, valid_missions=4, log=lambda r: None)
    out["transfer_loss"] = [r["loss"] for r in curve]
    out["transfer_valid"] = curve[-1]["validation_twr50"]

    from balloongym import missions as ft
    from balloongym.train import train_fleet

    m = ft.Mission("area")
    w = fleet_wind()
    training = [(w, ft.draw_launches(m, w, range(100_000, 100_004))[0])]
    validation = [(w, ft.draw_launches(m, w, range(200_000, 200_002))[0])]
    config = RLConfig(envs=4, hidden=16, minibatches=4, epochs=1)
    _, curve = train_fleet(m, training, validation, config, seed=0, iterations=2, eval_every=2, log=lambda r: None)
    out["fleet_train"] = [r["train_coverage"] for r in curve]
    out["fleet_valid"] = curve[-1]["validation_coverage"]
    return out


def measured_sigma() -> dict:
    """Station keeping with the correction's scale set to the wind's own error, as env.station_config read it before
    the scale was fixed at FORECAST_SIGMA_MS: these must equal the numbers recorded before that change"""
    from balloongym.sim.degrade import error_size
    from balloongym.sim.fidelity import LAUNCH_BAND

    wind = station_wind()
    task = make_task("station_keeping", sigma_ms=float(error_size(wind.truth, wind.earlier, LAUNCH_BAND)))
    small = qrdqn.QRConfig(layers=2, hidden=32, envs=4, warmup=16, replay=2000, batch=8, learning_rate=1e-3)
    _, curve = train_qrdqn(task, wind, small, seed=0, steps=40, chunk=20, eval_every=40, train_missions=8, log=lambda r: None)
    return {"mpc": benchmark.evaluate(task, wind, "mpc", seeds=range(3))["value"].tolist(), "qrdqn_loss": [r["loss"] for r in curve],
            "qrdqn_valid": curve[-1]["validation_twr50"]}


PARTS = {"station": station_scores, "legacy": legacy_scores, "fleet": fleet_scores, "training": training_losses}

if __name__ == "__main__":
    import time

    result = {}
    for name, part in PARTS.items():
        began = time.time()
        result[name] = part()
        print(name, round(time.time() - began, 1), "s", result[name], flush=True)
    old = json.loads((HERE / "golden.json").read_text())
    result["before_fixed_sigma"] = old.get("before_fixed_sigma") or measured_sigma()
    (HERE / "golden.json").write_text(json.dumps(result, indent=1) + "\n")
