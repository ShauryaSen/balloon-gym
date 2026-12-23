"""Small self-contained runs of the controlled experiments in Table 2 of the paper, on synthetic wind.

    python examples/controlled_experiments.py
"""

import jax.numpy as jnp

import balloongym as bg
from balloongym import wind as winds
from balloongym.sim.qrdqn import QRConfig
from balloongym.train import train_qrdqn

WIND = bg.synthetic(seed=0, hours=120, step_hours=6, levels=18, lat=(-30, 30), resolution_deg=10)
TINY_QR = QRConfig(layers=2, hidden=32, envs=8, replay=500, warmup=64, batch=16)


def atmospheric_fidelity():
    """Vary vertical resolution of training winds; hold evaluation wind and learning algorithm fixed."""
    task = bg.task("station_keeping", episode_hours=6.0)
    results = {}
    for levels in (2, 18):
        train_wind = bg.with_levels(WIND, levels)
        params, _ = train_qrdqn(task, train_wind, config=TINY_QR, steps=240, chunk=120, eval_every=240,
                                train_missions=16, valid_missions=4, log=lambda _: None)
        results[levels] = bg.evaluate(task, WIND, "qrdqn", seeds=4, params=params, qr_config=TINY_QR)
    diff = bg.compare(results[18], results[2])
    print(f"1. atmospheric_fidelity (18 vs 2 levels): diff={diff['mean']:+.3f} [{diff['low']:+.3f}, {diff['high']:+.3f}]")


def training_weather():
    """Vary training wind source; hold evaluation wind, launches and learning algorithm fixed."""
    task = bg.task("station_keeping", episode_hours=6.0)
    alt_wind = winds.random_field("gp", seed=1, hours=120, step_hours=6, levels=18, lat=(-30, 30), resolution_deg=10)
    results = {}
    for name, train_wind in (("synthetic", WIND), ("random_gp", alt_wind)):
        params, _ = train_qrdqn(task, train_wind, config=TINY_QR, steps=240, chunk=120, eval_every=240,
                                train_missions=16, valid_missions=4, log=lambda _: None)
        results[name] = bg.evaluate(task, WIND, "qrdqn", seeds=4, params=params, qr_config=TINY_QR)
    diff = bg.compare(results["synthetic"], results["random_gp"])
    print(f"2. training_weather (synthetic vs random_gp): diff={diff['mean']:+.3f}")


def forecast_uncertainty():
    """Vary forecast error magnitude on the same error pattern; hold underlying wind and controller fixed."""
    task = bg.task("station_keeping", episode_hours=6.0)
    scores = {}
    for rms_ms in (1.0, 3.2, 5.7):
        res = bg.evaluate(task, bg.with_forecast_error(WIND, rms_ms, seed=0), "fompc", seeds=4)
        scores[rms_ms] = bg.summary(res["score"])["mean"]
    print("3. forecast_uncertainty (FOMPC): " + ", ".join(f"{k} m/s={v:.3f}" for k, v in scores.items()))


def model_mismatch():
    """Vary kinematic vs powered balloon dynamics; hold controller (pretrained QR-DQN) and launches fixed."""
    params = bg.pretrained("station_keeping", "qrdqn", seed=1)
    kin = bg.evaluate(bg.task("station_keeping", episode_hours=12.0, physics="kinematic"), WIND, "qrdqn", seeds=4, params=params)
    pwr = bg.evaluate(bg.task("station_keeping", episode_hours=12.0, physics="powered", physics_features=False),
                      WIND, "qrdqn", seeds=4, params=params)
    diff = bg.compare(pwr, kin)
    print(f"4. model_mismatch (powered - kinematic): diff={diff['mean']:+.3f} [{diff['low']:+.3f}, {diff['high']:+.3f}]")


def multi_agent_coordination():
    """Vary joint vs independent planning; hold fleet size and information access fixed."""
    joint = bg.evaluate(bg.task("area_coverage", episode_hours=12.0, planning="joint"), WIND, "greedy_steering", seeds=4)
    indep = bg.evaluate(bg.task("area_coverage", episode_hours=12.0, planning="independent"), WIND, "greedy_steering", seeds=4)
    diff = bg.compare(joint, indep)
    print(f"5. multi_agent_coordination (joint - indep): diff={diff['mean']:+.4f} [{diff['low']:+.4f}, {diff['high']:+.4f}]")


def information_sharing():
    """Vary private vs shared measurements across fleet sizes, keeping per-balloon history (12 readings) fixed."""
    levels = WIND.truth.altitude_km.shape[0]
    diffs = {}
    for n in (2, 4, 8):
        start = 5 + 2 * (n - 1)  # belief (u, v) columns start right after mate offsets

        def belief_homing(obs, start=start):
            uv = obs[:, start: start + 2 * levels].reshape(obs.shape[0], levels, 2)
            toward = -(uv[..., 0] * obs[:, 2:3] + uv[..., 1] * obs[:, 3:4])  # align wind with -centre vector
            best = jnp.argmax(toward, axis=1)
            target = -1.0 + 2.0 * best / (levels - 1)
            return jnp.clip(4.0 * (target - obs[:, 0]), -1.0, 1.0)

        shared = bg.evaluate(bg.task("area_coverage", n_balloons=n, sharing="shared", memory=12 * n, episode_hours=12.0),
                             WIND, belief_homing, seeds=4)
        private = bg.evaluate(bg.task("area_coverage", n_balloons=n, sharing="private", memory=12 * n, episode_hours=12.0),
                              WIND, belief_homing, seeds=4)
        diffs[n] = bg.compare(shared, private)["mean"]
    print("6. information_sharing (shared - private): " + ", ".join(f"{n}b={v:+.4f}" for n, v in diffs.items()))


def long_horizon_task_allocation():
    """Vary observation window duration; hold site locations and opening times fixed."""
    scores = {}
    for window_hours in (2.0, 6.0, 12.0):
        task = bg.task("targeted_observation", episode_hours=24.0, window_hours=window_hours)
        scores[window_hours] = bg.summary(bg.evaluate(task, WIND, "greedy_steering", seeds=4)["score"])["mean"]
    print("7. long_horizon_task_allocation: " + ", ".join(f"{h:g}h={v:.3f}" for h, v in scores.items()))


if __name__ == "__main__":
    atmospheric_fidelity()
    training_weather()
    forecast_uncertainty()
    model_mismatch()
    multi_agent_coordination()
    information_sharing()
    long_horizon_task_allocation()
