"""A custom training reward: changes the reward signal in Gymnasium and trainers without changing the mission score.

    python examples/custom_reward.py
"""

import gymnasium as gym
import jax.numpy as jnp

import balloongym as bg
from balloongym.sim.qrdqn import QRConfig
from balloongym.train import train_qrdqn


def fuel_aware_station_reward(info: dict) -> jnp.ndarray:
    """Station keeping: 1 inside the radius, minus a small penalty whenever the balloon vents or pumps."""
    inside = jnp.where(info["distance_km"] <= info["radius_km"], 1.0, 0.0)
    return inside - 0.05 * (info["action"] != bg.STAY)


def compact_fleet_reward(info: dict) -> jnp.ndarray:
    """Area coverage: score gain minus a gentle penalty for straying far from the region centre."""
    return info["score_gain"] - 1e-4 * jnp.mean(info["centre_km"])


wind = bg.synthetic(hours=120, step_hours=6, levels=18, lat=(-30, 30), resolution_deg=10)

# 1. Gymnasium with a custom reward (the score in info["score"] stays the true TWR50 / coverage)
env = gym.make("BalloonGym/StationKeeping-v0", wind=wind, reward=fuel_aware_station_reward, episode_hours=6.0)
obs, _ = env.reset(options={"launch": 0})
total_reward, done = 0.0, False
while not done:
    obs, rew, terminated, truncated, info = env.step(bg.UP)
    total_reward += rew
    done = terminated or truncated
print(f"station keeping (always UP): return={total_reward:.2f}, TWR50 score={info['score']:.3f}")

fleet_env = gym.make("BalloonGym/AreaCoverage-v0", wind=wind, reward=compact_fleet_reward, episode_hours=12.0)
_, _ = fleet_env.reset(options={"launch": 0})
fleet_return, done = 0.0, False
while not done:
    _, rew, terminated, truncated, finfo = fleet_env.step(jnp.zeros(4))
    fleet_return += rew
    done = terminated or truncated
print(f"area coverage (drift):       return={fleet_return:.4f}, coverage score={finfo['score']:.4f}")

# 2. The same reward passed to train_qrdqn (checkpoint selection still uses validation TWR50)
tiny = QRConfig(layers=2, hidden=32, envs=8, replay=500, warmup=64, batch=16)
task = bg.task("station_keeping", episode_hours=6.0)
params, curve = train_qrdqn(task, wind, config=tiny, steps=240, chunk=120, eval_every=240,
                            train_missions=16, valid_missions=4, reward=fuel_aware_station_reward, log=lambda _: None)
score = bg.evaluate(task, wind, "qrdqn", seeds=4, params=params, qr_config=tiny)["score"].mean()
print(f"trained with custom reward:  eval TWR50={score:.3f}, val TWR50={curve[-1]['validation_twr50']:.3f}")
