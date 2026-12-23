"""A stateful controller in Gymnasium that adapts to observed forecast discrepancies across an episode.

    python examples/adaptive_planner.py
"""

import gymnasium as gym
import numpy as np

import balloongym as bg


class AdaptiveController:
    """Tracks changes in the corrected wind at the balloon's current altitude and switches from exploration
    (climbing toward the best heading alignment) to cautious holding when forecast uncertainty is high."""

    def __init__(self, n_levels: int = 18):
        names = bg.station_features(n_levels)
        self.sd_idx = names.index("level+0_sd")
        self.angle_start = 7 + 1  # level-(L-1)_angle, stride 3
        self.n_levels = n_levels
        self.reset()

    def reset(self) -> None:
        self.ema_sd = 0.0
        self.steps = 0

    def act(self, obs: np.ndarray) -> int:
        # Track running uncertainty of the corrected forecast at the balloon's current level
        sd = float(obs[self.sd_idx])
        self.ema_sd = sd if self.steps == 0 else 0.85 * self.ema_sd + 0.15 * sd
        self.steps += 1

        angles = obs[7:].reshape(-1, 3)[:, 1]
        best = int(np.argmin(angles)) - len(angles) // 2
        # If local forecast error uncertainty stays high, hold steady unless a much better layer is nearby
        if self.ema_sd > 0.7 and abs(best) <= 1:
            return bg.STAY
        if best > 0:
            return bg.UP
        if best < 0:
            return bg.DOWN
        return bg.STAY


wind = bg.synthetic(hours=120, step_hours=6, levels=18, lat=(-30, 30), resolution_deg=10)
env = gym.make("BalloonGym/StationKeeping-v0", wind=wind, episode_hours=12.0)
controller = AdaptiveController(n_levels=18)

scores = []
for seed in range(4):
    obs, info = env.reset(options={"launch": seed})
    controller.reset()
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(controller.act(obs))
        done = terminated or truncated
    scores.append(info["score"])
print(f"adaptive stateful controller mean TWR50: {np.mean(scores):.3f}")
