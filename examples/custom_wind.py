"""A wind source of your own: return arrays in the record layout, and every mission and controller flies it.

    python examples/custom_wind.py
"""

import gymnasium as gym
import numpy as np

import balloongym as bg
from balloongym import sources


def my_model(seed: int) -> dict:
    """A regional wind over the tropical Pacific: westerly-to-easterly shear with altitude plus a drifting wave, m/s"""
    rng = np.random.default_rng(seed)
    hours = np.arange(0.0, 121.0, 3.0)
    altitude_km = np.linspace(14.3, 20.2, 12)
    latitude = np.arange(-20.0, 20.1, 2.0)
    longitude = np.arange(140.0, 220.1, 2.0)
    t, z, y, x = np.meshgrid(hours, altitude_km, latitude, longitude, indexing="ij")
    phase = rng.uniform(0, 2 * np.pi, 2)
    u = 10.0 - 20.0 * (z - 14.3) / 5.9 + 4.0 * np.sin(np.radians(8 * x) - t / 12.0 + phase[0])
    v = 4.0 * np.cos(np.radians(8 * y) + z - t / 18.0 + phase[1])
    return {"u": u, "v": v, "hours": hours, "altitude_km": altitude_km, "latitude": latitude, "longitude": longitude}


wind = bg.from_arrays(my_model(seed=0))  # persistence forecast by default, unless forecast_u/v are supplied
bg.save("my_wind.npz", wind)
loaded = bg.load("my_wind.npz")
for name in ("station_keeping", "area_coverage"):
    res = bg.evaluate(bg.task(name), loaded, "drift", seeds=range(8))
    print(f"{name:16s} drift on my wind: {bg.summary(res['score'])['mean']:.3f}")

# To rotate through newly generated winds during Gymnasium training:
env = gym.make("BalloonGym/StationKeeping-v0", wind=sources.Generator(my_model), wind_every=2, episode_hours=6.0)
obs, info = env.reset(seed=0)
print(f"gym generator obs shape: {obs.shape}, start hours: {info['hours']}")
