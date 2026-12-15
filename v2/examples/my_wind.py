"""A wind source of your own: return arrays in the record layout, and every task and controller flies it.

    python examples/my_wind.py
"""

import numpy as np

import balloongym as bg


def my_model(seed: int) -> dict:
    """A regional wind over the tropical Pacific: a westerly-to-easterly shear with altitude plus a drifting wave, in m/s"""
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


wind = bg.from_arrays(my_model(seed=0))  # the forecast is persistence, the truth 24 h earlier, unless the arrays carry forecast_u/v
bg.save("my_wind.npz", wind)  # a record file: bg.load("my_wind.npz") reads it back unchanged
for name in ("station_keeping", "area_coverage"):
    res = bg.evaluate(bg.task(name), wind, "drift", seeds=range(8))
    print(f"{name:16s} drift on my wind: {bg.summary(res['score'])['mean']:.3f}")

# To train on a new chunk of weather every few episodes, wrap the model as a source for the Gymnasium environment:
#   from balloongym import sources
#   gym.make("BalloonGym/StationKeeping-v0", wind=sources.Generator(my_model), wind_every=64)
