"""An Earth2Studio data source as wind: a stand-in source that follows the DataSource protocol exactly
(source(time, variable) -> DataArray with dims time, variable, lat, lon; lat descending, as Earth2Studio's)."""

import datetime as dt

import gymnasium as gym
import numpy as np
import pytest

import balloongym  # noqa: F401
from balloongym import earth2, era5

xr = pytest.importorskip("xarray")
START = dt.datetime(2022, 7, 1)


class Source:
    """u = 10 sin(lat) + level / 10 + hours / 100, v = cos(lon); `independent` adds fresh noise to every time, as a
    source that samples each timestamp on its own would"""

    def __init__(self, independent: bool = False):
        self.independent, self.calls = independent, 0
        self.lat, self.lon = np.linspace(90, -90, 181), np.arange(0.0, 360.0, 1.0)

    def __call__(self, time, variable):
        self.calls += 1
        hours = np.array([(t - START).total_seconds() / 3600 for t in time])
        out = np.zeros((len(time), len(variable), self.lat.size, self.lon.size), np.float32)
        rng = np.random.default_rng(len(time))
        for j, name in enumerate(variable):
            level = float(name[1:].rstrip("k"))
            if name[0] == "u":
                out[:, j] = 10 * np.sin(np.radians(self.lat))[None, :, None] + level / 10 + hours[:, None, None] / 100
            else:
                out[:, j] = np.cos(np.radians(self.lon))[None, None, :]
            if self.independent:
                out[:, j] += rng.normal(0, 10, out[:, j].shape)
        return xr.DataArray(out, dims=["time", "variable", "lat", "lon"],
                            coords={"time": time, "variable": variable, "lat": self.lat, "lon": self.lon})


def test_levels_are_the_simulators_altitudes():
    assert earth2.altitude_km("49k") == era5.level_altitude_km(49)
    assert earth2.altitude_km(50) == pytest.approx(20.6, abs=0.05) and earth2.altitude_km(200) == pytest.approx(11.8, abs=0.05)
    assert [earth2.altitude_km(p) for p in earth2.PRESSURE_BAND] == sorted([earth2.altitude_km(p) for p in earth2.PRESSURE_BAND], reverse=True)


def test_a_fetch_is_the_sources_values_on_the_benchmarks_grid():
    when = earth2.times(START, 48.0, 3.0)
    assert when[0] == START - dt.timedelta(hours=24) and len(when) == 25
    a = earth2.fetch(Source(), when, earth2.PRESSURE_BAND, lat=(-30, 30), every_deg=2.0)
    assert a["u"].shape == (25, 5, 31, 180) and a["latitude"][0] == 30.0 and a["longitude"][1] == 2.0
    i = int(np.flatnonzero(a["latitude"] == 10.0)[0])
    assert a["u"][8, 1, i, 0] == pytest.approx(10 * np.sin(np.radians(10)) + 7.0 + 0.0, abs=1e-4)  # 70 hPa at the start
    assert a["v"][0, 0, 0, 45] == pytest.approx(np.cos(np.radians(90)), abs=1e-6)
    assert a["hours"][-1] == 72.0


def test_an_earth2studio_source_flies_every_task():
    source = Source()
    gen = earth2.generator(source, START, chunk_hours=168.0, levels=earth2.PRESSURE_BAND)
    for name, kwargs in (("StationKeeping", {"n_moves": 10}), ("Reach", {"distance_km": 1000.0, "n_moves": 3})):
        env = gym.make(f"BalloonGym/{name}-v0", wind=gen, wind_every=1, task_kwargs=kwargs)
        for i in range(2):
            env.reset(seed=i)
            env.step(env.action_space.sample())
    assert env.unwrapped.wind.truth.altitude_km.shape == (5,)


def test_a_source_that_samples_each_time_alone_is_flagged():
    when = earth2.times(START, 48.0, 3.0)
    assert earth2.coherence(earth2.fetch(Source(), when, (50, 70))) > earth2.COHERENT
    assert earth2.coherence(earth2.fetch(Source(independent=True), when, (50, 70))) < 0.5
    with pytest.warns(UserWarning, match="independently"):
        earth2.generator(Source(independent=True), START, 72.0, (50, 70))


class Prognostic:
    """A stand-in Earth2Studio prognostic model: create_iterator yields (array, coords) videos of 4 frames, 6 h apart,
    with batch and time dimensions in front, as CBottleVideo's do; u grows by 1 m/s per hour of lead time"""

    def __init__(self):
        self.lat, self.lon = np.linspace(90, -90, 91), np.arange(0.0, 360.0, 2.0)

    def create_iterator(self, x, coords):
        names = earth2.variables(earth2.PRESSURE_BAND)
        for k in range(100):
            lead = np.array([np.timedelta64(6 * (3 * k + j), "h") for j in range(4)])  # the first frame of each video repeats the last
            data = np.zeros((1, 1, 4, len(names), self.lat.size, self.lon.size), np.float32)
            data[..., 0::2, :, :] = (lead / np.timedelta64(1, "h"))[None, None, :, None, None, None]
            coords = {"batch": np.array([0]), "time": np.array([np.datetime64("2022-07-01")]), "lead_time": lead,
                      "variable": np.array(names), "lat": self.lat, "lon": self.lon}
            yield data, coords


def test_a_prognostic_models_forecast_is_wind():
    a = earth2.frames(Prognostic().create_iterator(None, None), earth2.PRESSURE_BAND, hours=48.0)
    assert np.allclose(a["hours"], np.arange(0, 55, 6.0)) and a["u"].shape[:2] == (10, 5)  # whole videos, to past 48 h
    assert np.allclose(a["u"][:, 0, 10, 10], a["hours"]) and np.allclose(a["v"], 0.0)
    model = Prognostic()
    gen = earth2.prognostic_generator(model, START, chunk_hours=168.0, levels=earth2.PRESSURE_BAND,
                                      initial=lambda t: (None, None))
    env = gym.make("BalloonGym/Reach-v0", wind=gen, wind_every=1, task_kwargs={"distance_km": 1000.0, "n_moves": 3})
    env.reset(seed=0)
    env.step(env.action_space.sample())
