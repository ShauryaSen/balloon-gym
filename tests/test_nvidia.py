"""The NVIDIA side: HEALPix onto the grid, and cBottle-video's NetCDF output as wind."""

import gymnasium as gym
import numpy as np
import pytest

import balloongym  # noqa: F401
from balloongym import cbottle, earth2, healpix

xr = pytest.importorskip("xarray")


def test_pixel_centres_are_healpix_ring():
    """healpy's pix2ang_ring for nside 1 and 2"""
    lat, lon = healpix.centres(1)
    assert np.allclose(lat, [41.81] * 4 + [0.0] * 4 + [-41.81] * 4, atol=0.01)
    assert np.allclose(lon, [45, 135, 225, 315, 0, 90, 180, 270, 45, 135, 225, 315])
    lat, lon = healpix.centres(2)
    assert np.allclose(lat[[0, 4, 12]], [66.44, 41.81, 19.47], atol=0.01) and np.allclose(lon[[0, 4, 12, 13]], [45, 22.5, 0, 45])
    for n in (4, 64):
        lat, _ = healpix.centres(n)
        assert lat.size == 12 * n * n and np.unique(np.round(lat, 6)).size == 4 * n - 1


def test_a_smooth_field_regrids_to_its_values():
    lat, lon = healpix.centres(32)
    f = lambda la, lo: 10 * np.sin(np.radians(la)) + 5 * np.cos(np.radians(lo))
    glat, glon = np.arange(-80, 80.1, 4.0), np.arange(0, 360, 4.0)
    g = healpix.to_grid(np.stack([f(lat, lon), 2 * f(lat, lon)]), 32, glat, glon)
    assert np.abs(g[0] - f(glat[:, None], glon[None])).max() < 0.6 and np.allclose(g[1], 2 * g[0])


def _video(path, nside=8, frames=10, shuffle=False):
    """A file shaped as cBottle's NetCDFWriter writes it: one variable per channel on (time, pix), RING order"""
    lat, lon = healpix.centres(nside)
    t = np.arange(frames) * 6.0
    data = {}
    for p in (1000, 200, 50, 10):
        data[f"U{p}"] = (("time", "pix"), np.stack([np.cos(np.radians(lat)) * p / 10 + h for h in t]).astype(np.float32))
        data[f"V{p}"] = (("time", "pix"), np.stack([np.sin(np.radians(lon)) + 0 * h for h in t]).astype(np.float32))
    data["frame_source_flag"] = (("time",), np.array([0] + [1] * (frames - 1), np.int8))
    times = np.datetime64("2022-07-01T00") + (t * 3600).astype("timedelta64[s]")
    ds = xr.Dataset(data, coords={"time": times})
    if shuffle:
        ds = ds.isel(time=np.r_[np.arange(frames), [frames - 1]][::-1])  # out of order, last frame twice
    ds.to_netcdf(path)  # scipy's NetCDF3 here; cBottle writes NetCDF4 (pip install netCDF4 to read it)


def test_a_cbottle_file_reads_as_a_record(tmp_path):
    _video(tmp_path / "0.nc", shuffle=True)
    a = cbottle.read(str(tmp_path / "0.nc"), every_deg=10.0, lat=(-60, 60))
    assert a["u"].shape == (10, 2, 13, 36) and np.allclose(a["hours"], np.arange(10) * 6.0)
    assert np.allclose(a["altitude_km"], [earth2.altitude_km(50), earth2.altitude_km(200)])
    i = int(np.flatnonzero(a["latitude"] == 0.0)[0])
    assert a["u"][3, 0, i].mean() == pytest.approx(5.0 + 18.0, abs=0.3)  # 50 hPa at the equator, hour 18
    assert cbottle.read(str(tmp_path / "0.nc"), generated_only=True)["u"].shape[0] == 9  # the ERA5 start frame dropped


def test_cbottle_video_files_fly_as_a_pool(tmp_path):
    for k in range(3):
        _video(tmp_path / f"{k}.nc", frames=40)
    source = cbottle.pool(str(tmp_path / "*.nc"), every_deg=10.0, lat=(-60, 60))
    env = gym.make("BalloonGym/StationKeeping-v0", wind=source, wind_every=1, task_kwargs={"n_moves": 5})
    for i in range(3):
        env.reset(seed=i)
        env.step(env.action_space.sample())
