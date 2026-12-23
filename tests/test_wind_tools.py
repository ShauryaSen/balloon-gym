"""Changing a wind's forecast error or its altitude detail, and reading winds at their edges."""

import jax.numpy as jnp
import numpy as np
import pytest

from balloongym import benchmark, launches, physics, records
from balloongym import wind as winds
from balloongym.sim.dynamics import State, distance_km
from balloongym.sim.wind import wind_at
from balloongym.tasks import make_task


@pytest.fixture(scope="module")
def wind():
    return winds.synthetic(seed=1, hours=72, step_hours=6, resolution_deg=10.0, lat=(-30.0, 30.0))


def error(w):
    return np.asarray(w.truth.uv - w.earlier.uv)


def same(a, b):
    return all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))


# --- a chosen forecast error -------------------------------------------------------------------------------------


def test_the_forecast_error_has_the_size_asked_and_the_truth_is_untouched(wind):
    out = winds.with_forecast_error(wind, 3.0, seed=2)
    assert same(out.truth, wind.truth)
    assert np.sqrt(np.mean(error(out) ** 2)) == pytest.approx(3.0, rel=0.25)


def test_a_larger_error_is_the_same_pattern_scaled(wind):
    small, large = (error(winds.with_forecast_error(wind, r, seed=2)) for r in (1.6, 6.4))
    np.testing.assert_allclose(large, 4 * small, atol=1e-4)
    assert not np.allclose(large, error(winds.with_forecast_error(wind, 6.4, seed=3)), atol=0.1)


def test_no_error_is_a_perfect_forecast(wind):
    np.testing.assert_array_equal(error(winds.with_forecast_error(wind, 0.0)), 0.0)


@pytest.mark.parametrize("rms", [-1.0, float("nan"), float("inf")])
def test_an_error_size_must_be_a_non_negative_number(wind, rms):
    with pytest.raises(ValueError, match="non-negative"):
        winds.with_forecast_error(wind, rms)


# --- fewer altitude levels ---------------------------------------------------------------------------------------


def test_fewer_levels_keep_the_ends_and_the_forecast_error(wind):
    out = winds.with_levels(wind, 3)
    truth, uv = np.asarray(wind.truth.uv), np.asarray(out.truth.uv)
    assert uv.shape == truth.shape
    np.testing.assert_allclose(uv[:, [0, -1]], truth[:, [0, -1]], atol=1e-5)
    assert not np.allclose(uv[:, 4], truth[:, 4], atol=0.05)
    np.testing.assert_allclose(error(out), error(wind), atol=1e-4)


def test_between_kept_levels_the_wind_is_linear(wind):
    uv = np.asarray(winds.with_levels(wind, 2).truth.uv)
    s = np.linspace(0, 1, uv.shape[1])[None, :, None, None, None]
    np.testing.assert_allclose(uv, (1 - s) * uv[:, :1] + s * uv[:, -1:], atol=1e-4)


def test_every_level_is_the_wind_itself(wind):
    assert winds.with_levels(wind, 18) is wind


def test_the_number_of_levels_is_checked(wind):
    for n in (0, 19):
        with pytest.raises(ValueError, match="between 1 and"):
            winds.with_levels(wind, n)
    other = winds.synthetic(hours=72, step_hours=6, resolution_deg=5.0, lat=(-30.0, 30.0)).truth
    with pytest.raises(ValueError, match="own grid"):
        winds.with_levels(winds.with_forecast(wind, other), 6)


# --- arrays ------------------------------------------------------------------------------------------------------


def region(lon, u=10.0):
    """A steady wind of u m/s east on a regional grid"""
    lon = np.asarray(lon, float)
    shape = (3, 4, 5, lon.size)
    return {"u": np.full(shape, u), "v": np.zeros(shape), "hours": [0.0, 24.0, 48.0], "altitude_km": np.linspace(15, 20, 4),
            "latitude": np.linspace(-20, 20, 5), "longitude": lon}


def test_arrays_in_the_wrong_order_are_refused():
    arrays = region(np.arange(10.0, 70.0, 10.0))
    arrays["u"] = np.moveaxis(arrays["u"], 0, -1)
    with pytest.raises(ValueError, match=r"ordered \(hours, altitude_km, latitude, longitude\), here \(hours 3, altitude_km 4"):
        winds.from_arrays(arrays)


def test_a_synthetic_wind_has_the_records_18_levels():
    assert winds.synthetic(hours=24, resolution_deg=20.0).truth.altitude_km.shape == (18,)


# --- the edges of a longitude axis -------------------------------------------------------------------------------


def test_a_region_ending_at_360_is_read_at_360():
    lon = np.arange(300.0, 361.0, 10.0)
    arrays = region(lon)
    arrays["u"] = np.broadcast_to(lon, arrays["u"].shape)
    field = winds.from_arrays(arrays).truth
    assert float(wind_at(field, 0.0, 360.0, 17.0, 0.0)[0]) == pytest.approx(360.0)
    assert float(wind_at(field, 0.0, 0.0, 17.0, 0.0)[0]) == pytest.approx(360.0)
    assert launches.place(0.0, 360.0, field, "launch") == (0.0, 360.0)


def test_a_cell_centred_global_grid_blends_across_the_seam():
    lon = np.arange(0.5, 360.0, 1.0)
    arrays = region(lon)
    arrays["u"] = np.broadcast_to(np.cos(np.radians(lon)), arrays["u"].shape)
    field = winds.from_arrays(arrays).truth
    for at in (0.0, 0.25, 359.75, 360.0):
        assert float(wind_at(field, 0.0, at, 17.0, 0.0)[0]) == pytest.approx(np.cos(np.radians(at)), abs=1e-3)


@pytest.mark.parametrize("lon, u, start, edge", [((300.0, 361.0), 60.0, 359.9, 360.0), ((0.0, 61.0), -60.0, 0.1, 0.0)])
def test_a_powered_balloon_is_held_at_a_regions_edge(lon, u, start, edge):
    truth = winds.from_arrays(region(np.arange(*lon, 10.0), u)).truth
    b = State(*(jnp.asarray(x) for x in (0.0, start, 17.0, 6.0)))
    b, _ = physics.act(truth, b, physics.start(b.altitude_km, b.lat, b.lon, b.hours, 181.0), jnp.asarray(1), 3.0, 181.0)
    assert float(distance_km(b.lat, b.lon, 0.0, edge)) < 1.0


# --- short records -----------------------------------------------------------------------------------------------


def test_a_record_without_a_day_of_history_warns():
    with pytest.warns(UserWarning, match="too short for 24 h of history"):
        assert records.start_window(48.0, np.arange(0.0, 61.0, 6.0)) == (0.0, 12.0)


def test_the_planner_flies_a_record_shorter_than_its_belief_window():
    short = winds.synthetic(hours=12, step_hours=6, resolution_deg=10.0, lat=(-30.0, 30.0))
    with pytest.warns(UserWarning, match="too short"):
        out = benchmark.evaluate(make_task("station_keeping", n_moves=30), short, "mpc", seeds=[0])
    assert 0.0 <= out["value"][0] <= 1.0


def test_a_missing_record_is_a_file_not_found(tmp_path, monkeypatch):
    monkeypatch.setenv("BALLOONGYM_RECORDS", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="make_record"):
        records.need("station_keeping", "2021-07")
