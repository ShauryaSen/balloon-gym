"""The weather contract (balloongym.wind, balloongym.launches): the forecast a controller reads never copies the truth
of a time after its decision at the default 24 h persistence and 12 h lookahead; leaky settings warn; records with
longitudes outside 0 to 360 are refused instead of read at the wrong place; defaults and loaded records unchanged.
Synthetic wind, plus the local ERA5 record when it is present."""

import os
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from balloongym import launches, records
from balloongym import wind as winds
from balloongym.sim.wind import is_global, wind_at

RECORD = os.path.join(os.path.dirname(__file__), "..", "..", "records", "era5_global_jul2021.npz")


@pytest.fixture(scope="module")
def wind():
    return winds.synthetic(0, hours=96.0)  # 3-hourly, 33 frames


def _arrays(field, lon_index=None, lon=None):
    uv = np.asarray(field.uv)[:, :, :, :-1]  # without the seam column
    if lon_index is not None:
        uv = uv[:, :, :, lon_index]
    return {"u": uv[..., 0], "v": uv[..., 1], "hours": np.asarray(field.hours), "altitude_km": np.asarray(field.altitude_km),
            "latitude": np.asarray(field.lat), "longitude": np.asarray(field.lon)[:-1] if lon is None else lon}


# --- defaults unchanged -----------------------------------------------------------------------------------------

def test_default_persistence_is_unchanged_and_causal_at_the_default_lookahead(wind):
    t = wind.truth
    np.testing.assert_array_equal(np.asarray(wind.earlier.uv[8:]), np.asarray(t.uv[:-8]))  # 24 h = 8 frames
    np.testing.assert_array_equal(np.asarray(wind.earlier.uv[:8]), np.repeat(np.asarray(t.uv[:1]), 8, axis=0))
    assert winds.LOOKAHEAD_HOURS == records.MARGIN_HOURS == 12.0
    assert winds.future_truth_hours(wind) == 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        winds.with_forecast(wind, 24.0)
        winds.with_forecast(wind, 12.0)  # exactly the lookahead: the newest truth it shows is the decision's own time
        winds.with_forecast(wind, "truth")  # asked for by name: a diagnostic, no warning


def test_persistence_beyond_the_lookahead_reveals_future_truth(wind):
    """The hazard the margin guards: persistence at 24 h read 36 h ahead shows the truth 12 h after the decision"""
    assert winds.future_truth_hours(wind, 36.0) == 12.0
    decision, ahead = 48.0, 36.0
    seen = wind_at(wind.earlier, 0.0, 100.0, 17.0, decision + ahead)
    np.testing.assert_allclose(np.asarray(seen), np.asarray(wind_at(wind.truth, 0.0, 100.0, 17.0, decision + 12.0)), atol=1e-6)


# --- leaky forecasts warn, the silent oracle is refused -----------------------------------------------------------

@pytest.mark.parametrize("lag, expect", [(0.0, 12.0), (6.0, 6.0), (9.0, 3.0)])
def test_short_persistence_lags_warn_with_the_hours_of_future_truth(wind, lag, expect):
    with pytest.warns(winds.ForecastLeakWarning, match=f"up to {expect:g} h"):
        out = winds.with_forecast(wind, lag)
    assert winds.future_truth_hours(out) == expect
    # what the warning means: the forecast 12 h ahead is the truth after the decision
    a = wind_at(out.earlier, 5.0, 40.0, 16.0, 48.0 + 12.0)
    np.testing.assert_allclose(np.asarray(a), np.asarray(wind_at(out.truth, 5.0, 40.0, 16.0, 48.0 + 12.0 - lag)), atol=1e-6)


def test_a_lag_that_rounds_to_no_frames_is_refused_not_the_truth(wind):
    for lag in (1.0, 1.4):  # used to round to 0 frames of 3 h: silently the truth
        with pytest.raises(ValueError, match="rounds to no"):
            winds.with_forecast(wind, lag)
    with pytest.warns(UserWarning, match="not a whole number"):
        out = winds.persistence(wind.truth, 4.0)  # rounds to 3 h, as before
    np.testing.assert_array_equal(np.asarray(out.uv[1:]), np.asarray(wind.truth.uv[:-1]))


def test_a_lag_longer_than_the_record_keeps_the_shape(wind):
    t = wind.truth
    for lag in (96.0, 99.0, 300.0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = winds.persistence(t, lag)
        assert out.uv.shape == t.uv.shape
        np.testing.assert_array_equal(np.asarray(out.uv), np.repeat(np.asarray(t.uv[:1]), t.uv.shape[0], axis=0))


def test_uneven_frames_warn(wind):
    h = np.asarray(wind.truth.hours).copy()
    h[10:] = h[10:] * 2 - h[10]  # 3 h frames, then 6 h
    with pytest.warns(UserWarning, match="not evenly spaced"):
        winds.persistence(wind.truth._replace(hours=jnp.asarray(h, jnp.float32)))


def test_a_supplied_forecast_that_is_the_truth_warns(wind):
    with pytest.warns(winds.ForecastLeakWarning):
        winds.with_forecast(wind, wind.truth)
    with pytest.warns(winds.ForecastLeakWarning):
        winds.with_forecast(wind, _arrays(wind.truth))
    with warnings.catch_warnings():  # truth plus an error is a forecast, and is not flagged
        warnings.simplefilter("error")
        noisy = _arrays(wind.truth)
        noisy["u"] = noisy["u"] + 1.0
        winds.with_forecast(wind, noisy)


# --- longitudes: global seam, regional limits, conventions ---------------------------------------------------------

def test_a_global_record_in_minus_180_to_180_is_refused(wind):
    lon = np.arange(-180.0, 180.0, 2.5)
    idx = np.rint((lon % 360.0) / 2.5).astype(int)
    with pytest.raises(ValueError, match="not in 0 to 360"):
        winds.from_arrays(_arrays(wind.truth, idx, lon))
    with pytest.raises(ValueError, match="not in 0 to 360"):
        winds.with_forecast(wind, _arrays(wind.truth, idx, lon))


def test_a_regional_record_with_negative_longitudes_is_refused(wind):
    lon = np.arange(-20.0, 20.1, 2.5)
    idx = np.rint((lon % 360.0) / 2.5).astype(int)
    with pytest.raises(ValueError, match="not in 0 to 360"):
        winds.from_arrays(_arrays(wind.truth, idx, lon))


def test_global_seam_reads_across_zero(wind):
    t = wind.truth
    assert is_global(np.asarray(t.lon)) and float(t.lon[-1]) == 360.0
    for lon in (0.0, 359.999, -0.001, 360.0, 720.0):
        np.testing.assert_allclose(np.asarray(wind_at(t, 5.0, lon, 17.0, 30.0)), np.asarray(wind_at(t, 5.0, 0.0, 17.0, 30.0)), atol=2e-3)
    assert launches.place(5.0, -0.1, t, "x")[1] == pytest.approx(359.9)
    assert launches.region(5.0, 359.9, 500.0, t) == launches.region(5.0, -0.1, 500.0, t)


def test_regional_limits_are_enforced_on_both_sides(wind):
    t = wind.truth
    keep = np.flatnonzero((np.asarray(t.lon) >= 100) & (np.asarray(t.lon) <= 200))
    regional = t._replace(lon=t.lon[keep], uv=t.uv[:, :, :, keep])
    assert not is_global(np.asarray(regional.lon))
    assert launches.place(5.0, 150.0, regional, "x") == (5.0, 150.0)
    assert launches.place(5.0, -170.0, regional, "x") == (5.0, 190.0)  # read modulo 360
    for lon in (99.0, 201.0, -100.0):  # -100 is 260
        with pytest.raises(ValueError, match="regional"):
            launches.place(5.0, lon, regional, "x")
    with pytest.raises(ValueError, match="regional"):
        launches.region(5.0, 105.0, 1000.0, regional)
    with pytest.raises(ValueError, match="longitudes"):  # a regional forecast must cover a regional truth
        winds.check_forecast(regional, t._replace(lon=t.lon[keep[5:]], uv=t.uv[:, :, :, keep[5:]]))


def test_start_keeps_the_forecast_history_and_lookahead(wind):
    hours = np.asarray(wind.truth.hours)
    assert launches.check_start(24.0, 48.0, hours) == 24.0
    with pytest.raises(ValueError, match="forecast needs"):
        launches.check_start(21.0, 48.0, hours)
    with pytest.raises(ValueError, match="too little record"):
        launches.check_start(96.0 - 48.0 - 12.0 + 3.0, 48.0, hours)


# --- the project's record --------------------------------------------------------------------------------------

@pytest.mark.skipif(not os.path.exists(RECORD), reason="local ERA5 record not present")
def test_the_era5_records_forecast_is_the_truth_24_h_earlier_and_never_later():
    w = winds.load(RECORD)
    t, f = np.asarray(w.truth.uv), np.asarray(w.earlier.uv)
    step = float(w.truth.hours[1] - w.truth.hours[0])
    k = int(round(records.HISTORY_HOURS / step))
    np.testing.assert_array_equal(f[k:], t[:-k])  # the stored forecast is exactly the truth one day earlier
    assert winds.future_truth_hours(w) == 0.0
    assert winds.future_truth_hours(w, 36.0) == 12.0  # a lookahead past the lag would see the future
    later = {winds._frame_hashes(t[i:i + 1])[0]: i for i in range(t.shape[0])}
    assert all(later.get(h) is None or later[h] <= max(j - k, 0) for j, h in enumerate(winds._frame_hashes(f)))
