"""Explicit launches (balloongym.launches): defaults unchanged, explicit settings flown and scored as given, longitude
wrap, and every validation error. Synthetic wind throughout, so these run without records."""

import dataclasses
import datetime as dt

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from balloongym import launches, records
from balloongym import mission_scores as scores
from balloongym import missions as M
from balloongym import wind as winds
from balloongym.env import draw_mission_for, launch_config, missions_for
from balloongym.sim.cells import keys
from balloongym.sim.dynamics import State
from balloongym.sim.fleet import draw_mission
from balloongym.sim.qrdqn import missions as station_missions
from balloongym.sim.wind import is_global
from balloongym.tasks import make_task


@pytest.fixture(scope="module")
def wind():
    return winds.synthetic(0)


@pytest.fixture(scope="module")
def regional(wind):
    """The synthetic field cut to longitudes 100 to 200"""
    lon = np.asarray(wind.truth.lon)
    keep = np.flatnonzero((lon >= 100) & (lon <= 200))
    cut = lambda f: f._replace(lon=f.lon[keep], uv=f.uv[:, :, :, keep])
    return winds.Wind(cut(wind.truth), cut(wind.earlier))


def _old_draw(seed: int, cfg: M.FleetConfig, wind) -> M.Launch:
    """missions.draw before explicit launches, verbatim: the reference the default draw must still match"""
    field = wind.truth
    hours, lat, lon = (np.asarray(a, float) for a in (field.hours, field.lat, field.lon))
    reach = np.degrees(cfg.region_radius_km / scores.EARTH_RADIUS_KM)
    rng = np.random.default_rng([int(seed), 0x4D15])
    lat0 = float(rng.uniform(cfg.lat_min, cfg.lat_max))
    if is_global(lon):
        lon0 = float(rng.uniform(0.0, 360.0))
    else:
        margin = reach / np.cos(np.radians(abs(lat0) + reach))
        lon0 = float(rng.uniform(lon[0] + margin, lon[-1] - margin))
    n = cfg.n_balloons
    bearing = rng.uniform(0, 2 * np.pi) + 2 * np.pi * np.arange(n) / n
    blat, blon = scores.offset(lat0, lon0, cfg.spread_km * np.sin(bearing), cfg.spread_km * np.cos(bearing))
    alt = rng.uniform(float(field.altitude_km[0]), float(field.altitude_km[-1]), n)
    t0 = records.start_hours(seed, cfg.episode_hours, hours)
    start = State(*(jnp.asarray(a, jnp.float32) for a in (blat, blon, alt, np.full(n, t0))))
    r = cfg.region_radius_km * np.sqrt(rng.uniform(size=cfg.n_sites))
    a = rng.uniform(0, 2 * np.pi, cfg.n_sites)
    site_lat, site_lon = scores.offset(lat0, lon0, r * np.sin(a), r * np.cos(a))
    windows = scores.draw_windows(rng, cfg.n_sites, cfg.episode_hours, cfg.period_hours, cfg.open_hours)
    return M.Launch(lat0, lon0, start, site_lat, site_lon, windows)


def _same(a, b) -> None:
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


# --- defaults ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("cfg", [M.FleetConfig(), M.FleetConfig(n_balloons=2, n_sites=3, spread_km=100.0),
                                 M.FleetConfig(episode_hours=24.0, period_hours=6.0, open_hours=2.0)])
def test_default_fleet_draw_unchanged(wind, regional, cfg):
    for seed in range(6):
        _same(M.draw(seed, cfg, wind), _old_draw(seed, cfg, wind))
    for seed in range(3):
        _same(M.draw(seed, cfg, regional), _old_draw(seed, cfg, regional))


def test_default_station_launches_unchanged(wind):
    for starts in ("spread", "zero"):
        task = make_task("station_keeping", starts=starts)
        old = [station_missions(task.task if starts == "zero" else
                                dataclasses.replace(task.task, start_hours=records.start_hours(s, task.episode_hours, np.asarray(wind.truth.hours))),
                                wind.truth, [s]) for s in range(5)]
        _same(missions_for(task, wind, range(5)), jax.tree.map(lambda *xs: jnp.concatenate(xs), *old))
        fleet = make_task("station_keeping", n_balloons=3, starts=starts)
        for s in range(3):
            _same(draw_mission_for(fleet, wind.truth, s), draw_mission(launch_config(fleet, wind.truth, s), keys(s)[0], wind.truth)[0])


def test_unset_parts_keep_the_seeds_draw(wind):
    """Fixing one part leaves every other drawn part as the default draw has it"""
    base = M.draw(3, M.FleetConfig(), wind)
    moved = M.draw(3, M.FleetConfig(centre=(2.0, 40.0)), wind)
    np.testing.assert_array_equal(moved.windows, base.windows)
    np.testing.assert_array_equal(np.asarray(moved.start.altitude_km), np.asarray(base.start.altitude_km))
    timed = M.draw(3, M.FleetConfig(launch_hours=60.0), wind)
    np.testing.assert_array_equal(timed.site_lat, base.site_lat)
    np.testing.assert_array_equal(np.asarray(timed.start.lat), np.asarray(base.start.lat))


# --- fleet: explicit settings ----------------------------------------------------------------------------------


def test_explicit_launch_reproduced(wind):
    launch = ((1.0, 30.0, 16.0), (-2.5, 31.0, 18.5), (0.0, 29.0, 15.2))
    cfg = M.FleetConfig(n_balloons=3, centre=(0.5, 30.5), formation="explicit", launch=launch, launch_hours=50.0)
    a = M.draw(0, cfg, wind)
    assert (a.lat0, a.lon0) == (0.5, 30.5)
    got = np.stack([np.asarray(a.start.lat), np.asarray(a.start.lon), np.asarray(a.start.altitude_km)], 1)
    np.testing.assert_allclose(got, np.array(launch), atol=1e-5)
    np.testing.assert_allclose(np.asarray(a.start.hours), 50.0)
    _same(a, M.draw(7, cfg, wind)._replace(site_lat=a.site_lat, site_lon=a.site_lon, windows=a.windows))  # only sites, windows drawn


def test_launch_in_utc(wind):
    cfg = M.FleetConfig(launch_utc="2022-07-03T06:00", record_utc="2022-07-01T00:00Z")
    np.testing.assert_allclose(np.asarray(M.draw(0, cfg, wind).start.hours), 54.0)
    assert launches.hour_zero("2022-07") == dt.datetime(2022, 6, 30, tzinfo=dt.timezone.utc)
    assert launches.hour_zero("not-a-record.npz") is None


def test_hour_zero_from_record_file(tmp_path, wind):
    path = tmp_path / "record.npz"
    winds.save(str(path), wind, start_time=np.array("2021-07-16T00:00:00"))
    assert launches.hour_zero(str(path)) == dt.datetime(2021, 7, 16, tzinfo=dt.timezone.utc)


def test_colocated_and_launch_centre(wind):
    cfg = M.FleetConfig(formation="colocated", centre=(0.0, 90.0), launch_centre=(3.0, 93.0))
    a = M.draw(1, cfg, wind)
    np.testing.assert_allclose(np.asarray(a.start.lat), 3.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(a.start.lon), 93.0, atol=1e-5)
    assert (a.lat0, a.lon0) == (0.0, 90.0)  # the region stays where it was put
    centre = M.draw(1, M.FleetConfig(formation="colocated", centre=(0.0, 90.0)), wind)
    np.testing.assert_allclose(np.asarray(centre.start.lat), 0.0, atol=1e-6)
    ring = M.draw(1, M.FleetConfig(centre=(0.0, 90.0), launch_centre=(3.0, 93.0)), wind)
    d = scores.EARTH_RADIUS_KM * np.arccos(np.clip(scores.closeness(np.asarray(ring.start.lat, float), np.asarray(ring.start.lon, float), [3.0], [93.0])[:, 0], -1, 1))
    np.testing.assert_allclose(d, 250.0, rtol=2e-3)


def test_explicit_sites_and_windows_are_scored(wind):
    """A site under the colocated fleet in an opening first hour is seen; one 400 km away in that hour is not; a
    window at the end of the episode, under the drifting fleet, is per site"""
    base = dict(n_balloons=2, n_sites=2, centre=(0.0, 60.0), formation="colocated", episode_hours=12.0, period_hours=12.0, open_hours=6.0)
    far = scores.offset(0.0, 60.0, 400.0, 0.0)
    cfg = M.FleetConfig(**base, sites=((0.0, 60.0), (float(far[0]), float(far[1]))), windows=((0.0, 1.0), (6.0, 7.0)))
    mission = M.Mission("targets", cfg).check()
    drawn, flights = M.flights(mission, wind, "drift", [0])
    np.testing.assert_array_equal(drawn[0].windows, [[[0.0, 1.0], [6.0, 7.0]]] * 2)
    s = M.score("targets", cfg, drawn[0], flights[0])
    hits = scores.slot_hits(flights[0]["lat"], flights[0]["lon"], flights[0]["hours"], drawn[0].site_lat, drawn[0].site_lon,
                            drawn[0].windows, cfg.target_footprint_km)
    assert hits[0, 0] and not hits[1, 0]
    assert s["visit_fraction"] == hits.mean() and s["visits"] == hits.sum()

    per_site = M.FleetConfig(**base, sites=((0.0, 60.0), (float(far[0]), float(far[1]))), windows=(((0.0, 1.0),), ((11.0, 12.0),)))
    a = M.draw(0, per_site, wind)
    np.testing.assert_array_equal(a.windows, [[[0.0, 1.0]], [[11.0, 12.0]]])

    # the JAX environment scores the same slots (a policy function goes through make_env)
    env_mission = M.Mission("targets", cfg).check()
    _, env_flights = M.flights(env_mission, wind, lambda obs: jnp.zeros(obs.shape[0]), [0])
    env_hits = scores.slot_hits(env_flights[0]["lat"], env_flights[0]["lon"], env_flights[0]["hours"], drawn[0].site_lat,
                                drawn[0].site_lon, drawn[0].windows, cfg.target_footprint_km)
    assert env_hits[0, 0] and not env_hits[1, 0]


def test_lists_become_hashable_tuples():
    cfg = M.FleetConfig(n_sites=1, sites=[[1, 2]], windows=[[0, 6]], centre=[0, 10])
    assert cfg.sites == ((1.0, 2.0),) and cfg.windows == ((0.0, 6.0),) and cfg.centre == (0.0, 10.0)
    hash(M.Mission("targets", cfg))
    t = make_task("station_keeping", station=[1, 2], launch=[1, 2, 16])
    assert t.launch == ((1.0, 2.0, 16.0),)
    hash(t)


# --- longitude wrap -------------------------------------------------------------------------------------------


def test_longitude_wraps_on_a_global_record(wind):
    cfg = M.FleetConfig(n_balloons=2, n_sites=2, centre=(0.0, -0.1), formation="explicit", launch=((0.0, 359.9, 17.0), (0.0, 0.1, 17.0)),
                        sites=((0.0, 360.05), (0.0, -0.05)), windows=((0.0, 0.5),), episode_hours=12.0, period_hours=12.0, open_hours=6.0)
    a = M.draw(0, cfg, wind)
    assert a.lon0 == pytest.approx(359.9)
    np.testing.assert_allclose(np.asarray(a.start.lon), [359.9, 0.1], atol=1e-4)
    np.testing.assert_allclose(a.site_lon, [0.05, 359.95], atol=1e-9)
    cells = scores.region_cells(a.lat0, a.lon0, cfg.region_radius_km, cfg.cell_km)
    assert (cells[1] < 10).any() and (cells[1] > 350).any()  # the region straddles the seam
    _, flight = M.flights(M.Mission("targets", cfg).check(), wind, "drift", [0])
    assert M.score("targets", cfg, a, flight[0])["visit_fraction"] == 1.0  # both sites seen across the seam


def test_longitude_wraps_on_a_regional_record(regional):
    a = M.draw(0, M.FleetConfig(centre=(0.0, 150.0 - 360.0)), regional)
    assert a.lon0 == pytest.approx(150.0)
    with pytest.raises(ValueError, match="regional record's longitudes"):
        M.draw(0, M.FleetConfig(centre=(0.0, 102.0)), regional)  # the 500 km region leaves the record
    with pytest.raises(ValueError, match="outside the regional record"):
        M.draw(0, M.FleetConfig(formation="colocated", launch_centre=(0.0, 359.9)), regional)


# --- validation -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("settings, match", [
    (dict(formation="line"), "formation is one of"),
    (dict(launch=((0, 0, 17),) * 4), "only with formation='explicit'"),
    (dict(formation="explicit"), "launch gives 0 balloons for n_balloons=4"),
    (dict(formation="explicit", launch=((0, 0, 17),) * 3), "launch gives 3 balloons"),
    (dict(formation="explicit", launch=((0, 0),) * 4), r"\(lat, lon, altitude_km\)"),
    (dict(formation="explicit", launch=((0, 0, 17),) * 4, launch_centre=(0, 0)), "launch_centre places a ring"),
    (dict(centre=(0, 1, 2)), r"centre is \(lat, lon\)"),
    (dict(centre=(95, 0)), "not a place on Earth"),
    (dict(launch_hours=40.0, launch_utc="2022-07-02T00:00", record_utc="2022-07-01T00:00"), "not both"),
    (dict(launch_utc="2022-07-02T00:00"), "needs record_utc"),
    (dict(record_utc="2022-07-01T00:00"), "read only with launch_utc"),
    (dict(launch_utc="tomorrow", record_utc="2022-07-01T00:00"), "not an ISO 8601 time"),
    (dict(sites=((0, 0),) * 3), "sites gives 3 sites for n_sites=8"),
    (dict(n_sites=2, windows=(((0, 6),),) * 3), "3 sites' windows for n_sites=2"),
    (dict(n_sites=2, windows=(((0, 6),), ((0, 6), (12, 18)))), "same number of windows"),
    (dict(windows=((6, 2),)), "0 <= open < close <= episode_hours"),
    (dict(windows=((40, 50),)), "0 <= open < close <= episode_hours"),
    (dict(windows=(0, 6)), r"\(\(open, close\), ...\)"),
])
def test_static_checks(settings, match):
    with pytest.raises(ValueError, match=match):
        M.FleetConfig(**settings).check()


@pytest.mark.parametrize("settings, match", [
    (dict(centre=(58.0, 0.0)), "leaves the record's latitudes"),
    (dict(launch_centre=(70.0, 0.0), formation="colocated"), "latitude 70 is outside the record"),
    (dict(n_balloons=1, formation="explicit", launch=((0.0, 10.0, 25.0),)), "outside the record's band"),
    (dict(n_sites=1, sites=((-65.0, 10.0),)), r"sites\[0\] latitude -65 is outside"),
    (dict(launch_hours=10.0), "the forecast needs 24 h"),
    (dict(launch_hours=200.0), "too little record after it"),
    (dict(launch_utc="2022-07-01T06:00", record_utc="2022-07-01T00:00"), "launch_utc 6 h"),
])
def test_record_checks(wind, settings, match):
    with pytest.raises(ValueError, match=match):
        M.draw(0, M.FleetConfig(**settings), wind)


# --- station keeping -----------------------------------------------------------------------------------------


def test_station_explicit_launch(wind):
    task = make_task("station_keeping", station=(2.0, 120.0), launch=(1.0, 121.0, 16.5), launch_hours=36.0)
    m = missions_for(task, wind, [0, 1])
    np.testing.assert_allclose(np.asarray(m.station_lat), 2.0)
    np.testing.assert_allclose(np.asarray(m.station_lon), 120.0)
    np.testing.assert_allclose(np.stack([np.asarray(f) for f in m.start], 1), [[1.0, 121.0, 16.5, 36.0]] * 2, atol=1e-5)
    zero = make_task("station_keeping", starts="zero", launch_hours=30.0)  # an explicit start overrides starts
    np.testing.assert_allclose(np.asarray(missions_for(zero, wind, [0]).start.hours), 30.0)


def test_station_alone_puts_the_launch_on_it(wind):
    one = missions_for(make_task("station_keeping", station=(-3.0, 359.9)), wind, [4])
    np.testing.assert_allclose([float(one.start.lat[0]), float(one.start.lon[0])], [-3.0, 359.9], atol=1e-4)
    default = missions_for(make_task("station_keeping"), wind, [4])
    assert float(one.start.altitude_km[0]) == float(default.start.altitude_km[0])
    assert float(one.start.hours[0]) == float(default.start.hours[0])
    fleet = draw_mission_for(make_task("station_keeping", n_balloons=3, station=(1.0, 0.05)), wind.truth, 0)
    d = scores.EARTH_RADIUS_KM * np.arccos(np.clip(scores.closeness(np.asarray(fleet.starts.lat, float), np.asarray(fleet.starts.lon, float), [1.0], [0.05])[:, 0], -1, 1))
    np.testing.assert_allclose(d, [0.0, 150.0, 150.0], atol=0.5)  # balloon 0 on the station, the ring about it


def test_station_launch_alone_puts_the_station_on_balloon_0(wind):
    m = draw_mission_for(make_task("station_keeping", n_balloons=2, launch=((1.0, 10.0, 17.0), (2.0, 11.0, 18.0))), wind.truth, 0)
    np.testing.assert_allclose([float(m.targets_lat[0]), float(m.targets_lon[0])], [1.0, 10.0], atol=1e-5)


def test_station_utc_start(wind):
    task = make_task("station_keeping", launch_utc="2021-07-03T12:00", record_utc="2021-07-01T00:00")
    np.testing.assert_allclose(np.asarray(missions_for(task, wind, [0]).start.hours), 60.0)


def test_station_explicit_launch_is_flown(wind):
    from balloongym.benchmark import evaluate

    task = make_task("station_keeping", step_minutes=30.0, station=(0.0, 100.0), launch_hours=48.0)
    out = evaluate(task, wind, "drift", seeds=[0])
    assert out["start_hours"][0] == 48.0 and 0.0 <= out["score"][0] <= 1.0


@pytest.mark.parametrize("settings, match", [
    (dict(station=(0.0, 1.0, 2.0)), r"station is \(lat, lon\)"),
    (dict(launch=((0, 0, 17), (1, 1, 17))), "launch gives 2 balloons for n_balloons=1"),
    (dict(launch=(0, 0)), r"\(lat, lon, altitude_km\)"),
    (dict(launch_hours=30.0, launch_utc="2021-07-02T00:00", record_utc="2021-07-01T00:00"), "not both"),
    (dict(launch_utc="2021-07-02T00:00"), "needs record_utc"),
])
def test_station_static_checks(settings, match):
    with pytest.raises(ValueError, match=match):
        make_task("station_keeping", **settings)


def test_station_settings_are_station_keepings():
    with pytest.raises(ValueError, match="station keeping's"):
        make_task("reach", station=(0.0, 0.0))


@pytest.mark.parametrize("settings, match", [
    (dict(station=(70.0, 0.0)), "station latitude 70 is outside"),
    (dict(launch=(0.0, 0.0, 30.0)), "outside the record's band"),
    (dict(launch_hours=5.0), "the forecast needs 24 h"),
    (dict(launch_hours=190.0), "too little record after it"),
])
def test_station_record_checks(wind, settings, match):
    with pytest.raises(ValueError, match=match):
        missions_for(make_task("station_keeping", **settings), wind, [0])


def test_station_regional_wrap(regional):
    m = missions_for(make_task("station_keeping", station=(0.0, -200.0)), regional, [0])
    assert float(m.station_lon[0]) == pytest.approx(160.0)
    with pytest.raises(ValueError, match="outside the regional record"):
        missions_for(make_task("station_keeping", station=(0.0, 20.0)), regional, [0])
