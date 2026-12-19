"""targetdistance1 (scripts/target_distance.py): patch launches, the boxed environment against fleet3's, the edge rule,
training on patches, and the per-site rows."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from balloongym import mission_scores as scores
from balloongym import wind as winds
from balloongym.sim import rl
from balloongym.sim.wind import WindField
from scripts import mission_pilot as pilot
from scripts import target_distance as td
from scripts import transfer_fleet_train as ft
from scripts import transfer_local as local


@pytest.fixture(scope="module")
def m():
    return td.mission()


@pytest.fixture(scope="module")
def globe():
    return winds.synthetic(seed=3, hours=120, step_hours=6, levels=18, resolution_deg=10.0, lat=(-30.0, 30.0))


def field(u, v, lat_half, lon_half, noise=0.0, seed=0):
    """A regional field on the patch hours and levels, centred on (0, 180), uniform wind plus noise"""
    lat = np.arange(-lat_half, lat_half + 1e-9, 0.5)
    lon = local.CENTRE_LON + np.arange(-lon_half, lon_half + 1e-9, 0.5)
    shape = (len(local.HOURS), len(local.ALTITUDE_KM), len(lat), len(lon))
    rng = np.random.default_rng(seed)
    uv = np.stack([u + noise * rng.standard_normal(shape), v + noise * rng.standard_normal(shape)], -1).astype(np.float32)
    axes = [jnp.asarray(a, jnp.float32) for a in (local.HOURS, local.ALTITUDE_KM, lat, lon)]
    return WindField(*axes, jnp.asarray(uv))


def test_patch_draw_is_pilot_draw_moved_to_the_centre(m, globe):
    for seed in (0, 7, 100_003):
        ref = pilot.draw(seed, m.cfg, globe)
        got = td.patch_draw(seed, m.cfg, np.asarray(globe.truth.altitude_km))
        np.testing.assert_array_equal(np.asarray(got.start.altitude_km), np.asarray(ref.start.altitude_km))
        np.testing.assert_array_equal(got.windows, ref.windows)
        assert (got.lat0, got.lon0) == (0.0, local.CENTRE_LON) and float(np.max(np.abs(got.start.hours))) == 0.0
        ring = td.km(scores.closeness(np.asarray(got.start.lat, float), np.asarray(got.start.lon, float), [0.0], [180.0]))
        np.testing.assert_allclose(ring, m.cfg.spread_km, rtol=2e-3)
        centre = td.km(scores.closeness([0.0], [180.0], got.site_lat, got.site_lon))[0]
        ref_centre = td.km(scores.closeness([ref.lat0], [ref.lon0], ref.site_lat, ref.site_lon))[0]
        np.testing.assert_allclose(centre, ref_centre, atol=3.0)  # the same draws; only the sinusoidal offset's latitude differs
        assert centre.max() <= m.cfg.region_radius_km + 1e-6
    assert td.patch_seeds(324).max() < td.VALIDATION_SEED_OFFSET
    pool = td.patch_pool(m, 2, per_patch=3)  # the fast pool equals patch_draw launch by launch
    seeds = td.patch_seeds(2)[:, :3].ravel()
    ref = td.stack_launches([td.patch_draw(int(x), m.cfg, local.ALTITUDE_KM) for x in seeds])
    for got, want in zip(jax.tree.leaves(pool), jax.tree.leaves(ref)):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def run_both(m, truth, forecast, launch, params, key):
    env = ft.make_env(m)
    reset, advance, metrics = td.make_patch_env(m)
    obs_a, sa = env.reset(truth, forecast, launch)
    obs_b, sb = reset(truth, forecast, launch)
    out = []
    for k in jax.random.split(key, m.n_decisions):
        mean = rl.policy(params, obs_a)[0]
        u = mean + 0.5 * jax.random.normal(k, mean.shape)
        rate = ft.rate(m, u, sa.balloons.altitude_km, truth.altitude_km)
        obs_a, sa, ra, (la, lo) = env.advance(truth, forecast, launch, sa, rate)
        obs_b, sb, rb, (lb, ob, on) = advance(truth, forecast, launch, sb, rate)
        out.append((obs_a, obs_b, ra, rb, la, lb, lo, ob, on))
    return out, env.metrics(launch, sa), metrics(launch, sb), sb


def test_boxed_env_equals_fleet3_env_when_no_edge_is_reached(m):
    truth = field(2.0, -1.0, 15.0, 15.0, noise=0.5, seed=1)
    forecast = truth._replace(uv=truth.uv + 1.0)
    params = rl.init_params(jax.random.key(1), ft.make_env(m).obs_size(18), ft.FLEET_RL)
    params["pi"][-1]["w"] = params["pi"][-1]["w"] * 300.0
    for seed in (100_000, 100_001):
        launch = td.stack_launches([td.patch_draw(seed, m.cfg, local.ALTITUDE_KM)])
        launch = ft.take(launch, 0)
        out, ma, mb, sb = run_both(m, truth, forecast, launch, params, jax.random.key(seed))
        for obs_a, obs_b, ra, rb, la, lb, lo, ob, on in out:
            np.testing.assert_array_equal(np.asarray(obs_a), np.asarray(obs_b))
            assert float(ra) == float(rb)
            np.testing.assert_array_equal(np.asarray(la), np.asarray(lb))
            np.testing.assert_array_equal(np.asarray(lo), np.asarray(ob))
            assert bool(on.all())
        assert float(ma["visit_fraction"]) == float(mb["visit_fraction"]) and int(mb["retired"]) == 0


def test_balloons_retire_at_the_edge_and_never_leave_the_box(m):
    truth = field(30.0, 5.0, 4.5, 4.5)  # 1,000 km box, strong east wind: everyone leaves within a day
    forecast = truth
    reset, advance, metrics = td.make_patch_env(m)
    launch = ft.take(td.stack_launches([td.patch_draw(100_002, m.cfg, local.ALTITUDE_KM)]), 0)
    obs, s = reset(truth, forecast, launch)
    total, lats, lons, ons = 0.0, [], [], []
    for _ in range(m.n_decisions):
        obs, s, r, (la, lo, on) = advance(truth, forecast, launch, s, jnp.zeros(m.cfg.n_balloons))
        total += float(r)
        lats.append(np.asarray(la)), lons.append(np.asarray(lo)), ons.append(np.asarray(on))
    lat, lon, on = np.concatenate(lats), np.concatenate(lons), np.concatenate(ons)
    assert (lat > float(truth.lat[0])).all() and (lat < float(truth.lat[-1])).all()
    assert (lon > float(truth.lon[0])).all() and (lon < float(truth.lon[-1])).all()
    values = metrics(launch, s)
    assert int(values["retired"]) == m.cfg.n_balloons
    hours = np.asarray(values["exit_hour"])
    assert ((hours > 0) & (hours <= 24)).all()
    for i in range(m.cfg.n_balloons):  # held after retirement, and retirement is permanent
        off = np.flatnonzero(~on[:, i])
        assert off[0] > 0 and (np.diff(off) == 1).all() and off[-1] == len(on) - 1
        assert np.all(lat[off, i] == lat[off[0] - 1, i]) and np.all(lon[off, i] == lon[off[0] - 1, i])
        assert hours[i] == pytest.approx(m.step_hours * (off[0] + 1))
    t = m.step_hours * np.arange(1, m.samples + 1)  # the reward counts only hits by balloons still flying
    seen = scores.within(lat, lon, np.asarray(launch.site_lat, float), np.asarray(launch.site_lon, float), m.cfg.target_footprint_km) & on[..., None]
    inside = (t[:, None, None] >= np.asarray(launch.windows)[None, ..., 0]) & (t[:, None, None] < np.asarray(launch.windows)[None, ..., 1])
    expect = (inside & seen.any(1)[:, :, None]).any(0).mean()
    assert total == pytest.approx(expect, abs=1e-6) and float(values["visit_fraction"]) == pytest.approx(expect, abs=1e-6)


def patches(count, u, seed):
    shape = (count, len(local.HOURS), len(local.ALTITUDE_KM), len(local.OFFSETS_KM), len(local.OFFSETS_KM), 2)
    rng = np.random.default_rng(seed)
    truth = (rng.standard_normal(shape) * 3.0 + np.array([u, 0.0])).astype(np.float32)
    wind = local.stack(truth, truth - rng.standard_normal(shape).astype(np.float32))
    return wind.truth, wind.earlier


def test_training_on_patches_runs_pairs_the_sources_and_logs_the_edge(m, globe):
    config = dataclasses.replace(ft.FLEET_RL, envs=8)
    launches, _ = ft.draw_launches(m, globe, [200_000, 200_001])
    validation = [(globe, launches)]
    runs = []
    for u in (0.0, 15.0):  # two "sources" on the same patch indices
        truth, forecast = patches(3, u, seed=4)
        saved = {}
        best, curve, per_patch = td.train_patches(m, truth, forecast, validation, config, seed=2, iterations=3, eval_every=2,
                                                  log=lambda r: None, checkpoint=lambda name, p: saved.setdefault(name, p))
        assert {"best", "last"} <= set(saved) and len(curve) == 3 and "validation_visit_fraction" in curve[1]
        assert sum(per_patch["episodes"]) == 24 and min(per_patch["episodes"]) >= 8
        assert all(0.0 <= r["retired_share"] <= 1.0 for r in curve)
        runs.append(curve)
    assert [r["patches"] for r in runs[0]] == [r["patches"] for r in runs[1]]
    assert runs[1][-1]["retired_share"] > runs[0][-1]["retired_share"]  # 15 m/s mean wind leaves the box more


def test_patch_fly_drift_counts_retirements(m):
    truth, forecast = patches(2, 20.0, seed=5)
    pool = td.patch_pool(m, 2, per_patch=2)
    values = td.make_patch_fly(m)(None, truth, forecast, jnp.array([0, 0, 1, 1]), pool)
    assert np.asarray(values["retired"]).shape == (4,) and int(np.asarray(values["retired"]).sum()) > 0
    summary = td.boundary_summary(jax.device_get(values), np.array([0, 0, 1, 1]), 2, m.cfg.n_balloons)
    assert 0 < summary["retired_share"] <= 1


def test_site_rows_add_up_to_the_score(m, globe):
    _, drawn = ft.draw_launches(m, globe, [3, 4])
    for d in drawn:
        flight = pilot.fly(td.TASK, "steer", m.cfg, globe, d)
        rows = td.site_rows({"controller": "steer"}, m.cfg, d, flight["lat"], flight["lon"], flight["hours"])
        assert len(rows) == m.cfg.n_sites
        vf = pilot.score(td.TASK, m.cfg, d, flight)["visit_fraction"]
        assert np.mean([r["hits"] for r in rows]) == pytest.approx(vf, abs=1e-12)
        for r in rows:
            assert r["nearest_start_km"] == min(r["start_km"]) and 0 <= r["site_centre_km"] <= 500 + 1e-6
            for hit, close, first, (o, c) in zip(r["hits"], r["closest_km"], r["first_hit_hour"], r["windows_hours"]):
                assert (close <= m.cfg.target_footprint_km + 1e-6) == bool(hit) or close is None
                assert (first is None) == (not hit) and (first is None or o <= first < c)
