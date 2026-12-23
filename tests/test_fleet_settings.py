"""The fleet missions' settings: window duration, independent planning, names for values, observation columns, the
powered balloon without its own columns, a held action, and the errors a user meets."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from balloongym import missions as ms
from balloongym import physics
from balloongym import wind as winds
from balloongym.sim import rl
from balloongym.train import FLEET_RL

SHORT = {"episode_hours": 12.0}


@pytest.fixture(scope="module")
def wind():
    return winds.synthetic(seed=3, hours=120, step_hours=6, levels=18, resolution_deg=10.0, lat=(-30.0, 30.0))


def first_view(m, wind, seed=0):
    launches, _ = ms.draw_launches(m, wind, [seed])
    return ms.make_env(m).reset(wind.truth, ms.seen_forecast(m, wind), ms.take(launches, 0))


# --- settings and their names -----------------------------------------------------------------------------------


def test_names_and_aliases_build_the_same_mission():
    assert ms.PilotConfig is ms.FleetConfig
    a = ms.make_mission("area_coverage", physics="powered", sharing="private", planning="independent")
    assert a == ms.make_mission("area_coverage", physics="ble", sharing="own", planning="own") and a.ble
    assert ms.make_mission("area_coverage", sharing="shared", planning="joint") == ms.Mission("area")
    assert ms.make_mission("targeted_observation").name == "targeted_observation"
    fleet, own = ({f.name for f in dataclasses.fields(c)} for c in (ms.FleetConfig, ms.Mission))
    assert not fleet & own  # a setting has one home


@pytest.mark.parametrize("settings,match", [
    ({"n_ballons": 2}, "no setting 'n_ballons'"), ({"physics": "helium"}, "'kinematic' or 'powered'"), ({"sharing": "some"}, "'shared', 'private' or 'none'"),
    ({"planning": "central"}, "'joint' or 'independent'"), ({"window_hours": 13.0}, "at most period_hours"), ({"window_hours": 0.0}, "positive"),
    ({"window_hours": 3.0, "windows": ((0.0, 2.0),)}, "explicit windows")])
def test_bad_settings_are_named(settings, match):
    with pytest.raises(ValueError, match=match):
        ms.make_mission("targeted_observation", **settings)


# --- windows ------------------------------------------------------------------------------------------------------


def test_window_hours_changes_only_how_long_windows_stay_open(wind):
    drawn = {h: ms.draw(4, ms.FleetConfig(window_hours=h), wind) for h in (None, 3.0, 6.0, 12.0)}
    for h, launch in drawn.items():
        for field in ("lat0", "lon0", "site_lat", "site_lon"):
            np.testing.assert_array_equal(getattr(launch, field), getattr(drawn[None], field))
        np.testing.assert_array_equal(launch.windows[..., 0], drawn[None].windows[..., 0])
        np.testing.assert_allclose(launch.windows[..., 1], np.minimum(launch.windows[..., 0] + (h or 6.0), 48.0))
    np.testing.assert_array_equal(drawn[6.0].windows, drawn[None].windows)


def test_longer_windows_are_never_harder(wind):
    scores = []
    for h in (1.0, 6.0, 12.0):
        m = ms.make_mission("targeted_observation", window_hours=h)
        drawn, flown = ms.flights(m, wind, "drift", range(6))
        scores.append([ms.score(m.task, m.cfg, d, f)["visits"] for d, f in zip(drawn, flown)])
    assert (np.diff(scores, axis=0) >= 0).all() and np.sum(scores[0]) < np.sum(scores[2])


def test_the_time_to_close_is_a_share_of_the_windows_duration(wind):
    m = ms.make_mission("targeted_observation", window_hours=12.0, open_hours=12.0)  # always open
    names = ms.fleet_features(m, 18)
    obs, _ = first_view(m, wind)
    closes = np.asarray(obs)[:, [names.index(f"site{s}_closes_in") for s in range(8)]]
    np.testing.assert_allclose(closes, 1.0, atol=1e-6)


# --- planning -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mission", ms.FLEET)
def test_independent_balloons_each_plan_as_a_lone_balloon_would(mission, wind):
    m = ms.make_mission(mission)
    differs = 0
    for seed in range(4):
        launch = ms.draw(seed, m.cfg, wind)
        cells = ms.scores.region_cells(launch.lat0, launch.lon0, m.cfg.region_radius_km, m.cfg.cell_km)
        seen = np.zeros(launch.windows.shape[:2], bool)
        choose = lambda balloons, planning: ms.steer(m.task, m.cfg, wind.earlier, launch, balloons, 0.0, seen, cells, planning)  # noqa: B023
        lone = [choose(jax.tree.map(lambda x, i=i: x[i : i + 1], launch.start), "joint")[0] for i in range(4)]
        np.testing.assert_allclose(choose(launch.start, "own"), lone, atol=1e-5)
        differs += not np.allclose(choose(launch.start, "joint"), lone, atol=1e-5)
    assert differs  # teammates' choices matter somewhere


def test_the_planning_setting_reaches_the_flight(wind):
    joint, own = (ms.flights(ms.make_mission("area_coverage", planning=p, **SHORT), wind, "greedy_steering", range(4))[1] for p in ("joint", "independent"))
    assert any(not np.array_equal(a["targets"], b["targets"]) for a, b in zip(joint, own))


def test_one_balloon_plans_the_same_either_way(wind):
    a, b = (ms.flights(ms.make_mission("area_coverage", n_balloons=1, planning=p, **SHORT), wind, "greedy_steering", [0])[1][0]
            for p in ("joint", "independent"))
    np.testing.assert_array_equal(a["lat"], b["lat"])


# --- observation --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("settings", [{}, {"n_balloons": 2}, {"features": "drift"}, {"physics": "powered"}, {"physics": "powered", "physics_features": False}])
@pytest.mark.parametrize("mission", ms.FLEET)
def test_fleet_features_names_every_column(mission, settings, wind):
    m = ms.make_mission(mission, **settings)
    names = ms.fleet_features(m, 18)
    obs, _ = first_view(m, wind)
    assert obs.shape == (m.cfg.n_balloons, len(names)) and len(set(names)) == len(names)
    if not settings:
        assert names == ms.fleet_features(mission, 18)
    if "battery" in names:
        np.testing.assert_allclose(obs[:, names.index("battery")], physics.START_SOC, atol=1e-6)


def test_the_columns_hold_what_their_names_say(wind):
    m = ms.make_mission("targeted_observation", sharing="none")
    names, (obs, s) = ms.fleet_features(m, 18), first_view(m, wind)
    launch = ms.draw(0, m.cfg, wind)
    obs, column = np.asarray(obs), names.index
    b, radius = s.balloons, m.cfg.region_radius_km
    level = 7  # without readings the belief is the forecast
    want = np.stack([ms.wind_at(wind.earlier, b.lat[i], b.lon[i], wind.truth.altitude_km[level], b.hours[i]) for i in range(4)])
    np.testing.assert_allclose(obs[:, [column("level7_u"), column("level7_v")]] * 20.0, want, atol=1e-3)
    km = np.asarray(ms.distance_km(b.lat, b.lon, launch.site_lat[3], launch.site_lon[3]))
    np.testing.assert_allclose(obs[:, column("site3_distance")] * radius, km, rtol=0.02)
    np.testing.assert_allclose(obs[:, column("mate1_north")] * radius, (np.roll(b.lat, -1) - b.lat) * 111.19, atol=1.0)
    np.testing.assert_allclose(obs[:, column("site3_open")], float(launch.windows[3, 0, 0] <= 0))


def test_a_kinematic_policy_flies_the_powered_balloon_without_its_own_columns(wind):
    kinematic, powered = (ms.make_mission("area_coverage", physics=p, physics_features=False, **SHORT) for p in ("kinematic", "powered"))
    size = ms.make_env(kinematic).obs_size(18)
    assert size == ms.make_env(powered).obs_size(18) == ms.make_env(ms.make_mission("area_coverage", physics="powered")).obs_size(18) - physics.FEATURES
    params = rl.init_params(jax.random.key(0), size, FLEET_RL)
    _, (flown,) = ms.flights(powered, wind, "ppo", [0], params)
    assert np.isfinite(flown["lat"]).all() and flown["min_soc"] > 0


# --- controllers --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("action", ms.ACTIONS)
def test_repeat_holds_a_policys_action(action, wind):
    m = ms.make_mission("area_coverage", action=action, **SHORT)
    policy = lambda obs: jnp.sin(40.0 * obs[:, 0] + 9.0 * obs[:, 1])  # changes every decision
    env, repeat = ms.make_env(m), 3
    launches, _ = ms.draw_launches(m, wind, [2])
    launch = ms.take(launches, 0)
    obs, s = env.reset(wind.truth, wind.earlier, launch)
    track = []
    for k in range(m.n_decisions):
        if k % repeat == 0:
            held = policy(obs)
        rate = ms.action_rate(m, held, s.balloons.altitude_km, wind.earlier.altitude_km)
        obs, s, _, (lat, _) = env.advance(wind.truth, wind.earlier, launch, s, rate)
        track.append(np.asarray(lat))
    _, (flown,) = ms.flights(m, wind, policy, [2], repeat=repeat)
    np.testing.assert_allclose(flown["lat"], np.concatenate(track), atol=1e-4)
    _, (every,) = ms.flights(m, wind, policy, [2])
    assert not np.allclose(flown["lat"], every["lat"], atol=1e-3)


def test_controller_names_and_errors(wind):
    m = ms.make_mission("area_coverage", **SHORT)
    a, b = (ms.flights(m, wind, name, [0])[1][0] for name in ("greedy_steering", "steer"))
    np.testing.assert_array_equal(a["lat"], b["lat"])
    for name, match in (("greedy", "use 'greedy_steering'"), ("fompc", "one of 'drift', 'greedy_steering', 'ppo'"), ("ppo", r"pretrained\('area_coverage', 'ppo'\)")):
        with pytest.raises(ValueError, match=match):
            ms.flights(m, wind, name, [0])
    with pytest.raises(ValueError, match="at least 1"):
        ms.flights(m, wind, lambda obs: obs[:, 0], [0], repeat=0)
    with pytest.raises(ValueError, match="does not apply"):
        ms.flights(m, wind, "drift", [0], repeat=2)


# --- reward -------------------------------------------------------------------------------------------------------


def test_a_custom_reward_sees_the_block_just_flown(wind):
    m = ms.make_mission("targeted_observation", physics="powered", **SHORT)
    keep = lambda info: info["score_gain"]
    launches, _ = ms.draw_launches(m, wind, [1])
    launch, down = ms.take(launches, 0), -jnp.ones(4)
    seen = {}

    def spy(info):
        seen.update(info)
        return jnp.sum(info["pump_wh"])

    plain, same, paid = ms.make_env(m), ms.make_env(m, keep), ms.make_env(m, spy)
    _, s = plain.reset(wind.truth, wind.earlier, launch)
    _, after, r0, _ = plain.advance(wind.truth, wind.earlier, launch, s, down)
    assert float(same.advance(wind.truth, wind.earlier, launch, s, down)[2]) == float(r0)
    _, t, r, _ = paid.advance(wind.truth, wind.earlier, launch, s, down)
    assert float(r) == pytest.approx(float(after.pump_wh.sum())) and float(r) > 0
    np.testing.assert_array_equal(t.seen, after.seen)
    assert set(seen) == {"score_gain", "hours", "altitude_km", "centre_km", "pump_wh", "site_km", "site_open"}
    assert float(seen["hours"]) == 1.0 and seen["site_km"].shape == (4, 8) and seen["site_open"].shape == (8,)
