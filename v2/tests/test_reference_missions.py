"""Reference-mission contracts that the paper's Table 3 and Section 5 lean on and the other tests leave implicit.

Each test pins what the code does today, so a later change shows up as a failure to read, not as a silent change to a
published number. Nothing here scores a controller for the paper: the winds are synthetic and the policies random.

    scoring      the 960-sample clock, the 32 slots, the ceiling of 16% area coverage and what counts toward it
    steering     what the fleet rule chooses from, when it holds, what it does not read
    fleet PPO    a value network that sees one balloon's row, not the fleet's state (so not MAPPO's central critic)
    permissions  what a teammate's state can reach a balloon's observation under each `sharing` setting
    station      the 12 h / 72 min planner, QR-DQN's 3 min decisions, PPO's action repeat and where it is set

Limits. These tests read the code in this checkout. They cannot show that the cluster snapshot behind the December 15
fleet baselines (`~/balloongym-transfer/fleet3`) ran identical code: the repository does not hold that snapshot.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import balloongym as bg
from balloongym import missions as ms
from balloongym import mission_scores as scores
from balloongym import wind as winds
from balloongym.env import StationEnv, missions_for
from balloongym.sim import qrdqn, rl, station_env
from balloongym.sim.config import RLConfig
from balloongym.train import FLEET_RL, SETUP_C
from scripts import transfer_eval_ppo, transfer_train_ppo

REFERENCE = ms.PilotConfig()
SHORT = ms.PilotConfig(episode_hours=12.0, period_hours=6.0, open_hours=3.0, lookahead_hours=6.0)  # a cheap flight


@pytest.fixture(scope="module")
def wind():
    return winds.synthetic(seed=3, hours=120, step_hours=6, levels=18, resolution_deg=10.0, lat=(-30.0, 30.0))


def launch_of(mission: ms.Mission, wind, seed: int = 0):
    launches, _ = ms.draw_launches(mission, wind, [seed])
    return ms.take(launches, 0)


def climbing(mission: ms.Mission, seed: int = 1):
    """A random fleet PPO policy scaled so that it climbs and sinks"""
    params = rl.init_params(jax.random.key(seed), ms.make_env(mission).obs_size(18), FLEET_RL)
    params["pi"][-1]["w"] = params["pi"][-1]["w"] * 300.0
    return params


def scan_lengths(fn, *args) -> list[int]:
    """The length of every scan in the traced function, nested ones included"""
    found = []

    def walk(jaxpr):
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "scan":
                found.append(int(eqn.params["length"]))
            for value in eqn.params.values():
                for inner in value if isinstance(value, (list, tuple)) else [value]:
                    if hasattr(inner, "jaxpr"):
                        walk(inner.jaxpr)
                    elif hasattr(inner, "eqns"):
                        walk(inner)

    walk(jax.make_jaxpr(fn)(*args).jaxpr)
    return found


# --- scoring ----------------------------------------------------------------------------------------------------


def test_reference_flight_is_scored_on_960_samples_that_exclude_the_launch_instant_and_include_hour_48(wind):
    """Table 3: 48 h, 4 balloons, 1 h decisions. Every score samples a track each 3 minutes after launch. The launch
    position is not a sample; the last sample is hour 48 itself."""
    m = ms.Mission("targets")
    assert (m.n_decisions, m.per_block, m.samples) == (48, 20, 960)
    _, (flown,) = ms.flights(m, wind, "drift", [0])
    assert flown["lat"].shape == (960, 4)
    np.testing.assert_allclose(flown["hours"], 0.05 * np.arange(1, 961))
    assert flown["hours"][0] > 0 and flown["hours"][-1] == pytest.approx(48.0)
    # a learned policy's flight is sampled on the same clock, so one score function serves every controller
    _, (learned,) = ms.flights(m, wind, "ppo", [0], climbing(m))
    np.testing.assert_allclose(learned["hours"], flown["hours"])


def test_reference_schedule_has_eight_sites_of_four_windows_and_a_window_closed_at_hour_48_counts_nothing():
    """The paper's 32 opportunities. Windows are half open, so the final sample (hour 48) never lies in the last one"""
    w = scores.draw_windows(np.random.default_rng(5), REFERENCE.n_sites, REFERENCE.episode_hours, REFERENCE.period_hours, REFERENCE.open_hours)
    assert w.shape == (8, 4, 2) and w[..., 0].size == 32
    np.testing.assert_allclose(w[..., 1] - w[..., 0], 6.0)
    assert (w[:, -1, 1] <= 48.0).all()
    last = np.array([[[42.0, 48.0]]])
    assert not scores.slot_hits(np.zeros((1, 1)), np.full((1, 1), 10.0), np.array([48.0]), [0.0], [10.0], last, 50.0).any()
    assert scores.slot_hits(np.zeros((1, 1)), np.full((1, 1), 10.0), np.array([47.95]), [0.0], [10.0], last, 50.0).all()
    first = np.array([[[0.0, 6.0]]])  # a balloon already over a site at launch is seen at the first sample, 3 minutes later
    assert scores.slot_hits(np.zeros((1, 1)), np.full((1, 1), 10.0), np.array([0.05]), [0.0], [10.0], first, 50.0).all()


def test_grid_coverage_approximates_continuous_disk_bound_and_clips_at_edge():
    """The continuous disk bound is 4 (100 / 500)^2 = 16%: the footprint is a 100 km radius, not a diameter, and only the part
    inside the 500 km region scores"""
    cells = scores.region_cells(0.0, 100.0, 500.0, 25.0)
    assert len(cells[0]) == pytest.approx(np.pi * 500**2 / 25**2, rel=0.01)
    east, north = np.array([250.0, 0.0, -250.0, 0.0]), np.array([0.0, 250.0, 0.0, -250.0])
    lat, lon = scores.offset(0.0, 100.0, east, north)
    inside = scores.area_score(lat[None], lon[None], *cells, 100.0)
    assert inside["coverage"] == pytest.approx(4 * 100**2 / 500**2, abs=0.01)
    assert inside["overlap"] == 0.0
    lat, lon = scores.offset(0.0, 100.0, np.array([500.0]), np.array([0.0]))  # one balloon on the region's edge
    edge = scores.area_score(lat[None], lon[None], *cells, 100.0)["coverage"]
    assert 0.2 * 0.04 < edge < 0.7 * 0.04  # a clipped footprint


def test_a_launch_starts_after_24_hours_of_forecast_history_and_ends_12_hours_before_the_records_end(wind):
    """Forecast = the truth 24 h earlier. A launch needs that history in the record, and the same margin at the end"""
    hours = np.asarray(wind.truth.hours, float)
    starts = np.array([float(ms.draw(s, REFERENCE, wind).start.hours[0]) for s in range(24)])
    assert (starts >= hours[0] + 24.0 - 1e-6).all()
    assert (starts + 48.0 + 12.0 <= hours[-1] + 1e-6).all()
    shift = round(24.0 / float(hours[1] - hours[0]))
    np.testing.assert_array_equal(np.asarray(wind.earlier.uv[shift:]), np.asarray(wind.truth.uv[:-shift]))


# --- the fleet rule ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("task", ms.TASKS)
def test_the_fleet_rule_picks_among_staying_and_six_levels_across_the_band(task, wind):
    """Paper: seven altitude choices, a 12 h look ahead, in the uncorrected forecast. Choices: the current altitude or one
    of six evenly spaced levels from the band's bottom to its top (not a climb rate, not a window of altitudes)"""
    assert (REFERENCE.n_altitudes, REFERENCE.lookahead_hours, REFERENCE.plan_step_minutes, REFERENCE.decide_minutes) == (6, 12.0, 30.0, 60.0)
    levels = np.linspace(float(wind.earlier.altitude_km[0]), float(wind.earlier.altitude_km[-1]), 6)
    for seed in (0, 1):
        launch = ms.draw(seed, REFERENCE, wind)
        cells = scores.region_cells(launch.lat0, launch.lon0, REFERENCE.region_radius_km, REFERENCE.cell_km) if task == "area" else None
        seen = np.zeros(launch.windows.shape[:2], bool) if task == "targets" else None
        chosen = ms.steer(task, REFERENCE, wind.earlier, launch, launch.start, 0.0, seen, cells)
        start = np.asarray(launch.start.altitude_km, float)
        stays = np.isclose(chosen, start, atol=1e-4)
        on_level = np.isclose(chosen[:, None], levels[None], atol=1e-4).any(axis=1)
        assert (stays | on_level).all(), (task, seed, chosen, start, levels)


def test_the_fleet_rule_holds_altitude_when_every_slot_is_already_seen(wind):
    """It plans only for new observations: with all 32 slots seen, nothing earns anything and ties keep altitude"""
    launch = ms.draw(0, REFERENCE, wind)
    seen = np.ones(launch.windows.shape[:2], bool)
    chosen = ms.steer("targets", REFERENCE, wind.earlier, launch, launch.start, 10.0, seen, None)
    np.testing.assert_allclose(chosen, np.asarray(launch.start.altitude_km, float), atol=1e-4)


@pytest.mark.parametrize("task", ms.TASKS)
def test_the_fleet_rule_reads_no_wind_measurements_whatever_the_sharing_permission(task, wind):
    """Table 3 lists wind measurements as shared across the fleet. That is a permission. The rule consumes the uncorrected
    forecast, the balloons' positions and the mission clock, so changing who may read what leaves its flight
    unchanged, while a learned policy's flight does change."""
    base = ms.Mission(task, cfg=SHORT)
    seeds = [0, 1, 2]
    params = climbing(base)
    flown = {}
    for sharing in ms.SHARING:
        m = dataclasses.replace(base, sharing=sharing)
        flown[sharing] = {c: ms.flights(m, wind, c, seeds, params)[1] for c in ("steer", "drift", "ppo")}
    for c in ("steer", "drift"):
        for sharing in ("own", "none"):
            for a, b in zip(flown["fleet"][c], flown[sharing][c]):
                np.testing.assert_array_equal(a["lat"], b["lat"])
                np.testing.assert_array_equal(a["lon"], b["lon"])
    assert any(not np.array_equal(a["lat"], b["lat"]) for a, b in zip(flown["fleet"]["ppo"], flown["none"]["ppo"]))


def test_the_fleet_rule_and_the_learned_policy_obey_the_same_climb_limit(wind):
    """Both climb at most 1.1 km per 3 h (about 0.367 km/h): the rule by its per-step cap, the policy by a clipped rate"""
    m = ms.Mission("area")
    assert m.rate_cap * m.step_hours == pytest.approx(REFERENCE.climb_km_per_3h * (REFERENCE.step_minutes / 60.0) / 3.0)
    assert m.rate_cap == pytest.approx(1.1 / 3.0)
    env, launch = ms.make_env(m), launch_of(m, wind)
    _, s = env.reset(wind.truth, wind.earlier, launch)
    cap, huge = (jnp.full(4, v) for v in (m.rate_cap, 50.0))
    _, a, _, _ = env.advance(wind.truth, wind.earlier, launch, s, huge)
    _, b, _, _ = env.advance(wind.truth, wind.earlier, launch, s, cap)
    np.testing.assert_array_equal(np.asarray(a.balloons.altitude_km), np.asarray(b.balloons.altitude_km))
    moved = np.abs(np.asarray(a.balloons.altitude_km) - np.asarray(s.balloons.altitude_km))
    assert (moved <= m.rate_cap * m.decide_hours + 1e-4).all()


# --- the fleet PPO learner --------------------------------------------------------------------------------------


@pytest.mark.parametrize("task", ms.TASKS)
def test_fleet_ppo_values_each_balloon_from_its_own_row_not_from_the_fleets_state(task, wind):
    """The value network takes the same per-balloon observation as the policy, one row at a time. Another balloon's row
    cannot reach it. That is parameter sharing with a decentralised critic. A centralised critic (MAPPO's) would take
    the fleet's joint state; if this test is replaced for one, the paper's PPO and MAPPO rows must be relabelled."""
    m = ms.Mission(task)
    env, launch = ms.make_env(m), launch_of(m, wind)
    obs, _ = env.reset(wind.truth, wind.earlier, launch)
    params = rl.init_params(jax.random.key(0), obs.shape[1], FLEET_RL)
    assert params["pi"][0]["w"].shape[0] == params["v"][0]["w"].shape[0] == obs.shape[1] == env.obs_size(18)
    assert params["v"][-1]["w"].shape[1] == 1  # one number per row, not per fleet
    _, value = rl.policy(params, obs)
    assert value.shape == (4,)
    other = obs.at[1:].set(obs[1:] * 3.0 + 1.0)
    _, changed = rl.policy(params, other)
    assert float(changed[0]) == float(value[0]) and not np.allclose(np.asarray(changed[1:]), np.asarray(value[1:]))


def test_fleet_ppo_advantages_use_the_teams_reward_and_each_balloons_own_value():
    """Every balloon is paid the same team reward (the headline's increment) and its generalised advantage is built from
    its own value estimates only"""
    T, B, N = 6, 3, 4
    key = jax.random.key(7)
    reward = jax.random.uniform(key, (T, B))
    value = jax.random.normal(jax.random.fold_in(key, 1), (T, B, N))
    z = jnp.zeros((T, B, N))
    step = lambda v: rl.Step(z[..., None], z, z, v, reward)
    config = RLConfig()
    adv, ret = rl._advantages(config, step(value), jnp.float32(1.0))
    same = jnp.broadcast_to(value[..., :1], value.shape)
    adv_same, _ = rl._advantages(config, step(same), jnp.float32(1.0))
    for n in range(1, N):
        np.testing.assert_allclose(np.asarray(adv_same[..., n]), np.asarray(adv_same[..., 0]), atol=1e-6)  # one team reward
    bumped = value.at[..., 1].add(5.0)
    adv_bumped, _ = rl._advantages(config, step(bumped), jnp.float32(1.0))
    np.testing.assert_allclose(np.asarray(adv_bumped[..., 0]), np.asarray(adv[..., 0]), atol=1e-6)  # balloon 1's value, not 0's
    assert not np.allclose(np.asarray(adv_bumped[..., 1]), np.asarray(adv[..., 1]))
    np.testing.assert_allclose(np.asarray(ret), np.asarray(adv + value), atol=1e-6)


def test_the_scored_fleet_policy_flies_its_mean_action_not_a_sample(wind):
    m = ms.Mission("area")
    env, launch = ms.make_env(m), launch_of(m, wind)
    params = climbing(m)
    obs, s = env.reset(wind.truth, wind.earlier, launch)
    mean = rl.policy(params, obs)[0]
    got = ms.ppo_rates(m, params, obs, s.balloons.altitude_km, wind.earlier.altitude_km)
    np.testing.assert_allclose(np.asarray(got), m.rate_cap * np.tanh(np.asarray(mean)), atol=1e-6)
    assert float(jnp.abs(ms.ppo_rates(m, None, obs, s.balloons.altitude_km, wind.earlier.altitude_km)).max()) == 0.0  # drift


# --- observation permissions -----------------------------------------------------------------------------------


@pytest.mark.parametrize("task", ms.TASKS)
def test_without_shared_readings_a_teammate_reaches_a_balloons_observation_only_by_its_position(task, wind):
    """sharing="none" removes every wind reading from the belief and the latest-reading feature. What remains of the other
    balloons is where they are (their offsets, and for area the fleet's covered share). Their altitude does not appear
    anywhere; with the fleet's readings it does, through the belief."""
    n = 4
    others = slice(5, 5 + 2 * (n - 1))
    lo, hi = (float(wind.earlier.altitude_km[i]) for i in (0, -1))

    def first_obs(sharing, move):
        m = ms.Mission(task, sharing=sharing)
        launch = launch_of(m, wind)
        launch = launch._replace(start=move(launch.start))
        return np.asarray(ms.make_env(m).reset(wind.truth, wind.earlier, launch)[0])

    rise = lambda st: st._replace(altitude_km=st.altitude_km.at[1].set(lo + hi - st.altitude_km[1]))  # mirrored in the band
    slide = lambda st: st._replace(lat=st.lat.at[1].add(0.3))
    stay = lambda st: st
    for sharing in ("none", "fleet"):
        base, mirrored, slid = first_obs(sharing, stay), first_obs(sharing, rise), first_obs(sharing, slide)
        other_rows = [0, 2, 3]
        altitude_changes = [c for c in range(base.shape[1]) if (base[other_rows, c] != mirrored[other_rows, c]).any()]
        if sharing == "none":
            assert altitude_changes == []
            moved = [c for c in range(base.shape[1]) if (base[other_rows, c] != slid[other_rows, c]).any()]
            allowed = set(range(others.start, others.stop)) | ({base.shape[1] - 2, base.shape[1] - 1} if task == "area" else set())
            assert moved and set(moved) <= allowed, moved
        else:
            assert altitude_changes  # a reading at another altitude corrects the neighbours' belief


# --- station keeping ---------------------------------------------------------------------------------------------


def test_the_reference_station_planner_looks_12_hours_ahead_and_replans_every_72_minutes():
    t = bg.task("station_keeping")
    assert t.balloon.step_hours * 60 == pytest.approx(3.0)
    assert t.planner.horizon * t.balloon.step_hours == pytest.approx(12.0)
    assert t.planner.replan_every * t.balloon.step_hours * 60 == pytest.approx(72.0)
    assert t.task.n_moves == 960 and t.task.n_agents == 1


def test_station_decision_rates_qrdqn_every_3_minutes_ppo_every_30_with_the_repeat_set_outside_the_defaults():
    """QR-DQN picks a command at each of the 960 steps. Station PPO holds a command for `repeat` steps, 10 in the
    published runs (96 decisions per flight, 30 minutes), but PPOConfig's own default is 1, and a policy's shapes do
    not depend on it, so the scorer must recover the training configuration explicitly"""
    wind = bg.synthetic(seed=2, hours=240, step_hours=6, levels=18, lat=(-30.0, 30.0), resolution_deg=10.0)
    task = bg.task("station_keeping")
    config = StationEnv.build(task, wind).config
    missions = missions_for(task, wind, range(2))
    n_in = station_env.obs_size(18)
    q = qrdqn.init_params(jax.random.key(3), n_in, SETUP_C)
    assert 960 in scan_lengths(lambda p: qrdqn.evaluate(p, SETUP_C, config, wind.truth, wind.earlier, missions), q)

    ppo_default = transfer_train_ppo.PPOConfig()
    assert ppo_default.repeat == 1
    p = transfer_train_ppo.init_params(jax.random.key(4), n_in, ppo_default)
    for repeat, decisions in ((1, 960), (10, 96)):
        lengths = scan_lengths(lambda x: transfer_train_ppo.evaluate(x, config, wind.truth, wind.earlier, missions, repeat), p)
        assert decisions in lengths and (repeat == 1 or repeat in lengths), (repeat, lengths)
        score = np.asarray(transfer_train_ppo.evaluate(p, config, wind.truth, wind.earlier, missions, repeat), float)
        np.testing.assert_allclose(score * 960, np.round(score * 960), atol=1e-3)  # whole samples out of 960 whatever the repeat
    shapes = lambda c: transfer_eval_ppo._shapes(transfer_eval_ppo.template(18, c))
    assert shapes(transfer_train_ppo.PPOConfig(repeat=10)) == shapes(ppo_default)  # the shape check cannot see the repeat


def test_the_papers_qrdqn_network_is_setup_c_not_qrconfigs_default():
    """train.SETUP_C (3 x 256, learning rate 5e-5) is the paper's network; QRConfig() is BLE's own (8 x 600, 2e-6)"""
    assert (SETUP_C.layers, SETUP_C.hidden, SETUP_C.learning_rate) == (3, 256, 5e-5)
    assert SETUP_C == qrdqn.QRConfig(layers=3, hidden=256, learning_rate=5e-5)
    default = qrdqn.QRConfig()
    assert (default.layers, default.hidden, default.learning_rate) == (8, 600, 2e-6) and default != SETUP_C
    assert transfer_train_ppo.PPOConfig().hidden == 256 and transfer_train_ppo.PPOConfig().hidden_layers == 2  # same 3 linear layers
