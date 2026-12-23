"""Station keeping's settings through make_task and gym.make, its reward function, and what the environments report."""

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import balloongym as bg
from balloongym import benchmark, gym_env, physics
from balloongym.env import StationEnv, StationFleetEnv, make_env, missions_for
from balloongym.gym_env import BalloonGymEnv
from balloongym.sim import station_env
from balloongym.tasks import make_task
from balloongym.vector_env import BalloonGymVectorEnv

pytestmark = pytest.mark.fast

SHORT = {"episode_hours": 6.0, "step_minutes": 30}
UP, STAY, DOWN = station_env.UP, station_env.STAY, station_env.DOWN


@pytest.fixture(scope="module")
def wind():
    return bg.synthetic(seed=2, hours=120, step_hours=6, levels=18, lat=(-30.0, 30.0), resolution_deg=10.0)


def station(**settings):
    return make_task("station_keeping", **settings)


def episode(env, action, launch):
    env.reset(options={"launch": launch})
    while True:
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return obs, terminated, info


# --- settings -----------------------------------------------------------------------------------------------------


def test_the_papers_names_are_stored_as_the_simulators():
    assert station(physics="powered") == station(physics="ble")
    assert station(sharing="private") == station(sharing="own")
    assert station(sharing="fleet") == station(sharing="shared") == station()
    assert station(planning="independent") == station(planning="own")
    assert station(episode_hours=12).n_moves == 240 and station(episode_hours=12) == station(n_moves=240)


@pytest.mark.parametrize("bad", [{"physics": "real"}, {"sharing": "some"}, {"planning": "central"}, {"forecast": "perfect"},
                                 {"episode_hours": 0}, {"episode_hours": 1.01}])
def test_bad_values_are_refused(bad):
    with pytest.raises(ValueError):
        station(**bad)


def test_an_unknown_setting_names_the_known_ones():
    with pytest.raises(TypeError, match="no setting n_ballons; its settings are n_balloons"):
        station(n_ballons=2)


def test_gym_make_takes_every_setting(wind):
    settings = {"station": (2.0, 120.0), "launch": (1.0, 121.0, 16.5), "launch_hours": 36.0, "physics": "powered", "forecast": "truth",
                "sharing": "private", "physics_features": False, **SHORT}
    env = BalloonGymEnv(wind=wind, **settings)
    assert env.task == station(**settings)
    _, info = env.reset(seed=0)
    assert (info["lat"], info["lon"], info["hours"]) == pytest.approx((1.0, 121.0, 36.0))
    np.testing.assert_allclose(info["station"], (2.0, 120.0))


def test_gym_make_takes_a_configuration(wind, tmp_path):
    cfg = bg.config("station_keeping", episode_hours=6.0)
    cfg.save(tmp_path / "c.json")
    for given in (cfg, tmp_path / "c.json"):
        env = BalloonGymEnv(wind=wind, config=given, step_minutes=30)
        assert env.task == station(**SHORT)
    with pytest.raises(ValueError, match="not station_keeping's"):
        BalloonGymEnv(wind=wind, config=bg.reference("area_coverage"))


def test_the_default_environment_is_the_papers():
    env = gym.make("BalloonGym/StationKeeping-v0", launches=2)
    assert env.observation_space.shape == (112,) and env.unwrapped.task == station()


def test_a_benchmark_split_is_not_a_training_wind():
    with pytest.raises(ValueError, match="evaluate_split"):
        BalloonGymEnv(wind="test2022")


# --- information --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2])
def test_a_true_forecast_shows_the_true_wind(wind, n):
    task = station(n_balloons=n, forecast="truth", **SHORT)
    perfect = wind._replace(earlier=wind.truth)
    launches = missions_for(task, wind, [0])
    seen, s = make_env(task, wind).reset(wind, launches, jax.random.key(0))
    want, _ = make_env(station(n_balloons=n, **SHORT), perfect).reset(perfect, launches, jax.random.key(0))
    np.testing.assert_array_equal(seen, want)
    action = jnp.full(n, UP) if n > 1 else UP
    _, s, *_ = make_env(task, wind).step(wind, s, action)
    assert not np.asarray(s.env.residual if n == 1 else s.residual).any()  # nothing left to correct


@pytest.mark.parametrize("n", [1, 2])
def test_no_sharing_sets_the_readings_aside(wind, n):
    task = station(n_balloons=n, sharing="none", **SHORT)
    env = make_env(task, wind)
    _, s = env.reset(wind, missions_for(task, wind, [0]), jax.random.key(0))
    obs, s, *_ = env.step(wind, s, jnp.full(n, UP) if n > 1 else UP)
    assert int(s.env.count if n == 1 else s.count) == 0
    names = bg.station_features(18)
    np.testing.assert_allclose(np.atleast_2d(obs)[:, names.index("level+0_sd")], 1.0, atol=1e-6)


# --- the powered balloon ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2])
def test_the_powered_balloon_can_show_the_kinematic_observation(wind, n):
    full = make_env(station(n_balloons=n, physics="powered", **SHORT), wind)
    plain = make_env(station(n_balloons=n, physics="powered", physics_features=False, **SHORT), wind)
    launches = missions_for(full.task, wind, [0])
    a, _ = full.reset(wind, launches, jax.random.key(0))
    b, s = plain.reset(wind, launches, jax.random.key(0))
    assert b.shape[-1] == plain.obs_size(18) == make_env(station(n_balloons=n), wind).obs_size(18)
    np.testing.assert_array_equal(np.asarray(a)[..., :-physics.FEATURES], b)
    assert s.physics is not None


def test_a_failed_balloons_score_is_evaluates(wind, monkeypatch):
    monkeypatch.setattr(physics, "START_SOC", 0.03)  # a nearly flat battery: launches in the dark fail early
    settings = {"physics": "powered", "episode_hours": 12.0, "step_minutes": 6, "day_of_year": 181.25}
    task, launches = station(**settings), range(8)
    want = benchmark.evaluate(task, wind, lambda obs: jnp.int32(STAY), seeds=launches)
    assert 0 < want["failed"].sum()
    env = BalloonGymEnv(wind=wind, launches=2, **settings)
    for launch in launches:
        _, terminated, info = episode(env, STAY, launch)
        assert terminated == bool(want["failed"][launch]) and info["score"] == pytest.approx(want["score"][launch], abs=1e-6)
    envs = BalloonGymVectorEnv(num_envs=8, wind=wind, launches=2, **settings)
    envs.reset(options={"launch": launches})
    ended = np.full(8, np.nan)
    for _ in range(task.n_moves):
        *_, terminated, truncated, info = envs.step(np.full(8, STAY))
        over = (terminated | truncated) & np.isnan(ended)
        ended[over] = info["score"][over]
    np.testing.assert_allclose(ended, want["score"], atol=1e-6)


# --- reward and score ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2])
def test_a_reward_function_replaces_the_reward_and_leaves_the_score(wind, n):
    seen = {}

    def reward(info):
        seen.update(info)
        return -jnp.min(info["distance_km"]) / 100.0

    task = station(n_balloons=n, **SHORT)
    launches, key = missions_for(task, wind, [0]), jax.random.key(0)
    plain, mine = make_env(task, wind), make_env(task, wind, reward=reward)
    (_, a), (_, b) = plain.reset(wind, launches, key), mine.reset(wind, launches, key)
    action = jnp.full(n, UP) if n > 1 else UP
    for _ in range(4):
        _, a, r, _, _, info = plain.step(wind, a, action)
        _, b, mine_r, _, _, mine_info = mine.step(wind, b, action)
        assert info["score"] == mine_info["score"]
    d = float(jnp.min(plain._distances(a))) if n > 1 else float(station_env.distance_km(
        a.env.balloon.lat, a.env.balloon.lon, a.env.station_lat, a.env.station_lon))
    assert float(mine_r) == pytest.approx(-d / 100.0, rel=1e-5) and float(r) > 0
    assert set(seen) == {"distance_km", "altitude_km", "action", "hours", "radius_km"}
    env = BalloonGymEnv(wind=wind, n_balloons=n, reward=lambda info: jnp.float32(-7.0), **SHORT)
    env.reset(seed=0)
    assert env.step(np.full(n, STAY) if n > 1 else STAY)[1] == -7.0


def test_exactly_on_the_radius_earns_the_reward_but_not_the_score(wind):
    calm = jax.tree.map(lambda x: x, wind)
    calm = calm._replace(truth=calm.truth._replace(uv=calm.truth.uv * 0), earlier=calm.earlier._replace(uv=calm.earlier.uv * 0))
    place = {"station": (0.0, 100.0), "launch": (0.4, 100.0, 17.0), "launch_hours": 30.0, **SHORT}
    b = missions_for(station(**place), calm, [0])
    d = float(station_env.distance_km(b.start.lat[0], b.start.lon[0], b.station_lat[0], b.station_lon[0]))
    env = BalloonGymEnv(wind=calm, arrival_km=d, launches=1, **place)
    env.reset(seed=0)
    _, reward, _, _, info = env.step(STAY)
    assert reward == 1.0 and info["score"] == 0.0


# --- Gymnasium ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2])
def test_info_carries_the_positions(wind, n):
    env = BalloonGymEnv(wind=wind, n_balloons=n, **SHORT)
    check_env(env, skip_render_check=True)
    _, first = env.reset(options={"launch": 3})
    assert first["score"] == 0.0 and first["station"].shape == (2,)
    _, _, _, _, info = env.step(np.full(n, UP) if n > 1 else UP)
    for key in ("lat", "lon", "altitude_km", "hours"):
        assert np.shape(info[key]) == (() if n == 1 else (n,))
    np.testing.assert_allclose(np.subtract(info["hours"], first["hours"]), 0.5, atol=1e-5)
    assert np.all(np.subtract(info["altitude_km"], first["altitude_km"]) > 0)


@pytest.mark.parametrize("action", [7, -1, 0.4, np.nan, [0, 1]])
def test_an_invalid_action_is_an_error(wind, action):
    env = BalloonGymEnv(wind=wind, launches=1, **SHORT)
    env.reset(seed=0)
    with pytest.raises(ValueError, match="an action"):
        env.step(action)
    envs = BalloonGymVectorEnv(num_envs=2, wind=wind, launches=1, **SHORT)
    envs.reset(seed=0)
    with pytest.raises(ValueError, match="an action"):
        envs.step(np.array([1, 7]))


def test_continuous_actions_are_refused(wind):
    with pytest.raises(ValueError, match="discrete"):
        BalloonGymEnv(wind=wind, action="continuous")


def test_reset_draws_from_the_given_seeds(wind):
    env = BalloonGymEnv(wind=wind, seeds=[5], **SHORT)
    _, drawn = env.reset(seed=0)
    _, chosen = env.reset(options={"launch": 5})
    assert drawn["lat"] == chosen["lat"] and drawn["hours"] == chosen["hours"]


def test_the_vector_env_flies_chosen_launches(wind):
    one, many = BalloonGymEnv(wind=wind, launches=2, **SHORT), BalloonGymVectorEnv(num_envs=3, wind=wind, launches=2, **SHORT)
    obs, info = many.reset(options={"launch": [4, 9, 4]})
    for i, launch in enumerate((4, 9, 4)):
        want, where = one.reset(options={"launch": launch})
        np.testing.assert_allclose(obs[i], want, atol=1e-6)
        assert info["lat"][i] == pytest.approx(where["lat"])
    obs, _ = many.reset(options={"launch": 9})
    np.testing.assert_array_equal(obs[0], obs[2])
    with pytest.raises(ValueError, match="one per environment"):
        many.reset(options={"launch": [1, 2]})
    with pytest.raises(ValueError, match="2 seeds"):
        many.reset(seed=[1, 2])


def test_vector_seeds_are_one_per_environment(wind):
    envs = BalloonGymVectorEnv(num_envs=3, wind=wind, **SHORT)
    a, _ = envs.reset(seed=[1, 2, 1])
    np.testing.assert_array_equal(a[0], a[2])
    assert not np.array_equal(a[0], a[1])


def test_the_default_vector_task_is_station_keeping(wind):
    assert BalloonGymVectorEnv(num_envs=1, wind=wind, launches=1).task.name == "station_keeping"
    assert isinstance(BalloonGymEnv(wind=wind, launches=1).core, StationEnv)
    assert isinstance(BalloonGymEnv(wind=wind, launches=1, n_balloons=2).core, StationFleetEnv)
    assert gym_env.LEVELS == 18
