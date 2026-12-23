"""The Gymnasium environments of the two fleet missions: registered, valid by Gymnasium's own checker, and an
episode's return is the headline score balloongym.evaluate gives the same launch."""

import gymnasium as gym
import jax.numpy as jnp
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import balloongym as bg
from balloongym import missions, sources
from balloongym.mission_env import MissionGymEnv
from balloongym.mission_vector_env import MissionGymVectorEnv

pytestmark = pytest.mark.fast

IDS = {"area_coverage": "BalloonGym/AreaCoverage-v0", "targeted_observation": "BalloonGym/TargetedObservation-v0"}
SHORT = {"episode_hours": 12.0}  # 12 decisions: the shortest episode targeted observation's 12 h period allows


@pytest.fixture(scope="module")
def wind():
    return bg.synthetic(seed=3)


def test_registered():
    assert all(env_id in gym.registry for env_id in IDS.values())


@pytest.mark.parametrize("mission", IDS)
def test_gymnasium_checker_passes(mission, wind):
    env = gym.make(IDS[mission], wind=wind, **SHORT)
    check_env(env.unwrapped, skip_render_check=True)
    m = env.unwrapped.mission
    levels = wind.truth.altitude_km.shape[0]
    assert env.observation_space.shape == (4, missions.make_env(m).obs_size(levels))
    assert env.action_space.shape == (4,) and env.action_space.low.min() == -1.0 and env.action_space.high.max() == 1.0


@pytest.mark.parametrize("mission", IDS)
def test_return_is_the_headline(mission, wind):
    env = gym.make(IDS[mission], wind=wind, **SHORT)
    policy = lambda obs: np.tanh(obs[:, 0] - 0.2)  # some balloons climb, some sink
    obs, info = env.reset(options={"launch": 11})
    assert info["launch"] == 11 and info["score"] == 0.0
    total, steps, done = 0.0, 0, False
    while not done:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        total, steps, done = total + reward, steps + 1, terminated or truncated
    m = env.unwrapped.mission
    assert steps == m.n_decisions and truncated and not terminated
    headline = missions.HEADLINE[m.task]
    assert set(missions.METRICS[m.task]) <= set(info)
    assert total == pytest.approx(info[headline], abs=1e-5) and info["score"] == info[headline]
    res = bg.evaluate(m, wind, lambda o: jnp.tanh(o[:, 0] - 0.2), seeds=[11])  # the same policy, traced by JAX
    assert total == pytest.approx(float(res["score"][0]), abs=1e-4)


def test_reset_clears_the_episode(wind):
    env = gym.make(IDS["area_coverage"], wind=wind, **SHORT)
    first, _ = env.reset(options={"launch": 2})
    for _ in range(3):
        env.step(env.action_space.sample())
    again, info = env.reset(options={"launch": 2})
    np.testing.assert_array_equal(first, again)  # the reading buffer starts empty again
    assert info["score"] == 0.0


def test_settings_and_configs_reach_the_mission(wind, tmp_path):
    env = gym.make(IDS["targeted_observation"], wind=wind, n_balloons=2, **SHORT)
    assert env.observation_space.shape[0] == 2 and env.action_space.shape == (2,)
    assert env.unwrapped.config.label == "custom"
    cfg = bg.config("area_coverage", decide_minutes=30.0, **SHORT)
    cfg.save(tmp_path / "c.json")
    env = gym.make(IDS["area_coverage"], wind=wind, config=tmp_path / "c.json")
    assert env.unwrapped.mission == cfg.build() and env.unwrapped.mission.n_decisions == 24


def test_target_actions_reach_the_band_ends(wind):
    env = gym.make(IDS["area_coverage"], wind=wind, action="target", episode_hours=24.0)
    _, info = env.reset(options={"launch": 0})
    for _ in range(24):
        _, _, _, _, info = env.step(np.array([1.0, -1.0, 0.0, 0.5], np.float32))
    lo, hi = float(wind.truth.altitude_km[0]), float(wind.truth.altitude_km[-1])
    np.testing.assert_allclose(info["altitude_km"], [hi, lo, (lo + hi) / 2, lo + 0.75 * (hi - lo)], atol=1e-2)


def test_a_policy_function_flies_target_actions_as_the_environment_does(wind):
    env = gym.make(IDS["area_coverage"], wind=wind, action="target", **SHORT)
    env.reset(options={"launch": 3})
    done = False
    while not done:
        _obs, _, _, done, info = env.step(np.full(4, 0.6, np.float32))
    res = bg.evaluate(env.unwrapped.mission, wind, lambda o: jnp.full(4, 0.6), seeds=[3])
    assert info["score"] == pytest.approx(float(res["score"][0]), abs=1e-6)


@pytest.mark.parametrize("mission", IDS)
def test_info_places_the_balloons_and_the_mission(mission, wind):
    env = gym.make(IDS[mission], wind=wind, **SHORT)
    _, info = env.reset(options={"launch": 5})
    drawn = missions.draw(5, env.unwrapped.mission.cfg, wind)
    for key in ("lat", "lon", "altitude_km", "hours"):
        np.testing.assert_array_equal(info[key], getattr(drawn.start, key))
    np.testing.assert_allclose(info["region"], [drawn.lat0, drawn.lon0], rtol=1e-6)
    if mission == "targeted_observation":
        np.testing.assert_allclose(info["sites"], np.stack([drawn.site_lat, drawn.site_lon], -1), rtol=1e-6)
        np.testing.assert_allclose(info["windows"], drawn.windows + float(drawn.start.hours[0]), rtol=1e-6)
    _, _, _, _, later = env.step(np.ones(4, np.float32))
    np.testing.assert_allclose(later["hours"], info["hours"] + 1.0, atol=1e-4)
    assert (later["lat"] != info["lat"]).any()


def test_the_true_forecast_reaches_the_environment(wind):
    given, truth = (gym.make(IDS["area_coverage"], wind=wind, forecast=f, **SHORT) for f in ("given", "truth"))
    a, _ = given.reset(options={"launch": 3})
    b, _ = truth.reset(options={"launch": 3})
    names = missions.fleet_features(truth.unwrapped.mission, wind.truth.altitude_km.shape[0])
    assert not np.array_equal(a, b)
    assert (b[:, [names.index("last_error_u"), names.index("last_error_v")]] == 0).all()  # a perfect forecast has no error


def test_a_custom_reward_changes_the_reward_and_not_the_score(wind):
    policy = np.array([1.0, -1.0, 0.5, 0.0], np.float32)

    def fly(**kwargs):
        env = gym.make(IDS["targeted_observation"], wind=wind, **SHORT, **kwargs)
        env.reset(options={"launch": 1})
        steps = [env.step(policy) for _ in range(12)]
        return [s[1] for s in steps], steps[-1][4]

    default, want = fly()
    paid, info = fly(reward=lambda i: i["score_gain"] - jnp.mean(jnp.min(i["site_km"], axis=1)) / 1000.0)
    assert info["score"] == want["score"] and np.allclose(info["lat"], want["lat"])
    assert all(p < d for p, d in zip(paid, default))


def test_winds_by_name_list_and_source(wind):
    assert gym.make(IDS["area_coverage"], wind="gp", **SHORT).reset(seed=0)[0].shape[0] == 4
    env = gym.make(IDS["area_coverage"], wind=[wind, bg.synthetic(seed=4)], wind_every=1, **SHORT)
    a, _ = env.reset(options={"launch": 1})
    b, _ = env.reset(options={"launch": 1})
    c, _ = env.reset(options={"launch": 1})
    assert not np.array_equal(a, b)
    np.testing.assert_array_equal(a, c)  # the pool comes round again
    assert gym.make(IDS["area_coverage"], wind=sources.synthetic_generator(), **SHORT).reset(seed=0)[0].shape[0] == 4
    with pytest.raises(TypeError, match="WindSource"):
        gym.make(IDS["area_coverage"], wind=3)


def test_refusals(wind):
    with pytest.raises(ValueError, match="no rendering"):
        MissionGymEnv(wind=wind, render_mode="rgb_array")
    env = MissionGymEnv(wind=wind, **SHORT)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros(4))
    env.reset(seed=0)
    with pytest.raises(ValueError, match="finite"):
        env.step(np.full(4, np.nan))


# --- many at once -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mission", IDS)
def test_the_vector_environment_is_the_single_one_many_times(mission, wind):
    envs = MissionGymVectorEnv(3, mission, wind=wind, **SHORT)
    obs, info = envs.reset(options={"launch": [4, 9, 2]})
    single = gym.make(IDS[mission], wind=wind, **SHORT)
    one, placed = single.reset(options={"launch": 9})
    np.testing.assert_allclose(obs[1], one, atol=1e-5)
    assert set(info) == set(placed) and all(np.allclose(info[k][1], placed[k]) for k in placed)
    assert envs.observation_space.contains(obs)
    actions = np.random.default_rng(0).uniform(-1, 1, (12, 3, 4)).astype(np.float32)
    for a in actions:
        obs, reward, terminated, truncated, info = envs.step(a)
        one, r, _, done, last = single.step(a[1])
        np.testing.assert_allclose(obs[1], one, atol=1e-4)
        assert reward[1] == pytest.approx(r, abs=1e-6) and truncated.tolist() == [done] * 3 and not terminated.any()
    assert set(info) == set(last) and all(np.allclose(info[k][1], last[k], rtol=1e-5) for k in last)
    obs, reward, terminated, truncated, info = envs.step(actions[0])  # the next step starts new episodes
    assert (reward == 0).all() and not truncated.any() and (info["score"] == 0).all() and "region" in info


def test_the_vector_environment_draws_a_launch_each_and_repeats_with_its_seed(wind):
    envs = MissionGymVectorEnv(4, wind=wind, **SHORT)
    a, info = envs.reset(seed=1)
    assert len(set(info["launch"].tolist())) == 4 and min(info["launch"]) >= 100_000
    np.testing.assert_array_equal(a, envs.reset(seed=1)[0])
