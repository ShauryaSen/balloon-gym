"""The Gymnasium environments of the two fleet missions: registered, valid by Gymnasium's own checker, and an
episode's return is the headline score balloongym.evaluate gives the same launch."""

import gymnasium as gym
import jax.numpy as jnp
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import balloongym as bg
from balloongym import missions

pytestmark = pytest.mark.fast

IDS = {"area_coverage": "BalloonGym/AreaCoverage-v0", "targeted_observation": "BalloonGym/TargetedObservation-v0"}
SHORT = {"episode_hours": 12.0}  # 12 decisions: the shortest episode targeted observation's 12 h period allows


@pytest.fixture(scope="module")
def wind():
    return bg.synthetic(seed=3)


def test_registered():
    for mission, env_id in IDS.items():
        assert env_id in gym.registry and env_id == f"BalloonGym/{bg.ENV_IDS[mission]}-v0"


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
    env = gym.make(IDS["area_coverage"], wind=wind, action="target", **SHORT)
    env.reset(options={"launch": 0})
    rates = np.asarray(env.unwrapped.rates(np.array([1.0, -1.0, 0.0, 0.5], np.float32)))
    assert np.isfinite(rates).all() and np.abs(rates).max() <= env.unwrapped.mission.rate_cap + 1e-6
