"""Scoring by name, trained policies in and out of files, paired comparison, and the errors a wrong call gets."""

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from balloongym import missions, provenance, splits
from balloongym import wind as winds
from balloongym.benchmark import CONTROLLERS, compare, evaluate, evaluate_split
from balloongym.config import BENCHMARK, reference
from balloongym.env import StationEnv, missions_for
from balloongym.missions import make_mission
from balloongym.policies import PUBLISHED, SEEDS, load_policy, n_inputs, pretrained, save_policy
from balloongym.sim import ppo_station
from balloongym.sim.ppo_station import PPOConfig
from balloongym.sim.qrdqn import QRConfig
from balloongym.tasks import make_task
from balloongym.train import FLEET_RL, SETUP_C, STATION_PPO, train_fleet, train_qrdqn, train_station_ppo
from scripts import evaluate as cli

SHORT = {m: {"episode_hours": 6.0 if m == "station_keeping" else 12.0} for m in BENCHMARK}
MINI = splits.Split("test2022", tuple(splits.Window(w.start, w.seeds[:2]) for w in splits.TEST.windows[:2]), splits.TEST.folder)
QUIET = {"log": lambda row: None}


@pytest.fixture(scope="module")
def wind():
    return winds.synthetic(seed=3, hours=120, levels=18, lat=(-30.0, 30.0), resolution_deg=10.0)


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    """$BALLOONGYM_RECORDS with two short synthetic windows of the test split"""
    root = tmp_path_factory.mktemp("records")
    (root / MINI.folder).mkdir()
    for i, window in enumerate(MINI.windows):
        w = winds.synthetic(seed=i, hours=splits.WINDOW_HOURS, step_hours=splits.STEP_HOURS, levels=18, lat=(-30.0, 30.0),
                            resolution_deg=10.0)
        winds.save(str(root / MINI.folder / window.file), w, start_time=window.start.isoformat(), source="ERA5")
    return root


@pytest.fixture
def mini(records, monkeypatch):
    monkeypatch.setitem(splits.SPLITS, "test2022", MINI)
    monkeypatch.setattr(splits, "RECORD_SHA256", {})
    monkeypatch.setenv("BALLOONGYM_RECORDS", str(records))
    return records / MINI.folder


def short(mission, **settings):
    return reference(mission).replace(**SHORT[mission], **settings)


def same(a, b):
    assert set(a) == set(b)
    for key in set(a) - {"seconds"}:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


# --- policies in files --------------------------------------------------------------------------------------------------


def test_every_published_policy_loads_and_fits_its_mission(wind):
    for mission, controllers in PUBLISHED.items():
        env = StationEnv.build(make_task(mission), wind) if mission == "station_keeping" else missions.make_env(make_mission(mission))
        for controller in controllers:
            for seed in SEEDS:
                assert n_inputs(pretrained(mission, controller, seed)) == env.obs_size(18)


@pytest.mark.parametrize("mission,controller", [(m, c) for m, names in PUBLISHED.items() for c in names])
def test_a_policy_survives_a_file(tmp_path, mission, controller):
    params = pretrained(mission, controller)
    path = save_policy(tmp_path / "mine.npz", params)
    back = load_policy(path)
    assert jax.tree.structure(back) == jax.tree.structure(params) and [p.name for p in tmp_path.iterdir()] == ["mine.npz"]
    jax.tree.map(np.testing.assert_array_equal, back, params)


def test_policy_errors_say_what_is_offered(tmp_path):
    with pytest.raises(ValueError, match="area_coverage: ppo"):
        pretrained("area_coverage", "qrdqn")
    with pytest.raises(ValueError, match="1 to 5"):
        pretrained("area_coverage", "ppo", seed=6)
    with pytest.raises(ValueError, match="not a policy's weights"):
        save_policy(tmp_path / "p.npz", {"weights": 1})
    with pytest.raises(ValueError, match=".npz"):
        save_policy(tmp_path / "p.pkl", pretrained("area_coverage", "ppo"))
    np.savez(tmp_path / "other.npz", x=np.zeros(3))
    with pytest.raises(ValueError, match="no policy"):
        load_policy(tmp_path / "other.npz")


# --- names, configurations and seeds --------------------------------------------------------------------------------------


@pytest.mark.parametrize("mission", BENCHMARK)
def test_a_task_goes_by_name_configuration_or_object(wind, mission):
    cfg = short(mission)
    by_config = evaluate(cfg, wind, "drift", seeds=2)
    same(by_config, evaluate(cfg.build(), wind, "drift", seeds=[0, 1]))
    assert by_config["seed"].tolist() == [0, 1]
    same(evaluate(mission, wind, "drift", seeds=1), evaluate(reference(mission), wind, "drift", seeds=1))


def test_the_simulators_names_still_work(wind):
    same(evaluate(short("station_keeping"), wind, "fompc", seeds=1), evaluate(short("station_keeping"), wind, "mpc", seeds=1))
    same(evaluate(short("area_coverage"), wind, "greedy_steering", seeds=1), evaluate(short("area_coverage"), wind, "steer", seeds=1))


@pytest.mark.parametrize("mission", BENCHMARK)
def test_wrong_controllers_are_explained(wind, mission):
    with pytest.raises(ValueError, match=", ".join(CONTROLLERS[mission])):
        evaluate(mission, wind, "nonesuch")
    with pytest.raises(ValueError, match=r"bg\.pretrained"):
        evaluate(mission, wind, "ppo")
    with pytest.raises(ValueError, match="keeps its own schedule"):
        evaluate(mission, wind, "drift", repeat=2)
    if mission != "station_keeping":
        with pytest.raises(ValueError, match="greedy_steering"):
            evaluate(mission, wind, "greedy")


def test_wrong_weights_are_explained(wind):
    with pytest.raises(ValueError, match="fleet ppo weights, not station ppo"):
        evaluate("station_keeping", wind, "ppo", params=pretrained("area_coverage", "ppo"))
    few = winds.synthetic(seed=3, levels=6, resolution_deg=10.0)
    with pytest.raises(ValueError, match="observation entries"):
        evaluate("station_keeping", few, "qrdqn", params=pretrained("station_keeping", "qrdqn"))


# --- policy functions -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("policy,message", [(lambda obs: obs[:2].astype(int), "shape"), (lambda obs: obs[0], "integers"),
                                            (lambda obs: {"up": 1}, "shape")])
def test_a_station_policys_output_is_checked(wind, policy, message):
    with pytest.raises(ValueError, match=message):
        evaluate("station_keeping", wind, policy, seeds=1)


def test_a_fleet_policys_output_is_checked(wind):
    with pytest.raises(ValueError, match="one per balloon"):
        evaluate("area_coverage", wind, lambda obs: obs, seeds=1)
    with pytest.raises(ValueError, match="one per balloon"):
        evaluate(short("station_keeping", n_balloons=2), wind, lambda obs: jnp.zeros(3, int), seeds=1)


def test_repeat_holds_a_station_action(wind):
    """Held for k steps, a policy that flips with the observation flies as the environment stepped by hand does"""
    task = short("station_keeping").build()
    policy = lambda obs: jnp.where(jnp.sum(obs * 1e3).astype(int) % 2 == 0, 0, 2)
    same(evaluate(task, wind, policy, seeds=2), evaluate(task, wind, policy, seeds=2, repeat=1))
    env = StationEnv.build(task, wind)
    advance = jax.jit(lambda s, action: env.step(wind, s, action))
    for i, got in enumerate(evaluate(task, wind, policy, seeds=2, repeat=5)["score"]):
        obs, s = env.reset(wind, missions_for(task, wind, [i]), jax.random.key(0))
        action = None
        for move in range(task.n_moves):
            action = policy(obs) if move % 5 == 0 else action
            obs, s, *_, info = advance(s, action)
        assert got == pytest.approx(float(info["score"]), abs=1e-6)


def test_station_ppo_holds_ten_steps(wind):
    task, params = make_task("station_keeping"), pretrained("station_keeping", "ppo")
    res = evaluate(task, wind, "ppo", seeds=3, params=params)
    same(res, evaluate(task, wind, "ppo", seeds=3, params=params, repeat=10))
    same(res, evaluate(task, wind, lambda obs: ppo_station.act(params, obs), seeds=3, repeat=10))
    config, launches = StationEnv.build(task, wind).config, missions_for(task, wind, range(3))
    direct = ppo_station.evaluate(params, config, wind.truth, wind.earlier, launches, 10)
    np.testing.assert_allclose(res["score"], direct, atol=1e-6)


def test_repeat_holds_a_fleet_action(wind):
    task = short("area_coverage")
    policy = lambda obs: jnp.sin(1e3 * jnp.sum(obs, axis=1))
    once, held = evaluate(task, wind, policy, seeds=2), evaluate(task, wind, policy, seeds=2, repeat=6)
    same(once, evaluate(task, wind, policy, seeds=2, repeat=1))
    assert not np.array_equal(once["score"], held["score"])


def test_a_station_fleet_takes_drift_and_policy_functions(wind):
    task = short("station_keeping", n_balloons=3)
    drift = evaluate(task, wind, "drift", seeds=2)
    same(drift, evaluate(task, wind, lambda obs: jnp.ones(3, int), seeds=2))
    alone = evaluate(short("station_keeping"), wind, "drift", seeds=2)
    assert np.all(drift["score"] >= alone["score"])


# --- splits ---------------------------------------------------------------------------------------------------------------


def test_split_records_default_to_the_environment_variable(mini):
    by_default = evaluate_split(short("station_keeping"), "drift")
    same(by_default, evaluate_split(short("station_keeping"), "drift", records=mini))
    assert by_default["seed"].tolist() == MINI.seeds


def served(records, monkeypatch, serve):
    """Records missing from `records`, on a hub that answers with serve(source file, its place)"""
    asked = []

    def download(repo, name, repo_type, revision, local_dir):
        asked.append((repo, name, repo_type, revision))
        place = Path(local_dir) / name
        place.parent.mkdir(parents=True, exist_ok=True)
        serve(records / name, place)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    return asked


def test_a_splits_missing_records_are_downloaded_and_checked(mini, records, tmp_path, monkeypatch):
    monkeypatch.setattr(splits, "RECORD_SHA256", {w.file: splits.sha256_file(mini / w.file) for w in MINI.windows})
    monkeypatch.setenv("BALLOONGYM_RECORDS", str(tmp_path))
    task, first = short("station_keeping"), MINI.windows[0].file

    served(records, monkeypatch, lambda source, place: place.write_bytes(source.read_bytes()[:-1]))
    with pytest.raises(OSError, match="corrupted"):
        evaluate_split(task, "drift")
    assert not (tmp_path / MINI.folder / first).exists()

    asked = served(records, monkeypatch, lambda source, place: place.write_bytes(source.read_bytes()))
    same(evaluate_split(task, "drift"), evaluate_split(task, "drift", records=mini))
    assert asked == [(splits.HUB, f"{MINI.folder}/{w.file}", "dataset", splits.HUB_REVISION) for w in MINI.windows]
    evaluate_split(task, "drift")
    assert len(asked) == 2  # kept

    (tmp_path / MINI.folder / first).write_bytes(b"another record")
    with pytest.raises(ValueError, match="not the published record"):
        evaluate_split(task, "drift")


def test_records_that_cannot_be_had_are_explained(records, tmp_path, monkeypatch):
    def offline(source, place):
        raise ConnectionError("no network")

    monkeypatch.setenv("BALLOONGYM_RECORDS", str(tmp_path))
    served(records, monkeypatch, offline)
    with pytest.raises(FileNotFoundError, match="BALLOONGYM_RECORDS"):
        evaluate_split("area_coverage", "drift")
    with pytest.raises(FileNotFoundError, match="records="):
        evaluate_split("area_coverage", "drift", records=tmp_path)


@pytest.mark.parametrize("mission", ["station_keeping", "area_coverage"])
def test_the_powered_balloon_flies_each_windows_own_day(mini, mission, tmp_path):
    evaluate_split(short(mission, physics="powered"), "drift", out=tmp_path / "p.json")
    assert [r["day_of_year"] for r in provenance.read(tmp_path / "p.json")["records"]] == [16.0, 47.0]
    evaluate_split(short(mission, physics="powered", day_of_year=181.0), "drift", out=tmp_path / "q.json")
    assert [r["day_of_year"] for r in provenance.read(tmp_path / "q.json")["records"]] == [181.0, 181.0]


@pytest.mark.parametrize("mission,controller", [(m, c) for m, names in PUBLISHED.items() for c in names])
def test_published_policies_fly_the_powered_balloon(wind, mission, controller):
    params = pretrained(mission, controller)
    with pytest.raises(ValueError, match="physics_features=False"):
        evaluate(short(mission, physics="powered"), wind, controller, seeds=1, params=params)
    res = evaluate(short(mission, physics="powered", physics_features=False), wind, controller, seeds=1, params=params)
    assert np.isfinite(res["score"]).all() and "failed" in res


def test_the_script_scores_policies_on_a_split(mini, tmp_path, capsys):
    path = save_policy(tmp_path / "mine.npz", pretrained("area_coverage", "ppo"))
    cli.main(["area_coverage", "ppo", "--params", str(path), "--out", str(tmp_path / "out")])
    assert "4 launches" in capsys.readouterr().out
    (out,) = (tmp_path / "out").iterdir()
    assert provenance.read(out)["label"] == "reference"


# --- comparison -------------------------------------------------------------------------------------------------------------


def test_compare_pairs_launches_whatever_their_order(wind):
    task = short("station_keeping")
    a, b = evaluate(task, wind, lambda obs: jnp.array(0), seeds=6), evaluate(task, wind, "drift", seeds=[5, 4, 3, 2, 1, 0])
    c = compare(a, b)
    assert set(c) == {"mean", "low", "high", "n"} and c["n"] == 6 and c["low"] <= c["mean"] <= c["high"]
    assert c["mean"] == pytest.approx(np.mean(a["score"] - b["score"][::-1]))


def test_compare_refuses_other_launches(wind):
    task = short("station_keeping")
    a = evaluate(task, wind, "drift", seeds=4)
    with pytest.raises(ValueError, match="different launches"):
        compare(a, evaluate(task, wind, "drift", seeds=3))
    with pytest.raises(ValueError, match="different launches"):
        compare(a, {**a, "start_hours": a["start_hours"] + 6.0})
    with pytest.raises(ValueError, match="twice"):
        compare(a, evaluate(task, wind, "drift", seeds=[0, 0]))


def test_compare_reads_provenance_files(mini, tmp_path):
    task = short("station_keeping")
    a = evaluate_split(task, lambda obs: jnp.array(0), out=tmp_path / "a.json")
    b = evaluate_split(task, "drift", out=tmp_path / "b.json")
    assert compare(tmp_path / "a.json", tmp_path / "b.json") == compare(a, b) == compare(a, tmp_path / "b.json")


# --- trainers ---------------------------------------------------------------------------------------------------------------


def test_published_settings():
    assert (SETUP_C.layers, SETUP_C.hidden, SETUP_C.learning_rate) == (3, 256, 5e-5)
    assert (STATION_PPO.learning_rate, STATION_PPO.entropy_coef, STATION_PPO.repeat) == (1e-3, 0.03, 10)


TINY_PPO = PPOConfig(envs=4, rollout=20, minibatches=2, hidden=16, repeat=2)
TINY_QR = QRConfig(layers=2, hidden=16, envs=4, warmup=8, replay=1000, batch=8)


def _train(learner, wind, reward=None):
    if learner == "station_ppo":
        return train_station_ppo(make_task("station_keeping", n_moves=40), wind, TINY_PPO, steps=80, eval_every=40, train_missions=4,
                                 valid_missions=2, reward=reward, **QUIET)
    if learner == "qrdqn":
        return train_qrdqn(make_task("station_keeping", n_moves=40), wind, TINY_QR, steps=40, chunk=10, eval_every=20, train_missions=4,
                           valid_missions=2, reward=reward, **QUIET)
    return train_fleet(short("area_coverage").build(), wind, config=dataclasses.replace(FLEET_RL, envs=2), iterations=2, eval_every=1,
                       train_missions=4, valid_missions=2, reward=reward, **QUIET)


@pytest.mark.parametrize("learner", ["qrdqn", "station_ppo", "area_coverage"])
def test_a_trainer_takes_a_reward_and_its_policy_is_scored(wind, learner, tmp_path):
    (params, curve), (other, paid) = _train(learner, wind), _train(learner, wind, reward=lambda info: jnp.asarray(-1.0))
    assert any(not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(params), jax.tree.leaves(other)))
    if learner != "area_coverage":
        assert curve[-1]["reward"] >= 0.0 > paid[-1]["reward"]
    validated = [v for row in paid for k, v in row.items() if k.startswith("validation_") and k != "validation_by_launch"]
    assert validated and all(0.0 <= v <= 1.0 for v in validated)  # the score, not the reward
    mission = "area_coverage" if learner == "area_coverage" else "station_keeping"
    controller = "qrdqn" if learner == "qrdqn" else "ppo"
    res = evaluate(short(mission), wind, controller, seeds=1, params=load_policy(save_policy(tmp_path / "p.npz", params)))
    assert 0.0 <= res["score"][0] <= 1.0


def test_an_interrupted_station_ppo_run_continues_exactly(wind, tmp_path):
    task, state = make_task("station_keeping", n_moves=40), tmp_path / "state.pkl"
    kw = {"steps": 120, "eval_every": 40, "train_missions": 4, "valid_missions": 2}
    whole, curve = train_station_ppo(task, wind, TINY_PPO, **kw, **QUIET)

    def stop(row):
        if row["vector_steps"] == 80:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train_station_ppo(task, wind, TINY_PPO, log=stop, state_path=state, **kw)
    logged = []
    resumed, again = train_station_ppo(task, wind, TINY_PPO, log=logged.append, state_path=state, **kw)
    jax.tree.map(np.testing.assert_array_equal, whole, resumed)
    drop = lambda rows: [{k: v for k, v in r.items() if k != "minutes"} for r in rows]
    assert drop(curve) == drop(again) == drop(logged)


def test_trainers_refuse_what_they_cannot_fly(wind):
    with pytest.raises(ValueError, match="one kinematic"):
        train_station_ppo(make_task("station_keeping", n_balloons=2), wind)
    with pytest.raises(ValueError, match="one station-keeping balloon"):
        train_qrdqn(make_task("station_keeping", n_balloons=2), wind)
