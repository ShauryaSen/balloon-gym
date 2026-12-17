"""Wind sources (a record, a pool, a generator) and the belief's kernel fitted to whatever wind is flown."""

import importlib.util
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import balloongym
from balloongym import benchmark, kernels, sources
from balloongym import wind as winds
from balloongym.env import MEASURED_KERNEL, station_config
from balloongym.sim import wind as sim_wind
from balloongym.tasks import make_task

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"  # the repo's own fitting scripts


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("BALLOONGYM_CACHE", str(tmp_path / "cache"))


def _save(w: winds.Wind, path, forecast=True) -> None:
    t, e = w.truth, w.earlier
    out = {"u": np.asarray(t.uv[..., :-1, 0]), "v": np.asarray(t.uv[..., :-1, 1]), "hours": np.asarray(t.hours),
           "altitude_km": np.asarray(t.altitude_km), "latitude": np.asarray(t.lat), "longitude": np.asarray(t.lon[:-1])}
    if forecast:
        out.update(forecast_u=np.asarray(e.uv[..., :-1, 0]), forecast_v=np.asarray(e.uv[..., :-1, 1]))
    np.savez(path, **out)


def _script(name: str):
    """One of the repo's scripts, importing the simulator under its own name (balloon_sim) from balloongym's copy"""
    path = SCRIPTS / f"{name}.py"
    if not path.exists():
        pytest.skip(f"{path} is not in this checkout")
    sys.modules.setdefault("balloon_sim", balloongym.sim)
    sys.modules.setdefault("balloon_sim.wind", sim_wind)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def wind():
    """2 degrees, as ERA5 records are, so the original scripts' grid assumption holds"""
    return winds.synthetic(seed=3, resolution_deg=2.0, levels=6)


# --- the fits are the repo's scripts ---------------------------------------------------------------------------------


def test_the_station_fit_is_the_measured_kernel_scripts(wind, tmp_path):
    _save(wind, tmp_path / "w.npz")
    original = _script("measure_error_covariance").measure(str(tmp_path / "w.npz"))
    ours = kernels.measure(wind)
    for k in ("east", "north", "time", "east_km", "north_km", "hours", "levels_km"):
        assert np.allclose(ours[k], original[k], atol=1e-5), k
    assert np.allclose([c for row in ours["up"] for _, c in row], [c for row in original["up"] for _, c in row], atol=1e-5)

    fit = _script("fit_measured_kernel")
    (tmp_path / "measured.json").write_text(json.dumps([original]))
    sys.argv = ["fit", str(tmp_path / "measured.json"), "--out", str(tmp_path / "theirs.json")]
    fit.main()
    theirs, mine = json.loads((tmp_path / "theirs.json").read_text()), json.loads(Path(kernels.station_kernel(wind)).read_text())
    for k in ("nu", "east_km", "north_km", "hours"):
        assert mine[k] == pytest.approx(theirs[k], rel=1e-6), k
    assert np.allclose(mine["level_matrix"], theirs["level_matrix"], atol=1e-6)


def test_the_fleet_fit_is_fit_kernel(wind, tmp_path):
    _save(wind, tmp_path / "w.npz", forecast=False)
    theirs = _script("fit_kernel").fit(str(tmp_path / "w.npz"), stale_hours=24.0, lat_band=(20.0, 50.0))
    ours = kernels.fit_belief(wind, (20.0, 50.0))
    for k in ("sigma", "horizontal_km", "altitude_km", "hours"):
        assert ours[k] == pytest.approx(theirs[k], rel=1e-4), k


def test_a_fit_finds_the_synthetic_fields_own_lengths(wind):
    """The synthetic field is built correlated over about 1,000 km, 1.5 km and 24 h"""
    fit = kernels.fit_belief(wind, (20.0, 50.0))
    assert 500 < fit["horizontal_km"] < 2000 and 1.0 < fit["altitude_km"] < 3.0 and 12 < fit["hours"] < 40


# --- choosing a kernel ---------------------------------------------------------------------------------------------


def test_default_changes_nothing_and_fit_is_used_everywhere(wind):
    task = make_task("station_keeping", n_moves=20)
    assert kernels.fit_task(task, wind) is task and station_config(task, wind).kernel.east_km == json.loads(Path(MEASURED_KERNEL).read_text())["east_km"]
    fitted = kernels.fit_task(task, wind, "fit")
    assert fitted.kernel and float(station_config(fitted, wind).kernel.east_km) == json.loads(Path(fitted.kernel).read_text())["east_km"]
    env = gym.make("BalloonGym/StationKeeping-v0", wind=wind, kernel="fit", task_kwargs={"n_moves": 20}).unwrapped
    assert env.task.kernel == fitted.kernel and env.core.config.kernel.east_km == station_config(fitted, wind).kernel.east_km
    out = benchmark.evaluate(fitted, wind, "mpc", seeds=[0])  # the reference MPC plans with it too
    assert 0.0 <= out["value"][0] <= 1.0


def test_a_fleet_fit_sets_the_error_unless_a_size_is_chosen(wind):
    env = gym.make("BalloonGym/Reach-v0", wind=wind, kernel="fit", task_kwargs={"distance_km": 1000.0}).unwrapped
    fit = kernels.fit_belief(wind, (20.0, 50.0))
    assert env.task.belief.horizontal_km == pytest.approx(fit["horizontal_km"]) and env.task.belief.sigma == pytest.approx(fit["sigma"])
    kept = gym.make("BalloonGym/Reach-v0", wind=wind, kernel="fit", sigma_ms=1.0, task_kwargs={"distance_km": 1000.0}).unwrapped
    assert kept.task.belief.sigma == 1.0 and kept.task.belief.hours == pytest.approx(fit["hours"])
    with pytest.raises(ValueError):
        gym.make("BalloonGym/Reach-v0", wind=wind, kernel="nope")


# --- wind sources ----------------------------------------------------------------------------------------------------


def test_arrays_read_as_the_file_does(wind, tmp_path):
    _save(wind, tmp_path / "w.npz")
    a, b = winds.load(str(tmp_path / "w.npz")), winds.from_arrays(dict(np.load(tmp_path / "w.npz")))
    for x, y in zip(a.truth + a.earlier, b.truth + b.earlier):
        assert np.array_equal(np.asarray(x), np.asarray(y))


def _small(i):
    return winds.synthetic(seed=i, resolution_deg=5.0, levels=6)


def test_a_generator_moves_on_every_few_episodes_and_is_reproducible():
    gen = sources.Generator(_small)
    env = gym.make("BalloonGym/Reach-v0", wind=gen, wind_every=2, task_kwargs={"distance_km": 1000.0, "n_moves": 3}).unwrapped
    seen = []
    for i in range(5):
        env.reset(seed=i)
        seen.append(np.asarray(env.wind.truth.uv[0, 0, 4, 4]).tolist())
    assert seen[0] == seen[1] != seen[2] == seen[3] != seen[4]
    assert seen[2] == np.asarray(_small(1).truth.uv[0, 0, 4, 4]).tolist()  # chunk 1 is sample(1)
    assert seen[0] == np.asarray(_small(0).truth.uv[0, 0, 4, 4]).tolist()


def test_a_generator_may_return_a_records_arrays(tmp_path):
    def sample(i):
        _save(_small(i), tmp_path / f"{i}.npz")
        return dict(np.load(tmp_path / f"{i}.npz"))

    env = gym.make("BalloonGym/StationKeeping-v0", wind=sources.Generator(sample), wind_every=1, task_kwargs={"n_moves": 5})
    for i in range(3):
        env.reset(seed=i)
        env.step(env.action_space.sample())


def test_every_wind_of_a_source_has_one_grid():
    gen = sources.Generator(lambda i: winds.synthetic(seed=i, resolution_deg=5.0, levels=6 + i))
    with pytest.raises(ValueError, match="grid"):
        gen.next()


def test_a_pool_of_records_is_flown_in_turn(tmp_path):
    paths = []
    for i in range(3):
        _save(_small(i), tmp_path / f"{i}.npz")
        paths.append(str(tmp_path / f"{i}.npz"))
    env = gym.make("BalloonGym/Reach-v0", wind=paths, wind_every=1, task_kwargs={"distance_km": 1000.0, "n_moves": 3}).unwrapped
    firsts = set()
    for i in range(3):
        env.reset(seed=i)
        firsts.add(float(env.wind.truth.uv[0, 0, 4, 4, 0]))
    assert len(firsts) == 3  # each record once


def test_the_vector_env_moves_the_whole_batch_to_the_next_wind():
    envs = gym.make_vec("BalloonGym/Reach-v0", num_envs=3, vectorization_mode="vector_entry_point", wind=sources.Generator(_small),
                        wind_every=1, task_kwargs={"distance_km": 1000.0, "n_moves": 4})
    envs.reset(seed=0)
    single = envs.unwrapped.single
    before = np.asarray(single.wind.truth.uv[0, 0, 4, 4]).tolist()
    for _ in range(12):
        obs, reward, *_ = envs.step(envs.action_space.sample())
        assert envs.observation_space.contains(obs) and np.isfinite(reward).all()
    assert np.asarray(single.wind.truth.uv[0, 0, 4, 4]).tolist() != before


# --- random baseline winds -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(winds.RANDOM))
def test_a_random_wind_is_seeded_sized_and_flies(kind):
    a, b = winds.random_field(kind, seed=4, resolution_deg=5.0, levels=6), winds.random_field(kind, seed=4, resolution_deg=5.0, levels=6)
    assert np.array_equal(np.asarray(a.truth.uv), np.asarray(b.truth.uv))
    zero = np.asarray(winds.random_field(kind, seed=4, resolution_deg=5.0, levels=6, mean="zero").truth.uv)
    assert np.sqrt(np.mean(zero[..., :-1, :] ** 2)) == pytest.approx(6.0, rel=0.05)
    env = gym.make("BalloonGym/Reach-v0", wind=kind, task_kwargs={"distance_km": 1000.0, "n_moves": 3})
    env.reset(seed=0)
    env.step(env.action_space.sample())
    gen = sources.random_generator(kind, resolution_deg=5.0, levels=6)
    assert not np.array_equal(np.asarray(gen.first().truth.uv), np.asarray(gen.next().truth.uv))


def test_a_gp_wind_takes_the_kernel_asked_for():
    """Refitting a gp wind's day-old error finds a longer reach sideways when the field is drawn with one"""
    short = kernels.fit_belief(winds.random_field("gp", seed=0, mean="zero"), (-50.0, 50.0))
    long = kernels.fit_belief(winds.random_field("gp", seed=0, mean="zero", horizontal_km=2000.0), (-50.0, 50.0))
    assert long["horizontal_km"] > 1.5 * short["horizontal_km"]
