"""The fleet-task transfer: its environment against the pilot and the scorer, training, the CLI, the test evaluator
and the summary, on small synthetic winds and constructed rows."""

import csv
import dataclasses
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from balloongym import records
from balloongym import wind as winds
from balloongym.sim import rl
from scripts import mission_pilot as pilot
from scripts import transfer_eval as te
from scripts import transfer_fleet_eval as fe
from scripts import transfer_fleet_summary as fs
from scripts import transfer_fleet_train as ft


@pytest.fixture(scope="module")
def wind():
    return winds.synthetic(seed=3, hours=120, step_hours=6, levels=18, resolution_deg=10.0, lat=(-30.0, 30.0))


@pytest.mark.parametrize("task", ft.TASKS)
def test_drift_flies_the_pilots_tracks_and_the_reward_sums_to_the_score(task, wind):
    m = ft.Mission(task)
    launches, drawn = ft.draw_launches(m, wind, [0, 1, 2, 3])
    values, lat, lon = ft.make_evaluate(m)(None, wind.truth, wind.earlier, launches)
    assert lat.shape == (4, m.samples, m.cfg.n_balloons)
    hours = m.step_hours * np.arange(1, m.samples + 1)
    for i, launch in enumerate(drawn):
        flight = pilot.fly(task, "drift", m.cfg, wind, launch)
        np.testing.assert_array_equal(np.asarray(lat[i]), flight["lat"])
        np.testing.assert_array_equal(np.asarray(lon[i]), flight["lon"])
        np.testing.assert_allclose(flight["hours"], hours)
        ref = pilot.score(task, m.cfg, launch, flight)
        for k in ft.METRICS[task]:
            assert float(values[k][i]) == pytest.approx(ref[k], abs=1e-5)
    np.testing.assert_allclose(values["return"], values[ft.HEADLINE[task]], atol=1e-5)


@pytest.mark.parametrize("task", ft.TASKS)
def test_any_policy_is_scored_like_mission_scores(task, wind):
    m = ft.Mission(task)
    env = ft.make_env(m)
    launches, drawn = ft.draw_launches(m, wind, [5, 6])
    params = rl.init_params(jax.random.key(1), env.obs_size(18), ft.FLEET_RL)
    params["pi"][-1]["w"] = params["pi"][-1]["w"] * 300.0  # a policy that actually climbs and sinks
    values, lat, lon = ft.make_evaluate(m)(params, wind.truth, wind.earlier, launches)
    hours = m.step_hours * np.arange(1, m.samples + 1)
    for i, launch in enumerate(drawn):
        ref = pilot.score(task, m.cfg, launch, {"lat": np.asarray(lat[i], float), "lon": np.asarray(lon[i], float), "hours": hours})
        assert float(values[ft.HEADLINE[task]][i]) == pytest.approx(ref[ft.HEADLINE[task]], abs=1e-5)
    obs, _ = env.reset(wind.truth, wind.earlier, ft.take(launches, 0))
    assert obs.shape == (m.cfg.n_balloons, env.obs_size(18)) and bool(jnp.isfinite(obs).all())


def test_belief_takes_the_fleets_readings(wind):
    m = ft.Mission("area")
    env = ft.make_env(m)
    launches, _ = ft.draw_launches(m, wind, [0])
    launch = ft.take(launches, 0)
    _, s = env.reset(wind.truth, wind.earlier, launch)
    assert int(s.count) == m.cfg.n_balloons
    for _ in range(13):
        _, s, reward, _ = env.advance(wind.truth, wind.earlier, launch, s, jnp.zeros(m.cfg.n_balloons))
        assert 0 <= float(reward) <= 1
    assert int(s.count) == 14 * m.cfg.n_balloons and int(s.move) == 13
    assert float(s.hours.max()) == pytest.approx(float(launch.start.hours[0]) + 13 * m.decide_hours, abs=1e-3)  # float32 time steps


def test_training_selects_on_validation_and_saves(wind, tmp_path):
    m = ft.Mission("targets")
    other = winds.synthetic(seed=4, hours=120, step_hours=6, levels=18, resolution_deg=10.0, lat=(-30.0, 30.0))
    training = [(w, ft.draw_launches(m, w, range(100_000 + 8 * i, 100_008 + 8 * i))[0]) for i, w in enumerate((wind, other))]
    validation = [(other, ft.draw_launches(m, other, range(200_000, 200_003))[0])]
    saved = {}
    config = dataclasses.replace(ft.FLEET_RL, envs=4)
    best, curve = ft.train_fleet(m, training, validation, config, seed=2, iterations=5, eval_every=2, log=lambda _: None,
                                 checkpoint=lambda name, p: saved.__setitem__(name, p))
    assert [r["iteration"] for r in curve] == [1, 2, 3, 4, 5]
    assert [("validation_visit_fraction" in r) for r in curve] == [False, True, False, True, True]
    assert {r["record_index"] for r in curve[:2]} == {0, 1}  # one cycle visits every window
    assert set(saved) == {"best", "last"} and saved["best"] is best
    scored = [r for r in curve if "validation_by_launch" in r]
    assert max(r["validation_visit_fraction"] for r in scored) == pytest.approx(
        float(ft.make_evaluate(m)(best, other.truth, other.earlier, validation[0][1])[0]["visit_fraction"].mean()))
    ft.save_params(tmp_path / "p.npz", best)
    back = ft.load_params(tmp_path / "p.npz")
    assert all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(back), jax.tree.leaves(best)))
    with pytest.raises(ValueError, match="not a fleet policy"):
        fe.load_policy(str(tmp_path / "p.npz"), ft.make_env(ft.Mission("area")).obs_size(18))


def write_record(path, seed, start_time, hours=240.0, resolution=1.0, lat=25.0):
    """A record in ERA5's layout (latitude north to south, altitude top down, hour 0 its first frame)"""
    w = winds.synthetic(seed=seed, hours=hours, step_hours=6.0, levels=18, resolution_deg=resolution, lat=(-lat, lat))
    t = w.truth
    uv = np.asarray(t.uv)[:, ::-1, ::-1, :-1]
    np.savez(path, u=uv[..., 0], v=uv[..., 1], hours=np.asarray(t.hours, float), altitude_km=np.asarray(t.altitude_km)[::-1],
             latitude=np.asarray(t.lat)[::-1], longitude=np.asarray(t.lon)[:-1], start_time=np.array(start_time), source="ERA5")


def test_cli_trains_on_global_records_and_refuses_reserved_years(tmp_path):
    train, valid = tmp_path / "era5_2019.npz", tmp_path / "era5_2021.npz"
    write_record(train, 1, "2019-07-16T00:00:00", hours=96.0)
    write_record(valid, 2, "2021-07-16T00:00:00", hours=96.0)
    out = tmp_path / "run"
    ft.main(["--task", "area", "--source", "limited", "--seed", "1", "--out", str(out), "--train", str(train), "--valid", str(valid),
             "--iterations", "2", "--envs", "4", "--eval-every", "1", "--train-missions", "6", "--valid-missions", "3"])
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["task"] == "area" and manifest["sigma_ms"] == 3.2 and manifest["headline"] == "coverage"
    assert manifest["valid"][0]["launch_seeds"] == [200_000, 200_001, 200_002]
    trained = json.loads((out / "trained.json").read_text())
    assert trained["iterations"] == 2 and trained["episodes"] == 8 and (out / "params_best.npz").exists()
    with pytest.raises(SystemExit):  # 2021 in training
        ft.main(["--task", "area", "--source", "x", "--seed", "1", "--out", str(tmp_path / "bad"), "--train", str(valid),
                 "--valid", str(train)])


def test_evaluator_writes_policies_and_baselines_on_the_test_launches(tmp_path, monkeypatch):
    monkeypatch.setattr(te, "LAUNCHES_PER_MONTH", 2)
    write_record(tmp_path / "m1.npz", 7, "2022-01-16T00:00:00", resolution=10.0, lat=30.0)
    hours = np.arange(0.0, 241.0, 6.0)
    seeds = te.month_seeds(1)
    manifest = {"source": "synthetic", "grid_deg": 10.0, "step_hours": 6.0, "altitude_km": np.load(tmp_path / "m1.npz")["altitude_km"].tolist(),
                "segments": [{"file": "m1.npz", "start_time": "2022-01-16T00:00:00", "year": 2022, "month": 1, "launch_seeds": seeds,
                              "start_hours": [records.start_hours(s, 48.0, hours) for s in seeds]}]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    m = ft.Mission("targets")
    ft.save_params(tmp_path / "p.npz", rl.init_params(jax.random.key(0), ft.make_env(m).obs_size(18), ft.FLEET_RL))
    out = tmp_path / "rows" / "x.jsonl"
    counts = fe.run("targets", str(tmp_path / "manifest.json"), {"gp-s1": str(tmp_path / "p.npz")}, str(out), baselines=True,
                    log=lambda _: None)
    assert counts["rows"] == 6 and counts["launches_with_reward_gap"] == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["policy"] for r in rows] == ["gp-s1", "gp-s1", "drift", "drift", "steer", "steer"]
    launch = ("launch_seed", "start_hours", "start_time", "region_lat", "region_lon")
    assert [{k: r[k] for k in launch} for r in rows[:2]] == [{k: r[k] for k in launch} for r in rows[4:]]
    assert all(r["headline"] == "visit_fraction" and set(ft.METRICS["targets"]) <= set(r) for r in rows)
    with pytest.raises(ValueError, match="name the baselines"):
        fe.run("targets", str(tmp_path / "manifest.json"), {"steer": str(tmp_path / "p.npz")}, str(tmp_path / "y.jsonl"))


def make_rows(task, policies, value):
    """Rows for 384 launches: policy p scores value(p, launch) on the headline and half of it on the other metrics"""
    rows = []
    for policy in policies:
        for seed in range(384):
            v = value(policy, seed)
            rows.append({"task": task, "policy": policy, "kind": "x", "params": None if policy in fs.BASELINES else f"runs/{policy}.npz",
                         "source": "era5", "grid_deg": 1.0, "step_hours": 6.0, "file": f"m{seed // 32 + 1}.npz", "year": 2022,
                         "month": seed // 32 + 1, "launch": seed % 32, "launch_seed": seed, "start_hours": 24.0, "start_time": f"t{seed}",
                         "region_lat": 1.0, "region_lon": 2.0, "n_balloons": 4, "sigma_ms": 3.2, "headline": fs.HEADLINE[task],
                         "failed": 0, **{k: v if k == fs.HEADLINE[task] else v / 2 for k in fs.METRICS[task]}})
    return rows


def write(folder, name, rows):
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_summary_pairs_sources_with_tuned_and_steer(tmp_path):
    rows = tmp_path / "rows"
    seeds = lambda s: [f"{s}-s{k}" for k in range(1, 6)]
    write(rows, "tuned", make_rows("area", seeds("tuned"), lambda p, i: 0.20 + 0.01 * (int(p[-1]) - 3) + 0.1 * (i % 2)))
    write(rows, "gp", make_rows("area", seeds("gp"), lambda p, i: 0.15 + 0.01 * (int(p[-1]) - 3) + 0.1 * (i % 2)))
    write(rows, "baselines", make_rows("area", fs.BASELINES, lambda p, i: (0.05 if p == "drift" else 0.12) + 0.1 * (i % 2)))
    text = fs.run(rows, tmp_path / "out", draws=500)
    assert "Partial: missing limited, archive, original" in text
    with (tmp_path / "out" / "table.csv").open() as f:
        by = {x["name"]: x for x in csv.DictReader(f)}
    assert float(by["tuned"]["headline"]) == pytest.approx(0.25) and float(by["tuned"]["overlap"]) == pytest.approx(0.125)
    assert float(by["gp"]["diff_vs_tuned"]) == pytest.approx(-0.05)
    assert float(by["gp"]["diff_vs_tuned_low"]) == pytest.approx(-0.05)  # paired seeds and launches: no spread
    assert float(by["steer"]["diff_vs_tuned"]) == pytest.approx(-0.08) and float(by["tuned"]["diff_vs_steer"]) == pytest.approx(0.08)
    assert by["archive"]["status"] == "missing" and by["drift"]["kind"] == "baseline"
    write(tmp_path / "bad", "gp", make_rows("area", seeds("gp"), lambda p, i: 0.1))
    write(tmp_path / "bad", "tuned", make_rows("targets", seeds("tuned"), lambda p, i: 0.1))
    with pytest.raises(ValueError, match="task"):
        fs.run(tmp_path / "bad", tmp_path / "out2")


@pytest.mark.parametrize("task", ft.TASKS)
def test_target_action_heads_for_its_altitude_and_is_scored_like_mission_scores(task, wind):
    m = ft.Mission(task, action="target").check()
    levels = wind.truth.altitude_km
    lo, hi = float(levels[0]), float(levels[-1])
    alt = jnp.array([lo, hi, (lo + hi) / 2])
    r = ft.rate(m, jnp.array([10.0, -10.0, 0.0]), alt, levels)  # top, bottom, the middle
    np.testing.assert_allclose(np.asarray(r), [m.rate_cap, -m.rate_cap, 0.0], atol=1e-6)
    launches, drawn = ft.draw_launches(m, wind, [7, 8])
    params = rl.init_params(jax.random.key(2), ft.make_env(m).obs_size(18), ft.FLEET_RL)
    params["pi"][-1]["w"] = params["pi"][-1]["w"] * 300.0
    values, lat, lon = ft.make_evaluate(m)(params, wind.truth, wind.earlier, launches)
    hours = m.step_hours * np.arange(1, m.samples + 1)
    for i, launch in enumerate(drawn):
        ref = pilot.score(task, m.cfg, launch, {"lat": np.asarray(lat[i], float), "lon": np.asarray(lon[i], float), "hours": hours})
        assert float(values[ft.HEADLINE[task]][i]) == pytest.approx(ref[ft.HEADLINE[task]], abs=1e-5)


def test_drift_features_point_where_the_forecast_carries_each_level(wind):
    base, m = ft.Mission("targets"), ft.Mission("targets", features="drift")
    launches, _ = ft.draw_launches(m, wind, [9])
    launch = ft.take(launches, 0)
    obs0, _ = ft.make_env(base).reset(wind.truth, wind.earlier, launch)
    obs, s = ft.make_env(m).reset(wind.truth, wind.earlier, launch)
    assert obs.shape[1] == ft.make_env(m).obs_size(18) == obs0.shape[1] + 18 * 2 * 2
    np.testing.assert_array_equal(np.asarray(obs[:, : obs0.shape[1] - 6 * m.cfg.n_sites]), np.asarray(obs0[:, : obs0.shape[1] - 6 * m.cfg.n_sites]))
    # balloon 0 at level 3 for 12 h in half-hour steps of the forecast, as the simulator flies it
    b = jax.tree.map(lambda a: a[0], s.balloons)
    x = b._replace(altitude_km=wind.earlier.altitude_km[3])
    for _ in range(24):
        x = pilot.clip(wind.earlier, pilot.step(wind.earlier, x, jnp.float32(0.0), 0.5))
    want = rl._offset(b.lat, b.lon, x.lat, x.lon) / m.cfg.region_radius_km
    got = np.asarray(obs[0, obs0.shape[1] - 6 * m.cfg.n_sites:][: 18 * 4]).reshape(18, 2, 2)[3, 1]
    np.testing.assert_allclose(got, np.asarray(want), atol=1e-4)
