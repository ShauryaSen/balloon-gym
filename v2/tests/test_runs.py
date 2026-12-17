"""What the Unicorn runs rest on: launches at their own times, the ERA5 record builder, the job plan."""

import datetime as dt

import numpy as np
import pytest

from balloongym import benchmark, era5, protocol, records
from balloongym import wind as winds
from balloongym.env import missions_for
from balloongym.sim.degrade import pressure_pa
from balloongym.tasks import make_task


@pytest.fixture(scope="module")
def wind():
    return winds.synthetic(seed=1, resolution_deg=5.0, levels=6)


# --- start times ---------------------------------------------------------------------------------------------------


def test_start_hours_are_fixed_by_the_seed_and_inside_the_window():
    hours = np.arange(0.0, 768.0, 1.0)
    lo, hi = records.start_window(48.0, hours)
    assert (lo, hi) == (24.0, 767.0 - 48.0 - 12.0)
    starts = [records.start_hours(s, 48.0, hours) for s in range(200)]
    assert starts == [records.start_hours(s, 48.0, hours) for s in range(200)]
    assert min(starts) >= lo and max(starts) <= hi
    assert len(set(starts)) > 150  # spread over the month, not bunched
    assert all(s == int(s) for s in starts)  # on a frame


def test_a_short_record_drops_the_history_then_refuses():
    hours = np.arange(0.0, 160.0, 3.0)
    assert records.start_window(150.0, hours) == (0.0, 9.0)  # last frame 159 h
    with pytest.raises(ValueError):
        records.start_window(200.0, hours)


@pytest.mark.parametrize("name", ["reach", "station_keeping"])
def test_launches_start_at_their_own_times(wind, name):
    task = make_task(name, **({"distance_km": 1000.0} if name == "reach" else {}))
    m = missions_for(task, wind, [0, 1, 2])
    starts = np.asarray(m.start.hours if name == "station_keeping" else m.starts.hours[:, 0])
    expected = [records.start_hours(s, task.episode_hours, np.asarray(wind.truth.hours)) for s in [0, 1, 2]]
    assert np.allclose(starts, expected)
    zero = missions_for(make_task(name, starts="zero", **({"distance_km": 1000.0} if name == "reach" else {})), wind, [0, 1])
    assert np.allclose(np.asarray(zero.start.hours if name == "station_keeping" else zero.starts.hours), 0.0)


def test_greedy_flies_and_reports_its_start(wind):
    task = make_task("max_distance", n_moves=6)
    out = benchmark.evaluate(task, wind, "greedy", seeds=[0])
    assert benchmark.greedy(task).planner.horizon == 1
    assert benchmark.greedy(make_task("station_keeping")).planner.horizon == 60
    assert out["start_hours"][0] == records.start_hours(0, task.episode_hours, np.asarray(wind.truth.hours))
    assert np.isfinite(out["value"]).all()


# --- the record builder ------------------------------------------------------------------------------------------


def test_levels_are_the_simulators_band():
    z = np.array([era5.level_altitude_km(level) for level in era5.LEVELS])
    assert z[0] == pytest.approx(20.22, abs=0.01) and z[-1] == pytest.approx(14.33, abs=0.01)
    assert np.all(np.diff(z) < 0)  # top-down, as ERA5 lists them
    assert float(pressure_pa(z[5])) == pytest.approx(era5.level_pressure_pa(era5.LEVELS[5]), rel=1e-6)
    assert era5.GLOBAL.levels == (49, 52, 55, 58, 61, 64)


def test_month_hours_keep_the_day_before():
    hours = era5.month_hours("2022-01")
    assert hours[0] == dt.datetime(2021, 12, 31, 0) and hours[-1] == dt.datetime(2022, 1, 31, 23)
    assert len(hours) == 24 * 32


def test_build_writes_records_the_simulator_reads(tmp_path):
    xr = pytest.importorskip("xarray")
    times = np.array([np.datetime64(h.isoformat(), "ns") for h in era5.month_hours("2021-02")])
    lat = np.arange(90.0, -90.01, -2.0)
    lon = np.arange(0.0, 360.0, 2.0)
    levels = np.arange(40, 70)
    rng = np.random.default_rng(0)
    shape = (times.size, levels.size, lat.size, lon.size)
    source = xr.Dataset({"u_component_of_wind": (("time", "hybrid", "latitude", "longitude"), rng.normal(size=shape).astype(np.float32)),
                         "v_component_of_wind": (("time", "hybrid", "latitude", "longitude"), rng.normal(size=shape).astype(np.float32))},
                        coords={"time": times, "hybrid": levels, "latitude": lat, "longitude": lon})
    paths = era5.build("2021-02", tmp_path, workers=2, log=lambda m: None, source=source)
    tropics, glob = (winds.load(str(p)) for p in paths)
    assert tropics.truth.uv.shape == (24 * 29, 18, 31, 181, 2)  # 181: the seam column load_record adds
    assert glob.truth.uv.shape == (8 * 29, 6, 81, 181, 2)
    assert float(tropics.truth.altitude_km[0]) == pytest.approx(14.33, abs=0.01)  # made ascending on loading
    # the value at a level, place and hour is the source's
    i_lat, i_lon = int(np.flatnonzero(lat == 10.0)[0]), int(np.flatnonzero(lon == 40.0)[0])
    want = source.u_component_of_wind.sel(hybrid=66).values[30, i_lat, i_lon]
    r = np.load(paths[0])
    assert r["u"][30, -1, int(np.flatnonzero(r["latitude"] == 10.0)[0]), int(np.flatnonzero(r["longitude"] == 40.0)[0])] == want
    assert "MISSING" not in era5.check(paths[1])


# --- the job plan ------------------------------------------------------------------------------------------------


def test_the_plan_pairs_training_with_evaluation_and_writes_nothing_twice():
    jobs = protocol.jobs(protocol.Run("runs/x"))
    outs = [j.args[j.args.index("--out") + 1] for j in jobs]
    assert len(outs) == len(set(outs))
    train = [j.name for j in jobs if j.phase == "train"]
    assert train == [j.name for j in jobs if j.phase == "learned" and j.name in set(train)]
    tuned = 3 * len(protocol.tuned())  # each tuned task's one-balloon, forecast-shift and fleet PPO, again
    assert len(train) == (4 + 3 + 3 + 3 * len(protocol.ABLATIONS) + tuned) * len(protocol.LEARNING_SEEDS)
    more = [j for j in jobs if j.phase == "learned" and j.name not in set(train)]  # learned_more: no training of their own
    ppo_more = 3 * 3 + 3 * 1 + 3 * 2  # one-balloon PPO; shift; fleet
    assert len(more) == (1 + ppo_more + (ppo_more if protocol.tuned() else 0)) * len(protocol.LEARNING_SEEDS)
    assert all(any(f"/{t}" in j.args[j.args.index("--params") + 1] for t in train) for j in more)  # policies the run trains
    refs = [j for j in jobs if j.phase == "reference"]
    every = 5 + 3 * 7  # every reference controller on every task: station keeping has 5, the fleet tasks 7
    fleets = 3 * (every + 4 * 3)  # the fleet in each month, with MPC in 3 more modes
    sizes = 2 * (every + 4 * 3)  # fleets of 2 and 8, with the cooperation modes
    months = len(protocol.YEAR_MONTHS) * every  # the rest of 2022
    per_launch = 3 * every + fleets + 3 * every + 3 * every + 3 * 7 + 2 * every + sizes + months  # + BLE, fleet+BLE, small error, steps
    assert len(refs) == per_launch * protocol.TEST_SEEDS
    assert all(j.resources.gpu for j in jobs if j.phase == "train")


def test_a_smoke_plan_is_small_and_flies_the_given_wind():
    jobs = protocol.jobs(protocol.Run("runs/smoke", ("--wind", "synthetic"), small=True), ("control",))
    assert all("--split" not in j.args for j in jobs)
    assert all("--wind" in j.args or any(a.startswith("control:synthetic") for a in j.args) for j in jobs)
    assert len([j for j in jobs if j.phase == "reference"]) == (5 + 3 * 7) * 2


def test_jobs_added_to_a_run_leave_its_listings_alone(tmp_path, monkeypatch, capsys):
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("submit", protocol.__file__.replace("balloongym/protocol.py", "scripts/submit.py"))
    submit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(submit)
    monkeypatch.setattr(submit, "ROOT", tmp_path)
    run = tmp_path / "runs" / "r"
    (run / "jobs").mkdir(parents=True)
    first = protocol.jobs(protocol.Run("runs/r"), ("control",))
    listing = "".join(j.command("/some/python") + "\n" for j in first)
    (run / "jobs" / "reference-120min.txt").write_text(listing)
    (run / "jobs" / "settings.txt").write_text("control\n")
    monkeypatch.setattr(submit.records, "fetch", lambda path: True)
    monkeypatch.setattr(sys, "argv", ["submit.py", "--add-to", str(run), "--settings", "control,train", "--dry-run"])
    submit.main()
    out = capsys.readouterr().out
    added = [j for j in protocol.jobs(protocol.Run("runs/r"), ("control", "train")) if j.command("/some/python") + "\n" not in listing]
    assert all("--split train" in j.command("") for j in added) and added
    assert f"total {len(added):9d}".split() == next(line.split() for line in out.splitlines() if line.strip().startswith("total"))
    assert "add-reference-" in out and (run / "jobs" / "reference-120min.txt").read_text() == listing
