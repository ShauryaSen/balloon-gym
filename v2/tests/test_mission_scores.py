"""The two extra fleet missions: what their scores count, and a tiny synthetic run of the pilot"""

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from balloongym import mission_scores as scores
from balloongym.wind import Wind, synthetic

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mission_pilot as pilot  # noqa: E402

TINY = pilot.PilotConfig(episode_hours=12, step_minutes=15, decide_minutes=60, n_balloons=2, region_radius_km=300, cell_km=50,
                         n_sites=3, period_hours=6, open_hours=3, lookahead_hours=6, plan_step_minutes=60, n_altitudes=3)


@pytest.fixture(scope="module")
def wind():
    return synthetic(hours=72.0, levels=5, lat=(-30.0, 30.0), resolution_deg=5.0)


def test_region_cells_have_the_disks_area_across_the_date_line():
    lat, lon = scores.region_cells(5.0, 0.0, 300.0, 10.0)
    assert len(lat) * 100 == pytest.approx(np.pi * 300**2, rel=0.01)
    assert scores.within(5.0, 0.0, lat, lon, 302.0).all()
    assert lon.min() < 5 and lon.max() > 355


def test_overlapping_footprints_count_once():
    cells = scores.region_cells(0.0, 100.0, 200.0, 20.0)
    one = scores.area_score(np.zeros((3, 1)), np.full((3, 1), 100.0), *cells, 100.0)
    two = scores.area_score(np.zeros((3, 2)), np.full((3, 2), 100.0), *cells, 100.0)
    assert two["coverage"] == one["coverage"] == pytest.approx(0.25, abs=0.03)
    assert one["overlap"] == 0 and two["overlap"] == two["coverage"]


def test_coverage_averages_over_time_and_ever_covered_accumulates():
    cells = scores.region_cells(0.0, 100.0, 300.0, 20.0)
    lat, lon = scores.offset(0.0, 100.0, np.array([[-150.0], [150.0]]), np.zeros((2, 1)))
    s = scores.area_score(lat, lon, *cells, 100.0)
    assert s["ever_covered"] == pytest.approx(2 * s["coverage"], rel=0.05)


def test_a_visit_counts_once_per_site_and_window():
    windows = np.array([[[0.0, 3.0], [6.0, 9.0]]])  # one site, two windows
    at_site = lambda hours: scores.targeted_score(
        np.zeros((len(hours), 2)), np.full((len(hours), 2), 100.0), np.array(hours), [0.0], [100.0], windows, 50.0
    )
    assert at_site([1.0, 2.0])["visits"] == 1  # two balloons and two samples, one window
    assert at_site([1.0, 7.0])["visits"] == 2  # a later window is a new visit
    assert at_site([3.0, 5.0, 9.0])["visits"] == 0  # closed: windows are [opening, closing)


def test_windows_sit_one_in_each_period():
    w = scores.draw_windows(np.random.default_rng(0), 5, 48.0, 12.0, 6.0)
    assert w.shape == (5, 4, 2)
    assert np.all(w[..., 0] >= 12 * np.arange(4)) and np.all(w[..., 1] <= 12 * np.arange(1, 5))
    np.testing.assert_allclose(w[..., 1] - w[..., 0], 6.0)


def test_tiny_run_is_paired_and_repeatable(wind):
    out = pilot.run(TINY, wind, [0])
    assert [(r["task"], r["controller"]) for r in out["rows"]] == [(t, c) for t in pilot.TASKS for c in pilot.CONTROLLERS]
    assert len({r["start_hours"] for r in out["rows"]}) == 1
    for task in pilot.TASKS:
        assert 0 <= out["summary"][task]["steer"]["mean"] <= 1
    assert pilot.run(TINY, wind, [0])["rows"] == out["rows"]


def test_drift_keeps_altitude_and_steering_changes_it(wind):
    launch = pilot.draw(1, TINY, wind)
    drift = pilot.fly("area", "drift", TINY, wind, launch)
    steer = pilot.fly("area", "steer", TINY, wind, launch)
    assert drift["lat"].shape == steer["lat"].shape == (48, 2)
    assert np.all(drift["targets"] == drift["targets"][0])
    assert not np.all(steer["targets"] == drift["targets"])


@pytest.mark.parametrize("task", pilot.TASKS)
def test_steering_never_reads_the_true_wind(wind, task):
    launch = pilot.draw(1, TINY, wind)
    other = Wind(wind.truth._replace(uv=-wind.truth.uv), wind.earlier)
    a, b = (pilot.fly(task, "steer", TINY, w, launch) for w in (wind, other))
    np.testing.assert_array_equal(a["targets"][0], b["targets"][0])  # the same choice from the same place
    assert not np.allclose(a["lat"], b["lat"])  # but flown in different true winds


def test_ble_balloon_runs(wind):
    cfg = dataclasses.replace(TINY, episode_hours=2, period_hours=2, open_hours=1, lookahead_hours=2, physics="ble")
    out = pilot.run(cfg, wind, [0], tasks=("targets",))
    assert all(r["failed"] == 0 for r in out["rows"])


def test_cli_on_a_record_file(wind, tmp_path):
    t = wind.truth
    record = tmp_path / "tiny.npz"
    np.savez(record, u=np.asarray(t.uv[..., 0])[..., :-1], v=np.asarray(t.uv[..., 1])[..., :-1], hours=np.asarray(t.hours),
             altitude_km=np.asarray(t.altitude_km), latitude=np.asarray(t.lat), longitude=np.asarray(t.lon)[:-1])
    args = ["--wind", str(record), "--task", "area", "--seeds", "0", "--out", str(tmp_path / "out.json")]
    for name, value in dataclasses.asdict(TINY).items():
        args += ["--" + name.replace("_", "-"), str(value)]
    pilot.main(args)
    assert json.loads((tmp_path / "out.json").read_text())["summary"]["area"]["metric"] == "coverage"


def test_a_record_without_history_is_refused(wind):
    with pytest.raises(ValueError, match="history"):
        pilot.draw(0, dataclasses.replace(TINY, episode_hours=48), wind)
