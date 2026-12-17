"""The monthly test evaluator on two tiny synthetic "2022" months of different lengths."""

import copy
import json

import jax
import numpy as np
import pytest

from balloongym import benchmark, records
from balloongym import wind as winds
from balloongym.sim import qrdqn, station_env
from scripts import transfer_eval as te

MONTHS = {1: ("2021-12-31T00:00:00", 32), 2: ("2022-01-31T00:00:00", 29)}  # record start, days
STEP = 6.0


def write_record(path, seed, start_time, days):
    """A record in ERA5's layout (latitude north to south, altitude top down, its own hour 0)"""
    w = winds.synthetic(seed=seed, hours=days * 24 - STEP, step_hours=STEP, levels=18, resolution_deg=30.0, lat=(-30.0, 30.0))
    t = w.truth
    uv = np.asarray(t.uv)[:, ::-1, ::-1, :-1]  # drop the seam column, which loading adds back
    np.savez(path, u=uv[..., 0], v=uv[..., 1], hours=np.asarray(t.hours, float), altitude_km=np.asarray(t.altitude_km)[::-1],
             latitude=np.asarray(t.lat)[::-1], longitude=np.asarray(t.lon)[:-1], start_time=np.array(start_time))


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("transfer")
    segments = []
    for month, (start_time, days) in MONTHS.items():
        write_record(folder / f"m{month}.npz", month, start_time, days)
        hours = np.arange(0.0, days * 24, STEP)
        seeds = te.month_seeds(month)
        segments.append({"file": f"m{month}.npz", "start_time": start_time, "year": 2022, "month": month, "launch_seeds": seeds,
                         "start_hours": [records.start_hours(s, 48.0, hours) for s in seeds]})
    levels = np.load(folder / "m1.npz")["altitude_km"].tolist()
    manifest = {"source": "synthetic", "grid_deg": 30.0, "step_hours": STEP, "altitude_km": levels, "segments": segments}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    for seed in (0, 1):
        params = qrdqn.init_params(jax.random.key(seed), station_env.obs_size(18), te.CONFIG)
        np.savez(folder / f"p{seed}.npz", **{f"{i}_{j}": np.asarray(x) for i, layer in enumerate(params) for j, x in enumerate(layer)})
    return folder


def test_months_and_policies_share_one_compilation_and_match_the_benchmark(folder):
    counts = te.run(str(folder / "manifest.json"), {"a": str(folder / "p0.npz"), "b": str(folder / "p1.npz")},
                    str(folder / "out" / "rows.jsonl"), coast=True, log=lambda m: None, sigma_ms=None)
    assert counts["compilations"] == 1
    assert (counts["rows"], counts["months"], counts["policies"]) == (192, 2, 3)
    rows = [json.loads(line) for line in (folder / "out" / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 192 and not (folder / "out" / "rows.jsonl.tmp").exists()
    by = {(r["policy"], r["launch_seed"]): r for r in rows}
    assert sorted(by) == sorted((p, s) for p in ("a", "b", "coast") for s in range(64))
    for r in rows:
        assert r["n_moves"] == 960 and r["twr50"] == r["ticks"] / 960
    for seed in range(64):  # the launch is the same whoever flies it
        same = [{k: by[p, seed][k] for k in ("start_hours", "start_time", "station_lat", "station_lon", "start_altitude_km")}
                for p in ("a", "b", "coast")]
        assert same[0] == same[1] == same[2]

    # February is shorter than January, so it flew padded: the same scores as the existing evaluator on the record as it is
    wind = winds.load(str(folder / "m2.npz"))
    params = te.load_params(str(folder / "p0.npz"))[0]
    alone = benchmark.evaluate(te.TASK, wind, "qrdqn", seeds=te.month_seeds(2), params=params, qr_config=te.CONFIG)
    ticks = np.array([by["a", s]["ticks"] for s in te.month_seeds(2)])
    assert np.abs(ticks - np.rint(alone["value"] * 960)).max() <= 1
    coast = benchmark.evaluate(te.TASK, wind, "coast", seeds=te.month_seeds(2))
    ticks = np.array([by["coast", s]["ticks"] for s in te.month_seeds(2)])
    assert np.abs(ticks - np.rint(coast["value"] * 960)).max() <= 1


def test_one_month_manifest(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["segments"] = manifest["segments"][1:]
    (folder / "one.json").write_text(json.dumps(manifest))
    assert [s["month"] for s in te.read_manifest(folder / "one.json")["segments"]] == [2]


@pytest.mark.parametrize("change,message", [
    (lambda m: m["segments"][1].update(launch_seeds=list(range(32))), "launch_seeds"),
    (lambda m: m["segments"][0]["start_hours"].__setitem__(3, m["segments"][0]["start_hours"][3] + STEP), "start_hours"),
    (lambda m: m.update(grid_deg=1.0), "spacing"),
    (lambda m: m.update(step_hours=1.0), "step_hours"),
    (lambda m: m["altitude_km"].pop(), "altitude_km"),
    (lambda m: m["segments"][0].update(start_time="2022-01-01T00:00:00"), "record says"),
    (lambda m: m["segments"][1].update(month=1, launch_seeds=list(range(32))), "twice"),
])
def test_manifest_is_checked_before_flying(folder, change, message):
    manifest = copy.deepcopy(json.loads((folder / "manifest.json").read_text()))
    change(manifest)
    (folder / "bad.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=message):
        te.run(str(folder / "bad.json"), {}, str(folder / "bad.jsonl"), coast=True)
    assert not (folder / "bad.jsonl").exists()


def test_reads_the_record_builders_manifest(tmp_path):
    """scripts/transfer_records.py's test split: ten days from the 16th, month as "2022-01" (axes only; no winds flown)"""
    from scripts import transfer_records as export

    segments = list(export.entries("era5_test_coarse"))[:2]
    for seg in segments:
        calm = np.zeros((export.HOURS.size, 18, export.LAT.size, export.LON.size), np.float16)
        np.savez(tmp_path / seg["file"], u=calm, v=calm, hours=export.HOURS, altitude_km=export.ALT, latitude=export.LAT,
                 longitude=export.LON, start_time=seg["start_time"])
    manifest = {"source": "era5_test_coarse", "grid_deg": 1, "step_hours": 6, "altitude_km": export.ALT.tolist(), "segments": segments}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    read = te.read_manifest(tmp_path / "manifest.json")["segments"]
    assert [s["month"] for s in read] == [1, 2]
    assert [s["launch_seeds"] for s in read] == [te.month_seeds(1), te.month_seeds(2)]


def test_a_record_of_another_month_is_refused(folder):
    """February's seeds and name on January's record: the launches would start outside February"""
    manifest = json.loads((folder / "manifest.json").read_text())
    hours = np.arange(0.0, MONTHS[1][1] * 24, STEP)
    manifest["segments"] = [{**manifest["segments"][0], "month": 2, "launch_seeds": te.month_seeds(2),
                             "start_hours": [records.start_hours(s, 48.0, hours) for s in te.month_seeds(2)]}]
    (folder / "other.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="outside the month"):
        te.read_manifest(folder / "other.json")


def test_wrong_network_is_refused(folder):
    params = qrdqn.init_params(jax.random.key(0), station_env.obs_size(18), qrdqn.QRConfig(layers=3, hidden=32))
    np.savez(folder / "small.npz", **{f"{i}_{j}": np.asarray(x) for i, layer in enumerate(params) for j, x in enumerate(layer)})
    with pytest.raises(ValueError, match="setup C"):
        te.run(str(folder / "manifest.json"), {"small": str(folder / "small.npz")}, str(folder / "small.jsonl"))
