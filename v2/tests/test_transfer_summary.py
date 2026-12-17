"""The transfer summary on constructed rows."""

import csv
import json

import numpy as np
import pytest

from scripts import transfer_summary as ts

pytestmark = pytest.mark.fast  # pytest -m fast: the contributors' subset

N = 960


def make_rows(source, ticks):
    """A source's file: seed k scores ticks + k - 3 on even launches, ticks + k - 3 + 96 on odd ones; coast 96 or 192"""
    rows = []
    for policy in [f"{source}-s{k}" for k in range(1, 6)] + ["coast"]:
        for seed in range(384):
            t = 96 if policy == "coast" else ticks + int(policy[-1]) - 3
            t += 96 * (seed % 2)
            rows.append({"policy": policy, "params": None if policy == "coast" else f"runs/{policy}.npz", "source": "era5",
                         "grid_deg": 1.0, "step_hours": 1.0, "file": f"m{seed // 32 + 1}.npz", "year": 2022,
                         "month": seed // 32 + 1, "launch": seed % 32, "launch_seed": seed, "start_hours": float(seed % 32),
                         "start_time": f"t{seed}", "station_lat": 1.0, "station_lon": 2.0, "start_lat": 1.0, "start_lon": 2.0,
                         "start_altitude_km": 18.0, "sigma_ms": 3.2, "ticks": t, "n_moves": N, "twr50": t / N})
    return rows


def write(folder, name, rows):
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_partial_set_and_paired_differences(tmp_path):
    write(tmp_path / "rows", "tuned", make_rows("tuned", 480))
    write(tmp_path / "rows", "gp", make_rows("gp", 384))
    text = ts.run(tmp_path / "rows", tmp_path / "out", draws=500)
    assert "Partial: missing limited, archive, original" in text and (tmp_path / "out" / "summary.md").read_text() == text
    with (tmp_path / "out" / "table.csv").open() as f:
        by = {x["source"]: x for x in csv.DictReader(f)}
    assert by["limited"]["status"] == "missing" and by["limited"]["twr50"] == ""
    assert float(by["tuned"]["twr50"]) == pytest.approx(0.55)
    assert float(by["coast"]["twr50"]) == pytest.approx(0.15)
    assert float(by["tuned"]["s1"]) == pytest.approx(0.55 - 2 / N)
    assert float(by["tuned"]["ci_low"]) < 0.55 < float(by["tuned"]["ci_high"])
    # seeds and launches are paired, so a constant gap has no spread at all
    for column in ("diff_vs_tuned", "diff_low", "diff_high"):
        assert float(by["gp"][column]) == pytest.approx(-0.1)
    assert by["tuned"]["diff_vs_tuned"] == ""
    with pytest.raises(ValueError, match="overwrite"):
        ts.run(tmp_path / "rows", tmp_path / "out")


def test_no_reference(tmp_path):
    write(tmp_path / "rows", "gp", make_rows("gp", 384))
    assert "tuned is missing" in ts.run(tmp_path / "rows", tmp_path / "out", draws=100)


def change(index, **values):
    return lambda rows: rows[index].update(values)


@pytest.mark.parametrize("break_it, message", [
    (lambda rows: rows.pop(), "rows missing"),
    (lambda rows: rows.append(rows[0]), "duplicate row"),
    (lambda rows: [r for r in rows if r["policy"] == "gp-s5"][0].update(policy="gp-s6"), "policies must be"),
    (change(0, sigma_ms=3.0), "sigma_ms"),
    (change(0, twr50=0.9), "does not match ticks"),
    (change(0, station_lat=9.0), "different launches"),
    (lambda rows: [r.update(station_lat=9.0) for r in rows if r["launch_seed"] == 0], "launches differ"),
    (lambda rows: rows[-1].update(ticks=0, twr50=0.0), "coast differs"),
    (lambda rows: [r.update(params="runs/tuned-s1.npz") for r in rows if r["policy"] == "gp-s1"], "used twice"),
])
def test_rejects(tmp_path, break_it, message):
    write(tmp_path / "rows", "a", make_rows("tuned", 480))
    rows = make_rows("gp", 384)
    break_it(rows)
    write(tmp_path / "rows", "b", rows)
    with pytest.raises(ValueError, match=message):
        ts.run(tmp_path / "rows", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_second_file_for_a_source(tmp_path):
    for name in ("a", "b"):
        write(tmp_path / "rows", name, make_rows("gp", 384))
    with pytest.raises(ValueError, match="second file"):
        ts.run(tmp_path / "rows", tmp_path / "out")
