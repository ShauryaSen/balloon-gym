"""Offline checks of archived December results. No training or model selection."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import pytest

from balloongym import splits

PAPER = Path(__file__).resolve().parents[1] / "paper"
pytestmark = pytest.mark.skipif(not PAPER.is_dir(), reason="paper evidence requires the full checkout")


def read(name):
    return json.loads((PAPER / name).read_text())


@pytest.mark.parametrize("split,name,n", [(splits.VALID, "era5_val", 128), (splits.TEST, "era5_test_coarse", 384)])
def test_published_launch_lists(split, name, n):
    manifest = read(f"weather/{name}.json")
    assert len(split.seeds) == len(set(split.seeds)) == n
    assert len(manifest["segments"]) == len(split.windows) == 12
    for record, window in zip(manifest["segments"], split.windows, strict=True):
        assert record["file"] == window.file
        assert record["start_time"] == window.start.isoformat()
        assert record["launch_seeds"] == list(window.seeds)
        assert len(record["start_hours"]) == len(window.seeds)
        assert all(24 <= h <= 180 for h in record["start_hours"])


def test_station_reference_percentages():
    reference = read("sources/v2_test_reference.json")["test2022"]
    for controller, expected in [("coast", 5.7), ("mpc", 23.1)]:
        scores = reference[controller]
        assert set(map(int, scores)) == set(splits.TEST.seeds)
        assert all(0 <= k <= n == 960 for k, n, _ in scores.values())
        assert round(mean(100 * k / n for k, n, _ in scores.values()), 1) == expected

    qr = read("sources/v2_test.json")
    ppo = read("sources/ppo.json")["test2022"]["limited"]
    qr_scores, ppo_scores = [], []
    for seed in range(1, 6):
        name = f"limited-s{seed}"
        months = qr[name]["months"]
        assert set(map(int, months)) == set(range(1, 13))
        assert all(0 <= k <= n == 32 * 960 and count == 32 for k, n, count in months.values())
        qr_scores.append(mean(100 * k / n for k, n, _ in months.values()))
        rows = ppo[name]
        assert Counter(m for m, _, _ in rows) == {m: 32 for m in range(1, 13)}
        assert all(0 <= k <= n == 960 for _, k, n in rows)
        ppo_scores.append(mean(100 * k / n for _, k, n in rows))
    # Compute in percentage points before rounding. Converting the rounded
    # PPO spread of 0.22 hours back to percent would give 0.5 instead of 0.4.
    for runs, expected in [(qr_scores, (25.3, 0.5)), (ppo_scores, (25.5, 0.4))]:
        assert (round(mean(runs), 1), round(stdev(runs), 1)) == expected


@pytest.mark.parametrize("mission,expected", [("area", (6.9, 11.5, 9.3, 0.5)), ("targets", (4.8, 10.9, 5.7, 0.2))])
def test_fleet_reference_percentages(mission, expected):
    data = read("missions/fleet_baselines.json")[mission]["2022"]
    assert data["launches"] == 384 and len(data["learned"]) == 5
    scores = data["drift"]["mean"], data["steer"]["mean"], mean(data["learned"]), stdev(data["learned"])
    assert tuple(round(100 * x, 1) for x in scores) == expected
