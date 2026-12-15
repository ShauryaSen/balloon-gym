"""Offline checks of the historical wind protocol and July comparison."""

import datetime as dt
import itertools
import json

import numpy as np
import pytest

from balloongym import records
from scripts import transfer_records as export
from scripts.transfer_records_check import metrics

pytestmark = pytest.mark.fast  # pytest -m fast: the contributors' subset


@pytest.mark.parametrize(
    ("split", "year", "first", "count"),
    [
        ("era5_train", 2019, 0, 0),
        ("era5_val", 2021, 200000, 128),
        ("era5_test_coarse", 2022, 0, 384),
    ],
)
def test_monthly_manifest(split, year, first, count):
    rows = list(export.entries(split))
    assert len(rows) == 12
    assert [s for row in rows for s in row["launch_seeds"]] == list(range(first, first + count))
    for m, row in enumerate(rows, 1):
        assert row["start_time"] == f"{year}-{m:02d}-16T00:00:00"
        assert row["file"] == f"era5_tropics_{year}-{m:02d}_l18_6h.npz"
        assert row["start_hours"] == [records.start_hours(s, 48, export.HOURS) for s in row["launch_seeds"]]
        assert all(24 <= h <= 180 for h in row["start_hours"])
        assert len(row["launch_seeds"]) == count // 12 + int(m <= count % 12)
    json.dumps(rows)


def test_full_archive_no_leakage():
    entries = list(export.entries("era5_pool"))
    dates = [dt.datetime.fromisoformat(row["start_time"]) for row in entries]
    assert len(set(dates)) == 474
    assert dates[0] == dt.datetime(2007, 1, 1)
    assert all(b - a == dt.timedelta(hours=240) for a, b in itertools.pairwise(dates))
    assert dates[-1] + dt.timedelta(hours=240) < dt.datetime(2020, 1, 1)


def test_interpolate_keeps_channel_order():
    pixels = np.arange(4)[:, None, None]
    frame = np.arange(36 * 4).reshape(36, 4)
    projected = export.interpolate(frame, (pixels, np.full_like(pixels, 0.25, dtype=float)))
    np.testing.assert_allclose(projected[:, 0, 0], frame.mean(axis=1))


def test_two_signs_required_and_four_frames_make_one_day():
    u = np.array([[[-2, 0], [1, 5]]] * 5, dtype=float)
    v = np.zeros_like(u)
    v[4] = 3
    result = metrics(u, v)
    assert result["reversal_fraction"] == 0.5
    assert result["mean_24h_change_ms"] == 3
