"""Compare a 6-hourly transfer record with the hourly record of the same days, on their common hours, levels and points.

    python scripts/transfer_records_check.py era5_train/era5_tropics_2019-07_l18_6h.npz era5_tropics_hourly.npz

Both come from ERA5 with different preprocessing, compared from 10S to 10N. The hourly file may label model levels 49
to 66 with approximate heights, so levels are matched by index, never interpolated in height.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def metrics(u, v, lag=4):
    """Mean length of the 24-hour wind change vector, and strict sign reversal in each vertical column."""
    change = np.hypot(u[lag:] - u[:-lag], v[lag:] - v[:-lag])
    reversal = (u.min(axis=1) < 0) & (u.max(axis=1) > 0)
    return {
        "mean_24h_change_ms": float(change.mean(dtype=np.float64)),
        "vector_pairs": int(change.size),
        "reversal_fraction": float(reversal.mean()),
        "reversal_columns": int(reversal.sum()),
        "columns": int(reversal.size),
    }


def compare(coarse, hourly):
    with np.load(coarse) as a, np.load(hourly) as b:
        np.testing.assert_allclose(a["latitude"][::-2], b["latitude"])
        np.testing.assert_allclose(a["longitude"][::2], b["longitude"])
        np.testing.assert_array_equal(a["model_level"], np.arange(49, 67))
        # the rounded level pressures the hourly record's heights were computed from
        hourly_hpa = np.array(
            [52.9, 56.2, 59.7, 63.4, 67.3, 71.4, 75.7, 80.2, 84.9, 89.9, 95.1, 100.5, 106.2, 112.1, 118.3, 124.7, 131.4, 133.9]
        )
        np.testing.assert_allclose(b["altitude_km"], 11 + 6.3416 * np.log(226.32 / hourly_hpa), atol=1e-5)
        np.testing.assert_allclose(a["hours"], b["hours"][::6])
        np.testing.assert_array_equal(a["hours"], np.arange(0, 241, 6))
        mask = np.abs(b["latitude"]) <= 10
        out = {"max_nominal_height_change_m": float(1000 * np.max(np.abs(a["altitude_km"] - b["altitude_km"])))}
        new, old, hourly_fields, linear = [], [], [], []
        for field in ("u", "v"):
            gridded = a[field][:, :, ::-2, ::2][:, :, mask, :].astype(np.float32)
            all_hours = b[field][:, :, mask, :].astype(np.float32)
            hourly_fields.append(all_hours)
            original = all_hours[::6]
            left = np.arange(240) // 6
            frac = (np.arange(240, dtype=np.float32) % 6 / 6)[:, None, None, None]
            linear.append(np.concatenate([original[left] * (1 - frac) + original[left + 1] * frac, original[-1:]]))
            new.append(gridded)
            old.append(original)
            correlation = np.corrcoef(gridded.ravel(), original.ravel())[0, 1]
            rms = np.sqrt(np.mean((original - gridded) ** 2))
            out[field] = {"samples": int(gridded.size), "rms_difference_ms": float(rms), "correlation": float(correlation)}
            if not correlation > 0.9:
                raise ValueError(f"Check paired winds for {field}: {correlation}")
        out["six_hourly"] = metrics(*new)
        out["legacy_at_common_hours"] = metrics(*old)
        out["legacy_hourly"] = metrics(*hourly_fields, lag=24)
        out["legacy_resampled_to_6h_then_hourly"] = metrics(*linear, lag=24)
        return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coarse", type=Path)
    parser.add_argument("hourly", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.coarse, args.hourly), indent=2))
