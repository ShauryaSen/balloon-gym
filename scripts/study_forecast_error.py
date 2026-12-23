"""Re-implementation of the forecast-error sensitivity study (paper/appendix.tex) using the public API.

    python scripts/study_forecast_error.py --controller qrdqn
    python scripts/study_forecast_error.py --controller fompc --records /path/to/era5_val

Evaluates FOMPC and/or the bundled QR-DQN policies on the 128 valid2021 launches while scaling a shared
Gaussian-process forecast error pattern per window via balloongym.with_forecast_error. By default it uses the same
validation error keys as the paper (fold_in(key(20261216), 3 + i) for window i = 0..11).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import balloongym as bg
from balloongym import splits
from balloongym.policies import SEEDS

PAPER_TABLE_8 = {
    (1.0, "fompc"): "19.91",
    (1.0, "qrdqn"): "15.28 +/- 0.37",
    (3.2, "fompc"): "15.59",
    (3.2, "qrdqn"): "14.86 +/- 0.38",
    (5.0, "fompc"): "13.39",
    (5.0, "qrdqn"): "14.14 +/- 0.40",
    (5.7, "fompc"): "11.73",
    (5.7, "qrdqn"): "13.96 +/- 0.40",
}
ERROR_LEVELS = (1.0, 3.2, 5.0, 5.7)
PAPER_ERROR_KEY = 20261216
VALID_KEY_OFFSET = 3  # 3 training records (keys 0..2), then 12 validation windows (keys 3..14)


def evaluate_error_level(controller: str, rms_ms: float, records: Path | None, max_windows: int | None = None) -> str:
    task = bg.task("station_keeping")
    split = splits.get("valid2021")
    windows = split.windows[:max_windows] if max_windows else split.windows
    param_sets = [bg.pretrained("station_keeping", "qrdqn", s) for s in SEEDS] if controller == "qrdqn" else [None]
    run_scores = [[] for _ in param_sets]
    root_key = jax.random.key(PAPER_ERROR_KEY)
    for i, window in enumerate(windows):
        wind = bg.load(str(splits.record_path(split, window, records)))
        err_wind = bg.with_forecast_error(wind, rms_ms, seed=jax.random.fold_in(root_key, VALID_KEY_OFFSET + i))
        for r, params in enumerate(param_sets):
            res = bg.evaluate(task, err_wind, controller, seeds=window.seeds, params=params)
            run_scores[r].append(res["score"])
    hours = np.array([48.0 * np.concatenate(s).mean() for s in run_scores])
    if len(hours) == 1:
        return f"{hours[0]:.2f}"
    return f"{hours.mean():.2f} +/- {hours.std(ddof=1):.2f}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--controller", choices=("qrdqn", "fompc", "both"), default="qrdqn")
    parser.add_argument("--records", type=Path, help="folder holding the 12 valid2021 .npz records")
    parser.add_argument("--windows", type=int, help="optional limit on validation windows for a quick check")
    a = parser.parse_args(argv)

    controllers = ("fompc", "qrdqn") if a.controller == "both" else (a.controller,)
    print(f"{'Error (m/s)':12s} {'Controller':12s} {'Reproduced (h)':18s} {'Paper (h)':18s}")
    print("-" * 64)
    for rms_ms in ERROR_LEVELS:
        for ctrl in controllers:
            got = evaluate_error_level(ctrl, rms_ms, a.records, a.windows)
            print(f"{rms_ms:<12.1f} {ctrl:12s} {got:18s} {PAPER_TABLE_8[rms_ms, ctrl]:18s}", flush=True)


if __name__ == "__main__":
    main()
