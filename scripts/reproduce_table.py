"""Reproduce Table 5 (baseline scores on the 384 test2022 launches) from bundled policies and split records.

    python scripts/reproduce_table.py
    python scripts/reproduce_table.py --records /path/to/era5_test_coarse --include-fompc

By default, records are read from $BALLOONGYM_RECORDS/era5_test_coarse (or downloaded automatically from Hugging Face
into ~/.cache/balloongym). FOMPC is skipped unless --include-fompc is passed because 384 gradient-based replanning
launches take longer on CPU.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import balloongym as bg
from balloongym.policies import SEEDS

PAPER_TABLE_5 = {
    ("station_keeping", "drift"): "5.7",
    ("station_keeping", "fompc"): "23.1",
    ("station_keeping", "qrdqn"): "25.3 +/- 0.5",
    ("station_keeping", "ppo"): "25.5 +/- 0.4",
    ("area_coverage", "drift"): "6.9",
    ("area_coverage", "greedy_steering"): "11.5",
    ("area_coverage", "ppo"): "9.3 +/- 0.5",
    ("targeted_observation", "drift"): "4.8",
    ("targeted_observation", "greedy_steering"): "10.9",
    ("targeted_observation", "ppo"): "5.7 +/- 0.2",
}

ROWS = [
    ("station_keeping", "drift"),
    ("station_keeping", "fompc"),
    ("station_keeping", "qrdqn"),
    ("station_keeping", "ppo"),
    ("area_coverage", "drift"),
    ("area_coverage", "greedy_steering"),
    ("area_coverage", "ppo"),
    ("targeted_observation", "drift"),
    ("targeted_observation", "greedy_steering"),
    ("targeted_observation", "ppo"),
]


def _format_score(means: list[float]) -> str:
    arr = 100.0 * np.asarray(means, float)
    if arr.size == 1:
        return f"{arr[0]:.1f}"
    return f"{arr.mean():.1f} +/- {arr.std(ddof=1):.1f}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=Path, help="folder holding the 12 test2022 .npz records")
    parser.add_argument("--include-fompc", action="store_true", help="also run FOMPC on station_keeping (slow on CPU)")
    a = parser.parse_args(argv)

    print(f"{'Mission':22s} {'Controller':16s} {'Reproduced (%)':18s} {'Paper (%)':14s}")
    print("-" * 74)
    for mission, controller in ROWS:
        if controller == "fompc" and not a.include_fompc:
            reproduced = "(use --include-fompc)"
        elif controller in ("qrdqn", "ppo"):
            means = [
                float(bg.evaluate_split(mission, controller, "test2022", records=a.records,
                                        params=bg.pretrained(mission, controller, seed))["score"].mean())
                for seed in SEEDS
            ]
            reproduced = _format_score(means)
        else:
            mean = float(bg.evaluate_split(mission, controller, "test2022", records=a.records)["score"].mean())
            reproduced = _format_score([mean])
        print(f"{mission:22s} {controller:16s} {reproduced:18s} {PAPER_TABLE_5[mission, controller]:14s}", flush=True)


if __name__ == "__main__":
    main()
