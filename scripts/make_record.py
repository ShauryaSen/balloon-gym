"""Build a month's two ERA5 records (balloongym.era5) into the records directory.

    python scripts/make_record.py --month 2021-07              # into $BALLOONGYM_RECORDS (else ~/.cache/balloongym)
    python scripts/make_record.py --month all                  # every month the splits use (balloongym.records.PERIODS)
    python scripts/make_record.py --check                      # summarise every record the benchmark needs

Needs the records extra (pip install -e ".[records]") and internet. About 6 s an hour of ERA5, so a month is a bit
over an hour; it resumes from the days already in <records>/parts/<month>/.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import era5, records  # noqa: E402
from balloongym.tasks import TASKS  # noqa: E402


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--month", help="YYYY-MM, a range YYYY-MM:YYYY-MM, a comma list, a split, or 'all' for every split's month")
    ask.add_argument("--out-dir", default=None, help="default: balloongym.records.root()")
    ask.add_argument("--workers", type=int, default=8, help="hours downloaded at once")
    ask.add_argument("--check", action="store_true", help="summarise the records the splits need, and stop")
    a = ask.parse_args()
    out = Path(a.out_dir) if a.out_dir else records.root()

    if a.check:
        missing = 0
        for split in records.PERIODS:
            for path in sorted({records.path(task, split) for task in TASKS}):
                if path.exists():
                    print(f"{split:7s} {era5.check(path)}")
                else:
                    print(f"{split:7s} MISSING {path}")
                    missing += 1
        sys.exit(1 if missing else 0)

    if not a.month:
        ask.error("--month or --check")
    months = sorted(set(records.PERIODS.values())) if a.month == "all" else records.months(a.month)
    if not months:
        ask.error(f"--month {a.month}: YYYY-MM, YYYY-MM:YYYY-MM, a comma list, a split or 'all'")
    out.mkdir(parents=True, exist_ok=True)
    for month in months:
        for path in era5.build(month, out, workers=a.workers, log=lambda m: print(m, flush=True)):
            print(era5.check(path), flush=True)


if __name__ == "__main__":
    main()
