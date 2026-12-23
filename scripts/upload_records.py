"""Publish ERA5 records to a Hugging Face dataset, so balloongym downloads them on first use (balloongym.records.fetch).

    huggingface-cli login                                                     # once, with a write token
    python scripts/upload_records.py --repo owner/balloongym-records          # the split months (records.PERIODS)
    python scripts/upload_records.py --repo owner/balloongym-records --month 2020-06:2020-08 --tag v1

Then set balloongym.records.HUB to the repo (and HUB_REVISION to the tag), or have users set $BALLOONGYM_HUB.
Needs the hub extra (pip install -e ".[hub]"). Uploads only records that pass era5.check.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym import era5, records  # noqa: E402

CARD = """---
license: cc-by-4.0
tags: [reinforcement-learning, atmospheric-science, era5, balloons]
---

# balloongym ERA5 wind records

Stratospheric winds for balloongym, cut from ERA5 (Hersbach et al., 2020) as served by Google's
Analysis-Ready, Cloud-Optimized ERA5 (ARCO-ERA5), with `scripts/make_record.py`:

- `era5_global_<YYYY-MM>_l6_3h.npz`: 80S to 80N, 2 degrees, 6 model levels (15.0 to 20.2 km), 3-hourly
- `era5_tropics_<YYYY-MM>_l18_1h.npz`: 30S to 30N, 2 degrees, 18 model levels (14.3 to 20.2 km), hourly

Each covers its month plus the day before it. Any other month can be built from public ERA5 with the same script.

Contains modified Copernicus Climate Change Service information {years}. Neither the European Commission nor
ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.
"""


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--repo", required=True, help="owner/name of the dataset (created if it does not exist)")
    ask.add_argument("--month", default="all", help="YYYY-MM, a range, a comma list, a split, or 'all' for every split's month")
    ask.add_argument("--tag", help="tag the upload, to pin as records.HUB_REVISION")
    ask.add_argument("--private", action="store_true")
    a = ask.parse_args()
    from huggingface_hub import HfApi

    months = sorted(set(records.PERIODS.values())) if a.month == "all" else records.months(a.month)
    if not months:
        ask.error(f"--month {a.month}: YYYY-MM, YYYY-MM:YYYY-MM, a comma list, a split or 'all'")
    files = [records.root() / records.record_name(task, m) for m in months for task in ("station_keeping", "reach")]
    if lost := [str(f) for f in files if not f.exists()]:
        raise SystemExit("build these first (scripts/make_record.py):\n  " + "\n  ".join(lost))
    for f in files:
        print(era5.check(f), flush=True)

    api = HfApi()
    api.create_repo(a.repo, repo_type="dataset", private=a.private, exist_ok=True)
    years = sorted({m[:4] for m in months})
    api.upload_file(path_or_fileobj=CARD.format(years=", ".join(years)).encode(), path_in_repo="README.md",
                    repo_id=a.repo, repo_type="dataset", commit_message="dataset card")
    for f in files:
        print(f"uploading {f.name} ({f.stat().st_size / 1e6:.0f} MB)", flush=True)
        api.upload_file(path_or_fileobj=str(f), path_in_repo=f.name, repo_id=a.repo, repo_type="dataset",
                        commit_message=f"add {f.name}")
    if a.tag:
        api.create_tag(a.repo, tag=a.tag, repo_type="dataset", exist_ok=True)
    print(f"done: set records.HUB = {a.repo!r}" + (f" and HUB_REVISION = {a.tag!r}" if a.tag else ""))


if __name__ == "__main__":
    main()
