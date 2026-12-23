"""The benchmark's launches: which weather windows each split flies, and which launch seeds fly in each.

    test2022    the test: 12 windows of 2022, one per month, each 240 h of ERA5 from 00 UTC on the 16th, 6-hourly.
                Month m flies launch seeds 32 (m - 1) + i, i = 0..31: 384 launches.
    valid2021   validation, for choosing checkpoints and settings: the same windows in 2021, 128 launches
                (seeds 200,000 to 200,127 split across the 12 windows).

A launch is fixed by its seed and its window: start time (records.start_hours), place, station or region, balloons
and sites. Every controller flies the same launches. Train on other years, with seeds from 100,000 up, and choose
nothing on the test.

A window's record is <folder>/era5_tropics_<YYYY-MM>_l18_6h.npz (balloongym.wind.load's format): 41 frames from hour 0
to 240, 18 levels, 1 degree from 30S to 30N, all longitudes. The records are published on Hugging Face (HUB). A split's
first use downloads its twelve (740 MB) into its folder in $BALLOONGYM_RECORDS, else ~/.cache/balloongym:
era5_test_coarse for test2022, era5_val for valid2021. Each file is checked against RECORD_SHA256.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from balloongym import records as record_files

WINDOW_HOURS = 240.0
STEP_HOURS = 6.0
LAUNCHES_PER_MONTH = 32

HUB = "ssen-dev/balloongym-era5"  # the Hugging Face dataset of the records
HUB_REVISION = "35989cc95dbc7f8586d2c9bf0bdc45c1e7191ec5"
RECORD_SHA256 = {
    "era5_tropics_2021-01_l18_6h.npz": "52dc0185d05ae14efd392702054e820d4429da44045d4df08ff88a419ee91d6f",
    "era5_tropics_2021-02_l18_6h.npz": "19645b30ff5ce134766f365d56fc603459a298ef3f12b47a74f81ae48a7db96c",
    "era5_tropics_2021-03_l18_6h.npz": "1e6613c1ae10208439d50ed299e4644425383c383772a2a61efc6dd56d3d09de",
    "era5_tropics_2021-04_l18_6h.npz": "c32cc7726950a6d8e4747f1cc6d1ae66ac4bf167f8915479762d4314ba26080f",
    "era5_tropics_2021-05_l18_6h.npz": "4ac799f55ce8fa80463ac292ec0eb44a27504c4c7fd8f31ed35c1b8c8dd3865d",
    "era5_tropics_2021-06_l18_6h.npz": "f3ba293ea675ba3723a14db905b927d170613dc6e409b7e889e6a8e588f3c398",
    "era5_tropics_2021-07_l18_6h.npz": "0915627eb75bbaa5d0738b89a7d8379ba8a53128532407edf7ab89a2ed169b63",
    "era5_tropics_2021-08_l18_6h.npz": "57cb55bd43ce7a01579338cfc7a377581e4b7b0c2d08721408def7da98131c41",
    "era5_tropics_2021-09_l18_6h.npz": "f2f4eacc84da3506498c9833109d96af4154846519ba18ebd687311c12e6ba2d",
    "era5_tropics_2021-10_l18_6h.npz": "ec66f37ea56232c211e168f507a48456fb6675ed6fd3da4124895d0a7409ce0a",
    "era5_tropics_2021-11_l18_6h.npz": "4bb4ba86b7ad93d282f5c1bc1c71796d1aeccf30cb4799712c44566e4b7392a0",
    "era5_tropics_2021-12_l18_6h.npz": "1e921411800474357a4c3b3f1679862ef3dc7d3aa16a507fac4c0625678a57bb",
    "era5_tropics_2022-01_l18_6h.npz": "aa95a2f7ae6c750f586f04358a461fec810176b885f79853b309136b95efb7f9",
    "era5_tropics_2022-02_l18_6h.npz": "92ef9aab61a852be4e52f3dd55d699152e21063f4d851a4aa05b2088743f725a",
    "era5_tropics_2022-03_l18_6h.npz": "570c27ac3b06fd82863f26c8e820cc9ca323618a817ef894531b94d66f70f7eb",
    "era5_tropics_2022-04_l18_6h.npz": "963ea6e7acc776b649019c2de2c27debd4539de70fcee66556ff05b85fd598d2",
    "era5_tropics_2022-05_l18_6h.npz": "03f10e2e0ac81de1c277f158b7d61d34a42f8908cfcc903dd96cc35fa211b2ff",
    "era5_tropics_2022-06_l18_6h.npz": "a268b0ba70cd925b4846313b460b7b240e36c63fe950c168fedd242d2ca58144",
    "era5_tropics_2022-07_l18_6h.npz": "8698fb18a863080258c8562069990e7400b34e13c0169b43b3f21d9449b82f42",
    "era5_tropics_2022-08_l18_6h.npz": "0214a020100f878fbc6ef1c200af96aaa80c04679531d2ef6d1dd82810af922f",
    "era5_tropics_2022-09_l18_6h.npz": "adb19371de410f3ce949e179b03dc9717840b3550e3668ec6ad5ac875a6543bb",
    "era5_tropics_2022-10_l18_6h.npz": "9aef2ad34960bc3ce1e0ea8996bc6df07bee685f8dd35e280944facc43f9a92b",
    "era5_tropics_2022-11_l18_6h.npz": "d5f07b17be786666bb06a9eac1d4414faf5835022c115cd72a0ef2c59eb57594",
    "era5_tropics_2022-12_l18_6h.npz": "4cfbf1b6b2f77febc87b0356ae21e8954aaa663d4041b947a01def18dcd0bdcc",
}


@dataclass(frozen=True)
class Window:
    start: dt.datetime  # the record's hour 0
    seeds: tuple[int, ...]

    @property
    def file(self) -> str:
        """The record's file name"""
        return f"era5_tropics_{self.start:%Y-%m}_l18_6h.npz"


@dataclass(frozen=True)
class Split:
    name: str
    windows: tuple[Window, ...]
    folder: str = ""  # the records' folder in $BALLOONGYM_RECORDS

    @property
    def seeds(self) -> list[int]:
        """Every launch seed of the split, window by window"""
        return [s for w in self.windows for s in w.seeds]


def _monthly(year: int, seeds_per_month) -> tuple[Window, ...]:
    return tuple(Window(dt.datetime(year, m, 16), tuple(int(s) for s in seeds)) for m, seeds in zip(range(1, 13), seeds_per_month))


TEST = Split("test2022", _monthly(2022, [range(LAUNCHES_PER_MONTH * m, LAUNCHES_PER_MONTH * (m + 1)) for m in range(12)]),
             "era5_test_coarse")
VALID = Split("valid2021", _monthly(2021, np.array_split(np.arange(200_000, 200_128), 12)), "era5_val")
SPLITS = {s.name: s for s in (TEST, VALID)}


def get(split: str | Split) -> Split:
    """The split of this name (test2022 or valid2021)"""
    if isinstance(split, Split):
        return split
    if split not in SPLITS:
        raise ValueError(f"no split {split!r}: one of {', '.join(SPLITS)}")
    return SPLITS[split]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record_path(split: Split, window: Window, records: str | Path | None = None) -> Path:
    """The path of a window's record: in the folder `records` if given, else in the split's own folder, downloaded there
    if missing and checked against the published file"""
    if records is not None:
        path = Path(records).expanduser() / window.file
        if not path.exists():
            raise FileNotFoundError(f"no record {path}. Leave records= out to download the published ones")
        return path
    if not split.folder:
        raise ValueError(f"split {split.name!r} has no published records: pass records=")
    path = record_files.root() / split.folder / window.file
    fetched = not path.exists()
    if fetched:
        _download(f"{split.folder}/{window.file}")
    want = RECORD_SHA256.get(window.file)
    if want and sha256_file(path) != want:
        if fetched:
            path.unlink()
            raise OSError(f"the download of {window.file} was corrupted and has been removed: try again")
        raise ValueError(f"{path} is not the published record. Delete it to download it again, or pass its folder as records= "
                         "to fly it anyway")
    return path


def _download(name: str) -> None:
    """Fetch a published record into the records directory"""
    from huggingface_hub import hf_hub_download

    print(f"downloading {name} from huggingface.co/datasets/{HUB}", flush=True)
    try:
        hf_hub_download(HUB, name, repo_type="dataset", revision=HUB_REVISION, local_dir=record_files.root())
    except Exception as e:  # offline, a proxy, a full disk: all need the same advice
        raise FileNotFoundError(f"no record {record_files.root() / name}, and downloading it failed ({type(e).__name__}). With a "
                                f"connection, run this again; without one, copy {TEST.folder}/ and {VALID.folder}/ from "
                                f"https://huggingface.co/datasets/{HUB} into {record_files.root()} (or set BALLOONGYM_RECORDS)") from e
