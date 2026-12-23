"""The adapted cBottle, original cBottle and random-field winds, cut into the same samples as ERA5 with the same forecast errors.

python scripts/generated_sources.py build --ble BLE/manifest.json --era5 ERA5_{01,04,07}.npz \
    --cbottle-calibrated C01 C04 C07 --cbottle-original O01 O04 O07 --gp-fitted G0 G1 G2 --out DATA [--previous DIR]
python scripts/generated_sources.py train --data DATA --source cbottle_calibrated --valid VAL/*.npz --seed 1 --out RUN

Window files are given in era5_truth's order (Jan, Apr, Jul; GP draws 0, 1, 2). `train` is transfer_matched.py's,
unchanged; only the list of source names grows. Nothing in transfer_matched.py or transfer_local.py is edited.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import transfer_local as local  # noqa: E402
from scripts import transfer_matched as tm  # noqa: E402
from scripts.transfer_train import describe  # noqa: E402

NEW = ("cbottle_calibrated", "cbottle_original", "gp_fitted")
ALL = ("ble", "era5") + NEW
tm.SOURCES = ALL  # read by transfer_matched.main's --source choices
ERROR_SHA = "c5ff67d03160040d76f9f18c4a79dedd5e76d05f123a15d641b9ada8aba4019e"


def cut(paths, entries):
    """transfer_local.era5_patches after its entries are drawn, line for line, reading window `record` from `paths`"""
    LAG, HOURS, ALTITUDE_KM, OFFSETS_KM, KM_PER_DEG = local.LAG, local.HOURS, local.ALTITUDE_KM, local.OFFSETS_KM, local.KM_PER_DEG
    count = len(entries)
    truth = np.empty((count, len(HOURS), len(ALTITUDE_KM), len(OFFSETS_KM), len(OFFSETS_KM), 2), np.float32)
    for r, path in enumerate(paths):
        mine = [n for n, e in enumerate(entries) if e["record"] == r]
        if not mine:
            continue
        with np.load(path) as f:
            altitude, lat = f["altitude_km"].astype(float), f["latitude"].astype(float)
            levels, rows = np.argsort(altitude), np.argsort(lat)
            if not np.allclose(altitude[levels], ALTITUDE_KM, atol=1e-3):
                raise ValueError(f"not ERA5 model levels 49 to 66: {path}")
            if len(f["hours"]) != 41 or not np.allclose(np.diff(f["hours"]), 6):
                raise ValueError(f"not 41 frames at 6 h: {path}")
            lat = lat[rows]
            uv = np.stack([f["u"], f["v"]], axis=-1)[:, levels][:, :, rows]
        for n in mine:
            e = entries[n]
            y = e["centre_lat"] + OFFSETS_KM / KM_PER_DEG - lat[0]
            x = (e["centre_lon"] + OFFSETS_KM / (KM_PER_DEG * np.cos(np.radians(e["centre_lat"])))) % 360.0
            j, i = np.floor(y).astype(int), np.floor(x).astype(int)
            wy = (y - j).astype(np.float32)[:, None, None]
            wx = (x - i).astype(np.float32)[:, None]
            block = uv[e["first_frame"] - LAG:e["first_frame"] + len(HOURS)].astype(np.float32)
            south, north = block[:, :, j], block[:, :, j + 1]
            across = south * (1 - wy) + north * wy
            patch = across[:, :, :, i % 360] * (1 - wx) + across[:, :, :, (i + 1) % 360] * wx
            truth[n] = patch[LAG:]
    return truth


def build(a):
    out = a.out
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"refusing to overwrite {out}")
    truths, entries = {}, {}
    truths["ble"], entries["ble"] = tm.ble_truth(a.ble, tm.PATCHES)
    truths["era5"], era5_entries = tm.era5_truth(a.era5, tm.PATCHES, 0)
    entries["era5"] = era5_entries
    era5_paths = [Path(e["file"]) for e in sorted({e["record"]: e for e in era5_entries}.values(), key=lambda e: e["record"])]
    recut = cut(era5_paths, era5_entries)
    if not np.array_equal(recut, truths["era5"]):
        raise ValueError("cut() does not reproduce era5_patches on the ERA5 windows")
    for name, paths in (("cbottle_calibrated", a.cbottle_calibrated), ("cbottle_original", a.cbottle_original), ("gp_fitted", a.gp_fitted)):
        infos = [describe(p, False) for p in paths]  # grid, cadence, no 2021/2022
        truths[name] = cut(paths, era5_entries)
        entries[name] = [{**{k: e[k] for k in ("record", "first_frame", "start_hours", "centre_lat", "centre_lon")},
                          "file": str(paths[e["record"]]), "sha256": infos[e["record"]]["sha256"],
                          "era5_file": e["file"]} for e in era5_entries]
    error = tm.forecast_errors(tm.PATCHES, 0)
    error_sha = hashlib.sha256(error.tobytes()).hexdigest()
    if error_sha != ERROR_SHA:
        raise ValueError(f"error differs from the BLE and ERA5 samples': {error_sha}")
    same = {}
    if a.previous is not None and (a.previous / "matched.npz").exists():
        with np.load(a.previous / "matched.npz") as f:
            same = {k: bool(np.array_equal(f[k], v)) for k, v in
                    (("error", error), ("truth_ble", truths["ble"]), ("truth_era5", truths["era5"]))}
        if not all(same.values()):
            raise ValueError(f"differs from the previous build: {same}")
    checks = {"error": tm.error_checks(error)}
    for s in ALL:
        checks[s] = tm.arm_checks(truths[s], error)
        print(s, json.dumps(checks[s]), flush=True)
    manifest = {"patches": tm.PATCHES, "patch_seed": 0, "error_seed": 0, "sigma_ms": local.SIGMA_MS,
                "kernel": {"horizontal_km": tm.KERNEL.horizontal_km, "altitude_km": tm.KERNEL.altitude_km,
                           "hours": tm.KERNEL.hours, "n_features": tm.KERNEL.n_features},
                "error_sha256": error_sha, "previous_arrays_equal": same or "previous data not reachable",
                "rule": "every source cut with era5_matched's entries (window index, first frame, centre) per patch index",
                "train": entries, "checks": checks}
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "matched.npz", error=error, **{f"truth_{s}": truths[s] for s in ALL})
    manifest["data_sha256"] = local.sha256(out / "matched.npz")
    with (out / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps({"error_sha256": error_sha, "previous_arrays_equal": manifest["previous_arrays_equal"],
                      "data_sha256": manifest["data_sha256"]}), flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "train":
        return tm.main(argv)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["build"])
    p.add_argument("--ble", type=lambda s: Path(s).resolve(strict=True), required=True)
    p.add_argument("--era5", nargs=3, type=lambda s: Path(s).resolve(strict=True), required=True)
    for name in NEW:
        p.add_argument("--" + name.replace("_", "-"), nargs=3, type=lambda s: Path(s).resolve(strict=True), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--previous", type=Path)
    build(p.parse_args(argv))


if __name__ == "__main__":
    main()
