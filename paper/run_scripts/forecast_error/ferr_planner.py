"""ferr1: ref2's score_planner.py (unchanged flight path) on the 2021 validation launches only, with one added,
flag-guarded option: --error-sigma S plans on the forecast  truth - (S / 3.2) * e  instead of the 24 h persistence
forecast, e being the record's stored error field (scripts/ferr_errors.py; its hash is checked). Without the flag
the wind is ref2's `load(record)`, byte for byte the default path.

    python scripts/ferr_planner.py --records RECORDS --controller mpc [--error-dir DIR --error-sigma S] --only-window I --out rows.jsonl
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import balloongym as bg  # noqa: E402
from balloongym import splits  # noqa: E402
from balloongym.wind import Wind, load, load_record  # noqa: E402

E_SIGMA = 3.2  # the stored fields are drawn at this size


def stored_error_wind(path: Path, error_dir: Path, sigma: float) -> Wind:
    manifest = json.loads((error_dir / "manifest.json").read_text())
    entry = next(e for e in manifest["records"] if Path(e["record"]).name == path.name)
    raw = (error_dir / entry["file"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == entry["sha256"], "stored error changed"
    e = np.load(error_dir / entry["file"])
    truth = load_record(str(path))
    assert e.shape == truth.uv.shape
    return Wind(truth, truth._replace(uv=truth.uv - np.float32(sigma / E_SIGMA) * e))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--records", required=True)
    a.add_argument("--controller", action="append", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--error-dir", type=Path)
    a.add_argument("--error-sigma", type=float)
    a.add_argument("--seeds-per-window", type=int, default=0)
    a.add_argument("--only-window", type=int, default=-1)
    x = a.parse_args()
    assert (x.error_dir is None) == (x.error_sigma is None)
    split = "valid2021"  # ferr1 never flies 2022
    task = bg.task("station_keeping")
    print(json.dumps({"task": repr(task.task), "planner": repr(task.planner), "sigma": task.belief.sigma,
                      "forecast": "persistence (default)" if x.error_sigma is None else f"stored GP error at {x.error_sigma} m/s"}), flush=True)
    windows = splits.get(split).windows
    if x.only_window >= 0:
        windows = windows[x.only_window: x.only_window + 1]
    out = Path(x.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("w") as f:
        for name in x.controller:
            for w in windows:
                seeds = w.seeds[: x.seeds_per_window] if x.seeds_per_window else w.seeds
                path = splits.record_path(x.records, w)
                assert "2021" in path.name
                wind = load(str(path)) if x.error_sigma is None else stored_error_wind(path, x.error_dir, x.error_sigma)
                began = time.time()
                res = bg.evaluate(task, wind, name, seeds=seeds)
                for i, s in enumerate(seeds):
                    row = {"controller": name, "split": split, "window": w.start.isoformat(), "month": w.start.month,
                           "error_sigma": x.error_sigma, "launch_seed": int(s), "start_hours": float(res["start_hours"][i]),
                           "twr50": float(res["score"][i]), "ticks": int(round(float(res["score"][i]) * task.n_moves)),
                           "n_moves": task.n_moves, "seconds": float(res["seconds"][i])}
                    f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"{name} sigma={x.error_sigma} {w.start:%Y-%m}: TWR50 {np.mean(res['score']):.4f} over {len(seeds)} in {time.time() - began:.0f} s", flush=True)
    tmp.rename(out)


if __name__ == "__main__":
    main()
