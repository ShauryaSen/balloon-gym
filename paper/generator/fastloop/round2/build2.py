"""Round-2 fast-loop weather candidates, built on CPU from existing records (no cBottle run, no 2021/2022 read).

    python build2.py OUT_DIR        # writes OUT_DIR/<candidate>/2019-MM-16.npz, months 01 04 07

Uses variants.py (../variants.py, cluster copy fast1/fastloop) for loading, the zonal-mean split, per-latitude
36 x 36 wave covariance pooled over +/-2 rows, matrix square roots and the cached ERA5 2007-2019 archive
covariance (cov_era5_2007_2019_MM.npz: the archive window nearest the 16th in each year 2007-2019).

  cal            calibrated level-noise windows as exported (used directly, not rewritten here)
  cal_size       cal mean + cal waves with each (latitude row, level, u|v) amplitude rescaled to the ERA5
                 2007-2019 standard deviation of that month: diagonal scale sqrt(diag C_ref / diag C_cal).
                 cal's level x (u, v) correlation is kept exactly.
  cal_b          cal mean + cal waves recoloured exactly as round-1 b: T = C_ref^1/2 C_cal^-1/2 per latitude row
  cal_early      cal truncated to frames 0..15 (0-90 h). With the launcher's fixed 24-h history and 12-h margin
  limited_early  ERA5 2019 truncated the same way   -> starts at 24 or 30 h, every flown hour lies in 24-78 h,
                 the "first third" where the calibrated windows match ERA5 (segments_tables.md).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "balloongym-transfer/fast1/fastloop"))
import variants as V  # noqa: E402

ROOT = Path.home() / "balloongym-transfer"
CAL = ROOT / "cbottle/calibrated/tuned/2019-{m}-16.npz"
ERA = ROOT / "records/era5_train/era5_tropics_2019-{m}_l18_6h.npz"
CACHE = ROOT / "fast1/fastloop"
EARLY = 16  # frames 0..15 = 0..90 h


def save_cut(path, src, n, note):
    path.parent.mkdir(parents=True, exist_ok=True)
    with np.load(src) as d:
        meta = {k: d[k] for k in d.files}
    assert meta["u"].shape[0] == len(meta["hours"]) == 41
    for k in ("u", "v", "hours"):
        meta[k] = meta[k][:n]
    meta["source"] = np.array(f"{meta['source']} | fastloop round2 {note}")
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **meta)
    tmp.replace(path)
    print("wrote", path, meta["hours"][[0, -1]], flush=True)


def main(out):
    out = Path(out)
    for m in ("01", "04", "07"):
        tgt = lambda v: out / v / f"2019-{m}-16.npz"
        cal = Path(str(CAL).format(m=m)).resolve()
        g, gmeta = V.load(cal)
        gm, ga = V.split(g)
        cg = V.row_cov(ga)
        ca = V.archive_cov(m, CACHE)  # ERA5 2007-2019 only (asserted by its file list)
        files = [str(f) for f in np.load(CACHE / f"cov_era5_2007_2019_{m}.npz")["files"]]
        assert len(files) == 13 and all(2007 <= int(f.split("_")[2][:4]) <= 2019 for f in files), files
        if not tgt("cal_size").exists():
            s = np.sqrt(np.einsum("lii->li", ca) / np.einsum("lii->li", cg))  # (lat, 36)
            V.save(tgt("cal_size"), gm + ga * s.T[None, :, :, None], gmeta,
                   "cal_size: calibrated waves rescaled per level/u,v/row to ERA5 2007-2019 std")
            print(m, "cal_size scale min/median/max", s.min(), np.median(s), s.max(), flush=True)
        if not tgt("cal_b").exists():
            t = V.msqrt(ca) @ V.msqrt(cg, inv=True)
            V.save(tgt("cal_b"), gm + V.apply(t, ga), gmeta, "cal_b: calibrated waves recoloured to ERA5 2007-2019 covariance")
        if not tgt("cal_early").exists():
            save_cut(tgt("cal_early"), cal, EARLY, "cal_early: frames 0-15 (0-90 h)")
        if not tgt("limited_early").exists():
            save_cut(tgt("limited_early"), Path(str(ERA).format(m=m)), EARLY, "limited_early: frames 0-15 (0-90 h)")


if __name__ == "__main__":
    main(sys.argv[1])
