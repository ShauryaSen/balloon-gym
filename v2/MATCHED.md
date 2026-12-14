# Matched forecast error: BLE against ERA5

`scripts/transfer_matched.py` asks what changes when only the training winds change. It flies `transfer_local.py`'s
patch trainer on 324 BLE and 324 ERA5 patches, both with the same forecast error.

## Run

From `v2/`. Run `build` once (CPU, seconds, 0.56 GB) where the 2019 ERA5 records and a copy of `ble_train_324`
both are. Train every seed of both arms from that one directory.

```bash
JAX_PLATFORMS=cpu python scripts/transfer_matched.py build --ble records/ble_train_324/manifest.json \
    --era5 records/era5_train/era5_tropics_2019-{01,04,07}_l18_6h.npz --out records/matched

for arm in ble era5; do
python scripts/transfer_matched.py train --data records/matched --source $arm \
    --valid records/era5_val/*.npz --seed 1 --out runs/${arm}_matched-s1
done

python scripts/transfer_eval.py --manifest records/era5_test_coarse/manifest.json --sigma-ms 3.2 --coast \
    --policy ble_matched-s1=runs/ble_matched-s1/params_best.npz \
    --policy era5_matched-s1=runs/era5_matched-s1/params_best.npz --out scores/matched.jsonl
```

Defaults match the global arms: 312,500 vector steps, the 128 launches of 2021 to pick weights (all 12 records),
and `transfer_eval.py`'s 384 launches of 2022. Nothing is chosen on 2022.

## Equal in both arms

- **Forecast.** Truth minus `e[i]`, one draw per patch index from the simulator's GP (`sim/belief.py`: Matern 5/2
  over 544 km and 1.3 km, Matern 3/2 over 9.1 h) at sigma 3.2 m/s, not rescaled per patch. `e` reads no wind. It
  is stored once, and `manifest.json` records its hash.
- **Grid and episode.** 324 patches, 21 x 21 nodes over ±500 km, 18 levels (14.3 to 20.2 km), 6 h frames, 48 h.
- **Release.** Patch centre, on station, middle altitude, hour 0. Global validation and test launches also start
  on station at middle altitude.
- **Exit.** Reaching the box edge truncates the training episode. Validation and test are not boxed.
- **Trainer.** Setup C, correction scale 3.2. One `--seed` gives both arms the same initial weights and first patch
  indices.

## Checks

`build` prints them and stores them under `checks`. Measured 2026-12-14 on the 324 real BLE records, error seed 0:

| error | measured | kernel |
|---|---|---|
| RMS per component, m/s (u, v: 3.21, 3.21) | 3.21 | 3.2 |
| correlation at 6 h | 0.686 | 0.684 |
| correlation at 250 km east | 0.851 | 0.852 |
| correlation one level apart | 0.944 | 0.944 |

Per-patch error RMS runs from 2.50 to 4.16 (median 3.18). BLE patches: mean speed 7.2 m/s, level-to-level
difference 1.40 m/s RMS, 6 h change 0.76 m/s RMS per component. A balloon holding the middle altitude leaves the
box within 48 h in **65%** of them.

## Read before interpreting a gap

- **Exits may differ between arms.** Compare `coast_box_exit_fraction` after `build` and `box_exits` in
  `trained.json`. Faster winds mean shorter episodes and fewer states far from the station.
- **Training and test forecasts differ.** Training error is a stationary GP, the same size at hour 0 and 48.
  Validation and test use 24 h persistence. This is the same in both arms.
- **The BLE-to-ERA5 gap is not only weather.** ERA5 is interpolated from 1 degree. BLE's 18 levels come from 10
  pressures. BLE has no date or latitude, and its axes may be transposed (`TRANSFER_BLE.md`, limitation 6).
- **`era5_matched` is not `limited`.** It has 108 fixed patches per window, centred within ±10° and moved to the
  equator, each starting at least 24 h into its window. `limited` flies the global record.
- `transfer_summary.py` accepts neither name; summarise `scores/matched.jsonl` separately.
- Checked on CPU only: unit tests, and job 981692 (build and 20-step smoke of both arms on the real records).
  No GPU result yet, nothing learned.

On the real records, the shared error is 3.208 m/s per component in both arms. ERA5 patches: mean speed 9.8 m/s,
6 h change 2.76 m/s RMS, and holding altitude leaves the box in **83%** of them (BLE 65%).

## On Unicorn

From a frozen copy of `v2/` (`balloongym/`, `scripts/`): `sbatch scripts/transfer_matched_smoke.sh`, and once it
passes, `./scripts/transfer_matched_queue.sh`. The first seed gates the other nine, which run one at a time; scoring
waits for all ten. Job IDs are in [LOCAL_RUNS.md](../paper/LOCAL_RUNS.md).

Tests (no downloads): `python -m pytest tests/test_transfer_matched.py`.
