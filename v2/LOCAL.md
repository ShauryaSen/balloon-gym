# Local-patch transfer: BLE against ERA5

`scripts/transfer_local.py` trains the setup C station policy on 48 h patches 1,000 km wide, from either source.
Both score on the usual 128 launches of global 2021 ERA5 (to pick weights) and, through `transfer_eval.py`, on 2022.

## Run

From `v2/`. BLE records come first (`TRANSFER_BLE.md` has `$BLE_ENV`; about 16 s a seed, so 2.3 h for 512).

```bash
$=BLE_ENV python scripts/transfer_ble.py --variant ble-env --seeds 0-511 --out records/ble_env

python scripts/transfer_local.py --source ble --ble-manifest records/ble_env/manifest.json \
    --valid records/era5_val/*.npz --seed 1 --out runs/ble_local-s1
python scripts/transfer_local.py --source era5 --train records/era5_train/*.npz \
    --valid records/era5_val/*.npz --seed 1 --out runs/era5_local-s1

python scripts/transfer_eval.py --manifest records/era5_test_coarse/manifest.json --sigma-ms 3.2 --coast \
    --policy ble_local-s1=runs/ble_local-s1/params_best.npz --policy era5_local-s1=runs/era5_local-s1/params_best.npz \
    --out scores/local.jsonl
```

Defaults: 512 patches, `--patch-seed 0` (which ERA5 patches, the same for every training seed), 312,500 vector steps
(40M transitions). Both arms need the same `--patches`, `--valid` files and budget.

## Equal in both arms

- 21 × 21 nodes over ±500 km, the 18 ERA5 model levels, 6 h frames at hours 0 to 48.
- Station and launch at the patch centre, middle altitude, hour 0. Each episode draws one of the patches.
- Setup C, sigma fixed at 3.2 m/s, the same trainer and the same validation.
- **Out of domain:** a balloon reaching the edge ends the training episode there, as a truncation (the return
  bootstraps from the edge). No wind outside the box is read. BLE's own environment instead holds the edge wind.
  `curve.jsonl` and `trained.json` count `box_exits`; compare the two arms' counts.

## Not equal: read before interpreting a gap

- **Forecast.** BLE: its VAE field, truth adds its simplex noise (about 1.1 m/s RMS per component, measured on
  2 seeds here and in `TRANSFER_BLE.md`). ERA5: the field 24 h earlier (5.2 m/s RMS per
  component within 10° of the equator, measured on the 12 train and 12 validation records). The policy is told
  sigma 3.2 m/s in both arms and at validation: that is the project's shared correction scale, not either error.
  Validation and test use persistence, so the BLE arm also changes forecast type at test. The arms compare
  "BLE as a training world" with "ERA5 as a training world", not the winds alone. Each run's manifest records
  `train_forecast_error_rms_ms`.
- **Persistence on BLE is not possible.** BLE has nothing before hour 0, and the adapter mirrors the field there,
  so a day-old forecast would contain future truth. `--variant vae` records are refused.
- **Resolution.** ERA5 is interpolated from 1° (111 km) to the 50 km nodes, so it has no structure below about 1°.
- **Geography.** BLE has no latitude, date or season. ERA5 patch centres are uniform in ±10° latitude, all
  longitudes, from the files given, and each is moved to the equator (east distance uses the centre's cosine).
- **BLE's axes may be transposed** (`TRANSFER_BLE.md`, limitation 6). The records keep what BLE's runtime reads.
- Decoder training years: not checked here.

## Limits

- Test launches fly the global record, so they can go past the 500 km seen in training. Same for both arms.
- These are not comparable one for one with the global-record arms (`limited`, `archive`, `gp`, ...): the box, the
  per-episode patch draw and the edge rule differ. `era5_local` is the control for `ble_local`.
- `transfer_summary.py` accepts neither name yet; summarise `scores/local.jsonl` separately.
- Checked only on CPU (unit tests and the smoke below). No GPU run of this trainer, nothing learned. The 512
  patches take about 0.6 GB of GPU memory (computed). Only 12 `ble-env` records exist so far; 512 need generating.

## Paired smoke on Unicorn (job 981575, 2026-12-14, passed)

`scripts/transfer_local_run.sh`: both arms with 12 patches, 20 vector steps (2,560 transitions), 12 validation
launches, one seed, 2 CPU cores, then checks on the same records. From the laptop, in `v2/`, into a directory that
does not exist yet:

```bash
ssh unicorn 'mkdir -p balloongym-transfer/local1/scripts'
rsync -a --exclude __pycache__ balloongym unicorn:balloongym-transfer/local1/
rsync -a scripts/{transfer_local.py,transfer_train.py,evaluate.py,transfer_local_run.sh} unicorn:balloongym-transfer/local1/scripts/
ssh unicorn 'bash -lc "cd ~/balloongym-transfer/local1 && sbatch scripts/transfer_local_run.sh"'
```

Measured: 1 min 21 s in all (about 33 s an arm), 6.4 GB peak. Outputs are in
`~/balloongym-transfer/local1/runs/local1/smoke-981575/`, the log in `local1/smoke-981575.log`.

- Matched: the two arms had the same validation panel, initial weights, training launches and exploration.
- Forecast: BLE's was its stored field (1.05 m/s RMS), ERA5's exactly the truth 24 h earlier (4.96 m/s), and
  validation used persistence.
- Truncation: 20 steps are 1 h, so training had no box exit. Holding altitude for a whole episode instead, the
  balloon left the box in 6/12 BLE patches (median 20 h) and 10/12 ERA5 patches (median 22 h).
- TWR50 0.068 (BLE) and 0.070 (ERA5) is an untrained policy, not a result.

Before full training: decide what forecast the BLE arm sees and what sigma both arms get.
Full-run time, assumed from the global-record GPU jobs (981125, 981126: about 4,900 vector steps a minute): a bit
over 1 h per arm and seed.

Tests (no downloads): `python -m pytest tests/test_transfer_local.py`.
