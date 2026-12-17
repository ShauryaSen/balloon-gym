# BLE's generator as a wind source

`scripts/transfer_ble.py` writes winds from Google's balloon-learning-environment (BLE) as BalloonGym records. Every
value comes from BLE's `GenerativeWindFieldSampler`, `GridBasedWindField` and `SimplexWindNoise`, with its
`offlineskies22_decoder.msgpack` weights, in a local checkout (commit `72082fe`; weights sha256 `f18da7f5…`, both
stored in each record).

## Run

From `v2/`. No network: everything is in this laptop's uv cache. Python 3.14 is used because it is the version the
cache has a `msgpack` for, and BLE's noise needs `opensimplex` 0.3.

```bash
BLE_ENV="uv run --offline --no-project --python 3.14 --with flax==0.12.10 --with jax==0.11.2 --with jaxlib==0.11.2 \
  --with numpy==2.5.4 --with scipy==1.18.1 --with opensimplex==0.3"
$=BLE_ENV python scripts/transfer_ble.py --variant vae --seeds 0-323 --out ~/balloongym-transfer/records/ble_train
$=BLE_ENV --with pytest python -m pytest tests/test_transfer_ble.py
```

(`$=BLE_ENV` is zsh; in bash write `$BLE_ENV`.) `--ble-repo` points elsewhere than `~/Dev/balloon-learning-environment`.
Unicorn has neither the checkout nor this environment: generate here and copy the directory.

## What a record holds

| | |
|---|---|
| `u`, `v` | (15 times, 18 levels, 21 latitudes, 21 longitudes), m/s, float32 |
| `hours` | -24 to 60 every 6 h |
| `altitude_km` | the other transfer records' 18 ERA5 model levels, 49 to 66, top down |
| `latitude`, `longitude` | BLE's 21 nodes over ±500 km, put at 0°N 180°E: ±4.50°, 0.45° apart |
| `forecast_u`, `forecast_v` | `ble-env` only |
| `station_lat`, `station_lon` | the box centre. Nothing reads these yet |

| `--variant` | truth | stored forecast | time per seed |
|---|---|---|---|
| `vae` | the VAE field | none: the reader builds 24 h persistence, as for ERA5 and the GP | 0.9 s, 0.95 MB |
| `ble-env` | VAE field + BLE's simplex noise, BLE's `get_ground_truth` | the VAE field | 16 s, 1.9 MB |

`vae` is the one that matches the transfer pipeline, which rebuilds persistence for every source and so would drop
`ble-env`'s forecast. `ble-env` is what a BLE agent actually flies in.

**Levels.** BLE has 10 pressures, linear from 50 to 140 hPa. Ours (53 to 133 hPa) are read by BLE's own
interpolation, linear in pressure. Nothing is clipped. 10 native levels do not become 18 independent ones.

**Time.** BLE's field covers 0 to 48 h, exactly one episode. The trainer needs 84 h, so:

- 48 to 60 h is BLE's own reflection (`t -> 96 - t`), seen only by a planner looking past the end.
- -24 to 0 h mirrors the field (`t -> -t`). **This is ours, not BLE's.** It is never flown, but it is what
  persistence reads during the first 24 h.

Each record gives one start, at hour 0.

## Comparison limitations

1. **Persistence is not equally hard across the episode** (measured, 12 seeds, RMS per component): 1.8 m/s for
   hours 0–24, where it reads the mirrored history, against 3.0 m/s for hours 24–48, a real day-old BLE field.
2. **A 1,000 km box, not the globe.** Outside it the wind is held at the edge, as in BLE. Mean speed is 7.5 m/s,
   about 1,300 km of drift in 48 h, so a balloon that does not steer leaves the box (coast TWR50 0.03 on seed 0).
   The record is not tiled or wrapped.
3. **The station is not at the box centre.** balloongym starts the balloon on its station and draws it inside the
   record less 3° margins, keeping only draws whose unused 300 km downwind goal also fits. On seed 0's record all
   256 launches had the station 1.16 to 1.50° west of centre, on the upwind side (median 169 km off centre).
   BLE has the station at the centre and launches the balloon up to 200 km from it.
4. **One sample is 48 h of one local field.** ERA5 training is 12 windows of 240 h over all longitudes. The trainer
   flies one record per 960 vector steps, so 312,500 steps can use about 325 records, hence `--seeds 0-323`
   (290 s, 296 MB). All 324 draw their launches; day-old error 0.8 to 3.5 m/s, median 2.0.
5. **No season, date or latitude** in BLE's field.
6. **BLE's axes look transposed** (measured, 20 seeds, horizontal divergence over velocity gradient): 1.40 as BLE's
   environment reads the decoder output (first axis east), 0.00 with the first two axes swapped. The decoder is built
   to be divergence-free, so it was likely laid out (north, east). The records keep BLE's runtime reading, which is
   what every BLE agent has flown.
7. **`ble-env` loses some noise between nodes.** At the nodes the noise is BLE's (RMS 1.06 m/s). Halfway between
   them BLE's continuous noise is 1.07, the record's linear blend 0.78, and they differ by 0.71 RMS.
8. The latents are BLE's for `PRNGKey(seed)`, but drawn by jax 0.11, not BLE's pinned 0.3. Identical draws across
   the two versions are assumed, not checked.

## What cannot read these yet

- **`scripts/transfer_train.py` rejects them.** `describe()` requires 1° spacing, at least ±25° latitude and
  longitudes 0 to 359. For BLE training records it needs to skip those three checks (keep the 18 levels, 6 h and
  84 h ones). `train.train_transfer` itself runs on both variants (80-step CPU smoke run, no learning claimed).
- **`scripts/transfer_eval.py`** is for the 2022 test months. These records are training input only.
- **Centring the station** needs `missions_for` to use `station_lat`, `station_lon` (limitation 3).
