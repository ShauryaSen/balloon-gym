# Plan: wind sources -> records (2026-12-13)

Scope: everything that turns winds into `.npz` records balloongym reads: splits, ERA5 test and train records,
generator export, raw cBottle, BLE's VAE, a random GP, and the forecast each one gets. Plan only: nothing built,
committed or launched.

Labels: **measured** = read from our files/logs today; **cited** = from code or docs (path given); **assumed** = estimate.

## 0. Facts that constrain everything

- **The contract every source must meet.** `sim.wind.load_record` reads u, v (time, alt, lat, lon), hours, altitude_km,
  latitude, longitude, optional forecast_u/v (cited: `v2/balloongym/sim/wind.py`). Station keeping's observation
  size is `7 + 3(2L-1)` and its altitude feature is rescaled over `levels[0]..levels[-1]`
  (`sim/station_env.py: observe, obs_size`), so **every source must carry the same 18 `altitude_km` values**
  (`era5.level_altitude_km(49..66)`, 20.22 to 14.33 km). Otherwise a policy trained on one source cannot run on another.
- **An episode needs 84 h of continuous wind**: 24 h history for the persistence forecast + 48 h episode + 12 h
  margin (`records.HISTORY_HOURS`, `MARGIN_HOURS`; station keeping is 2 days, `tasks.py`). One cBottle block is
  12 frames 6 h apart = 66 h, so **generator blocks must be chained**.
- **The trainer takes one `Wind`** (`scripts/train_qrdqn.py` -> `records.open_wind` -> one record). A 13-year
  archive (~31 GB at float16) does not fit one GPU, so training needs a pool of segments rotated from disk. That
  is the training workstream's change; this plan delivers **fixed-shape segments plus a manifest** so a pool needs
  no recompiles.
- Existing state (measured): balloongym's own split records (`era5_tropics_2021-07_l18_1h.npz` etc.) are **not built**
  on Unicorn (`/share/dean/rs2656/balloongym/records` doesn't exist). Unicorn's `~/balloongym` is the **old layout,
  not v2** (no `balloongym/` package, no `.venv`). The real-wind QR-DQN runs used balloon-sim's
  `~/balloon-records/era5_tropics_*_l18_1h.npz` (2 degree ERA5 points, hourly, 240 h, 30S-30N, with forecast_u/v, 358 MB each).
- ERA5 band data on HEALPix (cited: `stratodiff/tools/era5_cbottle_fields.py`): `/scratch/sps252/era5_cbottle/<YYYY-MM>.band.npy`
  is (time, 36, 49152) float16 **m/s**, NEST order, interleaved u49, v49, u50, ..., 6-hourly, ERA5 0.25 deg bilinear
  to nside 256, then the mean of 16 children (nside 64). 2007-2019 and 2021-2022, no 2020. ~160 GB for all 81 channels
  (cited: `generator-checklist.md`); the band part alone is ~79 GB (assumed: 124 frames x 36 x 49152 x 2 B x 180 months).
- Sampling speed (measured): `cb-eval-full` (job 802381) generated 100 dates x (original 45-ch block + fine-tuned
  81-ch block) in 3 h 05 min on one RTX 6000 Ada, so **at most ~1 min per fine-tuned block**, batch 1, EDM Heun 18
  steps. I use 1-2 min/block below.
- Resolution sensitivity (measured, `fidelity-results-2026-11-17.md`, MPC TWR50 drop vs 2 deg hourly truth):
  6 h frames -0.024, 4 deg grid (grid:2) -0.042, 2 levels only (levels:2) -0.327. So time and grid coarsening cost
  little; losing levels costs a lot, which is why raw cBottle is expected to fail.

## 1. The record unit: a 240 h segment

One unit for every training source: **240 h, 6-hourly (41 frames), 30S-30N, 1 degree (61 x 360), the 18 levels,
float16, no stored forecast**, one file per segment, plus `manifest.json` per source directory.

- 240 h = the sweeps' record length. Start window 24..180 h, so 27 distinct starts per segment at 6 h steps.
- Size: 41 x 61 x 360 x 18 x 2 x 2 B = **65 MB/segment** (float16; load_record casts to float32 -> 130 MB in memory,
  260 MB with the persistence copy).
- 13 years (2007-01-01 to 2019-12-31, 113,952 h) = **474 non-overlapping segments, 31 GB** per source.
- Same shape for ERA5-coarse, generator, raw cBottle and GP, so one jitted trainer serves all.

## 2. Splits (`balloongym/records.py`)

Keep `PERIODS`/`sweep` as they are (back-compat). Add sources as directories under `$BALLOONGYM_RECORDS`:

| name | what | segments | size (f16) |
|---|---|---|---|
| `era5` | 2007-2019 from band files, 1 deg, 6 h | 474 | 31 GB |
| `era5_val` | 2021 from band files, same format | 36 | 2.3 GB |
| `era5_test` | 2022 full detail (section 3) | 36 | 54 GB at 0.5 deg |
| `era5_test_coarse` | 2022 from band files, training format (optional, cheap) | 36 | 2.3 GB |
| `gen` | our generator, dates matched to `era5` | 474 | 31 GB (+69 GB HEALPix kept) |
| `cbottle` | raw cBottle-video, 200/50 hPa filled to 18 levels | 474 | 31 GB |
| `gp` | random GP, moment-matched to `era5` | 474 | 31 GB |
| `ble` | BLE's VAE, one sample per episode (section 6) | 12,798 samples in banks | 6 GB |

Code:
- `records.py`: `SOURCES`, `source_dir(name)`, `segments(name, years=None, seed=None) -> list[Path]` reading
  `manifest.json` (`{source, grid_deg, step_hours, altitude_km, segments: [{file, start_time, year, matched_to}]}`),
  and `SCALING_YEARS = (1, 3, 6, 13)`. `open_wind` gains `"source:<name>[:<years>]"`, returning the list for the pool.
- New `balloongym/export.py` (numpy only): `ALTITUDE_KM` (the canonical axis), `TROPICS_1DEG` grid,
  `segment_record(u, v, hours, lat, lon, meta) -> dict`, `check_contract(path)` (keys, shapes, exact altitude axis,
  finite, speed range), `fill_levels_logp(lower, upper, p_lower, p_upper)` (section 5).
- `balloongym/healpix.py`: `to_latlon(x_nest (..., 49152), lat, lon)` with earth2grid's bilinear HEALPix->lat-lon
  regridder (lazy import). earth2grid/torch are not in v2's venv: run exports in `~/envs/cbottle` with v2 on `PYTHONPATH`.
- Data-scaling subsets: `segments("era5", years=k, seed=s)`. See decision D6.

## 3. Full-detail ERA5 test (2022)

Today's balloongym records are ERA5 **points every 2 degrees**, hourly, all 18 levels, 30S-30N, from ARCO's
model-level store (cited: `era5.py`, `TROPICS = Layout("tropics", LEVELS, 30.0, 1)`). ARCO is chunked one hour x
18 levels x whole globe, so download time doesn't depend on the output grid: **~6 s per hour of ERA5**
(cited: `make_record.py` docstring).

How much: TWR50's spread across launches is ~0.28 (measured, fidelity sweep). For a +/-0.03 95% interval,
~350-400 launches (assumed; paired comparisons on the same launches need fewer). **36 segments of 240 h, 3 per month
(starting on the 1st, 11th and 21st), ~11 launches each = ~400 launches over all of 2022**: both seasons, so the
result isn't one month's QBO phase.

| grid (hourly, 18 levels, 30S-30N, 241 frames) | per segment f32 | 36 segments f16 |
|---|---|---|
| 2 deg points (today's) | 0.19 GB | 3.5 GB |
| 1 deg | 0.76 GB | 14 GB |
| **0.5 deg (recommended)** | 3.0 GB | **54 GB** |
| 0.25 deg native | 12 GB | 217 GB |

Build: generalise `era5.build`/`cut` to a `Layout(resolution_deg=0.5)` and arbitrary windows
(`month_hours` -> `window_hours(start, hours=240, history=0)`, since the segment's first 24 h are its history).
`scripts/make_record.py --segments 2022 --deg 0.5 --out $R/era5_test`, one Slurm job per month (3 segments), 8 CPU,
24 GB. 8,676 h x 6 s = 14.5 h sequential, **~1.2-1.5 h wall as 12 parallel jobs** (assumed: ARCO throughput
scales). dean-compute-02 reached ARCO for era5_cbottle, so it has egress (measured indirectly). Write to
/scratch on dean-compute-02, not /share/dean.

`era5_test_coarse` (2022 from band files, training format) costs minutes and separates "test is finer than
training" from "test is a different year".

## 4. Coarsened ERA5 training records from the HEALPix band files

**Yes, derive them from `/scratch/sps252/era5_cbottle/*.band.npy`; no re-download.** The values are already ERA5
u, v on levels 49-66, 6-hourly, ~1 degree. It is also the right choice scientifically: the ERA5 arm then sees
exactly what the generator was trained on, through exactly the same HEALPix->lat-lon export as the generator's
output, so the only difference between the two arms is real vs generated.

- `scripts/export_era5_band.py --years 2007-2019 --name era5` (also `2021 -> era5_val`, `2022 -> era5_test_coarse`):
  memory-maps consecutive months (segments cross month boundaries), cuts 474 x 41-frame segments, de-interleaves
  36 -> u, v (18 levels, top-down as ERA5), `healpix.to_latlon` onto 30S..30N x 0..359 at 1 degree, then writes
  `segment_record` + manifest. `start_time` comes from `<month>.times.npy`.
- Cost: reads ~79 GB of band data from local /scratch; regridding is 18,993 frames x 36 fields (assumed **<1-2 h
  on dean-cpu-01 or a dean-compute-02 CPU slot**). Output 31 + 2.3 + 2.3 GB.
- Check: an export of 2021-07 against balloon-sim's 2 degree hourly `era5_tropics_2021-07-16_l18_1h.npz` at the
  shared points and hours: RMS difference ~1-2 m/s expected from HEALPix averaging (assumed); a big number means
  an axis or order bug.

## 5. Other sources

**Raw cBottle** (original cBottle-video, 45 ch, U/V at 200 and 50 hPa, nothing in between; cited:
`cbottle-2026-10-21.md`). Same chained generation as ours (section 7), same 474 dated segments, keep only
U200, V200, U50, V50 (7.7 GB HEALPix). Fill the 18 levels **linearly in log-pressure**. Above 11 km our altitude
is `11 + 6.3416 ln(22632/p)`, so that is exactly linear in altitude between z200 = 11.78 km and z50 = 20.58 km:
`u(z) = u200 + (z - z200)/(z50 - z200) * (u50 - u200)`. That gives a straight profile with no layers, which the
levels:2 ladder (-0.33 TWR50, measured) says controllers can't steer on. That is the point of this baseline: say so in
the paper. Code: `export.fill_levels_logp`; de-normalise with cBottle's `dataset_3d.get_mean/get_std` for those 4 channels.

**Random GP.** balloongym has `wind.synthetic()` (random Fourier features, ~1,000 km / 1.5 km / 24 h, hand-set
westerly-to-easterly mean) and `sim/belief.py` (random-feature GP draws with the forecast-error kernel
544 km / 1.3 km / 9.1 h). Neither is fitted to winds. Plan: `wind.gp_field(seed, hours, grid, mean_profile, std_profile,
lengths)` generalising `synthetic()` (same random-feature trick, Matern-like spectrum), with **per-level mean and std
and the three correlation lengths fitted to `era5` (2007-2019)**. `fit_kernel.py` in balloon-sim already fits lengths
(read it, don't modify it; port the fit). `scripts/make_gp_records.py --name gp --like era5` writes 474 segments
on the same grid. CPU, minutes (assumed).

**BLE's winds** (cited: google/balloon-learning-environment, `generative/vae.py`, `env/generative_wind_field.py`,
read today). `GenerativeWindFieldSampler.sample_field`: 64 normal latents -> `vae.Decoder` with params
`models/offlineskies22_decoder.msgpack` -> field (21, 21, 10, 9, 2): x, y each **+/-500 km (50 km spacing)** around
the station, **10 pressures linear 5,000-14,000 Pa** (50-140 hPa, i.e. ~20.6-14.0 km; it covers our 52.9-133.9 hPa band),
**9 times 0-48 h (6 h)**, u, v in m/s. Outside the box it clamps to the edge. After 48 h it "boomerangs" in time.
In BLE, the truth is this field + simplex noise and the forecast is the field itself.
- Export: vendor the decoder (`balloongym/ble_vae.py`, Apache-2.0 notice) and the msgpack
  (`balloongym/sim/data/`, ~MBs; downloading it needs your OK). Map km to degrees at the equator (110.57 / 111.32
  km/deg, `degrade.py`'s constants): a +/-4.5 degree box centred on (0, 180). Interpolate pressure to our 18 altitudes
  (linear in log-p), time to 6-hourly -24..84 h with BLE's boomerang (15 frames).
- Shape: each sample is one local episode, so it **needs a small env change**: records may carry
  `station_lat/station_lon` (the box centre), and `missions_for` uses it instead of drawing a station.
  Without that change, launches would land anywhere in the box.
- Count: one sample per ERA5 start, 474 x 27 = **12,798 samples**, packed as banks of 1,000 (`(N, 15, 18, 21, 21)`
  per component). 6 GB f16. Decoder time: seconds-minutes on CPU (assumed).

## 6. Forecasts per source (how the env uses forecast_u/v)

- **Station keeping:** `wind.load` takes `forecast_u/v` if the record has it, else `persistence(truth, 24 h)`
  (frame shift: 4 frames at 6 h, 24 at 1 h). The env uses `wind.earlier` for the observation and belief prior, and
  sets the belief's sigma to `error_size(truth, earlier)` over 10S-10N (`env.StationEnv.build`). The measured
  kernel (`measured-kernel-2026-11-18.json`) gives the shape (cited: `env.py`, `DESIGN.md` 4.4, 9.1).
- **Fleet tasks:** the forecast is the truth minus a GP error (sigma 3.2 m/s); it doesn't depend on the source.
- Per source, with the recommended D5 (persistence for every source, none stored):
  - era5 / era5_val / gen / cbottle / gp: persistence inside the segment. The first 24 h are history, so
    `start_window` never uses the frozen first-day frames. Sigma is each source's own day-old change, so a source
    with too-slow or too-fast evolution trains the policy on the wrong uncertainty level. That is part of what the
    transfer test measures.
  - era5_test: persistence on the hourly truth (shift 24).
  - ble: persistence on the boomeranged field. The history is the reflection of 0..24 h, so at launch the "forecast"
    is the truth 24 h *ahead*, mirrored. That's an artifact. The BLE-faithful alternative stores `forecast = VAE field`
    and `truth = VAE + BLE simplex noise` (`degrade.BLE_SIMPLEX` is already ported); sigma would then be ~0.64 m/s,
    about a fifth of a day-old forecast's error (cited: `protocol.SHIFT_SIGMA_MS`).

## 7. Generator export

`stratodiff/tools/cbottle_generate_segments.py` (new; builds on `cbottle_eval_sample.generate` and `load_finetuned`):

- One **segment = a chain of 4 blocks**: block 1 unconditional (`FrameMasker(keep_frames=[])`), blocks 2-4 reveal the
  previous block's last 2 frames, all 81 normalised channels (`FrameMasker(keep_frames=[0, 1])(batch,
  condition_to_insert=prev)`), as cBottle's own `VideoAutoregression.step_forward(num_conditioning_frames=k)` does.
  That gives 12 + 3 x 10 = 42 frames; keep 41 (240 h). The fine-tune was trained with cBottle's FrameMasker (random 0.3, block 0.25,
  interpolation 0.1, none 0.35; cited: `cbottle_finetune.py` docstring), so a revealed past is in-distribution.
  **The fixed model must keep that masking.** Confirm with the fine-tune worker.
- Conditioning per segment = the matched ERA5 segment's dates: AMIP SST (`cf.sst_condition(times)`), day of year and
  second of day advanced 60 h per block, label ERA5. Seed = segment index (and a different base seed for the 4x set).
- Output: de-normalise the band with the run's `stats.npz`, reorder PAD->NEST, save `<seg>.band.npy` (41, 36, 49152)
  f16 (145 MB; 69 GB for 474), then `scripts/export_healpix_segments.py --name gen` uses the same `healpix.to_latlon`
  as section 4. Raw cBottle: `--model original`, 4 channels kept.
- Slurm: array of 4 shards on dean-compute-02 (`--gres=gpu:nvidia_rtx_6000_ada_generation:1`, 8 CPU, 96 GB as the eval
  job), resumable per segment.

| set | blocks | GPU-h at 1-2 min/block | wall on 4 GPUs |
|---|---|---|---|
| gen, 13 y matched | 1,896 | 32-63 | 8-16 h |
| cbottle raw, 13 y matched | 1,896 | 32-63 (45 ch, a bit less) | 8-16 h |
| gen 4x stretch of 13 y | 7,584 | 126-253 | 32-63 h: not by Dec 16 |
| seam/drift check (20 segments) | 80 | 1.5-3 | <1 h |

Speedups (assumed, untested): batch 4-8 independent segments per call (our loop isn't bound by
VideoAutoregression's batch 1), maybe 2-3x; 10-12 Heun steps instead of 18, ~1.6x, needs a quality check.

Seam and drift check before the big run: per chain position (frames 0-41), the band's std and tropical-mean u vs
ERA5, and the frame 11->12 change vs within-block 6 h changes (`cbottle_eval_metrics.py`'s functions).

## 8. Order, dependencies, timeline

| when | step | needs |
|---|---|---|
| Dec 13-14 | v2 checked out on Unicorn (e.g. `~/balloongym-v2`, records on `/scratch/sps252/records`), `records.py`/`export.py`/`healpix.py`, `check_contract` | /scratch free space (not verified: ssh to dean-compute-02 failed host-key from the login node) |
| Dec 14 | `era5`, `era5_val`, `era5_test_coarse` exported; GP fitted and written; 2022 test download jobs | CPU only |
| Dec 14 | BLE decoder vendored and exported; env `station_lat/lon` override | your OK to download BLE's msgpack |
| Dec 14 | chain script + seam check on the current `cbottle_ft/net.pt` | 1 GPU, ~2 h |
| Dec 14-15 | final generator -> gen (8-16 h), then raw cBottle (8-16 h) | final checkpoint and its sampling command from the fine-tune worker; GPUs shared with RL training |
| Dec 15 | export + contract checks; manifests to the training workstream | trainer's segment pool |
| Dec 16 | 4x stretch only if batching made it cheap | |

## 9. Risks

1. **The final generator is late.** Everything generator-side slips one-for-one. ERA5, GP, BLE and the test set don't depend on it, so do them first.
2. **GPU contention.** 64-126 GPU-h of sampling competes with RL training on 4 shared GPUs. Mitigations: batching and raw cBottle at fewer segments (D9).
3. **Chain seams or drift** (block-to-block jumps, QBO-like drift). If the seam check fails, use overlapping chains with 4 revealed frames (8 new per block: 5 blocks per segment, +25% cost).
4. **The trainer can't take a segment pool in time.** Fallback: concatenate N segments into one longer record (time axis with gaps between segments marked; starts must not straddle a gap). That needs a `start_window` change.
5. **Altitude axis mismatch** silently changes the observation size. `check_contract` must assert the exact 18 altitudes.
6. **BLE local box:** without the station override, BLE launches are meaningless. BLE's 48 h field and the time boomerang distort persistence (D5).
7. **Unverified disk:** ~200-300 GB total on dean-compute-02 /scratch (5 x 31 GB records, 69 + 8 GB HEALPix, 54 GB test).
8. **Test grid finer than all training sources:** intended (it is the "real" world), but report `era5_test_coarse` too, so the gap isn't misread.

## 10. Decisions for you (my recommendation first)

- **D1 Unit:** 240 h, 6-hourly, 30S-30N, 1 deg, f16 segments with identical shapes across sources. *Recommend yes.*
- **D2 "Matched hours":** the same 474 segments with the same calendar dates (SST and season) for every synthetic
  source. *Recommend yes.* (Alternative: match distinct start hours, with ERA5 segments overlapping by 84 h: 730 segments, +54% generation.)
- **D3 4x stretch:** don't generate 52 years. Answer "does more generated data help" with a generator scaling
  curve (1, 3, 6, 13-year equivalents subsampled from the 474), the same points as the ERA5 curve. The 3 y -> 13 y step
  is already ~4x. *Recommend this*; a true 4x only if batching gets the cost under ~40 GPU-h.
- **D4 Test detail:** 2022, 36 x 240 h segments across the year, **hourly, 0.5 deg ERA5 points**, 30S-30N, 54 GB.
  0.25 deg (217 GB, 12 GB/segment in memory) adds little. The 4 deg grid cost only 0.04 TWR50 (measured), and ERA5's
  effective resolution is ~600 km (cited via `fidelity-design-2026-11-06.md`, Bolgiani et al. 2022; not re-checked).
  Plus the cheap `era5_test_coarse`. *Recommend 0.5 deg.*
- **D5 Forecast model:** persistence (24 h) of each source's own truth for every source, fixed, so the wind source
  is the only scientific variable. BLE gets a boomeranged history. Report the BLE-faithful variant (VAE forecast +
  simplex truth) as one extra row only if time. *Recommend.*
- **D6 Data-scaling subsets:** 1, 3, 6 years drawn at random per seed (fixed by the seed), 13 = all. Variance across
  seeds then includes which years (QBO phase), instead of always the most recent years. *Recommend random-per-seed*;
  the alternative is nested recent years (2019; 2017-19; 2014-19).
- **D7 GP:** moment-matched: per-level mean and std plus three lengths fitted to `era5`, so it differs from ERA5
  only in structure. *Recommend*; the alternative is zero-mean.
- **D8 Validation (checkpoint choice):** each arm on held-out segments of its own source (pure sim-to-real). ERA5's
  is `era5_val` (2021). 2021 ERA5 is reported for all arms but not used to select. *Recommend.*
- **D9 Raw cBottle size:** the full 474 segments if the final generator lands by Dec 14 midday. Otherwise 110 segments
  (3-year equivalent), and compare all sources at the 3 y point too. *Recommend this conditional.*
- **D10 Keep the generator's HEALPix output** (69 GB) so fleet/global records can be exported later without
  resampling. *Recommend.*
