# BLE's shipped controllers on real weather, flown inside BLE

Measured Dec 16–17 2026 on the lab cluster (unicorn, CPU only). Every number in the tables is **measured** by us,
except the published reference, marked **cited**. Ledger entry: "BLE's shipped controllers on real weather inside
BLE · blereal1" in [EXPERIMENTS.md](../EXPERIMENTS.md). Tables and `ble_real.png` are rebuilt from `ble_real.json` by
`python paper/benchmark/ble_real.py`.

**In short (measured, mean TWR50 over flights, 95 % bootstrap interval).** Inside BLE, BLE's shipped `perciatelli44`
scores **34.9 % [31.7, 38.2] on BLE's generated weather** (384 seeds; published 31.78 ± 0.60 % on 10,000, **cited**)
and **26.7 % [23.8, 29.7] on real 2022 weather** (ERA5, the benchmark's 384 test launches, BLE's conventions
otherwise): 16.8 against 12.8 hours of 48. `station_seeker`: 31.7 % against 23.3 %. ERA5 2021 validation sits with
2022 (28.9 % and 23.9 %). Giving the agent a day-old ERA5 forecast in place of the true field lowers 2022 further
(19.3 %, 17.8 %); starting on the station raises it (33.0 %, 29.5 %). No balloon burst or fell; only out-of-power
endings, all `station_seeker` or `random` (7.6 % and 5.7 % of 2022 flights). August is the hardest 2022 month for
both controllers (6.6 %).

## What was flown

- **BLE as shipped.** Commit `72082fe`, source unmodified, the CPU install from [speed](speed.md) (attempt 4, Python
  3.9, jax 0.3.0). Controllers: `perciatelli44` (Loon's production-derived policy), `station_seeker` (BLE's
  hand-written controller), `random` (a floor). Each flight follows `eval_lib.eval_agent`'s loop: `env.seed(i)`,
  `env.reset()`, up to 960 steps of 3 min (48 h), ended early by BLE's terminal flags.
- **Metric.** TWR50 by BLE's own `eval_lib._balloon_is_within_radius`, divided as `eval_lib` divides it: by the steps
  flown. "Hours" is the fraction of all 960 steps within 50 km × 48 h (the same as TWR50 × 48 for full flights).
  Our loop reproduces BLE's own `small_eval` output for generated seed 1 exactly (perciatelli44 0.2823, measured).
- **Configurations.**
  - `gen`: BLE's defaults (generative VAE wind + simplex noise, BLE's random station place, 2011–2014 date and
    0–200 km start offset), seeds 0–383.
  - `val`: ERA5 2021 validation, the benchmark's 128 launches. Forecast = the ERA5 field; truth = ERA5 + BLE's
    simplex noise (BLE's own `get_ground_truth`); BLE's 200·Beta(1.2, 2) start offset and start pressure seeded by
    the launch index; the station's real place and launch time (so the sun matches the weather).
  - `test`: the same on ERA5 2022, the benchmark's 384 launches. Launch index = generated seed, so `gen` seed k and
    `test` launch k share the start-offset, atmosphere and noise keys.
  - `test_f24` (sensitivity): forecast = the ERA5 field 24 h earlier at the same place and level, truth = ERA5 with
    no simplex noise (BalloonGym's forecast-error convention); BLE's start offset.
  - `test_onstation` (sensitivity): as `test`, but the balloon starts on the station (as in BalloonGym).
- **ERA5 wind inside BLE.** `Era5WindField` subclasses BLE's `WindField` and `Era5Arena` subclasses `BalloonArena`
  (keeping every RNG split); both are passed in from our script (`BalloonEnv(arena=…)`). A point (x, y) in metres
  east/north of the station goes to lat/lon by BLE's own `spherical_geometry.calculate_latlng_from_offset`; the
  record (18 ERA5 model levels 49–66, 1°, 6-hourly) is read bilinearly in lat/lon, linearly in pressure between the
  levels' pressures (52.9–133.9 hPa, ECMWF L137 at standard surface pressure, as BalloonGym's `era5.py`), and
  linearly in time. Outside 52.9–133.9 hPa the nearest level is held; latitudes past ±30° are held at the edge. The
  agent's feature column (181 levels, 50–140 hPa) therefore sees held values above 52.9 and below 133.9 hPa; the
  balloon itself never left the record's levels (table below).

<!-- TABLES BEGIN (ble_real.py writes this block) -->

### Main table: TWR50 inside BLE (measured)

Mean TWR50 % over flights [95 % bootstrap interval] · hours within 50 km of the 48 (= fraction of all 960 steps × 48 h). TWR50 is BLE's own `eval_lib` metric: steps within 50 km over steps flown.

| controller | BLE generated (seeds 0–383) | ERA5 2021 val (128) | ERA5 2022 test (384) | 2022, 24-h-old forecast, no noise | 2022, start on station |
|---|---|---|---|---|---|
| `perciatelli44` | 34.9 [31.7, 38.2] · 16.8 h | 28.9 [24.3, 33.7] · 13.9 h | 26.7 [23.8, 29.7] · 12.8 h | 19.3 [16.9, 21.8] · 9.3 h | 33.0 [29.9, 36.0] · 15.8 h |
| `station_seeker` | 31.7 [28.5, 34.9] · 15.2 h | 23.9 [19.7, 28.3] · 11.5 h | 23.3 [20.5, 26.1] · 11.2 h | 17.8 [15.4, 20.3] · 8.5 h | 29.5 [26.5, 32.5] · 14.1 h |
| `random` | 4.9 [4.1, 5.7] · 2.4 h | 2.1 [1.4, 2.9] · 1.0 h | 3.2 [2.7, 3.8] · 1.5 h | — | — |

Flights per cell: gen/perciatelli44 384/384, gen/random 384/384, gen/station_seeker 384/384, test/perciatelli44 384/384, test/random 384/384, test/station_seeker 384/384, test_f24/perciatelli44 384/384, test_f24/station_seeker 384/384, test_onstation/perciatelli44 384/384, test_onstation/station_seeker 384/384, val/perciatelli44 128/128, val/random 128/128, val/station_seeker 128/128.


### Early termination (measured)

Share of flights that ended before 960 steps, and why (BLE's terminal flags: out of power, envelope burst, zero pressure = fell too low).

| config | controller | ended early | out of power | burst | zero pressure | mean distance km | pressure range hPa | balloon steps outside 52.9–133.9 hPa | steps beyond ±30° lat |
|---|---|---|---|---|---|---|---|---|---|
| gen | `perciatelli44` | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 144 | 55.9–124.1 | 0.00 % | — |
| gen | `station_seeker` | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 177 | 56.7–124.1 | 0.00 % | — |
| gen | `random` | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 341 | 55.9–124.0 | 0.00 % | — |
| val | `perciatelli44` | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 222 | 56.0–123.6 | 0.00 % | 0.00 % |
| val | `station_seeker` | 1.6 % | 1.6 % | 0.0 % | 0.0 % | 287 | 56.7–124.2 | 0.00 % | 0.00 % |
| val | `random` | 1.6 % | 1.6 % | 0.0 % | 0.0 % | 527 | 55.9–122.0 | 0.00 % | 0.00 % |
| test | `perciatelli44` | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 264 | 55.9–124.7 | 0.00 % | 0.00 % |
| test | `station_seeker` | 7.6 % | 7.6 % | 0.0 % | 0.0 % | 344 | 56.7–123.9 | 0.00 % | 0.00 % |
| test | `random` | 5.7 % | 5.7 % | 0.0 % | 0.0 % | 606 | 55.9–123.7 | 0.00 % | 0.00 % |
| test_f24 | `perciatelli44` | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 305 | 55.9–124.1 | 0.00 % | 0.00 % |
| test_f24 | `station_seeker` | 8.1 % | 8.1 % | 0.0 % | 0.0 % | 368 | 56.7–124.8 | 0.00 % | 0.00 % |
| test_onstation | `perciatelli44` | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 252 | 55.9–124.2 | 0.00 % | 0.00 % |
| test_onstation | `station_seeker` | 7.8 % | 7.8 % | 0.0 % | 0.0 % | 336 | 56.7–124.3 | 0.00 % | 0.00 % |


### ERA5 2022 by month (config `test`, measured)

Mean TWR50 % over the month's 32 launches.

| controller | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `perciatelli44` | 18.9 | 28.5 | 30.5 | 42.9 | 27.4 | 30.7 | 14.9 | 6.6 | 15.6 | 27.1 | 43.4 | 33.8 |
| `station_seeker` | 17.4 | 22.9 | 26.9 | 37.6 | 23.8 | 28.0 | 14.5 | 6.6 | 11.5 | 22.9 | 36.4 | 31.1 |
| `random` | 2.6 | 5.2 | 2.1 | 4.7 | 2.4 | 3.6 | 2.1 | 1.7 | 3.3 | 2.6 | 4.8 | 3.5 |


### Wind field unit check (measured)

3,024 random queries (3 launches × 2 modes in each of the 24 monthly records of 2021 and 2022; ±1,500 km, 45–150 hPa, 0–48 h) against scipy's `RegularGridInterpolator` on the whole record. Max |difference|: forecast 5.9e-06 m/s, 24-h-old forecast 6.7e-06, f24 truth 7.0e-06 (float32 rounding). BLE's simplex noise on the ERA5 field (truth − forecast): s.d. 0.99 / 1.04 m/s (u / v).

<!-- TABLES END -->

## What this can and cannot be compared with

- **Not BalloonGym's score.** BLE's balloon is a superpressure envelope with a pump, a solar-charged battery, power
  limits and a safety layer that overrides actions; BalloonGym's benchmark balloon is altitude-only (climbs as asked,
  up to a cap). BLE's default start is 0–200 km off the station; BalloonGym starts on it. BLE's agent sees its own
  forecast and GP wind estimate on 181 levels. So these percentages **must not be put in the same column as
  BalloonGym's TWR50 scores**, even on the same 384 launches. They answer one question only: how much BLE's own
  controllers lose, inside BLE, when BLE's generated weather is replaced by real weather.
- **Same launches, different everything else.** `test` uses BalloonGym's 2022 station places and start times, so the
  weather matches the benchmark's test; the balloon, start offset and noise are BLE's.
- **Forecast error.** In `val` and `test` the agent's forecast is the true ERA5 field and the error is only BLE's
  simplex noise (≈ 1 m/s s.d.), the same error model as BLE's generated test. `test_f24` swaps in a day-old ERA5
  forecast (BalloonGym's convention; its error size was not measured here), the harder and more realistic case.
- **Published reference (cited).** perciatelli44 31.78 ± 0.60 % on BLE's 10,000-seed `big_eval`
  ([Pasetsky et al., arXiv 2511.07761](https://arxiv.org/abs/2511.07761)); our `gen` row uses 384 seeds.
- **Real weather, not real flight.** ERA5 is reanalysis: historical weather, not a flown balloon.

## Commands

All on unicorn under `/share/dean/sps252/balloongym-transfer/blereal1/` (`B`): scripts in `B/scripts/`, logs in
`B/logs/`, one JSON per flight in `B/rows/CONFIG/AGENT/NNNN.json` (written atomically; a requeued task skips flights
already written).

- Launches: `scripts/export_launches.py` with BalloonGym v2 (`speed1/bg-v2`, b0eb691) and its venv → `out/launches.json`
  (job 151270).
- Unit check: `scripts/unit_check.py` → `out/unit_check.json` (job 151506).
- Flights: `scripts/fly.py LAUNCHES ROWS CONFIG AGENT START COUNT` (uses `scripts/ble_era5.py`), as job arrays of 16
  flights per task, one core each, `default_partition` with `--constraint=avx2` (jaxlib 0.3.0 needs AVX):
  `gen`/`val` array 151620 (`scripts/tasks_ab.txt`), 2022 array 152458 (`scripts/tasks_cd.txt`).
- Gather: `scripts/collect.py B paper/benchmark/ble_real.json`; then `python paper/benchmark/ble_real.py`.
