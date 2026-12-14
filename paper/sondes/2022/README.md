# Radiosonde check of the 2022 ERA5 test records

**Result.** Over the twelve 2022 test windows, 12,874 soundings at 79 stations within 10° of the equator agree with
the ERA5 records the benchmark flies to **4.15 m/s RMS vector wind** [95% interval 4.07–4.24], against a sonde RMS
speed of 13.2 m/s. ERA5 keeps **76%** of the sondes' strong east–west reversals (5,117 of 6,748) but only **27% of the
strong north–south ones (1,985 of 7,266)**. This holds in every month (18–35%), every longitude sector (23–32%) and
at the station level (median 28%). Most of the loss is not the 18-level grid: the sondes' own values at the 18 ERA5
levels keep 74% of those north–south reversals (5,347). Native 0.25°, hourly ERA5 does about as badly as the
benchmark's regridded record, so the regridding is not the cause either (pilot: 108 vs 97 of 340).

This is a **consistency check, not independent validation**. Every sounding used here came to IGRA through the GTS
or the US National Weather Service, which are the real-time channels ERA5 assimilates from. Away from these stations
the error is likely larger (**assumed**).

The July 2021 check ([../README.md](../README.md)) found the same pattern on 52 launches: 4.19 m/s level-pooled, and
10 of 28 north–south reversals kept. Here the level-pooled value is 4.12 m/s.

## Design

- **Windows (from the code):** split `era5_test_coarse` in `v2/scripts/transfer_records.py`, 240 h from 00 UTC on the
  16th of each month of 2022, 41 frames six hours apart.
- **Latitude band (from the code):** `LAUNCH_BAND = (-10, 10)` in `v2/balloongym/sim/fidelity.py`. The records extend
  to 30° but launches stay within 10°.
- **Altitude band (from the code):** ERA5 model levels 49–66, 52.9–133.9 hPa at standard surface pressure. In the
  benchmark's pressure altitude this is 14.3–20.2 km, with levels 0.32–0.39 km apart.
- **ERA5:** the twelve files in `~/balloongym-transfer/records/era5_test_coarse/` on Unicorn, read-only. Their
  `source` field is `ERA5 HEALPix NEST nside64`: ERA5 averaged onto HEALPix pixels of about 1° and then put on a 1°
  grid. SHA-256 values are in `results.json` (`inputs.era5_sha256`).
- **Stations:** every IGRA v2.2 station within 10°S–10°N whose record reaches 2022: 144 listed, 85 with usable
  soundings. A station counts if it has at least 10 soundings, which leaves **79**. The 6 dropped stations had 1–6
  soundings each.
- **Soundings:** a sounding counts if its nominal time is within 1 h of a six-hourly frame and it has at least 3 wind
  levels inside 52.9–133.9 hPa. 250 soundings failed the level test and 10 had no frame within 1 h.
- **Matching:** the same rules as the July 2021 check. ERA5 is bilinear at the launch point and linear in ln p,
  with no extrapolation. `u = −s·sin(dir)` and `v = −s·cos(dir)`. Height-only wind levels (101,516 of 281,427) get
  their pressure from the same sounding.
- **Weighting and intervals:** RMS is computed per sounding and then averaged, so each launch counts once. Intervals
  are 95% percentile bootstraps with 2,000 resamples. Clusters are stations for pooled, monthly and sector values,
  and launch days for per-station values. Levels within a profile and launches within a station are correlated, so
  level-wise intervals would be too narrow.
- **Reversal:** within one profile, a component is both above +T and below −T. ERA5 is read at the sonde's own
  levels. Only profiles with at least 4 levels reaching ≤70 and ≥100 hPa count: 12,067 of them.

## Numbers (measured)

All values below come from [results.json](results.json). Tables are in [per_station.csv](per_station.csv),
[per_month.csv](per_month.csv), [per_sector.csv](per_sector.csv), [by_altitude.csv](by_altitude.csv) and
[reversals.csv](reversals.csv).

**Pooled (12,874 soundings, 281,427 wind levels):**

| Measure | Value |
|---|---|
| RMS vector error, launch-weighted | 4.15 m/s [4.07, 4.24] |
| RMS vector error, level-pooled | 4.12 m/s |
| RMS vector error, each station weighted equally | 4.24 m/s |
| Median vector error | 3.22 m/s |
| RMS error by component | u 3.02 m/s, v 2.80 m/s |
| Bias, ERA5 − sonde | u +0.21 m/s, v +0.01 m/s |
| Correlation | u 0.96, v 0.85 |
| Standard deviation, ERA5 / sonde | u 9.7 / 10.7 m/s; v 4.0 / 5.2 m/s |

ERA5 carries 59% of the sondes' north–south variance.

**By altitude** (launch-weighted RMS vector error, with sonde RMS speed in parentheses):

| Altitude, km | Pressure, hPa | RMS vector error, m/s |
|---|---|---|
| 14.3–15 | 134–120 | 3.78 [3.65, 3.91] (18.1) |
| 15–16 | 120–103 | 3.99 [3.87, 4.12] (16.8) |
| 16–17 | 103–88 | 4.05 [3.96, 4.14] (14.1) |
| 17–18 | 88–75 | **4.46** [4.38, 4.56] (11.4) |
| 18–19 | 75–64 | 4.00 [3.91, 4.10] (11.6) |
| 19–20.2 | 64–53 | 4.20 [4.12, 4.30] (13.2) |

The peak at 17–18 km sits near the tropical tropopause. There the error is 39% of the sonde RMS speed.

**Reversals (12,067 profiles, station-cluster intervals):**

| Component, T | Sonde has a reversal | ERA5 has it too | Retention | ERA5 only |
|---|---|---|---|---|
| u, 2 m/s | 8,565 | 7,261 | 0.85 [0.83, 0.87] | 132 |
| u, 5 m/s | 6,748 | 5,117 | 0.76 [0.74, 0.78] | 136 |
| v, 2 m/s | 11,408 | 8,877 | 0.78 [0.77, 0.79] | 102 |
| v, 5 m/s | 7,266 | 1,985 | **0.27 [0.26, 0.29]** | 82 |

**Per month** ([fig/by_month.png](fig/by_month.png)): RMS ranges from 3.85 m/s (April) to 4.57 m/s (September).
North–south retention at ±5 m/s ranges from 0.18 (July) to 0.35 (January). East–west retention is 0.65–0.83, except
September at 0.44 (138 of 312). Possible reasons for September are **assumed**, not tested.

**Per station** ([fig/by_station.png](fig/by_station.png), [fig/map.png](fig/map.png)): RMS runs from 3.50 m/s
(Maluku Tenggara Barat) to 5.74 m/s (Libreville). North–south ±5 m/s retention, over the 72 stations with at least
20 such reversals, spans 0.10–0.54 with a median of 0.28. East–west spans 0.44–0.89 with a median of 0.77.

**Per longitude sector:**

| Sector | Stations | Soundings | RMS, m/s | v ±5 m/s kept | u ±5 m/s kept |
|---|---|---|---|---|---|
| Americas | 21 | 3,000 | 4.19 [4.09, 4.28] | 618 / 2,050 | 1,282 / 1,703 |
| Africa | 8 | 668 | 4.87 [4.45, 5.25] | 106 / 330 | 172 / 267 |
| Indian Ocean | 2 | 214 | 4.31 [4.10, 4.52] | 37 / 147 | 60 / 92 |
| Maritime Continent | 41 | 7,767 | 4.08 [3.98, 4.20] | 1,057 / 4,010 | 2,912 / 3,812 |
| Pacific | 7 | 1,225 | 4.00 [3.91, 4.11] | 167 / 729 | 691 / 874 |

Indonesia alone has 25 of the 79 stations. The pooled numbers lean toward the Maritime Continent, and the open
Pacific and Indian Ocean are thin.

**Drift:** the estimated drift from the launch point to each band level has a median of 20 km and a 90th
percentile of 39 km. Sampling ERA5 at the drifted point changes the level-pooled RMS from 4.117 to 4.112 m/s.

## What the sondes show between ERA5 levels (measured)

The sonde profile is sampled at the 18 ERA5 level pressures, as a perfect 18-level record would be. It is then
interpolated back to the sonde's own levels.

| Quantity, 12,067 full profiles | Value |
|---|---|
| Sonde minus its own 18-level version: the part no 18-level record can hold | 1.72 m/s [1.67, 1.77] |
| ERA5 minus the sonde's 18-level version | 3.15 m/s [3.09, 3.22] |
| ERA5 minus the sonde | 4.15 m/s [4.07, 4.23] |
| Strong north–south reversals (±5 m/s) kept: sonde at 18 levels / ERA5 | 5,347 / 1,985 of 7,266 |
| Strong east–west reversals (±5 m/s) kept: sonde at 18 levels / ERA5 | 5,832 / 5,117 of 6,748 |
| Swings past ±2 m/s per profile in v: sonde / sonde at 18 levels / ERA5 | 2.33 / 1.79 / 1.15 |
| Swings past ±2 m/s per profile in u: sonde / sonde at 18 levels / ERA5 | 1.16 / 0.96 / 0.79 |

So the 18 levels lose a quarter of the strong north–south reversals and about 1.7 m/s RMS of structure. ERA5 loses
most of what remains: its north–south layers are too weak, not merely too thin for the grid. The two parts are not
independent, so their squares do not add to the total. The denser subset gives the same picture: 1,172 profiles at
60 stations, with no gap over 0.5 km. There the sub-level structure is 1.57 m/s, ERA5 against the 18-level sonde is
3.31 m/s, and north–south ±5 m/s reversals kept are 586 (sonde at 18 levels) vs 194 (ERA5) of 760.

[fig/example_profile.png](fig/example_profile.png) shows a typical case (Boa Vista, 19 March 2022, 12 UTC). The
sonde's north–south oscillation of about ±5–9 m/s survives sampling at the 18 levels, but ERA5 damps it.

That ERA5's missing north–south reversals are vertically short tropical waves (for example inertia–gravity or mixed
Rossby–gravity waves) that ERA5 under-resolves is **assumed**, not tested here.

## Native-resolution pilot (measured, small)

There is no native-resolution export of 2022 on Unicorn. `~/balloon-records` has hourly 2° ERA5 only for 2020–2021.
Instead, [native.py](native.py) read ERA5 at 0.25° and hourly on model levels 49–66 from ARCO ERA5, Google's free
public copy. It covered one hour per window, 00 UTC on the 20th, because each hour costs four whole-globe chunks of
about 55 MB. Both versions were compared on the same 596 soundings at 68 stations ([native.json](native.json)).

| | 0.25° hourly ERA5 | Benchmark record (HEALPix → 1°) |
|---|---|---|
| RMS vector error, m/s | 4.13 [3.98, 4.33] | 4.18 [4.03, 4.37] |
| Paired difference, native − record | −0.044 [−0.062, −0.025] | |
| v ±5 m/s reversals kept, of 340 | 108 | 97 |
| u ±5 m/s reversals kept, of 331 | 276 | 279 |
| Standard deviation of v, m/s (sonde 5.05) | 3.94 | 3.82 |

The regridding costs a few hundredths of a m/s and a few north–south reversals. The gap to the sondes is ERA5's own.
The pilot is 12 hours, one synoptic time per window, so the reversal difference (108 vs 97) is not resolved
statistically.

## Assimilation (cited and assumed)

- IGRA's source codes are cited from <https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/igra2-data-format.txt>:
  `ncdc-gts` means GTS messages received at NCDC, and `ncdc-nws` means US National Weather Service upper-air data.
- In the soundings used here (measured), the pressure-level and height-level sources are: 10,104 gts/gts,
  1,589 gts/–, 772 nws/nws, 405 nws/gts and 4 nws/–. There are no research or delayed-mode sources. The station
  breakdown is in `per_station.csv` (`sources`).
- ERA5 assimilates radiosonde winds received over the GTS (cited: Hersbach et al. 2020,
  <https://doi.org/10.1002/qj.3803>). That every station and sounding here was actually used is **assumed**. We did
  not check ECMWF's per-report usage flags, which are in the ERA5 observation feedback, or its station blacklists.
  The `ncdc-nws` stations are US-affiliated Pacific sites that also report over the GTS (**assumed**).
- So no subset of these stations can serve as a withheld, independent test. An independent check would need
  soundings outside the GTS, such as field-campaign or delayed-mode high-resolution data.

## Caveats

- **The sondes are thinned.** IGRA 2.2 down-samples high-resolution BUFR reports to standard and significant levels
  (cited: <https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/igra2-readme.txt>). Wind
  significant levels are chosen so that linear interpolation stays within about 10° and 5 m/s (cited, secondary:
  NCAR ASPEN documentation, <https://ncar.github.io/aspendocs/algo_levels.html>, which attributes the rule to WMO-No.
  306). So the 1.72 m/s of sub-level structure is a **lower bound**, and a threshold of ±5 m/s sits at the reporting
  tolerance.
- **Retention depends on amplitude.** ERA5's north–south standard deviation is 77% of the sondes'. Reversal counts at
  a fixed ±5 m/s are sensitive to that damping, so the 27% figure means "too weak", not "absent".
- **Mixed error sources.** The difference mixes ERA5 error, sonde error, the point-versus-grid-cell difference, the
  regridding and up to 1 h of timing. Only the regridding was separated, in the pilot.
- **Land and island stations.** Stations are at land or island sites, clustered over the Maritime Continent and
  South America, and only within 10°.
- **One year.** This is 2022 only, one QBO phase sequence. 2022 is the test year, and nothing here was used to choose
  training settings.

## Rerun

Local steps need numpy (and matplotlib for `compare.py`, numcodecs for `native.py`). From the repository root:

```sh
python -I paper/sondes/2022/fetch.py CACHE_DIR       # ~1.8 GB of IGRA archives -> data/soundings.csv, data/sondes.csv.gz
scp paper/sondes/2022/extract_era5.py paper/sondes/2022/data/soundings.csv unicorn:sondes/2022/
ssh unicorn 'cd ~/sondes/2022 && ~/balloon-sim/.venv/bin/python -I extract_era5.py \
    ~/balloongym-transfer/records/era5_test_coarse soundings.csv era5_2022_extract.npz'   # under 1 CPU-minute
scp unicorn:sondes/2022/era5_2022_extract.npz EXTRACT.npz
python -I paper/sondes/2022/compare.py EXTRACT.npz   # matched.csv.gz, results.json, CSVs, fig/
python -I paper/sondes/2022/native.py CHUNK_DIR       # pilot; reuses data/native_columns.npz if present (else ~2.6 GB)
```

The IGRA archives were downloaded on 14 December 2026, and NOAA updates them, so a later fetch may differ slightly.
`data/sondes.csv.gz` is the extract used here; its uncompressed SHA-256 begins `90b71280`. `data/soundings.csv`
begins `30ee281d`. The ERA5 extract (116 MB, SHA-256 `99962b3f…`) stays on Unicorn at
`~/sondes/2022/era5_2022_extract.npz`. `data/matched.csv.gz` holds every matched value. Reruns of `fetch.py` and
`compare.py` reproduced these files and the pooled results exactly. All of it took well under 0.5 CPU-hours.

## Sources (cited)

- IGRA v2.2: Durre, Yin, Vose et al. (2016), <https://doi.org/10.7289/V5X63K0Q>; format and source codes,
  <https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/igra2-data-format.txt>; BUFR down-sampling,
  <https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/igra2-readme.txt>.
- ERA5: Hersbach et al. (2020), <https://doi.org/10.1002/qj.3803>. ARCO ERA5 model levels,
  `gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1` (read over HTTPS).
- Significant-level tolerance, secondary: <https://ncar.github.io/aspendocs/algo_levels.html>.

Contains modified Copernicus Climate Change Service information (ERA5, 2022). Neither the European Commission nor
ECMWF is responsible for any use of this information.
