# ERA5 against real Loon flights (loon1)

**Result.** Over **780 Loon flights, 663,000 flight-hours, 2014–2019** (tropics, 53–133 hPa, inside the 135 ERA5
windows of the benchmark's 2007–2019 archive that contain Loon data):

| Quantity (measured) | Value [95 % bootstrap over flights; over ERA5 windows] |
|---|---|
| **A.** ERA5 − Loon wind, RMS per component | **3.55 m/s** [3.53, 3.58; 3.50, 3.61]. u 3.67, v 3.44; bias −0.03 / +0.13; vector RMS 5.03 |
| **C.** ERA5 of 24 h earlier − Loon (the benchmark's forecast), RMS per component | **5.73 m/s** [5.68, 5.78; 5.60, 5.85]. u 5.81, v 5.65; vector 8.10 |
| ERA5 24 h earlier − ERA5 now, same samples (what the simulator sees) | 4.34 m/s [4.29, 4.38; 4.22, 4.46]; vector 6.14 |
| **B.** Shadow balloon in ERA5 to real balloon, median (10–90 %) | 3 h **34 km** (13–69); 6 h 61 (23–125); 12 h 106 (40–217); 24 h **177** (65–377); 48 h **317** (112–703) |
| Real balloon's own displacement, median | 3 h 70; 6 h 130; 12 h 233; 24 h 393; 48 h 651 km |
| Divergence ÷ displacement, median | 0.50, 0.48, 0.47, 0.46, 0.50 (3 to 48 h) |
| Error e-folding time along a flight | 3.3 h [3.2, 3.4] (u 4.0, v 2.8); long tail: ρ = 0.14 (u) / 0.08 (v) at 24 h |
| Error correlation between balloons, same hour, ≤ 5 hPa apart | ρ ≈ 0.75 at < 25 km, ≈ 0.7 / 0.55 (u / v) at 100–200 km, ≈ 0.4 / 0.25 at 400–800 km |

Read against the benchmark's assumptions:

- **Analysis error.** ERA5 is 3.55 m/s per component from real flights, close to Cadiou et al.'s Strateole-2 numbers
  (s.d. 3.76 u / 3.24 v, cited; ours 3.67 / 3.43) and to our radiosonde check (4.2 m/s vector, ours 5.0).
- **Forecast error.** The benchmark's assumed day-old forecast error, σ = 3.2 m/s per component
  (`tasks.FORECAST_SIGMA_MS`; fitted to ERA5 of July 2021 at 20–50° N, `kernels.py`), is **smaller than both** the
  day-old error a real balloon would have seen here (5.73 m/s, 1.8 × σ) and the day-old error within ERA5 at the same
  places (4.34). It is close to ERA5's *analysis* error (3.55) instead. Where the benchmark uses the persistence
  forecast itself (ERA5 24 h earlier), the forecast error it simulates is the 4.34 row, not the 5.73 a real balloon
  would face.
- **Trajectories.** A balloon flown in ERA5 at the real balloon's own altitudes ends up about half the real
  balloon's displacement away from it, at every horizon from 3 to 48 h: 177 km after a day. Cadiou et al. report a
  260 km median at 24 h for Strateole-2 (cited; their balloons fly higher, 18–21 km, and are not altitude-matched
  the same way).

So "historical weather" in this benchmark is a field whose wind is wrong by about 3.5 m/s per component and whose
trajectories leave a real balloon's track at about half its travel speed. Station keeping (50 km) is decided at the
3–12 h scale, where the shadow balloon is already 34–106 km off.

## Sanity checks (measured, same jobs as the error numbers)

1. **Loon's velocity is the balloon's GPS drift, east and north positive.** The dataset has no wind sensor:
   `velocity_u/v` are computed by Loon from GPS fixes over ±3 min (README in the record). Our own centred difference
   of the raw fixes (≈ ±5 min, median interval 499 s), at all 3.98 M samples, differs from Loon's by 0.15 (u) and 0.13
   (v) m/s RMS, bias < 0.01, correlation 0.9998, same sign in 100.00 % of samples with |V| > 2 m/s. A float moves
   with the air, so the drift is the wind to within the balloon's lag (Loon says a few minutes) and the ±3 min
   average; that representativeness is part of the error we report, not removed.
2. **Our advection code reproduces a real track from the real velocity.** `sim.dynamics.step` (unmodified) driven by
   Loon's own velocity, at the benchmark's 3-min step, ends 0.55 km (3 h) to 2.5 km (48 h) from the real balloon
   (median; 99th percentile 2.2–14.7 km). That is under 1 % of the ERA5 divergence, so units, signs, longitude
   wrapping and the integrator are not what B measures.
3. Timestamps are UTC (GPS); pressure is measured at the payload (±1 hPa); altitude is GPS geometric. We map pressure
   to the records' altitude coordinate with the records' own standard-atmosphere formula, so ERA5 is read at the
   balloon's pressure, not its GPS height.

## Is this independent of ERA5?

**Assumed yes, not verified.** We found no source saying Loon winds were assimilated in ERA5. Loon winds were used as
a *new* observation type in research experiments at NASA GMAO (Coy et al. 2019, cited) and NOAA (observing-system
experiments, Dec 2018–Jan 2019; cited from a search listing only), which suggests they were not in the operational
observation streams. We did not check ERA5's observation documentation (Hersbach et al. 2020) or ECMWF's archive
for Loon; that check would settle it.
Radiosondes, aircraft and satellites near the Loon fleets *are* assimilated, so errors here are partly reduced where
those exist. If Loon data did enter ERA5, the error would be underestimated.

## Method

- **Loon data (cited).** Rhodes & Candido (2021), *Loon Stratospheric Sensor Data*, Zenodo v3,
  <https://doi.org/10.5281/zenodo.5119968> (concept DOI <https://doi.org/10.5281/zenodo.3755988>), CC BY 4.0.
  2,131 flights 2011–2021, 17.6 GB in all (NetCDF and CSV, identical). We downloaded the 14 CSV files for 2011–2019
  (3.3 GB, MD5 checked against Zenodo). Columns used: flight_id, time, latitude, longitude, altitude, pressure,
  propeller_on, velocity_u, velocity_v, omega (acs kept). 67.7 M rows of 891 flights fall within 45–140 hPa and
  |lat| ≤ 32°; the first in-band row is in October 2012. Nothing from 2020–2022 is used.
- **ERA5 (the benchmark's own copy).** The archive arm's 312 ten-day windows
  (`/share/dean/sps252/balloongym-transfer/v2/era5_pool`), 6-hourly, 1°, ±30°, 18 model levels 49–66
  (52.9–133.9 hPa), float16, labelled "ERA5 HEALPix NEST nside64": a regridded copy, not the native 0.25° grid.
  Windows cover about two thirds of each month (first and last available 10-day segment per month), so 2014–2015
  have few samples. Read with the simulator's `sim.wind.load_record` and `wind_at` (linear in time, altitude, lat,
  lon), copied unmodified from b0eb691 (SHA-256 `a7158216…` wind.py, `b107aa57…` dynamics.py).
- **Sample filter (fixed in the ledger before any error was computed).** propeller_on = 0; velocity present and
  ≤ 100 m/s; 53.0 ≤ p ≤ 133.5 hPa (no vertical extrapolation); |lat| ≤ 30°; inside a window; |omega| ≤ 0.01 hPa/s
  (≈ 0.9 m/s vertical; drops launch ascent, terminal descent and fast manoeuvres; 0.2 % of in-band rows); thinned to
  the first passing row per 10-min bin per flight.
- **A.** ERA5 − Loon at each sample. **C.** The same with the window's field 24 h earlier at the same place and
  altitude (samples ≥ 24 h into a window; 3.58 M of 3.98 M), the benchmark's persistence convention.
- **B.** A segment starts on a row passing the filter, every 24 h along a flight's continuous run; it continues while
  rows stay in 53.0–133.5 hPa and |lat| ≤ 30° with no propeller and no gap > 30 min, inside one window (this
  continuation rule was amended after a 4-window smoke test, for coverage only; see the ledger). The shadow balloon
  starts at the real position and its altitude is set to the real balloon's at every 3-min step (linear between
  fixes); it drifts with `sim.dynamics.step`. Distance (great circle) to the real balloon after 3–48 h; a horizon
  counts only if the segment lasts that long. 28,386 segments at 3 h, 20,877 at 48 h, from 683–765 flights in
  67–70 months. In 87–328 segments the shadow balloon left ±30° (the record's edge wind was then used); not removed.
- **Intervals.** 95 % bootstrap, 1,000 resamples, over flights. Balloons of one fleet share weather (correlation
  ≈ 0.7 within 200 km), so flights are not independent; the second interval resamples whole ERA5 windows and is the
  one to quote. Both are in `tables.md`.
- **Autocorrelation.** Error anomalies (minus the overall bias) on the 10-min grid of each flight and window, pairs
  pooled by lag up to 72 h; e-folding is where ρ first falls below 1/e. Between balloons: one sample per flight per
  hour, pairs at the same hour within 5 hPa, binned by separation, normalised by the overall error variance.

## Cross-check: native ERA5 against the benchmark's copy

**The regridded copy is as close to Loon as native ERA5.** At the same 300,756 samples (174 flights) in the four
best-covered windows (10 days from 7 and 27 June 2017, 27 June 2019, 4 December 2019; chosen by sample count only),
native ERA5 (ARCO, 0.25°, hourly, the same model levels, read anonymously from Google's public copy) is 3.52 m/s RMS
per component from Loon and the benchmark's copy 3.51 (measured, jobs 154283 and 154880, `arco.json`). The two
ERA5 versions differ from each other by 0.83 m/s per component, much less than either differs from Loon. So the
benchmark's resolution choices (1°, 6-hourly, regridded, float16) add essentially nothing to the error at the
balloon in these four windows; the error is ERA5's own. Not checked for other periods.

## D. Station-keeping segments of real flights (pointer only, not a controller comparison)

Measured (job 153595, `stations.json`): 3,167 non-overlapping 48-h segments from 481 flights stayed wholly within
300 km of their own centroid inside an ERA5 window. Taking that centroid as the "apparent station" (chosen after the
fact, so optimistic), the fraction of time within 50 km has median 0.20 (10–90 %: 0.02–0.78, mean 0.30); 177
segments reach 0.9 or more. Those cluster in a few campaigns: Oct–Dec 2019 at about 0° 114° W (equatorial Pacific,
70 segments), Sep 2019 at about 6° S 83° E (central Indian Ocean, 37), Jul–Sep 2016 and 2017 over Peru (~9° S 78° W), Jun 2019 near Puerto
Rico, Aug 2017 and Mar 2019 over East Africa. The 300-km rule keeps slow drifters as well as deliberate station
keeping, and Loon's goal was often a service region, not a point, so this is no controller score and is not
comparable with BalloonGym's TWR50. The list with dates and places is in `stations.json` (top 15 in `tables.md`).

## Limits

- Loon flew where it was deployed. Of the samples (measured, job 154554): 51 % over South America and the
  south-eastern Pacific (south of 5° N, 120–60° W), 12 % Caribbean and Central America, 8 % from 60° E to the date line (Indian
  Ocean east of 60° E, Asia, western Pacific), 5 % from 20° to 60° E (East Africa, western Indian Ocean), 4 % central Pacific, 20 % elsewhere. 2017 and 2019 carry 68 % of
  the samples. The tropical belt as a whole, which the benchmark samples uniformly, is not.
- The error mixes ERA5 error with Loon's own measurement (≈ 0.15 m/s from the GPS check), the balloon's few-minute
  lag behind the air, the 6-min average, point-versus-grid differences and the regridded, 6-hourly, 1° copy.
- B uses Loon's measured altitude, which a simulated controller would not have; it isolates the wind, not the
  balloon model. It says nothing about BalloonGym's altitude dynamics.
- Independence from ERA5 is assumed (above).

## Provenance and compute

- Jobs (Unicorn, `default_partition`, CPU only): download 152955; prepare 153048 (`rows.npz` SHA-256 `e94df941…`);
  smoke 153083 (failed in summarize), 153218; measure array 153393 (26 tasks); summarize 153398, 154332
  (`flights.json` SHA-256 `9508d5b9…`); stations 153595 (`stations.json` `0011119e…`); native-ERA5 check array 154283.
  **Compute: 6.1 allocated CPU-core-hours** (sacct, all loon1 jobs and interactive steps incl. the failed smoke run),
  of 300; no GPU. Storage 7.4 GB of 150 under `loon1/` (raw CSVs 3.3 GB).
- Everything else (raw CSVs, rows, parts, logs, venvs): `/share/dean/sps252/balloongym-transfer/loon1/`.

## Files and rerun

| File | What |
|---|---|
| `prepare.py` | CSVs → `rows.npz` (in-band rows of 2011–2019) |
| `measure.py` | rows + ERA5 windows → per-sample winds and per-segment trajectories (`part-*.npz`) |
| `summarize.py` | parts → `flights.json` (all statistics and bootstrap intervals) |
| `stations.py` | rows → `stations.json` (part D) |
| `arco_check.py`, `arco_summary.py` | native ERA5 at the same samples → `arco.json` |
| `build.py` | json → `tables.md`, `error_by_pressure.png`, `divergence.png`, `error_hist.png` |

`python build.py` rebuilds the tables and figures from the json alone (numpy, matplotlib). The cluster steps are the
Slurm scripts in `slurm/` (copies of `/share/dean/sps252/balloongym-transfer/loon1/code/*.sh`); `measure.py` needs a directory holding `balloongym/sim/`
with `wind.py` and `dynamics.py` from the repo (empty `__init__.py` files, so the package's imports are not pulled in).

## Sources (cited)

- Loon data and its README (fields, velocity method, UTC, propeller flag): <https://doi.org/10.5281/zenodo.5119968>
- Cadiou et al. 2026, ERA5 vs Strateole-2: <https://acp.copernicus.org/articles/26/1665/2026/>
- Coy, Schoeberl, Pawson, Candido & Carver 2019, Global assimilation of Loon stratospheric balloon observations,
  JGR Atmospheres, <https://doi.org/10.1029/2018JD029673>
- NOAA Loon observing-system experiments (Dec 2018–Jan 2019), K. Lukens et al., International Winds Workshop 2021
  (from the search listing; the presentation itself was not read):
  <https://www.ssec.wisc.edu/meetings/iwwg/2021-meeting/presentations/oral-lukens/>
- ERA5: Hersbach et al. 2020, <https://doi.org/10.1002/qj.3803>
