# Radiosonde check of the July 2021 ERA5 record

**Result.** Over 52 launches at four tropical stations (16–26 July 2021, 53–134 hPa), ERA5 differs from the sondes by
**4.2 m/s RMS vector wind** (mean 3.7, median 3.4), against a sonde RMS speed of 12.0 m/s. East–west reversals are
mostly there. **Many north–south reversals are missing**: of 28 profiles where the sonde's v reaches both +5 and
−5 m/s, ERA5 does so in 10.

This is a consistency check, **not independent validation**: ERA5 assimilates radiosonde winds.

## Numbers (measured; full output in [data/summary.txt](data/summary.txt))

| Station (IGRA id) | Launches | Wind levels | RMS vector error, m/s | Sonde RMS speed, m/s | Per-launch RMSE, mean ± sd |
|---|---|---|---|---|---|
| Singapore (SNM00048698) | 20 | 555 | 4.57 | 13.4 | 4.55 ± 0.64 |
| Seychelles (SEM00063985) | 9 | 34 | 4.25 | 11.4 | 3.45 ± 1.64 |
| Manaus (BRM00082332) | 18 | 516 | 3.59 | 10.4 | 3.55 ± 0.56 |
| Nairobi (KEM00063741) | 5 | 37 | 5.66 | 10.4 | 5.31 ± 2.99 |
| All, pooled | 52 | 1142 | 4.19 | 12.0 | 4.08 ± 1.34 |

Mean bias (ERA5 − sonde) is −0.32 m/s in u and 0.13 m/s in v. Correlation is 0.95 for u and 0.85 for v. The standard
deviation of v is 4.1 m/s in ERA5 and 5.1 m/s in the sondes.

Reversals: a component is both above +T and below −T in one profile, with ERA5 read at the sonde's own levels.
Only the 42 profiles with at least 4 levels reaching ≤70 and ≥100 hPa count.

| Component, T | Sonde has a reversal | ERA5 has it too | ERA5 only |
|---|---|---|---|
| u, 2 m/s | 39 | 38 | 0 |
| u, 5 m/s | 35 | 31 | 0 |
| v, 2 m/s | 40 | 32 | 0 |
| v, 5 m/s | 28 | 10 | 1 |

Vertical sampling: Singapore and Manaus have a median largest gap of about 0.6–0.8 km, enough to see these layers.
Seychelles has about 4 levels per launch and contributes one profile to the reversal table; Nairobi contributes four.
So the reversal result is really Singapore and Manaus. It counts presence only, not the height of the reversal.

## Method

- **ERA5:** `july.npz` as given (6-hourly, 1°, 18 model levels; its `source` field reads `ERA5 HEALPix NEST nside64`,
  so it is a regridded copy, not the ARCO grid that `v2/balloongym/era5.py` builds). SHA-256 begins `0915627e`.
  Pressures come from `era5.level_pressure_pa`, 52.9–133.9 hPa.
- **Match:** the 6-hour frame within 1 h of the sonde's nominal time (Singapore files many midday launches as 11 UTC),
  bilinear at the station, linear in ln p. No extrapolation.
- **Sonde winds:** IGRA direction is where the wind blows *from*, clockwise from north, so
  `u = −s·sin(dir)`, `v = −s·cos(dir)`.
- **Height-only wind levels:** 233 levels (222 of them Manaus) report height but no pressure; pressure is interpolated
  in ln p from the same sounding. Using only reported pressures gives 4.28 m/s instead of 4.19.
- **Quality:** IGRA's quality assurance removes rejected values (−8888) and missing ones are −9999; both are dropped.
  IGRA has **no wind quality flag**. Its A/B flags cover pressure, height and temperature; the pressure flags here are
  all blank, meaning no climatology check was applied.
- **Drift:** IGRA gives no position per level. It is estimated by integrating each sounding's own winds over elapsed
  time (5 m/s ascent assumed where time is missing). Median 20 km, under the 1° spacing; sampling ERA5 at the drifted
  point changes the pooled error from 4.19 to 4.14 m/s.

## Limits

- Ten days in one month and four land or island stations. Nothing here carries over to other seasons, QBO phases or
  the open ocean.
- Levels within a profile and consecutive launches are correlated, so no confidence intervals are given.
- The difference mixes ERA5 error with sonde error, point-versus-grid-cell differences, the regridding and up to 1 h
  of time mismatch. These were not separated.
- That the missing v reversals come from shallow waves which ERA5 smooths out is **assumed**, not tested.
- Because the sondes are assimilated, the error away from stations is likely larger (**assumed**).

## Sources (cited)

- IGRA v2.2 data: Durre, Yin, Vose et al. (2016), <https://doi.org/10.7289/V5X63K0Q>; description:
  Durre et al. (2018), <https://doi.org/10.1175/JTECH-D-17-0223.1>.
- IGRA record format, flags and direction convention:
  <https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/igra2-data-format.txt>
- ERA5, including its assimilation of radiosondes: Hersbach et al. (2020), <https://doi.org/10.1002/qj.3803>.

## Rerun

From the repository root, with numpy:

```sh
python -I paper/sondes/fetch.py CACHE_DIR       # downloads about 113 MB, writes data/sondes.csv
python -I paper/sondes/compare.py july.npz      # writes data/matched.csv and data/summary.txt
```

NOAA updates the station archives, so a later fetch may differ slightly. `data/sondes.csv` is the extract used here
(files downloaded 14 December 2026), and `data/matched.csv` holds the matched ERA5 values.
