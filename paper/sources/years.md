# Station keeping across test years: 2020, 2022, 2023, 2024

Measured. Hours within 50 km of the station per 48-hour flight (TWR50 x 48) on the same 384 launches (seeds 0-383, 32 per month, 240-h windows from 00 UTC on the 16th) in four years of ERA5 weather. 2022 is the original test (scored Dec 15-16, rows reused); 2020, 2023 and 2024 were built Dec 16-17 with the identical recipe (one 2022 window rebuilt bit-for-bit) and every policy was scored on them exactly once with the frozen scorer (`params_best.npz`, sigma 3.2 m/s, forecast = 24 h earlier). Nothing was trained, selected or tuned on the new years. Arms: mean ± sample SD over 5 seeds. Reference rows: mean over launches [95 % bootstrap interval over launches]. Historical weather, not real flight. Built by `years.py` from `years.json`; ledger "Test years beyond 2022 · years1".

QBO at 50 hPa (NOAA CPC index, original series, <https://www.cpc.ncep.noaa.gov/data/indices/qbo.u50.index>): 2022 easterly Jan-Sep, westerly Oct-Dec; 2020 easterly Feb-Aug, westerly Sep-Dec (close to 2022); 2023 westerly Jan-Oct, easterly Nov-Dec (the opposite phase); 2024 easterly Jan-Aug, westerly Sep-Dec (as 2022).

Consistency checks (measured): 2020 drift identical in all 13 score files: yes; 2020 planner-path coast equals scorer drift on every launch: yes; 2022 drift identical in all 13 score files: yes; 2022 planner-path coast equals scorer drift on every launch: yes; 2023 drift identical in all 13 score files: yes; 2023 planner-path coast equals scorer drift on every launch: yes; 2024 drift identical in all 13 score files: yes; 2024 planner-path coast equals scorer drift on every launch: yes.

## Arm means by year (v2 arms, global training)

| Arm | 2020 | 2022 | 2023 | 2024 | Pooled, 4 years |
|---|---|---|---|---|---|
| ERA5 limited | 11.27 ± 0.34 | 12.14 ± 0.23 | 11.78 ± 0.40 | 10.58 ± 0.26 | 11.44 ± 0.26 |
| ERA5 1 y | 11.54 ± 0.28 | 12.26 ± 0.31 | 12.13 ± 0.19 | 10.75 ± 0.12 | 11.67 ± 0.15 |
| ERA5 3 y | 11.48 ± 0.31 | 12.46 ± 0.21 | 12.15 ± 0.34 | 10.84 ± 0.14 | 11.73 ± 0.11 |
| ERA5 6 y | 11.48 ± 0.50 | 12.50 ± 0.35 | 12.06 ± 0.31 | 10.92 ± 0.29 | 11.74 ± 0.31 |
| ERA5 archive | 11.50 ± 0.18 | 12.36 ± 0.16 | 11.97 ± 0.22 | 10.79 ± 0.18 | 11.66 ± 0.12 |
| GP fitted 24 | 10.36 ± 0.33 | 11.30 ± 0.46 | 11.02 ± 0.40 | 9.90 ± 0.30 | 10.65 ± 0.34 |
| GP fitted 312 | 10.04 ± 0.42 | 11.21 ± 0.19 | 10.76 ± 0.21 | 9.52 ± 0.36 | 10.38 ± 0.20 |
| cBottle original | 7.58 ± 0.48 | 7.45 ± 0.60 | 7.87 ± 0.45 | 7.20 ± 0.45 | 7.52 ± 0.43 |
| cBottle tuned | 9.59 ± 0.50 | 10.50 ± 0.60 | 10.04 ± 0.31 | 9.26 ± 0.31 | 9.85 ± 0.34 |
| cBottle calibrated | 10.75 ± 0.13 | 11.65 ± 0.31 | 11.00 ± 0.15 | 10.20 ± 0.17 | 10.90 ± 0.16 |
| cBottle calibrated, 24 windows | 10.70 ± 0.22 | 11.76 ± 0.21 | 11.37 ± 0.24 | 10.30 ± 0.20 | 11.03 ± 0.10 |

## Arm means by year (matched2 design, local patches)

| Arm | 2020 | 2022 | 2023 | 2024 | Pooled, 4 years |
|---|---|---|---|---|---|
| BLE (matched) | 10.59 ± 0.20 | 11.46 ± 0.28 | 10.83 ± 0.28 | 9.84 ± 0.27 | 10.68 ± 0.21 |
| ERA5 (matched) | 10.51 ± 0.26 | 11.29 ± 0.39 | 11.18 ± 0.19 | 9.94 ± 0.25 | 10.73 ± 0.20 |
| cBottle calibrated (matched) | 9.94 ± 0.18 | 10.96 ± 0.17 | 10.54 ± 0.09 | 9.32 ± 0.31 | 10.19 ± 0.10 |
| cBottle original (matched) | 6.76 ± 0.36 | 7.43 ± 0.36 | 6.76 ± 0.47 | 6.62 ± 0.40 | 6.89 ± 0.34 |
| GP fitted (matched) | 10.31 ± 0.19 | 11.19 ± 0.20 | 10.83 ± 0.22 | 9.79 ± 0.22 | 10.53 ± 0.12 |

## Reference rows by year

| Row | 2020 | 2022 | 2023 | 2024 | Pooled, 4 years |
|---|---|---|---|---|---|
| Drift (no control) | 2.75 [2.48, 3.02] | 2.72 [2.45, 3.01] | 2.91 [2.60, 3.24] | 2.43 [2.22, 2.69] | 2.70 [2.57, 2.85] |
| Planner on forecast + readings | 10.13 [9.16, 11.16] | 11.08 [9.95, 12.30] | 10.53 [9.56, 11.56] | 9.53 [8.47, 10.57] | 10.32 [9.80, 10.86] |
| Planner on the true wind (upper reference) | 16.87 [15.44, 18.29] | 18.93 [17.34, 20.52] | 18.05 [16.59, 19.47] | 15.98 [14.47, 17.59] | 17.46 [16.72, 18.21] |
| Headroom: true-wind planner minus drift (paired by launch) | 14.12 [12.77, 15.50] | 16.21 [14.68, 17.76] | 15.14 [13.74, 16.52] | 13.55 [12.13, 15.06] | 14.76 [14.09, 15.47] |

Share of headroom closed by the best v2 arm: 2020: best v2 arm ERA5 1 y 11.54 h, 62% of the drift-to-true-wind-planner headroom; 2022: best v2 arm ERA5 6 y 12.50 h, 60% of the drift-to-true-wind-planner headroom; 2023: best v2 arm ERA5 3 y 12.15 h, 61% of the drift-to-true-wind-planner headroom; 2024: best v2 arm ERA5 6 y 10.92 h, 63% of the drift-to-true-wind-planner headroom.

## Do the rankings hold? (ledger rule, applied literally)

Pairs tested: arms whose 2022 gap exceeds the larger of the two arms' 2022 seed SDs. A flip is a tested pair whose order of means reverses in the new year (any size).

| Arms | Year | Spearman with 2022 | Tested pairs | Flips | Verdict |
|---|---|---|---|---|---|
| v2 (11 arms) | 2020 | 0.900 | 43 | none | rankings hold |
| v2 (11 arms) | 2023 | 0.945 | 43 | none | rankings hold |
| v2 (11 arms) | 2024 | 1.000 | 43 | none | rankings hold |
| matched2 (5 arms) | 2020 | 1.000 | 6 | none | rankings hold |
| matched2 (5 arms) | 2023 | 0.700 | 6 | none | the year matters |
| matched2 (5 arms) | 2024 | 0.900 | 6 | none | rankings hold |

Spearman values are exact rank statistics (no ties): 0.900 is the threshold itself and meets "at least 0.9".

## The 2022 readings, year by year

Gap = first arm minus second, hours; "beats" when the gap exceeds the larger of the two arms' seed SDs in that year (the 2022 ledger's operationalisation), else "comparable". Claims are those of the 2022 readings.

| Comparison | 2020 | 2022 | 2023 | 2024 |
|---|---|---|---|---|
| cBottle calibrated vs GP fitted 24 | +0.39 (beats) | +0.35 (comparable) | -0.02 (comparable) | +0.30 (comparable) |
| cBottle calibrated vs GP fitted 312 | +0.71 (beats) | +0.44 (beats) | +0.24 (beats) | +0.69 (beats) |
| cBottle calibrated vs cBottle tuned | +1.16 (beats) | +1.15 (beats) | +0.96 (beats) | +0.94 (beats) |
| ERA5 1 y vs ERA5 limited | +0.27 (comparable) | +0.12 (comparable) | +0.35 (comparable) | +0.17 (comparable) |
| ERA5 3 y vs ERA5 limited | +0.21 (comparable) | +0.32 (beats) | +0.37 (comparable) | +0.26 (beats) |
| ERA5 6 y vs ERA5 limited | +0.21 (comparable) | +0.36 (beats) | +0.28 (comparable) | +0.34 (beats) |
| ERA5 archive vs ERA5 limited | +0.23 (comparable) | +0.22 (comparable) | +0.19 (comparable) | +0.21 (comparable) |
| GP fitted 312 vs GP fitted 24 | -0.32 (comparable) | -0.09 (comparable) | -0.26 (comparable) | -0.38 (below) |
| cBottle calibrated, 24 windows vs cBottle calibrated | -0.04 (comparable) | +0.11 (comparable) | +0.37 (beats) | +0.09 (comparable) |
| BLE (matched) vs cBottle calibrated (matched) | +0.65 (beats) | +0.51 (beats) | +0.29 (beats) | +0.52 (beats) |
| cBottle calibrated (matched) vs GP fitted (matched) | -0.37 (below) | -0.23 (below) | -0.29 (below) | -0.47 (below) |
| BLE (matched) vs ERA5 (matched) | +0.09 (comparable) | +0.17 (comparable) | -0.35 (below) | -0.10 (comparable) |

## Reading (ledger rule applied literally)

1. **v2 arms (the paper's main table): rankings hold in every new year.** Spearman with 2022: 2020 0.900 (exactly at the threshold), 2023 0.945, 2024 1.000; none of the 43 pairs separated by more than the seed SD in 2022 changes order. This includes 2023, the year of opposite QBO phase.
2. **matched2 design: holds in 2020 and 2024 (0.900, at the threshold), the year matters in 2023 (Spearman 0.700).** No tested pair flips in any year; the 2023 reorder is among arms that were within seed spread in 2022 (ERA5 rises above BLE and GP fitted, -0.35 h for BLE vs ERA5). BLE above calibrated cBottle and calibrated cBottle below GP fitted hold in all four years.
3. **The year moves every arm together.** Absolute hours change by about 1.5-2 h between years (2022 highest, 2024 lowest), and so does the headroom (true-wind planner minus drift, 13.6-16.2 h). The best v2 arm closes 60-63 % of the headroom in each year.
4. **Secondary 2022 readings are year-dependent at the seed-SD threshold.** Calibrated cBottle vs GP fitted 24 is "comparable" in 2022, 2023 and 2024 and "beats" in 2020; ERA5 3 y and 6 y beat limited in 2022 and 2024 but not in 2020 or 2023. Claims that rest on gaps of about one seed SD should be stated per year or on the pooled table.

## By month (mean over the 5 seeds, hours of 48; reference rows over launches)

### 2020 (QBO 50 hPa, m/s: +2, -1, -2, -6, -9, -10, -8, -4, +2, +7, +8, +8)

| Arm | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ERA5 limited | 13.0 | 13.9 | 14.6 | 12.7 | 13.5 | 4.9 | 8.9 | 4.6 | 8.0 | 15.0 | 12.4 | 13.9 |
| ERA5 1 y | 13.5 | 14.2 | 15.8 | 13.2 | 14.0 | 5.4 | 8.7 | 4.2 | 8.7 | 14.3 | 13.0 | 13.5 |
| ERA5 3 y | 13.3 | 13.8 | 16.0 | 13.6 | 13.6 | 5.3 | 9.5 | 3.8 | 7.3 | 14.9 | 12.8 | 13.9 |
| ERA5 6 y | 12.7 | 13.5 | 16.5 | 13.2 | 13.8 | 5.0 | 9.5 | 4.4 | 7.2 | 15.8 | 13.1 | 13.0 |
| ERA5 archive | 12.9 | 13.6 | 16.0 | 13.9 | 13.9 | 4.9 | 9.2 | 4.2 | 7.3 | 15.0 | 12.9 | 14.0 |
| GP fitted 24 | 10.6 | 14.3 | 14.3 | 10.0 | 13.8 | 4.8 | 8.9 | 3.6 | 6.2 | 12.8 | 12.5 | 12.5 |
| GP fitted 312 | 11.4 | 13.0 | 13.6 | 9.3 | 13.6 | 4.3 | 8.6 | 4.3 | 5.8 | 12.1 | 11.8 | 12.5 |
| cBottle original | 7.6 | 10.8 | 10.4 | 6.6 | 11.2 | 4.0 | 7.2 | 3.2 | 4.7 | 8.3 | 8.1 | 8.9 |
| cBottle tuned | 9.3 | 13.5 | 12.3 | 9.8 | 13.1 | 4.3 | 8.6 | 4.3 | 5.3 | 11.6 | 11.5 | 11.4 |
| cBottle calibrated | 10.9 | 14.3 | 14.7 | 11.8 | 13.9 | 4.9 | 8.9 | 4.4 | 7.4 | 13.6 | 12.5 | 11.7 |
| cBottle calibrated, 24 windows | 11.2 | 13.7 | 14.9 | 12.3 | 13.7 | 4.6 | 9.4 | 4.1 | 6.4 | 13.4 | 12.7 | 12.0 |
| BLE (matched) | 10.8 | 14.3 | 14.3 | 11.3 | 13.0 | 4.9 | 8.5 | 4.3 | 6.6 | 14.5 | 12.1 | 12.4 |
| ERA5 (matched) | 11.8 | 13.3 | 14.7 | 10.8 | 13.0 | 4.7 | 8.1 | 3.9 | 5.7 | 14.6 | 12.9 | 12.6 |
| cBottle calibrated (matched) | 9.5 | 13.5 | 13.7 | 11.6 | 13.3 | 4.7 | 7.4 | 3.6 | 6.3 | 12.3 | 11.4 | 11.8 |
| cBottle original (matched) | 6.3 | 8.8 | 9.1 | 7.1 | 9.4 | 3.3 | 5.3 | 3.1 | 4.2 | 7.5 | 7.9 | 9.1 |
| GP fitted (matched) | 11.2 | 14.4 | 13.6 | 11.2 | 13.5 | 4.8 | 8.1 | 3.7 | 6.0 | 14.5 | 12.0 | 10.9 |
| Drift (no control) | 2.4 | 3.8 | 3.1 | 2.4 | 2.8 | 2.1 | 2.6 | 1.7 | 1.7 | 2.4 | 4.3 | 3.6 |
| Planner on forecast + readings | 9.8 | 12.1 | 15.1 | 10.4 | 13.5 | 4.3 | 7.9 | 3.8 | 7.6 | 13.3 | 12.3 | 11.4 |
| Planner on the true wind (upper reference) | 18.8 | 21.7 | 25.2 | 20.8 | 16.9 | 8.0 | 12.3 | 6.1 | 10.9 | 23.9 | 17.7 | 20.0 |

### 2022 (QBO 50 hPa, m/s: -6, -7, -5, -7, -12, -13, -12, -7, -1, +5, +8, +8)

| Arm | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ERA5 limited | 11.1 | 17.4 | 16.5 | 15.6 | 13.1 | 12.8 | 5.1 | 3.5 | 5.0 | 13.3 | 16.0 | 16.1 |
| ERA5 1 y | 11.5 | 17.9 | 16.5 | 16.7 | 12.8 | 12.5 | 4.8 | 3.3 | 5.1 | 13.5 | 16.6 | 15.9 |
| ERA5 3 y | 11.2 | 18.7 | 18.0 | 16.9 | 12.8 | 12.6 | 5.3 | 3.5 | 4.9 | 13.7 | 15.8 | 16.1 |
| ERA5 6 y | 11.5 | 16.9 | 18.2 | 17.2 | 12.4 | 13.9 | 5.2 | 3.4 | 4.7 | 14.1 | 16.2 | 16.4 |
| ERA5 archive | 11.8 | 17.6 | 17.5 | 16.3 | 12.9 | 13.2 | 4.9 | 3.5 | 4.7 | 14.2 | 16.3 | 15.5 |
| GP fitted 24 | 11.7 | 15.3 | 13.7 | 14.0 | 12.7 | 13.0 | 5.6 | 3.5 | 4.1 | 12.0 | 16.9 | 13.2 |
| GP fitted 312 | 10.8 | 15.3 | 13.4 | 14.4 | 12.7 | 12.8 | 5.0 | 3.4 | 4.4 | 12.2 | 16.8 | 13.3 |
| cBottle original | 7.7 | 10.1 | 8.0 | 11.0 | 8.8 | 7.8 | 4.7 | 3.3 | 3.1 | 7.2 | 10.6 | 6.9 |
| cBottle tuned | 10.1 | 15.0 | 13.6 | 14.4 | 11.5 | 12.3 | 5.1 | 3.5 | 3.9 | 11.1 | 14.2 | 11.3 |
| cBottle calibrated | 11.6 | 16.6 | 16.6 | 14.5 | 11.5 | 12.8 | 5.2 | 3.4 | 4.3 | 13.1 | 16.2 | 13.9 |
| cBottle calibrated, 24 windows | 11.5 | 17.0 | 15.1 | 16.1 | 12.5 | 12.8 | 5.7 | 3.5 | 4.1 | 12.8 | 15.9 | 14.0 |
| BLE (matched) | 10.6 | 16.5 | 14.6 | 16.1 | 12.4 | 11.4 | 4.8 | 3.5 | 4.2 | 14.0 | 15.8 | 13.5 |
| ERA5 (matched) | 10.5 | 16.0 | 15.2 | 14.3 | 12.3 | 11.9 | 5.3 | 3.5 | 4.2 | 12.2 | 15.6 | 14.5 |
| cBottle calibrated (matched) | 9.8 | 15.8 | 15.4 | 15.3 | 11.9 | 11.8 | 5.1 | 3.2 | 3.7 | 11.9 | 14.2 | 13.3 |
| cBottle original (matched) | 8.0 | 11.6 | 9.2 | 9.7 | 7.7 | 7.5 | 3.5 | 2.0 | 3.1 | 8.1 | 8.4 | 10.1 |
| GP fitted (matched) | 10.9 | 15.9 | 14.8 | 14.0 | 13.1 | 11.6 | 4.7 | 3.4 | 4.1 | 12.9 | 15.7 | 13.2 |
| Drift (no control) | 3.1 | 4.3 | 2.7 | 3.3 | 2.6 | 3.6 | 2.6 | 1.5 | 1.4 | 1.9 | 2.6 | 3.0 |
| Planner on forecast + readings | 10.6 | 15.2 | 13.9 | 14.9 | 12.0 | 11.4 | 5.4 | 3.3 | 4.9 | 12.2 | 15.5 | 13.6 |
| Planner on the true wind (upper reference) | 17.0 | 25.6 | 30.0 | 28.4 | 18.3 | 17.4 | 9.2 | 5.1 | 7.0 | 20.9 | 25.5 | 22.7 |

### 2023 (QBO 50 hPa, m/s: +8, +7, +8, +11, +12, +11, +6, +3, +1, +2, -0, -7)

| Arm | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ERA5 limited | 14.6 | 7.3 | 14.2 | 11.9 | 15.8 | 8.1 | 9.4 | 13.3 | 11.7 | 8.8 | 13.5 | 12.8 |
| ERA5 1 y | 15.4 | 7.5 | 14.5 | 12.4 | 15.3 | 8.2 | 9.9 | 13.4 | 11.9 | 9.2 | 14.0 | 13.8 |
| ERA5 3 y | 15.1 | 7.8 | 14.7 | 11.9 | 15.9 | 8.5 | 9.9 | 13.9 | 11.8 | 8.7 | 13.9 | 13.7 |
| ERA5 6 y | 14.9 | 8.0 | 14.2 | 11.8 | 15.8 | 8.8 | 9.6 | 12.9 | 11.8 | 8.9 | 13.9 | 14.1 |
| ERA5 archive | 14.4 | 7.8 | 14.5 | 11.9 | 15.6 | 8.6 | 9.8 | 13.3 | 11.6 | 9.0 | 13.8 | 13.4 |
| GP fitted 24 | 13.7 | 6.9 | 12.6 | 11.4 | 14.6 | 7.3 | 8.5 | 13.4 | 10.4 | 8.3 | 13.6 | 11.6 |
| GP fitted 312 | 13.7 | 6.7 | 12.6 | 11.0 | 14.1 | 8.0 | 9.0 | 12.3 | 9.6 | 9.4 | 12.5 | 10.3 |
| cBottle original | 8.4 | 5.2 | 8.3 | 8.7 | 9.9 | 5.3 | 6.5 | 10.4 | 7.4 | 6.8 | 9.4 | 8.2 |
| cBottle tuned | 12.4 | 6.3 | 11.1 | 9.8 | 13.8 | 6.6 | 8.0 | 12.1 | 9.4 | 7.7 | 12.6 | 10.7 |
| cBottle calibrated | 13.6 | 7.0 | 12.2 | 11.1 | 14.3 | 6.7 | 9.4 | 12.8 | 10.6 | 7.7 | 13.2 | 13.2 |
| cBottle calibrated, 24 windows | 13.8 | 6.9 | 13.4 | 11.3 | 14.8 | 8.6 | 9.3 | 13.2 | 11.3 | 8.6 | 13.6 | 11.7 |
| BLE (matched) | 13.8 | 7.4 | 12.3 | 10.7 | 14.4 | 8.4 | 8.0 | 13.1 | 9.8 | 7.6 | 13.0 | 11.3 |
| ERA5 (matched) | 14.4 | 7.2 | 13.9 | 11.2 | 15.1 | 7.4 | 8.5 | 12.9 | 10.0 | 8.4 | 13.0 | 12.1 |
| cBottle calibrated (matched) | 13.5 | 7.0 | 12.3 | 10.2 | 13.2 | 7.2 | 8.7 | 11.4 | 9.9 | 8.0 | 12.3 | 12.6 |
| cBottle original (matched) | 9.3 | 5.1 | 7.0 | 5.6 | 8.2 | 4.4 | 5.9 | 8.1 | 6.4 | 6.8 | 7.5 | 6.9 |
| GP fitted (matched) | 14.0 | 6.9 | 13.6 | 10.6 | 15.3 | 7.8 | 9.2 | 12.9 | 8.6 | 7.2 | 12.3 | 11.5 |
| Drift (no control) | 2.3 | 2.2 | 3.1 | 2.3 | 3.2 | 2.3 | 3.7 | 2.7 | 3.4 | 2.8 | 3.4 | 3.7 |
| Planner on forecast + readings | 13.7 | 7.1 | 11.1 | 9.4 | 12.2 | 9.1 | 7.7 | 10.9 | 11.4 | 8.7 | 12.2 | 13.0 |
| Planner on the true wind (upper reference) | 20.1 | 10.1 | 22.6 | 19.3 | 20.9 | 13.9 | 15.4 | 18.8 | 18.1 | 15.0 | 20.6 | 21.8 |

### 2024 (QBO 50 hPa, m/s: -9, -11, -11, -14, -13, -11, -7, -1, +5, +10, +12, +12)

| Arm | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ERA5 limited | 14.0 | 11.6 | 10.2 | 14.2 | 8.0 | 5.8 | 4.9 | 6.2 | 12.9 | 14.8 | 9.9 | 14.5 |
| ERA5 1 y | 14.5 | 12.0 | 9.9 | 14.3 | 8.0 | 5.9 | 5.2 | 6.7 | 12.5 | 15.2 | 10.2 | 14.4 |
| ERA5 3 y | 15.0 | 11.7 | 10.6 | 14.6 | 8.4 | 5.7 | 5.2 | 6.5 | 12.9 | 15.3 | 10.0 | 14.1 |
| ERA5 6 y | 15.4 | 11.4 | 10.9 | 14.9 | 8.0 | 5.9 | 5.3 | 6.4 | 13.8 | 14.9 | 10.5 | 13.8 |
| ERA5 archive | 14.5 | 11.1 | 10.9 | 14.6 | 7.9 | 5.6 | 5.2 | 6.5 | 13.8 | 14.8 | 10.8 | 13.8 |
| GP fitted 24 | 13.3 | 10.0 | 10.5 | 13.4 | 8.3 | 5.5 | 4.5 | 5.2 | 10.6 | 13.9 | 9.3 | 14.4 |
| GP fitted 312 | 13.3 | 9.7 | 9.7 | 13.1 | 7.6 | 4.9 | 4.6 | 5.0 | 11.0 | 13.0 | 9.5 | 12.9 |
| cBottle original | 8.3 | 7.2 | 8.2 | 11.3 | 5.6 | 4.4 | 4.1 | 5.0 | 8.4 | 9.2 | 6.8 | 7.8 |
| cBottle tuned | 13.1 | 9.0 | 10.1 | 13.3 | 7.4 | 6.0 | 5.0 | 5.6 | 9.5 | 12.6 | 8.2 | 11.3 |
| cBottle calibrated | 13.8 | 10.7 | 10.6 | 13.3 | 8.3 | 5.8 | 5.0 | 6.1 | 10.5 | 14.7 | 10.2 | 13.5 |
| cBottle calibrated, 24 windows | 14.1 | 10.6 | 10.9 | 14.0 | 8.4 | 6.4 | 5.1 | 5.9 | 10.8 | 14.6 | 9.5 | 13.3 |
| BLE (matched) | 12.8 | 10.5 | 9.9 | 12.8 | 8.0 | 5.6 | 4.3 | 6.3 | 11.7 | 14.2 | 9.1 | 13.0 |
| ERA5 (matched) | 13.4 | 9.9 | 10.0 | 13.4 | 7.8 | 4.9 | 4.9 | 5.7 | 11.8 | 14.4 | 9.1 | 14.1 |
| cBottle calibrated (matched) | 12.5 | 10.1 | 9.8 | 13.2 | 7.7 | 4.2 | 4.1 | 5.3 | 10.0 | 12.7 | 9.6 | 12.9 |
| cBottle original (matched) | 8.0 | 6.5 | 7.3 | 8.9 | 5.1 | 3.5 | 4.1 | 5.3 | 6.9 | 7.8 | 7.8 | 8.3 |
| GP fitted (matched) | 13.1 | 9.0 | 10.5 | 14.0 | 8.7 | 5.0 | 4.3 | 6.3 | 10.7 | 13.9 | 9.0 | 13.0 |
| Drift (no control) | 3.0 | 2.5 | 2.5 | 2.7 | 2.3 | 1.9 | 1.9 | 1.7 | 2.6 | 3.0 | 2.8 | 2.4 |
| Planner on forecast + readings | 12.7 | 9.2 | 8.6 | 13.1 | 7.7 | 5.1 | 4.5 | 6.4 | 10.0 | 14.4 | 9.6 | 13.2 |
| Planner on the true wind (upper reference) | 20.1 | 19.0 | 14.3 | 20.5 | 13.6 | 9.3 | 8.5 | 10.3 | 19.1 | 22.3 | 14.0 | 20.8 |

## Per seed (hours of 48)

| Arm | 2020 | 2022 | 2023 | 2024 |
|---|---|---|---|---|
| ERA5 limited | 11.51, 11.53, 11.28, 11.35, 10.70 | 12.47, 12.19, 11.89, 12.18, 11.94 | 12.30, 11.94, 11.90, 11.48, 11.29 | 10.49, 10.74, 10.85, 10.65, 10.19 |
| ERA5 1 y | 11.72, 11.12, 11.84, 11.41, 11.61 | 12.53, 11.72, 12.37, 12.40, 12.27 | 12.17, 11.96, 11.99, 12.10, 12.43 | 10.56, 10.83, 10.84, 10.79, 10.72 |
| ERA5 3 y | 11.75, 11.20, 11.11, 11.71, 11.66 | 12.71, 12.64, 12.26, 12.26, 12.41 | 12.23, 12.64, 12.26, 11.81, 11.84 | 10.88, 10.65, 10.82, 10.82, 11.03 |
| ERA5 6 y | 11.32, 12.18, 11.01, 11.10, 11.80 | 12.26, 12.89, 12.36, 12.14, 12.85 | 11.93, 12.12, 11.88, 11.78, 12.56 | 10.87, 11.43, 10.76, 10.82, 10.73 |
| ERA5 archive | 11.57, 11.61, 11.23, 11.42, 11.69 | 12.50, 12.41, 12.38, 12.08, 12.44 | 12.33, 11.88, 11.88, 11.74, 12.03 | 10.64, 10.92, 10.56, 10.94, 10.90 |
| GP fitted 24 | 10.72, 10.37, 9.83, 10.39, 10.49 | 11.12, 11.43, 10.59, 11.66, 11.71 | 11.38, 10.83, 10.41, 11.18, 11.29 | 10.01, 10.12, 9.37, 10.03, 9.99 |
| GP fitted 312 | 10.32, 9.73, 10.64, 9.69, 9.80 | 11.42, 11.34, 11.23, 10.95, 11.12 | 11.07, 10.73, 10.68, 10.82, 10.51 | 9.35, 9.45, 9.89, 9.86, 9.05 |
| cBottle original | 7.59, 8.02, 7.26, 8.07, 6.95 | 7.24, 8.29, 6.96, 7.84, 6.92 | 8.48, 8.10, 7.34, 7.85, 7.57 | 7.21, 7.73, 6.52, 7.44, 7.10 |
| cBottle tuned | 8.82, 9.74, 10.16, 9.45, 9.75 | 10.02, 10.74, 11.34, 10.53, 9.85 | 9.85, 10.44, 10.03, 10.24, 9.66 | 8.98, 9.47, 9.59, 8.89, 9.39 |
| cBottle calibrated | 10.82, 10.59, 10.79, 10.64, 10.90 | 11.66, 11.68, 11.55, 11.25, 12.11 | 10.92, 11.11, 10.92, 10.84, 11.20 | 10.09, 10.14, 10.40, 10.03, 10.37 |
| cBottle calibrated, 24 windows | 10.59, 10.58, 10.47, 10.92, 10.96 | 11.60, 11.67, 11.94, 11.58, 12.03 | 11.46, 11.05, 11.53, 11.19, 11.61 | 10.12, 10.51, 10.51, 10.24, 10.10 |
| BLE (matched) | 10.86, 10.72, 10.40, 10.58, 10.39 | 11.65, 11.65, 11.55, 11.49, 10.97 | 11.20, 10.98, 10.58, 10.84, 10.53 | 10.23, 9.64, 9.56, 9.92, 9.86 |
| ERA5 (matched) | 10.67, 10.47, 10.37, 10.17, 10.84 | 11.72, 11.24, 11.40, 10.67, 11.43 | 11.31, 11.37, 11.21, 10.90, 11.10 | 9.99, 9.50, 10.07, 9.98, 10.16 |
| cBottle calibrated (matched) | 10.16, 9.88, 9.79, 9.79, 10.10 | 11.17, 11.07, 10.88, 10.94, 10.71 | 10.52, 10.48, 10.61, 10.65, 10.43 | 9.40, 9.67, 9.32, 8.82, 9.42 |
| cBottle original (matched) | 6.29, 6.87, 7.17, 6.50, 6.97 | 7.08, 7.99, 7.51, 7.14, 7.42 | 6.13, 6.85, 6.82, 6.55, 7.42 | 6.22, 7.01, 7.04, 6.27, 6.54 |
| GP fitted (matched) | 10.14, 10.50, 10.08, 10.46, 10.39 | 11.21, 11.50, 11.04, 11.21, 10.98 | 10.87, 10.86, 10.50, 10.83, 11.10 | 10.13, 9.87, 9.76, 9.66, 9.55 |
