# v2 station keeping: 2022 test hours

Measured. Hours within 50 km per 48-hour flight (TWR50 x 48). 2022: the 384 ERA5 2022 test launches (12 windows
of 240 h from the 16th of each month, 32 launches each), each policy scored once with `params_best.npz` (v1's rule:
the checkpoint with the best 2021 validation TWR50). 2021: the 128 ERA5 2021 validation launches; the headline 2021
column is the last-quarter mean of training (as in v2_validation.md); the scored checkpoint's own 2021 value is
selected as the best of ~63 evaluations, so it is biased upward. Mean and sample SD across 5 seeds. QBO split:
Jan-Aug 2022 (easterly, 256 launches) vs Sep-Dec (128). Historical weather (ERA5), not real flight. Built by
`v2_test.py` from `v2_test.json` (per policy and month: ticks within 50 km, steps, launches).
Reference rows: the package's built-in station-keeping MPC (12 h horizon, replanning every 72 min, default settings,
untuned), scored once per split by `bg.evaluate` on the same launches; cells are the mean over launches with a 95 %
bootstrap interval over launches in brackets (one controller, no seeds). Per launch in `v2_test_reference.json`.

| Arm | Windows | 2021 val. (last quarter), seeds 1-5 | 2021 mean ± SD | 2021 val. of scored checkpoint, mean ± SD | 2022 test, seeds 1-5 | 2022 mean ± SD | 2022 Jan-Aug (easterly QBO) | 2022 Sep-Dec | Sep-Dec minus Jan-Aug |
|---|---|---|---|---|---|---|---|---|---|
| ERA5 limited | 3 | 13.94, 14.07, 13.87, 14.19, 13.81 | 13.98 ± 0.15 | 14.97 ± 0.19 | 12.47, 12.19, 11.89, 12.18, 11.94 | 12.14 ± 0.23 | 11.90 ± 0.29 | 12.61 ± 0.19 | +0.71 |
| ERA5 1 y | 24 | 14.53, 14.38, 14.37, 14.30, 14.41 | 14.40 ± 0.08 | 15.36 ± 0.13 | 12.53, 11.72, 12.37, 12.40, 12.27 | 12.26 ± 0.31 | 12.01 ± 0.19 | 12.76 ± 0.60 | +0.75 |
| ERA5 3 y | 72 | 14.21, 14.75, 14.05, 14.25, 14.30 | 14.31 ± 0.26 | 15.25 ± 0.23 | 12.71, 12.64, 12.26, 12.26, 12.41 | 12.46 ± 0.21 | 12.38 ± 0.21 | 12.62 ± 0.52 | +0.24 |
| ERA5 6 y | 144 | 14.17, 13.89, 14.63, 14.34, 13.89 | 14.18 ± 0.31 | 15.22 ± 0.14 | 12.26, 12.89, 12.36, 12.14, 12.85 | 12.50 ± 0.35 | 12.34 ± 0.49 | 12.83 ± 0.27 | +0.49 |
| ERA5 archive | 312 | 13.94, 14.29, 13.77, 14.20, 13.89 | 14.02 ± 0.22 | 15.00 ± 0.23 | 12.50, 12.41, 12.38, 12.08, 12.44 | 12.36 ± 0.16 | 12.21 ± 0.28 | 12.66 ± 0.38 | +0.45 |
| *Generated weather* | | | | | | | | | |
| GP fitted 24 | 24 | 12.97, 12.83, 13.10, 13.27, 12.63 | 12.96 ± 0.25 | 14.09 ± 0.21 | 11.12, 11.43, 10.59, 11.66, 11.71 | 11.30 ± 0.46 | 11.18 ± 0.47 | 11.55 ± 0.55 | +0.37 |
| GP fitted 312 | 312 | 13.19, 12.88, 13.00, 12.81, 13.12 | 13.00 ± 0.16 | 14.27 ± 0.11 | 11.42, 11.34, 11.23, 10.95, 11.12 | 11.21 ± 0.19 | 10.98 ± 0.23 | 11.67 ± 0.42 | +0.69 |
| cBottle original | 3 | 7.78, 8.32, 8.53, 8.17, 7.75 | 8.11 ± 0.34 | 9.98 ± 0.41 | 7.24, 8.29, 6.96, 7.84, 6.92 | 7.45 ± 0.60 | 7.69 ± 0.59 | 6.96 ± 0.77 | -0.73 |
| cBottle tuned | 3 | 11.16, 11.13, 11.61, 12.06, 11.38 | 11.47 ± 0.38 | 13.16 ± 0.15 | 10.02, 10.74, 11.34, 10.53, 9.85 | 10.50 ± 0.60 | 10.67 ± 0.67 | 10.14 ± 0.59 | -0.53 |
| cBottle calibrated | 3 | 13.09, 13.57, 13.59, 13.31, 12.93 | 13.30 ± 0.29 | 14.34 ± 0.10 | 11.66, 11.68, 11.55, 11.25, 12.11 | 11.65 ± 0.31 | 11.54 ± 0.30 | 11.87 ± 0.36 | +0.33 |
| cBottle calibrated, 24 windows | 24 | 13.74, 13.63, 13.64, 13.46, 13.03 | 13.50 ± 0.28 | 14.64 ± 0.12 | 11.60, 11.67, 11.94, 11.58, 12.03 | 11.76 ± 0.21 | 11.79 ± 0.17 | 11.71 ± 0.40 | -0.08 |
| Drift (no control, baseline) | n/a | not run | n/a | n/a | one controller | 2.72 | 2.96 | 2.23 | -0.73 |
| Forecast-search planner (MPC on forecast + readings, baseline) | n/a | one controller | 12.47 [10.59, 14.41] | n/a | one controller | 11.08 [10.04, 12.24] | 10.85 [9.49, 12.24] | 11.56 [9.64, 13.54] | +0.71 |
| Forecast-search planner on the true wind (upper reference) | n/a | one controller | 20.59 [18.03, 23.18] | n/a | one controller | 18.93 [17.44, 20.53] | 18.88 [16.99, 20.90] | 19.03 [16.44, 21.67] | +0.14 |

## Reading (ledger rule applied literally)

A gap is "more than the seed spread" when it exceeds the larger of the two arms' sample SDs (our operationalisation; the rule does not fix one).

1. Calibrated cBottle is **comparable to** GP fitted 24, not above it: 11.65 ± 0.31 vs 11.30 ± 0.46 h, gap +0.35 inside GP 24's SD. It is above GP fitted 312 (+0.44), tuned (+1.15) and original (+4.20). The 24-window variant reads the same (11.76 ± 0.21, +0.46 over GP 24, inside its 0.46 SD).
2. Amount of ERA5: on 2022, 3 y (+0.32) and 6 y (+0.36) beat limited by more than the seed spread, 1 y (+0.12) and archive (+0.22) do not; on 2021, 1 y and 3 y did and 6 y did not, so the only gain new on 2022 is 6 y, by 0.02 h over its SD. The 2022 gains sit in Jan-Aug (easterly QBO: 3 y +0.48, archive +0.31, 6 y +0.44 inside its 0.49 SD) and vanish in Sep-Dec (+0.01 to +0.22, all inside). There is no monotone trend in years (archive is below 3 y and 6 y).
3. More generated windows do not matter on either year: GP 312 minus 24 is +0.04 (2021) and -0.09 (2022); calibrated 24 minus 3 is +0.20 and +0.11, all inside the spread.
4. Ordering: the group order is unchanged (ERA5 > calibrated cBottle > GP > tuned > original); inside groups 1 y falls from first to fourth, 6 y rises to first and the GP arms swap, all within seed spread (Spearman 0.93 over 11 arms). Every arm loses 1.65-2.14 h from 2021 to 2022 except tuned (-0.97) and original (-0.66).

## Learned policies against the planner (2022, paired by launch)

Measured. Per launch: the arm's mean over its 5 seeds minus the planner (MPC on forecast + readings), hours of 48; mean and 95 % bootstrap interval over the 384 launches (launches resampled, seeds kept together).

| Arm | Learned minus planner, hours [95 % interval] |
|---|---|
| ERA5 limited | 1.05 [0.43, 1.69] |
| ERA5 1 y | 1.17 [0.52, 1.84] |
| ERA5 3 y | 1.37 [0.69, 2.07] |
| ERA5 6 y | 1.41 [0.76, 2.08] |
| ERA5 archive | 1.27 [0.62, 1.94] |
| GP fitted 24 | 0.22 [-0.46, 0.85] |
| GP fitted 312 | 0.13 [-0.51, 0.75] |
| cBottle original | -3.63 [-4.52, -2.78] |
| cBottle tuned | -0.59 [-1.28, 0.08] |
| cBottle calibrated | 0.56 [-0.07, 1.21] |
| cBottle calibrated, 24 windows | 0.68 [0.07, 1.30] |

## By month (2022, mean ± SD across seeds, hours of 48)

| Arm | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ERA5 limited | 11.15 ± 0.65 | 17.43 ± 0.84 | 16.53 ± 0.67 | 15.57 ± 0.88 | 13.08 ± 0.51 | 12.79 ± 0.80 | 5.12 ± 0.78 | 3.54 ± 0.23 | 4.99 ± 0.33 | 13.29 ± 0.87 | 16.01 ± 0.63 | 16.13 ± 0.27 |
| ERA5 1 y | 11.48 ± 0.81 | 17.87 ± 0.84 | 16.53 ± 1.32 | 16.74 ± 0.19 | 12.78 ± 0.53 | 12.54 ± 0.92 | 4.80 ± 0.43 | 3.33 ± 0.46 | 5.06 ± 0.34 | 13.46 ± 1.06 | 16.65 ± 1.36 | 15.88 ± 0.61 |
| ERA5 3 y | 11.23 ± 0.67 | 18.74 ± 1.39 | 18.02 ± 1.07 | 16.87 ± 0.35 | 12.82 ± 0.59 | 12.58 ± 0.57 | 5.30 ± 0.65 | 3.45 ± 0.23 | 4.88 ± 0.19 | 13.69 ± 0.70 | 15.77 ± 1.26 | 16.13 ± 0.83 |
| ERA5 6 y | 11.51 ± 0.70 | 16.93 ± 1.19 | 18.23 ± 1.00 | 17.18 ± 1.09 | 12.38 ± 0.91 | 13.87 ± 0.78 | 5.23 ± 0.39 | 3.35 ± 0.40 | 4.69 ± 0.40 | 14.05 ± 0.95 | 16.16 ± 0.28 | 16.41 ± 0.68 |
| ERA5 archive | 11.75 ± 0.25 | 17.58 ± 0.89 | 17.54 ± 0.45 | 16.26 ± 1.42 | 12.94 ± 1.18 | 13.17 ± 0.88 | 4.90 ± 0.52 | 3.52 ± 0.35 | 4.66 ± 0.35 | 14.21 ± 1.22 | 16.26 ± 0.57 | 15.51 ± 0.19 |
| GP fitted 24 | 11.71 ± 0.41 | 15.28 ± 1.86 | 13.70 ± 1.20 | 14.00 ± 0.55 | 12.69 ± 0.89 | 12.95 ± 1.08 | 5.55 ± 0.72 | 3.54 ± 0.24 | 4.11 ± 0.31 | 12.03 ± 0.73 | 16.88 ± 0.71 | 13.18 ± 1.13 |
| GP fitted 312 | 10.83 ± 0.58 | 15.35 ± 1.23 | 13.39 ± 0.79 | 14.39 ± 0.66 | 12.67 ± 0.47 | 12.80 ± 0.70 | 4.99 ± 0.74 | 3.45 ± 0.20 | 4.42 ± 0.54 | 12.20 ± 0.71 | 16.80 ± 1.38 | 13.26 ± 0.58 |
| cBottle original | 7.71 ± 0.95 | 10.14 ± 1.83 | 8.04 ± 1.19 | 10.97 ± 0.89 | 8.84 ± 0.79 | 7.84 ± 0.41 | 4.71 ± 1.10 | 3.30 ± 0.31 | 3.10 ± 0.55 | 7.22 ± 0.99 | 10.64 ± 0.82 | 6.88 ± 1.51 |
| cBottle tuned | 10.07 ± 0.83 | 15.04 ± 0.73 | 13.55 ± 1.31 | 14.40 ± 1.61 | 11.46 ± 1.65 | 12.29 ± 0.54 | 5.11 ± 0.66 | 3.46 ± 0.27 | 3.92 ± 0.56 | 11.13 ± 0.65 | 14.19 ± 1.22 | 11.34 ± 0.76 |
| cBottle calibrated | 11.61 ± 1.11 | 16.57 ± 0.87 | 16.64 ± 1.41 | 14.50 ± 0.34 | 11.54 ± 0.56 | 12.80 ± 0.83 | 5.23 ± 0.75 | 3.43 ± 0.10 | 4.29 ± 0.50 | 13.14 ± 0.93 | 16.18 ± 0.96 | 13.86 ± 1.08 |
| cBottle calibrated, 24 windows | 11.50 ± 1.18 | 17.00 ± 1.06 | 15.13 ± 0.29 | 16.09 ± 0.29 | 12.54 ± 0.99 | 12.85 ± 0.68 | 5.72 ± 0.29 | 3.48 ± 0.24 | 4.13 ± 0.29 | 12.80 ± 0.95 | 15.87 ± 0.76 | 14.03 ± 0.90 |
| Drift (no control) | 3.08 | 4.34 | 2.65 | 3.33 | 2.60 | 3.57 | 2.59 | 1.51 | 1.41 | 1.86 | 2.62 | 3.02 |
| Forecast-search planner (MPC on forecast + readings, baseline) | 10.63 | 15.24 | 13.92 | 14.86 | 12.02 | 11.38 | 5.44 | 3.31 | 4.92 | 12.21 | 15.50 | 13.59 |
| Forecast-search planner on the true wind (upper reference) | 16.96 | 25.64 | 30.04 | 28.35 | 18.32 | 17.40 | 9.24 | 5.09 | 7.02 | 20.87 | 25.49 | 22.72 |
