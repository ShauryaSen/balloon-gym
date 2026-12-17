# PPO as a second learner: station keeping

Measured. Hours within 50 km per 48-hour flight. QR-DQN = setup C (v2, [v2_test](v2_test.md)); PPO = the frozen
ppo1 configuration (ledger "Second learner: PPO": repeat 10, lr 1e-3, entropy 0.03, tuned on `limited` 2021 only).
Same environment, observation, reward, 128 balloons, launch tables (41,728 launches), 40M transitions, validation and
test. 2021: 128 ERA5 2021 validation launches, mean of the last-quarter evaluations (30M-40M). 2021 best: the scored
checkpoint's own 2021 value (best of ~63, biased upward). 2022: 384 ERA5 2022 test launches, `params_best.npz`, scored
once. Mean ± sample SD over 5 seeds. Historical weather (ERA5), not real flight. Built by `ppo.py` from `ppo.json`.

| Arm | QR-DQN 2021 | PPO 2021 | PPO 2021 seeds 1-5 | QR-DQN 2021 best | PPO 2021 best | QR-DQN 2022 | PPO 2022 | PPO 2022 seeds 1-5 |
|---|---|---|---|---|---|---|---|---|
| ERA5 limited (3 windows) | 13.98 ± 0.15 | 14.12 ± 0.15 | 14.24, 14.25, 13.89, 14.10, 14.11 | 14.97 ± 0.19 | 14.80 ± 0.26 | 12.14 ± 0.23 | 12.24 ± 0.22 | 12.00, 12.22, 12.32, 12.10, 12.55 |
| cBottle original (3) | 8.11 ± 0.34 | 9.62 ± 0.44 | 9.70, 10.30, 9.44, 9.59, 9.08 | 9.98 ± 0.41 | 10.69 ± 0.41 | 7.45 ± 0.60 | 8.57 ± 0.19 | 8.80, 8.42, 8.69, 8.61, 8.34 |
| cBottle calibrated (24) | 13.50 ± 0.28 | 13.25 ± 0.15 | 13.27, 13.44, 13.20, 13.33, 13.04 | 14.64 ± 0.12 | 13.97 ± 0.14 | 11.76 ± 0.21 | 11.08 ± 0.32 | 11.16, 11.21, 11.14, 11.37, 10.53 |
| Fitted random wind (24) | 12.96 ± 0.25 | 13.60 ± 0.23 | 13.60, 13.94, 13.47, 13.64, 13.33 | 14.09 ± 0.21 | 14.28 ± 0.40 | 11.30 ± 0.46 | 11.32 ± 0.32 | 10.90, 11.36, 11.54, 11.13, 11.68 |
| ERA5 1 y (24) | 14.40 ± 0.08 | 14.18 ± 0.12 | 14.18, 13.99, 14.31, 14.20, 14.23 | 15.36 ± 0.13 | 14.70 ± 0.15 | 12.26 ± 0.31 | 12.05 ± 0.21 | 12.39, 11.92, 12.08, 12.03, 11.85 |
| Drift (no control) | 3.49 | 3.49 | | | | 2.72 | same rows | |

## Reading (rule fixed in the ledger before any PPO 2022 score)

The source ranking holds under PPO if the ordering of arm means on 2022 matches QR-DQN's for every pair whose
QR-DQN gap exceeds the larger seed SD (of the two QR-DQN arms).

| Pair | QR-DQN gap | Threshold | PPO gap | Same order |
|---|---|---|---|---|
| limited − original | +4.69 | 0.60 | +3.67 | yes |
| limited − cbottle_calibrated_24 | +0.37 | 0.23 | +1.16 | yes |
| limited − gp_fitted_24 | +0.83 | 0.46 | +0.92 | yes |
| original − cbottle_calibrated_24 | -4.31 | 0.60 | -2.51 | yes |
| original − gp_fitted_24 | -3.85 | 0.60 | -2.75 | yes |
| original − era5_1y | -4.81 | 0.60 | -3.48 | yes |
| cbottle_calibrated_24 − era5_1y | -0.50 | 0.31 | -0.97 | yes |
| gp_fitted_24 − era5_1y | -0.96 | 0.46 | -0.73 | yes |

Verdict: the ranking **holds** under PPO (8 of 8 qualifying pairs in the same order).

Pairs that do not qualify on 2022 (QR-DQN gap inside the threshold), descriptive only:

- limited − era5_1y: QR-DQN -0.12 (threshold 0.31), PPO +0.19 (larger PPO SD 0.22), reversed
- cbottle_calibrated_24 − gp_fitted_24: QR-DQN +0.46 (threshold 0.46), PPO -0.24 (larger PPO SD 0.32), reversed

Same check on 2021 (descriptive only):

- limited − original: QR-DQN +5.87 (threshold 0.34), PPO +4.50, same
- limited − cbottle_calibrated_24: QR-DQN +0.48 (threshold 0.28), PPO +0.86, same
- limited − gp_fitted_24: QR-DQN +1.02 (threshold 0.25), PPO +0.52, same
- limited − era5_1y: QR-DQN -0.42 (threshold 0.15), PPO -0.07, same
- original − cbottle_calibrated_24: QR-DQN -5.39 (threshold 0.34), PPO -3.63, same
- original − gp_fitted_24: QR-DQN -4.85 (threshold 0.34), PPO -3.97, same
- original − era5_1y: QR-DQN -6.29 (threshold 0.34), PPO -4.56, same
- cbottle_calibrated_24 − gp_fitted_24: QR-DQN +0.54 (threshold 0.28), PPO -0.34, reversed
- cbottle_calibrated_24 − era5_1y: QR-DQN -0.90 (threshold 0.28), PPO -0.93, same
- gp_fitted_24 − era5_1y: QR-DQN -1.44 (threshold 0.25), PPO -0.59, same

## Notes (written after reading the scores)

- The rule's verdict is computed above. Two pairs fall outside the rule because QR-DQN's own gap is inside its seed
  spread, and PPO reverses both: ERA5 limited vs ERA5 1 y, and calibrated cBottle (24) vs fitted random wind (24).
  The second is the paper's generator pair. QR-DQN puts calibrated cBottle 0.46 h ahead on 2022 (exactly its
  threshold). PPO puts it 0.24 h behind on 2022 (inside PPO's SD 0.32) and 0.34 h behind on 2021 (outside PPO's SD
  0.23). Under two learners the defensible statement is "comparable to fitted random wind", not "ahead of it".
- PPO narrows original cBottle's deficit (2022: 8.57 vs QR-DQN 7.45 h) but it stays last by more than 2.5 h.
- ERA5 arms: PPO and QR-DQN agree within about 0.2 h on 2022 (limited 12.24 vs 12.14, 1 y 12.05 vs 12.26).
- Learner design differs: PPO decides every 30 min (action held 10 steps, chosen in tuning; with per-step decisions
  it stayed near drift early and reached 10.1 h at 6M), QR-DQN every 3 min with MarcoPolo exploration.
- 2021 best-checkpoint values: PPO is 0.2-0.7 h below QR-DQN for limited, calibrated (24) and 1 y, and above it for
  original and fitted random wind.
