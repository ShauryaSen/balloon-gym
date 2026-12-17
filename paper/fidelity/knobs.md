# Coarser wind data: hours within 50 km

**Limitation.** Four 48 h periods in one year (flights start 00 UTC on 16 April, July, September and October 2021), 32 launches each, 128 in all, one controller (MPC, 12 h horizon, no onboard readings). The planner's wind is a coarsened copy of the true weather, so there is no forecast error. The intervals cover the spread between launches within these four periods, not what another period would give.

![Hours within 50 km against each coarsening knob](knobs.png)

*Caption.* Hours within 50 km of the launch point, out of 48, when the planner sees coarser wind data and the balloon flies in the full data. ERA5 winds, four 48 h periods starting 00 UTC on 16 April, July, September and October 2021, 32 launches between 10°S and 10°N in each. Black: mean over all 128 launches with 95% bootstrap intervals (launches resampled within each period). Thin coloured lines: the mean of each period. Full data is 18 height levels, hourly, on a 2° grid. Grey solid line: MPC with full data, pooled. Grey dashed line: no control, pooled. The bars include the large spread between launches, so judge a loss from the paired losses in the table, not from overlapping bars.

## Where performance starts to fall

Losses are paired by launch against full data, pooled over the four periods, with 95% intervals.

- **Height levels:** small loss at 10 levels (1.7 h [0.9, 2.5]) and 9 (2.4 h [1.5, 3.3]), large at 6 (5.7 h [4.5, 7.0]) and 3 (13.0 h [10.9, 15.0]). Every period shows a loss at 9 levels and below; at 10, the April and October intervals include zero. Two levels keep 1.8 h more than no control; one level is no different from it.
- **Time spacing:** small loss from 3 h (0.8 h [0.4, 1.3]) to 6 h (2.0 h [1.3, 2.8]), 3.8 h [2.7, 4.9] at 12 h, large at 24 h (7.9 h [6.2, 9.6]) and frozen (13.7 h [11.5, 15.8]). Periods disagree on how early it matters: at 12 h the loss is April 6.1, July 1.6, September 5.0, October 2.5 h.
- **Horizontal grid:** loss already at 2× (2.2 h [1.4, 3.2]), growing at 4× (6.0 h [4.6, 7.5]) and 8× (10.6 h [8.8, 12.5]). All four periods agree.

The intervals are not adjusted for making many comparisons.

## Hours within 50 km

| Knob | Setting | All four [95%] | April | July | September | October |
|---|---|---:|---:|---:|---:|---:|
| Reference | full data (truth) | 22.4 [20.0, 25.0] | 25.9 | 21.0 | 23.3 | 19.5 |
| Reference | no control (coast) | 4.2 [3.6, 4.9] | 3.0 | 3.9 | 4.3 | 5.6 |
| Height levels | 10 | 20.7 [18.3, 23.2] | 24.0 | 19.6 | 21.1 | 18.1 |
| Height levels | 9 | 20.1 [17.8, 22.3] | 23.7 | 19.3 | 20.7 | 16.5 |
| Height levels | 6 | 16.7 [14.7, 18.8] | 20.2 | 15.4 | 17.2 | 14.1 |
| Height levels | 3 | 9.5 [8.2, 10.9] | 9.8 | 8.1 | 11.9 | 8.1 |
| Height levels | 2 | 6.0 [4.9, 7.0] | 5.4 | 5.3 | 7.1 | 6.1 |
| Height levels | 1 | 4.4 [3.8, 5.1] | 3.5 | 4.8 | 4.2 | 5.2 |
| Time spacing | 3 h | 21.6 [19.3, 24.0] | 25.4 | 20.5 | 22.0 | 18.6 |
| Time spacing | 6 h | 20.5 [18.2, 22.8] | 23.7 | 19.9 | 20.0 | 18.2 |
| Time spacing | 12 h | 18.6 [16.5, 20.8] | 19.8 | 19.4 | 18.2 | 17.0 |
| Time spacing | 24 h | 14.6 [12.7, 16.5] | 16.7 | 13.9 | 15.0 | 12.7 |
| Time spacing | frozen | 8.8 [7.6, 10.0] | 10.3 | 8.7 | 8.5 | 7.6 |
| Horizontal grid | 2×, 4° | 20.2 [18.0, 22.5] | 23.7 | 19.0 | 20.4 | 17.8 |
| Horizontal grid | 4×, 8° | 16.4 [14.4, 18.5] | 18.4 | 15.7 | 17.1 | 14.5 |
| Horizontal grid | 8×, 16° | 11.8 [10.0, 13.7] | 15.0 | 10.8 | 11.6 | 10.0 |

## Hours lost against full data, paired by launch [95%]

| Knob | Setting | All four [95%] | April | July | September | October |
|---|---|---:|---:|---:|---:|---:|
| Reference | no control (coast) | 18.2 [15.9, 20.6] | 22.9 [18.6, 27.1] | 17.1 [13.0, 21.4] | 19.0 [13.4, 24.5] | 14.0 [9.5, 18.8] |
| Height levels | 10 | 1.7 [0.9, 2.5] | 1.9 [-0.2, 4.2] | 1.4 [0.4, 2.5] | 2.2 [0.7, 3.8] | 1.4 [-0.3, 2.9] |
| Height levels | 9 | 2.4 [1.5, 3.3] | 2.2 [0.1, 4.6] | 1.7 [0.1, 3.2] | 2.6 [1.2, 4.3] | 3.0 [1.7, 4.5] |
| Height levels | 6 | 5.7 [4.5, 7.0] | 5.7 [3.6, 8.1] | 5.6 [3.4, 8.1] | 6.1 [3.7, 8.8] | 5.4 [2.7, 8.5] |
| Height levels | 3 | 13.0 [10.9, 15.0] | 16.2 [12.4, 20.0] | 12.9 [9.0, 16.9] | 11.4 [7.2, 15.9] | 11.4 [7.3, 15.8] |
| Height levels | 2 | 16.5 [14.2, 18.8] | 20.6 [16.3, 24.7] | 15.7 [11.2, 20.4] | 16.2 [11.4, 21.3] | 13.4 [8.9, 18.4] |
| Height levels | 1 | 18.0 [15.7, 20.4] | 22.4 [18.1, 26.6] | 16.2 [12.1, 20.5] | 19.1 [13.6, 24.6] | 14.4 [9.8, 19.1] |
| Time spacing | 3 h | 0.8 [0.4, 1.3] | 0.6 [-0.3, 1.6] | 0.5 [-0.1, 1.2] | 1.2 [0.4, 2.3] | 0.9 [0.0, 2.0] |
| Time spacing | 6 h | 2.0 [1.3, 2.8] | 2.3 [1.2, 3.5] | 1.1 [0.4, 2.0] | 3.2 [1.3, 5.6] | 1.3 [-0.3, 2.9] |
| Time spacing | 12 h | 3.8 [2.7, 4.9] | 6.1 [3.8, 8.6] | 1.6 [0.4, 2.8] | 5.0 [2.7, 7.6] | 2.5 [0.1, 5.0] |
| Time spacing | 24 h | 7.9 [6.2, 9.6] | 9.3 [6.4, 12.0] | 7.1 [3.9, 10.8] | 8.3 [4.7, 12.3] | 6.8 [3.9, 10.3] |
| Time spacing | frozen | 13.7 [11.5, 15.8] | 15.6 [11.6, 19.8] | 12.3 [8.7, 16.2] | 14.8 [9.9, 19.9] | 11.9 [7.8, 16.3] |
| Horizontal grid | 2×, 4° | 2.2 [1.4, 3.2] | 2.3 [1.1, 3.6] | 2.0 [0.5, 4.2] | 2.9 [0.8, 5.4] | 1.7 [0.1, 3.5] |
| Horizontal grid | 4×, 8° | 6.0 [4.6, 7.5] | 7.6 [4.9, 10.4] | 5.3 [2.5, 8.6] | 6.2 [3.4, 9.4] | 5.1 [2.5, 7.9] |
| Horizontal grid | 8×, 16° | 10.6 [8.8, 12.5] | 11.0 [7.9, 14.2] | 10.3 [6.2, 14.5] | 11.7 [7.7, 16.0] | 9.5 [6.1, 13.3] |

## Same settings in every period

All 16 conditions, including full data and no control, exist in all four periods with 32 launches each. The 35 settings recorded with each flight are identical across them, and the counts match the raw flight logs (`knobs.py --check-settings`). Each period has its own full-data and no-control flights, and every loss is taken within a period. Launch sites are the same across periods except for 5 of the 32 seeds (13, 24, 26, 30, 31). July was flown on 17 November and the other three later; the logs do not record the code version, but the flight code for these conditions did not change in between (git history and the cluster copy, checked by hand on 16 December).

## Stored but not used here

Listed only. None of these was analysed for this page.

- **Same planner with onboard readings:** all three knobs in all four periods (`on/` conditions).
- **Other planner settings, July only:** height levels at twice the climb limit; time spacing at 6 h and 24 h planning horizons (`results/rows-fidelity-2026-11-17.jsonl`).
- **Learned controller (QR-DQN), July 2021:** all three knobs applied to the *training* wind, tested in true wind, 5 training seeds × 32 launches (`learner.csv`). This is a different question from the one above.
- **Learned controller, height levels only (2, 6, 18), other periods:** `paper/transfer/` (August to October 2021) and `paper/annual/` (2022, not opened).

Reproduce from the repository root: `.venv/bin/python paper/fidelity/knobs.py`. Flight counts come from `paper/evidence/flights.csv`.
