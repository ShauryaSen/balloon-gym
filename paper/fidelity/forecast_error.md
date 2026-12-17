# What forecast error costs: hours within 50 km

**Limitation.** The 128 launches of 2021 validation (12 windows of 240 h from the 16th, 10 or 11 launches each), historical ERA5 weather, not real flight. One stored error pattern per window, scaled to each size, so the sizes differ only in amplitude. A Gaussian-process error is not a real forecast's error: the day-old forecast is placed on the axis by its RMS only. Nothing here reads 2022.

![Hours within 50 km against forecast error](forecast_error.png)

*Caption.* Hours within 50 km of the station, out of 48, when the controller's forecast is the true wind minus a random error field of the given RMS per wind component (the simulator's own error kernel: Matérn 5/2 over 544 km and 1.3 km, Matérn 3/2 over 9.1 h). Blue: the package's planner (MPC, 12 h horizon, replanning every 72 min), with in-flight wind readings correcting the forecast (solid) or without (dashed); 95% bootstrap intervals over launches. Orange: the learned QR-DQN controller (setup C, ERA5 `limited` arm), trained on the day-old forecast and flown zero-shot at each error (dashed, 5 seeds), or trained and validated at that error (solid; 3 seeds at 0 and 5 m/s, 2 at 1 and 3.2); bars ± 1 s.d. over seeds, best-on-validation checkpoints. The dotted line is the measured RMS of the benchmark's day-old (24 h persistence) forecast error on these launches, 5.2 m/s; its markers are the scores with that forecast. Purple dash-dot lines: our own measurement against 780 real Loon flights (`paper/flights/README.md`), ERA5 3.55 m/s and 24-h-old ERA5 5.73 m/s RMS per component. The 5.7 m/s level was added after that measurement. Every controller's correction assumes 3.2 m/s throughout. Grey dashed: no control.

## Hours within 50 km (of 48)

| Controller | 0 | 1 | 2 | 3.2 | 5 | 5.7 | day-old (5.2) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Planner, readings on [95%] | 20.6 [18.0, 23.2] | 19.9 [17.5, 22.3] | 18.5 [16.2, 20.8] | 15.6 [13.6, 17.6] | 13.4 [11.5, 15.3] | 11.7 [10.1, 13.3] | 12.5 [10.6, 14.4]¹ |
| Planner, readings off [95%] | 20.6 [18.1, 23.2] | 18.9 [16.5, 21.3] | 14.9 [13.0, 16.8] | 10.4 [9.0, 11.7] | 7.6 [6.5, 8.6] | 6.9 [5.9, 8.0] | 6.7 [5.7, 7.8] |
| Gain from readings, paired [95%] | 0.0 [-0.1, 0.1] | 1.0 [0.2, 1.8] | 3.6 [2.4, 4.8] | 5.2 [3.9, 6.5] | 5.8 [4.4, 7.3] | 4.8 [3.5, 6.2] | 5.7 [4.3, 7.3] |
| Learned zero-shot, best checkpoint (5 seeds) | 15.4 ± 0.1 | 15.3 ± 0.4 | 15.0 ± 0.4 | 14.9 ± 0.4 | 14.1 ± 0.4 | 14.0 ± 0.4 | 14.8 ± 0.2² |
| Learned zero-shot, last checkpoint (5 seeds) | 15.2 ± 0.4 | 15.2 ± 0.4 | 15.0 ± 0.1 | 14.8 ± 0.4 | 14.2 ± 0.4 | 14.0 ± 0.3 | 13.7 ± 0.5 |
| Learned trained at that error, best checkpoint (seeds: 3, 2, 2, 3) | 17.5 ± 0.4 | 17.4 ± 0.1 | – | 16.4 ± 0.3 | 16.3 ± 0.1 | – | – |
| Learned trained at that error, last checkpoint (seeds: 3, 2, 2, 3) | 16.8 ± 0.6 | 16.9 ± 0.3 | – | 15.9 ± 0.2 | 15.4 ± 0.5 | – | – |
| Learned trained at that error, curve last quarter³ | 16.9 ± 0.4 | 16.7 ± 0.1 | – | 16.0 ± 0.3 | 15.3 ± 0.1 | – | 14.0 ± 0.2⁴ |

¹ ref2's row (same planner, same launches). ² The best checkpoint was chosen on these 128 launches under the day-old forecast, so this cell is biased up; the last checkpoint is unselected. ³ Mean validation score over the last quarter of training (30–40M transitions, GPU), at the training error. ⁴ The paper's 2021 headline for `limited` (same definition, day-old forecast).

**Trained at one error, flown at another** (best checkpoint, mean ± s.d. over seeds, hours; 3 seeds at 0 and 5, 2 at 1 and 3.2):

| Trained at \ flown at | 0 | 1 | 2 | 3.2 | 5 | 5.7 | day-old |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 17.5 ± 0.4 | 17.0 ± 0.5 | 16.5 ± 0.3 | 15.4 ± 0.3 | 14.6 ± 0.4 | 14.4 ± 0.6 | 13.9 ± 0.4 |
| 1 | 17.4 ± 0.0 | 17.4 ± 0.1 | 17.0 ± 0.4 | 16.4 ± 0.2 | 15.5 ± 0.5 | 15.4 ± 0.2 | 14.0 ± 0.4 |
| 3.2 | 16.9 ± 0.6 | 16.9 ± 0.7 | 16.7 ± 0.8 | 16.4 ± 0.3 | 15.6 ± 0.1 | 15.0 ± 0.3 | 13.5 ± 0.3 |
| 5 | 16.8 ± 0.2 | 16.6 ± 0.3 | 16.6 ± 0.2 | 16.3 ± 0.3 | 16.3 ± 0.1 | 15.7 ± 0.2 | 14.0 ± 0.5 |
| day-old (zero-shot, 5 seeds) | 15.4 ± 0.1 | 15.3 ± 0.4 | 15.0 ± 0.4 | 14.9 ± 0.4 | 14.1 ± 0.4 | 14.0 ± 0.4 | 14.8 ± 0.2 |

## Reading (measured, 2021 validation only)

- **Planner.** With readings, 20.6 h at error 0, 19.9 at 1 m/s, 15.6 at 3.2, 13.4 at 5 and 11.7 at 5.7; the day-old forecast gives 12.5, between the 5 and 5.7 m/s GP errors, close to its measured 5.2 m/s. Without readings the fall is steeper (10.4 at 3.2, 6.9 at 5.7, 6.7 day-old); readings are worth 1.0 h at 1 m/s and 5–6 h from 3.2 m/s up. So for the planner the 8.1 h between the day-old row and the true-wind row is forecast error: an information problem.
- **Learned, trained on the day-old forecast.** Nearly flat: 15.4 h with the true wind, 15.3 at 1 m/s, 14.0 at 5.7. A better forecast barely helps a controller that never trained with one.
- **Learned, trained at the error it meets.** 17.5 h at 0, 17.4 at 1, 16.4 at 3.2 and 16.3 at 5 m/s: above zero-shot at every error and above the planner from 3.2 m/s up, but 3.1 h below the planner with the true wind (best checkpoints are chosen at their own error; the unselected last checkpoints give 16.8, 16.9, 15.9, 15.4). They are robust across GP errors (table below), yet under the real day-old forecast all score 13.5–14.0 h, no better than the day-old-trained policy (14.8 best, biased up by selection; 13.7 last): a GP error of matching size does not stand in for persistence error when training.
- **What the assumed size costs.** At 3.2 m/s, the benchmark's assumed scale, the planner with readings scores 15.6 h; at BLE's about 1 m/s, 19.9. The benchmark's actual day-old forecast is larger than the 3.2 m/s its correction assumes (5.2 m/s measured, 12.5 h); against real Loon flights, 3.2 m/s is about ERA5's own analysis error.

## Where the day-old forecast sits

- Measured RMS per component of the 24 h persistence error along the 128 launches (frames spanning each 48 h flight, grid points within 5° of the station, all 18 levels): **5.24 m/s** (median over launches 5.04). Over the whole 10°S–10°N band, by window: 4.74–5.44 m/s.
- The stored error at nominal 3.2 m/s measures 3.23 m/s on the same points (2.97–3.38 over the band, by window), so the axis is close to nominal.
- The benchmark's correction assumes 3.2 m/s (`FORECAST_SIGMA_MS`, fitted at 20–50°N); BLE's forecast error is about 1.0 m/s (project figure, not measured here).
- Against real flights (cited, our own measurement, `paper/flights/README.md`): ERA5 itself is off by 3.55 m/s RMS per component against 780 Loon flights, and 24-h-old ERA5 by 5.73 m/s (4.34 m/s ERA5 against ERA5 on the same samples). So 3.2 m/s is about the size of the analysis error, not of a day-old forecast's.

## Checks

- **Error 0 reproduces the true-wind planner.** With error 0 the forecast equals the truth bit for bit. Readings on: 126/128 launches equal ref2's true-wind row to the step; readings off: 95/128. Mean differences -0.007 and -0.008 h (20.59 and 20.59 against 20.59). All differing launches are in windows flown on two machines (acadia, jingjie-cpu-04); ref2's own unmodified script, run on the machine that gave the most differences (acadia, window 2), matches ours on all 11 launches. The planner's flights change by a few steps between CPU types (floating point), not between code paths.
- **The default path is unchanged.** Without the flag, the copied scorer's day-old planner on windows 0–1 equals ref2's row on 13/22 launches; on the same machine (lisbeth, window 0), ref2's unmodified script and ours agree on all 11.
- **Learned replay.** The learned flights are hardware-sensitive too: replaying the five best checkpoints under the day-old forecast gives 14.93, 14.51, 14.69, 15.03, 14.87 h on CPU against 15.12, 14.69, 14.90, 14.96, 15.17 h logged at training (GPU). So every learned number on this page comes from one CPU job on one machine.

## The same question in the older simulator

`paper/evidence/flights.csv` (balloon_sim, hourly ERA5 on a 2° grid, 32 launches on each of 16 April, July, September and October 2021) has the same planner with a fitted-GP error at 0.5–5 m/s, readings on and off. Other code, other launches and a different readings correction, so these rows are shown beside the new ones, not pooled:

| Older simulator (hourly 2° ERA5, 4 dates) | 0.5 | 1 | 2 | 3.5 | 5 | day-old | true wind |
|---|---:|---:|---:|---:|---:|---:|---:|
| Planner, readings on | 21.3 | 20.8 | 18.7 | 16.5 | 13.5 | 12.5 | 22.4 |
| Planner, readings off | 20.9 | 19.0 | 14.5 | 10.7 | 8.8 | 7.1 | 22.4 |

## Compute and files

- **Compute (sacct).** GPU: 12.38 GPU-hours for the 10 completed training runs (58–85 min each on A6000, A40, H100), 2.11 lost to 5 preemptions (each restarted from zero), about 0.05 for one GPU replay check: **14.5 of 16**. Two of the planned 12 runs (s = 1.0 and 3.2, seed 3) were cancelled before starting, for budget. CPU (sacct): 36 core-hours (planner 32.6 over 158 window jobs, learned evaluations 2.8, checks and error fields 0.7).
- **Code and rows.** `unicorn:/share/dean/sps252/balloongym-transfer/ferr1/` (`planner/`, `learn/`, `errors/`, `runs/`, `scores/`, `logs/`). Ledger entry: `paper/EXPERIMENTS.md`, "What forecast error costs · ferr1".

Reproduce from the repository root: `.venv/bin/python paper/fidelity/forecast_error.py` (reads `forecast_error.json`); `--refresh` first rebuilds the JSON from the cluster rows over SSH.
