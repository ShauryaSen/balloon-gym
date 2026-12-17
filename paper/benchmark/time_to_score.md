# Time to a stated score (v2 station keeping, QR-DQN setup C)

Built from logs of runs that had already finished (training array 4899, Dec 15 2026, lab cluster `unicorn`): no new
training, no GPU. **2021 validation only** (the 128 ERA5 2021 launches the trainer scored during training); no 2022
score is used or plotted. Hours = validation TWR50 × 48. Everything is **measured** unless labelled
**extrapolated, not run**. Built by `time_to_score.py` from `time_to_score.json`; figure `time_to_score.png` / `.pdf`.

![time to score](time_to_score.png)

## How the wall-clock was derived

- Each run's `curve.jsonl` logs `minutes` with every row: wall-clock since the training loop started, so it **includes the
  JIT compile and the 63 periodic 2021 validations** (every 640,000 transitions). The row at a validation carries a jump of
  about 0.20 min against 0.005 min for an ordinary row (run 4955; the medians are in the json), so validation is part of the logged time. `minutes_no_val` in the
  json removes an *estimate* of that cost (jump minus the run's median ordinary-row jump, summed): derived, not logged.
  Estimated validation share: 12.5–21.2 min per run, 18–23 % of the logged run.
- Cross-check with Slurm (`sacct --duplicates`, JobIDRaw = the number in the run folder name): the logged minutes at 40M
  transitions are 0.7–1.2 min below the job's elapsed time (process start-up and final saving), table below.
- **Preempted attempts are excluded.** Jobs 5041 and 9873 each ran once on an RTX A6000, were preempted (23:12 and 48:19
  of wall time) and restarted afresh (folders `-r1`); only the completed attempt's curve is used. The `-r1` curve starts from zero, so none of the
  lost time enters the minutes.
- **Hardware is mixed.** Seed 5 of both arms (jobs 15667, 15811) ran on an RTX A6000 (92 min); every other run on an
  RTX 6000 Ada (57–68 min logged). The panel-(b) curve and the minutes columns therefore average over both; the table also gives
  the mean over the RTX 6000 Ada runs alone (4 seeds). `speed.md`'s 59.8 min median is RTX 6000 Ada.

| Arm | Run folder | Job (array_task) | GPU | node | logged min at 40M | Slurm elapsed (min) | est. validation (min) |
|---|---|---|---|---|---|---|---|
| limited | full-limited-s1-4955 | 4955 (4899_1) | rtx_6000_ada | elor-compute-02 | 56.83 | 57.52 | 12.8 |
| limited | full-limited-s2-5041-r1 | 5041 (4899_10) | rtx_6000_ada | yosemite | 62.48 | 63.65 | 13.6 |
| limited | full-limited-s3-9873-r1 | 9873 (4899_19) | rtx_6000_ada | elor-compute-02 | 57.59 | 58.15 | 12.8 |
| limited | full-limited-s4-11545 | 11545 (4899_28) | rtx_6000_ada | yosemite | 59.61 | 60.22 | 13.2 |
| limited | full-limited-s5-15667 | 15667 (4899_37) | rtx_a6000 | sun-compute-01 | 91.89 | 92.80 | 21.2 |
| era5_1y | full-era5_1y-s1-4956 | 4956 (4899_2) | rtx_6000_ada | elor-compute-02 | 58.66 | 59.65 | 12.8 |
| era5_1y | full-era5_1y-s2-5928 | 5928 (4899_11) | rtx_6000_ada | yosemite | 65.04 | 66.32 | 13.7 |
| era5_1y | full-era5_1y-s3-11001 | 11001 (4899_20) | rtx_6000_ada | yosemite | 64.04 | 64.63 | 13.7 |
| era5_1y | full-era5_1y-s4-11633 | 11633 (4899_29) | rtx_6000_ada | thickstun-compute-01 | 68.01 | 69.55 | 12.5 |
| era5_1y | full-era5_1y-s5-15811 | 15811 (4899_38) | rtx_a6000 | nikola-compute-17 | 90.99 | 92.40 | 20.2 |

Excluded preempted attempts: full-limited-s2-5041-r1: job 4899_10 preempted after 23:12 on rtx_a6000 (nikola-compute-18); full-limited-s3-9873-r1: job 4899_19 preempted after 48:19 on rtx_a6000 (nikola-compute-17).

## Reference lines (2021 validation, already measured, copied not recomputed)

| Line | Hours of 48 | Source |
|---|---|---|
| Drift (no control) | 3.49 | coast on 2021, v2_test_reference.json valid2021, EXPERIMENTS.md planner section |
| Planner on day-old forecast + readings | 12.47 | v2_test.md reference row, 95% CI [10.59, 14.41] |
| Planner given the true wind | 20.59 | v2_test.md reference row, 95% CI [18.03, 23.18] |

## Table: when the 5-seed mean reaches a score and stays there

Rule: the first evaluation (one per 640,000 transitions) from which the 5-seed **mean** curve is at or above the threshold at
every later evaluation. "GPU min" = the mean over the 5 seeds of each run's own logged minutes at that evaluation (range over
seeds in brackets); "Ada only" = the same over the 4 RTX 6000 Ada runs; "no val." = validation cost removed (estimate).
The last column is **extrapolated, not run**: the same number of transitions at BLE's measured 23.2 transitions/s
(speed.md 2c, job 148011; one environment, 1 GPU + 4 busy cores, no validation time counted). It says nothing about whether BLE's trainer
would learn as much per transition.

| Arm | Threshold | Level (h) | Transitions (M) | GPU min, mean [range] | GPU min, Ada only | GPU min, no val., mean [range] | BLE at 23.2 transitions/s (extrapolated, not run) |
|---|---|---|---|---|---|---|---|
| ERA5 limited (3 windows) | planner on forecast + readings | 12.47 | 1.28 | 3.0 [2.7–4.0] | 2.8 (n=4) | 2.3 [2.1–3.1] | 15.3 h (0.64 days) |
| ERA5 limited (3 windows) | 90 % of own final | 12.58 | 1.28 | 3.0 [2.7–4.0] | 2.8 (n=4) | 2.3 [2.1–3.1] | 15.3 h (0.64 days) |
| ERA5 limited (3 windows) | 95 % of own final | 13.28 | 2.56 | 5.1 [4.5–7.0] | 4.6 (n=4) | 3.9 [3.5–5.3] | 30.7 h (1.28 days) |
| ERA5 1 y (24 windows) | planner on forecast + readings | 12.47 | 0.64 | 2.0 [1.8–2.7] | 1.9 (n=4) | 1.6 [1.4–2.0] | 7.7 h (0.32 days) |
| ERA5 1 y (24 windows) | 90 % of own final | 12.96 | 1.28 | 3.1 [2.7–4.1] | 2.9 (n=4) | 2.4 [2.1–3.2] | 15.3 h (0.64 days) |
| ERA5 1 y (24 windows) | 95 % of own final | 13.68 | 3.84 | 7.4 [6.4–9.8] | 6.8 (n=4) | 5.8 [5.0–7.6] | 46.0 h (1.92 days) |

Own final score per arm (the headline of `v2_validation.md`: mean over seeds of each run's last-quarter evaluations, 30M–40M): ERA5 limited (3 windows) 13.98 h (seeds 13.94, 14.07, 13.87, 14.19, 13.81); ERA5 1 y (24 windows) 14.40 h (seeds 14.53, 14.38, 14.37, 14.30, 14.41).

## Table: each seed on its own curve

Each seed's first evaluation from which that seed's own curve stays at or above the threshold. Range over the seeds that do.

| Arm | Threshold | Level (h) | Seeds that stay above | Transitions (M), range | GPU min, range | GPU min, no val., range |
|---|---|---|---|---|---|---|
| ERA5 limited (3 windows) | planner on forecast + readings | 12.47 | 5 of 5 | 0.64–2.56 | 1.8–7.0 | 1.4–5.3 |
| ERA5 limited (3 windows) | 90 % of own final | 12.58 | 5 of 5 | 0.64–2.56 | 1.8–7.0 | 1.4–5.3 |
| ERA5 limited (3 windows) | 95 % of own final | 13.28 | 4 of 5 | 4.48–29.44 | 7.4–67.8 | 5.7–52.3 |
| ERA5 1 y (24 windows) | planner on forecast + readings | 12.47 | 5 of 5 | 0.64–1.28 | 1.8–4.1 | 1.4–3.2 |
| ERA5 1 y (24 windows) | 90 % of own final | 12.96 | 5 of 5 | 1.28–3.20 | 2.9–6.2 | 2.2–4.9 |
| ERA5 1 y (24 windows) | 95 % of own final | 13.68 | 4 of 5 | 29.44–37.76 | 55.3–67.1 | 43.3–52.3 |

Per seed, first evaluation (M transitions) at which that seed stays at or above the threshold, in seed order 1–5:

- ERA5 limited (3 windows), planner on forecast + readings (12.47 h): 2.56, 1.28, 0.64, 1.28, 2.56
- ERA5 limited (3 windows), 90 % of own final (12.58 h): 2.56, 1.28, 0.64, 1.28, 2.56
- ERA5 limited (3 windows), 95 % of own final (13.28 h): never, 29.44, 19.20, 4.48, 29.44
- ERA5 1 y (24 windows), planner on forecast + readings (12.47 h): 0.64, 0.64, 0.64, 0.64, 1.28
- ERA5 1 y (24 windows), 90 % of own final (12.96 h): 2.56, 3.20, 1.28, 1.92, 1.28
- ERA5 1 y (24 windows), 95 % of own final (13.68 h): 37.76, 35.84, 37.12, never, 29.44

## Caveats

- 2021 validation is the year the checkpoint was monitored on; a test-year number would need the 2022 scoring, which is not read here.
  Nothing was selected on this figure.
- The time axis is coarse (one evaluation per 640,000 transitions, about 1 min) and each point is the score on 128 launches, so a
  threshold crossing is resolved to that step and noisy launches can move it by a few evaluations.
- The mean-curve crossing is earlier than most seeds' own crossing at the 95 % level: averaging five seeds smooths the dips that
  individual seeds keep having (second table). The first table is what the mean controller does, not what one run is guaranteed.
- The planner is one controller and the 12.47 h is one score on the same 128 launches (95 % interval [10.59, 14.41]); the 90 %
  threshold of the limited arm's own final score is 12.58 h, within 0.11 h of it.
- GPU minutes mix two GPU types (seed 5 on an RTX A6000) and the cluster node load of the day; validation is included as logged.
- The BLE column applies BLE's measured throughput to our transition counts. BLE's trainer was never run to these counts, uses
  a different recipe and balloon model (see speed.md fairness notes), and no BLE score is implied.
- Runs are the final attempts in `~/balloongym-transfer/v2/runs` (`/share/dean/sps252/balloongym-transfer/v2/runs`) with a `trained.json`.
