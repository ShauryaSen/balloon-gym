# Wind-source transfer for the fleet tasks

Status (2026-12-14): built, and tested end to end on synthetic wind. Only partly timed: the Mac was measured,
Unicorn's login node was far slower, and the compute nodes were not measured. Nothing has been submitted,
and there are no results. Every setting marked **open** waits for the user's decision.

This is the station-keeping experiment (`transfer_train.py`, `transfer_eval.py`, `transfer_summary.py`,
paper/EXPERIMENTS.md), applied to the two other benchmark tasks: area coverage and targeted observation
(v2/MISSIONS.md). The same controller is trained on each of five sources of training weather. Every controller is
then tested on the same historical weather, ERA5 2022.

## What is shared with station keeping

| | station keeping | fleet tasks |
|---|---|---|
| training sources | limited, gp, archive, tuned, original | the same files (`transfer_fleet_run.sh` copies `transfer_run.sh`'s list) |
| record checks | `transfer_train.describe`: global, 1 degree, 18 levels, 6 h, no 2021/2022 in training | the same function |
| training launch seeds | 100,000 + `transfer_seeds`, 2,184 split over the windows | the same panel (`transfer_train.panel`) |
| validation | 128 launches on the twelve ERA5 2021 windows, seeds 200,000 up | the same 128 seeds and windows |
| checkpoint | best validation TWR50 | best validation headline (below) |
| forecast | truth 24 h earlier, rebuilt per training window | the same |
| correction scale | fixed 3.2 m/s | the same 3.2 m/s in the same measured-kernel GP (`station_env._column`) |
| test | 384 launches, 12 months x 32, 240 h windows from the 16th, seeds 32(m-1)+i | the same manifest and seeds, checked by `transfer_eval.read_manifest` |
| seeds | 5 per source | 5 per source |
| reference | coast | drift and steer (mission_pilot), scored once per task |
| summary | bootstrap over seeds and launches within month, paired, minus tuned | the same, plus minus steer, plus every metric's mean |

## What is new

**Mission.** These are mission_pilot.py's defaults, unchanged. Four balloons launch on a 250 km ring inside a
500 km disk. The disk's centre is drawn between 10S and 10N at any longitude. Each flight lasts 48 h. The
balloon is kinematic, climbing or sinking at up to 1.1 km per 3 h, in 3 min steps of the true wind. Area coverage
uses a 100 km footprint and 25 km cells. Targeted observation uses 8 sites, each open 6 h in every 12 h, seen
within 50 km. `mission_pilot.draw(seed)` fixes a launch. Its start hour is `records.start_hours(seed, 48 h)`,
the same hour station keeping uses for that seed.

**Environment** (`transfer_fleet_train.make_env`, JAX). It decides every 60 min, and each balloon picks a climb
rate `cap * tanh(u)`. The fleet then flies 20 steps of 3 min, each with the simulator's `step` and `clip`. Drift
in this environment reproduces `mission_pilot.fly(..., "drift")` exactly. The reward is the block's exact
increment of the headline score, so an episode's return is the score, to within float32 at footprint edges
(test-checked). After each block every balloon reads truth minus forecast. One shared buffer holds the last 48
readings, 12 h for four balloons. Each balloon sees the posterior mean and sd at every level of its column. The
other observation features are listed in the script's docstring.

**Learner.** PPO with one policy shared by the fleet (MAPPO with parameter sharing). It uses
balloongym.sim.rl's network (two tanh layers of 64), loss, GAE and return normalisation, with RLConfig's
untuned defaults except 64 fleet episodes per iteration. Each iteration flies all its episodes on one training
window, the next in a shuffled cycle. Validation flies the policy's mean every 50 iterations.

**Scoring.** `transfer_fleet_eval.py` flies each policy's mean action on the test launches and scores the tracks with
`mission_scores` in float64, the same code that scores drift and steer. Rows carry every metric the scorer gives.

## Open decisions

1. **Training budget per run.** Station keeping's 40M transitions are 41,667 single-balloon 48 h episodes,
   which is 10,417 four-balloon fleet episodes, or 163 PPO iterations of 64. That is far less than PPO usually
   needs. The default here is RLConfig's 2,000 iterations of 64 = 128,000 fleet episodes. On synthetic wind,
   area coverage had flattened by 1,500 iterations. Targeted observation stayed below steer, and its policy
   spread was collapsing (see Verified). Recommendation: 2,000 iterations (`BG_ITERATIONS`), decided from 2021
   validation curves of a one-source pilot on real ERA5, never from 2022. If targets stays below steer on 2021
   validation, consider a potential-based shaping term or a larger entropy bonus before the full run, and decide
   that on validation too.
2. **Fleet size.** The default is 4, as in the pilot. Recommendation: keep 4.
3. **Test launches.** The default uses station keeping's 384 seeds and start hours. The region and sites come from
   `mission_pilot.draw(seed)`, so a region's centre is not station keeping's station. Recommendation: keep it. The
   alternative is to centre each region on that seed's station, which pairs tasks launch by launch but changes
   the pilot's draw.
4. **Headline metrics.** coverage (time-mean share of the region covered) and visit_fraction (share of site-window
   slots observed). The other metrics, `ever_covered`, `overlap`, `visits` and `sites_seen`, are reported as means.
   Recommendation: keep these.
5. **Device.** The scripts default to CPU jobs on dean-compute-02 (8 cores each), and `BG_DEVICE=gpu` moves them
   to the Ada GPUs. Throughput on compute-02 is not measured (see Budget). Recommendation: one short timing job on
   each device, then choose.
6. Fixed choices that could be revisited, not swept: a decision every 60 min, a continuous climb rate,
   the reward equal to the score increment (no shaping), 48 shared readings, and the observation features.

## Budget

Measured, steady state, 64 fleet episodes per iteration, 18 levels, 1 degree grid:

| where | area | targets |
|---|---|---|
| Mac (M-series, 14 cores, JAX 0.12.1 and 0.11.2) | 0.19 s per iteration | 0.07 s |
| Unicorn login node (Xeon E5-2698 v3, load ~25 of 32, nice, 8 cores, real 2021 record) | 15 to 31 s | not run |

The login node is about 80 times slower than the Mac on the same code and JAX version, with or without XLA
threading. Station keeping's trainer was killed there for memory, so there is no like-for-like comparison. Treat
the login node as unrepresentative. **Compute-02's CPU and GPU throughput are not measured.**

GPU estimate (assumed, by extrapolation). On station keeping's QR-DQN, the Ada GPU is 3.5 times faster than the
Mac: 11.9 ms against 41.3 ms per vector step of 128 balloons (job 981125's log against a local run). If the fleet
code scales the same, 2,000 iterations take a few minutes on the GPU. Validation (40 x 128 launches), compiles and
record loading add their own time. The archive source loads a new window every iteration, about 2,000 loads, and
that is likely about 40 min a run. Estimate: about 0.15 GPU-hours a run for four sources and about 0.7 for
archive, about 13 GPU-hours for all 50 runs. PPO's sequential 960-step scan may be latency-bound on a GPU, so
budget up to about 30. Scoring is minutes on CPU: on the Mac, five policies x 384 launches took 0.3 min, and
drift and steer took 0.2 to 0.4 min.

Before the full queue, run one timing job per device on compute-02, with 50 iterations on a real record
(`sbatch scripts/transfer_fleet_run.sh area limited 1 time`, and the same with `BG_DEVICE=gpu` and `--gres`). Then choose CPU or GPU.

## Run

```bash
cd v2
python -m pytest tests/test_transfer_fleet.py
# one CPU smoke run per task through Slurm (tiny budget), from a frozen copy:
sbatch scripts/transfer_fleet_run.sh area limited 1 smoke
# everything, after the station-keeping queue (pass its last job id); writes fleet-queue.tsv:
scripts/transfer_fleet_queue.sh <last station job>
# after scoring, from the experiment folder:
python scripts/transfer_fleet_summary.py --rows ../scores/v1/fleet-area --out ../report-v1/fleet-area
python scripts/transfer_fleet_summary.py --rows ../scores/v1/fleet-targets --out ../report-v1/fleet-targets
```

Runs go to `runs/<experiment>/fleet-<task>-<mode>-<source>-s<seed>-<job>/`, with manifest.json, curve.jsonl,
params_best.npz, params_last.npz and trained.json. Rows go to `scores/<experiment>/fleet-<task>/<source>.jsonl`
and `baselines.jsonl`.

## Verified (2026-12-14, all synthetic wind unless stated)

- `pytest tests/test_transfer_fleet.py`: 9 passed. Drift in the environment reproduces mission_pilot's drift tracks
  bit for bit. The in-JAX score and return match mission_scores to 1e-5 for drift and a random policy. The shared
  belief buffer fills hourly. Training cycles windows, selects on validation, and saves loadable checkpoints. The
  CLI writes the manifest and refuses 2021 in training. The evaluator writes policy and baseline rows on the same
  launches. The summary pairs sources against tuned and against steer.
- End-to-end CLI smoke on 16 synthetic records in the experiment's layout (2 training "2019", 2 validation
  "2021", 12 test months "2022", station keeping's manifest form). Both tasks, two sources x five seeds, 6
  iterations each, then eval of 384 launches x 5 seeds per source, baselines, and summary. 4 min 44 s on the Mac.
  max_reward_gap 3e-6, with 0 launches above 1e-5. Identical training files gave identical policies (gp = tuned),
  so training repeats exactly for a fixed seed.
- Learning check: one seed, 1,500 iterations x 64, 3 training and 1 validation synthetic windows, 32 validation
  launches.
  - area coverage: validation coverage went from 0.100 at iteration 150 to 0.107. Drift scored 0.056 and steer
    0.107 on the same launches.
  - targeted observation: validation visit_fraction peaked at 0.087 (iteration 1,200) and ended at 0.076. Drift
    scored 0.049 and steer 0.118. The policy's log std fell to -2.5.
  - So PPO beats drift on both tasks, matches steer on area and stays below it on targets with this budget and
    reward. One seed on made-up wind is not evidence about any real ranking.
- Real records: the 2021 validation record loads, persistence builds, launches draw, and PPO compiles and runs on
  Unicorn's login node (`~/fleet-smoke`). No real-record run trained to completion.

## Limits

- Steer uses the uncorrected persistence forecast and is greedy. It is a reference, not a ceiling. The learned
  policy sees a forecast corrected by readings, which steer does not.
- The environment lives in scripts/transfer_fleet_train.py. It should move to the package if it outlives this
  experiment.
- The kinematic balloon only. No BLE physics.
- These are historical weather records, not real flights.
