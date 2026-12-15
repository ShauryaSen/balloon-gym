# Wind-source transfer for the fleet tasks

Status (2026-12-14, 21:10 ET; targets diagnosis added, see "Targets diagnosis"): built, tested on synthetic wind, timed on an Ada GPU, and piloted on one source
(limited ERA5, seed 1) with 2021 validation only. Nothing is scored on 2022. The full 50 runs are not submitted. Every
setting marked **open** waits for the user's decision. Frozen snapshot: `unicorn:~/balloongym-transfer/fleet1`
(SHA256SUMS inside). Its 9 tests pass there.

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
   **Update (2026-12-14, 21:10 ET):** the targets diagnosis below found an observation limit. Neither a larger entropy
   bonus, nor forecast-drift features, nor a target-altitude action removes it: all score 0.064 to 0.068 vs steer 0.102.
   Shaping was not run. A potential-based term leaves the optimal policy unchanged and adds no information, and
   direct supervision with steer's actions (cloning) already failed. The learner setting is unchanged. Whether to run
   the 50 runs with targets as is, reporting steer as the stronger targets controller, is the user's call.
2. **Fleet size.** The default is 4, as in the pilot. Recommendation: keep 4.
3. **Test launches.** The default uses station keeping's 384 seeds and start hours. The region and sites come from
   `mission_pilot.draw(seed)`, so a region's centre is not station keeping's station. Recommendation: keep it. The
   alternative is to centre each region on that seed's station, which pairs tasks launch by launch but changes
   the pilot's draw.
4. **Headline metrics.** coverage (time-mean share of the region covered) and visit_fraction (share of site-window
   slots observed). The other metrics, `ever_covered`, `overlap`, `visits` and `sites_seen`, are reported as means.
   Recommendation: keep these.
5. **Device.** The scripts default to CPU jobs on dean-compute-02 (8 cores each), and `BG_DEVICE=gpu` moves them
   to the Ada GPUs. The GPU is measured at about 0.3 GPU-hours a run (see Budget); CPU is not. Recommendation: GPU.
6. Fixed choices that could be revisited, not swept: a decision every 60 min, a continuous climb rate,
   the reward equal to the score increment (no shaping), 48 shared readings, and the observation features.

## Budget

Measured on one RTX 6000 Ada (cdses-compute-01, shared `gpu` partition, three of our jobs on the node), 64 fleet
episodes per iteration, 18 levels, 1 degree grid, limited source:

| job | task | what | result |
|---|---|---|---|
| 987213 | area | 50 iterations (`time`) | 0.62 s per iteration in steady state, 1.24 min in all, 1.8 GB RSS |
| 987214 | targets | 50 iterations (`time`) | 0.64 s per iteration, 1.31 min in all, 1.8 GB RSS |
| 987291 | area | 2,000 iterations + 2021 references (`pilot`) | training 15.6 min, job 19.0 min |
| 987292 | targets | 2,000 iterations + 2021 references (`pilot`) | training 17.4 min, job 21.4 min |

A full run (no reference scoring) is about 17 to 19 min, about 0.3 GPU-hours. Archive loads a new window most
iterations and is not timed; assume up to 1 GPU-hour each. The 50 runs come to about 12 GPU-hours for the 40
non-archive runs plus up to 10 for archive. The Mac (0.19 s and 0.07 s per iteration) is faster than the GPU per
iteration. PPO's sequential scan is latency-bound, so CPU jobs on compute-02 may be competitive; they are not
measured. Scoring is minutes on CPU.

**Placement.** The shared `default_partition` (priority tier 10) and `gpu` (tier 15) partitions can use other labs'
idle GPUs. Preemption is by partition tier with REQUEUE, so a job on a lab-owned node is requeued when that lab's
partition (tier 20) needs the GPU. cdses-compute-01 (8 Ada) is in no lab partition, so a `gpu` job there is not
preempted. The records (NFS home) and the venv at `/share/dean/sps252/balloongym-transfer/venv` (the compute-02 venv's
exact packages, plus pytest) are readable there. The archive pool is only on compute-02's scratch, so archive runs
stay on compute-02. A requeued run restarts from scratch in a folder suffixed `-r<n>`; scoring reads only finished
runs.

## Pilot on 2021 validation (limited ERA5, seed 1, 128 launches)

Scored by `transfer_fleet_valid.py` on the trainer's own validation launches and forecast, in float64. One seed and one
source: this is a sanity check, not a result.

| task | learned (best checkpoint) | learned (last) | drift | steer | best iteration |
|---|---|---|---|---|---|
| area, coverage | 0.106 | 0.104 | 0.068 | 0.110 | 1,600 |
| targets, visit_fraction | 0.065 | 0.058 | 0.051 | 0.102 | 750 |

- Area: flat from about iteration 500 (0.105 mean over 550 to 1,000, 0.104 over 1,050 to 2,000). Learned is level with
  steer (paired difference -0.004, launch sd about 0.035).
- Targets: peaks at 750 and then declines (0.061, then 0.059), while the policy's log std falls from -0.55 to -3.25.
  Learned beats drift but stays well below steer (-0.037 paired). This repeats the synthetic-wind result, so
  open decision 1's fallback applies: decide on 2021 validation whether to add a larger entropy bonus or
  potential-based shaping for targets before the full run.

## Targets diagnosis (2026-12-14, 2021 validation only, limited ERA5)

Frozen code for this section: `unicorn:~/balloongym-transfer/fleet2` (fleet1 plus opt-in flags; the defaults reproduce
fleet1). 2022 is never read.

**Measured.**
- Not overfitting. In pilot 987292 the training visit fraction (stochastic policy, 100-iteration means) is flat at
  0.060 to 0.062 from iteration 600 to 2,000, the same level as validation. The "peak at 750 then decline" (0.065,
  then 0.057 to 0.061) is within noise: the launch sd is 0.05, so the standard error of a 128-launch mean is about 0.0045.
- Not PPO alone. `scripts/transfer_fleet_clone.py` flies steer inside the trainer's environment (its target altitude
  turned into the hour's climb rate). On the 2021 launches that scores 0.104 (pilot's steer 0.102), so the environment
  and the action space can express steer. Steer's actions on 576 training launches (3 x 192, 2019) are fitted into the
  policy network by least squares and flown on the 128 validation launches (jobs 987787, 987788):

  | task | drift | steer in env | clone, 64 units | clone, 256 units | fit agreement (climb/stay/sink), 64 / 256 |
  |---|---|---|---|---|---|
  | targets | 0.051 | 0.104 | 0.063 | 0.067 | 66% / 76% |
  | area | 0.068 | 0.110 | 0.099 | 0.101 | 64% / 67% |

  On targets the clone lands where PPO did (0.06), and quadrupling the width barely moves it. So the network cannot
  reproduce steer from this observation: the observation is the limit, not exploration, credit assignment or width.
  On area the same observation is nearly enough (0.10 vs 0.11), as PPO's 0.106 already showed.
- What steer uses that the policy cannot see: steer predicts each candidate altitude's 12 h track in the forecast,
  along the path, including the wind away from the balloon's column and later in time. The policy sees only the
  forecast column at its own position now, plus site bearings, distances and window timing. To reach a 50 km site the
  wind must be integrated along hundreds of km; area coverage (100 km footprint, any cell) needs much less precision.
  Window timing is already in the observation (open now, time to close, time to the next opening). The 60 min decision
  step is shared with steer, so it is not the difference.

**Candidates (written before any pilot ran).** Each setting applies to both tasks. None scores sites or encodes steer's
choice rule.

1. `--features drift`: per level, the (east, north) offset to where the forecast wind carries the balloon in 6 h and
   12 h if it holds that level, by the simulator's step (4 x 18 extra inputs). Reason: the measured missing information
   is the forecast integrated along the path; the policy still has to compare these offsets with sites or cells.
   Checked first by cloning (does the clone reach about 0.09?).
2. `--features drift --action target`: as 1, and the output picks a target altitude across the band, approached at
   the fixed rate (steer's action space, without its planner). Reason: rate noise random-walks the altitude, while the
   drift features describe levels, so a level-valued action matches them and explores coherently.
3. `--entropy-coef 0.01` (10x), base features. Reason: tests the exploration-collapse hypothesis directly. It is
   expected to help little, because the clone ceiling equals the PPO plateau.
4. `--features drift --hidden 256`: only if the drift clone fits steer much better at 256 units than at 64.
5. Baseline (fleet1 setting), second seed: the noise reference for the comparisons.

Pilots: 2,000 iterations, limited ERA5, `transfer_fleet_valid.py` on the 128 validation launches. Two seeds for
anything within 0.02 of steer after one. Area is rechecked with the chosen setting (2 seeds).

**Results (measured, one source, 128 launches, best-validation checkpoint re-scored in float64).** Clones were checked
first: with drift features the targets clone reaches 0.065 (rate action, fit agreement 68%) and 0.069 (target
action, 75%), against steer's 0.104. Area's clone reaches 0.102. So the features do not make steer's choice
learnable either. Candidate 4 was not run: the 256-unit clone had already failed on base features (0.067).

| candidate | job | seed | best iteration | visit fraction, best / last | best minus steer, paired |
|---|---|---|---|---|---|
| baseline (fleet1) | 987292 | 1 | 750 | 0.065 / 0.058 | -0.037 |
| 5 baseline | 988534 (requeued, `-r1`) | 2 | 300 | 0.065 / 0.059 | -0.036 |
| 1 drift features | 988531 | 1 | 1,150 | 0.064 / 0.057 | -0.038 |
| 2 drift features + target action | 988532 | 1 | 1,950 | 0.066 / 0.065 | -0.035 |
| 3 entropy 0.01 | 988533 (requeued, `-r1`) | 1 | 750 | 0.068 / 0.061 | -0.033 |
| steer / drift, same launches | | | | 0.102 / 0.051 | |

Curves: `paper/missions/fleet2_validation.pdf` (data in `fleet2_validation.json`, redraw with
`scripts/transfer_fleet_curves.py --from`). None comes within 0.02 of steer, so no candidate earned a second seed.
The spread across candidates (0.064 to 0.068) is within one standard error of a 128-launch mean (about 0.0045).
With a 10x entropy bonus the policy's spread grows (log std +1.1 at the end) instead of collapsing, and its mean
action scores the same. So the collapse is a symptom, not the cause.

**Conclusion.** No small change to the learner reaches steer on targeted observation. The limit is that a reactive
policy network cannot compute what steer computes each hour: a search over levels of where the forecast carries each
balloon in the next 12 h, and whether that passes within 50 km of a site while it is open. Even supervised imitation
of steer fails with the same network and observation. Closing the gap would need planning inside the policy, such as
a model-based rollout or search over the forecast, not a different PPO setting. That is a different method, not a fix.
The setting stays fleet1's: all fleet2 flags default to it, and area coverage is unchanged (0.106 vs steer 0.110).
For the paper: on targeted observation steer is the stronger controller. The learner beats drift (+0.014) and
stays 0.035 below steer.

## Run

```bash
cd v2
python -m pytest tests/test_transfer_fleet.py
# timing and the one-source pilot (2021 validation only), from the frozen copy:
BG_DEVICE=gpu BG_PYTHON=/share/dean/sps252/balloongym-transfer/venv/bin/python sbatch -p gpu --nodelist=cdses-compute-01 \
  --gres=gpu:nvidia_rtx_6000_ada_generation:1 --cpus-per-task=4 --mem=12G --time=01:30:00 \
  scripts/transfer_fleet_run.sh targets limited 1 pilot          # or: ... 1 time
# everything (not yet submitted): non-archive sources on cdses's idle Ada GPUs, archive on compute-02; writes fleet-queue.tsv
cd ~/balloongym-transfer/fleet1
BG_DEVICE=gpu BG_AT_ONCE=1 BG_PYTHON=/share/dean/sps252/balloongym-transfer/venv/bin/python \
  BG_SBATCH="-p gpu --nodelist=cdses-compute-01" scripts/transfer_fleet_queue.sh
# after scoring, from the experiment folder:
python scripts/transfer_fleet_summary.py --rows ../scores/fleet1/fleet-area --out ../report-fleet1/fleet-area
python scripts/transfer_fleet_summary.py --rows ../scores/fleet1/fleet-targets --out ../report-fleet1/fleet-targets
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
- Real records: two 2,000-iteration runs trained to completion on ERA5 2019 with 2021 validation (987291, 987292;
  see Pilot). `transfer_fleet_valid.py` re-scores the learned policy at exactly the trainer's validation value.

## Limits

- Steer uses the uncorrected persistence forecast and is greedy. It is a reference, not a ceiling. The learned
  policy sees a forecast corrected by readings, which steer does not.
- The environment lives in scripts/transfer_fleet_train.py. It should move to the package if it outlives this
  experiment.
- The kinematic balloon only. No BLE physics.
- These are historical weather records, not real flights.
