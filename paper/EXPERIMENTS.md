# BalloonGym experiment ledger · December 14

Unicorn root is `~/balloongym-transfer`. The snapshot is `v1`. Inspect the queue with `ssh unicorn 'bash -lc "squeue -u sps252"'` and see `v1/queue.tsv` before submitting anything. The local project is now balloon-gym. The old local name is a compatibility symlink. Historical cluster paths have not changed.

## Station keeping

All five global sources use setup C with 128 parallel balloons per update, 312,500 updates of the environment (40 million transitions), 2,184 launch draws, five training seeds, the same 128 ERA5 validation launches in 2021 and the same 384 test launches in 2022. Each month contributes a 240-hour window starting on the 16th. Score raw time within 50 km. Every arm uses yesterday's winds with the same 3.2 m/s correction scale. The earlier pilot used each record's error size. Compare the new runs only to one another.

| Training source | First seed | Seeds 2–5 | Scoring |
|---|---|---|---|
| Three ERA5 windows | 981125 | 981385 | 981388 |
| Correlated random wind | 981126 | 981386 | 981389 |
| ERA5 archive sample | 981390 | 981391 | 981392 |
| Fine-tuned cBottle | 981393 | 981394 | 981395 |
| Original cBottle | 981396 | 981397 | 981398 |

- Limited ERA5 and the two cBottle variants use January, April and July 2019. GP uses three draws on the same grid. The archive arm uses the first and last available ten-day segment starting in each month from 2007 through 2019. That gives 312 of 474 windows because each 40M run can use at most 326 distinct episodes per parallel balloon.
- Common records and manifests completed in 981082. Full pool 981117 succeeded on compute-02 local scratch after 981089 hit the home quota. The incomplete export was moved out of home. GP generation 981095 completed. The short training test 981107 used a different calibration and is excluded.
- Paired original and tuned generation runs in order, July 981080, January 981102, April 981104. Inspect `cbottle/pair-*.log` and each date's JSON for discontinuities. The two training queues run one seed at a time each. Training logs are `v1/train-*.log`, curves in `runs/v1/*/curve.jsonl`, outputs in `scores/v1/`. Scoring requires all five successful seeds. A failed dependency can cancel children. Check every affected job before resubmitting.
- 17:15 ET Dec 14: rewired so the GPU freed by cBottle generation is used. Tuned 981393 now waits only on 981104. Original 981396 waits on 981104 and the GP array 981386 instead of the archive array. Four lanes: limited→archive, GP→original, cBottle pairs→tuned, matched BLE. Expected finish around 04:30 Dec 15 instead of about 09:45.
- Audit, Dec 14 evening (read-only review, no score files opened). No finding invalidates a comparison and no job needs resubmitting. Three caveats to disclose. (1) The tuned cBottle level-noise setting rho = 0.9 was picked with stratodiff tools/cbottle_pick_rho.py on 4 dates, two of them in 2022 (2022-04-30, 2022-12-29). That breaks the no-2022 rule. The trend is monotone and 0.9 is the grid edge, so a pick on 2021 only would probably agree. Rerun it on 2021 only when a GPU is free and record the result. (2) The GP arm's 24 h persistence forecast error is 8.31 m/s per component vs 5.33 (ERA5 2019) and 5.20 (ERA5 2021), measured in July at ±10°. Its 9.1 h kernel time scale makes the winds less predictable, so a GP gap mixes structure with predictability. (3) The tuned fine-tune used ERA5 2007–2019, which overlaps the archive and limited arms. The released cBottle-video training years are unchecked. CPU-only scoring may wait behind GPU lanes because the node's CPUs are fully allocated.
- Quasi-biennial oscillation (QBO) phase, from the NOAA CPC 50 hPa zonal wind index at https://www.cpc.ncep.noaa.gov/data/indices/qbo.u50.index (original series, m/s). Training windows 2019 were Jan -3.3, Apr +6.3, Jul +7.3. Validation 2021 was westerly (positive) through September, then turned easterly. Test 2022 was easterly from January to August (-5 to -13) and westerly from October to December (+5 to +8). The three 2019 training windows are mostly westerly, and the test year is mostly easterly. The archive spans both phases. Read per-window scores by phase before attributing any archive advantage to the amount of data alone.
- After scoring, use `python scripts/transfer_summary.py --rows ../scores/v1 --out ../report-v1` from v1 with NumPy. Report uncertainty by run and launch. Test outcomes cannot be used to select checkpoints. A win against some sources does not imply a win against all.
- Reference run 981381 separately evaluates the older July 2/6/18-layer controllers and drift. Output `reference/v1/july.jsonl` contains 6,144 verified rows. [Counts by launch](annual/steps.csv) reproduce 6.66, 10.02 and 10.87 hours within range for 2, 6 and 18 levels respectively. This is distinct from the five-source experiment. Its altitude coordinates and correction scale changed from the old pilot.
- Original BLE supplies local weather. Its matched local comparison needs separate controls for the patch boundary and forecast history. It is outside the global queue.

## Restored arms · v1b (written 19:10 ET Dec 14, before any v1b job trained and before any score)

Snapshot `~/balloongym-transfer/v1b`: v1's package and scripts, plus the arm names below. Training, validation, test manifest, seeds 1–5, 40M transitions, 2,184 launch draws and σ = 3.2 m/s are v1's. `transfer_run.sh` differs from v1 only by the added arms and by where it runs: shared `gpu` partition on RTX 6000 Ada (v1's GPU type), `--requeue`, the `/share` venv, and a restart rule (a finished run is kept; a requeued attempt starts afresh in its own folder; scoring reads only folders with `trained.json`). Scoring uses v1's unchanged `transfer_score.sh`. Outputs `runs/v1b`, `scores/v1b` (not to be opened before the main thread says so). Restores DESIGN-AUDIT finding 1 and missing comparisons 2–3.

- **ERA5 scaling curve.** Same rule as the archive arm (first and last available ten-day segment starting in each month), most recent years, nested: `era5_1y` = 2019 (24 windows), `era5_3y` = 2017–2019 (72), `era5_6y` = 2014–2019 (144). The v1 archive arm (2007–2019, 312) is the 13-year point. Reason: separates amount of data from season coverage, since every point covers all twelve months. The rule was fixed here before any score; "most recent years" keeps every set nested and closest to the test year without touching 2020–2022. Records are copied from compute-02's pool to `/share/dean/sps252/balloongym-transfer/v1b/era5_pool` and checked by SHA-256 (job 987453).
- **gp_fitted_era5.** Replaces the v1 GP arm, whose settings were defaults and whose forecast error is error-shaped (DESIGN-AUDIT table A). Gaussian wind, mean per height plus a separable field: 36 × 36 covariance of (u, v) over the 18 heights, times powered-exponential correlations exp(−(d/ℓ)^p) in time, latitude and longitude. All of it is estimated from the 312 archive windows (2007–2019) over the launch band |lat| ≤ 10°, the band where launches are drawn and where the generator statistics are reported; correlation lengths are fitted by least squares to the anomaly correlation at lags 6–72 h, 1–12° latitude and 1–30° longitude. No 2020–2022 data. Each 240 h window is drawn jointly (no joins). `gp_fitted_24` = draws 0–23, `gp_fitted_312` = draws 0–311 (nested, seeds 20190000 + i). Code `v2/scripts/transfer_gpfit.py`. Gate before training, fixed now: with `paper/generator/stats.py`, launch band, the mean 24 h change must lie in ERA5's year-to-year range (Jan/Apr/Jul, 5.91–6.54 m/s) and the mean adjacent-level change in 2.58–3.04 m/s (July range). If it fails, the fit is fixed (model form), not tuned against any other number. Opposing winds and reversals are reported, not gated.
- Compute: lab node full until about 04:00, so training uses the shared partition, at most 8 jobs at once and 40 GPU-hours in total.

| v1b arm | Windows | Training (array tasks, seed-major) | Scoring |
|---|---|---|---|
| era5_1y | 24 | 987505_{1,4,7,10,13} | 987506 |
| era5_3y | 72 | 987505_{2,5,8,11,14} | 987507 |
| era5_6y | 144 | 987505_{3,6,9,12,15} | 987508 |
| gp_fitted_24 | 24 | 987750_{1,3,5,7,9} | 987751 |
| gp_fitted_312 | 312 | 987750_{2,4,6,8,10} | 987752 |

- Jobs: readability check 987452 (gpu partition, home and `/share` records and JAX GPU, passed); copy and fit 987453 (SHA-256 verified); generation 987587; statistics and gate 987597. Each training array runs at most 4 tasks at once. Snapshot hashes in `v1b/SHA256SUMS`.
- Fit (from `gpfit/fit.json`): powered-exponential correlation, time ℓ = 230 h, p = 0.68 (fitted 0.805 vs ERA5 0.807 at 24 h); latitude ℓ = 15.2°, p = 1.48; longitude ℓ = 38.4°, p = 1.18. Mean u −2.3 to 0 m/s, standard deviation of u 8–15 m/s and of v 3–7 m/s by height.
- Gate passed on all 312 windows ([stats](generator/gp_fitted/stats.json), [fit](generator/gp_fitted/fit.json)). Launch band, measured: 24 h change 6.06 (24 windows) and 6.09 (312) m/s against 5.91–6.54; adjacent-level change 2.69 and 2.70 against 2.58–3.04. Not gated: opposing winds 0.71 and 0.70 (ERA5 archive 0.70, 2021 0.72, yearly 0.62–0.78), u reversal 0.78 and 0.77 (archive 0.78), v reversal 0.97 (0.97). The field is homogeneous in latitude, so over 30°S–30°N it keeps launch-band values (opposing 0.70 against ERA5's 0.52). Disclose that.

## Other evidence

[July fleet pilot](missions/july.json) uses 32 launches from the July 2021 validation window with the defaults in [mission_pilot.py](../v2/scripts/mission_pilot.py), seeds 0–31. This is a demonstration of scoring and simple steering. It cannot establish which training source transfers best. See the [sounding comparison](sondes/README.md) and [resolution check](weather/README.md) before describing the weather reference.

## Release provenance

The fine-tuning code lives in the sibling stratodiff project, especially tools/cbottle_finetune.py and tools/cbottle_slot.py. The Unicorn cache metadata records Hugging Face revision [da17b5f](https://huggingface.co/nvidia/cbottle/blob/da17b5f24d493961f7c58de54967e953a60dc399/README.md). Its header says Apache 2.0 and its body points to the [NVIDIA evaluation terms](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-and-model-evaluation-license/). The [newer card](https://huggingface.co/nvidia/cbottle/blob/e60ce82b236b953d79d3ead7f43445a3bb8e37d3/README.md) removed that paragraph. Both list the same video archive digest in download metadata, 405556e6e5f5231b69ec47f5f2387c80e401fb6dc93da0e79eb2d2f84b2e73cb. Confirm the applicable terms before publishing weights or evaluation results. No release made.

Private recovery copy of the 223-step cBottle slot weights and settings on Unicorn at `/share/dean/sps252/balloongym-transfer/slotfull-924087`. Job 981462 compared both copies and verified SHA256SUMS. The saved slot.txt refers to the original scratch location. Repoint it when restoring.

## Local BLE pilot · 981575

Verified on CPU with 12 patches per source, 20 training steps and matching initialization and validation. Exclude both scores from transfer results. Actual forecast error per wind component was 1.05 m/s in BLE and 4.96 m/s in ERA5. Both controllers assumed 3.2 m/s. In a separate full-flight drift check, 6/12 BLE and 10/12 ERA5 flights exited the box. Before interpreting a source comparison, match the forecast perturbations across sources and report early exits and flight time alongside scores. See [pilot notes](../v2/LOCAL.md). The 324 noise-free BLE records are separate from the 12 native forecast records.

## Fleet tasks pilot · Dec 14

Snapshot `fleet1` (tests 9/9 there). Shared venv `/share/dean/sps252/balloongym-transfer/venv`. Shared `gpu` partition on cdses-compute-01 (RTX 6000 Ada, not preemptible there). Limited ERA5, seed 1, 2,000 iterations, 2021 validation only. 2022 was not read. Timing 987213 (area) and 987214 (targets): 0.62–0.64 s per iteration. Pilots 987291 (area, 19 min) and 987292 (targets, 21 min): about 0.3 GPU-hours per full run. Validation on 128 launches, learned best / drift / steer: coverage 0.106 / 0.068 / 0.110, flat after about 500 iterations. Visit fraction 0.065 / 0.051 / 0.102, peaking at 750 and declining as the policy spread collapses. One seed on one source is a sanity check, not a result. Targets stays below steer, so decide on 2021 validation whether to change its entropy bonus or shaping before the 50-run queue (v2/FLEET_TRANSFER.md). The queue is prepared but not submitted.

## Fleet targets diagnosis · Dec 14

Snapshot `fleet2`: fleet1 plus opt-in `--features drift`, `--action target`, `--entropy-coef` and `--hidden`, with fleet1's defaults. Tests 12/12 (job 988440). Limited ERA5, 2021 validation only (128 launches). 2022 was not read. Behaviour cloning of steer into the policy network (CPU jobs 987787, 987788, 988447, 988450, 988451): steer flown in the trainer's environment scores 0.104. The clones score 0.063 (64 units), 0.067 (256 units), and 0.065 and 0.069 with forecast-drift features. The area clone scores 0.100 to 0.102 vs steer 0.110. PPO pilots, 2,000 iterations, best-checkpoint visit fraction: baseline seed 2 0.065 (988534), drift features 0.064 (988531), drift features + target action 0.066 (988532), entropy 0.01 0.068 (988533). Steer scores 0.102 and drift 0.051. About 2.0 GPU-hours on shared `gpu` Ada nodes; two runs were preempted and restarted. Conclusion: the observation and the reactive network, not PPO's exploration, cap targets near 0.065. No setting changed. Figure `paper/missions/fleet2_validation.pdf`. Details in v2/FLEET_TRANSFER.md.

## Calibrated level noise for tuned cBottle · Dec 14 (sampling only, no retraining)

The AR(1) ρ = 0.9 band noise is replaced by a 36 × 36 (level × u/v) correlation. It is calibrated so that the output's departure-from-zonal-mean vertical correlation matches ERA5 July 2007–2019. No 2022 data is involved, and 2021 is used only as the yardstick. ρ = 0.9 stays the default, and the new noise is an option (`--level-corr`). Details and figure: stratodiff `calibrated-noise/README.md`.

- **Jobs.** Target 987421 (CPU, dean-compute-02). Reference extraction 987463 (CPU). Rounds 987449, 987731 and 988142, one 66-h block each. ρ = 0.9 control 987732. Full window 988443. Total ≈ 2.2 GPU-h on the shared `gpu` partition, including preempted attempts. Nothing ran on the dean GPUs.
- **Output.** The July 2019 window is at `cbottle/calibrated/tuned/2019-07-16.npz` (standard export format). The matrix is at `cbottle/calibrated/run/level_corr.npy`.
- **Result (measured, one seed, launch band).**
  - Opposing-wind columns: 31.0% → 53.4% (ERA5 2021: 68.3%).
  - v lag correlation at 1/3/5 levels: .92/.77/.66 → .89/.32/−.08, which matches the target.
  - u at 5 levels: .86 → .49 (target .30). u drifts back toward deep correlation in later chained blocks, and opposing columns fall from 64% to 47% by block.
  - Unchanged: easterly mean (−15.0 m/s at the top), per-height zonal-mean offsets, and 2× small-scale power.
  - cBottle's own 50/200 hPa export is byte-identical.
- **Not yet used** in any training or score.

## Fast loop for training weather · Dec 14 (2021 validation only, no 2022)

Snapshot `fast1` = `v1` code (byte-identical balloongym and transfer_train.py, SHA256SUMS) + `scripts/fast_*`. Setup C for 6M transitions (46,875 steps, validation every 2,000 steps), otherwise as the full runs. Shared `gpu` partition, preemptible with requeue (one requeue, d seed 2, recovered). Hours = mean of the five evaluations from 5.1M to 6.0M × 48. 39 jobs, 13.3 GPU-h. For a short while, 8 jobs ran at once instead of 6. Code, variants and table: [fastloop](generator/fastloop/README.md). Results below were measured on 2021 validation launches, as the mean (seeds).

- Calibration: limited 13.43 (13.68, 13.51, 13.00, 13.54), job 987320. GP 10.46 (10.17, 10.50, 10.35, 10.83), job 987321. These match the full-run curves near 6M. The runs are not a bit-exact prefix, because GPU types differ. Pooled seed SD is 0.37 h (5 arms × 4 seeds). A gap of about 0.8 h is detectable with 2 seeds each, and about 0.55 h with 4 each.
- Jan/Apr/Jul 2019: a tuned 12.15 (4 seeds; 988445, 989168). b re-coloured 13.42 (4 seeds; 988449, 989169). c1 tuned mean + ERA5 waves 12.97 (988452). c2 ERA5 mean + tuned waves 12.67 (988453). d ERA5 with tuned correlation 13.18 (4 seeds; 988454, 989170). e ERA5 slowed to tuned 24-h change 13.92 (988455). bv variance-only re-colour 12.13 (988855). bc correlation-only re-colour 12.88 (988857). Variants built by CPU jobs 987334, 988364 and 988832.
- July only, variant f (calibrated level noise, 2019-07-16): f 11.23 (11.03, 11.42) vs tuned July 10.35 (10.30, 10.41) vs ERA5 July 2019 13.87 (13.70, 14.05). Jobs 989630, 989631 and 989635, with stats in 989643.
- Opposing-wind share alone does not predict hours. d has 47% and scores 13.2 h. f raises the share from 31% to 53% but gains only 0.9 h. Restoring both the wave amplitude and the correlation (b) recovers the full gap. Either one alone recovers at most half of it.

## Training windows diagnosis · Dec 14–15 (2021 validation only, no 2022)

Why more training windows scored worse at a fixed 40M budget. Notes, scripts and figure: [windows](sources/windows/README.md). Snapshot `fast2` = `fast1` plus lazy per-window launch drawing (same launches) and two submission settings, `FAST_MISSIONS` (default 2,184) and `FAST_STEPS` (default 46,875). `SHA256SUMS` differ from fast1 only in `balloongym/train.py`, `scripts/fast_run.sh` and `scripts/fast_loop.sh`. Shared `gpu` partition, at most 6 tasks at once.

- Jobs (submitted 22:38 ET Dec 14): 990486 `lim_l7` (3 ERA5 2019 windows, 21 launches = 7 per window, seeds 1–2, 6M). 990488 `gp312_l128` (gp_fitted 312 windows, 39,936 launches = 128 per window, seeds 1–4, 6M). 990490 `e144_l128_20M` (ERA5 2014–2019 144 windows, 18,432 launches = 128 per window, seeds 1–2, 20M). Results not read yet: Unicorn SSH was unreachable from 22:45 ET on.
- Offline, measured from v1/v1b curves: at 3M every arm with 24 or more windows has flown each window at most once and holds the last 16 in replay. GP 24 scores 12.6 h (5 seeds, 12.3–13.3) and GP 312 10.4 h (5 seeds, 9.3–11.1). The schedule is identical, so the 2 h gap comes from launches per window (91 vs 7), not from forgetting. Forgetting test (`recency.py`): the per-month validation correlation with the replay's months is 0.03–0.10 for 144/312 windows and about 0 for 24/72 windows. That effect is weak.
- **Follow-up, Dec 14–15 (in progress, blocked).**
  - Month targets: CPU job 989647 completed. Each month's ERA5 2007–2019 target is in `cbottle/calibrated/targets/`.
    - January's target differs from July's by 0.106 mean abs. That is more than ERA5's year-to-year spread of 0.03–0.075.
    - The all-month matrix is within 0.02–0.06 of every month's target.
  - ERA5 mean u at 19.4–20.2 km, year-to-year range for 2007–2019: Jan −14.6 to +7.0, Apr −13.3 to +9.6, Jul −22.0 to +7.6 m/s.
  - Round 4 is job 989642, a full 240-h window calibrated against full-window statistics with step η = 2. It was submitted at about 21:40 ET. Its outcome is unread because Unicorn has been unreachable from the laptop since about 23:00 ET.
  - Nothing has been exported to `calibrated/tuned/` yet. The July file there is still the block-0-calibrated window.

## Equal launches per arm · v2 (Dec 15, train and validate only, no 2022)

Rule: every arm gets `--train-missions 41728` (at least 128 launches per window at 312 windows). Otherwise everything is v1's: QR-DQN setup C, 128 balloons, 40M transitions, seeds 1–5, 2021 validation, persistence forecast, σ = 3.2 m/s. Nine arms: limited (3 windows), era5_1y (24), era5_3y (72), era5_6y (144), archive (312), gp_fitted_24, gp_fitted_312, cBottle original (3) and cBottle tuned (3, the pre-calibration files). The old GP arm and the matched BLE comparison are not included. v1 and v1b are now a pilot.

- **Snapshot** `~/balloongym-transfer/v2`, frozen with `SHA256SUMS` (sha256 `dc5de19e…`, 69 entries covering code, scripts, set lists and launch-table indexes). The code is v1b's plus two changes. (1) fast2's lazy launch drawing, byte-identical to fast2. (2) An optional launch table: `transfer_train.py --launch-table DIR` loads each window's launches instead of drawing them. It checks the record SHA-256, the seed list and the file hash, and records the table in the run manifest. `train.py` gained a `launch_table=None` argument, and without it the trainer draws as before. The previous hash is kept as `v2-tools/SHA256SUMS.pre-table`.
- **Why the table.** In-run drawing took about 0.09–0.13 s per launch on GPU. Measured: 20 min per 13,909-launch window in smoke 997421. That is about 1 h per run, so 45 runs would have been about 105 GPU-h against a 75 GPU-h cap. The main thread approved drawing each arm's table once on CPU with `scripts/v2_draw.sh` (CPU jobs 405–413, 35–60 min each). Training launches do not depend on the training seed. This was verified in v1: identical `launch_seeds`, windows and start hours across seeds 1–5 for limited and archive. So all five seeds load one table per arm, as in v1.
- **Equivalence (measured, job 416 / 4157, RTX 6000 Ada).** 300 limited launches (100 per window) were drawn on GPU as in training and compared with the CPU table. Shapes and dtypes are identical. Four of the six fields are bit-identical. Start latitude and station latitude differ by at most 9.5e-7° (1 float32 ulp, about 0.1 m). The loader rebuilds the same pytree. One field is weak-typed float32 on GPU and plain float32 when loaded, which leaves the arithmetic unchanged. Smoke runs with tables (4157): limited and gp_fitted_312 took 0.3 min to the first step and ran at v1b speed.
- **Storage.** The cluster home is near its 100 GB quota. Tables and runs live on `/share/dean/sps252/balloongym-transfer/v2/{tables,runs}`, symlinked as `v2/tables` and `runs/v2`. A run is about 3–5 MB. The archive windows are in `/share/dean/sps252/balloongym-transfer/v2/era5_pool`, picked by v1's rule from v1's pool. 2014–2019 are hard-linked from v1b's copy and 2007–2013 were copied. Job 997431 SHA-256-verified all 312 against compute-02's pool.
- **Smoke tests.** 997420 (gp_fitted_312, Ada) used 8.7 GB of GPU memory after 5 windows. Drawn launches are scalars, so memory stops growing at the 12-record cache. 997421 is the slow-draw measurement above. CPU job 309 timed the CPU draw at 0.059 s per launch.
- **Training:** array 4899, tasks 1–45, seed-major (task k is arm (k−1) mod 9 in the order above, seed ⌈k/9⌉). Partitions gpu, default_partition and dean, 48 GB cards (A6000, RTX 6000 Ada, H100), at most 10 at once, requeue on preemption. A requeued attempt starts afresh in its own folder, and only folders with `trained.json` count. Task ids per arm are in `v2/queue.tsv`.
- **Adding an arm:** `cd ~/balloongym-transfer/v2 && scripts/v2_add_arm.sh NAME RECORD.npz ...`. It freezes `sets/NAME.txt`, draws the table on CPU and submits seeds 1–5 once the draw succeeds. Example: `scripts/v2_add_arm.sh cbottle_calibrated ~/balloongym-transfer/cbottle/calibrated/tuned/2019-{01,04,07}-16.npz`.
- **Tenth arm, cbottle_calibrated** (added 07:51 ET on the main thread's instruction). The three windows are tuned cBottle with calibrated level noise. January and April are `/share/dean/sps252/balloongym-transfer/calibrated-months/m0{1,4}_r2/tuned/2019-0{1,4}-16.npz`. July is `~/balloongym-transfer/cbottle/calibrated/tuned/2019-07-16.npz`. SHA-256: Jan `2a982a0c…`, Apr `66d0113b…`, Jul `6f02adfe…` (frozen in `sets/cbottle_calibrated.txt` and `.sha256`). These are the same files, by hash, as the fast-loop round-2 `cal` candidate (fast3 runs cal-s1..s4). That candidate was selected on 2021 validation in [round 2](generator/fastloop/round2/table.md), never on 2022. Same rule as every arm. CPU table draw 13393, training array 13394 (tasks 1–5 = seeds 1–5). It counts inside the same GPU cap.
- **Completed Dec 15 at about 14:00 ET.** All 50 runs finished: 10 arms × 5 seeds, exactly one `trained.json` per arm and seed, each at 40,000,000 transitions with 41,728 launches. 32 ran on RTX 6000 Ada, 15 on A6000 and 3 on H100. Runs are in `runs/v2/full-ARM-sSEED-JOB[-rN]`. 16 preempted partial folders (no `trained.json`) were left in place. No real failure occurred. 18 preemptions requeued automatically.
- **GPU-hours (measured, sacct, all attempts): 64.4.** Completed training 58.1, preempted attempts 5.4, smoke and equivalence jobs 0.9. Cap 75. CPU table draws are not counted.
- **Results:** [v2_validation](sources/v2_validation.md), with its figure and the extracted curves (`v2_validation.json`). The table covers 2021 validation only. Nothing in v2 read or scored 2022. Scoring is left to the main thread (`scripts/transfer_score.sh` is in the snapshot but unchanged from v1 and expects v1's runs layout and venv).

## Fleet baselines · fleet3 (pre-registered 08:00 ET Dec 15, before any fleet3 score)

The paper's baseline table for the two fleet tasks. It replaces the 50-run weather-source comparison, whose prepared queue is not submitted. Snapshot `~/balloongym-transfer/fleet3` is fleet2's code unchanged (fleet1 defaults), plus `scripts/fleet3_seeds.sh` (five seeds on one GPU), `fleet3_valid.sh` and `fleet3_collect.py`. SHA256SUMS hash `8975eeac…` at submission. Runs and scores are in `/share/dean/sps252/balloongym-transfer/fleet3/{runs,scores}` (symlinked as `runs/fleet3` and `scores/fleet3`) because home is near its quota.

- **Controllers.** (a) drift, no control. (b) steer, mission_pilot's hourly 12 h forecast search on the uncorrected persistence forecast. (c) learned, fleet PPO trained on the ERA5 archive (312 windows, 2007–2019), seeds 1–5.
- **Task parameters (assumed, pilot defaults).** 4 balloons, 500 km disk, 48 h, 100 km footprint and 25 km cells (area), and 8 sites each open 6 h in every 12 h, seen within 50 km (targets).
- **Training (fixed now, 2021 validation only).** fleet1 learner defaults, 2,000 PPO iterations of 64 fleet episodes, validation every 50 iterations on the 128 ERA5 2021 launches. The fleet trainer splits `--train-missions` across windows (`transfer_seeds`), so the default 2,184 would give 7 launches per window. This run uses 39,936 = 128 per window (paper/sources/windows). The archive windows are `/share/dean/sps252/balloongym-transfer/v2/era5_pool`, linked from `fleet3/pool`. All 312 match the SHA-256s in v1's archive manifest (`runs/v1/full-archive-s1-981390`).
- **Smoke (measured).** Job 11547: 5 seeds at once on one RTX 6000 Ada, 50 iterations, about 2.2 s per iteration per seed, peak 43.5 of 49.1 GB GPU memory, 8.8 GB host RSS, 5 min.
- **Checkpoint rule, fixed before scoring.** Each seed is scored on 2022 with `params_best.npz`, the checkpoint with the best 2021 validation headline (coverage or visit fraction). This is fleet1's rule. 2022 is scored once per policy, with `transfer_fleet_score.sh` on the 384 test launches. Drift and steer are scored once per task in the same way. Nothing is rerun after 2022 is read.
- **Known in advance (2021, fleet2).** On targets the learned policy sits near 0.065 against steer's 0.102, because a reactive policy cannot reproduce steer's forecast search. It is reported as is.
- **Jobs.** Training 12127 (area) and 12128 (targets), `gpu,default_partition`, `--requeue`. 2021 validation 12129 and 12130 (CPU). 2022 scoring (CPU, submitted once after all training and validation finished, `params_best`): area baselines 17983, area learned 17984, targets baselines 17985, targets learned 17986.
- **Result (measured, 4 seeds, late hours, 2021 validation; seeds in round2/table.md).** cal 13.32 (SD 0.31), cal_size 12.92 (0.38), cal_b 13.05 (0.32), cal_early 13.05 (0.18), limited_early 13.31 (0.36). Round-1 references: limited 13.43, b 13.42, a 12.15.
  - cal gains 1.17 h over a, ties b (−0.10) and ties limited (−0.11).
  - Adding size or recolouring does not help: −0.40 and −0.27 h vs cal. Both raise the 24-h change above ERA5 (8.4/9.3 vs 7.4 m/s in the first third).
  - Drift diagnostic: the cal_early − limited_early gap (−0.26) is no smaller than cal − limited (−0.11). The drift is not measurably costing hours.
  - No candidate led by more than 0.55 h, so there were no follow-ups. Nothing beats b. Recommended 5-seed arm: cal (same score, fixes the generator rather than post-processing it).
- 20 GPU runs: 4019, 4072–4074 (cal), 4080, 4087–4089 (cal_size), 4084, 4090–4092 (cal_b), 4085, 4093–4095 (cal_early), 4086, 4096–4098 (limited_early).
  - None were preempted or failed. GPUs: A5000, V100, Blackwell, A40, 3090, L4, 2080 Ti.
  - Training-loop time was 5.4 GPU-h (sum of curve minutes). The total is about 6 GPU-h with startup (assumed). CPU build job: 3970.
- **Results (measured, added after scoring; nothing rerun).** Training: 12127 took 1 h 11 min and 12128 took 1 h 09 min on portal-compute-02. Both were RTX 6000 Ada jobs with 5 seeds each and no preemption. 2021 validation took 2 min per task. 2022 scoring took 1 to 4 min per job. Every reward gap was at most 5e-6, and steer had no failed flights. GPU use was 2.4 GPU-hours in all: training 2.32, smoke 11547 0.08, failed launch 11416 (non-executable run script, 3 s). The 2021 validation uses 128 launches and 2022 uses 384. Drift and steer are means, the learned policy is the mean ± SD over 5 seeds.
  - Area coverage, 2021: drift 0.068, steer 0.110, learned 0.105 ± 0.006.
  - Area coverage, 2022: drift 0.069, steer 0.115, learned 0.093 ± 0.005. Learned minus steer, paired by launch: −0.021.
  - Targeted observation, 2021: drift 0.051, steer 0.102, learned 0.063 ± 0.004.
  - Targeted observation, 2022: drift 0.048, steer 0.109, learned 0.057 ± 0.002. Learned minus steer, paired by launch: −0.052.
  - Area's near-parity with steer on 2021 (paired −0.005) does not hold on 2022.
  - Table, figures and per-seed values: [fleet_baselines](missions/fleet_baselines.md). Snapshot SHA256SUMS hash at the end: `322f26bb…` (adds `fleet3_valid.sh` and `fleet3_collect.py`; training code unchanged from fleet2).
- **Incidents.** dean-compute-02, which holds the archive pool on local scratch, stayed reserved for another job for hours. A copy of the pool into home hit the home quota after 404 MB. The partial copy was deleted at once and home was writable again. Training then used the shared `/share/.../v2/era5_pool` after a SHA-256 check (above).

## cbottle_calibrated_24 · Dec 15 (train and 2021 validation only, no 2022)

Calibrated cBottle on era5_1y's 24 start dates (first and last ten-day segment per month of 2019: 01-08/28, 02-07/27, 03-09/29, 04-08/28, 05-08/28, 06-07/27, 07-07/27, 08-06/26, 09-05/25, 10-05/25, 11-04/24, 12-04/14, from `v2/sets/era5_1y.txt`). Details, table and figure: stratodiff `calibrated-noise/README.md`, `out/windows24_table.md`, `windows24_opposing.png`.

- **Result (measured, 2021 validation, hours within 50 km of 48, last quarter, 5 seeds): 13.50 ± 0.28 (13.74, 13.63, 13.64, 13.46, 13.03).** For comparison: era5_1y on the same dates 14.40 ± 0.08, gp_fitted_24 12.96 ± 0.25, cbottle_calibrated (3 windows) 13.30 ± 0.29. [v2_validation](sources/v2_validation.md) regenerated, its 50 earlier rows unchanged.
- **No existing window was reusable.** The three earlier files start on the 16th, and no era5_1y date does. All 24 were generated. Jan/Apr/Jul reuse their matrices unchanged (`level_corr_m0{1,4,7}`: f4f2099a, 16f2afb2, 8aea874c).
- **Nine new month matrices, same method as Jan/Apr.** R_m,1 = nearest PD(R3 + C_m − C_Jul), one block-0 round on 2019-MM-16, then R_m,2 = nearest PD(R_m,1 + C_m − C_out). The code reproduces the saved Jan/Apr matrices to 2e-15. Targets are ERA5 2007–2019 only (CPU job 22023, dean-compute-02 local pool, 474 windows, no 2020–2022 files present). sha256 prefixes: 02 40d6349e, 03 e50420c7, 05 83458ca9, 06 492722f5, 08 b7394ecf, 09 c2aaee8e, 10 6692dd99, 11 e74e3e37, 12 5013dbe3.
- **Gate (CPU job 29880; rule fixed before reading any window: finite, |wind| ≤ 150 m/s, 24-h change 0.5–2× ERA5 2021): 24 of 24 pass, none regenerated.** Measured means over the 24 windows, first → last third, against ERA5 2021 of the same months: opposing share 61% → 44% (71%/74%), u lag 5 0.47 → 0.67 (0.38/0.35), v lag 5 −0.01/0.04 (0.01/0.00), 24-h change 6.64 → 5.88 m/s (7.45/7.48). Every window shows the known late-window fade. Nothing was tuned on these numbers.
- **Files.** `/share/dean/sps252/balloongym-transfer/calibrated-months/w24/2019-MM-DD/tuned/2019-MM-DD.npz` (symlinks in `w24/all`, home link `cbottle/calibrated/w24`). Format identical to `tuned/2019-07-16.npz`. Frozen with hashes in `v2/sets/cbottle_calibrated_24.{txt,sha256}`, copy in stratodiff `calibrated-noise/out/windows24.sha256`.
- **Jobs.** Month rounds 22336, 22337, 22339, 22341–22344, 22346, 22446. Windows (ids in `w24/jobs.txt`) 22478, 22482, 22484, 22499, 22502, 22504, 23979, 23983, 24086, 24201, 24222, 24226, 24235, 24238, 24252, 24254, 24415, 24417, 24496, 24499, 24515, 24519, 24785, 24786: all RTX 6000 Ada on gpu/default_partition, in parallel. Table draw 29983 (CPU), training array 29987 (tasks 1–5 = seeds 1–5; runs `full-cbottle_calibrated_24-s{1-30472,2-30474,3-30479,4-30481,5-29987}`), each at 40,000,000 transitions.
- **GPU-hours (measured, sacct, all attempts): 36.7 of the raised 40 cap.** Rounds 2.8, windows 27.7 (11 preemptions, each resumed from cached blocks), training 6.2 (3 on Ada, 2 on A6000, no preemption). The cost check before the spend estimated 34.6 plus about 9% preemption.

## How the 2022 station-keeping scores will be read · written Dec 15 ~15:00 ET, before any v2 arm is scored on 2022

Fixed by the main thread with the author's agreement, before opening 2022 for the v2 arms (limited, era5_1y/3y/6y, archive, gp_fitted_24/312, cBottle original, tuned, calibrated, calibrated_24). All arms are scored once, together, with the final checkpoint rule of v1. Nothing is retrained afterwards.

- ERA5 arms are the reference ceiling: the test weather is ERA5, so no generator is expected to beat them. They are reported as "real historical weather", not as a competitor the generator must beat.
- Generator claim to be tested: calibrated cBottle scores above every other generated source (gp_fitted_24, gp_fitted_312, cBottle original, cBottle tuned), mean over 5 seeds, with the per-seed values and SD shown. If the gap to gp_fitted is inside the seed spread, the text says "comparable to", not "beats".
- Amount-of-data question: if more ERA5 years or more generated windows raise 2022 hours by more than the seed spread where they did not on 2021, that is reported as a regime-coverage effect and broken down by QBO phase (Jan–Aug vs Sep–Dec 2022). If not, the paper says that amount of training weather did not matter beyond three windows under this protocol.
- 2021 validation and 2022 test numbers are both shown for every arm.

## Training weather on fleet area coverage · fleet4 (pre-registered Dec 15, before any fleet4 job was submitted; 2021 validation only, never 2022)

Question: does the source of training weather change how well the learned fleet controller does on area coverage? So
far sources were compared only on single-balloon station keeping. Fixed now; no arms, tasks or settings will be added.

- **Snapshot** `~/balloongym-transfer/fleet4` = fleet3's code byte-for-byte (balloongym, `transfer_fleet_train.py`,
  `transfer_fleet_valid.py`, `mission_pilot.py`), plus `scripts/fleet4_seeds.sh`, `fleet4_valid.sh`, `fleet4_collect.py`
  and `sets/` (copies of v2's frozen file lists). SHA256SUMS hash `1cb57f78…` at submission. Runs, scores and logs are
  on `/share/dean/sps252/balloongym-transfer/fleet4/` (symlinked as `runs/fleet4`, `scores/fleet4`, `fleet4/logs`).
- **Task.** Fleet area coverage only, pilot-default parameters as in fleet3 (4 balloons, 500 km disk, 48 h, 100 km
  footprint, 25 km cells; assumed, not tuned).
- **Arms (4 sources × seeds 1–5).** (1) ERA5 limited: Jan/Apr/Jul 2019 (`sets/limited.txt`). (2) Calibrated cBottle:
  3 windows (`sets/cbottle_calibrated.txt`). (3) cBottle original: 3 windows (`sets/original.txt`). (4) Fitted random
  wind: 24 draws (`sets/gp_fitted_24.txt`). Sets with a `.sha256` file are checked in the job; every run's manifest
  records each training file's SHA-256.
- **Training, as fleet3.** fleet1 learner defaults, 2,000 PPO iterations of 64 fleet episodes, validation every 50
  iterations on the 128 ERA5 2021 launches. `--train-missions 39936` for every arm, fleet3's total (equal launches per
  arm, as in v2): 13,312 launches per window at 3 windows, 1,664 at 24, so at least 128 per window. Five seeds per GPU
  job, one job per source (array task 1–4 in the order above), `gpu,default_partition`, RTX 6000 Ada, `--requeue`.
- **Score.** 2021 validation coverage of `params_best` (fleet3's checkpoint rule: best 2021 headline of the 40
  evaluations), re-scored in float64 by `transfer_fleet_valid.py`. Reported per seed, mean and SD per source. Also
  shown, not used for the verdict: last checkpoint, and the mean of the last 10 evaluations (best-of-40 is biased upward).
  Drift 0.068 and steer 0.110 on the same launches are the references (fleet_baselines.md); fleet3's ERA5 archive
  learned 0.105 ± 0.006 is shown as a reference, not an arm. 2022 is never read or scored here.
- **What counts as "training weather matters on this task"** (fixed before any result): the difference between two
  sources' 5-seed means is larger than twice the seed SD, with the seed SD pooled over the four sources (root mean of
  the four sample variances). If no pair passes, the result is "no visible effect at this seed count". fleet3's archive
  SD (0.006) suggests a threshold near 0.012 coverage (assumed). Separately reported: whether the ordering of the four
  means matches station keeping's 2021 order (ERA5 limited 13.98 h > calibrated cBottle 13.30 > fitted random wind 12.96
  > cBottle original 8.11; v2_validation.md).
- **Known in advance.** The learned fleet policy is weak (below steer on 2022, near steer on 2021), and area coverage
  needs less wind precision than station keeping or targets (fleet2). Both may hide a source effect.
- **Budget.** 8 GPU-hours. Expected about 1.2 GPU-h per source (fleet3), about 5 in all.
- **Jobs.** Training array 30387 (tasks 1–4 = limited, cbottle_calibrated, original, gp_fitted_24), submitted 14:48 ET. Task 30387_4 (gp_fitted_24) was cancelled after 20 min with no result read beyond its training log. The arm reloads
  a window and redraws 1,664 launches most iterations, about 7 s per iteration, so it would hit the 4 h limit at about
  iteration 1,700. Draw cost measured by CPU job 30574: 128 launches 0.8 s, 512 launches 3.3 s, 1,664 launches 15.1 s. Resubmitted unchanged
  (same settings, same 39,936 launches) as 30720 (array index 4) with a 6.5 h limit; its unfinished 30387 folders hold no trained.json and are not scored.

## Fidelity: what predicts control loss · rebuilt from the record, reframed as exploratory (Dec 15; no flights, no GPU, no 2022)

Goal: make the July fidelity analysis (rank correlation of control lost with wind error and with level-difference error) reproducible end to end, and describe it as exploratory. Details in [fidelity/README.md](fidelity/README.md).

- **Missing record found (measured).** `era5_tropics_jul2021_l18_1h.npz` is at `unicorn:/home/sps252/balloon-records/` (358,123,875 bytes, built 17 Nov by `build_tropics.sh`). SHA-256 `3fdd5acd…20a32` (full hash in the README). Copied to `records/` (git-ignored), nothing written to the cluster.
- **Rebuilt (measured).** `python paper/fidelity/registered_test.py --record PATH` recomputes both error measures for 41 conditions × 32 launches with `balloon_sim`. Largest difference from the stored flight-row values: 1.9e-6 m/s. The 21 committed rows of `registered_test.csv` and the first 10 rows of `registered_correlations.csv` regenerate with difference 0 (four decimals). Scores are read from stored rows, nothing reflown.
- **Conditions (counted from the commits).** 21 chosen before results (16 named 5 Nov, 5 added 17 Nov before results) and 20 error models added after. Of the 109 appendix conditions: 13 named 5 Nov, 3 added before results, 93 after (checked against `conditions.csv`).
- **Result (measured, 32 launches, one date; ties-averaged ranks, 95% over launches).** Wind error / level-difference error: before-results 21: +0.92 [+0.87, +0.96] / +0.40 [+0.27, +0.47]; after-results 20: +0.97 [+0.92, +0.98] / +0.79 [+0.68, +0.87]; all 41: +0.94 [+0.90, +0.96] / +0.51 [+0.44, +0.56]. No interval over dates or over the choice of conditions.
- **Changed:** `conditions.csv` status `registered` is now `named 5 Nov`; `registered_test.csv` gains 20 error-model rows and a `chosen` column; new `recompute_check.csv`; figure redrawn (21 solid, 20 open).
- **Amendment, 15:45 ET (before any validation.json existed or any source was compared).** gp_fitted_24 now trains on
  3,072 launches, 128 per window. That is fleet3's per-window count and the brief's minimum. Before this it used 39,936.
  Reasons: (1) cdses-compute-01, the only GPU node that does not preempt us, is out of memory. 30720 was estimated to
  start Dec 16 12:47 and was cancelled. (2) Lab nodes preempted the other tasks 4 times in 40 min. (3) At 39,936 the arm
  needs about 4.8 GPU-h on one node. With about 2.2 GPU-h already used, that exceeds the 8 GPU-h cap. The 3-window arms
  keep 39,936 (13,312 per window). This adds a confound: gp_fitted_24 has fewer launches per window (128 vs 13,312) and
  fewer in total. Weak evidence that this does not matter here (measured, fleet3): ERA5 archive at 128 per window scored 0.105 on
  2021, and fleet1's one-seed limited pilot at 728 per window scored 0.106. `fleet4_seeds.sh` gained `BG_MISSIONS`
  (default 39,936). SHA256SUMS hash after the change is `a51804cb…`; the old file is kept as `SHA256SUMS.pre-amend`.
  Job 32583 (array index 4) excludes portal-compute-03/04 and elor-compute-02. 30387_1/2 were updated to exclude them too.

## v2 station keeping on 2022 · scoring (written 16:25 ET Dec 15, before any v2 policy was scored on 2022)

Opens 2022 for the eleven v2 arms under the reading rule above, with the author's approval. Each policy is scored once.

- **Checkpoint rule (v1's, unchanged).** Each seed is scored with `params_best.npz`, the checkpoint with the best 2021 validation TWR50 on the 128 validation launches, as written by `transfer_train.py` and read by v1's `transfer_score.sh`. ("Final checkpoint rule of v1" above is read as v1's settled rule, which is `params_best`, not `params_last`.) The scorer asserts that `trained.json` has 40,000,000 transitions and the arm and seed it claims.
- **Test set.** `records/era5_test_coarse/manifest.json` (sha256 `59a86473…`): 12 windows of 2022 (240 h from the 16th of each month), 32 launches each, 384 in all. σ = 3.2 m/s, `--coast` also flies drift (never changes altitude) in every job, as in v1.
- **55 run folders** (`runs/v2`, one completed attempt with `trained.json` per arm and seed; preempted folders without `trained.json` and the four `smoke-*` runs are ignored):
  - limited: s1-4955, s2-5041-r1, s3-9873-r1, s4-11545, s5-15667
  - era5_1y: s1-4956, s2-5928, s3-11001, s4-11633, s5-15811
  - era5_3y: s1-4957, s2-6349, s3-11118, s4-11911, s5-15812
  - era5_6y: s1-4958-r1, s2-6685, s3-11166, s4-13156-r1, s5-16483
  - archive: s1-4959, s2-6933, s3-11167-r1, s4-13400, s5-17081
  - gp_fitted_24: s1-5037, s2-6934, s3-11190, s4-13488, s5-17148-r1
  - gp_fitted_312: s1-5038-r1, s2-9689, s3-11193, s4-13906, s5-17422
  - original: s1-5039-r1, s2-9869, s3-11201, s4-14928, s5-17881
  - tuned: s1-5040-r1, s2-9870-r2, s3-11487, s4-15548-r1, s5-4899
  - cbottle_calibrated: s1-17388-r1, s2-17389-r1, s3-17390-r2, s4-17391-r1, s5-13394-r1
  - cbottle_calibrated_24: s1-30472, s2-30474, s3-30479, s4-30481, s5-29987
- **Command.** `cd ~/balloongym-transfer/v2 && sbatch scripts/v2_score.sh ARM`, once per arm. `v2_score.sh` is v1's `transfer_score.sh` with only these changes: partition `dean,default_partition` without the dean-compute-02 node pin, `--requeue`, log in `logs/`, and the `/share` venv. Evaluation is unchanged (`transfer_eval.py` sha256 `c25d2a65…`, identical to v1's). Snapshot re-frozen: SHA256SUMS hash `953bfcb7…` (70 entries, adds `scripts/v2_score.sh` `634311db…`); the previous file is `v2-tools/SHA256SUMS.pre-score`. Rows go to `scores/v2/ARM.jsonl` → `/share/dean/sps252/balloongym-transfer/v2/scores`. CPU only (JAX on CPU); no GPU-hours.
- **Baselines.** Drift comes from `--coast`. The forecast-search planner is not scored: `transfer_eval.py` has no planner path, so flying it on these launches would need new choices (forecast given to the planner, planner settings, replanning interval). Not improvised; left to the main thread.
- **Disclosure.** While checking v1's scoring runtime, the first and last lines of v1's `score-981388.log` (v1 pilot, limited arm, 2022 monthly TWR50) were displayed. No other v1/v1b 2022 number was read. Nothing in this entry depends on them.
- **Jobs (submitted 16:21 ET, all COMPLETED first try, none requeued or rerun).** limited 34271, era5_1y 34272, era5_3y 34273, era5_6y 34275, archive 34276 (dean-compute-02); gp_fitted_24 34277, gp_fitted_312 34278, original 34279, tuned 34280, cbottle_calibrated 34281, cbottle_calibrated_24 34282 (scaglione-cpu, default_partition). 1:52–2:20 each, 2,304 rows each (5 policies + drift × 384). **GPU-hours: 0** (CPU only, about 1.2 CPU-hours at 3 CPUs per job). Drift rows are identical across all 11 files (checked). Row hashes in `scores/v2/SHA256SUMS`, job ids in `scores/v2/jobs.txt`.
- **Result (measured, 2022 test, hours within 50 km of 48, mean ± SD over 5 seeds):** limited 12.14 ± 0.23, era5_1y 12.26 ± 0.31, era5_3y 12.46 ± 0.21, era5_6y 12.50 ± 0.35, archive 12.36 ± 0.16; gp_fitted_24 11.30 ± 0.46, gp_fitted_312 11.21 ± 0.19, original 7.45 ± 0.60, tuned 10.50 ± 0.60, cbottle_calibrated 11.65 ± 0.31, cbottle_calibrated_24 11.76 ± 0.21; drift 2.72. Per seed, QBO split, months and the reading: [v2_test](sources/v2_test.md), figure `v2_test.png`, built by `v2_test.py` from `v2_test.json`.
- **Reading, per the rule above.** Calibrated cBottle is comparable to gp_fitted_24 (+0.35, inside GP 24's SD 0.46), not above every generated source; it is above gp_fitted_312, tuned and original. Amount of ERA5: on 2022, 3 y and 6 y exceed limited by more than the seed SD and 1 y and archive do not; the only gain new relative to 2021 is 6 y (by 0.02 h over its SD); the gains sit in Jan–Aug (easterly QBO) and vanish in Sep–Dec. More generated windows do not matter on either year. Group order unchanged 2021→2022 (Spearman 0.93). "More than the seed spread" was taken as more than the larger of the two arms' sample SDs; the rule did not fix one.
- **Not done.** Forecast-search planner baseline (needs design choices, see above). Drift on 2021 (the training validation panel is drawn inside `transfer_train.py`, not from a manifest `transfer_eval.py` reads). `v2_validation.py` now names cbottle_calibrated_24 "cBottle calibrated, 24 windows"; regenerated, other rows unchanged.
- **Results (measured, added after scoring; nothing rerun; 2021 validation, 128 launches, best checkpoint).** Area
  coverage, mean ± SD over 5 seeds: ERA5 limited 0.106 ± 0.001, cBottle original 0.090 ± 0.005, fitted random wind
  0.087 ± 0.010 (one seed 0.105, four 0.079–0.084), calibrated cBottle 0.083 ± 0.003. References: drift 0.068, steer
  0.110, ERA5 archive (fleet3) 0.105 ± 0.006. Pooled seed SD 0.0058, so the threshold is 0.0116. ERA5 limited beats
  each generated source by 0.017–0.023, which passes the threshold for all three pairs. The generated sources differ
  from one another by at most 0.007, which does not pass. The fleet order (ERA5 > original > random wind > calibrated) does not
  match station keeping (ERA5 > calibrated > random wind > original). Last-checkpoint and last-10 means give the same
  picture. Table, figure and per-seed values: [fleet_sources](missions/fleet_sources.md).
- **Runs.** `runs/fleet4/fleet-area-full-{limited,cbottle_calibrated}-s*-30387-r4`, `…-original-s*-30387`,
  `…-gp_fitted_24-s*-32583-r1`. Earlier attempts (30387 r0–r3, 30720, 32583 r0) have no trained.json and are not
  scored. Validation CPU jobs 35609 and 37646. Collect: `fleet4/scripts/fleet4_collect.py` →
  `/share/dean/sps252/balloongym-transfer/fleet4/scores/fleet_sources.json` (copied to paper/missions/).
- **GPU-hours (measured, sacct, all attempts): 6.2 of 8.** Completed training 4.9 (four jobs of 58–67 min).
  Preempted or cancelled attempts 1.3: 7 preemptions on portal-compute-02/04, elor-compute-02 and bhattacharjee-compute-02,
  plus the cancelled 30387_4 and 30720. CPU jobs (draw timing 30574, validation) are not counted.

## Matched forecast error: generated winds against BLE · matched2 (pre-registered Dec 16, before any matched1 or matched2 2022 score was read)

Question: under the matched design (`v2/MATCHED.md`), does a station-keeping controller trained on our generator's
winds do better on real 2022 weather than one trained on BLE's? Adds three arms to matched1's two. Fixed now; nothing
is tuned, and nothing is retrained or rescored after 2022 is read.

- **Arms (5 seeds each, 1–5).** Existing, unchanged: `ble_matched`, `era5_matched` (snapshot `matched1`, runs listed
  in its `runs/`). New: `cbottle_calibrated_matched` (v2 set `cbottle_calibrated`: tuned cBottle with calibrated level
  noise, 2019-01-16, 04-16, 07-16), `cbottle_original_matched` (v2 set `original`, same dates),
  `gp_fitted_matched` (first three files of v2 set `gp_fitted_24`, draws 0000–0002).
- **Patch rule.** 324 patches per arm, 108 per window, cut by `transfer_local.era5_patches` with patch seed 0 exactly
  as `era5_matched`: the same window index, first frame (start offset in the window) and patch centre for every patch
  index, so a new arm differs from `era5_matched` only in whose wind fills the patch. Window k of each new arm takes the
  place of ERA5 2019-01/04/07 (k = 0, 1, 2), the order `era5_truth` sorts them in. Checked before training: all three
  sets have ERA5's grid (41 frames at 6 h, the same 18 altitudes, 1° global over ±30°). The build re-cuts ERA5 with
  the same code and must reproduce matched1's ERA5 truth and error hash (`c5ff67d0…`) exactly.
- **Equal to matched1.** The stored forecast error `e` (error seed 0, σ 3.2 m/s, same draw per patch index), 21 × 21
  nodes over ±500 km, 18 levels, 6 h frames, 48 h, release at patch centre, box-edge truncation in training only,
  setup C QR-DQN, 312,500 vector steps (40M transitions), validation every 5,000 steps on the 128 ERA5 2021 launches,
  code byte-identical to the `matched1` snapshot (JAX 0.10.2). Differs only in where it runs: preemptible
  `gpu`/`default_partition` (and `dean` when idle), RTX 6000 Ada, a requeued attempt starts afresh in its own folder.
- **Checkpoint rule (as matched1).** `params_best.npz`: the checkpoint with the best 2021 validation TWR50 on the 128
  launches. Scored on 2022 with matched1's command (`transfer_eval.py`, `records/era5_test_coarse/manifest.json`,
  384 launches, σ 3.2, `--coast`), only the policy list changed.
- **Reading (fixed now).** Score: hours within 50 km of 48 (TWR50 × 48), 2022, mean of 5 seeds. An arm "beats" another
  only if the difference of 5-seed means exceeds the larger of the two arms' sample SDs; otherwise "comparable". The
  comparison of interest is `cbottle_calibrated_matched` vs `ble_matched`. `era5_matched` is the reference (the test
  weather is ERA5), not a competitor. 2021 validation is shown for every arm and does not enter the verdict. Build
  checks for all five sources are reported beside the scores (mean speed, level-to-level difference, 6 h change,
  coast box-exit fraction, training box exits), because exits differ between arms (MATCHED.md).
- **Order.** Build, smoke, train 15 runs, read 2021; then score the three new arms once and read all five arms' 2022
  scores together. matched1's `scores/matched.jsonl` is not opened before then.
- **Budget.** 22 GPU-hours (expected about 16: 15 runs at about 1.1 h). Snapshot `~/balloongym-transfer/matched2`;
  data, runs and scores under `/share/dean/sps252/balloongym-transfer/matched2/`, symlinked.

## v2 station keeping · forecast-search planner reference row (written 03:20 ET Dec 16, before any planner or ref2 number on 2022 was computed)

Adds the non-learned reference row to [v2_test](sources/v2_test.md). Each controller is scored once per split; nothing is tuned.

- **Controllers (package built-ins, defaults unchanged).** `bg.evaluate(bg.task("station_keeping"), wind, NAME, seeds)` flown by `fleet.fly`:
  (a) `mpc`: the reference MPC (Pasetsky et al.'s setup) planning on the 24-h-earlier persistence forecast corrected by the in-flight readings with the measured kernel (`KernelBelief`, kind "measured", sigma = `FORECAST_SIGMA_MS` 3.2, one reading in six = every 18 min, reading noise 0.5 m/s, defaults); (b) `mpc_truth`: the same planner on the true wind (upper reference); (c) `coast`: never changes altitude, flown through the same `fleet.fly` path, as the evaluation check.
- **Settings (all `make_task` defaults).** 3-min steps, 960 moves (48 h), 18 levels from the record, climb cap 1.1 km per 3 h, 50 km radius. Planner `PlannerConfig(horizon=240 moves = 12 h, cost summed, candidates 100, optimizer normalised, iterations 100, step 1.0, tolerance 1e-7, replan_every 24 = 72 min)`. Launches, stations and start times are `draw_mission` / `records.start_hours` of each seed, the same as the learned arms'.
- **Launches.** test2022: `records/era5_test_coarse` (the 384 launches of `transfer_eval.py`'s manifest). valid2021: `records/era5_val`, seeds 200,000-200,127 split over the 12 windows (`splits.VALID`, identical to `transfer_train.py`'s validation panel).
- **Code.** Frozen copy of the local `v2/balloongym` (identical to the working tree at `ed903fd` plus uncommitted edits, checked with `diff -rq`) in `~/balloongym-transfer/ref2`, with `scripts/score_planner.py` (sha256 `3b6480e3…`) and `scripts/run_cpu.sh` (`1eccd0b6…`); `ref2/SHA256SUMS` hash `551a9975…`. No package change.
- **Commands.** `cd ~/balloongym-transfer/ref2 && sbatch --array=0-11 scripts/run_cpu.sh SPLIT RECORDS CONTROLLER` for (test2022, coast) first, then (test2022, mpc), (test2022, mpc_truth), (valid2021, mpc), (valid2021, mpc_truth), (valid2021, coast). CPU only (`default_partition`, 4 CPUs, JAX on CPU). Rows: `/share/dean/sps252/balloongym-transfer/v2/scores/ref2/SPLIT-CONTROLLER-wNN.jsonl`.
- **Gate.** The 2022 `coast` rows must equal v2's drift rows (`scores/v2/limited.jsonl`, policy `coast`) launch by launch, 2.72 h to 3 decimals; otherwise stop, no planner number is reported.
- **Pilots (2021 only, window 2021-01).** GPU job 90815 (A6000): coast 2 launches 13 s; MPC did not finish 2 launches in 20 min, cancelled (~0.35 GPU-hours). CPU job 91609: MPC 1 launch 17 s. Hence CPU.
- **Reporting.** Hours of 48 = mean TWR50 x 48 over launches, 95 % bootstrap interval over launches (`bg.summary`, 2000 resamples, seed 0). One controller, so no seed spread.
- **Jobs (all CPU, `default_partition`).** coast 2022 91723 (array 0-11, first, alone); mpc 2022 91784, mpc_truth 2022 91785, valid2021 mpc / mpc_truth / coast 91786 / 91787 / 91788. 91784_0 (January 2022) was preempted after 76 s with no row written (empty `.tmp`, deleted) and rerun once as 92329 (11.7 min); nothing else rerun. **GPU-hours: 0.35** (pilot 90815 only). **CPU: about 18 CPU-hours** (4.5 job-hours x 4 CPUs; MPC 6-11 min per window of 32 launches). Row hashes `scores/ref2/SHA256SUMS` (`bc1319ae…`).
- **Gate (measured): passed.** ref2's 2022 coast equals v2's drift on all 384 launches (same ticks, same start hours): 2.716 h both, 2.72 in the table.
- **Result (measured, hours within 50 km of 48, mean over launches [95 % bootstrap interval over launches]).** 2022 (384): planner on forecast + readings 11.08 [10.04, 12.24]; planner on the true wind 18.93 [17.44, 20.53]. 2021 validation (128): 12.47 [10.59, 14.41] and 20.59 [18.03, 23.18]; coast on 2021 3.49 (not added to the table). Learned arm (mean of 5 seeds per launch) minus planner, 2022, paired by launch: every ERA5 arm ahead, +1.05 (limited) to +1.41 (6 y), all intervals above 0; GP fitted 24 +0.22 and 312 +0.13, calibrated cBottle +0.56, tuned -0.59, intervals spanning 0; calibrated 24 windows +0.68 [0.07, 1.30]; original -3.63 [-4.52, -2.78]. Rows, months and pairing in [v2_test](sources/v2_test.md) (`v2_test_reference.json` sha256 `7b0cc1a8…`, extracted by `v2_test.py reference`), lines in `v2_test.png`.
- **Caveats (defaults, not changed).** The MPC's belief conditions on every thinned reading of the flight, the policies' observation on the latest 48 (14.4 h). `KernelBelief.frame_hours` defaults to 1 h while these records are 6-hourly, so its correction window spans 15 frames (84 h) instead of 14 h; the Matérn time kernel (10.8 h) makes the extra frames' correction small (assumed, not measured). The 2021 learned headline is a training-curve last-quarter mean, the planner's 2021 value a single score on the same 128 launches.
- **Build (measured, smoke job 90846).** `scripts/matched2.py` (new; `transfer_matched.py`, `transfer_local.py` and the
  trainer byte-identical to matched1, SHA256SUMS hash `c70c89c3…`). Its cut reproduces `era5_patches` bit-for-bit on
  ERA5; error, BLE and ERA5 arrays are bit-identical to matched1's `matched.npz`. Data `matched2/records`
  (sha256 `679da3ef…`), all five sources' truths in one file.
- **Jobs.** Training array 90990 (tasks 1–15 = arm (t−1) mod 3, seed ⌈t/3⌉), RTX 6000 Ada on `gpu`/`default_partition`.
  All 15 completed at 40M transitions; 7 preemptions (mostly dean-compute-02), each restarted afresh (runs `-r1`/`-r2`;
  earlier folders have no trained.json). Scoring 103426 (CPU, 3.9 min, 6,144 rows, `scores/matched2.jsonl`
  sha256 `29c77ccf…`); drift rows equal to matched1's. **GPU-hours (sacct, all attempts): 16.5 of 22** (completed
  15.6, preempted 0.9). Log names used a literal `%r`, so a requeue overwrote its earlier attempt's log.
- **Result (measured, hours within 50 km of 48, mean ± SD over 5 seeds; 2021 best checkpoint / 2022 test).** BLE
  13.99 ± 0.15 / 11.46 ± 0.28; cBottle calibrated 13.66 ± 0.44 / 10.96 ± 0.17; cBottle original 9.04 ± 0.28 /
  7.43 ± 0.36; fitted random wind 13.58 ± 0.28 / 11.19 ± 0.20; ERA5 14.18 ± 0.26 / 11.29 ± 0.39; drift 2.72.
- **Reading, per the rule above.** BLE beats calibrated cBottle on 2022 (+0.51 h against a threshold of 0.28). BLE and
  calibrated cBottle are each comparable to ERA5. Calibrated cBottle is also below fitted random wind (−0.23, threshold
  0.20). Not wind realism alone: training box exits per episode end differ (BLE 0.17, random wind 0.26, ERA5 0.34,
  calibrated 0.48, original 0.62). Per seed and build checks: [matched](sources/matched.md), `matched.png`, built by
  `sources/matched.py` from `sources/matched.json`. Nothing retrained or rescored.

## Second learner: PPO on the station-keeping table · ppo1 (plan written 00:05 ET Dec 17, before any tuning run was scored)

Question: does the ranking of training-weather sources hold when the learner is PPO instead of QR-DQN setup C?
Knobs: learner (QR-DQN vs PPO) and training weather are **scientific**; PPO's hyperparameters are **nuisance**
(tuned once, on `limited`, 2021 only, then frozen); environment, observation, reward, 128 balloons, launch tables,
budget, validation, test, checkpoint rule and scorer are **fixed** (identical to v2).

- **Code.** New files only: `v2/scripts/transfer_train_ppo.py` (PPO with v2's schedule: windows, launch tables,
  41,728 launches, 2021 validation every 5,000 vector steps, `params_best.npz` = best 2021 TWR50; resumes after
  preemption from `state.pkl`, checked bit-identical on CPU), `v2/scripts/transfer_eval_ppo.py` (runs
  `transfer_eval.py` unchanged with its three policy hooks swapped), `v2/scripts/ppo1_run.sh`. The QR-DQN path is
  untouched. Snapshot `/share/dean/sps252/balloongym-transfer/ppo1` (`SHA256SUMS`), reusing `v2/sets` and
  `v2/tables` (by symlink).
- **PPO.** Categorical policy over up/stay/down; separate actor and critic, 2 tanh hidden layers of 256 (3 linear
  layers, as setup C); GAE bootstrapped at every rollout end (episodes end on time, no clock in the observation);
  rewards scaled by 1 − γ; Adam, global-norm clip 0.5, learning rate annealed linearly to 0 over the run's
  steps; greedy (arg max) action for validation and test. Defaults (c0): lr 3e-4, rollout 240 vector steps,
  4 epochs, 8 minibatches, γ 0.993 per 3-min step (QR-DQN's), λ 0.95, clip 0.2, entropy 0.01, value 0.5,
  repeat 1. `repeat` k holds each action for k env steps (a decision every 3k min, reward the discounted sum) and
  is flown the same way in validation and test. Reason: a GPU smoke of c0 (job 153085, 1.2M transitions, limited)
  stayed near the uniform policy (3.9 h, drift-like); per-step i.i.d. action noise does not move altitude, which is
  why BLE gives QR-DQN MarcoPolo exploration. The smoke's 2021 numbers are counted as a look at c0.
- **Tuning (2021 only).** Arm `limited`, seeds 101 and 102 (not the table's 1–5), 48,000 vector steps
  (6.14M transitions), validation every 2,400. Score = 2021 hours of 48 averaged over the evaluations in the last
  quarter (≥ 36,000 steps, 6 evaluations), then over the 2 seeds. At most 12 configurations in two rounds of up to 6;
  round 2 is chosen after reading round 1. Frozen = the highest score (ties within 0.1 h go to the earlier config).
  No 2022 file is opened.
- **Gate.** The frozen configuration's tuning score must be ≥ 11.0 h; otherwise stop after tuning and report.
  (QR-DQN reference on the same panel: 13.98 ± 0.15 last quarter at 40M; planner 12.47; drift 3.49.)
- **Full runs.** Frozen config, 312,500 vector steps (40M transitions), seeds 1–5, arms in order `limited`,
  `original`, `cbottle_calibrated_24`, `gp_fitted_24`, `era5_1y`; whole arms only, within 70 GPU-h and 40 CPU-core-h
  (sacct, all attempts). 2021 is reported as v2 does (last-quarter mean, 30M–40M) and as the best checkpoint's value.
- **2022.** Once, at the end, for arms with all 5 seeds: `transfer_eval_ppo.py` on
  `records/era5_test_coarse/manifest.json`, σ 3.2, `--coast`, each seed's `params_best.npz`. Check: coast rows equal
  v2's drift rows. **Reading rule (fixed now):** the source ranking holds under PPO if the ordering of arm means on
  2022 matches QR-DQN's for every pair whose QR-DQN gap exceeds the larger seed s.d.
- **Tuning result (measured, 2021 validation, limited, 6.14M transitions, hours of 48: last-quarter mean, seeds 101 / 102 → mean).**
  Round 1 (job 153486): c0 defaults 9.04 / 11.11 → 10.08; c1 repeat 10 12.84 / 12.76 → 12.80; c2 repeat 20 12.18 / 12.52 → 12.35;
  c3 repeat 10 + entropy 0.03 12.79 / 13.01 → 12.90; c4 repeat 10 + lr 1e-3 12.54 / 13.29 → 12.92; c5 repeat 10 + γ 0.998 11.15 / 12.55 → 11.85.
  Round 2 (job 154410; all repeat 10, lr 1e-3 unless stated): c6 entropy 0.03 13.37 / 13.64 → **13.51**; c7 c6 + rollout 480 13.41 / 13.46 → 13.44;
  c8 c6 with repeat 5 13.04 / 12.55 → 12.80; c9 c6 + λ 0.98 13.36 / 12.83 → 13.10; c10 c6 + 8 epochs 12.87 / 13.06 → 12.97; c11 entropy 0.05 13.58 / 12.85 → 13.22.
  Per run: `sources/ppo_tuning_runs.json`.
- **Frozen (written 01:20 ET Dec 17, before any full run): c6** = PPOConfig defaults with `repeat` 10 (a decision every
  30 min), `learning_rate` 1e-3, `entropy_coef` 0.03: 2 × 256 tanh, rollout 240 vector steps (24 decisions), 4 epochs, 8 minibatches,
  γ 0.993 per 3-min step, λ 0.95, clip 0.2, value 0.5, grad-norm 0.5, Adam eps 1e-5, linear lr anneal over the run, 128 balloons.
  c7 is within the 0.1 h tie margin and loses to the earlier config. Budget unchanged: 40M transitions.
- **Gate: passed** (13.51 ≥ 11.0 h at 6.14M).
- **Full runs (job 155299, tasks 1–25 = arms in plan order × seeds 1–5).** All 25 finished at 40,000,000 transitions,
  41,728 launches, 63 validations each, 13–31 min per run (RTX 6000 Ada, A6000, H100). Three `original` seeds were
  preempted once and resumed from `state.pkl` (`resumes.jsonl` in each run). Runs `ppo1/runs/full-ARM-sSEED`.
- **Scorer check (2021 only, CPU job 155344).** The PPO hooks re-fly a tuning checkpoint (c6 s101 best) on the 128
  validation launches at 13.79 h against the trainer's 13.78 h on GPU (CPU vs GPU arithmetic); coast 3.49 h, as drift.
- **2022 scoring (CPU jobs 158598–158602, dean partition, 2–3 min each, all COMPLETED first try).** `ppo1_score.sh ARM`
  = v2_score.sh with `transfer_eval_ppo.py`; 2,304 rows per arm (5 seeds + coast × 384); hashes `ppo1/scores/SHA256SUMS`.
  **Coast gate passed:** coast rows equal v2's drift rows launch by launch for all five files (2.72 h).
- **Result (measured, hours within 50 km of 48, mean ± SD over 5 seeds; 2021 last quarter / 2022 test; QR-DQN in brackets).**
  limited 14.12 ± 0.15 / 12.24 ± 0.22 (13.98 ± 0.15 / 12.14 ± 0.23); original 9.62 ± 0.44 / 8.57 ± 0.19 (8.11 ± 0.34 / 7.45 ± 0.60);
  cbottle_calibrated_24 13.25 ± 0.15 / 11.08 ± 0.32 (13.50 ± 0.28 / 11.76 ± 0.21); gp_fitted_24 13.60 ± 0.23 / 11.32 ± 0.32
  (12.96 ± 0.25 / 11.30 ± 0.46); era5_1y 14.18 ± 0.12 / 12.05 ± 0.21 (14.40 ± 0.08 / 12.26 ± 0.31).
- **Reading, per the rule above: the ranking holds** (8 of 8 pairs whose QR-DQN 2022 gap exceeds the larger seed SD
  keep their order under PPO). Outside the rule, PPO reverses the two pairs QR-DQN could not separate: limited vs
  1 y, and calibrated cBottle 24 vs fitted random wind 24 (QR-DQN +0.46 at threshold 0.46; PPO −0.24 on 2022, inside
  SD 0.32, and −0.34 on 2021, outside SD 0.23). So across learners calibrated cBottle is "comparable to" fitted random
  wind, not ahead. Table, pairs, figure: [ppo](sources/ppo.md), `ppo.png`, built by `sources/ppo.py` from `sources/ppo.json`.
- **Not done.** Other v2 arms (era5_3y/6y, archive, gp_fitted_312, tuned, cbottle_calibrated 3-window) not run with
  PPO: outside the brief's five-arm order. No retuning after 2022.
- **Compute (sacct, all attempts).** GPU 12.5 h of 70 (smoke 0.03, tuning 2.7, full 9.2 completed + 0.55 preempted).
  CPU about 1.0 core-h of 40 (scoring 0.54, checks and tests 0.47). Lab compute only.
