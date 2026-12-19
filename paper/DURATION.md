# Matched episode duration: BLE against calibrated cBottle · duration1

Plan written Dec 17 2026, before any duration1 training run and before any duration1 score on 2022. Nothing is
tuned. Nothing is retrained or rescored after 2022 is read.

## Question

In matched2, BLE beat calibrated cBottle on 2022 (+0.51 h of 48 within 50 km, threshold 0.28). The arms also
differed in training episode length: an episode ended when that arm's balloon reached the box edge or at 48 h, and
calibrated cBottle's balloons left the box more often (box exits per episode end: BLE 0.17, calibrated 0.48). Does
the gap stay when both arms train on episodes of exactly equal length?

## Design

- **Paired resets (exact, no cap).** The two arms train in one program, in lockstep, with 128 environments each.
  Environment i of the BLE arm and environment i of the calibrated arm form a pair. When either balloon of a pair
  reaches the box edge, or both reach 48 h, the pair's episode ends in both arms. Each arm stores that step as a
  truncation and bootstraps from its own next observation, as matched2 did at the box edge. Both then restart on the
  same patch index at hour 0, from the patch centre, at middle altitude.
- **Independent learners.** Each arm has its own weights, target network, optimiser, replay and exploration state.
  Neither arm observes the other. The only coupling is the shared end of each episode. The arms share random keys:
  initial weights, patch draws, exploration and replay sampling. Two matched2 runs with the same `--seed` share
  these keys too.
- **Everything else is matched2's.** Data: matched2's `records/matched.npz`, read in place (sha256 `679da3ef…`,
  error `c5ff67d0…`). That gives the same 324 patches per arm and the same forecast error e per patch index.
  Code: the matched2 snapshot's `balloongym/` and `scripts/`, unchanged, plus `scripts/duration.py`. Learner:
  setup C QR-DQN, 312,500 vector steps (40M transitions per arm). Validation: every 5,000 steps on the 128 ERA5
  2021 launches. Checkpoint: `params_best.npz`, the one with the best 2021 validation TWR50, per arm. Test:
  `transfer_eval.py`, `records/era5_test_coarse` (384 ERA5 2022 launches), σ 3.2, `--coast`, scored once.
- **Arms and seeds.** `ble_duration` and `cbottle_calibrated_duration`, seeds 1–5. Run s trains both arms with seed s.
- **What changes for each arm.** Episodes are cut when the partner leaves the box, so both arms see shorter
  episodes than in matched2. BLE's episodes shorten most. Both arms also see fewer states far from the station. This
  is the intended control. Its cost is that neither arm equals its matched2 counterpart.

## Checks (logged per chunk of 40 vector steps and summed in each arm's `trained.json`)

- Equal durations: the per-pair step counter is equal in both arms at every step (`move_mismatch` = 0). The summed
  length of ended episodes is equal (`steps_ended_a` = `steps_ended_b`). The replay `end` flags are equal (check).
- Same restart: same patch index (`patch_mismatch` = 0), and same position, altitude and hour at move 0
  (`start_mismatch` = 0). A training run stops with an error if any of these is ever non-zero.
- End reasons: `time_ends` (48 h), `own_edge_exits`, `partner_edge_exits`, `both_edge_exits`, `cut_by_partner`
  (this arm's episode ended only because the partner left the box), and `mean_episode_steps`.
- Unpaired mode equals matched2's trainer (`transfer_local.local_qrdqn().make`) bit for bit for both arms. This was
  checked on synthetic patches (tests) and on the real records for 40 steps (`duration.py check`, CPU).

## Reading (fixed now, as matched2)

- Score: hours within 50 km of 48 (TWR50 × 48) on 2022, mean of 5 seeds. One arm beats the other only if the
  difference of 5-seed means exceeds the larger of the two arms' sample SDs. Otherwise they are comparable.
- The comparison of interest is `cbottle_calibrated_duration` against `ble_duration`. 2021 validation is shown for
  both arms and does not enter the verdict. matched2's arms are shown beside the new arms for reference. They were
  trained under a different episode rule, so they are not pooled with the new arms.
- Coast gate: duration1's coast rows must equal matched2's coast rows on all 384 launches. If they differ, no score
  is reported.

## Compute and outputs

- Budget: lab cluster only, at most 20 GPU-hours and 10 CPU-core-hours, all attempts counted. Expected: about 2 h
  per paired run (twice matched2's 1 h) on an RTX 6000 Ada, so about 10 GPU-hours for 5 runs. At most 3 runs at once.
  Preemptible partitions. A requeued run starts afresh in a new folder `-rN`, and its log is appended, never overwritten.
- Snapshot `~/balloongym-transfer/duration1` (`SHA256SUMS`, checked by every job). Logs, runs and scores under
  `/share/dean/sps252/balloongym-transfer/duration1/`, symlinked. Scores: `scores/duration1.jsonl` (made read-only),
  `scores/truncations.jsonl`, `scores/SHA256SUMS`.

## Reproduce

```bash
# local copy of the scripts: v2/scripts/duration{.py,_check.sh,_smoke.sh,_run.sh,_score.sh,_queue.sh}, v2/tests/test_duration.py
cd ~/balloongym-transfer/duration1          # matched2's balloongym/ and scripts/ + the files above
sbatch scripts/duration_check.sh            # gate 1, CPU: tests, real-data bit-equality and pairing check
sbatch scripts/duration_smoke.sh            # gate 2, GPU: 5,000-step paired run, throughput, exit mix
./scripts/duration_queue.sh                 # array 1-5%3 (seed = task), then scoring afterok
```

## Status

Measured Dec 17. Results are added only after all five runs are scored.

- **Tests.** `tests/test_duration.py`, 5 passed, on the snapshot code (JAX 0.10.2, CPU; jobs 187097, 187706, 187228).
  They cover four things. Unpaired mode equals matched2's trainer bit for bit. Paired ends, restarts and patches
  are equal, and time ends and edge cuts both occur. Every stored end bootstraps from the arm's own next observation.
  Before the first end, arm B is unaffected by arm A's weights.
- **Gate 1 (CPU 187228, real records).** Over 40 steps at 128 environments, unpaired equals transfer_local's trainer
  bit for bit for both arms, and paired ends are equal. Also run in CPU job 187706: 200 paired steps, 19 ends, equal
  ended-episode steps (3,023 each), all mismatches 0, finite.
- **Gate 2 (GPU 188003, acadia, RTX 6000 Ada).** Bit-equality also holds on GPU (40 steps). A 400-step paired run is
  finite. The 5,000-step paired run gave 968 paired ends: 318 at 48 h, 135 BLE edge exits, 515 calibrated edge exits,
  0 both. Mean episode 613 steps in both arms (593,041 ended steps each), all mismatches 0. Median 0.0117 min per
  40 vector steps, so about 2 h per full run including validation (extrapolated).
- **Fixed before gate 2.** The first GPU smoke (187229) stopped at step ~120 with a non-finite loss and ran ~60×
  slow. Cause: the jitted step captured the 1.1 GB patch arrays as compiled constants. They now go in as
  arguments, as in `qrdqn.make(dynamic=True)`. No setting changed.
- **Residual mismatch (exact pairing, none in duration).** The arms still differ in where their balloons are within
  an episode and in which balloon caused each cut. In the smoke run, 53 % of BLE's episodes and 14 % of calibrated's
  were cut by the partner.
- **Submitted.** Training array 188448 (tasks 1–5 = seeds, `%3`, 5 h limit, requeue afresh, GPU-hour guard: an
  attempt fails if hours used plus 2.3 h for it and each other running attempt would pass 20). Scoring 188449,
  `afterok:188448`. IDs in the snapshot's `queue.tsv`.
- **Compute so far.** GPU 0.15 h (two smokes). CPU-only jobs 0.6 core-hours (4 jobs × 4 cores, 9 min).
