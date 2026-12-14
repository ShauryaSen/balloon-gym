# Matched BLE against ERA5 runs

Design and limits: [v2/MATCHED.md](../v2/MATCHED.md). Kept apart from the global arms in [EXPERIMENTS.md](EXPERIMENTS.md).

## Paths on Unicorn (all on dean-compute-02)

- Frozen code, logs, `queue.tsv`, `runs/`, `scores/`: `~/balloongym-transfer/matched1`
- Built patches (`matched.npz`, `manifest.json`): `/scratch/sps252/balloongym-transfer/matched1/records`, node-local scratch

`balloongym/sim/qrdqn.py`, `balloongym/train.py`, `transfer_train.py` and `transfer_eval.py` had the same MD5 as the `v1` snapshot
on Unicorn and the laptop.

## Jobs, submitted 2026-12-14 17:04 EST

| Job | What | State at submission |
|---|---|---|
| 981692 | CPU build, 20-step smoke per arm, pair checks | completed 0:0 in 1:59, 6.7 GB peak |
| 981713 | BLE seed 1, 40M, gates the rest | started 17:05 on a GPU; first chunk logged |
| 981714_1-9 | ERA5 s1, then BLE and ERA5 s2 to s5, one at a time | after 981713 succeeds |
| 981715 | `transfer_eval.py`, sigma 3.2, ten policies and coast, to `matched1/scores/matched.jsonl` | after all ten succeed |

No other `matched` job or `matched1` directory existed before. No other job was changed. One GPU at most, 4 h limit per seed.
These jobs have the same priority as the pending global seeds, so they may take a freed GPU before one of those.

## Checks (measured, job 981692, real 2019 ERA5 and 324 BLE records)

- Forecast error: 3.208 m/s per component in both arms, one shared GP draw (sha256 `c5ff67d0…019e`), largest departure 2e-6 m/s.
- The arms started with identical weights, launches and exploration. Both runs used the same 12 validation launches.
- 20 steps (1 h of flight): 0 episode ends and 0 box exits in both arms. TWR50 0.068 is an untrained policy, not a result.
- Holding altitude for 48 h, truncated at the box edge: BLE 212/324 (65%, median 23.3 h), ERA5 270/324 (83%, median 17.3 h).
- Mean wind speed: BLE 7.2, ERA5 9.8 m/s. RMS 6 h change: BLE 0.76, ERA5 2.76 m/s.
- Local unit tests: 9 passed.

981713 passed the GPU backend check and logged its first 40 vector steps. Not checked: any full-length run.

## If a seed fails

The score job is cancelled. Task `N` is 0 to 9 (seed `N/2+1`, even BLE, odd ERA5). From `matched1`, `sbatch scripts/transfer_matched_run.sh N`,
move the failed run's directory aside only if it wrote `trained.json`, then `sbatch --dependency=afterok:<id> scripts/transfer_matched_score.sh`.
Full training truncations are in each run's `trained.json` (`box_exits`, `episode_ends`), gathered into `scores/truncations.jsonl`.
