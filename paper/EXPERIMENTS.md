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

## Other evidence

[July fleet pilot](missions/july.json) uses 32 launches from the July 2021 validation window with the defaults in [mission_pilot.py](../v2/scripts/mission_pilot.py), seeds 0–31. This is a demonstration of scoring and simple steering. It cannot establish which training source transfers best. See the [sounding comparison](sondes/README.md) and [resolution check](weather/README.md) before describing the weather reference.

## Release provenance

The fine-tuning code lives in the sibling stratodiff project, especially tools/cbottle_finetune.py and tools/cbottle_slot.py. The Unicorn cache metadata records Hugging Face revision [da17b5f](https://huggingface.co/nvidia/cbottle/blob/da17b5f24d493961f7c58de54967e953a60dc399/README.md). Its header says Apache 2.0 and its body points to the [NVIDIA evaluation terms](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-and-model-evaluation-license/). The [newer card](https://huggingface.co/nvidia/cbottle/blob/e60ce82b236b953d79d3ead7f43445a3bb8e37d3/README.md) removed that paragraph. Both list the same video archive digest in download metadata, 405556e6e5f5231b69ec47f5f2387c80e401fb6dc93da0e79eb2d2f84b2e73cb. Confirm the applicable terms before publishing weights or evaluation results. No release made.

Private recovery copy of the 223-step cBottle slot weights and settings on Unicorn at `/share/dean/sps252/balloongym-transfer/slotfull-924087`. Job 981462 compared both copies and verified SHA256SUMS. The saved slot.txt refers to the original scratch location. Repoint it when restoring.

## Local BLE pilot · 981575

Verified on CPU with 12 patches per source, 20 training steps and matching initialization and validation. Exclude both scores from transfer results. Actual forecast error per wind component was 1.05 m/s in BLE and 4.96 m/s in ERA5. Both controllers assumed 3.2 m/s. In a separate full-flight drift check, 6/12 BLE and 10/12 ERA5 flights exited the box. Before interpreting a source comparison, match the forecast perturbations across sources and report early exits and flight time alongside scores. See [pilot notes](../v2/LOCAL.md). The 324 noise-free BLE records are separate from the 12 native forecast records.
