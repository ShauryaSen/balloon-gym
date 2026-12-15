# Fast loop round 2 (Dec 15, 2026)

Question: which cheap fix to the cBottle generator makes the 6M fast-loop station-keeping learner do best on
2021 validation? 2022 is never read.

- `build2.py` / `build2.sh`: build the candidates on CPU (job 3970) into
  `/share/dean/sps252/balloongym-transfer/fast-round2/records/`. The docstring defines each candidate.
  ERA5 statistics are the round-1 cached 2007–2019 archive covariances.
- `winds2.py` (with `metrics.py` copied from stratodiff calibrated-noise): first- vs last-third wind statistics,
  written to `winds2.json`.
- Training runs on snapshot `~/balloongym-transfer/fast3`, which is fast1's code byte-identical (SHA256SUMS
  pass). Its `logs` and `runs/fast3` are symlinks into the share folder. Submit with
  `FAST_NOWAIT=1 FAST_SEEDS=1-4 scripts/fast_loop.sh NAME files...`. `results2.json` comes from
  `fast_report.py --json`.
- Drift arms: windows are cut to 0–90 h. The launcher's own 24-h history and 12-h margin then give starts at 24
  or 30 h, so every flown hour lies in 24–78 h. Restricting the launches needed no code change.
- `table2.py` writes `table.md` and `loop2.png`. The verdict is in `verdict.md`, appended to `table.md`.
