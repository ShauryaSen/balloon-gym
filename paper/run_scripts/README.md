# Original run scripts

These scripts produced the paper's data. They are kept as a record and ran on a Slurm cluster against earlier versions of
the package, so some of their imports, paths and helper files no longer exist here. Paths, machine names and labels were
normalised; the computations are unchanged.

The scripts that sampled winds from cBottle are not included, because the adapted model is not public yet.

To repeat an experiment, use the package: `bg.evaluate_split` for the baselines, `balloongym.train` for the policies and
`bg.with_forecast_error` for the forecast study.

| Folder | What it ran |
|---|---|
| `planner/` | FOMPC and passive drift on the station-keeping launches |
| `fleet/` | Training, validation and scoring of the fleet missions |
| `forecast_error/` | Error fields (`ferr_errors.py`), FOMPC (`ferr_planner.py`), and QR-DQN training and scoring at each error |
| `fidelity/` | MPC planning on the simplified July 2021 winds. `scripts/train_levels.py` trained and scored the QR-DQN policies |
| `training_winds/` | BLE winds (`transfer_ble.py`), random-field winds (`transfer_gpfit.py`), and the matched samples and training runs (`transfer_matched.py`, `generated_sources.py`, `transfer_local.py`). `scripts/transfer_train.py` trained on the global ERA5 records |
| `speed/` | Throughput of BLE and BalloonGym, and training times |
| `powered_balloon/` | Comparison of the powered balloon with BLE's, and its throughput |
| `loon_winds/` | ERA5 against winds from Loon flights: `prepare.py`, `measure.py`, then `summarize.py` |
