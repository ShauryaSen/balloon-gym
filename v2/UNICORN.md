# Running the benchmark on Unicorn

Everything runs from `v2/` of the `benchmark-plan` branch. What runs is `balloongym/protocol.py`; how it is
submitted is `scripts/submit.py`; cluster settings are in `unicorn.env`. DESIGN 12 says why it is built this way.

## Once

```bash
git -C ~/balloon-sim fetch origin
git -C ~/balloon-sim worktree add ~/balloon-sim-bench benchmark-plan     # or: cd ~/balloon-sim-bench && git pull
cd ~/balloon-sim-bench/v2
```

Check `unicorn.env`: the records directory, and the GPU partition and `GRES` (`sinfo -o "%P %G %l" | grep -i gpu`).

```bash
./scripts/setup_unicorn.sh      # .venv with balloongym, JAX for CUDA 12, the record builder's packages
./scripts/make_records.sh       # three months of ERA5 from ARCO: one job each, a bit over an hour each
```

When the record jobs are done, `.venv/bin/python scripts/make_record.py --check` lists the six records (two per
month). If compute nodes can't reach the internet, `HERE=1 ./scripts/make_records.sh` builds them on the login
node instead (in tmux; about four hours).

## Each run

On an interactive node (the tests run JAX; the login node is for submitting):

```bash
srun --partition=dean --cpus-per-task=4 --mem=16G --time=120 --pty bash
cd ~/balloon-sim-bench/v2
./run_all.sh check      # records, tests, GPU partition, then a small copy of every job through Slurm
./run_all.sh submit     # after the smoke run finishes whole: the full grid, one yes, then Slurm
```

`check` prints a `watch` command for the smoke run. Read `runs/smoke-<date>/summary/table.md` before `submit`.
It refuses if any smoke job left no output.

`submit` prints its own `watch` command. The full run is 13,573 jobs:

| group | jobs | each |
|---|---|---|
| reference flights | 13,472 | 1 CPU, 8 GB, 20 to 3,840 min by controller (a fleet mode off the default plans once per balloon; a finer step has more moves) |
| training (PPO, QR-DQN) | 50 | 1 GPU, 4 CPU, 32 GB, up to 24 h |
| learned evaluation | 50 | 2 CPU, 16 GB, 4 h; each waits for its own training |
| summary | 1 | after everything |

Results: `runs/<date>/summary/table.md` (normalized scores per setting and task), `curves.png` (look at
these before trusting a ranking), `rows.jsonl` (every row, the one file to commit).

## When something fails

```bash
ls runs/<date>/logs                                   # one log per array task
python scripts/submit.py --resubmit runs/<date>       # only the jobs whose output is missing
```

A job's output exists only once it is complete, so resubmitting never repeats finished work. Evaluations whose
policies already exist don't wait for anything; ones whose training is resubmitted wait for it.

## One setting, or a different run

```bash
SETTINGS=control ./run_all.sh submit
STAMP=2026-12-10-retry ./run_all.sh submit
python scripts/submit.py --settings fleet --dry-run
python scripts/submit.py --add-to runs/<date> --settings control,train   # jobs a run doesn't list yet, while it runs
python scripts/evaluate.py --task reach --controller mpc --split sweep --seeds 0-3   # the sweeps' July 2021 records, hour 0
```

## cBottle-video as wind (optional)

cBottle-video (github.com/NVlabs/cBottle, built on PhysicsNeMo) writes temporally coherent weather as NetCDF; balloongym
flies those files directly. In a separate environment with cBottle installed (its docs/installation.md), on a GPU node:

```bash
python scripts/inference_coarse_video.py --help     # in the cBottle clone: check the flags for your version
```

Then, from this folder, with `pip install -e ".[nvidia]"`:

```python
from balloongym import cbottle
wind = cbottle.pool("/share/dean/rs2656/cbottle-video/*.nc")   # every file, flown in turn
```

cBottle's u and v near the band are 200 and 50 hPa only (DESIGN 9.8).
