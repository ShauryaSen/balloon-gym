# Speed and usability: BLE as shipped against BalloonGym

Measured Dec 16 2026 on the lab cluster (unicorn). Every number below is **measured** by us on the hardware listed,
except the one published reference row, marked **cited**. Timing only: no new score on the 2022 test year was computed
or read; 2022 appears only as the wall time of existing scoring jobs. Ledger entry: "Speed and usability: BLE as
shipped against BalloonGym · speed1" in [EXPERIMENTS.md](../EXPERIMENTS.md).

**In short (measured, dean-compute-02).**

- **Install.** BLE's pinned `requirements.txt` does not install today: three failures (uv rejects `gin==0.1.6`;
  `gym==0.21.0` does not build under current setuptools; `jaxlib==0.3.0` is gone from PyPI). It installs with old
  build tools plus Google's jaxlib archive (8 min 41 s, no pin changed) and runs evaluation on CPU. Its trainer also
  needs one pin relaxed (`tensorflow-probability` 0.16.0 → 0.15.0), and its GPU path needs CUDA 11 libraries the
  cluster lacks. The README's `pip install balloon_learning_environment` installs but its `eval` command fails. BLE's
  source was never modified. BalloonGym installs with `pip install -e .` in 2 min 6 s.
- **Environment speed, one core.** BLE steps 68 times a second (random agent, env alone; 14 s per 960-step episode).
  BalloonGym steps 2,632 times a second through Gymnasium (39× BLE) and 373,345 through its jitted pure-JAX
  environment (≈ 5,500×).
- **Batched on one GPU.** 0.34M, 2.8M, 11.0M and 57.8M steps/s at 128, 1,024, 4,096 and 16,384 balloons. A
  960-step episode takes 0.27–0.36 s at every size, so the GPU is not yet saturated at 16,384. At 128 balloons the GPU
  is no faster than one CPU core (the 960 steps run in sequence).
- **Training.** BLE's shipped trainer: 23.2 transitions/s on one GPU with 4 busy CPU cores, so setup C's 40M
  transitions would take 19.9 days (extrapolated). Setup C: about 11,100 transitions/s, 40M in a median 59.8 min on
  one RTX 6000 Ada (15 existing runs).
- **Evaluation.** BLE's 100-seed `small_eval`: 25 min (perciatelli44, TWR50 30.3 %, consistent with the published
  31.78 %) and 33 min (station_seeker) on one core. BalloonGym scores 2,304 flights (6 controllers × the 384-launch
  2022 test) in about 2 min on 3 cores (existing jobs).
- **Use.** 5 lines against 14 to fly your own controller, 5 against 11 to plug in your own wind, 3 tasks against 1,
  fleets and batching against none.

The speed gap is not like for like: see the fairness notes.

## Fairness notes (read before the tables)

- **Different simulators.** BLE simulates a far more detailed balloon: a superpressure envelope with a pump and a
  battery charged by solar power, an altitude control system, and a safety layer that overrides actions. Each step
  also refreshes a Gaussian-process wind estimate (its observation of the wind column, 181 pressure levels,
  `features.py`) and integrates the balloon in 10-s sub-steps, 18 per 3-min step (`balloon.py`). BalloonGym's balloon is altitude-only (climbs as asked, up to a cap); its belief
  is the persistence forecast corrected by the latest 48 readings with a measured kernel, at 18 levels. A step of
  each is not the same amount of physics. The comparison is the cost of a 3-minute station-keeping step as each
  benchmark defines it, not of the same computation.
- **Single environment by design.** BLE is a single-environment Python (gym 0.21) environment; there is no batched
  path to measure, so its rows are one core. BalloonGym's batched rows use a GPU, its one-core rows do not.
- **Different wind.** BLE's default is its generative (VAE) wind with simplex noise, sampled at reset; BalloonGym's
  rows fly an ERA5 record (2021-01 validation window) loaded once. BalloonGym's reset therefore does not sample a new
  wind field, BLE's does.
- **Different training recipes.** BLE's trainer is one environment, QR-DQN 8 × 600 with Marco Polo exploration,
  replay 2M, an update every 4 steps (quantile.gin). Setup C is 128 balloons in lockstep, QR-DQN 3 × 256, an update
  every 4 vector steps, with periodic validation included in the wall time. Transitions per second compares
  data throughput, not learning per transition.
- **BLE needed an older GPU stack.** The pinned jaxlib 0.3.0 has no CUDA build on PyPI; its GPU wheel needs CUDA 11
  and cuDNN 8, which the cluster does not have, so they came from NVIDIA's pip wheels (attempt 5 below). The BLE
  source was not modified in any attempt.

## Tables

<!-- TABLES BEGIN (speed.py writes this block) -->

### Hardware and versions

|  | value |
|---|---|
| node | dean-compute-02 (every job measured here; the existing runs in 3c–3d elsewhere, as stated) |
| CPU | Intel Xeon Gold 6448Y (lscpu) |
| GPU | NVIDIA RTX 6000 Ada Generation, 49,140 MiB, driver 580.159.03 (nvidia-smi) |
| BLE | commit 72082fe (balloon-learning-environment 1.0.2), Python 3.9.25, jax/jaxlib 0.3.0, TensorFlow 2.7.0rc1, numpy 1.19.5, gym 0.21.0 |
| BalloonGym | v2 at b0eb691 (clean), Python 3.11.17, jax 0.10.2, gymnasium 1.4.0, numpy 2.4.6 |


### 1 · Installing BLE as shipped (commit 72082fe, Python 3.9)

| attempt | job | what | result | time | status |
|---|---|---|---|---|---|
| 1 | 146183 | uv 0.x `uv pip install -r requirements.txt` (pinned, as shipped) | **fails**: uv rejects the pinned `gin==0.1.6` (non-PEP 625 sdist filename) | 37 s to failure | measured |
| 2 | 146319 | pip 26 (README's tool), `pip install -r requirements.txt` | **fails**: `gym==0.21.0` does not build with current setuptools (invalid `extras_require`) | 15 s to failure | measured |
| 3 | 146400 | + pip 23.0.1, `setuptools<66`, `wheel<0.40` in pip's build envs (`PIP_CONSTRAINT`) | **fails**: `jaxlib==0.3.0` is no longer on PyPI (oldest 0.4.18) | 17 s to failure | measured |
| 4 | 146493 | + `-f https://storage.googleapis.com/jax-releases/jax_releases.html` (jaxlib 0.3.0 from Google's archive). No pin changed. | **installs**; `eval --agent=station_seeker --suite=micro_eval` runs (1 episode, 1 min 11 s incl. imports). CPU only. | 7 min 44 s pip; 8 min 41 s from clone to installed (empty cache) | measured |
| 5 (GPU) | 147355 | attempt 4 with `jaxlib==0.3.0+cuda11.cudnn82` (jax_cuda_releases) and CUDA 11 / cuDNN 8 from NVIDIA's pip wheels (`nvidia-*-cu11`), `LD_LIBRARY_PATH`, `XLA_FLAGS=--xla_gpu_cuda_data_dir=…`, ptxas on `PATH` | **installs**; JAX 0.3.0 sees the RTX 6000 Ada and runs a matmul on it | 7 min 0 s (reused attempt 4's pip cache) | measured |
| 6 (training) | 148011 | attempt 5 with `tensorflow-probability==0.15.0` in place of the pinned `tensorflow-probability==0.16.0` + `tfp-nightly==0.15.0.dev20211104` | **`train.py` runs**. With the pins as shipped it fails at import (job 147617): tfp 0.16 requires TensorFlow ≥ 2.8, TF is pinned to 2.7.0rc1. `eval.py` escapes this only by its import order. | one `pip uninstall` + one `pip install` | measured |
| README route | 146724 | `pip install --upgrade pip; pip install balloon_learning_environment` (PyPI, unpinned) | **installs** 1.0.1 (jax 0.4.30, TensorFlow 2.20, numpy 2.0.2, gym 0.25.2) but the README's `eval` command **fails**: `cannot import name 'dates' from 'matplotlib'` (matplotlib is not a declared dependency). Not pursued. | 9 min 16 s pip | measured |


### 2a · BLE on one CPU core: reset and step (default generative wind, default env)

| quantity | value | note | status |
|---|---|---|---|
| env reset (median of 20) | 70 ms | first reset 0.1 s | measured |
| steps/s, `random` agent (env + agent) | 67.9 | env alone 68.0 steps/s; median of 5 episodes of 960 steps | measured |
| steps/s, `station_seeker` agent (env + agent) | 49.0 | env alone 67.9 steps/s; median of 5 episodes of 960 steps | measured |
| steps/s, `perciatelli44` agent (env + agent) | 64.8 | env alone 67.7 steps/s; median of 5 episodes of 960 steps | measured |


### 2b · BLE `small_eval` suite (100 seeds), one CPU core

| agent | job | wall time | TWR50 (100 seeds) | reference | status |
|---|---|---|---|---|---|
| `station_seeker` | 147335 | 32:52.43 | 25.67 % ± 2.82 (s.e.) | — | measured |
| `perciatelli44` | 147337 | 24:55.50 | 30.32 % ± 3.07 (s.e.) | 31.78 ± 0.60 % on 10,000 seeds (**cited**, Pasetsky et al., arXiv 2511.07761) | measured |


### 2c · BLE's shipped trainer (`train.py --agent=quantile`, quantile.gin)

| quantity | value | status |
|---|---|---|
| command | `python -m balloon_learning_environment.train --base_dir=… --agent=quantile` (defaults: quantile.gin, generative wind, 50 episodes per iteration), stopped by `timeout 1800` | measured |
| hardware | 1 × RTX 6000 Ada (JAX initialised the GPU backend: no CPU-fallback warning in the log), 4 CPU cores allocated; 4 cores busy (sacct TotalCPU 1:58:50 over 30:01 elapsed); max RSS 2.6 GB | measured |
| episodes finished in 30 min | 43 (41,280 transitions) | measured |
| measurement window | 23.4 min (32,640 transitions), from the first episode ending ≥ 5 min after episode 0 ended, to the last; no checkpoint fell inside (one per 50 episodes) | measured |
| transitions per second | **23.2** | measured |
| seconds per 960-step episode | 41.3 | measured |
| implied wall time for 40M transitions (setup C's budget), extrapolated | 19.9 days | extrapolated from the measured rate, not run |


### 3a · BalloonGym station keeping, ERA5 2021-01 record, one CPU core

| quantity | value | status |
|---|---|---|
| env reset (Gymnasium, median of 20) | 0.33 ms | measured |
| steps/s, Gymnasium `env.step`, random actions | 2,632 | measured |
| steps/s, `StationEnv` jitted, one episode per `lax.scan`, random actions | 373,345 | measured |
| first `env.reset` + first `env.step` (compile) | 1.4 s + 2.1 s | measured |
| `lax.scan` episode compile | 3.0 s | measured |


### 3b · BalloonGym `StationEnv` vmapped on one GPU, random actions, 960-step episodes

| balloons | steps/s | episode wall time (median of 5) | compile + first call | status |
|---|---|---|---|---|
| 128 | 339,248 | 0.362 s | 10.0 s | measured |
| 1,024 | 2,760,764 | 0.356 s | 7.8 s | measured |
| 4,096 | 11,042,580 | 0.356 s | 7.9 s | measured |
| 16,384 | 57,816,504 | 0.272 s | 7.7 s | measured |


### 3c · BalloonGym setup C training (QR-DQN, 128 balloons, 40M transitions), existing runs

| runs | GPU | wall time to 40M (median, range) | transitions/s (median) | source | status |
|---|---|---|---|---|---|
| matched2, all 15 (job array 90990) | RTX 6000 Ada (sacct: every run) | 59.8 min (54.0–72.6) | 11,146 | last `minutes` in `curve.jsonl` (includes 63 validations of 128 launches) | measured |
| v2, all 55 completed | RTX 6000 Ada, A6000 or H100 NVL (logs; requeues overwrite logs, so not per run) | 65.2 min (53.6–94.7) | 10,217 | as above | measured |


### 3d · Scoring the 384-launch 2022 test, existing jobs (timing only)

| jobs | what | wall time | hardware | status |
|---|---|---|---|---|
| 34271–34276 (5 jobs) | 6 controllers (5 seeds + drift) × 384 launches = 2,304 flights, `transfer_eval.py` | 1:52–2:08 | dean-compute-02, 3 CPU cores, JAX on CPU | measured |
| 34277–34282 (6 jobs) | the same, other arms | 2:00–2:20 | scaglione-cpu-02/03/05, 3 CPU cores | measured |
| 103426 | matched2: 15 policies + drift on 384 launches (6,144 flights) | 4:10 | dean-cpu-01, 3 CPU cores | measured |


### 4 · Usability

|  | BLE (72082fe) | BalloonGym (v2) | status |
|---|---|---|---|
| fresh install, time (dean-compute-02, empty pip cache) | 8 min 41 s clone to working CPU install (attempt 4); GPU needs attempt 5 (7 min more) | 2 min 6 s `pip install -e .` (CPU); `[gpu]` extra 2 min 43 s more (job 146824) | measured |
| fresh install, commands (after making a venv) | 8 to a working CPU install: `git clone`, `git checkout 72082fe`, `cd`, `pip install pip==23.0.1 'setuptools<66' 'wheel<0.40'`, write a constraints file, `export PIP_CONSTRAINT=…`, `pip install -r requirements.txt -f <jax archive>`, `pip install --no-deps -e .`; GPU training adds 1 + 1 + 3 (jaxlib CUDA wheel, NVIDIA libs, three env vars) and the tfp swap 2 | 3: `git clone`, `cd v2`, `pip install -e .` (`.[gpu]` for CUDA); Python ≥ 3.10 | measured |
| documented one-line install works as written | no (README route fails at `eval`, pinned file fails on three counts) | yes (README's `pip install -e .`, then `examples/quickstart.py` runs, 24 s) | measured |
| (a) lines to run one episode with your own controller | 14 (`ble_controller.py`: subclass `agent.Agent` with 3 methods, `eval_lib.eval_agent` on `micro_eval`); fails in the pinned env unless `balloon_env` is imported first (tfp/TF check), runs in the attempt-6 env | 5 (`bg_controller.py`: a function of the observation, `bg.evaluate`) | measured (line count: non-blank, non-comment; both run) |
| (b) lines to plug in a different wind | 11 (`ble_wind.py`: subclass `WindField`, point queries in km from the station, pass `wind_field_factory=`); BLE adds its simplex noise on top | 5 (`bg_wind.py`: arrays on a lat/lon/altitude/time grid, `bg.from_arrays`); also `bg.load(record)`, `sources.Generator` for training | measured (both run) |
| tasks shipped | 1: station keeping (`BalloonLearningEnvironment-v0`) | 3 benchmark tasks (station keeping, area coverage, targeted observation) + 3 on hold (reach, max distance, waypoints) | measured (registries, README) |
| multi-balloon API | no (one balloon per env; no vector env) | yes: fleets (`n_balloons`, the two fleet tasks), `gym.make_vec`, and pure-JAX `vmap` (3b) | measured (code) |

<!-- TABLES END -->

## Where BLE's step time goes (measured, cProfile, one `station_seeker` episode, job 147559)

One 960-step episode under cProfile took 25.5 s (19.6 s without the profiler: 14.1 s env + 5.5 s agent). Of the
18.2 s inside `BalloonEnv.step`, cumulative times (they overlap only where nested):

| part of `env.step` | cProfile seconds | share of env.step |
|---|---|---|
| observation (`features.get_features`) | 10.74 | 59 % |
| · of which the GP wind estimate (`wind_gp.query_batch`) | 5.23 | 29 % |
| · of which sunrise / solar time for the ambient features (`compute_sunrise_time`) | 3.62 | 20 % |
| balloon physics (`balloon.simulate_step`, 18 sub-steps of 10 s each, 17,280 calls) | 4.05 | 22 % |
| ground-truth wind at the balloon (`_get_wind_ground_truth_at_balloon`, VAE field + simplex noise) | 2.65 | 15 % |

The agent's own time (7.15 s, `station_seeker`'s `pick_action`) is outside `env.step`. Over the whole episode the
solar calculator alone (`solar.solar_calculator`, 69,268 calls) is 4.83 s. Raw profile:
`/share/dean/sps252/balloongym-transfer/speed1/out/ble_speed.prof`.

## Commands

All on unicorn under `/share/dean/sps252/balloongym-transfer/speed1/` (`R`), every job pinned to `dean-compute-02`
(`-p dean -w dean-compute-02`). Scripts in `R/scripts/`, logs in `R/logs/NAME-JOB.log`, outputs in `R/out/`.

- One-core jobs (`scripts/ble_one_core.sh`, `scripts/bg_cpu.sh`): `--cpus-per-task=1`, `taskset` shows one core,
  `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`, `TF_NUM_INTEROP/INTRAOP_THREADS=1`,
  `XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"`; BLE also `CUDA_VISIBLE_DEVICES=""`,
  BalloonGym `JAX_PLATFORMS=cpu`.
- BLE speed: `sbatch -J ble-speed scripts/ble_one_core.sh python -I R/scripts/ble_speed.py R/out/ble_speed.json 5`
  (147559). `ble_speed.py` mirrors `eval_lib.eval_agent`'s loop and times `env.step` and the agent apart.
- BLE suites: `sbatch -J ble-small-AGENT scripts/ble_one_core.sh python -m balloon_learning_environment.eval.eval
  --agent=AGENT --suite=small_eval --output_dir=R/out/ble_small` (station_seeker 147335, perciatelli44 147337).
- BLE training: `scripts/ble_train.sh` (148011): `timeout 1800 python -m balloon_learning_environment.train
  --base_dir=R/out/ble_train --agent=quantile`, 1 GPU, 4 CPUs, `TF_FORCE_GPU_ALLOW_GROWTH=true`, venv `ble-gpu`.
- BalloonGym: `sbatch scripts/bg_cpu.sh` (146442) and `sbatch scripts/bg_gpu.sh` (146448) run
  `scripts/bg_speed.py single|batched RECORD OUT [sizes]` on `~/balloongym-transfer/records/era5_val/era5_tropics_2021-01_l18_6h.npz`,
  package = this repo's `v2/` at `b0eb691` (clean), venv `/share/dean/sps252/balloongym-transfer/venv`.
- Installs: `scripts/ble_install_pinned.sh` (146183), `ble_install_pip.sh` (146319), `ble_install_pip2.sh` (146400),
  `ble_install_pip3.sh` (146493), `ble_gpu_install.sh` (147355), `ble_pypi.sh` (146724), `bg_install.sh` (146824;
  146723 failed on a dropped download).
- Setup C training times: `scripts/collect_train.py` → `R/train_runs.json` (last `minutes` in each run's
  `curve.jsonl` at 40,000,000 transitions, plus sacct).
- Usability snippets: `R/usability/{ble_controller,ble_wind,bg_controller,bg_wind}.py`, each run once on dean-compute-02.
- Tables and figure: `python paper/benchmark/speed.py` (reads `speed.json`).
