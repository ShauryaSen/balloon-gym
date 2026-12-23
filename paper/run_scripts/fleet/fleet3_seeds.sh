#!/bin/bash
#SBATCH --job-name=bg-fleet3
#SBATCH --output=fleet3-train-%j.log
# fleet3 (paper baseline table): one task, ERA5 archive (312 windows, 2007-2019), seeds 1-5 trained at once on one GPU.
# Each seed is an unchanged scripts/transfer_fleet_run.sh call (fleet2 code, fleet1 defaults) with
# --train-missions 39936 = 128 launches per window (the default 2,184 would give 7 per window; see
# paper/sources/windows/README.md). A seed that already has a finished run (trained.json) is skipped, so a requeued
# job only redoes unfinished seeds.
# The pool is fleet3/pool: symlinks to /share/dean/sps252/balloongym-transfer/v2/era5_pool, the 312 v1 archive windows (SHA-256 checked against runs/v1/full-archive-s1-981390/manifest.json).
#   sbatch -p gpu,default_partition --gres=gpu:nvidia_rtx_6000_ada_generation:1 \
#     --cpus-per-task=10 --mem=40G --time=04:00:00 --requeue scripts/fleet3_seeds.sh area [full|time]
set -uo pipefail
task=${1:?area or targets} mode=${2:-full}
root=${BG_ROOT:-$HOME/balloongym-transfer}
export BG_POOL=${BG_POOL:-$root/$(basename "$PWD")/pool} BG_DEVICE=gpu BG_PYTHON=${BG_PYTHON:-/share/dean/sps252/balloongym-transfer/venv/bin/python}
export BG_ITERATIONS=${BG_ITERATIONS:-2000} BG_TRAIN_ARGS="--train-missions 39936 ${BG_EXTRA:-}"
(while sleep 20; do date +%T; nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader; free -g | sed -n 2p; done) > "fleet3-gpu-$task-$mode-${SLURM_JOB_ID:-local}.log" 2>&1 &
sampler=$!
pids=()
for seed in ${BG_SEEDS:-1 2 3 4 5}; do
  done_runs=("$root"/runs/"$(basename "$PWD")"/fleet-"$task"-"$mode"-archive-s"$seed"-*/trained.json)
  if [[ -f ${done_runs[0]} ]]; then echo "seed $seed already finished: ${done_runs[0]}"; continue; fi
  bash scripts/transfer_fleet_run.sh "$task" archive "$seed" "$mode" > "fleet3-$task-$mode-s$seed-${SLURM_JOB_ID:-local}${SLURM_RESTART_COUNT:+-r$SLURM_RESTART_COUNT}.log" 2>&1 &
  pids+=($!)
done
status=0
for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" || status=1; done
kill $sampler 2>/dev/null || true
exit $status
