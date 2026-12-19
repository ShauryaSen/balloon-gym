#!/bin/bash
#SBATCH --job-name=bg-td1-train
#SBATCH --partition=gpu,default_partition
#SBATCH --gres=gpu:nvidia_rtx_6000_ada_generation:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=60G
#SBATCH --time=05:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/train-%j.log
# One source (ble or cbottle_calibrated), seeds 1-5 at once on one GPU, as fleet3_seeds.sh: 2,000 iterations of 64
# patch episodes each, 2021 validation every 50. A seed with a finished run (trained.json) is skipped; a requeued
# attempt starts an unfinished seed afresh in a new folder (-rN). Scoring reads only finished runs.
set -uo pipefail
source scripts/target_distance_common.sh || exit 1
source=${1:?ble or cbottle_calibrated}
case "$source" in ble|cbottle_calibrated) ;; *) echo "unknown source" >&2; exit 2;; esac
echo "attempt ${SLURM_RESTART_COUNT:-0} $(date -Is)"; hostname; nvidia-smi --query-gpu=name --format=csv,noheader
"$py" -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu"' || exit 1
export OMP_NUM_THREADS=2
pids=()
for seed in 1 2 3 4 5; do
  done_runs=("$out_root"/runs/full-"$source"-s"$seed"-*/trained.json)
  if [[ -f ${done_runs[0]} ]]; then echo "seed $seed already finished: ${done_runs[0]}"; continue; fi
  run="$out_root/runs/full-$source-s$seed-${SLURM_JOB_ID:-local}-r${SLURM_RESTART_COUNT:-0}"
  "$py" scripts/target_distance.py train --data "$data" --source "$source" --valid "${valid[@]}" --seed "$seed" --out "$run" \
    > "logs/train-$source-s$seed-${SLURM_JOB_ID:-local}-r${SLURM_RESTART_COUNT:-0}.log" 2>&1 &
  pids+=($!)
done
status=0
for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" || status=1; done
exit $status
