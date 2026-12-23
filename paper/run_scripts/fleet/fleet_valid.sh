#!/bin/bash
#SBATCH --job-name=bg-fl3-valid
#SBATCH --output=fleet-valid-%j.log
# 2021 validation (never 2022) for every finished fleet archive run of one task: learned best and last checkpoints,
# drift and steer on the trainer's 128 validation launches (scripts/transfer_fleet_valid.py writes <run>/validation.json).
#   sbatch -p default_partition --cpus-per-task=4 --mem=16G --time=02:00:00 scripts/fleet_valid.sh area
set -euo pipefail
task=${1:?area or targets}
root=${BG_ROOT:-runs/}
py=${BG_PYTHON:-python}
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
for t in "$root"/runs/fleet/fleet-"$task"-full-archive-s*/trained.json; do
  run=$(dirname "$t")
  [[ -f $run/validation.json ]] || "$py" scripts/transfer_fleet_valid.py "$run" &
done
wait
