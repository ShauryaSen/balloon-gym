#!/bin/bash
#SBATCH --job-name=bg-fast
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=logs/fast-%A_%a.log
# One fast-loop seed: setup C for 6M transitions (46,875 vector steps of 128) on the records in sets/NAME.txt,
# validated every 2,000 steps (256k transitions) on the 128 ERA5 2021 launches. Nothing reads 2022.
# Everything else is transfer_run.sh's full run: 2,184 launch draws, yesterday's wind as forecast, 3.2 m/s.
# Chunks stay 40 steps, so with the same seed and GPU type this is the first 6M of the full run.
# Submit through scripts/fast_loop.sh from the frozen fast1 folder.
set -euo pipefail
root=${BG_ROOT:-$HOME/balloongym-transfer}
py=${BG_PYTHON:-/share/dean/sps252/balloongym-transfer/venv/bin/python}
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
name=${1:?name} seed=${2:-${SLURM_ARRAY_TASK_ID:?seed}}
mapfile -t train < "sets/$name.txt"
for f in "${train[@]}"; do [[ $f != *2021* && $f != *2022* ]] || { echo "reserved year: $f" >&2; exit 2; }; done
valid=("$root"/records/era5_val/era5_tropics_2021-*_l18_6h.npz)
test "${#valid[@]}" -eq 12
runs="$root/runs/$(basename "$PWD")"
# Restart-safe: keep a finished run; a requeued (preempted) attempt starts afresh in its own folder.
if compgen -G "$runs/$name-s$seed-*/trained.json" >/dev/null; then echo "already finished: $name s$seed"; exit 0; fi
out="$runs/$name-s$seed-${SLURM_JOB_ID:-local}${SLURM_RESTART_COUNT:+-r$SLURM_RESTART_COUNT}"
nvidia-smi --query-gpu=name --format=csv,noheader || true
"$py" -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu"'
"$py" scripts/transfer_train.py --train "${train[@]}" --valid "${valid[@]}" --source "fast-$name" --seed "$seed" \
  --out "$out" --steps 46875 --eval-every 2000 --train-missions 2184
