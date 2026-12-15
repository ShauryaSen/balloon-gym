#!/bin/bash
#SBATCH --job-name=bg-fleet
#SBATCH --partition=dean
#SBATCH --nodelist=dean-compute-02
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=fleet-train-%j.log
# One fleet policy: task (area or targets), training source, seed, mode. It trains with scripts/transfer_fleet_train.py on the
# same records as scripts/transfer_run.sh. It runs on CPU by default. Submit with
#   BG_DEVICE=gpu sbatch --gres=gpu:nvidia_rtx_6000_ada_generation:1 ...
# to run on a GPU. Submit from a frozen copy of v2. The venv and the archive pool are on compute-02 scratch; set
# BG_ROOT, BG_PYTHON and BG_POOL (and --nodelist) to run elsewhere. On the shared gpu partition use
#   BG_PYTHON=/share/dean/sps252/balloongym-transfer/venv/bin/python sbatch -p gpu --nodelist= ...
# (the same packages on NFS; the archive pool is still on compute-02 scratch only).
set -euo pipefail
root=${BG_ROOT:-$HOME/balloongym-transfer}
py=${BG_PYTHON:-/scratch/sps252/balloongym-venv/bin/python}
device=${BG_DEVICE:-cpu}
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
task=${1:?area or targets} arm=${2:?source} seed=${3:-${SLURM_ARRAY_TASK_ID:?seed}} mode=${4:-full}
case "$task" in area|targets) ;; *) echo "unknown task" >&2; exit 2;; esac
case "$arm" in
  limited) train=("$root"/records/era5_train/era5_tropics_2019-{01,04,07}_l18_6h.npz);;
  archive)
    pool=${BG_POOL:-/scratch/sps252/balloongym-transfer/records/era5_pool}
    test -f "$pool/manifest.json"
    train=()
    for year in {2007..2019}; do
      for month in {01..12}; do
        files=("$pool"/era5_tropics_"$year"-"$month"-*_l18_6h.npz)
        test "${#files[@]}" -ge 2
        train+=("${files[0]}" "${files[-1]}")
      done
    done
    test "${#train[@]}" -eq 312;;
  gp) train=("$root"/records/gp/2019-{01,04,07}-16.npz);;
  original|tuned) train=("$root"/cbottle/"$arm"/2019-{01,04,07}-16.npz);;
  *) echo "unknown source" >&2; exit 2;;
esac
valid=("$root"/records/era5_val/*.npz)
test "${#valid[@]}" -eq 12
# The full budget is an open decision (v2/FLEET_TRANSFER.md): BG_ITERATIONS fleet-PPO iterations of 64 fleet episodes.
args=(--train-missions 2184 --iterations "${BG_ITERATIONS:-2000}" --eval-every 50)
case "$mode" in
  smoke) args=(--iterations 4 --envs 8 --eval-every 2 --train-missions 96 --valid-missions 24);;
  time) args=(--train-missions 2184 --iterations 50 --eval-every 50);;  # throughput at the full batch size
  pilot|full) ;;  # pilot: a full run that is never scored on 2022, then drift and steer on its 2021 validation launches
  *) exit 2;;
esac
# Candidate learner settings (v2/FLEET_TRANSFER.md, "Targets diagnosis"): extra trainer flags and a folder tag, e.g.
#   BG_TRAIN_ARGS="--action target" BG_TAG=target
read -r -a extra <<< "${BG_TRAIN_ARGS:-}"
args+=("${extra[@]}")
# A requeued job (preempted on a shared partition) restarts from scratch in a new folder; scoring reads only finished ones.
out="$root/runs/$(basename "$PWD")/fleet-$task-$mode${BG_TAG:+-$BG_TAG}-$arm-s$seed-${SLURM_JOB_ID:-local}${SLURM_RESTART_COUNT:+-r$SLURM_RESTART_COUNT}"
if [[ $device = gpu ]]; then
  "$py" -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu"'
else
  export JAX_PLATFORMS=cpu
  "$py" -c 'import jax; print(jax.devices())'
fi
"$py" scripts/transfer_fleet_train.py --task "$task" --train "${train[@]}" --valid "${valid[@]}" --source "$arm" --seed "$seed" \
  --out "$out" "${args[@]}"
if [[ $mode = pilot ]]; then "$py" scripts/transfer_fleet_valid.py "$out"; fi
