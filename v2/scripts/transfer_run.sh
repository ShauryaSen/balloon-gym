#!/bin/bash
#SBATCH --job-name=bg-learn
#SBATCH --partition=dean
#SBATCH --nodelist=dean-compute-02
#SBATCH --gres=gpu:nvidia_rtx_6000_ada_generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=04:00:00
#SBATCH --output=train-%j.log
set -euo pipefail
# Submit from a frozen copy of v2. Set BG_ROOT and BG_PYTHON to run elsewhere.
root=${BG_ROOT:-$HOME/balloongym-transfer}
py=${BG_PYTHON:-/scratch/sps252/balloongym-venv/bin/python}
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
arm=${1:?source} seed=${2:-${SLURM_ARRAY_TASK_ID:?seed}} mode=${3:-full}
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
args=(--train-missions 2184)
case "$mode" in
  smoke) args=(--steps 1000 --eval-every 1000 --train-missions 96);;
  july) train=("${train[2]}"); args=(--steps 5000 --eval-every 2500);;
  full) ;;
  *) exit 2;;
esac
out="$root/runs/$(basename "$PWD")/$mode-$arm-s$seed-${SLURM_JOB_ID:-local}"
"$py" -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu"'
"$py" scripts/transfer_train.py --train "${train[@]}" --valid "${valid[@]}" --source "$arm" --seed "$seed" --out "$out" "${args[@]}"
