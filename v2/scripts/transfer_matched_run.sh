#!/bin/bash
#SBATCH --job-name=bg-matched
#SBATCH --partition=dean
#SBATCH --nodelist=dean-compute-02
#SBATCH --gres=gpu:nvidia_rtx_6000_ada_generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=04:00:00
#SBATCH --output=train-%A_%a.log
# One 40M-transition run. Task 0..9 (argument or array index) alternates the arms: seed task/2+1, ble then era5.
set -euo pipefail
root=${BG_ROOT:-$HOME/balloongym-transfer}
py=${BG_PYTHON:-/scratch/sps252/balloongym-venv/bin/python}
bulk=${BG_BULK:-/scratch/sps252/balloongym-transfer/$(basename "$PWD")}
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
task=${1:-${SLURM_ARRAY_TASK_ID:?task}}
[[ $task =~ ^[0-9]$ ]]
arms=(ble era5)
arm=${arms[task % 2]} seed=$((task / 2 + 1))
valid=("$root"/records/era5_val/*.npz)
test "${#valid[@]}" -eq 12
out="$PWD/runs/full-${arm}_matched-s$seed-${SLURM_JOB_ID:-local}"
"$py" -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu"'
"$py" scripts/transfer_matched.py train --data "$bulk/records" --source "$arm" --valid "${valid[@]}" --seed "$seed" --out "$out"
"$py" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p["transitions"]==40000000; print("complete")' "$out/trained.json"
