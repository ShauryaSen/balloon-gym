#!/bin/bash
#SBATCH --job-name=bg-ppo1
#SBATCH --partition=gpu,default_partition,dean
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000|6000ada|h100
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=08:00:00
#SBATCH --output=logs/train-%A_%a-%x.log
# PPO, the second learner: v2's arm records (sets/ARM.txt), launch tables (tables/ARM), 41,728 launches, 2021
# validation; nothing here reads 2022. Usage (array task = line of a job list):
#   sbatch --array=1-N scripts/ppo1_run.sh JOBLIST     each line: NAME ARM SEED STEPS EVAL_EVERY CONFIG_JSON_FILE
# A requeued (preempted) task resumes from its run folder's state.pkl.
set -euo pipefail
root=${BG_ROOT:-$HOME/balloongym-transfer}
py=${BG_PYTHON:-/share/dean/sps252/balloongym-transfer/venv/bin/python}
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
list=${1:?job list}
read -r name arm seed steps every config < <(sed -n "${SLURM_ARRAY_TASK_ID:?}p" "$list")
[[ $arm =~ ^[A-Za-z0-9_.-]+$ ]] && test -s "sets/$arm.txt" && test -s "tables/$arm/index.json" && test -s "$config"
mapfile -t train < "sets/$arm.txt"
for f in "${train[@]}"; do test -f "$f"; [[ $f != *2021* && $f != *2022* ]] || { echo "reserved year: $f" >&2; exit 2; }; done
valid=("$root"/records/era5_val/*.npz)
test "${#valid[@]}" -eq 12
out="$PWD/runs/$name-$arm-s$seed"
echo "$(date -Iseconds) $(hostname) job ${SLURM_JOB_ID} restart ${SLURM_RESTART_COUNT:-0} -> $out"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$py" -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu"'
"$py" scripts/transfer_train_ppo.py --train "${train[@]}" --valid "${valid[@]}" --source "$arm" --seed "$seed" --out "$out" \
    --train-missions 41728 --launch-table "$PWD/tables/$arm" --steps "$steps" --eval-every "$every" --config "$(cat "$config")"
