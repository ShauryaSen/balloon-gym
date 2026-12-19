#!/bin/bash
#SBATCH --job-name=bg-duration1
#SBATCH --partition=gpu,default_partition
#SBATCH --gres=gpu:nvidia_rtx_6000_ada_generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=05:00:00
#SBATCH --requeue
#SBATCH --output=logs/train-%A_%a.log
#SBATCH --open-mode=append
# One paired 40M-transition run per arm (BLE and calibrated cBottle in lockstep). Task t = seed t (1..5).
# A requeued attempt starts afresh in its own folder (-rN); only folders with both trained.json are scored.
set -euo pipefail
root=$HOME/balloongym-transfer
py=/share/dean/sps252/balloongym-transfer/venv/bin/python
bulk=/share/dean/sps252/balloongym-transfer
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
seed=${1:-${SLURM_ARRAY_TASK_ID:?task}}
sha256sum -c --quiet SHA256SUMS
valid=("$root"/records/era5_val/*.npz); test "${#valid[@]}" -eq 12
# Budget guard (20 GPU-hours for duration1, all attempts): hours used so far by duration1's GPU jobs, plus 2.3 h for
# this attempt and for each other attempt still running, must stay within 20; otherwise fail (scoring never starts).
read -r used running < <(sacct -n -X -D -P -S 2026-12-17 --name=bg-duration1,bg-duration-smoke -o JobID,State,ElapsedRaw \
  | awk -F'|' -v me="${SLURM_JOB_ID:-x}" '{h+=$3/3600} $2=="RUNNING" && $1!=me {r++} END {printf "%.2f %d\n", h, r}')
echo "duration1 GPU-hours used $used, other attempts running $running"
awk -v u="$used" -v r="$running" 'BEGIN {exit !(u + 2.3 * (r + 1) <= 20)}' || { echo "budget guard: stop"; exit 4; }
out="$bulk/duration1/runs/full-duration-s$seed-${SLURM_ARRAY_JOB_ID:-local}_${seed}-r${SLURM_RESTART_COUNT:-0}"
echo "attempt ${SLURM_RESTART_COUNT:-0} $(date -Is) $out"; hostname; nvidia-smi --query-gpu=name --format=csv,noheader
"$py" -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu"'
"$py" scripts/duration.py train --data "$bulk/matched2/records" --valid "${valid[@]}" --seed "$seed" --out "$out"
"$py" -c 'import json,sys
for a in ("ble","cbottle_calibrated"):
    p=json.load(open(sys.argv[1]+"/"+a+"/trained.json")); assert p["transitions"]==40000000 and p["patch_mismatch"]==p["move_mismatch"]==p["start_mismatch"]==0, p
print("complete")' "$out"
