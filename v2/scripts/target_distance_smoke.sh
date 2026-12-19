#!/bin/bash
#SBATCH --job-name=bg-td1-smoke
#SBATCH --partition=gpu,default_partition
#SBATCH --gres=gpu:nvidia_rtx_6000_ada_generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/smoke-%j.log
# Gate 2 (GPU), before any full run:
#  a. drift on every patch of both sources (8 launches each): the boundary behaviour, logged to scores/boundary-drift.json
#  b. a 20-iteration run per source on the real patches with the full 128-launch 2021 validation (timing, edge logs)
#  c. per-site scoring of drift and steer on 2021 and 2022 and of fleet3's five archive policies (references, already
#     scored on 2022 in fleet3), gated launch by launch against fleet3's rows. No new policy meets 2022 here.
set -euo pipefail
source scripts/target_distance_common.sh
hostname; nvidia-smi --query-gpu=name --format=csv,noheader
"$py" -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu"'
mkdir -p scores
test -e scores/boundary-drift.json || "$py" scripts/target_distance.py check --data "$data" --out scores/boundary-drift.json
for source in ble cbottle_calibrated; do
  run="$out_root/runs/smoke-$source-${SLURM_JOB_ID:-local}"
  "$py" scripts/target_distance.py train --data "$data" --source "$source" --valid "${valid[@]}" --seed 1 \
    --iterations 20 --eval-every 10 --out "$run"
  "$py" -c 'import json,sys; t=json.load(open(sys.argv[1]+"/trained.json")); assert t["iterations"]==20 and t["patches_used"]==324, t; print(t)' "$run"
done
ref=()
for seed in 1 2 3 4 5; do
  d=("$root"/runs/fleet3/fleet-targets-full-archive-s$seed-*/trained.json); test "${#d[@]}" -eq 1
  ref+=(--policy "archive-s$seed=$(dirname "${d[0]}")/params_best.npz")
done
export JAX_PLATFORMS=cpu
test -e scores/valid2021-reference.jsonl || "$py" scripts/target_distance.py score --split valid2021 --valid "${valid[@]}" --baselines "${ref[@]}" --out scores/valid2021-reference.jsonl
test -e scores/test2022-reference.jsonl || "$py" scripts/target_distance.py score --split test2022 --manifest "$manifest" --baselines "${ref[@]}" --out scores/test2022-reference.jsonl
"$py" scripts/target_distance.py gate --rows scores/test2022-reference.jsonl --fleet3 "$fleet3_scores"/baselines.jsonl "$fleet3_scores"/archive.jsonl
echo smoke-ok
