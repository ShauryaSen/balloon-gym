#!/bin/bash
#SBATCH --job-name=bg-ppo1-score
#SBATCH --partition=dean,default_partition
#SBATCH --cpus-per-task=3
#SBATCH --mem=14G
#SBATCH --time=03:00:00
#SBATCH --output=logs/score-%j.log
#SBATCH --requeue
# v2_score.sh for the ppo1 runs: each seed's params_best.npz on the 384 launches of 2022, plus coast, CPU only.
set -euo pipefail
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
root=${BG_ROOT:-$HOME/balloongym-transfer}
py=${BG_PYTHON:-/share/dean/sps252/balloongym-transfer/venv/bin/python}
arm=${1:?arm}
policy=()
for seed in 1 2 3 4 5; do
  run="$PWD/runs/full-$arm-s$seed"
  "$py" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p["transitions"]==40000000 and p["source"]==sys.argv[2] and p["seed"]==int(sys.argv[3]) and p["learner"]=="ppo"' "$run/trained.json" "$arm" "$seed"
  cmp "$run/config.json" "$PWD/runs/full-limited-s1/config.json"  # one frozen configuration for every arm
  policy+=(--policy "$arm-s$seed=$run/params_best.npz")
done
mkdir -p scores
"$py" -u scripts/transfer_eval_ppo.py --ppo-config "$PWD/runs/full-$arm-s1/config.json" --sigma-ms 3.2 \
    --manifest "$root/records/era5_test_coarse/manifest.json" --coast "${policy[@]}" --out "scores/$arm.jsonl"
