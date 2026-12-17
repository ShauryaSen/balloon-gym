#!/bin/bash
#SBATCH --job-name=bg-fleet-score
#SBATCH --partition=dean
#SBATCH --nodelist=dean-compute-02
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=fleet-score-%j.log
# Score one fleet task on the 384 test launches. Pass a source to score its five full runs, or "baselines" to score
# drift and steer. Rows go to $root/scores/<experiment>/fleet-<task>/<source or baselines>.jsonl. Then run
# scripts/transfer_fleet_summary.py on that folder.
set -euo pipefail
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
root=${BG_ROOT:-$HOME/balloongym-transfer}
py=${BG_PYTHON:-/scratch/sps252/balloongym-venv/bin/python}
experiment=$(basename "$PWD")
task=${1:?area or targets} arm=${2:?source or baselines}
case "$task" in area|targets) ;; *) echo "unknown task" >&2; exit 2;; esac
iterations=${BG_ITERATIONS:-2000}
policy=()
if [[ $arm = baselines ]]; then
  policy=(--baselines)
else
  for seed in {1..5}; do
    runs=("$root"/runs/"$experiment"/fleet-"$task"-full-"$arm"-s"$seed"-*/trained.json)
    test "${#runs[@]}" -eq 1 && test -f "${runs[0]}" || exit 3
    run=$(dirname "${runs[0]}")
    "$py" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p["iterations"]==int(sys.argv[2]) and p["source"]==sys.argv[3] and p["seed"]==int(sys.argv[4]) and p["task"]==sys.argv[5]' \
      "${runs[0]}" "$iterations" "$arm" "$seed" "$task"
    policy+=(--policy "$arm-s$seed=$run/params_best.npz")
  done
fi
out="$root/scores/$experiment/fleet-$task/$arm.jsonl"
"$py" -u scripts/transfer_fleet_eval.py --task "$task" --sigma-ms 3.2 --manifest "$root/records/era5_test_coarse/manifest.json" \
  "${policy[@]}" --out "$out"
