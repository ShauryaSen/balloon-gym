#!/bin/bash
#SBATCH --job-name=bg-score
#SBATCH --partition=dean
#SBATCH --nodelist=dean-compute-02
#SBATCH --cpus-per-task=3
#SBATCH --mem=14G
#SBATCH --time=01:15:00
#SBATCH --output=score-%j.log
set -euo pipefail
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
root=${BG_ROOT:-$HOME/balloongym-transfer}
py=${BG_PYTHON:-/scratch/sps252/balloongym-venv/bin/python}
experiment=$(basename "$PWD")
arm=${1:?source}
policy=()
if [[ $arm = july ]]; then
  for n in 2 6 18; do
    for seed in {1..5}; do
      run="$HOME/balloon-sim/results/qrdqn/sweep/levels-$n-s$seed"
      if [[ $n = 18 ]]; then run="$HOME/balloon-sim/results/qrdqn/r2-C$seed"; fi
      policy+=(--policy "july$n-s$seed=$run/params_best.npz")
    done
  done
  out="$root/reference/$experiment/$arm.jsonl"
else
  for seed in {1..5}; do
    runs=("$root"/runs/"$experiment"/full-"$arm"-s"$seed"-*/trained.json)
    test "${#runs[@]}" -eq 1 && test -f "${runs[0]}" || exit 3
    run=$(dirname "${runs[0]}")
    "$py" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p["transitions"]==40000000 and p["source"]==sys.argv[2] and p["seed"]==int(sys.argv[3])' "${runs[0]}" "$arm" "$seed"
    policy+=(--policy "$arm-s$seed=$run/params_best.npz")
  done
  out="$root/scores/$experiment/$arm.jsonl"
fi
"$py" -u scripts/transfer_eval.py --sigma-ms 3.2 --manifest "$root/records/era5_test_coarse/manifest.json" --coast "${policy[@]}" --out "$out"
