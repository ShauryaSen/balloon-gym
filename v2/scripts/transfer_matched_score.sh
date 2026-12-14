#!/bin/bash
#SBATCH --job-name=bg-matched-test
#SBATCH --partition=dean
#SBATCH --nodelist=dean-compute-02
#SBATCH --cpus-per-task=3
#SBATCH --mem=14G
#SBATCH --time=01:15:00
#SBATCH --output=score-%j.log
# Score all ten matched policies on the 2022 launches, sigma 3.2. Output stays beside these runs, apart from the
# global arms' scores/.
set -euo pipefail
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
root=${BG_ROOT:-$HOME/balloongym-transfer}
py=${BG_PYTHON:-/scratch/sps252/balloongym-venv/bin/python}
mkdir -p scores
policy=() summaries=()
for arm in ble era5; do
  for seed in {1..5}; do
    runs=(runs/full-"${arm}"_matched-s"$seed"-*/trained.json)
    test "${#runs[@]}" -eq 1 && test -f "${runs[0]}" || exit 3
    run=$(dirname "${runs[0]}")
    "$py" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p["transitions"]==40000000 and p["source"]==sys.argv[2] and p["seed"]==int(sys.argv[3])' "${runs[0]}" "${arm}_matched" "$seed"
    policy+=(--policy "${arm}_matched-s$seed=$PWD/$run/params_best.npz")
    summaries+=("${runs[0]}")
  done
done
# training truncations at the box edge, one line per run
"$py" -c 'import json,sys; [print(json.dumps(json.load(open(p)))) for p in sys.argv[1:]]' "${summaries[@]}" > scores/truncations.jsonl
"$py" -u scripts/transfer_eval.py --sigma-ms 3.2 --manifest "$root/records/era5_test_coarse/manifest.json" --coast \
  "${policy[@]}" --out scores/matched.jsonl
