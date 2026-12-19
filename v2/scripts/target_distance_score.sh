#!/bin/bash
#SBATCH --job-name=bg-td1-score
#SBATCH --partition=default_partition
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=logs/score-%j.log
# Once, after both sources' five runs finish: params_best (best 2021 validation) of the 10 runs, per site and window,
# on the 128 ERA5 2021 validation launches and the 384 ERA5 2022 test launches (station keeping's manifest).
# Drift, steer and fleet3's archive policies are already in scores/*-reference.jsonl (smoke). Rows are never overwritten.
set -euo pipefail
source scripts/target_distance_common.sh
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
policy=()
for source in ble cbottle_calibrated; do
  for seed in 1 2 3 4 5; do
    t=("$out_root"/runs/full-"$source"-s"$seed"-*/trained.json)
    test "${#t[@]}" -eq 1 && test -f "${t[0]}" || { echo "$source seed $seed: ${#t[@]} finished runs"; exit 3; }
    "$py" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p["iterations"]==2000 and p["source"]==sys.argv[2] and p["seed"]==int(sys.argv[3]), p' "${t[0]}" "$source" "$seed"
    policy+=(--policy "$source-s$seed=$(dirname "${t[0]}")/params_best.npz")
  done
done
"$py" -c 'import json,sys; [print(json.dumps(json.load(open(p)))) for p in sys.argv[1:]]' "$out_root"/runs/full-*/trained.json > scores/trained.jsonl
test -e scores/valid2021-learned.jsonl || "$py" scripts/target_distance.py score --split valid2021 --valid "${valid[@]}" "${policy[@]}" --out scores/valid2021-learned.jsonl
test -e scores/test2022-learned.jsonl || "$py" scripts/target_distance.py score --split test2022 --manifest "$manifest" "${policy[@]}" --out scores/test2022-learned.jsonl
chmod a-w scores/*.jsonl
sha256sum scores/*.jsonl scores/*.json > scores/SHA256SUMS
echo score-ok
