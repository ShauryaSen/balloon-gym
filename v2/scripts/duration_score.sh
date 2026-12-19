#!/bin/bash
#SBATCH --job-name=bg-duration1-test
#SBATCH --partition=dean,default_partition
#SBATCH --cpus-per-task=3
#SBATCH --mem=14G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=logs/score-%j.log
# matched2's scoring, once: 2 arms x 5 seeds, params_best (best 2021 validation), the 384 ERA5 2022 launches, coast.
# Gate: coast rows equal matched2's drift rows launch by launch. Rows are never overwritten.
set -euo pipefail
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
root=$HOME/balloongym-transfer
py=/share/dean/sps252/balloongym-transfer/venv/bin/python
sha256sum -c --quiet SHA256SUMS
test ! -e scores/duration1.jsonl
policy=() summaries=()
for seed in {1..5}; do
  runs=(runs/full-duration-s"$seed"-*/cbottle_calibrated/trained.json)
  done_runs=()
  for r in "${runs[@]}"; do d=$(dirname "$(dirname "$r")"); test -f "$d/ble/trained.json" && done_runs+=("$d"); done
  test "${#done_runs[@]}" -eq 1 || { echo "seed $seed: ${#done_runs[@]} complete runs"; exit 3; }
  for arm in ble cbottle_calibrated; do
    t="${done_runs[0]}/$arm/trained.json"
    "$py" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p["transitions"]==40000000 and p["source"]==sys.argv[2] and p["seed"]==int(sys.argv[3])' "$t" "${arm}_duration" "$seed"
    policy+=(--policy "${arm}_duration-s$seed=$PWD/${done_runs[0]}/$arm/params_best.npz")
    summaries+=("$t")
  done
done
"$py" -c 'import json,sys; [print(json.dumps(json.load(open(p)))) for p in sys.argv[1:]]' "${summaries[@]}" > scores/truncations.jsonl
"$py" -u scripts/transfer_eval.py --sigma-ms 3.2 --manifest "$root/records/era5_test_coarse/manifest.json" --coast \
  "${policy[@]}" --out scores/duration1.jsonl
"$py" - scores/duration1.jsonl /share/dean/sps252/balloongym-transfer/matched2/scores/matched2.jsonl <<'PY'
import json, sys
def coast(p):
    rows = [json.loads(l) for l in open(p)]
    return {(r["month"], r["launch"]): {k: v for k, v in r.items() if k not in ("policy", "params")} for r in rows if r["policy"] == "coast"}
a, b = coast(sys.argv[1]), coast(sys.argv[2])
assert len(a) == len(b) == 384 and a == b, "coast rows differ from matched2's"
print("coast gate passed: 384 launches equal to matched2")
PY
chmod a-w scores/duration1.jsonl scores/truncations.jsonl
sha256sum scores/duration1.jsonl scores/truncations.jsonl > scores/SHA256SUMS
echo score-ok
