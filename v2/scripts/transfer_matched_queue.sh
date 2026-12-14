#!/bin/bash
# Run exactly once from the frozen directory, after the smoke passed. The first seed gates the other nine, which
# run one at a time, so the comparison holds at most one GPU.
set -euo pipefail
set -C
exec 3>queue.tsv
submit() {
  local label=$1 id
  shift
  id=$(sbatch --parsable --kill-on-invalid-dep=yes "$@")
  id=${id%%;*}
  printf '%s\t%s\n' "$label" "$id" >&3
  echo "$id"
}
first=$(submit first scripts/transfer_matched_run.sh 0)
rest=$(submit rest --array=1-9%1 --dependency="afterok:$first" scripts/transfer_matched_run.sh)
submit score --dependency="afterok:$first:$rest" scripts/transfer_matched_score.sh >/dev/null
cat queue.tsv
