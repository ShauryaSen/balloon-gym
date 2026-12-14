#!/bin/bash
# Run exactly once from the frozen directory after starting the two first seeds.
set -euo pipefail
era=${1:?limited first job} gp=${2:?gp first job} gen=${3:?final paired data job}
for id in "$era" "$gp" "$gen"; do [[ $id =~ ^[0-9]+$ ]]; done
set -C
exec 3>queue.tsv
submit() {
  local label=$1 id
  shift
  id=$(sbatch --parsable --kill-on-invalid-dep=yes -J "bg-$label" "$@")
  id=${id%%;*}
  printf '%s\t%s\n' "$label" "$id" >&3
  echo "$id"
}
score() {
  submit "$1-test" --dependency="afterok:$2" scripts/transfer_score.sh "$1"
}
# Two training lanes. End a failed arm, let independent comparisons continue.
a=$(submit limited --array=2-5%1 --dependency="afterok:$era" scripts/transfer_run.sh limited)
b=$(submit gp --array=2-5%1 --dependency="afterok:$gp" scripts/transfer_run.sh gp)
score limited "$a"
score gp "$b"
c=$(submit archive1 --dependency="afterany:$a" scripts/transfer_run.sh archive 1)
d=$(submit archive --array=2-5%1 --dependency="afterok:$c" scripts/transfer_run.sh archive)
score archive "$d"
e=$(submit tuned1 --dependency="afterok:$gen,afterany:$b" scripts/transfer_run.sh tuned 1)
f=$(submit tuned --array=2-5%1 --dependency="afterok:$e" scripts/transfer_run.sh tuned)
score tuned "$f"
g=$(submit original1 --dependency="afterok:$gen,afterany:$d" scripts/transfer_run.sh original 1)
h=$(submit original --array=2-5%1 --dependency="afterok:$g" scripts/transfer_run.sh original)
score original "$h"
cat queue.tsv
