#!/bin/bash
# Fast loop: train setup C for 6M transitions with seeds 1 and 2 on the given training records and print the
# 2021 validation hours at 1M, 3M and 6M. Run on the Unicorn login node from the frozen fast1 folder:
#
#   scripts/fast_loop.sh NAME RECORD.npz ...        # waits, then prints the table
#   FAST_NOWAIT=1 FAST_SEEDS=1-4 scripts/fast_loop.sh NAME RECORD.npz ...
#
# Records use the standard grid (u, v of 41 x 18 x 61 x 360). The list is frozen in sets/NAME.txt; a NAME can
# be resubmitted only with the same list. Jobs go to the shared, preemptible gpu partition and requeue.
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?name}; shift
[[ $name =~ ^[A-Za-z0-9_.-]+$ ]] && (($# > 0)) || { echo "usage: fast_loop.sh NAME RECORD.npz ..." >&2; exit 2; }
mkdir -p sets logs
list=$(for f in "$@"; do test -f "$f" && readlink -f "$f"; done | sort)
(($(wc -l <<<"$list") == $#)) || { echo "missing record" >&2; exit 2; }
if grep -E '20(21|22)' <<<"$list"; then echo "reserved year in training" >&2; exit 2; fi
if [[ -f sets/$name.txt ]]; then
  [[ $(cat "sets/$name.txt") == "$list" ]] || { echo "sets/$name.txt exists with other records" >&2; exit 2; }
else
  printf '%s\n' "$list" > "sets/$name.txt"
fi
wait=(--wait); [[ ${FAST_NOWAIT:-} ]] && wait=()
id=$(sbatch --parsable "${wait[@]}" -J "bg-fast-$name" --array="${FAST_SEEDS:-1-2}" scripts/fast_run.sh "$name" | head -1)
printf '%s\t%s\t%s\n' "$name" "${id%%;*}" "$(date -Is)" >> queue.tsv
[[ ${FAST_NOWAIT:-} ]] && { echo "submitted $name as ${id%%;*}"; exit 0; }
python3 scripts/fast_report.py "$name"
