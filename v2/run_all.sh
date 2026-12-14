#!/usr/bin/env bash
# The benchmark on Unicorn, in two steps, from this folder (after scripts/setup_unicorn.sh and scripts/make_records.sh):
#
#     ./run_all.sh check     the records, the tests, the GPU partition, then a smoke run of every kind of job
#                            through Slurm (2 launches, 2 policy seeds, a few training steps)
#     ./run_all.sh submit    once the smoke run is done and whole: the full run's grid, one question, then Slurm
#
# Nothing full-size reaches Slurm until the smoke run has finished with every output there and you have said yes.
# SETTINGS=control ./run_all.sh submit runs one setting; STAMP=... names the run (default: today).
set -euo pipefail
cd "$(dirname "$0")"
source unicorn.env
PY=.venv/bin/python
STAMP=${STAMP:-$(date +%F)}
SETTINGS=${SETTINGS:-control,season,forecast_shift,fleet}
say() { printf '\n\033[1m== %s\033[0m\n' "$1"; }

case "${1:-}" in
check)
  say "1. the records"
  $PY scripts/make_record.py --check || { echo "build them first: ./scripts/make_records.sh"; exit 1; }

  say "2. the tests"
  $PY -m pytest -q -x

  say "3. the GPU partition ($GPU_PARTITION, asking for $GRES)"
  sinfo -h -p "$GPU_PARTITION" -o "%n %G %T" | head -20
  if [ -n "$GRES" ] && ! sinfo -h -p "$GPU_PARTITION" -o "%G" | grep -qi gpu; then
    echo "no node in $GPU_PARTITION lists a GPU: set GPU_PARTITION and GRES in unicorn.env (or GRES= for CPU training)"; exit 1
  fi

  say "4. a smoke run of every kind of job, through Slurm: runs/smoke-$STAMP"
  $PY scripts/submit.py --smoke --stamp "$STAMP" --settings "$SETTINGS"
  echo
  echo "When it is done: runs/smoke-$STAMP/summary/table.md and curves.png, then ./run_all.sh submit"
  ;;

submit)
  say "1. the smoke run (runs/smoke-$STAMP) is done and whole"
  test -d "runs/smoke-$STAMP" || { echo "no smoke run for $STAMP: ./run_all.sh check first (or STAMP=<its date>)"; exit 1; }
  if squeue -h -u "$USER" -o "%j" | grep -q '^bg-\|^balloongym-summary'; then echo "balloongym jobs are still in the queue"; squeue -u "$USER"; exit 1; fi
  LEFT=$($PY scripts/submit.py --resubmit "runs/smoke-$STAMP" --dry-run | awk '$1 == "total" {print $2}')
  if [ "${LEFT:-0}" != "0" ]; then
    echo "$LEFT smoke jobs left no output. Read runs/smoke-$STAMP/logs, fix, and run ./run_all.sh check again."; exit 1
  fi
  echo "every smoke job wrote its output"; tail -n +1 "runs/smoke-$STAMP/summary/table.md" | head -40

  say "2. the full run's grid: runs/$STAMP"
  $PY scripts/submit.py --stamp "$STAMP" --settings "$SETTINGS" --dry-run

  say "3. submit?"
  read -r -p "   type yes to send it to Slurm: " ANSWER
  [ "$ANSWER" = "yes" ] || { echo "   nothing submitted"; exit 0; }
  $PY scripts/submit.py --stamp "$STAMP" --settings "$SETTINGS"
  ;;

*)
  sed -n '2,10p' "$0"; exit 1 ;;
esac
