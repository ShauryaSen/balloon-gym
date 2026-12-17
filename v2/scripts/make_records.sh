#!/usr/bin/env bash
# Build the ERA5 records every split needs (balloongym.records.PERIODS), one Slurm job a month:
#
#     ./scripts/make_records.sh            # submit
#     HERE=1 ./scripts/make_records.sh     # run here instead, one month after another (if compute nodes have no internet)
#
# Each job downloads its month from ARCO ERA5 (about 6 s an hour of data, a bit over an hour a month) and resumes
# from the days it already has if it is stopped.
set -euo pipefail
cd "$(dirname "$0")/.."
source unicorn.env
ROOT=$PWD
mkdir -p "$BALLOONGYM_RECORDS/logs"
MONTHS=$(.venv/bin/python -c "from balloongym.records import PERIODS; print(' '.join(sorted(set(PERIODS.values()))))")

if [ "${HERE:-0}" = "1" ]; then
  for MONTH in $MONTHS; do .venv/bin/python scripts/make_record.py --month "$MONTH"; done
  .venv/bin/python scripts/make_record.py --check
  exit
fi

IDS=()
for MONTH in $MONTHS; do
  ID=$(sbatch --parsable <<JOB
#!/bin/bash
#SBATCH --job-name=bg-record-$MONTH
#SBATCH --partition=$PARTITION
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=480
#SBATCH --output=$BALLOONGYM_RECORDS/logs/$MONTH.out
set -euo pipefail
cd $ROOT
export BALLOONGYM_RECORDS=$BALLOONGYM_RECORDS
.venv/bin/python scripts/make_record.py --month $MONTH --workers 8
JOB
)
  IDS+=("$ID")
  echo "$MONTH: job $ID"
done

cat <<NOTE

Watch it:
    watch -n 60 'squeue -u \$USER -n $(printf 'bg-record-%s,' $MONTHS | sed 's/,$//'); echo; tail -n 2 $BALLOONGYM_RECORDS/logs/*.out'

When the jobs are gone from squeue, check every record is there:
    .venv/bin/python scripts/make_record.py --check
then:  ./run_all.sh check
NOTE
