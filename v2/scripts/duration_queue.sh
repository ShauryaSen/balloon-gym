#!/bin/bash
# After duration_check.sh and duration_smoke.sh pass: 5 paired training runs (at most 3 at once), then scoring once
# all five succeed. Job IDs are appended to queue.tsv.
set -euo pipefail
cd "$(dirname "$0")/.."
train=$(sbatch --parsable --array=1-5%3 scripts/duration_run.sh)
score=$(sbatch --parsable --dependency=afterok:$train scripts/duration_score.sh)
printf '%s\ttrain\n%s\tscore\n' "$train" "$score" | tee -a queue.tsv
