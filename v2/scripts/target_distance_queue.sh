#!/bin/bash
# After target_distance_check.sh and target_distance_smoke.sh pass: one GPU job per source (2 GPUs at most), then
# scoring once both succeed. TD_GRES overrides the GPU type (the GPU is a nuisance setting). Job IDs go to queue.tsv.
set -euo pipefail
cd "$(dirname "$0")/.."
gpu=(${TD_GRES:+--gres=$TD_GRES})
ble=$(sbatch --parsable "${gpu[@]}" scripts/target_distance_run.sh ble)
cb=$(sbatch --parsable "${gpu[@]}" scripts/target_distance_run.sh cbottle_calibrated)
score=$(sbatch --parsable --dependency=afterok:$ble:$cb scripts/target_distance_score.sh)
printf '%s\ttrain ble\t%s\n%s\ttrain cbottle_calibrated\t%s\n%s\tscore\n' "$ble" "${TD_GRES:-ada}" "$cb" "${TD_GRES:-ada}" "$score" | tee -a queue.tsv
