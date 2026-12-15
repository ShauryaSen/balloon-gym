#!/bin/bash
# Queue the fleet-task transfer once from the frozen directory: both tasks, all five sources, seeds 1 to 5, the scoring of
# each source and the drift and steer baselines. It writes fleet-queue.tsv. Check the cluster queue and
# paper/EXPERIMENTS.md first.
#
#   scripts/transfer_fleet_queue.sh [AFTER_JOB_ID]
#
# AFTER_JOB_ID, if given, makes every job wait for that job to end in any state (for example the last station-keeping
# scoring job), so this experiment does not compete with it. The defaults run on CPU (BG_DEVICE=cpu, 8 cores
# each). BG_AT_ONCE seeds of each (task, source) run at once. BG_ITERATIONS sets the budget and must match
# transfer_fleet_score.sh's. BG_SBATCH adds sbatch options to every training job except archive's, whose pool is only
# on compute-02 scratch, e.g. to use idle Ada GPUs on the shared gpu partition (preemptible on lab-owned nodes):
#   BG_DEVICE=gpu BG_PYTHON=/share/dean/sps252/balloongym-transfer/venv/bin/python \
#     BG_SBATCH="-p gpu --nodelist=cdses-compute-01" scripts/transfer_fleet_queue.sh
set -euo pipefail
after=${1:-}
[[ -z $after || $after =~ ^[0-9]+$ ]]
tasks=${BG_TASKS:-"area targets"}
sources=${BG_SOURCES:-"limited gp archive tuned original"}
at_once=${BG_AT_ONCE:-5}
export BG_DEVICE=${BG_DEVICE:-cpu} BG_ITERATIONS=${BG_ITERATIONS:-2000}
extra=()
if [[ $BG_DEVICE = gpu ]]; then extra=(--gres=gpu:nvidia_rtx_6000_ada_generation:1); fi
place=(${BG_SBATCH-})
wait_for=()
if [[ -n $after ]]; then wait_for=(--dependency="afterany:$after"); fi
set -C
exec 3>fleet-queue.tsv
submit() {
  local label=$1 id
  shift
  id=$(sbatch --parsable --kill-on-invalid-dep=yes --export=ALL -J "bg-fl-$label" "$@")
  id=${id%%;*}
  printf '%s\t%s\n' "$label" "$id" >&3
  echo "$id"
}
for task in $tasks; do
  submit "$task-baselines" ${wait_for[@]+"${wait_for[@]}"} scripts/transfer_fleet_score.sh "$task" baselines >/dev/null
  for arm in $sources; do
    here=()
    if [[ $arm != archive ]]; then here=(${place[@]+"${place[@]}"}); fi
    id=$(submit "$task-$arm" --array=1-5%"$at_once" ${wait_for[@]+"${wait_for[@]}"} ${extra[@]+"${extra[@]}"} ${here[@]+"${here[@]}"} \
      scripts/transfer_fleet_run.sh "$task" "$arm")
    submit "$task-$arm-test" --dependency="afterok:$id" scripts/transfer_fleet_score.sh "$task" "$arm" >/dev/null
  done
done
cat fleet-queue.tsv
