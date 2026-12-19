#!/bin/bash
#SBATCH --job-name=bg-td1-check
#SBATCH --partition=default_partition
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/check-%j.log
# Gate 1 (CPU): the new tests and fleet3's own fleet tests in this snapshot.
set -euo pipefail
source scripts/target_distance_common.sh
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
"$py" -m pytest -q -x tests/test_target_distance.py tests/test_transfer_fleet.py
echo check-ok
