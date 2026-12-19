#!/bin/bash
#SBATCH --job-name=bg-duration-check
#SBATCH --partition=default_partition,dean
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/check-%j.log
# Gate 1 (CPU, deterministic): unit tests, then on matched2's real records the unpaired trainer equals
# transfer_local's bit for bit for both arms and the paired run keeps every duration, patch and end equal.
set -euo pipefail
py=/share/dean/sps252/balloongym-transfer/venv/bin/python
bulk=/share/dean/sps252/balloongym-transfer
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
sha256sum -c --quiet SHA256SUMS
"$py" -m pytest -q -p no:cacheprovider tests/test_duration.py
"$py" scripts/duration.py check --data "$bulk/matched2/records" --steps 40 --report "scores/check-${SLURM_JOB_ID:-local}.json"
echo check-ok
