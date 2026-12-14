#!/bin/bash
#SBATCH --job-name=bg-matched-smoke
#SBATCH --partition=dean
#SBATCH --nodelist=dean-compute-02
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=smoke-%j.log
# Build the matched set once from the real records, 20 training steps per arm on the CPU, then the pair checks.
# Submit from a frozen copy of v2: sbatch scripts/transfer_matched_smoke.sh
set -euo pipefail
root=${BG_ROOT:-$HOME/balloongym-transfer}
py=${BG_PYTHON:-/scratch/sps252/balloongym-venv/bin/python}
bulk=${BG_BULK:-/scratch/sps252/balloongym-transfer/$(basename "$PWD")}
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
era=("$root"/records/era5_train/era5_tropics_2019-{01,04,07}_l18_6h.npz)
valid=("$root"/records/era5_val/*.npz)
test "${#valid[@]}" -eq 12
test -f "$root/records/era5_test_coarse/manifest.json"
data="$bulk/records"

"$py" scripts/transfer_matched.py build --ble "$root/records/ble_train_324/manifest.json" --era5 "${era[@]}" --out "$data"
smoke="$PWD/runs/smoke-${SLURM_JOB_ID:-local}"
for arm in ble era5; do
  "$py" scripts/transfer_matched.py train --data "$data" --source "$arm" --valid "${valid[@]}" --seed 1 \
    --steps 20 --chunk 20 --eval-every 20 --valid-missions 12 --out "$smoke/$arm"
done
cp "$data/manifest.json" "$smoke/build.json"
"$py" scripts/transfer_matched_check.py --data "$data" --ble-run "$smoke/ble" --era5-run "$smoke/era5"
