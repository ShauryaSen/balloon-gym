#!/bin/bash
#SBATCH --job-name=bg-gp
#SBATCH --partition=dean
#SBATCH --nodelist=dean-compute-02
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=gp-%j.log
set -euo pipefail
export PYTHONPATH="$PWD" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
root="$HOME/balloongym-transfer/records"
for m in 07 01 04; do
  /scratch/sps252/balloongym-venv/bin/python scripts/transfer_gp.py "$root/era5_train/era5_tropics_2019-${m}_l18_6h.npz" "$root/gp/2019-${m}-16.npz" --seed "2019$m"
done
