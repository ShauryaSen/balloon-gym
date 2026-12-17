#!/bin/bash
#SBATCH --job-name=era5-export
#SBATCH --partition=dean
#SBATCH --nodelist=dean-compute-02
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:40:00
#SBATCH --output=export-%j.log
set -eu
# Submit from v2/scripts. The full pool (31 GB) must live on compute-local scratch.
# sbatch transfer_records.sh
# sbatch transfer_records.sh --out /scratch/$USER/balloongym-transfer/records --split era5_pool
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$HOME/envs/cbottle/bin/python" -u "$SLURM_SUBMIT_DIR/transfer_records.py" --bands /scratch/sps252/era5_cbottle --out "$HOME/balloongym-transfer/records" "$@"
