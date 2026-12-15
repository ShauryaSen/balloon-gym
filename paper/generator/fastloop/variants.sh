#!/bin/bash
# Build fast-loop weather variants and their column statistics on CPU. Runs on dean-compute-02 (the ERA5 archive
# pool is on its local /scratch). Submit from ~/balloongym-transfer/fast1/fastloop: sbatch variants.sh [--blend ..]
#SBATCH --job-name=bg-fast-var
#SBATCH --partition=dean
#SBATCH --nodelist=dean-compute-02
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=variants-%j.log
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
py=${GEN_PY:-$HOME/envs/cbottle/bin/python}
root=$HOME/balloongym-transfer
"$py" variants.py build "$root/fast1/records" "$@"
recs=("$root"/records/era5_train/era5_tropics_2019-{01,04,07}_l18_6h.npz "$root"/records/gp/2019-{01,04,07}-16.npz)
for f in "$root"/cbottle/tuned/2019-*-16.npz "$root"/fast1/records/*/2019-*-16.npz; do recs+=("$f"); done
"$py" variants.py stats colstats.json "${recs[@]}"
