#!/bin/bash
# Wind-structure statistics for the five training sources. CPU only.
#   compute: sbatch run.sh compute   (must run on dean-compute-02: the ERA5 archive pool is on its local /scratch)
#   report:  bash run.sh report      (login node; reads only the caches)
# Rerunning compute skips records already cached, so it picks up cBottle January and April once exported.
#SBATCH --job-name=gen-stats
#SBATCH --partition=dean
#SBATCH --nodelist=dean-compute-02
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/compute-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
here=${GEN_STATS:-$HOME/gen-stats}
py=${GEN_PY:-$HOME/envs/cbottle/bin/python}
root=${BG_ROOT:-$HOME/balloongym-transfer}
pool=${BG_POOL:-/scratch/sps252/balloongym-transfer/records/era5_pool}
cd "$here"
case "${1:?compute or report}" in
  compute)
    records=("$root"/records/era5_val/era5_tropics_2021-*_l18_6h.npz
             "$root"/records/era5_train/era5_tropics_2019-*_l18_6h.npz
             "$root"/records/gp/2019-{01,04,07}-16.npz)
    for arm in original tuned; do
      for d in 2019-01-16 2019-04-16 2019-07-16; do
        f="$root/cbottle/$arm/$d.npz"
        if [ -f "$f" ]; then records+=("$f"); else echo "not yet exported: $f"; fi
      done
    done
    if [ -d "$pool" ]; then
      mapfile -t archive < <("$py" stats.py pool "$pool")
      records+=("${archive[@]}")
    else
      echo "archive pool not visible here ($pool); archive rows will be missing"
    fi
    "$py" stats.py compute --cache cache --workers "${SLURM_CPUS_PER_TASK:-4}" "${records[@]}";;
  report)
    "$py" stats.py report --cache cache --out out --boot 1000;;
  *) exit 2;;
esac
