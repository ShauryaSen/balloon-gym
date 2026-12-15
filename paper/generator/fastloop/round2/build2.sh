#!/bin/bash
# CPU: build round-2 candidates and their wind statistics. Submit from fast-round2/scripts.
#SBATCH --job-name=bg-fr2-build
#SBATCH --partition=default_partition
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=build2-%j.log
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
py=/share/dean/sps252/balloongym-transfer/venv/bin/python
R=/share/dean/sps252/balloongym-transfer/fast-round2/records
H=$HOME/balloongym-transfer
"$py" build2.py "$R"
m3() { local d=$1 p=$2; echo "$(for m in 01 04 07; do printf '%s,' "${d}/${p//MM/$m}"; done | sed 's/,$//')"; }
"$py" winds2.py winds2.json \
  "limited=$(m3 $H/records/era5_train era5_tropics_2019-MM_l18_6h.npz)" \
  "a=$(m3 $H/cbottle/tuned 2019-MM-16.npz)" \
  "b=$(m3 $H/fast1/records/b 2019-MM-16.npz)" \
  "cal=$(m3 $H/cbottle/calibrated/tuned 2019-MM-16.npz)" \
  "cal_size=$(m3 $R/cal_size 2019-MM-16.npz)" \
  "cal_b=$(m3 $R/cal_b 2019-MM-16.npz)" \
  "cal_early=$(m3 $R/cal_early 2019-MM-16.npz)" \
  "limited_early=$(m3 $R/limited_early 2019-MM-16.npz)"
