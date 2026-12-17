#!/bin/bash
#SBATCH -J loon1-smoke
#SBATCH -p default_partition
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 2:00:00
#SBATCH -o /share/dean/sps252/balloongym-transfer/loon1/logs/smoke-%j.log
set -e
cd /share/dean/sps252/balloongym-transfer/loon1
export PYTHONPATH=pylib XLA_FLAGS=--xla_cpu_multi_thread_eigen=false OMP_NUM_THREADS=4
PY=/share/dean/sps252/balloongym-transfer/venv/bin/python
[ -s smoke/rows.npz ] || $PY code/prepare.py smoke/raw smoke/rows.npz
ls /share/dean/sps252/balloongym-transfer/v2/era5_pool | grep -n 2016-0[67] 
$PY code/measure.py smoke/rows.npz /share/dean/sps252/balloongym-transfer/v2/era5_pool smoke/parts --windows 230:234
$PY code/summarize.py smoke/parts smoke/rows.npz smoke/flights.json
