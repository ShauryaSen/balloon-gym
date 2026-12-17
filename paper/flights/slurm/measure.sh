#!/bin/bash
#SBATCH -J loon1-meas
#SBATCH -p default_partition
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH --requeue
#SBATCH --array=0-25
#SBATCH -o /share/dean/sps252/balloongym-transfer/loon1/logs/meas-%A_%a.log
set -e
cd /share/dean/sps252/balloongym-transfer/loon1
export PYTHONPATH=pylib OMP_NUM_THREADS=4
i0=$((SLURM_ARRAY_TASK_ID*12)); i1=$((i0+12)); [ $i1 -gt 312 ] && i1=312
/share/dean/sps252/balloongym-transfer/venv/bin/python code/measure.py work/rows.npz /share/dean/sps252/balloongym-transfer/v2/era5_pool work/parts --windows $i0:$i1 2>&1 | grep -v -i "cuda\|jax_plugins\|xla_bridge\|plugin_module\|_check_cuda\|range(cuda\|\^\^"
