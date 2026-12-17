#!/bin/bash
#SBATCH -J loon1-arco
#SBATCH -p default_partition
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 6:00:00
#SBATCH --requeue
#SBATCH --array=250,251,299,310
#SBATCH -o /share/dean/sps252/balloongym-transfer/loon1/logs/arco-%A_%a.log
set -e
cd /share/dean/sps252/balloongym-transfer/loon1
venv-arco/bin/python code/arco_check.py work/parts $SLURM_ARRAY_TASK_ID work/arco
