#!/bin/bash
#SBATCH -J loon1-prep
#SBATCH -p default_partition
#SBATCH -c 2
#SBATCH --mem=64G
#SBATCH -t 6:00:00
#SBATCH --requeue
#SBATCH -o /share/dean/sps252/balloongym-transfer/loon1/logs/prep-%j.log
set -e
cd /share/dean/sps252/balloongym-transfer/loon1
[ -s work/rows.npz ] && { echo exists; exit 0; }
PYTHONPATH=pylib /share/dean/sps252/balloongym-transfer/venv/bin/python code/prepare.py raw work/rows.tmp.npz
mv work/rows.tmp.npz work/rows.npz
sha256sum work/rows.npz
