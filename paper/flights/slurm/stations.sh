#!/bin/bash
#SBATCH -J loon1-stn
#SBATCH -p default_partition
#SBATCH -c 2
#SBATCH --mem=24G
#SBATCH -t 2:00:00
#SBATCH --requeue
#SBATCH -o /share/dean/sps252/balloongym-transfer/loon1/logs/stn-%j.log
cd /share/dean/sps252/balloongym-transfer/loon1
/share/dean/sps252/balloongym-transfer/venv/bin/python code/stations.py work/rows.npz /share/dean/sps252/balloongym-transfer/v2/era5_pool work/stations.json 2>&1 | grep -v -i cuda | tail -30
sha256sum work/stations.json
