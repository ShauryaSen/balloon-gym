#!/bin/bash
#SBATCH -J loon1-dl
#SBATCH -p default_partition
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 4:00:00
#SBATCH -o /share/dean/sps252/balloongym-transfer/loon1/logs/dl-%j.log
set -e
cd /share/dean/sps252/balloongym-transfer/loon1
/share/dean/sps252/balloongym-transfer/venv/bin/python -m pip install --quiet --target pylib pandas==2.2.3 2>&1 | tail -3 || true
for f in 2011-2014 2015-2016 2017Q1 2017Q2 2017Q3 2017Q4 2018Q1 2018Q2 2018Q3 2018Q4 2019Q1 2019Q2 2019Q3 2019Q4; do
  out=raw/loon-flights-$f.csv.gz
  [ -s $out.done ] && continue
  curl -sSfL -A "research-client" --retry 5 -C - -o $out "https://zenodo.org/records/5119968/files/loon-flights-$f.csv.gz?download=1"
  sha256sum $out > $out.done; cat $out.done
done
curl -sSfL -A research-client -o raw/README.pdf "https://zenodo.org/records/5119968/files/README.pdf?download=1"
ls -la raw; du -sh raw
