#!/usr/bin/env bash
# HB-205 first pass (2026-12-20, CPU): the phase's share of the cut chains' cost - the hybrid's restarted rows (0254 on
# HB-200's lambda-45 choices, the lattice returns' predicted azimuths from the whole frame: phfull, or for the first 8
# returns of each restart: phrs8) and the tiles (0255: the uncut context's phase). After HB-203's first pass (CPU).
set -e
cd /workspace/POINT-CLOUD
while [ ! -f outputs/logs/analysis/hb203_fill_20261220_040918.status ]; do sleep 60; done
source env/activate.sh
export OMP_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=
date
nice -n 19 python scripts/analysis/hb203_fill_firstpass.py --posq 32 64 --every 4 --modes phfull phrs8 --out-tag _phase
date
nice -n 19 python scripts/analysis/hb205_phase_firstpass.py --run EXP-0255 --config EXP-0255_lattice_dev_fast_intra_msg_hoff.yaml \
  --stride 40 --limit 20 --posq 4 16 64
date
