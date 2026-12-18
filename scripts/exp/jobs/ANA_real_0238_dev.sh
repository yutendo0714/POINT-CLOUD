#!/usr/bin/env bash
# 2026-12-18 (HB-170 adopted): the trained EXP-0238 (rows-above windows by decoded azimuths, untiled, geometric surprise)
# through the real codec on the GPU path - 5 dev frames (08 every 800th) x 5 rates, with and without the encoder's
# choices (HB-144), the first frame of each rate decoded and compared: the full-frame check of the decoded-window
# codec before the final round, and the choices' gain on the untiled (rate) configuration on dev.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
for mode in base free; do
  extra=""; [ $mode = free ] && extra="--free"
  python scripts/lattice/real_codec.py --run EXP-0238 --seqs 08 --stride 800 --frames 5 --posq 4 8 16 32 64 \
    --device cuda --decode-first 1 $extra --out outputs/runs/ANA-0024/real_0238_${mode}.json
done
