#!/usr/bin/env bash
# 2026-12-18 (ANA-0024 check C): the encoder's symbol choices (HB-144, free; the decoder unchanged) on the tiled dev
# models of the final speed configurations - 0217 (intra, sectors 8 + bands 8) and 0222 (inter, the same tiles) - real
# bitstreams on the GPU path with and without the choices, 5 dev frames (08 every 800th) x 5 rates, the first frame
# of each rate decoded. Decides on dev whether the final real-byte table uses the choices (ADR-0018).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
while tmux has-session -t pcc-ana-rowkeydev 2>/dev/null || tmux has-session -t pcc-ana-octinter 2>/dev/null; do sleep 60; done
for r in EXP-0217 EXP-0222; do
  for mode in base free; do
    extra=""; [ $mode = free ] && extra="--free"
    python scripts/lattice/real_codec.py --run $r --seqs 08 --stride 800 --frames 5 --posq 4 8 16 32 64 --lead 6 \
      --device cuda --decode-first 1 $extra --out outputs/runs/ANA-0024/free_dev_${r}_${mode}.json
  done
done
