#!/usr/bin/env bash
# HB-176 dev decision (2026-12-18, ANA-0024 section 4.10; ADR-0018): the real codec's lateral escape from the model's
# edge classes (lat_edge, codec only - the same models) against the current escape (one adaptive rate), real bytes on
# dev frames (08, every 800th), each stream of the first frame per rate decoded and compared. The tiled F2 dev 0236 on
# 5 frames x 5 rates (lead 6), the untiled 0238 on 3 frames x posQ 4 / 16 / 64 (its GPU encode takes ~4 min / frame).
# After the KITTI-360 octree run (one GPU job next to the training queue).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
while tmux has-session -t pcc-ana-octk360 2>/dev/null; do sleep 60; done
while [ ! -f outputs/runs/EXP-0236/ckpt_final.pt ]; do sleep 120; done
for v in base edge; do
  extra=""; [ $v = edge ] && extra='--kw {"lat_edge":true}'
  python scripts/lattice/real_codec.py --run EXP-0236 --seqs 08 --stride 800 --frames 5 --posq 4 8 16 32 64 --lead 6 \
    --device cuda --decode-first 1 $extra --out outputs/runs/ANA-0024/hb176_dev_0236_${v}.json
done
for v in base edge; do
  extra=""; [ $v = edge ] && extra='--kw {"lat_edge":true}'
  python scripts/lattice/real_codec.py --run EXP-0238 --seqs 08 --stride 800 --frames 3 --posq 4 16 64 \
    --device cuda --decode-first 1 $extra --out outputs/runs/ANA-0024/hb176_dev_0238_${v}.json
done
