#!/usr/bin/env bash
# The review of 2026-12-22 (ANA-0029, sections 1 and 4), in my GPU slot after EXP-0267:
#  (1) the remaining F4 transition: the 08 pattern of ANA_verify_1221 (LLOLHOOhHL) without the keyframe at position 6,
#      so that O -> O carries the reference (the 1221 runs reset it there; 8 of the 9 transitions were covered);
#  (2) extra F2 decodes (system_real.py --pairs): the odd shard (the 1221 decode sample, i % 10 == 0, fell only on
#      shard 0), the octree-only rows (118 / 130 / 133 at posQ 64, 233 at 16), the frames with fewer than 64 lasers
#      (35, 36, 199) and odd frames with wrapped (turned) lasers at the hybrid rates - 90 rows of 26 frames;
#  (3) then the octree part's bits per level (octree_part_levels.py, 0261), as planned.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=2
while tmux has-session -t '=pcc-exp-0267' 2>/dev/null; do sleep 60; done
OUT=outputs/runs/ANA-0029
mkdir -p $OUT
date
python scripts/analysis/seq_switch_test2.py both --seq 08 --start 476 --pattern LLOLHOOhHL --posq 32 \
  --out $OUT/seqsw_08_q32_nokey > $OUT/seqsw_08_q32_nokey.log 2>&1 || echo "seqsw 08 q32 no keyframe: MISMATCH or error"
tail -3 $OUT/seqsw_08_q32_nokey.log
date
python scripts/analysis/system_real.py --run EXP-0258 --pairs outputs/runs/ANA-0026/extra_decode_pairs.json \
  --out $OUT/sysreal_extra.json > $OUT/sysreal_extra.log 2>&1 || echo "sysreal extra: error"
date
python scripts/analysis/octree_part_levels.py --weights outputs/runs/EXP-0261/model_final.pt --split 24 32 \
  --out outputs/runs/ANA-HB215/octree_part_levels_0261.json > $OUT/octlevels.log 2>&1 || echo "octlevels: error"
date
