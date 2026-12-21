#!/usr/bin/env bash
# (2026-12-21, the review of 12-21, ANA-0026 sections 4.1 / 4.2) my GPU slot after HB-207's pair (pcc-exp-hb207) and
# after the decode times measured alone on the GPU (ANA-DECPROF2-lat, queued after 0263):
#   0. HB-207's real-coder check (3 frames x 2 rates);
#   1. the continuous decoding of the current system (seq_switch_test2.py: F4 0260 + the inter octree 0203 + HYB1):
#      08 / 000476-485 at posQ 32, L L O L H O O h H L (all 9 transitions of L / O / H; 000480's dev split turns
#      lasers 40-47), a keyframe at 6 and a second decoder resuming there; 01 / 000554-560 at posQ 64 with two
#      frames of 63 lasers (L and H on them);
#   2. F2 (0258) written for real on all 413 test frames x 5 rates with the system's chosen coder per frame
#      (system_real.py, the choice of final_tables --hyb-exact), a 1-in-10 sample decoded; first one frame as a smoke.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=2
OUT=outputs/runs/ANA-0026
mkdir -p $OUT
while tmux has-session -t '=pcc-exp-hb207' 2>/dev/null; do sleep 60; done
while ! grep -qx "ANA-DECPROF2-lat" scripts/exp/jobs_2026-12-17.txt.started 2>/dev/null; do sleep 120; done
sleep 120
while tmux ls 2>/dev/null | grep -qi "decprof2"; do sleep 60; done
date
# HB-207's real-coder check (criterion (c) of EXP-0261-0262; cheap, run whatever (a) / (b) say)
python scripts/analysis/hb207_real.py --weights outputs/runs/EXP-0262/model_final.pt --frames 3 \
  > $OUT/hb207_real.log 2>&1 || echo "hb207 real: error"
python scripts/analysis/seq_switch_test2.py both --seq 08 --start 476 --pattern LLOLHOOhHL --keyframes 6 --posq 32 \
  --out $OUT/seqsw_08_q32 > $OUT/seqsw_08_q32.log 2>&1 || echo "seqsw 08 q32: MISMATCH or error"
python scripts/analysis/seq_switch_test2.py decode --from 6 --out $OUT/seqsw_08_q32 > $OUT/seqsw_08_q32_from6.log 2>&1 \
  || echo "seqsw 08 q32 resume: MISMATCH or error"
python scripts/analysis/seq_switch_test2.py both --seq 01 --start 554 --pattern LHOLHhL --posq 64 \
  --out $OUT/seqsw_01_q64 > $OUT/seqsw_01_q64.log 2>&1 || echo "seqsw 01 q64: MISMATCH or error"
date
python scripts/analysis/system_real.py --run EXP-0258 --limit 1 --out $OUT/sysreal_smoke.json > $OUT/sysreal_smoke.log 2>&1
for i in 0 1; do
  python scripts/analysis/system_real.py --run EXP-0258 --shard $i --shards 2 --out $OUT/sysreal_EXP-0258_s${i}of2.json \
    > $OUT/sysreal_EXP-0258_s${i}.log 2>&1 &
done
wait
date
