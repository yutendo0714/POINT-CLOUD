#!/usr/bin/env bash
# (2026-12-23 0:30, ANA-0029 sections 8-9) HYB2 against HYB1 on real bytes, dev: F2's dev lattice 0255 + the dev hybrid
# octree part 0261, the 16-sector splits of the dev choice file (HB-200, lambda 45), 08 every 240th scan (every 12th
# of the file's every-20th: 17 frames), posQ 64 and 32, bytes only (the functional check decoded 4 HYB2 rows). In chunks
# of frames, HYB1 then HYB2, so that both have the same frames when it stops. My idle GPU slot until the queue's
# EXP-0266 ends (then it stops - system_real.py resumes from its outputs - and ANA-DECPROF3 runs alone: it waits for
# this session).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=2
SES='=pcc-exp-exp-0266-lat'
COMMON="--run EXP-0255 --octree outputs/runs/EXP-0261/model_final.pt --posq 64 32 \
  --dev-choice outputs/runs/ANA-HB199/sec_choice_EXP-0254_s20_lam45_fr300.json --dev-stride 12 --dev-decode 0"
for lim in 4 8 12 17; do
  for h in "" "--hyb2"; do
    tmux has-session -t "$SES" 2>/dev/null || exit 0
    python scripts/analysis/system_real.py $COMMON --dev-limit $lim $h --out outputs/runs/ANA-0029/hyb2dev${h:+_hyb2}.json \
      >> outputs/runs/ANA-0029/hyb2dev${h:+_hyb2}.log 2>&1 &
    pid=$!
    while kill -0 $pid 2>/dev/null; do
      if ! tmux has-session -t "$SES" 2>/dev/null; then
        kill $pid; wait $pid || true; date; exit 0
      fi
      sleep 20
    done
    wait $pid || true
    date
  done
done
