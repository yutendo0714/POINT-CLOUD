#!/usr/bin/env bash
# (2026-12-22, ANA-0029 / EXP-0261-0262) The next final round's hybrid octree parts, trained once on 00-10 (the test
# protocol, ADR-0018) with the recipes adopted on dev:
#   EXP-0280 = 0261's recipe (intra: AnyPcc + cone 512, the hybrid's octree part, posQ 32 / 64, 10,000 steps) -> F1 / F2;
#   EXP-0281 = 0267's recipe (+ the previous scan with both cues) -> F3 / F4.
# Not evaluated on test here (the round's tables use them once). My GPU slot, after pcc-ana-f4dev and after the GPU-alone
# ANA-DECPROF3 (its last output), ~4 h each.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=3
while tmux has-session -t '=pcc-ana-f4dev' 2>/dev/null || [ ! -f outputs/runs/ANA-0024/prof3_decode_EXP-0260_21.json ]; do
  sleep 120
done
date
COMMON="--cone --cone-max-mm 512 --crop 1.0 --seqs train --posq-list 32,64 --hybrid-part --steps 10000 --seed 0"
python scripts/anypcc/finetune.py --exp-id EXP-0280 $COMMON
date
python scripts/anypcc/finetune.py --exp-id EXP-0281 $COMMON --prev both
date
