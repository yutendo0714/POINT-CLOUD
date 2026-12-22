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
# (2026-12-22 19h) first a short functional check of the HYB2 container in system_real.py on dev frames (ANA-0029): 2
# frames of the dev split file x posQ 32 / 64, HYB1 and HYB2, all decoded (F2's dev model 0255, the dev octree 0261)
for h in "" "--hyb2"; do
  python scripts/analysis/system_real.py --run EXP-0255 --octree outputs/runs/EXP-0261/model_final.pt --posq 32 64 \
    --dev-choice outputs/runs/ANA-HB199/sec_choice_EXP-0254_s20_lam45_fr300.json --dev-limit 2 $h \
    --out outputs/runs/ANA-0029/hyb2check${h:+_hyb2}.json > outputs/runs/ANA-0029/hyb2check${h:+_hyb2}.log 2>&1 \
    || echo "hyb2 check ${h}: error"
done
date
COMMON="--cone --cone-max-mm 512 --crop 1.0 --seqs train --posq-list 32,64 --hybrid-part --steps 10000 --seed 0"
python scripts/anypcc/finetune.py --exp-id EXP-0280 $COMMON
date
python scripts/anypcc/finetune.py --exp-id EXP-0281 $COMMON --prev both
date
