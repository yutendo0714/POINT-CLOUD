#!/usr/bin/env bash
# (2026-12-22, ANA-0029 / EXP-0261-0262) The next final round's hybrid octree parts, trained once on 00-10 (the test
# protocol, ADR-0018) with the recipes adopted on dev:
#   EXP-0280 = 0261's recipe (intra: AnyPcc + cone 512, the hybrid's octree part, posQ 32 / 64, 10,000 steps) -> F1 / F2;
#   EXP-0281 = 0267's recipe (+ the previous scan with both cues) -> F3 / F4.
# Not evaluated on test here (the round's tables use them once). My GPU slot, after pcc-ana-f4dev and after the GPU-alone
# ANA-DECPROF3 (its last output), ~4 h each.
# (2026-12-22 22:40) runs as session pcc-ana-chain0280, outside the queue's pcc-exp-* count: as pcc-exp-0280 it blocked
# the queue's "-lat" job ANA-DECPROF3 (which starts only when no pcc-exp-* session runs) while waiting for its output - a
# deadlock. Now the short checks run right after pcc-ana-f4dev, then a flag file lets ANA-DECPROF3 start (it waits for
# the flag while this session runs), and the two fine-tunings wait for ANA-DECPROF3 to end (the GPU-alone timing) and
# for the queue's next lattice run to start first (up to 15 min; 0271 + 0267 together peaked at 12.3 GB on 12-22).
# (2026-12-23 01:50) relaunched after the short checks (their flag file exists, so they are skipped): the queue's
# EXP-0282 (HB-214, the 1024-wide lattice model, ~14-15 GB alone by estimate) runs first after ANA-DECPROF3, so each
# fine-tuning now waits for GPU memory (gpu_wait): no GPU-alone timing job (pcc-exp-ana-*-lat) runs, the queue's lattice
# run has run 10 min (its memory allocated; after one ends, up to 15 min for the next to start), and >= 6500 MB are
# free (0267 took ~4.9 GB next to 0244 on 12-22, 15.4 GB in all).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=3
FLAG=outputs/runs/ANA-0029/chain0280_short_done.flag
if [ ! -f $FLAG ]; then
while tmux has-session -t '=pcc-ana-f4dev' 2>/dev/null; do sleep 120; done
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
# (2026-12-22 20h) a smoke test of system_real.py's inter path (F4 = 0260 + the octree 0203 with --prev both; ANA-0029:
# F4 on real bytes like F2) on 6 rows of the round-2 test table, with the table's own choices (no new selection):
# lattice (a scan without a previous one, and 11/000500), hyb16, hyb1, the one octree-only row; all decoded. The lattice
# rows' bytes are compared with EXP-0260/real_final_s*.json and the 16-sector row of 11/000500 with
# ANA-HB199/real_hybrid_final_EXP-0260.json (the same encoder and choices)
python scripts/analysis/system_real.py --run EXP-0260 --octree outputs/runs/EXP-0203/model_final.pt --prev both \
  --pairs outputs/runs/ANA-0029/f4_smoke_pairs.json --out outputs/runs/ANA-0029/f4_smoke.json \
  > outputs/runs/ANA-0029/f4_smoke.log 2>&1 || echo "f4 smoke: error"
date
# (2026-12-22 20:30) does a lattice stream decode on the other device? (cross_device_check.py; on the CPU the AVX2 and the
# non-AVX kernels already gave the same bytes and a lossless cross decode) 0258, 08 / 002000, the top 16 lasers, posQ 16
# and 4: encode on the GPU and decode on the CPU, encode on the CPU and decode on the GPU, compare the two streams
XD=outputs/runs/ANA-0029/xdev
mkdir -p $XD
for q in 16 4; do
  python scripts/analysis/cross_device_check.py enc --device cuda --posq $q --stream $XD/gpu_q$q.bin >> $XD/xdev.log 2>&1 || true
  CUDA_VISIBLE_DEVICES= python scripts/analysis/cross_device_check.py dec --device cpu --posq $q --stream $XD/gpu_q$q.bin >> $XD/xdev.log 2>&1 || true
  CUDA_VISIBLE_DEVICES= python scripts/analysis/cross_device_check.py enc --device cpu --posq $q --stream $XD/cpu_q$q.bin >> $XD/xdev.log 2>&1 || true
  python scripts/analysis/cross_device_check.py dec --device cuda --posq $q --stream $XD/cpu_q$q.bin >> $XD/xdev.log 2>&1 || true
  cmp -s $XD/gpu_q$q.bin $XD/cpu_q$q.bin && echo "posQ $q: GPU and CPU streams identical" >> $XD/xdev.log \
    || echo "posQ $q: GPU and CPU streams differ" >> $XD/xdev.log
done
date
touch $FLAG
fi
# the GPU-alone ANA-DECPROF3 first (its last output and its session gone), then let the queue's next lattice run allocate
while [ ! -f outputs/runs/ANA-0024/prof3_decode_EXP-0260_21.json ] || tmux has-session -t '=pcc-exp-ana-decprof3-lat' 2>/dev/null; do
  sleep 120
done
gpu_wait() {   # $1: MB of free GPU memory needed
  local idle=0 s age free
  while true; do
    if tmux ls 2>/dev/null | grep -q '^pcc-exp-ana-[a-z0-9-]*-lat:'; then sleep 120; continue; fi
    s=$(tmux ls -F '#{session_name} #{session_created}' 2>/dev/null | grep -v '^pcc-exp-ana-' | grep -E '^pcc-exp-[a-z0-9-]*-lat ' | head -1)
    if [ -n "$s" ]; then
      idle=0
      age=$(( $(date +%s) - ${s##* } ))
      if [ "$age" -lt 600 ]; then sleep 60; continue; fi
    elif [ "$idle" -lt 15 ]; then
      idle=$((idle + 1)); sleep 60; continue
    fi
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${free:-0}" -ge "$1" ]; then echo "$(date) GPU free $free MB (${s:-no queue lattice run}) - start"; return 0; fi
    sleep 120
  done
}
COMMON="--cone --cone-max-mm 512 --crop 1.0 --seqs train --posq-list 32,64 --hybrid-part --steps 10000 --seed 0"
gpu_wait 6500
python scripts/anypcc/finetune.py --exp-id EXP-0280 $COMMON
date
gpu_wait 6500
python scripts/anypcc/finetune.py --exp-id EXP-0281 $COMMON --prev both
date
