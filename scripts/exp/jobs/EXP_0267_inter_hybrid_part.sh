#!/usr/bin/env bash
# (2026-12-22) The inter hybrid's octree part tuned to its role, as 0261 did for the intra one: AnyPcc + cone 512 + the
# previous scan with both cues (0203's form), fine-tuned from the official weights on the hybrid's octree part (each
# step's split drawn from the dev choices' distribution, posQ 32 / 64), 10,000 steps on 00-07, 09, 10 - the control
# planned for HB-207's inter pair (without the lattice part's pathway; HB-207 itself was not adopted). The intra analogue
# 0261 beat 0202 on the hybrid's octree part by 2.05 / 0.92% (and 1.96-2.06 / 0.77-0.80% on three disjoint dev sets).
# Then the dev evaluation against 0203 (trained on 00-10 with 08: favours 0203) on the decision set and the three
# disjoint sets. My GPU slot after the F2 real-byte job (pcc-ana-verify1221); ~3.4 GB next to the queue's training.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=3
while tmux has-session -t '=pcc-ana-verify1221' 2>/dev/null; do sleep 60; done
date
python scripts/anypcc/finetune.py --exp-id EXP-0267 --cone --cone-max-mm 512 --crop 1.0 --seqs dev_train \
  --posq-list 32,64 --hybrid-part --steps 10000 --seed 0 --prev both
for o in 0 1 2 3; do
  python scripts/analysis/hb207_eval.py --model 0203=outputs/runs/EXP-0203/model_final.pt:inter \
    ctl_i=outputs/runs/EXP-0267/model_final.pt:inter --ref 0203 --offset $o --tag _0267_o$o
done
date
