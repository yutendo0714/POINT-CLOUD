#!/usr/bin/env bash
# 2026-12-09: when EXP-0169's session ends, run the test-frame evaluations in one GPU session (pcc-exp-testevals; the
# queue counts it as a GPU job, so 0166 starts after it):
#   EXP-0170: AnyPcc's official KITTI checkpoint (real bitstreams), 413 test frames (11-21 every 50th), 5 rates
#   EXP-0171: A (EXP-0002, trained on dev 00-07/09/10) on the same frames (estimated rate)
#   EXP-0172: EXP-0165 (A + cone + ray prior, dev-trained) on the same frames (estimated rate)
cd /workspace/POINT-CLOUD
until ! tmux ls 2>/dev/null | grep -q '^pcc-exp-exp-0169'; do sleep 10; done
scripts/tmux/launch.sh pcc-exp-testevals "outputs/logs/exp/EXP-0170-0172_$(date +%Y%m%d_%H%M%S).log" bash -c \
  "source env/activate.sh && python scripts/eval/anypcc_eval.py --exp-id EXP-0170 --seqs test --stride 50 --posq 4 8 16 32 64 --check 5 --tag test413; \
   python scripts/eval/eval_rate.py --exp-id EXP-0171 --run EXP-0002 --seqs test --stride 50; \
   python scripts/eval/eval_rate.py --exp-id EXP-0172 --run EXP-0165 --seqs test --stride 50"
