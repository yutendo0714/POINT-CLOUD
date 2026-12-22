#!/usr/bin/env bash
# (2026-12-22, prepared - not launched; ANA-0029 section 4) The current F4's inter octree recipe (0203: AnyPcc + cone
# 512 + the previous scan with both cues, whole scans, 10,000 steps) trained on the dev sequences only (00-07, 09, 10):
# the fair "current" octree for the F4 dev measurement, since 0203 itself was trained on 00-10 with 08. Needed only if
# the F4 dev system comparison is run with the hybrid (decided after EXP-0267). My GPU slot, ~4 h, ~3.4 GB.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=3
python scripts/anypcc/finetune.py --exp-id EXP-0275 --cone --cone-max-mm 512 --prev both --crop 0.5 --amp --steps 10000 \
  --seqs dev_train
