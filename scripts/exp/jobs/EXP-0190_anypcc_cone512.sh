#!/usr/bin/env bash
# EXP-0190 (2026-12-10): AnyPcc + cone with the cone features up to 512 mm nodes (EXP-0184: up to 128 mm, as b >= 11 on
# ELiC - at posQ 64 that is only the finest level). Proxy on 08 (posQ 64, crude intra context): the cone gap still
# carries -6.8% of the children's entropy at 256 mm nodes and -3.4% at 512 mm (-10.8% at 128 mm). Same fine-tuning as
# EXP-0184 (official weights, 5,000 steps, half scans, fp16, seed 0); then the estimate on the 413 test frames.
set -e
python scripts/anypcc/finetune.py --exp-id EXP-0183c --check-only
python scripts/anypcc/finetune.py --exp-id EXP-0190 --cone --cone-max-mm 512 --crop 0.5 --amp --steps 5000
python scripts/anypcc/eval_est.py --exp-id EXP-0190e --weights outputs/runs/EXP-0190/model_final.pt --cone --cone-max-mm 512
