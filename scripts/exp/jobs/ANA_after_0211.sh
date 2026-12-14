#!/usr/bin/env bash
# After EXP-0211 (2026-12-14, HB-158): the ray mode with the model trained for the 2 cm objective on the same 45 test
# frames as 0192 / 0206 (every 500th scan of 11-21; real coder; the first frame of each part decoded and checked).
set -e
for part in "11 12 13 14 15" "16 17 18 19 20 21"; do
  tag=$(echo $part | cut -c1-2)
  nice -n 19 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/analysis/spindle_protocol.py --run EXP-0211 \
      --seqs $part --stride 500 --posq 16 --skip-est --roundtrip 1000 --decode-first 1 --device cpu --ray-tau 0.02 \
      --out outputs/runs/HB-122/ray45v3_0211_${tag}.json &
done
wait
