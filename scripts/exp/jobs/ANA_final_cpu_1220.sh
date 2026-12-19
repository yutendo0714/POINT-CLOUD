#!/usr/bin/env bash
# The final round (2026-12-20): the untiled finals' real bytes on the CPU (as scripts/exp/jobs/ANA_final_round_1220.sh 3a,
# split out so that the CPU measurement starts as each checkpoint appears while the queue trains the next final):
# every 1000th of 11-21 (<= 2 per sequence), 5 rates, the encoder's choices + edge + compact header, 3 shards, each
# rate's first frame per shard decoded. CPU only.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
KW='{"lat_edge":true,"hdr_table":"kitti_hdl64_h026"}'
ready() { [ -f outputs/runs/$1/eval_final.json ] && [ -f outputs/runs/$1/ckpt_final.pt ]; }
CPU_SHARDS=("11 12 13 14" "15 16 17 18" "19 20 21")
for r in EXP-0257 EXP-0259; do
  while ! ready $r; do sleep 300; done
  date; echo "== $r"
  pids=()
  for i in 0 1 2; do
    CUDA_VISIBLE_DEVICES= nice -n 19 python scripts/lattice/real_codec.py --run $r --seqs ${CPU_SHARDS[$i]} --stride 1000 --frames 2 \
      --posq 4 8 16 32 64 --device cpu --free --decode-first 1 --kw "$KW" --out outputs/runs/$r/real_final_s$i.json \
      > outputs/runs/$r/real_final_s$i.log 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
done
date
