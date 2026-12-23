#!/usr/bin/env bash
# EXP-0286 (HB-221, 2026-12-23): the current encoder (A: --free) against the canonical renormalisation (B: --free +
# lat_canon) with F2's dev model 0255 on 6 dev frames of 08 (every 700th) x 5 rates, real bytes on the CPU (1 thread
# each, nice 19); B decodes each rate's first frame. The criteria were fixed before in the EXP-0286 doc. Three sessions
# (rates split so that they take about the same time); my CPU slots, next to the queue's training.
cd /workspace/POINT-CLOUD
KWA='{"lat_edge":true,"hdr_table":"kitti_hdl64_h026","sectors":8,"bands":[8,16,24,32,40,48,56]}'
KWB='{"lat_edge":true,"lat_canon":true,"hdr_table":"kitti_hdl64_h026","sectors":8,"bands":[8,16,24,32,40,48,56]}'
OUT=outputs/runs/EXP-0286
mkdir -p $OUT
ts=$(date +%Y%m%d_%H%M%S)
i=0
for Q in "4" "8 16" "32 64"; do
  i=$((i + 1))
  tag=q${Q// /_}
  scripts/tmux/launch.sh pcc-ana-canonreal$i outputs/logs/analysis/exp0286_${tag}_${ts}.log bash -c "
    source env/activate.sh && export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    common='--run EXP-0255 --seqs 08 --frames 6 --stride 700 --offset 0 --posq $Q --free --device cpu'
    nice -n 19 python scripts/lattice/real_codec.py \$common --kw '$KWA' --decode-first 0 --out $OUT/A_${tag}.json &&
    nice -n 19 python scripts/lattice/real_codec.py \$common --kw '$KWB' --decode-first 1 --out $OUT/B_${tag}.json"
  sleep 1
done
