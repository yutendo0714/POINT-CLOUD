#!/usr/bin/env bash
# EXP-0286 nuScenes (HB-221, 2026-12-23 20h): A (--free, the final nuScenes settings: lat_edge, nusc_hdl32, the previous
# sweep's masks) against C (+ lat_canon 2) with the final nuScenes model 0243 (inter) on 8 val keyframes (every 200th)
# x 5 rates; C decodes each rate's first frame. Val is nuScenes' dev (ADR-0016); criteria as the KITTI C's (EXP-0286
# doc, fixed before). Waits until the KITTI intra C sessions have ended (CPU).
cd /workspace/POINT-CLOUD
while tmux has-session -t '=pcc-ana-canonC1' 2>/dev/null || tmux has-session -t '=pcc-ana-canonC2' 2>/dev/null || \
      tmux has-session -t '=pcc-ana-canonC3' 2>/dev/null; do
  sleep 60
done
KWA='{"lat_edge":true,"hdr_table":"nusc_hdl32"}'
KWC='{"lat_edge":true,"lat_canon":2,"hdr_table":"nusc_hdl32"}'
OUT=outputs/runs/EXP-0286
ts=$(date +%Y%m%d_%H%M%S)
i=0
for Q in "4 8" "16 32 64"; do
  i=$((i + 1))
  tag=q${Q// /_}
  scripts/tmux/launch.sh pcc-ana-canonN$i outputs/logs/analysis/exp0286N_${tag}_${ts}.log bash -c "
    source env/activate.sh && export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    common='--run EXP-0243 --dataset nuscenes --seqs val --stride 200 --frames 8 --posq $Q --free --mask-prev --device cpu'
    nice -n 19 python scripts/lattice/real_codec.py \$common --kw '$KWA' --decode-first 0 --out $OUT/NA_${tag}.json &&
    nice -n 19 python scripts/lattice/real_codec.py \$common --kw '$KWC' --decode-first 1 --out $OUT/NC_${tag}.json"
  sleep 1
done
