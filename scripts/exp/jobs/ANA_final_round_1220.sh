#!/usr/bin/env bash
# The final confirmation of the round after HB-181 / HB-192 / HB-194 (2026-12-19; ADR-0018 stage 4; configurations decided
# on dev: EXP-0249 / 0253 / 0254-0256, the codec settings HB-176 edge + HB-194 compact header): the four finals 0257-0260
# (trained on 00-10, evaluated once on 11-21 at the end of training)
#   1. once on KITTI-360 (828 frames; never used for a decision), eval-only, GPU;
#   2. the step stream (min(LAT2, LAT3) in firing units) and the compact header per frame, test 413 / KITTI-360 828, CPU;
#   3. real bytes with the encoder's choices, the edge escape and the compact header, each rate's first frame per shard
#      decoded and compared: the tiled F2 / F4 on the 45 test frames (every 500th of 11-21, at most 10 per sequence) on
#      the GPU, 3 shards each; the untiled F1 / F3 (the slow wavefront, ~7 min per frame and rate on a shared GPU, more
#      with messages) on every 1000th of 11-21 (<= 2 per sequence, ~22 frames) on the CPU, 3 shards each - their real /
#      estimate ratio per frame has a standard deviation of 0.01-0.03% (ANA-0024 4.8), ~22 frames carry it within 0.01%;
#   4. the tables (final_tables.py --round 1220 --real, the ratio from each run's real_final.json).
# Waits for the four checkpoints and test evaluations, the untiled finals' CPU real bytes and the hybrid's computations
# (both outside this job, 2026-12-20). In the queue after the last final, as a job that runs alone on the GPU.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
KW='{"lat_edge":true,"hdr_table":"kitti_hdl64_h026"}'
ready() { [ -f outputs/runs/$1/eval_final.json ] && [ -f outputs/runs/$1/ckpt_final.pt ]; }
# 2. steps + compact header per frame (CPU; data only, so precomputed outside this job when the files exist -
#    2026-12-19 20:08, session pcc-ana-steps1220)
STEPS=outputs/runs/ANA-steps-graph
pid_steps=
if [ ! -f $STEPS/steps_h0.026_kitti_hdl64_h026_test.json ] || [ ! -f $STEPS/steps_h0.026_kitti_hdl64_h026_kitti360.json ]; then
  while tmux has-session -t pcc-ana-steps1220 2>/dev/null; do sleep 60; done
fi
if [ ! -f $STEPS/steps_h0.026_kitti_hdl64_h026_test.json ] || [ ! -f $STEPS/steps_h0.026_kitti_hdl64_h026_kitti360.json ]; then
  ( CUDA_VISIBLE_DEVICES= nice -n 19 python scripts/analysis/steps_header_frames.py --set test --h-off 0.026 --table kitti_hdl64_h026 \
    && CUDA_VISIBLE_DEVICES= nice -n 19 python scripts/analysis/steps_header_frames.py --set kitti360 --h-off 0.026 --table kitti_hdl64_h026 ) \
    > outputs/logs/analysis/steps_header_1220.log 2>&1 &
  pid_steps=$!
fi
# 3a. the untiled finals' real bytes on the CPU: split out on 2026-12-20 (scripts/exp/jobs/ANA_final_cpu_1220.sh, running
#     as each checkpoint appears); the hybrid's per-final computations and real streams (HB-199 / HB-200, ANA-0024
#     4.22 / 4.23): scripts/exp/jobs/ANA_hybrid_1220.sh. This job (a queue job that runs alone on the GPU, after the
#     last final) waits for both, so that its GPU work does not overlap theirs.
for r in EXP-0257 EXP-0258 EXP-0259 EXP-0260; do
  while ! ready $r; do sleep 300; done
done
while [ ! -f outputs/logs/analysis/final_cpu_1220_20261220_022433.status ]; do sleep 300; done
# (2026-12-20 18:00) the hybrid job stopped at 13:23 (K < 64 frames in laser_split_sectors.py table, fixed) and was
# relaunched as ANA_hybrid_1220b.sh (session pcc-ana-hyb1220): wait for its four real-stream files and its end
while tmux has-session -t '=pcc-ana-hyb1220' 2>/dev/null || [ ! -f outputs/runs/ANA-HB199/real_hybrid_final_EXP-0257.json ] \
      || [ ! -f outputs/runs/ANA-HB199/real_hybrid_final_EXP-0258.json ] || [ ! -f outputs/runs/ANA-HB199/real_hybrid_final_EXP-0259.json ] \
      || [ ! -f outputs/runs/ANA-HB199/real_hybrid_final_EXP-0260.json ]; do sleep 300; done
# 1. KITTI-360 (GPU)
for c in EXP-0257_lattice_test_f1_msg_hoff EXP-0258_lattice_test_f2_msg_hoff EXP-0259_lattice_test_f3_msg_hoff \
         EXP-0260_lattice_test_f4_msg_hoff; do
  python scripts/lattice/train_lattice.py configs/lattice/$c.yaml --eval-only --no-wandb --eval-tag k360 \
    --set data.val_root=data/kitti360_seq "data.val_seqs=[k3_0003, k3_0007, k3_0010]" data.val_stride=10 \
          data.val_max_frames=100000
done
# 3b. the tiled finals' real bytes on the GPU (45 frames, 3 shards each)
SHARDS=("19 11 12" "13 15 16" "21 18 14 20 17")
for r in EXP-0258 EXP-0260; do
  gpids=()
  for i in 0 1 2; do
    python scripts/lattice/real_codec.py --run $r --seqs ${SHARDS[$i]} --stride 500 --frames 10 --posq 4 8 16 32 64 --lead 6 \
      --device cuda --free --decode-first 1 --kw "$KW" --out outputs/runs/$r/real_final_s$i.json \
      > outputs/runs/$r/real_final_s$i.log 2>&1 &
    gpids+=($!)
  done
  for p in "${gpids[@]}"; do wait $p; done
done
[ -n "$pid_steps" ] && wait $pid_steps
for r in EXP-0257 EXP-0258 EXP-0259 EXP-0260; do
  python - "$r" <<'PY'
import json, sys
r = sys.argv[1]
rows = []
for i in range(3):
    rows += json.load(open(f"outputs/runs/{r}/real_final_s{i}.json"))
assert len({(x["frame"], x["seq"], x["posq"]) for x in rows}) == len(rows), r
assert all(x["lossless"] in (True, None) for x in rows) and sum(x["lossless"] is True for x in rows) == 15, r
json.dump(rows, open(f"outputs/runs/{r}/real_final.json", "w"), indent=1)
print(r, "merged", len(rows), "rows,", sum(x["lossless"] is True for x in rows), "decoded lossless")
PY
done
python scripts/analysis/final_tables.py --round 1220 --real --real-name real_final.json \
  --out outputs/runs/ANA-0024/final_tables_1220.json
# with the hybrid (HB-199 / HB-200) at posQ 32 / 64, the per-part real / estimate ratios from the real hybrid streams
python scripts/analysis/final_tables.py --round 1220 --real --real-name real_final.json --hybrid \
  --out outputs/runs/ANA-0024/final_tables_1220_hybrid.json
