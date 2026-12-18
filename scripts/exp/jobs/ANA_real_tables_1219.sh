#!/usr/bin/env bash
# ANA-0024 check C for the round after HB-170 (2026-12-18, revised 22h): the finals from real bytes with the encoder's
# choices (HB-144; decided on dev: -1.06% / -1.13% on the tiled 0217 / 0222). All four finals on the 45 test frames
# (every 500th of 11-21; the first 3 frames per rate decoded and compared): F2'' (0239) and F4'' (0240) with lead 6,
# F1'' (0241) and F3''' (0242) untiled. 413 x 5 with --free was ~100 h per tiled model (the choices' lateral costs ran
# on the CPU; now on the GPU, still ~34 h per model next to the training); the real / estimate ratio per frame has a
# standard deviation of 0.1-0.3% (0228 / 0229 on these 45 frames), so the 45-frame mean carries the 413-frame and the
# KITTI-360 tables (estimate x measured ratio, reported as such) within ~0.05%. Each with the octree (written side
# information) through real_tables.py. Runs outside the queue (the queue's 8 GB rule keeps a cmd job from starting next
# to a training run; real_codec needs ~1-2 GB), after the nuScenes real-bitstream job; waits for each checkpoint.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
# codec settings decided on dev (2026-12-19: HB-176, the lateral escape from the edge classes; ANA-0024 4.10)
CODEC_KW=${CODEC_KW:-'{"lat_edge":true}'}
while tmux has-session -t pcc-ana-realnusc 2>/dev/null; do sleep 60; done
SEQS="11 12 13 14 15 16 17 18 19 20 21"
for r in EXP-0241 EXP-0242 EXP-0239 EXP-0240; do   # the queue trains the untiled finals first (HB-175, 2026-12-18)
  while [ ! -f outputs/runs/$r/ckpt_final.pt ] || [ ! -f outputs/runs/$r/eval_final.json ]; do sleep 300; done
  lead=""; case $r in EXP-0239|EXP-0240) lead="--lead 6";; esac
  python scripts/lattice/real_codec.py --run $r --seqs $SEQS --stride 500 --frames 10 --posq 4 8 16 32 64 $lead \
    --device cuda --free --decode-first 3 --kw "$CODEC_KW" --out outputs/runs/$r/real45_free_gpu.json
done
python scripts/analysis/real_tables.py --lattice outputs/runs/EXP-0239/real45_free_gpu.json \
  --octree outputs/runs/EXP-0202w/per_frame.json --set test --out outputs/runs/ANA-0024/real_table_F2_45.json
python scripts/analysis/real_tables.py --lattice outputs/runs/EXP-0240/real45_free_gpu.json \
  --octree outputs/runs/EXP-0203w/per_frame.json --set test --out outputs/runs/ANA-0024/real_table_F4_45.json
python scripts/analysis/real_tables.py --lattice outputs/runs/EXP-0241/real45_free_gpu.json \
  --octree outputs/runs/EXP-0202w/per_frame.json --set test --out outputs/runs/ANA-0024/real_table_F1_45.json
python scripts/analysis/real_tables.py --lattice outputs/runs/EXP-0242/real45_free_gpu.json \
  --octree outputs/runs/EXP-0203w/per_frame.json --set test --out outputs/runs/ANA-0024/real_table_F3_45.json
