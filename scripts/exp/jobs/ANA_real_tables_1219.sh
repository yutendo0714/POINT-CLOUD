#!/usr/bin/env bash
# ANA-0024 check C for the round after HB-170 (2026-12-18): the final tables from real bytes, with the encoder's choices
# (HB-144; decided on dev: -1.06% / -1.13% on the tiled 0217 / 0222). The speed configurations F2'' (0239) and F4''
# (0240) on the 413 test frames x 5 rates (first 3 frames per rate decoded and compared); the rate configurations F1''
# (0241) and F3''' (0242) on the 45 test frames (every 500th; the untiled coder is ~10x slower). Each with the octree
# (written side information) through real_tables.py. Waits for the checkpoints; GPU path.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
for r in EXP-0239 EXP-0240 EXP-0241 EXP-0242; do
  while [ ! -f outputs/runs/$r/ckpt_final.pt ] || [ ! -f outputs/runs/$r/eval_final.json ]; do sleep 300; done
done
SEQS="11 12 13 14 15 16 17 18 19 20 21"
for r in EXP-0239 EXP-0240; do
  python scripts/lattice/real_codec.py --run $r --seqs $SEQS --stride 50 --frames 1000 --posq 4 8 16 32 64 --lead 6 \
    --device cuda --free --decode-first 3 --out outputs/runs/$r/real413_free_gpu.json
done
python scripts/analysis/real_tables.py --lattice outputs/runs/EXP-0239/real413_free_gpu.json \
  --octree outputs/runs/EXP-0202w/per_frame.json --set test --out outputs/runs/ANA-0024/real_table_F2.json
python scripts/analysis/real_tables.py --lattice outputs/runs/EXP-0240/real413_free_gpu.json \
  --octree outputs/runs/EXP-0203w/per_frame.json --set test --out outputs/runs/ANA-0024/real_table_F4.json
for r in EXP-0241 EXP-0242; do
  python scripts/lattice/real_codec.py --run $r --seqs $SEQS --stride 500 --frames 10 --posq 4 8 16 32 64 \
    --device cuda --free --decode-first 3 --out outputs/runs/$r/real45_free_gpu.json
done
python scripts/analysis/real_tables.py --lattice outputs/runs/EXP-0241/real45_free_gpu.json \
  --octree outputs/runs/EXP-0202w/per_frame.json --set test --out outputs/runs/ANA-0024/real_table_F1_45.json
python scripts/analysis/real_tables.py --lattice outputs/runs/EXP-0242/real45_free_gpu.json \
  --octree outputs/runs/EXP-0203w/per_frame.json --set test --out outputs/runs/ANA-0024/real_table_F3_45.json
