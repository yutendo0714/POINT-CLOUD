#!/usr/bin/env bash
# ANA-0024 checks A / B (2026-12-18): consecutive dev scans (08) coded with a forced lattice / octree pattern that has
# all four transitions (LL, LO, OO, OL), the reference = the previous reconstruction's voxel set, the octree's side
# information written in its frames; a separate process decodes from the frame files only and compares.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=1
python scripts/analysis/seq_switch_test.py both --start 1000 --n 8 --posq 32 --pattern LLOOLOLL --out outputs/runs/ANA-0024/seq_switch_q32
python scripts/analysis/seq_switch_test.py both --start 1000 --n 8 --posq 64 --pattern LLOOLOLL --out outputs/runs/ANA-0024/seq_switch_q64
python scripts/analysis/seq_switch_test.py both --start 3000 --n 8 --posq 64 --pattern OLOLLOOL --out outputs/runs/ANA-0024/seq_switch_q64b
python scripts/analysis/seq_switch_test.py both --start 3000 --n 8 --posq 4 --pattern OLOLLOOL --out outputs/runs/ANA-0024/seq_switch_q4b
