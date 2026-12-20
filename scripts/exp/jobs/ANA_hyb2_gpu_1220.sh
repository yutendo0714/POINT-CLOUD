#!/usr/bin/env bash
# (2026-12-20 09:40) my GPU slot next to the queue's training, after pcc-ana-hb200r and after the final round's hybrid
# job (ANA_hybrid_1220.sh) is done with 0257 - it uses the GPU again when 0259's checkpoint appears (~18:00):
#   1. HB-205 / HB-206: the octree parts' real bytes of every variant's split (after the lattice shards pcc-ana-hyb2l*);
#   2. HB-207's chain-rule bound (the octree part given the lattice part's voxels, ANA-0025).
# (12:45: the order swapped - the lattice shards are done and the HB-205 / 206 decision waits only on step 1.)
# Only the existence of the hybrid job's output file and its GPU processes are checked (final data, not looked at;
# the final CPU job's real_codec.py runs of 0257 are not waited for).
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=3
while tmux has-session -t pcc-ana-hb200r 2>/dev/null; do sleep 60; done
while [ ! -f outputs/runs/ANA-HB199/real_hybrid_final_EXP-0257.json ] || pgrep -f "laser_split_sectors.py.*EXP-0257|hybrid_final_choice.py --run EXP-0257|hybrid_codec.py --run EXP-0257" >/dev/null; do sleep 60; done
date
while tmux ls 2>/dev/null | grep -q '^pcc-ana-hyb2l'; do sleep 60; done
nice -n 19 python scripts/lattice/hybrid2_codec.py octree --resume
date
nice -n 19 python scripts/analysis/hb207_conditional_octree.py --every 4 --posq 32 64 --splits 16 24 28 32 40
date
