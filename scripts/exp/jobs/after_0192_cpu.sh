#!/usr/bin/env bash
# After EXP-0192 (0182 + centre split) is trained and evaluated (2026-12-10 night): its real bitstreams on test frames,
# plain (losslessness + estimate check) and with the encoder's re-choices (HB-144), on two CPU cores (niced, 1 thread).
set -e
cd /workspace/POINT-CLOUD
until [ -f outputs/runs/EXP-0192/eval_final.json ] && ! tmux ls 2>/dev/null | grep -q '^pcc-exp-exp-0192-lat:'; do sleep 120; done
source env/activate.sh
TS=$(date +%Y%m%d_%H%M%S)
N="nice -n 19 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
scripts/tmux/launch.sh pcc-ana-0192-a outputs/logs/analysis/real0192_a_$TS.log bash -c "$N python scripts/lattice/real_codec.py --run EXP-0192 --seqs 11 --frames 1 --offset 250 --posq 32 --out outputs/runs/EXP-0189/plain0192_11_q32.json && $N python scripts/lattice/real_codec.py --run EXP-0192 --seqs 11 15 19 --frames 1 --offset 250 --posq 32 64 --free --decode-first 0 --out outputs/runs/EXP-0189/free0192_a.json"
scripts/tmux/launch.sh pcc-ana-0192-b outputs/logs/analysis/real0192_b_$TS.log bash -c "$N python scripts/lattice/real_codec.py --run EXP-0192 --seqs 11 15 19 --frames 1 --offset 250 --posq 16 4 --free --decode-first 1 --out outputs/runs/EXP-0189/free0192_b.json"
echo "$(date) launched the 0192 CPU follow-ups"
