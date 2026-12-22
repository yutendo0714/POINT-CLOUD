#!/usr/bin/env bash
# The F4 configuration on dev with real bitstreams (ANA-0029 section 4; the review of 2026-12-22 section 7): the tiled
# inter lattice alone (EXP-0256, the dev model of F4: messages, emitter offsets; the final real bytes' settings: the
# encoder's choices, lat_edge, the compact header, lead 6), on 08 every 100th scan (41 frames) x 5 rates, each frame
# with its immediate previous scan as the reference (the decoder is assumed to hold it; ground-truth poses as the dev
# evaluation), the first 5 frames of every rate decoded and compared. Gives F4's real / estimate on dev, the decodes and
# the times; the same run for a candidate (e.g. 0273) compares real bytes on the same frames. The hybrid and the mode
# choice come with the full dev pipeline later. My GPU slot after pcc-ana-verify1222 and after ANA-DECPROF3 (its last
# output) so that the GPU-alone timing is not shared.
set -e
cd /workspace/POINT-CLOUD
source env/activate.sh
export OMP_NUM_THREADS=2
while tmux has-session -t '=pcc-ana-verify1222' 2>/dev/null || [ ! -f outputs/runs/ANA-0024/prof3_decode_EXP-0260_21.json ]; do
  sleep 120
done
date
RUN=${1:-EXP-0256}
python scripts/lattice/real_codec.py --run $RUN --seqs 08 --stride 100 --frames 41 --posq 4 8 16 32 64 --free --lead 6 \
  --device cuda --kw '{"lat_edge":true,"hdr_table":"kitti_hdl64_h026"}' --decode-first 5 \
  --out outputs/runs/ANA-0029/f4dev_real_${RUN}.json > outputs/runs/ANA-0029/f4dev_real_${RUN}.log 2>&1
date
