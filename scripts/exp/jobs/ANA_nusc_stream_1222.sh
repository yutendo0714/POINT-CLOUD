#!/usr/bin/env bash
# The nuScenes 20 Hz stream test (ANA-0029 section 4.1; the review of 2026-12-22): three pre-defined val segments of 10
# consecutive sweeps (scene start, stopped, fast; nusc_stream_test.py segments), posQ 16 and 64, a stream keyframe at
# sweep 5 (resume test), the decoder in a separate process; the dataset keyframes also with the keyframe evaluation's
# bytes. CPU, two segments at a time (nice, 2 threads each) so that the GPU trainings' loaders are not slowed.
cd /workspace/POINT-CLOUD
source env/activate.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
run() {  # segment
  for q in 16 64; do
    nice -n 19 python scripts/analysis/nusc_stream_test.py both --segment $1 --n 10 --restart 5 --posq $q --keyframe-eval \
      --out outputs/runs/ANA-0029/nusc_stream_$1_q$q > outputs/runs/ANA-0029/nusc_stream_$1_q$q.log 2>&1 \
      && echo "$1 q$q: done" || echo "$1 q$q: MISMATCH or error"
  done
}
mkdir -p outputs/runs/ANA-0029
run start &
run stopped &
wait
run fast
date
