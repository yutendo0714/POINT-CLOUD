"""Retry a training step after a CUDA out-of-memory error.

Three trainings share one 16 GB GPU, and their memory peaks (large frames) can coincide: on 2026-11-25 four runs
died at steps 700-1000 while two heavy runs held ~11 GB. A step is retried on the same batch after freeing the
cache and waiting, so the data order and the parameter updates are those of an uninterrupted run (except for
random numbers drawn inside the failed attempt, e.g. the transform codec's quantisation noise). The step function
must start from a clean state (zero the gradients first) and must not draw the data or the per-step rate itself.
"""
from __future__ import annotations

import gc
import time

import torch


def retry_on_oom(step_fn, *, what: str, max_tries: int = 60, wait_s: float = 60.0):
    for attempt in range(1, max_tries + 1):
        try:
            return step_fn()
        except torch.cuda.OutOfMemoryError:
            pass   # leave the except block first: its traceback keeps the failed step's tensors alive
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[oom] {what}: CUDA out of memory (attempt {attempt}/{max_tries}); retrying the same batch in "
              f"{wait_s:.0f} s", flush=True)
        time.sleep(wait_s)
    raise RuntimeError(f"{what}: still out of memory after {max_tries} attempts")
