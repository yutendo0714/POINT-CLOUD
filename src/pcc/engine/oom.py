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


# Out-of-memory can also surface as a RuntimeError from CUDA libraries: cuBLAS cannot allocate its workspace or create
# its handle when the GPU is full (seen as CUBLAS_STATUS_NOT_INITIALIZED with SparsePCGC, 2026-11-20).
_OOM_MESSAGES = ("out of memory", "CUBLAS_STATUS_ALLOC_FAILED", "CUBLAS_STATUS_NOT_INITIALIZED")


def is_oom(err: BaseException) -> bool:
    return isinstance(err, torch.cuda.OutOfMemoryError) or (
        isinstance(err, RuntimeError) and any(m in str(err) for m in _OOM_MESSAGES))


def retry_on_oom(step_fn, *, what: str, max_tries: int = 60, wait_s: float = 60.0):
    for attempt in range(1, max_tries + 1):
        try:
            return step_fn()
        except RuntimeError as err:   # torch.cuda.OutOfMemoryError is a RuntimeError
            if not is_oom(err):
                raise
            del err   # leave the except block first: its traceback keeps the failed step's tensors alive
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[oom] {what}: CUDA out of memory (attempt {attempt}/{max_tries}); retrying the same batch in "
              f"{wait_s:.0f} s", flush=True)
        time.sleep(wait_s)
    raise RuntimeError(f"{what}: still out of memory after {max_tries} attempts")
