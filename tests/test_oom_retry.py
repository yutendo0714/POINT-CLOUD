"""retry_on_oom: retries the same step after CUDA OOM and gives up after max_tries (CPU only: no CUDA calls)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcc.engine import oom  # noqa: E402


def test_retry_then_success(monkeypatch):
    monkeypatch.setattr(oom.torch.cuda, "empty_cache", lambda: None)
    calls = []

    def step():
        calls.append(len(calls))
        if len(calls) < 3:
            raise torch.cuda.OutOfMemoryError("simulated")
        return 42

    assert oom.retry_on_oom(step, what="test", max_tries=5, wait_s=0) == 42
    assert calls == [0, 1, 2]   # the same step function (same batch) ran three times


def test_gives_up(monkeypatch):
    monkeypatch.setattr(oom.torch.cuda, "empty_cache", lambda: None)

    def step():
        raise torch.cuda.OutOfMemoryError("simulated")

    with pytest.raises(RuntimeError):
        oom.retry_on_oom(step, what="test", max_tries=3, wait_s=0)


def test_other_errors_pass_through(monkeypatch):
    monkeypatch.setattr(oom.torch.cuda, "empty_cache", lambda: None)

    def step():
        raise ValueError("not an OOM")

    with pytest.raises(ValueError):
        oom.retry_on_oom(step, what="test", max_tries=3, wait_s=0)


def test_cublas_alloc_failure_counts_as_oom(monkeypatch):
    monkeypatch.setattr(oom.torch.cuda, "empty_cache", lambda: None)
    calls = []

    def step():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`")
        return "ok"

    assert oom.retry_on_oom(step, what="test", max_tries=3, wait_s=0) == "ok"
    assert oom.is_oom(RuntimeError("CUDA out of memory. Tried to allocate 184.00 MiB"))
    assert not oom.is_oom(RuntimeError("index_add_(): self (Float) and source (Half) must have the same scalar type"))
