"""Experiment tracking helpers (wandb + git provenance).

Every run is named after its experiment ID (EXP-XXXX[-suffix]) so that the markdown record in
docs/experiments/ and the wandb run can be matched both ways.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]


def git_info() -> dict[str, Any]:
    """Commit hash, branch and dirty flag of the repository (and pinned submodule commits)."""

    def _git(*args: str) -> str:
        try:
            return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return ""

    info = {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--ignore-submodules=dirty")),
    }
    subs = {}
    for line in _git("submodule", "status").splitlines():
        parts = line.strip().lstrip("+-U").split()
        if len(parts) >= 2:
            subs[parts[1]] = parts[0][:12]
    info["submodules"] = subs
    return info


def init_wandb(run_name: str, job_type: str, config: dict[str, Any] | None = None,
               group: str | None = None, tags: list[str] | None = None, notes: str | None = None,
               enabled: bool = True):
    """Start a wandb run with git provenance attached. Returns the run (or None when disabled)."""
    if not enabled:
        return None
    import wandb  # local import: keep the package importable without wandb

    cfg = dict(config or {})
    cfg["git"] = git_info()
    os.environ.setdefault("WANDB_DIR", str(REPO_ROOT / "outputs" / "wandb"))
    Path(os.environ["WANDB_DIR"]).mkdir(parents=True, exist_ok=True)
    return wandb.init(
        project=os.environ.get("WANDB_PROJECT", "POINT-CLOUD"),
        name=run_name,
        job_type=job_type,
        group=group,
        tags=tags,
        notes=notes,
        config=cfg,
    )
