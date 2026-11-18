#!/usr/bin/env bash
# Reproducible environment setup (idempotent). Run from anywhere:
#   bash env/setup_env.sh 2>&1 | tee outputs/logs/setup/setup_env.log
# Steps: system packages -> pyenv Python -> venv -> torch (cu118) -> TorchSparse (source) -> deps -> lock file.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY_VERSION="$(cat .python-version)"
PYENV_ROOT="${PYENV_ROOT:-$HOME/.pyenv}"
PY_BIN="$PYENV_ROOT/versions/$PY_VERSION/bin/python"

echo "[setup] $(date -Is) root=$ROOT python=$PY_VERSION"

# 1) System packages: gcc-11 (host compiler for nvcc 11.8) and sparsehash (TorchSparse)
if ! command -v g++-11 >/dev/null 2>&1 || [ ! -f /usr/include/google/dense_hash_map ]; then
  echo "[setup] installing gcc-11 g++-11 libsparsehash-dev"
  DEBIAN_FRONTEND=noninteractive apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gcc-11 g++-11 libsparsehash-dev
fi

# 2) Python via pyenv
if [ ! -x "$PY_BIN" ]; then
  echo "[setup] pyenv install $PY_VERSION"
  "$PYENV_ROOT/bin/pyenv" install -s "$PY_VERSION"
fi

# 3) venv
if [ ! -x .venv/bin/python ]; then
  echo "[setup] creating .venv"
  "$PY_BIN" -m venv .venv
fi
# shellcheck disable=SC1091
source env/activate.sh
# Every pip call below is constrained (torch / numpy / setuptools pins)
export PIP_CONSTRAINT="$ROOT/requirements/constraints.txt"
python -m pip install -q --upgrade pip wheel
# torch 2.2 cpp_extension still imports pkg_resources.packaging -> keep setuptools < 70
python -m pip install -q "setuptools<70"

# 4) PyTorch (cu118)
python -m pip install -q -r requirements/torch-cu118.txt
python - <<'EOF'
import torch
print("[setup] torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA not available with this torch build"
EOF

# 5) TorchSparse 2.1 from the pinned submodule
bash env/build_torchsparse.sh

# 6) Remaining dependencies + this package (editable)
python -m pip install -q -r requirements/base.txt
python -m pip install -q -r requirements/graph.txt
python -m pip install -q -e .

# 7) Lock file + sanity check
python -m pip freeze --exclude-editable > requirements/lock.txt
python env/check_env.py
echo "[setup] done $(date -Is)"
