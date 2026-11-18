#!/usr/bin/env bash
# Build TorchSparse (v2.1, master @ submodule pin) against the venv's torch and CUDA 11.8.
# Requires: env/activate.sh sourced (CUDA_HOME, CC=gcc-11, CXX=g++-11, TORCH_CUDA_ARCH_LIST).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if python -c "import torchsparse" >/dev/null 2>&1; then
  echo "[torchsparse] already installed: $(python -c 'import torchsparse; print(torchsparse.__version__)')"
  exit 0
fi

echo "[torchsparse] building from third_party/torchsparse ($(git -C third_party/torchsparse rev-parse --short HEAD))"
echo "[torchsparse] CUDA_HOME=$CUDA_HOME CC=$CC CXX=$CXX TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
nvcc --version | tail -1
export MAX_JOBS="${MAX_JOBS:-8}"
export FORCE_CUDA=1
export PIP_CONSTRAINT="${PIP_CONSTRAINT:-$ROOT/requirements/constraints.txt}"
# setup.py declares an unpinned torchvision (never imported) -> install without deps,
# then add the runtime deps the code actually imports.
python -m pip install -q numpy backports.cached_property tqdm typing-extensions rootpath
python -m pip install -v --no-build-isolation --no-deps ./third_party/torchsparse
python -c "import torchsparse; print('[torchsparse] installed', torchsparse.__version__)"
