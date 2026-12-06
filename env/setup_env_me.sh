#!/usr/bin/env bash
# Separate environment for MinkowskiEngine-based bases (SparsePCGC / Unicorn): .venv-me
#   bash env/setup_env_me.sh 2>&1 | tee outputs/logs/setup/setup_env_me.log
# Python 3.10.20 (pyenv) + torch 1.13.1+cu117 + MinkowskiEngine 0.5.4 (third_party, pinned) built with the
# local CUDA 11.8 toolkit and gcc-11. The pinned ME source is copied to outputs/build and patched there with
# the thrust includes newer CUDA toolkits need (upstream source stays untouched).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYENV_ROOT:-$HOME/.pyenv}/versions/$(cat .python-version)/bin/python"

if ! dpkg -s libopenblas-dev >/dev/null 2>&1; then
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libopenblas-dev
fi
[ -x .venv-me/bin/python ] || "$PY" -m venv .venv-me
# shellcheck disable=SC1091
source .venv-me/bin/activate
export CUDA_HOME=/opt/cuda-11.8 PATH=/opt/cuda-11.8/bin:$PATH CC=gcc-11 CXX=g++-11
# torch 1.13 does not know sm_89 (Ada); sm_86 binaries run on sm_89 GPUs (same major version)
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS="${MAX_JOBS:-4}"
export PIP_CONSTRAINT=""   # the main venv's constraints do not apply here

python -m pip install -q --upgrade pip wheel "setuptools<70"
python -m pip install -q torch==1.13.1+cu117 --index-url https://download.pytorch.org/whl/cu117
python -m pip install -q "numpy==1.23.5" ninja
python -c "import torch; print('[me-env] torch', torch.__version__, torch.version.cuda, torch.cuda.is_available())"

if ! python -c "import MinkowskiEngine" >/dev/null 2>&1; then
  BUILD=outputs/build/MinkowskiEngine
  rm -rf "$BUILD"; mkdir -p outputs/build
  cp -r third_party/MinkowskiEngine "$BUILD"
  add_inc() { f="$BUILD/$1"; shift; for inc in "$@"; do grep -q "$inc" "$f" || sed -i "1i #include <$inc>" "$f"; done; }
  add_inc src/3rdparty/concurrent_unordered_map.cuh thrust/execution_policy.h
  add_inc src/convolution_kernel.cuh thrust/execution_policy.h
  add_inc src/coordinate_map_gpu.cu thrust/unique.h thrust/remove.h
  add_inc src/spmm.cu thrust/execution_policy.h thrust/reduce.h thrust/sort.h
  # torch 1.13: ATen/cuda/CUDAUtils.h needs the complete at::Tensor, so pull in torch/extension.h first
  sed -i 's|^#include <ATen/cuda/CUDAContext.h>|#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>|' "$BUILD/src/spmm.cu"
  # gcc 11 cannot deduce pybind11's op_ template for py::self == py::self; bind __eq__ explicitly (same semantics)
  sed -i 's|\.def(py::self == py::self);|.def("__eq__", [](const minkowski::CoordinateMapKey \&a, const minkowski::CoordinateMapKey \&b) { return a == b; });|' "$BUILD/pybind/extern.hpp"
  grep -q '"__eq__"' "$BUILD/pybind/extern.hpp" || { echo "[me-env] extern.hpp patch failed"; exit 1; }
  # Python 3.10 removed collections.Sequence (now only collections.abc.Sequence)
  grep -rl "^from collections import Sequence" "$BUILD/MinkowskiEngine" | xargs -r sed -i -E \
    's/^from collections import Sequence, namedtuple$/from collections import namedtuple\nfrom collections.abc import Sequence/; s/^from collections import Sequence$/from collections.abc import Sequence/'
  (cd "$BUILD" && python setup.py install --blas=openblas --force_cuda)
fi
python -m pip install -q "open3d==0.18.0" h5py "pandas==1.5.3" tqdm tensorboardX torchac==0.9.3 scipy  # SparsePCGC uses DataFrame.append (removed in pandas 2)
python -m pip freeze > requirements/lock-me.txt
python - <<'EOF'
import torch, MinkowskiEngine as ME
print("[me-env] MinkowskiEngine", ME.__version__, "| cuda:", torch.cuda.is_available())
x = ME.SparseTensor(features=torch.ones(4, 1).cuda(),
                    coordinates=torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 2, 2, 2]]).int().cuda())
conv = ME.MinkowskiConvolution(1, 2, kernel_size=3, dimension=3).cuda()
print("[me-env] sparse conv ok:", tuple(conv(x).F.shape))
EOF
echo "[me-env] done $(date -Is)"
