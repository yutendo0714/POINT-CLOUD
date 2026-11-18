# Source this file from the repository root:  source env/activate.sh
# Activates the project venv and exports the toolchain / tracking variables every script expects.

_PCC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PCC_ROOT="$_PCC_ROOT"

# shellcheck disable=SC1091
source "$PCC_ROOT/.venv/bin/activate"

# CUDA 11.8 toolkit (nvcc 11.8 needs a host compiler <= gcc 11)
export CUDA_HOME="${CUDA_HOME:-/opt/cuda-11.8}"
case ":$PATH:" in *":$CUDA_HOME/bin:"*) ;; *) export PATH="$CUDA_HOME/bin:$PATH" ;; esac
export CC="${CC:-gcc-11}"
export CXX="${CXX:-g++-11}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"   # RTX 4070 Ti SUPER (Ada)
export TORCH_EXTENSIONS_DIR="$PCC_ROOT/outputs/torch_extensions"

# Data and outputs
export PCC_DATA_ROOT="${PCC_DATA_ROOT:-/dpl}"
export PCC_OUTPUT_ROOT="$PCC_ROOT/outputs"

# Experiment tracking
export WANDB_PROJECT="${WANDB_PROJECT:-POINT-CLOUD}"
export WANDB_DIR="$PCC_ROOT/outputs/wandb"

unset _PCC_ROOT
