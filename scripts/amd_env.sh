# shellcheck shell=bash
# ---------------------------------------------------------------------------
# HX6 AMD cluster (AMD Instinct MI300X / ROCm 7.x) environment.
#
#   source scripts/amd_env.sh [gpu-index]
#
# Everything is override-able from the environment; this script only fills gaps.
# ---------------------------------------------------------------------------

RKB_ROOT="${ROBUST_KERNELBENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export ROBUST_KERNELBENCH_ROOT="$RKB_ROOT"

# The shared venv has an *editable* robust-kernelbench pointing at the legacy
# checkout.  PYTHONPATH makes this checkout win for `python -c`, console scripts
# and any child process (evaluate_all spawns `python -m ...`).
case ":${PYTHONPATH:-}:" in
  *":${RKB_ROOT}:"*) ;;
  *) export PYTHONPATH="${RKB_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" ;;
esac

KB_VENV="${KB_VENV:-$HOME/.venvs/env_kb2}"
if [ -f "$KB_VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  . "$KB_VENV/bin/activate"
else
  echo "[amd_env] warning: no virtualenv at $KB_VENV (set KB_VENV)" >&2
fi

# --- ROCm toolchain ---------------------------------------------------------
export ROCM_HOME="${ROCM_HOME:-${ROCM_PATH:-/opt/rocm}}"
export ROCM_PATH="$ROCM_HOME"
# gfx942 is MI300X; override for a different AMD arch.
export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-${KB_ROCM_ARCH:-gfx942}}"

# --- build caches -----------------------------------------------------------
# This cluster has no per-job scratch GRES, so keep compiler caches on the
# node-local $TMPDIR and override with KB_CACHE_ROOT if you need persistence.
CACHE_ROOT="${KB_CACHE_ROOT:-${TMPDIR:-/tmp}/rkb-${USER:-$(id -un)}}"
export KB_CACHE_ROOT="$CACHE_ROOT"
export KB_BUILD_ROOT="${KB_BUILD_ROOT:-$CACHE_ROOT/build}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$KB_BUILD_ROOT/torch_extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_ROOT/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$CACHE_ROOT/torchinductor}"
mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" 2>/dev/null || true

# --- GPU visibility ---------------------------------------------------------
# Prefer HIP_VISIBLE_DEVICES.  Slurm already exports GPU_DEVICE_ORDINAL and
# ROCR_VISIBLE_DEVICES; leaving ROCR alone while HIP is unset produces HSA
# visibility warnings and can hide the wrong device.
GPU_INDEX="${1:-${KB_GPU:-}}"
if [ -n "$GPU_INDEX" ]; then
  export HIP_VISIBLE_DEVICES="$GPU_INDEX"
  unset ROCR_VISIBLE_DEVICES
elif [ -z "${HIP_VISIBLE_DEVICES:-}" ] && [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  # Inside a Slurm allocation CUDA_VISIBLE_DEVICES already names the allocated
  # GPUs; mirror it so torch/hipcc see the same set through HIP.
  export HIP_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
  unset ROCR_VISIBLE_DEVICES
fi
if [ -n "${ROCR_VISIBLE_DEVICES:-}" ] && [ -z "${HIP_VISIBLE_DEVICES:-}" ]; then
  echo "[amd_env] warning: ROCR_VISIBLE_DEVICES is set without HIP_VISIBLE_DEVICES" >&2
fi

# Hugging Face caches stay on shared storage so datasets are not re-downloaded
# for every job.  The home directory has a per-user quota on this cluster, so
# large weights must live on /projects (KB_HF_HOME) or $TMPDIR.
if [ -n "${KB_HF_HOME:-}" ]; then
  export HF_HOME="$KB_HF_HOME"
fi
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

# --- summary ----------------------------------------------------------------
echo "[amd_env] root=$ROBUST_KERNELBENCH_ROOT"
echo "[amd_env] python=$(command -v python || echo missing) ROCM_HOME=$ROCM_HOME arch=$PYTORCH_ROCM_ARCH"
echo "[amd_env] caches=$KB_CACHE_ROOT"
echo "[amd_env] HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-<unset>} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"

# `rkb_env` prints the runtime view (torch/ROCm/device); needs a GPU node.
rkb_env() {
  python - <<'PY'
import json
from robust_kernelbench.rocm import describe_environment
print(json.dumps(describe_environment(), indent=2, default=str))
PY
}
export -f rkb_env 2>/dev/null || true
