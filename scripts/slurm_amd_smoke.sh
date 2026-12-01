#!/usr/bin/env bash
#SBATCH --job-name=rkb_amd_smoke
#SBATCH --output=logs/amd_smoke_%j.out
#SBATCH --error=logs/amd_smoke_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:mi300x:1
#SBATCH --time=00:40:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

# AMD/ROCm smoke matrix.  Submit from the repository root:
#   mkdir -p logs && sbatch scripts/slurm_amd_smoke.sh
set -uo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
# shellcheck disable=SC1091
source scripts/amd_env.sh

echo "=========== node / ROCm ==========="
echo "HOST=$(hostname) JOB=${SLURM_JOB_ID:-} GPUS=${SLURM_JOB_GPUS:-}"
rocm-smi -i 2>/dev/null | head -20 || true
rkb_env || true

echo "=========== smoke matrix ==========="
mkdir -p logs
python tests/amd_smoke_matrix.py --json-out "logs/amd_smoke_${SLURM_JOB_ID:-local}.json"
status=$?

echo "=========== done: exit ${status} ==========="
exit "${status}"
