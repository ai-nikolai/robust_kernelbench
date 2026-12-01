#!/usr/bin/env bash
#SBATCH --job-name=rkb_amd_tests
#SBATCH --output=logs/amd_tests_%j.out
#SBATCH --error=logs/amd_tests_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:mi300x:1
#SBATCH --time=00:40:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

# Full unit/integration suite on a GPU node (the login node cannot import torch).
#   mkdir -p logs && sbatch scripts/slurm_amd_tests.sh
set -uo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
# shellcheck disable=SC1091
source scripts/amd_env.sh

python -m pytest tests/ -q --durations=15
pytest_status=$?
echo "[tests] pytest exit ${pytest_status}"

echo "=========== evaluate_all sharding integration ==========="
python tests/amd_eval_all_integration.py
integration_status=$?
echo "[tests] integration exit ${integration_status}"

if [ "${pytest_status}" -ne 0 ] || [ "${integration_status}" -ne 0 ]; then
  exit 1
fi
exit 0
