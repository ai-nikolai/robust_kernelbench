#!/usr/bin/env bash
#SBATCH --job-name=rkb_amd_compile
#SBATCH --output=logs/amd_compile_%j.out
#SBATCH --error=logs/amd_compile_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:mi300x:1
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G

# Compile a trial's generated kernels.  hipcc builds are CPU-bound, so a single
# GPU is only requested to make torch initialise on the GPU node.
#
#   EXP=exp_amd_v1 TRIAL=1 NUM_PROCS=16 sbatch scripts/slurm_amd_compile.sh
#
# Environment:
#   EXP (required) TRIAL (1) LEVEL (1) NUM_PROCS (8) SEQUENTIAL (0)
set -uo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
# shellcheck disable=SC1091
source scripts/amd_env.sh

EXP="${EXP:?set EXP to the experiment name}"
TRIAL="${TRIAL:-1}"
LEVEL="${LEVEL:-1}"
NUM_PROCS="${NUM_PROCS:-8}"
SEQUENTIAL="${SEQUENTIAL:-0}"

echo "[compile] exp=$EXP trial=$TRIAL level=$LEVEL procs=$NUM_PROCS sequential=$SEQUENTIAL"

if [ "$SEQUENTIAL" = "1" ]; then
  python -m robust_kernelbench.compile_all_sequential \
    --experiment_name "$EXP" --trial "$TRIAL" --level "$LEVEL"
else
  python -m robust_kernelbench.compile_all \
    --experiment_name "$EXP" --trial "$TRIAL" --level "$LEVEL" --num_processes "$NUM_PROCS"
fi
