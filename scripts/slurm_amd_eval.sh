#!/usr/bin/env bash
#SBATCH --job-name=rkb_amd_eval
#SBATCH --output=/home/nr1713/robust_kernelbench-v2/logs/amd_eval_%j.out
#SBATCH --error=/home/nr1713/robust_kernelbench-v2/logs/amd_eval_%j.err
#SBATCH --chdir=/home/nr1713/robust_kernelbench-v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:mi300x:1
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G

# Evaluate one shard of an already-compiled trial.
#
#   EXP=exp_amd_v1 TRIAL=1 sbatch scripts/slurm_amd_eval.sh
#
# The harness is sequential per GPU, so run one job per MI300X and split the
# problems with SHARD_INDEX/SHARD_COUNT (assigned by problem_id % shard_count):
#
#   for i in $(seq 0 7); do
#     EXP=exp_amd_v1 TRIAL=1 SHARD_INDEX=$i SHARD_COUNT=8 sbatch scripts/slurm_amd_eval.sh
#   done
#
# Environment:
#   EXP (required) TRIAL (1) LEVEL (1) SHARD_INDEX (0) SHARD_COUNT (1)
#   NUM_CORRECT_TRIALS (5) NUM_PERF_TRIALS (3) EVAL_TIMEOUT (600) EVAL_MEM_GB (0=unlimited)
set -uo pipefail

cd "${ROBUST_KERNELBENCH_ROOT:-/home/nr1713/robust_kernelbench-v2}"
# shellcheck disable=SC1091
source scripts/amd_env.sh

EXP="${EXP:?set EXP to the experiment name}"
TRIAL="${TRIAL:-1}"
LEVEL="${LEVEL:-1}"
SHARD_INDEX="${SHARD_INDEX:-0}"
SHARD_COUNT="${SHARD_COUNT:-1}"
NUM_CORRECT_TRIALS="${NUM_CORRECT_TRIALS:-5}"
NUM_PERF_TRIALS="${NUM_PERF_TRIALS:-3}"

echo "[eval] exp=$EXP trial=$TRIAL level=$LEVEL shard=${SHARD_INDEX}/${SHARD_COUNT}"
echo "[eval] HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-<unset>} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"

python -m robust_kernelbench.evaluate_all \
  --experiment_name "$EXP" \
  --trial "$TRIAL" \
  --level "$LEVEL" \
  --shard_index "$SHARD_INDEX" \
  --shard_count "$SHARD_COUNT" \
  --num_correct_trials "$NUM_CORRECT_TRIALS" \
  --num_perf_trials "$NUM_PERF_TRIALS" \
  --flush_l2 \
  --timeout "${EVAL_TIMEOUT:-600}" \
  --eval_mem_gb "${EVAL_MEM_GB:-0}"
