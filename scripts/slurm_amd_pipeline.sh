#!/usr/bin/env bash
#SBATCH --job-name=rkb_amd_pipeline
#SBATCH --output=/home/nr1713/robust_kernelbench-v2/logs/amd_pipeline_%j.out
#SBATCH --error=/home/nr1713/robust_kernelbench-v2/logs/amd_pipeline_%j.err
#SBATCH --chdir=/home/nr1713/robust_kernelbench-v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:mi300x:1
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G

# End-to-end generate -> compile -> evaluate against a remote OpenAI-compatible
# endpoint (the default here, because this cluster's venv has no vLLM/SGLang).
#
#   KB_MODEL_URL=http://my-endpoint:30000/v1 \
#   MODEL_NAME=Qwen/Qwen3-Coder-30B-A3B-Instruct \
#   VERSION=amd_v1 LEVEL=1 JOBS="1 1 kernelbench" \
#   sbatch scripts/slurm_amd_pipeline.sh
#
# Environment:
#   KB_MODEL_URL (required)                 e.g. http://host:30000/v1
#   MODEL_NAME (Qwen/Qwen3-Coder-30B-A3B-Instruct)
#   VERSION (amd_v1) LEVEL (1) NUM_SAMPLES (1) NUM_PROCS (8)
#   JOBS ('1 1 kernelbench')                 space-separated job strings
#   NUM_CORRECT_TRIALS (5) NUM_PERF_TRIALS (3) EVAL_TIMEOUT (1800)
#
# For a locally served model install a ROCm-capable vLLM/SGLang in a *separate*
# venv, start the server on GPU 0, and pass KB_MODEL_URL=http://localhost:30000/v1
# together with SERVING_BACKEND=vllm|sglang (plus --enable_sleep when supported).
set -uo pipefail

cd "${ROBUST_KERNELBENCH_ROOT:-/home/nr1713/robust_kernelbench-v2}"
# shellcheck disable=SC1091
source scripts/amd_env.sh

KB_MODEL_URL="${KB_MODEL_URL:?set KB_MODEL_URL to an OpenAI-compatible base URL (…/v1)}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
VERSION="${VERSION:-amd_v1}"
LEVEL="${LEVEL:-1}"
NUM_SAMPLES="${NUM_SAMPLES:-1}"
NUM_PROCS="${NUM_PROCS:-8}"
NUM_CORRECT_TRIALS="${NUM_CORRECT_TRIALS:-5}"
NUM_PERF_TRIALS="${NUM_PERF_TRIALS:-3}"
EVAL_TIMEOUT="${EVAL_TIMEOUT:-1800}"
SERVING_BACKEND="${SERVING_BACKEND:-none}"
JOBS="${JOBS:-1 1 kernelbench}"

echo "[pipeline] model=$MODEL_NAME version=$VERSION level=$LEVEL"
echo "[pipeline] endpoint=$KB_MODEL_URL serving_backend=$SERVING_BACKEND"
echo "[pipeline] jobs=[$JOBS]"

# shellcheck disable=SC2086 - JOBS is a deliberate list of job strings
python -m robust_kernelbench.agent.orchestrator \
  --version "$VERSION" \
  --model_name "$MODEL_NAME" \
  --parent_prompt_type kernelbench \
  --use_online 1 \
  --online_service_url "$KB_MODEL_URL" \
  --serving_backend "$SERVING_BACKEND" \
  --level "$LEVEL" \
  --num_samples "$NUM_SAMPLES" \
  --num_procs "$NUM_PROCS" \
  --num_correct_trials "$NUM_CORRECT_TRIALS" \
  --num_perf_trials "$NUM_PERF_TRIALS" \
  --eval_timeout "$EVAL_TIMEOUT" \
  --flush_l2 \
  --continue_on_error \
  $JOBS
