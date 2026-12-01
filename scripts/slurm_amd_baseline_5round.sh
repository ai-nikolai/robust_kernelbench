#!/usr/bin/env bash
#SBATCH --job-name=rkb_amd_5round
#SBATCH --output=logs/amd_5round_%j.out
#SBATCH --error=logs/amd_5round_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:mi300x:4
#SBATCH --time=2-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G

# 5-round KernelBench baseline on level 1 (AMD/ROCm).
#
#   trial 1        : one-shot KernelBench prompt
#   trials 2..5    : kb_multi_stage repair prompt, using the previous trial
#
# Two ways to provide the model:
#
#   A. external OpenAI-compatible endpoint (no local server)
#        MODEL_URL=http://host:30000/v1 MODEL_NAME=Qwen/Qwen3-Coder-30B-A3B-Instruct \
#        VERSION=amd_base_L1 sbatch --gres=gpu:mi300x:1 scripts/slurm_amd_baseline_5round.sh
#
#   B. local vLLM (ROCm-capable build in its own venv)
#        SERVER_VENV=/home/nr1713/.venvs/vllm_rocm \
#        MODEL_NAME=Qwen/Qwen3-Coder-30B-A3B-Instruct \
#        VERSION=amd_base_L1 sbatch scripts/slurm_amd_baseline_5round.sh
#
# Environment:
#   MODEL_URL (external mode)  OR  SERVER_VENV (local vLLM mode; required)
#   MODEL_NAME      model id / served name (Qwen/Qwen3-Coder-30B-A3B-Instruct)
#   VERSION         experiment label (amd_base_L1)
#   LEVEL           1
#   TRIAL_ROUNDS    5
#   NUM_SAMPLES     1
#   NUM_PROCS       8       (parallel compilations)
#   NUM_ITEMS       unset = all 100 level-1 problems; set e.g. 2 for a dry run
#   RESET           1 to delete the experiment directory first
#   SERVER_PORT     30000
#   SERVER_WAIT     3600 (seconds)
set -uo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
# shellcheck disable=SC1091
source scripts/amd_env.sh

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
VERSION="${VERSION:-amd_base_L1}"
LEVEL="${LEVEL:-1}"
TRIAL_ROUNDS="${TRIAL_ROUNDS:-5}"
NUM_SAMPLES="${NUM_SAMPLES:-1}"
NUM_PROCS="${NUM_PROCS:-8}"
NUM_ITEMS="${NUM_ITEMS:-}"
SERVER_PORT="${SERVER_PORT:-30000}"
SERVER_WAIT="${SERVER_WAIT:-3600}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-}"

IFS=',' read -r -a ALLOC <<< "${CUDA_VISIBLE_DEVICES:-0}"
N_GPUS="${#ALLOC[@]}"

echo "[baseline] host=$(hostname) job=${SLURM_JOB_ID:-} gpus=${CUDA_VISIBLE_DEVICES:-unset} (${N_GPUS})"
echo "[baseline] model=$MODEL_NAME version=$VERSION level=$LEVEL rounds=$TRIAL_ROUNDS items=${NUM_ITEMS:-all}"
rkb_env || true

# --- 5 rounds: trial 1 kernelbench, trials 2..N kb_multi_stage -------------
JOBS=("1 1 kernelbench")
for trial in $(seq 2 "${TRIAL_ROUNDS}"); do
  JOBS+=("$((trial - 1)) ${trial} kb_multi_stage")
done
echo "[baseline] jobs: $(printf '[%s] ' "${JOBS[@]}")"

EXTRA=()
if [ -n "${NUM_ITEMS}" ]; then
  EXTRA+=(--num_items "${NUM_ITEMS}")
fi
if [ "${RESET:-0}" = "1" ]; then
  EXTRA+=(--reset_experiments)
fi
if [ -n "${EXPERIMENT_NAME}" ]; then
  EXTRA+=(--experiment_name "${EXPERIMENT_NAME}")
fi

export MAX_JOBS="${MAX_JOBS:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

SERVER_PID=""
cleanup() {
  if [ -n "${SERVER_PID}" ]; then
    echo "[baseline] stopping vLLM (pid ${SERVER_PID})"
    kill -- "-${SERVER_PID}" 2>/dev/null || kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if [ -n "${MODEL_URL:-}" ]; then
  # --- A. external endpoint: the orchestrator only needs one GPU -----------
  export HIP_VISIBLE_DEVICES="${ALLOC[0]}"
  unset ROCR_VISIBLE_DEVICES
  URL="${MODEL_URL%/}"
  case "${URL}" in
    */v1) SERVICE_URL="${URL}" ;;
    *) SERVICE_URL="${URL}/v1" ;;
  esac
  echo "[baseline] external endpoint ${SERVICE_URL}; eval GPU ${HIP_VISIBLE_DEVICES}"
else
  # --- B. local vLLM: N-1 server GPUs, last GPU for the evaluator ----------
  if [ -z "${SERVER_VENV:-}" ]; then
    echo "[baseline] ERROR: set MODEL_URL (external) or SERVER_VENV (local vLLM)" >&2
    exit 2
  fi
  if [ "${N_GPUS}" -lt 2 ]; then
    echo "[baseline] ERROR: local vLLM mode needs >=2 GPUs (server + evaluator)" >&2
    exit 2
  fi
  TP=$((N_GPUS - 1))
  SERVER_GPUS="$(IFS=,; echo "${ALLOC[*]:0:${TP}}")"
  EVAL_GPU="${ALLOC[$((N_GPUS - 1))]}"

  echo "[baseline] starting vLLM: model=$MODEL_NAME tp=$TP gpus=$SERVER_GPUS"
  # shellcheck disable=SC1091
  source "${SERVER_VENV}/bin/activate"
  export HIP_VISIBLE_DEVICES="${SERVER_GPUS}"
  unset ROCR_VISIBLE_DEVICES
  setsid python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_NAME}" \
    --served-model-name "${MODEL_NAME}" \
    --tensor-parallel-size "${TP}" \
    --host 127.0.0.1 \
    --port "${SERVER_PORT}" \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.90 \
    --dtype bfloat16 &
  SERVER_PID=$!

  echo "[baseline] waiting for server (up to ${SERVER_WAIT}s)"
  attempt=0
  while true; do
    if curl -s -f -m 5 "http://127.0.0.1:${SERVER_PORT}/health" >/dev/null 2>&1 \
      || curl -s -f -m 5 "http://127.0.0.1:${SERVER_PORT}/v1/models" >/dev/null 2>&1; then
      break
    fi
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "[baseline] ERROR: vLLM exited during startup" >&2
      exit 3
    fi
    attempt=$((attempt + 1))
    if [ "${attempt}" -ge "${SERVER_WAIT}" ]; then
      echo "[baseline] ERROR: server not ready after ${SERVER_WAIT}s" >&2
      exit 3
    fi
    sleep 1
  done
  echo "[baseline] server ready"

  # Back to the evaluator venv/interpreter and the evaluator GPU.
  # shellcheck disable=SC1091
  source "${KB_VENV:-$HOME/.venvs/env_kb2}/bin/activate"
  export HIP_VISIBLE_DEVICES="${EVAL_GPU}"
  SERVICE_URL="http://127.0.0.1:${SERVER_PORT}/v1"
  TP_FOR_EVAL="${TP}"
fi

echo "[baseline] service=${SERVICE_URL} eval_gpu=${HIP_VISIBLE_DEVICES:-unset} epoch=$(date -Is)"

# The server is left running for the whole job: generation only. Pausing is not
# needed because the evaluator has its own GPU on this node.
python -m robust_kernelbench.agent.orchestrator \
  --version "${VERSION}" \
  --model_name "${MODEL_NAME}" \
  --parent_prompt_type kernelbench \
  --level "${LEVEL}" \
  --use_online 1 \
  --online_service_url "${SERVICE_URL}" \
  --serving_backend none \
  --num_samples "${NUM_SAMPLES}" \
  --num_procs "${NUM_PROCS}" \
  --num_correct_trials 5 \
  --num_perf_trials 3 \
  --flush_l2 \
  --eval_timeout 1800 \
  --continue_on_error \
  --tensor_parallel_size "${TP_FOR_EVAL:-1}" \
  "${EXTRA[@]}" \
  "${JOBS[@]}"
RC=$?

echo "[baseline] orchestrator exit ${RC}"
echo "[baseline] experiment: ${EXPERIMENT_NAME:-exp_local_L${LEVEL}_${VERSION}_*}"
echo "[baseline] results: experiments/${EXPERIMENT_NAME:-exp_local_L${LEVEL}_${VERSION}_*}/trial_{1..${TRIAL_ROUNDS}}/{generations,compilations,evaluations}.csv"
exit "${RC}"
