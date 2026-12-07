# AMD / ROCm port

Status: working tree for the AMD port of the v2 harness.

| | |
|---|---|
| Checkout | `/home/nr1713/robust_kernelbench-v2` |
| Branch | `amd-port` |
| Base commit | `50d802c` (`origin/v2`, also the tip of `origin/v2.2-datasets`) |
| Stable root | `ROBUST_KERNELBENCH_ROOT=/home/nr1713/robust_kernelbench-v2` |
| Hardware | 1 × `hx6-a05-01`, 8 × AMD Instinct MI300X (192 GB, gfx942), Slurm partition `gpu` |
| Stack | ROCm 7.2.4 (`/opt/rocm-7.2.4`), torch 2.12.1+rocm7.2, Triton 3.7.1, hipcc |

The legacy `main` checkout (`1497dbb`) is untouched and is **not** used by this port.

> PyTorch exposes the CUDA API names on ROCm, so the harness needed almost no
> logic changes. The port is environment plumbing, path normalisation, prompt
> metadata, and cluster scripts.

---

## 1. For optimizer-agent (interface contract)

`optimizer_agent` couples through `ROBUST_KERNELBENCH_ROOT` only. Point it at
`/home/nr1713/robust_kernelbench-v2` and keep that path stable.

**Always set `PYTHONPATH=$ROBUST_KERNELBENCH_ROOT`.** The shared venv has an
*editable* `robust_kernelbench` install that maps to the legacy checkout:

```
~/.venvs/env_kb2/lib/python3.12/site-packages/__editable___robust_kernelbench_0_2_0_finder.py
  MAPPING = {'robust_kernelbench': '/home/nr1713/robust_kernelbench', ...}
```

`PYTHONPATH` takes precedence (`PathFinder` runs before the appended editable
finder), which is what `scripts/amd_env.sh` exports.

Guaranteed unchanged and covered by tests:

| Surface | Status |
|---|---|
| `from robust_kernelbench.inference_common import load_dataset_for_level` | unchanged (`agent/inference_common.py`, shim re-exports) |
| rows expose `problem_id`, `name`, `code` | unchanged (`tasks.load_tasks` validates them) |
| `from robust_kernelbench.evaluate_single import eval_kernel_against_ref` | unchanged signature |
| `metadata`: `error`, `error_kind`, `max_abs_diff`, `max_rel_diff`, `mismatch_index`, `trial`, `seed`, `correctness_status`, `trial_results`, `timeout_s` | unchanged; AMD adds `backend`, `hip_version`, `gcn_arch`, `hardware` |
| attributes `improved`, `is_reference_copy` | unchanged |
| CLI flags `--original_path --new_path --experiment --trial --problem_id --sample_id --level --build_dir --build_dir_new --num_correct_trials --num_perf_trials` | unchanged |
| CLI exit code | `0` when a row was written, non-zero otherwise (unchanged) |

Two behaviour changes you should know about (both bug fixes, not contract changes):

1. **Build directories are normalised to absolute paths.** Relative
   `--build_dir` / `--build_dir_new` now work; previously they produced
   `<build_dir>/<build_dir>/main.cpp` on torch 2.12.
2. **ROCm metadata keys** are added to `metadata` when `torch.version.hip` is set.

---

## 2. What changed

| File | Change |
|---|---|
| `robust_kernelbench/rocm.py` (new) | ROCm detection, `ROCM_HOME`, `PYTORCH_ROCM_ARCH`, cache dirs, visibility warning, `describe_environment()`; puts `compat/include` on `CPATH` and creates `libcudart.so`/`libcublas.so` linker shims on `LIBRARY_PATH` |
| `robust_kernelbench/compat/include/device_launch_parameters.h` (new) | empty shim for a header CUDA ships but ROCm does not (hipify leaves the include) |
| `robust_kernelbench/__init__.py` | calls `configure_rocm_env()` at import (fills only unset vars; no-op on CUDA) |
| `robust_kernelbench/utils/utils_compile.py` | new `_absolute_build_dir()`; both loaders normalise the build dir and execute generated code from a content-addressed file (fixes Triton `@jit` + readable tracebacks) |
| `robust_kernelbench/utils/utils_evaluate_common.py` | `exec_and_get_output(..., filename=...)` so generated code gets a real `co_filename` |
| `robust_kernelbench/evaluate_single.py` | absolute build dirs at the public boundary; records `hardware`, `backend`, `hip_version`, `gcn_arch` |
| `robust_kernelbench/evaluate_all.py` | absolute build dirs; new `--shard_index` / `--shard_count` + `shard_pairs()`; locked CSV creation |
| `robust_kernelbench/artifacts.py` | `exclusive_lock()` around CSV appends so sharded jobs cannot interleave rows |
| `robust_kernelbench/agent/prompts_kb.py` | `gpu_vendor` context; CDNA guidance appended for AMD specs |
| `robust_kernelbench/kb_prompts/prompts.toml` | hardware header is vendor-neutral (`{gpu_vendor}`) |
| `robust_kernelbench/kb_prompts/hardware/gpu_specs.py` | new `MI300X` entry (CDNA 3, 304 CUs, wave64, 192 GB, 5.3 TB/s) |
| `conftest.py` | `has_cuda_toolkit()` also accepts `hipcc`, so GPU/compile tests run on ROCm |
| `requirements_rocm.txt` (new) | non-CUDA dependency set; **do not** use `requirements.txt` on AMD |
| `scripts/amd_env.sh` (new) | sourceable environment (venv, PYTHONPATH, ROCm, caches, GPU visibility) |
| `scripts/slurm_amd_{smoke,compile,eval,pipeline}.sh` (new) | Slurm entry points for this cluster |
| `scripts/slurm_amd_tests.sh` (new) | runs the pytest suite + the sharded `evaluate_all` integration check on a GPU node |
| `tests/amd_smoke_matrix.py` (new) | the GPU smoke matrix (7 cases) |
| `tests/amd_eval_all_integration.py` (new) | real-CLI compile -> sharded evaluate -> resume check |
| `tests/fake_openai_server.py` (new) | offline OpenAI-compatible stub for generation/plumbing dry runs |
| `tests/simple_hf_openai_server.py` (new) | tiny transformers-backed OpenAI server for a quick real-model check (e.g. Qwen3-0.6B) |
| `tests/test_rocm_bootstrap.py`, `tests/test_amd_port.py` (new) | unit tests (CPU-safe parts + GPU-guarded parts) |

Design rule: **explicit environment always wins**. `configure_rocm_env()` only
fills unset variables, so a launcher/container/optimizer-agent setting
`PYTORCH_ROCM_ARCH` or `TORCH_EXTENSIONS_DIR` is never overridden.

---

## 3. Environment

```bash
cd /home/nr1713/robust_kernelbench-v2
source scripts/amd_env.sh            # optional arg: GPU index, e.g. 1
rkb_env                              # torch/ROCm/device summary (needs a GPU node)
```

The AMD Slurm scripts pin their working directory with `#SBATCH --chdir` (and
honour `ROBUST_KERNELBENCH_ROOT`), so results always land in this checkout's
`experiments/` regardless of where `sbatch` was invoked.

`scripts/amd_env.sh` sets:

| Variable | Default |
|---|---|
| `ROBUST_KERNELBENCH_ROOT` | repo root |
| `PYTHONPATH` | `$ROBUST_KERNELBENCH_ROOT` first |
| `ROCM_HOME` / `ROCM_PATH` | `/opt/rocm` (→ `/opt/rocm-7.2.4`) |
| `PYTORCH_ROCM_ARCH` | `gfx942` (override with `KB_ROCM_ARCH`) |
| `KB_CACHE_ROOT` | `${TMPDIR:-/tmp}/rkb-$USER` |
| `TORCH_EXTENSIONS_DIR` / `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` | under `KB_CACHE_ROOT` |
| `HF_HOME` | `~/.cache/huggingface` (persistent; datasets are reused) |
| `HIP_VISIBLE_DEVICES` | mirrored from Slurm's `CUDA_VISIBLE_DEVICES`; `ROCR_VISIBLE_DEVICES` is unset |

Inside a Slurm allocation you normally do **not** set `KB_GPU` — the cgroup only
exposes the allocated GPUs and the script mirrors the allocation. Use
`source scripts/amd_env.sh 3` (or `KB_GPU=3`) only when you hold the whole node
(e.g. `--gres=gpu:mi300x:8`) and want to pin one device.

**Storage:** `/home` has a per-user quota of roughly 100 GB, which is not
enough for a 30B checkpoint plus a container image. Use `/projects` (3 TB,
persistent, mounted on the GPU node). The GPU node's `/tmp` is large (412 GB)
but **private to each Slurm job** on this cluster, so it is only scratch: a SIF
or checkpoint left there disappears when the job ends.
For the baseline we use:

```bash
export KB_HF_HOME=/projects/nr1713/rkb/hf          # model weights
export APPTAINER_CACHEDIR=/projects/nr1713/rkb/apptainer
# SIF: /projects/nr1713/rkb/containers/sglang-rocm724.sif
```

`KB_HF_HOME` is honoured by `scripts/amd_env.sh`; an explicitly exported
`HF_HOME` always wins.

There is no conda, no `module`, and no per-job scratch GRES on this cluster.
The analysis extras (`matplotlib 3.11.2`, `seaborn 0.13.2`) were installed into
`~/.venvs/env_kb2` so the analysis + test suite runs without a second venv.
The login node cannot import torch (missing `libatomic.so.1`); every GPU command
must go through `srun`/`sbatch` on partition `gpu`.

---

## 4. Running

Submit from the repository root (`mkdir -p logs` once).

**Smoke matrix** (compile, correctness, timing, CLI paths):

```bash
mkdir -p logs
sbatch scripts/slurm_amd_smoke.sh
# results: logs/amd_smoke_<job>.out and logs/amd_smoke_<job>.json
```

**Compile** a trial's generated kernels:

```bash
EXP=exp_amd_v1 TRIAL=1 NUM_PROCS=16 sbatch scripts/slurm_amd_compile.sh
```

**Evaluate**, one job per MI300X (the harness is sequential per GPU):

```bash
for i in $(seq 0 7); do
  EXP=exp_amd_v1 TRIAL=1 SHARD_INDEX=$i SHARD_COUNT=8 sbatch scripts/slurm_amd_eval.sh
done
```

Each shard writes rows to the same `evaluations.csv` (problem-id modulo shard
count); appends take an advisory `flock`, and re-running a shard skips rows
already present. To run the whole suite plus a real sharded end-to-end check:

```bash
sbatch scripts/slurm_amd_tests.sh
```

**End-to-end** against an OpenAI-compatible endpoint:

```bash
KB_MODEL_URL=http://host:30000/v1 MODEL_NAME=Qwen/Qwen3-Coder-30B-A3B-Instruct \
VERSION=amd_v1 LEVEL=1 JOBS="1 1 kernelbench" sbatch scripts/slurm_amd_pipeline.sh
```

For a locally served model, install a ROCm-capable vLLM/SGLang in a **separate**
venv (it pins its own torch), or use an Apptainer image. The lmsysorg image
matching this cluster is `lmsysorg/sglang:v1.0.0-rocm724-mi30x` (ROCm 7.24,
MI300X); it lives at:

```bash
/projects/nr1713/rkb/containers/sglang-rocm724.sif
```

Build it in a GPU job with the build temp on job-local `/tmp` (fast) and the
SIF on `/projects` (persistent), with at least 128 GB of RAM for `mksquashfs`.
The login node's `/tmp` is too small (60 GB) and unpacking onto `/projects`
directly is very slow:

```bash
export APPTAINER_CACHEDIR=/projects/nr1713/rkb/apptainer
export APPTAINER_TMPDIR=/tmp/rkb-build          # job-local
apptainer pull --force /projects/nr1713/rkb/containers/sglang-rocm724.sif \
  docker://lmsysorg/sglang:v1.0.0-rocm724-mi30x
```

A vLLM alternative (ROCm 7.0 user-space, compatible with the 7.2.4 driver) is
`rocm/vllm:rocm7.0.0_vllm_0.11.1_20251103`; point `SERVER_IMAGE` at its SIF and
leave `SERVER_STACK=vllm`. On this node vLLM's aiter fast path is broken
(`ModuleNotFoundError: aiter.jit.module_moe_ck2stages_*` during engine init),
so export `VLLM_ROCM_USE_AITER=0`; the script forwards it into the container.
With that, Qwen3-Coder-30B-A3B serves on one MI300X (ready ~120 s,
~19 tok/s single stream steady state) using `SERVER_EXTRA_ARGS="--enforce-eager"`.

For a quick "is any LLM answering?" check without vLLM/SGLang:

```bash
python tests/simple_hf_openai_server.py --model Qwen/Qwen3-0.6B --port 30127
curl -s localhost:30127/v1/models
```

`slurm_amd_baseline_5round.sh` supports the container directly with
`SERVER_IMAGE=... SERVER_STACK=sglang`; it binds `$HOME`, `/projects` and
`$TMPDIR` into the container and runs `python -m sglang.launch_server`.

For a venv instead, start the server on one GPU and pass
`KB_MODEL_URL=http://localhost:30000/v1 SERVING_BACKEND=vllm`.

**5-round baseline** (trial 1 `kernelbench`, trials 2–5 `kb_multi_stage`), the
canonical KernelBench protocol used by the paper scripts:

```bash
# external endpoint (1 GPU)
MODEL_URL=http://host:30000/v1 MODEL_NAME=Qwen/Qwen3-Coder-30B-A3B-Instruct \
VERSION=amd_base_L1 sbatch --gres=gpu:mi300x:1 scripts/slurm_amd_baseline_5round.sh

# local server (N-1 server GPUs, last GPU for evaluation; TP must divide heads)
SERVER_VENV=/home/nr1713/.venvs/vllm_rocm MODEL_NAME=Qwen/Qwen3-Coder-30B-A3B-Instruct \
VERSION=amd_base_L1 sbatch --gres=gpu:mi300x:3 scripts/slurm_amd_baseline_5round.sh

# or an Apptainer image (the lmsysorg ROCm 7.24 MI300X image matches this stack)
SERVER_IMAGE=$HOME/containers/sglang-rocm724.sif SERVER_STACK=sglang \
MODEL_NAME=Qwen/Qwen3-Coder-30B-A3B-Instruct \
VERSION=amd_base_L1 sbatch --gres=gpu:mi300x:3 scripts/slurm_amd_baseline_5round.sh

# plumbing dry run: 2 problems, 2 rounds, no real model
# (tests/fake_openai_server.py + MODEL_URL, NUM_ITEMS=2 TRIAL_ROUNDS=2)
```

Results land in
`experiments/exp_local_L1_<VERSION>_<model>_kernelbench_API1/trial_{1..5}/`.
Round 1 is the one-shot baseline; rounds 2–5 are the multi-stage repairs.

Per-trial numbers (correct for subsets, unlike the upstream `*_global` columns
which assume 100 problems):

```bash
python scripts/amd_baseline_summary.py experiments/exp_local_L1_<VERSION>_* \
  --csv analysis_output/<VERSION>_summary.csv
```

---

## 5. Verified behaviour on MI300X

`scripts/slurm_amd_smoke.sh` on `hx6-a05-01` (job 1527), 7/7 cases pass:

| Case | Result |
|---|---|
| plain PyTorch `ModelNew` | pass, `runtime` 0.0199 ms |
| semantic reference copy | pass, `is_reference_copy="semantic"` |
| `cpp_extension.load_inline` (CUDA source) | pass, hipified (`cuda.cu` → `hip.hip`, `--offload-arch=gfx942`), 0.0130 ms |
| Triton kernel | pass, 0.0337 ms |
| `torch.compile` kernel | pass, 0.0846 ms |
| `evaluate_single` CLI, **relative** build dirs | pass, `compiled=True, correctness=True` |
| `evaluate_single` CLI, **absolute** build dirs | pass, `compiled=True, correctness=True` |

Reference vector-add (1 M fp32 elements) is ~0.0072 ms, i.e. ~1.7 TB/s of the
5.3 TB/s peak for a 12 MB traffic kernel.

The earlier standalone probe also showed the few-shot tiled-matmul example
hipifying cleanly (`0 unsupported CUDA calls`, `1 replaced launch`) and failing
only on the nvcc-only `--ptxas-options=-v` flag — see limitations.

---

## 6. Known limitations / notes

- **nvcc-only flags do not hipify.** `torch` rewrites `-DCUDA…` flags only. The
  few-shot tiled-matmul prompt example passes `--ptxas-options=-v`, which hipcc
  rejects; it is not used by the default `kernelbench` one-shot prompt (that uses
  the clean `model_new_ex_add.py`). Prefer `--save-temps`/no flags in generated
  code. Inline PTX (`asm(...)`) also will not build.
- **CUDA-only headers.** Generated kernels often `#include
  <device_launch_parameters.h>`; hipify maps `cuda_runtime.h` but not this one,
  so hipcc fails with "file not found". An empty header on `CPATH`
  (`robust_kernelbench/compat/include`) keeps those kernels compiling without
  editing the generated source. In the first unshimmed trial only 4/18
  representative kernels compiled; the failures were dominated by this header.
- **`-lcudart` / `-lcublas` in extra_ldflags.** Generated kernels often pass
  CUDA library names that hipify does not rewrite. On ROCm the harness creates
  `libcudart.so -> libamdhip64.so`, `libcublas.so -> libhipblas.so` (plus
  curand/cufft/cusparse/cusolver/nccl) under `$KB_CACHE_ROOT/compat/lib` and
  prepends it to `LIBRARY_PATH`.
- **Do not use `--eval_mem_gb` on ROCm.** The evaluator's `RLIMIT_AS` cap (64 GB
  by default upstream) breaks HIP: a kernel that runs and produces a wrong
  answer with no limit becomes a runtime error or SIGSEGV under the cap. The
  AMD scripts default `EVAL_MEM_GB=0` (unlimited).
- **`RLIMIT_AS` plus `expandable_segments:True` fails on CUDA too.** A nonzero
  `--eval_mem_gb` together with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  makes the first CUDA allocation fail with `CUDA driver error: out of memory`
  even on an idle H200. `evaluate_all` now switches the eval child to fixed
  segments when a cap is set, and the launchers default to
  `expandable_segments:False` whenever `EVAL_MEM_GB>0`. This mismatch caused the
  science benchmark's 228/228 OOM rows; the same kernel passes with a 24 GB cap
  once expandable segments are off (and also passes with no cap).
- **Triton needs a real file.** Before this port, generated modules were
  `exec`'d with `co_filename="<string>"`, so `inspect.getsourcelines` (used by
  Triton's `@jit`) failed with *"@jit functions should be defined in a Python
  file"*. Generated code now executes from a content-addressed file in the build
  dir (or a temp dir), which also improves tracebacks. This was a latent bug on
  CUDA too.
- **Wave64.** CDNA wavefronts are 64 lanes; CUDA kernels that hardcode
  `warpSize == 32` reductions/shuffles are wrong or slow. The MI300X hardware
  prompt now states this explicitly.
- **Serving stack.** The shared venv has no vLLM/SGLang. ROCm builds exist, but
  should live in their own venv; the pipeline script defaults to a remote
  endpoint.
- **Timing policy** is the v2 default: 5 correctness trials, 3 perf trials, L2
  flushed between timed trials, dtype-aware tolerances. Absolute numbers are not
  comparable with published H100/L40S KernelBench results; speedups are
  same-device.
- **`requirements.txt` is CUDA-only.** Use `requirements_rocm.txt`.
- **Legacy scripts** (`scripts/slurm_job_v2.sh`, `scripts/slurm_job_v11_*.sh`)
  still assume conda, `/hx2-weka`, `nvidia-smi` and `scratch` GRES; use the
  `slurm_amd_*` scripts instead.

---

## 7. Handoff text (for `benchmarking/ROBUST_KERNELBENCH_AMD_HANDOFF.md`)

> The AMD port lives in `/home/nr1713/robust_kernelbench-v2` on branch
> `amd-port`, **HEAD `59d47e5`** (base `origin/v2` = `50d802c`). Set
> `ROBUST_KERNELBENCH_ROOT` to that path **and** put it first on `PYTHONPATH`
> (the venv's editable install points at the old `main` checkout). The interface
> you use is unchanged: `load_dataset_for_level`, `eval_kernel_against_ref`, the
> `metadata` keys, `improved`/`is_reference_copy`, and the `evaluate_single` CLI
> flags. Build dirs are normalised to absolute paths.
>
> On ROCm the package automatically applies three compatibility fixes, all
> verified end to end: an empty `<device_launch_parameters.h>` on `CPATH`,
> `libcudart.so`/`libcublas.so` symlinks on `LIBRARY_PATH`, and `EVAL_MEM_GB=0`
> in the AMD scripts (the evaluator's `RLIMIT_AS` cap breaks HIP's
> virtual-address reservations). Do not re-enable `--eval_mem_gb`.
>
> Serving: **vLLM 0.11.1 ROCm 7.0 works** with
> `rocm/vllm:rocm7.0.0_vllm_0.11.1_20251103`
> (`/projects/nr1713/rkb/containers/vllm-rocm7.0.0-0.11.1.sif`),
> `VLLM_ROCM_USE_AITER=0` (the aiter JIT MoE build is broken on this node) and
> `--enforce-eager`. Two GPUs: TP=1 server + one evaluator. SGLang is **not**
> usable here (TP=2 fails in RCCL, TP=1 hangs on completion), so keep
> `SERVER_STACK=vllm`.
>
> Baseline already run (18-problem representative subset, 5 rounds,
> `VERSION=amd_base_L1_rep_vllm`): trial 1 built 15/18, 7/15 correct, speedup
> mean 0.54x / median 0.70x; trials 2-5 did not improve on one-shot. Full level 1
> is not yet run. Known loose end: a few compile children crash and are recorded
> with empty metadata (one problem id recurs) - classify them as infrastructure
> failures if that matters.
>
> Validation: `sbatch scripts/slurm_amd_smoke.sh` (7/7), and
> `sbatch scripts/slurm_amd_tests.sh` (pytest + sharded `evaluate_all`).
> Baseline: `VERSION=... FILTER=1 sbatch --gres=gpu:mi300x:2
> scripts/slurm_amd_baseline_5round.sh`. Results summary:
> `python scripts/amd_baseline_summary.py experiments/exp_local_L1_<VERSION>_*`.
