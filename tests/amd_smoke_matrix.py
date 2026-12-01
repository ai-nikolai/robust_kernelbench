#!/usr/bin/env python
"""AMD/ROCm smoke matrix for the robust_kernelbench evaluation harness.

Run on a GPU node (see ``scripts/slurm_amd_smoke.sh``):

    PYTHONPATH=. python tests/amd_smoke_matrix.py

Checks, in order:

1. plain PyTorch ``ModelNew`` (no compiler involved);
2. semantic reference copy detection (``is_reference_copy``);
3. CUDA-style inline extension -- hipified by ``cpp_extension`` on ROCm;
4. Triton kernel defined in the generated module;
5. ``torch.compile`` kernel;
6. the ``evaluate_single`` CLI with **relative** build directories;
7. the same CLI with **absolute** build directories.

Each case asserts compile/correctness/timing, and the CLI cases assert that a
row was written to ``evaluations.csv``.  Exit code is non-zero if anything fails.
The output is a small JSON document (``--json-out``) plus a human table.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

REF_SRC = """
import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, a, b):
        return a + b


def get_init_inputs():
    return []


def get_inputs():
    return [torch.randn(1_048_576), torch.randn(1_048_576)]
"""

TORCH_SRC = """
import torch
import torch.nn as nn


class ModelNew(nn.Module):
    def forward(self, a, b):
        return torch.add(a, b)
"""

COPY_SRC = REF_SRC + """

class ModelNew(Model):
    pass
"""

CUDA_SRC = r"""
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_cuda_source = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void add_kernel(const float* a, const float* b, float* out, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b) {
    auto out = torch::empty_like(a);
    long n = a.numel();
    const int threads = 256;
    const long blocks = (n + threads - 1) / threads;
    add_kernel<<<blocks, threads>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}
'''

_cpp_source = "torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b);"

_ext = load_inline(
    name="amd_smoke_add_cuda",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["add_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def forward(self, a, b):
        return _ext.add_cuda(a, b)
"""

TRITON_SRC = """
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def add_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(out_ptr + offsets, tl.load(a_ptr + offsets, mask=mask) + tl.load(b_ptr + offsets, mask=mask), mask=mask)


class ModelNew(nn.Module):
    def forward(self, a, b):
        out = torch.empty_like(a)
        n = a.numel()
        add_kernel[(triton.cdiv(n, 1024),)](a, b, out, n, BLOCK=1024)
        return out
"""

COMPILE_SRC = """
import torch
import torch.nn as nn


@torch.compile
def fused_add(a, b):
    return a + b


class ModelNew(nn.Module):
    def forward(self, a, b):
        return fused_add(a, b)
"""


def _run_case(case, ref_src, custom_src, workdir, kind="kernel", expect_copy=None):
    from robust_kernelbench.evaluate_single import eval_kernel_against_ref

    build_ref = Path(workdir) / "kernel" / f"{case}_ref"
    build_new = Path(workdir) / "kernel" / f"{case}_new"
    record = {"case": case, "kind": kind, "status": "fail"}
    started = time.time()
    try:
        result = eval_kernel_against_ref(
            original_model_src=ref_src,
            custom_model_src=custom_src,
            seed_num=42,
            num_correct_trials=2,
            num_perf_trials=5,
            verbose=True,
            measure_performance=True,
            build_dir=build_ref,
            build_dir_new=build_new,
            flush_l2=True,
        )
        record.update(
            {
                "compiled": bool(result.compiled),
                "correctness": bool(result.correctness),
                "correctness_status": result.correctness_status,
                "runtime_ms": result.runtime,
                "runtime_original_ms": result.runtime_original,
                "is_reference_copy": result.is_reference_copy,
                "improved": bool(result.improved),
                "error_kind": result.metadata.get("error_kind"),
                "error": result.main_error,
                "hardware": result.metadata.get("hardware"),
                "backend": result.metadata.get("backend"),
                "gcn_arch": result.metadata.get("gcn_arch"),
            }
        )
        ok = bool(result.compiled and result.correctness)
        if kind == "kernel":
            ok = ok and result.runtime > 0
        if expect_copy is not None:
            ok = ok and result.is_reference_copy == expect_copy
        record["status"] = "pass" if ok else "fail"
    except Exception as exc:  # noqa: BLE001 - the matrix reports failures
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
    record["seconds"] = round(time.time() - started, 2)
    print(f"[matrix] {case}: {record['status']} ({record['seconds']}s)", flush=True)
    return record


def _read_eval_row(experiment: str, cwd: Path, trial: int = 1):
    import pandas as pd

    path = cwd / "experiments" / experiment / f"trial_{trial}" / "evaluations.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df.iloc[-1].to_dict() if len(df) else None


def _run_cli_case(case, experiment, relative, workdir):
    ref = REPO_ROOT / "robust_kernelbench" / "kb_prompts" / "model_ex_add.py"
    new = REPO_ROOT / "robust_kernelbench" / "kb_prompts" / "model_new_ex_add.py"
    cwd = Path(workdir) / "cli"
    cwd.mkdir(parents=True, exist_ok=True)
    build_ref = f"experiments/{experiment}/trial_1/kernel/1__sample__ref_kernel"
    build_new = f"experiments/{experiment}/trial_1/kernel/1__sample_0_solution_kernel"
    if not relative:  # absolute build dirs, same experiment layout
        build_ref = str(cwd / build_ref)
        build_new = str(cwd / build_new)

    cmd = [
        sys.executable,
        "-m",
        "robust_kernelbench.evaluate_single",
        "--original_path", str(ref),
        "--new_path", str(new),
        "--experiment", experiment,
        "--trial", "1",
        "--level", "1",
        "--problem_id", "1",
        "--sample_id", "0",
        "--build_dir", build_ref,
        "--build_dir_new", build_new,
        "--num_correct_trials", "2",
        "--num_perf_trials", "3",
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    record = {"case": case, "kind": "cli", "status": "fail"}
    started = time.time()
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=900)
    row = _read_eval_row(experiment, cwd)
    record.update(
        {
            "returncode": proc.returncode,
            "relative_build_dirs": relative,
            "row": None if row is None else {
                k: row.get(k) for k in ("compiled", "correctness", "correctness_status", "runtime")
            },
        }
    )
    if row is None:
        record["stderr_tail"] = "\n".join(proc.stderr.strip().splitlines()[-15:])
    else:
        ok = (
            proc.returncode == 0
            and bool(row.get("compiled"))
            and bool(row.get("correctness"))
            and float(row.get("runtime") or 0) > 0
        )
        record["status"] = "pass" if ok else "fail"
    record["seconds"] = round(time.time() - started, 2)
    print(f"[matrix] {case}: {record['status']} ({record['seconds']}s)", flush=True)
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", default=None, help="Write the full result matrix here.")
    parser.add_argument("--workdir", default=None, help="Scratch directory (default: mktemp -d).")
    parser.add_argument("--keep", action="store_true", help="Keep the scratch directory.")
    parser.add_argument("--skip-cli", action="store_true", help="Skip the two CLI subprocess cases.")
    args = parser.parse_args(argv)

    workdir = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="rkb-amd-smoke-"))
    workdir.mkdir(parents=True, exist_ok=True)

    env = os.environ
    env.setdefault("TORCH_EXTENSIONS_DIR", str(workdir / "torch_extensions"))
    env.setdefault("TRITON_CACHE_DIR", str(workdir / "triton"))
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(workdir / "torchinductor"))

    from robust_kernelbench.rocm import configure_rocm_env, describe_environment

    configured = configure_rocm_env()
    environment = describe_environment()
    print("[matrix] environment:", json.dumps(environment, indent=2, default=str), flush=True)

    cases = [
        _run_case("torch_plain", REF_SRC, TORCH_SRC, workdir),
        _run_case("reference_copy", REF_SRC, COPY_SRC, workdir, expect_copy="semantic"),
        _run_case("cuda_inline", REF_SRC, CUDA_SRC, workdir),
        _run_case("triton", REF_SRC, TRITON_SRC, workdir),
        _run_case("torch_compile", REF_SRC, COMPILE_SRC, workdir),
    ]
    if not args.skip_cli:
        cases.append(_run_cli_case("cli_relative_build_dirs", "amd_smoke_rel", True, workdir))
        cases.append(_run_cli_case("cli_absolute_build_dirs", "amd_smoke_abs", False, workdir))

    passed = sum(1 for case in cases if case["status"] == "pass")
    summary = {
        "ok": passed == len(cases),
        "passed": passed,
        "total": len(cases),
        "environment": environment,
        "configured_env": configured,
        "workdir": str(workdir),
        "cases": cases,
    }

    print("\n[matrix] summary")
    for case in cases:
        detail = case.get("error_kind") or case.get("error") or ""
        print(f"  {case['status']:4s}  {case['case']:28s} {detail}")
    print(f"[matrix] {passed}/{len(cases)} passed")

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(summary, indent=2, default=str))
        print(f"[matrix] wrote {args.json_out}")

    if not args.keep and args.workdir is None:
        shutil.rmtree(workdir, ignore_errors=True)

    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
