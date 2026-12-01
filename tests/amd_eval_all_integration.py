#!/usr/bin/env python
"""End-to-end check of the sharded ``evaluate_all`` path on a GPU node.

Runs the real CLIs (not the library functions) against a throwaway experiment:

1. fetch one KernelBench task and write a correct ``ModelNew`` (reference subclass);
2. ``compile_all`` -> ``compilations.csv``;
3. ``evaluate_all --shard_index 1 --shard_count 2`` -> one row (problem 1 % 2 == 1);
4. ``evaluate_all --shard_index 0 --shard_count 2`` -> no new rows;
5. re-run shard 1 -> resumes, still exactly one row.

Usage::

    PYTHONPATH=. python tests/amd_eval_all_integration.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def run(cmd, cwd, timeout=900):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    return proc


def _metadata_keys(frame) -> list[str]:
    """CSV round-trips ``metadata`` as a Python dict literal, not JSON."""
    import ast

    if "metadata" not in frame.columns or frame.empty:
        return []
    try:
        value = ast.literal_eval(frame["metadata"].iloc[0])
        return sorted(value.keys()) if isinstance(value, dict) else []
    except (ValueError, SyntaxError):
        return []


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--problem-id", type=int, default=1)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)

    workdir = Path(tempfile.mkdtemp(prefix="rkb-evalall-"))
    experiment = "amd_evalall"
    code_dir = workdir / "experiments" / experiment / "trial_1" / "code"
    code_dir.mkdir(parents=True, exist_ok=True)

    from robust_kernelbench.rocm import configure_rocm_env, describe_environment

    configure_rocm_env()
    print("[evalall] environment:", json.dumps(describe_environment(), indent=2, default=str))

    from robust_kernelbench.agent.inference_common import load_dataset_for_level

    dataset = load_dataset_for_level(args.level)
    row = next(sample for sample in dataset if int(sample["problem_id"]) == args.problem_id)
    custom = row["code"] + "\n\nclass ModelNew(Model):\n    pass\n"
    (code_dir / f"{args.problem_id}__sample_0.py").write_text(custom)
    print(f"[evalall] task {row['name']} -> {code_dir}")

    results = {"workdir": str(workdir), "task": row["name"], "steps": {}}

    compile_cmd = [
        sys.executable, "-m", "robust_kernelbench.compile_all",
        "--experiment_name", experiment, "--trial", "1", "--level", str(args.level),
        "--num_processes", "1",
    ]
    proc = run(compile_cmd, cwd=workdir)
    results["steps"]["compile"] = {"returncode": proc.returncode, "tail": proc.stdout[-1500:]}
    print(f"[evalall] compile rc={proc.returncode}")

    eval_cmd = [
        sys.executable, "-m", "robust_kernelbench.evaluate_all",
        "--experiment_name", experiment, "--trial", "1", "--level", str(args.level),
        "--num_correct_trials", "2", "--num_perf_trials", "3", "--timeout", "300",
    ]
    shard_cmd = lambda index, count: eval_cmd + ["--shard_index", str(index), "--shard_count", str(count)]

    import pandas as pd

    evals = workdir / "experiments" / experiment / "trial_1" / "evaluations.csv"
    target_shard = args.problem_id % 2
    other_shard = 1 - target_shard

    for label, index, count, expected_rows in (
        ("other_shard", other_shard, 2, 0),
        ("target_shard", target_shard, 2, 1),
        ("target_shard_resume", target_shard, 2, 1),
    ):
        proc = run(shard_cmd(index, count), cwd=workdir)
        rows = len(pd.read_csv(evals)) if evals.exists() else 0
        ok = proc.returncode == 0 and rows == expected_rows
        results["steps"][label] = {
            "returncode": proc.returncode,
            "rows": rows,
            "expected_rows": expected_rows,
            "ok": ok,
        }
        print(f"[evalall] {label}: rc={proc.returncode} rows={rows} expected={expected_rows} ok={ok}")
        if not ok:
            print(proc.stdout[-2000:])
            print(proc.stderr[-2000:])

    if evals.exists():
        frame = pd.read_csv(evals)
        expected_columns = (
            "metadata",
            "correctness_status",
            "improved",
            "is_reference_copy",
            "runtime",
            "runtime_original",
        )
        results["evaluations"] = {
            "rows": len(frame),
            "compiled": bool(frame["compiled"].all()),
            "correctness": bool(frame["correctness"].all()),
            "columns_present": all(column in frame.columns for column in expected_columns),
            "metadata_keys": _metadata_keys(frame),
        }
        print("[evalall] evaluations:", results["evaluations"])

    ok = all(step.get("ok", step.get("returncode") == 0) for step in results["steps"].values())
    ok = ok and results.get("evaluations", {}).get("correctness", False)
    ok = ok and results.get("evaluations", {}).get("columns_present", False)
    results["ok"] = ok
    print("[evalall]", "PASS" if ok else "FAIL")

    out = REPO_ROOT / "logs" / f"amd_evalall_{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"[evalall] wrote {out}")

    if not args.keep:
        shutil.rmtree(workdir, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
