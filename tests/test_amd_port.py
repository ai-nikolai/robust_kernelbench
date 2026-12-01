"""Tests for the AMD/ROCm port (no GPU required for the first group)."""

from __future__ import annotations

import os

import pytest

from robust_kernelbench.kb_prompts.hardware import gpu_specs


def _torch_importable() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:  # noqa: BLE001 - a broken/missing torch means "skip"
        return False


requires_torch = pytest.mark.skipif(not _torch_importable(), reason="torch is not importable")


def test_mi300x_specs_are_present_and_flagged_amd():
    info = gpu_specs.GPU_SPEC_INFO["MI300X"]
    assert info["GPU Vendor"] == "AMD"
    assert "CDNA" in info["GPU Architecture"]
    assert "192GB" in info["GPU Memory"]
    assert "64" in info["Wavefront Size"]


def test_hardware_prompt_uses_the_specs_vendor():
    from robust_kernelbench.agent.prompts_kb import get_prompt_for_backend

    prompt = get_prompt_for_backend(
        ref_arch_src="class Model: pass",
        backend="cuda",
        option="one_shot",
        precision="fp32",
        include_hardware=True,
        gpu_name="MI300X",
    )

    assert "AMD MI300X" in prompt
    assert "The GPU that will run the kernel is NVIDIA" not in prompt
    # CDNA-specific guidance is appended only for AMD specs.
    assert "wave64" in prompt
    assert "hipcc" in prompt


def test_nvidia_hardware_prompt_is_unchanged():
    from robust_kernelbench.agent.prompts_kb import get_prompt_for_backend

    prompt = get_prompt_for_backend(
        ref_arch_src="class Model: pass",
        backend="cuda",
        option="one_shot",
        precision="fp32",
        include_hardware=True,
        gpu_name="H100",
    )

    assert "NVIDIA H100" in prompt
    assert "wave64" not in prompt


@requires_torch
def test_shard_pairs_are_disjoint_and_complete():
    from robust_kernelbench.evaluate_all import shard_pairs

    pairs = [(pid, sid) for pid in range(1, 21) for sid in range(2)]
    shards = [shard_pairs(pairs, index, 4) for index in range(4)]

    flattened = [pair for shard in shards for pair in shard]
    assert sorted(flattened) == sorted(pairs)
    assert all(len(shard) == len(pairs) // 4 for shard in shards)


@requires_torch
def test_shard_pairs_single_shard_is_identity():
    from robust_kernelbench.evaluate_all import shard_pairs

    pairs = [(1, 0), (2, 0)]
    assert shard_pairs(pairs, 0, 1) == pairs
    assert shard_pairs(pairs, 5, 1) == pairs


@requires_torch
def test_shard_pairs_rejects_bad_index():
    from robust_kernelbench.evaluate_all import shard_pairs

    with pytest.raises(ValueError):
        shard_pairs([(1, 0)], shard_index=2, shard_count=2)


@requires_torch
def test_build_dir_is_normalised_to_absolute(tmp_path, monkeypatch):
    from robust_kernelbench.utils.utils_compile import _absolute_build_dir

    monkeypatch.chdir(tmp_path)
    os.makedirs("experiments/exp/trial_1/kernel", exist_ok=True)

    resolved = _absolute_build_dir("experiments/exp/trial_1/kernel/new")

    assert os.path.isabs(resolved)
    assert resolved == str(tmp_path / "experiments/exp/trial_1/kernel/new")
    assert os.path.isdir(resolved)
    assert _absolute_build_dir(None) is None


@requires_torch
def test_source_path_is_content_addressed_and_readable(tmp_path):
    import inspect

    from robust_kernelbench.utils.utils_compile import _source_path

    source = "def f():\n    return 41 + 1\n"
    first = _source_path(source, str(tmp_path), "kernel")
    second = _source_path(source, str(tmp_path), "kernel")
    other = _source_path(source + "\n# changed\n", str(tmp_path), "kernel")

    assert first == second
    assert first != other
    assert os.path.exists(first)
    with open(first, encoding="utf-8") as handle:
        assert handle.read() == source

    namespace = {}
    exec(compile(source, first, "exec"), namespace)
    assert inspect.getsource(namespace["f"]) == source


@requires_torch
def test_exec_with_real_filename_supports_inspect():
    import inspect

    from robust_kernelbench.utils.utils_evaluate_common import exec_and_get_output
    from robust_kernelbench.utils.utils_compile import _source_path

    source = "def g():\n    return 'amd'\n"
    path = _source_path(source, None, "exec")
    _, _, error = exec_and_get_output(source, {}, filename=path)
    assert error is None

    namespace = {}
    exec(compile(source, path, "exec"), namespace)
    assert inspect.getsource(namespace["g"]) == source


def test_concurrent_appends_produce_a_valid_csv(tmp_path):
    """Sharded evaluation writes to one evaluations.csv from several jobs."""
    import multiprocessing as mp

    import pandas as pd

    path = str(tmp_path / "evaluations.csv")

    def worker(worker_id):
        from robust_kernelbench.artifacts import append_rows

        for row in range(25):
            append_rows(
                pd.DataFrame([{"problem_id": worker_id * 25 + row, "value": worker_id}]),
                path,
            )

    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=worker, args=(index,)) for index in range(4)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=60)

    frame = pd.read_csv(path)
    assert len(frame) == 100
    assert sorted(frame["problem_id"]) == list(range(100))
