"""Tests for tensor and tuple output comparison."""

from __future__ import annotations

import torch

from robust_kernelbench.evaluate_single import (
    EvaluationTimeout,
    _compare_output_sequences,
    _time_limit,
    classify_error,
)
import pytest


def test_single_tensor_match_records_tolerance():
    metadata = {}
    matched, message = _compare_output_sequences(
        torch.ones(2, 2), torch.ones(2, 2), atol=None, rtol=None, metadata=metadata
    )

    assert matched
    assert message == ""
    assert metadata["tolerance_dtype"] == "torch.float32"
    assert metadata["atol"] == 1e-4


def test_tuple_outputs_are_compared_elementwise():
    expected = (torch.ones(2), torch.zeros(1))
    actual = (torch.ones(2), torch.zeros(1))

    matched, _ = _compare_output_sequences(expected, actual, atol=None, rtol=None, metadata={})

    assert matched


def test_tuple_shape_mismatch_is_reported_as_incorrect_not_a_crash():
    expected = (torch.ones(2), torch.ones(3))
    actual = (torch.ones(2), torch.ones(4))

    matched, message = _compare_output_sequences(expected, actual, atol=None, rtol=None, metadata={})

    assert not matched
    assert "shape mismatch" in message


def test_mismatch_records_actionable_diagnostics():
    metadata = {}
    matched, message = _compare_output_sequences(
        torch.zeros(2, 2), torch.full((2, 2), 1e-2), atol=1e-4, rtol=1e-4, metadata=metadata
    )

    assert not matched
    assert "Output mismatch" in message
    assert metadata["atol"] == 1e-4
    assert metadata["rtol"] == 1e-4
    assert metadata["max_abs_diff"] == pytest.approx(1e-2)
    assert metadata["max_rel_diff"] > 0
    assert metadata["mismatch_index"] == 0


def test_error_classification_covers_oom_illegal_and_timeout():
    assert classify_error(RuntimeError("CUDA driver error: out of memory")) == "oom"
    assert classify_error(RuntimeError("CUDA error: an illegal memory access")) == "illegal_access"
    assert classify_error(EvaluationTimeout("too slow")) == "timeout"
    assert classify_error(ValueError("bad")) == "runtime"


def test_time_limit_raises_evaluation_timeout():
    import time

    with pytest.raises(EvaluationTimeout):
        with _time_limit(0.01):
            time.sleep(0.2)
