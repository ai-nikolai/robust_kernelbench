"""Tests for raw timing precision and reference-copy detection."""

from __future__ import annotations

import pytest

from robust_kernelbench.evaluate_single import (
    detect_reference_copy,
    get_timing_stats,
    is_improved,
)


def test_timing_stats_keep_raw_mean_for_speedups():
    stats = get_timing_stats([2.687, 2.692])

    assert stats["mean"] == pytest.approx(2.6895)
    assert stats["mean"] != float(f"{stats['mean']:.3g}")
    assert stats["mean_display"] == 2.69
    assert stats["num_trials"] == 2


def test_improved_defaults_to_any_speedup():
    assert is_improved(2.687, 2.692)


def test_improved_uses_explicit_epsilon():
    assert is_improved(2.0, 2.1, epsilon=0.02)
    assert not is_improved(2.0, 2.01, epsilon=0.02)
    assert not is_improved(2.1, 2.1, epsilon=0.02)


def test_exact_copy_after_normalisation():
    reference = "class Model:\n    pass\n"
    custom = "class Model:\n    # same thing\n    pass\n"

    kind, similarity = detect_reference_copy(reference, custom)

    assert kind == "exact"
    assert similarity == 1.0


def test_semantic_copy_detection():
    assert detect_reference_copy("class Model:\n    pass\n", "ModelNew = Model\n")[0] == "semantic"
    assert (
        detect_reference_copy("class Model:\n    pass\n", "class ModelNew(Model):\n    pass\n")[0]
        == "semantic"
    )


def test_a_real_kernel_is_not_flagged_as_a_copy():
    reference = "class Model:\n    def forward(self, x):\n        return x + 1\n"
    custom = (
        "class ModelNew:\n"
        "    def forward(self, x):\n"
        "        return x * 2\n"
    )

    kind, similarity = detect_reference_copy(reference, custom)

    assert kind is None
    assert 0.0 <= similarity < 1.0
