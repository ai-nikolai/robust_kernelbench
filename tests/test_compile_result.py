"""Regression test for compile-result diagnostics.

A generated kernel with a syntax error never reaches the execution stage, so the
runtime output is ``None``.  ``CompileResult`` requires strings; without
coercion pydantic raises and the real compiler diagnostic is lost.
"""

from __future__ import annotations

import torch

from robust_kernelbench.utils.utils_compile import run_compilation


def test_syntax_error_keeps_compile_diagnostics(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "cpu-test")

    result = run_compilation("cpu", "def broken(:\n    pass\n", {}, str(tmp_path))

    assert result.compiled is False
    assert result.model_new_available is False
    assert result.main_output_runtime == ""
    assert "SyntaxError" in result.main_error
    assert "SyntaxError" in result.main_traceback
