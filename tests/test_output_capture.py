"""Tests for the compile/exec output-capture helpers."""

from __future__ import annotations

from robust_kernelbench.utils.utils_evaluate_common import (
    compile_and_get_output,
    exec_and_get_output,
)


def test_compile_and_get_output_returns_syntax_error():
    compiled, output, error = compile_and_get_output("def broken(", "<test>", "exec")

    assert compiled is None
    assert output == ""
    assert isinstance(error, SyntaxError)


def test_exec_and_get_output_captures_python_and_native_output():
    result, output, error = exec_and_get_output(
        "import os\nprint('python-line')\nos.system('printf native-line')",
        {},
    )

    assert result is None
    assert error is None
    assert "python-line" in output
    assert "native-line" in output
