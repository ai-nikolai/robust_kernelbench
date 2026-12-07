"""Unit tests for the ROCm/AMD environment bootstrap.

These run on CPU-only login nodes: ``robust_kernelbench.rocm`` never imports
torch unless it is already imported.
"""

from __future__ import annotations

import os

import pytest

from robust_kernelbench import rocm


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (
        "KB_ROCM_DISABLE",
        "ROCM_HOME",
        "ROCM_PATH",
        "PYTORCH_ROCM_ARCH",
        "KB_CACHE_ROOT",
        "KB_BUILD_ROOT",
        "TORCH_EXTENSIONS_DIR",
        "TRITON_CACHE_DIR",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(rocm, "_configured", False, raising=True)
    monkeypatch.setattr(rocm, "_reported", [], raising=True)


def test_disable_switch_is_a_noop(monkeypatch, tmp_path):
    monkeypatch.setenv("KB_ROCM_DISABLE", "1")
    monkeypatch.setenv("ROCM_HOME", "/opt/rocm")

    assert rocm.is_rocm() is False
    assert rocm.configure_rocm_env(create_dirs=False, quiet=True) == {}


def test_explicit_environment_wins(monkeypatch, tmp_path):
    # These tests exercise the bootstrap logic, not host detection.  Force the
    # ROCm branch so the suite behaves the same on CUDA hosts (where an already
    # imported CUDA torch would otherwise make is_rocm() return False).
    monkeypatch.setattr(rocm, "is_rocm", lambda: True)
    monkeypatch.setenv("ROCM_HOME", str(tmp_path / "rocm"))
    monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx90a")
    monkeypatch.setenv("KB_CACHE_ROOT", str(tmp_path / "cache"))

    added = rocm.configure_rocm_env(create_dirs=True, quiet=True)

    assert "ROCM_HOME" not in added
    assert "PYTORCH_ROCM_ARCH" not in added
    assert os.environ["PYTORCH_ROCM_ARCH"] == "gfx90a"
    assert os.environ["KB_BUILD_ROOT"] == str(tmp_path / "cache" / "build")
    assert os.environ["TORCH_EXTENSIONS_DIR"] == str(
        tmp_path / "cache" / "build" / "torch_extensions"
    )
    assert os.path.isdir(os.environ["TORCH_EXTENSIONS_DIR"])


def test_launcher_build_root_is_honoured(monkeypatch, tmp_path):
    monkeypatch.setattr(rocm, "is_rocm", lambda: True)
    monkeypatch.setenv("ROCM_HOME", str(tmp_path / "rocm"))
    monkeypatch.setenv("KB_BUILD_ROOT", str(tmp_path / "their-build-root"))

    rocm.configure_rocm_env(create_dirs=True, quiet=True)

    assert os.environ["KB_BUILD_ROOT"] == str(tmp_path / "their-build-root")
    assert os.environ["TORCH_EXTENSIONS_DIR"] == str(
        tmp_path / "their-build-root" / "torch_extensions"
    )


def test_cache_root_defaults_under_tmpdir(monkeypatch, tmp_path):
    monkeypatch.setenv("ROCM_HOME", str(tmp_path / "rocm"))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmpdir"))
    monkeypatch.delenv("KB_CACHE_ROOT", raising=False)

    assert rocm.cache_root() == tmp_path / "tmpdir" / f"rkb-{os.environ.get('USER', 'user')}"


def test_configure_is_idempotent(monkeypatch, tmp_path):
    monkeypatch.setattr(rocm, "is_rocm", lambda: True)
    monkeypatch.setenv("ROCM_HOME", str(tmp_path / "rocm"))
    monkeypatch.setenv("KB_CACHE_ROOT", str(tmp_path / "cache"))

    first = rocm.configure_rocm_env(create_dirs=True, quiet=True)
    monkeypatch.setattr(rocm, "_configured", False, raising=True)
    second = rocm.configure_rocm_env(create_dirs=True, quiet=True)

    assert first  # something was set
    assert second == {}  # nothing left to fill in


def test_gcn_arch_prefers_pinned_value(monkeypatch):
    monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx942,gfx90a")
    assert rocm.gcn_arch() == "gfx942"


def test_non_rocm_host_has_no_side_effects(monkeypatch, tmp_path):
    # Simulate a CUDA host: no ROCm marker and torch not imported.
    monkeypatch.setattr(rocm, "is_rocm", lambda: False)
    assert rocm.configure_rocm_env(quiet=True) == {}
    assert "TORCH_EXTENSIONS_DIR" not in os.environ
