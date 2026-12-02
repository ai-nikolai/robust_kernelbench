"""ROCm / AMD Instinct runtime helpers.

The evaluation harness is written against the CUDA API.  PyTorch's ROCm build
exposes the same API names (``torch.cuda.*``, ``torch.utils.cpp_extension``), so
the portability work is limited to environment setup:

* the ROCm toolchain location (``ROCM_HOME``) used by ``cpp_extension``;
* a target GPU architecture for hipcc (``PYTORCH_ROCM_ARCH``, e.g. ``gfx942``);
* build caches on node-local disk (``TORCH_EXTENSIONS_DIR``, ``TRITON_CACHE_DIR``),
  because clusters rarely give a per-job scratch allocation;
* GPU visibility.  Prefer ``HIP_VISIBLE_DEVICES``: ROCm also honours
  ``ROCR_VISIBLE_DEVICES``, but Slurm already exports ``GPU_DEVICE_ORDINAL`` and
  mixing the two produces confusing HSA visibility warnings.

``configure_rocm_env`` only ever fills *unset* variables, so an explicit
environment (a launcher script, a container, optimizer-agent) always wins.  It is
idempotent and is called once when :mod:`robust_kernelbench` is imported; it does
not import torch, so importing the package stays cheap and works on CPU-only
login nodes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

CACHE_ROOT_ENV = "KB_CACHE_ROOT"
DISABLE_ENV = "KB_ROCM_DISABLE"

# Headers CUDA ships but ROCm does not, kept here so compiled kernels that
# include them keep building (e.g. <device_launch_parameters.h>).
COMPAT_INCLUDE = Path(__file__).resolve().parent / "compat" / "include"

# CUDA library names that generated kernels pass via extra_ldflags.  ROCm ships
# the same functionality under HIP names; these shims let -l flags resolve.
CUDA_LIBRARY_SHIMS = {
    "libcudart.so": "libamdhip64.so",
    "libcublas.so": "libhipblas.so",
    "libcurand.so": "libhiprand.so",
    "libcufft.so": "libhipfft.so",
    "libcusparse.so": "libhipsparse.so",
    "libcusolver.so": "libhipsolver.so",
    "libnccl.so": "librccl.so",
}


def _make_library_shims(root: Path) -> str | None:
    """Create libcudart.so/libcublas.so symlinks to the HIP equivalents.

    Generated CUDA kernels often pass ``extra_ldflags=['-lcudart']`` (or
    ``-lcublas``), which hipify does not rewrite.  The linker only needs a file
    with that name on LIBRARY_PATH.
    """
    home = rocm_home()
    if not home:
        return None
    libdir = Path(home).expanduser() / "lib"
    if not libdir.is_dir():
        return None

    dest = root / "compat" / "lib"
    try:
        dest.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None

    for link_name, target_name in CUDA_LIBRARY_SHIMS.items():
        link = dest / link_name
        if link.exists():
            continue
        candidates = sorted(libdir.glob(target_name + "*"))
        target = next((c for c in candidates if c.is_file() or c.is_symlink()), None)
        if target is None:
            continue
        try:
            link.symlink_to(target)
        except OSError:
            pass
    return str(dest)

_configured = False
_reported: list[str] = []


def _torch():
    """Return the already-imported torch module, or None (never imports torch)."""
    return sys.modules.get("torch")


def is_rocm() -> bool:
    """True on a ROCm build / ROCm host.

    Uses ``torch.version.hip`` when torch is already imported, otherwise falls
    back to the toolchain environment so this can run before torch is imported.
    """
    if os.environ.get(DISABLE_ENV):
        return False
    torch = _torch()
    if torch is not None:
        return bool(getattr(getattr(torch, "version", None), "hip", None))
    if os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH"):
        return True
    return Path("/opt/rocm").exists()


def rocm_home() -> str | None:
    """Best-effort location of the ROCm installation."""
    for var in ("ROCM_HOME", "ROCM_PATH"):
        value = os.environ.get(var)
        if value:
            return value

    torch = _torch()
    if torch is not None:
        try:
            from torch.utils import cpp_extension

            if cpp_extension.ROCM_HOME:
                return str(cpp_extension.ROCM_HOME)
        except Exception:  # noqa: BLE001 - torch may be a CPU build
            pass

    for candidate in (Path("/opt/rocm"), *sorted(Path("/opt").glob("rocm-*"), reverse=True)):
        if (candidate / "bin" / "hipcc").exists():
            return str(candidate)
    return None


def gcn_arch() -> str | None:
    """GPU architecture hipcc should target, e.g. ``gfx942``.

    ``PYTORCH_ROCM_ARCH`` wins when set (CI / launchers pin it); otherwise the
    current device reports its own ``gcnArchName``.
    """
    pinned = os.environ.get("PYTORCH_ROCM_ARCH")
    if pinned:
        return pinned.split(",")[0].strip() or None

    torch = _torch()
    if torch is not None and getattr(torch.cuda, "is_available", lambda: False)():
        try:
            arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
            if arch:
                return arch.split(":")[0]
        except Exception:  # noqa: BLE001 - device query is best effort
            pass
    return None


def cache_root() -> Path:
    """Directory for torch/triton build caches (node-local by default)."""
    configured = os.environ.get(CACHE_ROOT_ENV)
    if configured:
        return Path(os.path.abspath(os.path.expanduser(configured)))
    tmp = os.environ.get("TMPDIR") or "/tmp"
    return Path(os.path.abspath(os.path.join(tmp, f"rkb-{os.environ.get('USER', 'user')}")))


def configure_rocm_env(*, create_dirs: bool = True, quiet: bool = False) -> dict[str, str]:
    """Fill in ROCm build/runtime variables that are not already set.

    Returns the variables this call added.  A no-op on CUDA/CPU hosts and when
    ``KB_ROCM_DISABLE`` is set.
    """
    global _configured

    if os.environ.get(DISABLE_ENV) or not is_rocm():
        return {}

    added: dict[str, str] = {}

    def setdefault(name: str, value: str | None) -> None:
        if value and not os.environ.get(name):
            os.environ[name] = value
            added[name] = value

    home = rocm_home()
    setdefault("ROCM_HOME", home)
    setdefault("ROCM_PATH", home)
    setdefault("PYTORCH_ROCM_ARCH", gcn_arch())

    # Put the compatibility headers on the compiler search path (clang/hipcc
    # honour CPATH). Explicit CPATH entries are preserved after ours.
    if COMPAT_INCLUDE.is_dir():
        existing_cpath = os.environ.get("CPATH", "")
        entries = existing_cpath.split(os.pathsep) if existing_cpath else []
        if str(COMPAT_INCLUDE) not in entries:
            os.environ["CPATH"] = os.pathsep.join([str(COMPAT_INCLUDE), *entries])
            added["CPATH"] = os.environ["CPATH"]

    root = cache_root()
    setdefault(CACHE_ROOT_ENV, str(root))

    # -lcudart/-lcublas -> HIP equivalents, for the linker only.
    libshim = _make_library_shims(root)
    if libshim:
        existing_libpath = os.environ.get("LIBRARY_PATH", "")
        lib_entries = existing_libpath.split(os.pathsep) if existing_libpath else []
        if libshim not in lib_entries:
            os.environ["LIBRARY_PATH"] = os.pathsep.join([libshim, *lib_entries])
            added["LIBRARY_PATH"] = os.environ["LIBRARY_PATH"]

    # Honor a launcher-provided KB_BUILD_ROOT (optimizer-agent exports it) as the
    # parent for torch extension builds.
    setdefault("KB_BUILD_ROOT", str(root / "build"))
    build_root = os.path.abspath(os.path.expanduser(os.environ["KB_BUILD_ROOT"]))
    setdefault("TORCH_EXTENSIONS_DIR", str(Path(build_root) / "torch_extensions"))
    setdefault("TRITON_CACHE_DIR", str(root / "triton"))

    if create_dirs:
        for name in ("TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR"):
            try:
                Path(os.environ[name]).mkdir(parents=True, exist_ok=True)
            except OSError as exc:  # noqa: BLE001 - a read-only FS is not fatal
                if not quiet:
                    print(f"[rocm] could not create {name}={os.environ[name]}: {exc}", file=sys.stderr)

    # Visibility footgun: Slurm exports GPU_DEVICE_ORDINAL, and ROCr/ROCR_*
    # combined with HIP_VISIBLE_DEVICES can hide the wrong device.
    if (
        not quiet
        and os.environ.get("ROCR_VISIBLE_DEVICES")
        and not os.environ.get("HIP_VISIBLE_DEVICES")
        and "visibility" not in _reported
    ):
        _reported.append("visibility")
        print(
            "[rocm] ROCR_VISIBLE_DEVICES is set without HIP_VISIBLE_DEVICES; "
            "prefer HIP_VISIBLE_DEVICES for GPU isolation on Slurm",
            file=sys.stderr,
        )

    if not quiet and not _configured and added:
        summary = ", ".join(f"{k}={v}" for k, v in sorted(added.items()))
        print(f"[rocm] environment: {summary}", file=sys.stderr)

    _configured = True
    return added


def describe_environment() -> dict[str, object]:
    """Human-readable ROCm environment summary (imports torch if available)."""
    info: dict[str, object] = {
        "is_rocm": is_rocm(),
        "rocm_home": rocm_home(),
        "cache_root": str(cache_root()),
        "pytorch_rocm_arch": os.environ.get("PYTORCH_ROCM_ARCH"),
        "kb_build_root": os.environ.get("KB_BUILD_ROOT"),
        "torch_extensions_dir": os.environ.get("TORCH_EXTENSIONS_DIR"),
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR"),
        "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES"),
        "rocr_visible_devices": os.environ.get("ROCR_VISIBLE_DEVICES"),
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["hip_version"] = getattr(torch.version, "hip", None)
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["device_name"] = torch.cuda.get_device_name(0)
            info["gcn_arch"] = getattr(props, "gcnArchName", None)
            info["warp_size"] = getattr(props, "warp_size", None)
            info["total_memory_gb"] = round(props.total_memory / 2**30, 1)
    except Exception as exc:  # noqa: BLE001 - summary only
        info["torch_error"] = str(exc)
    return info
