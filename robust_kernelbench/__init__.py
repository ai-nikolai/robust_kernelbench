"""Robust KernelBench evaluation harness."""

from robust_kernelbench.rocm import configure_rocm_env

__version__ = "0.2.0"

# Fill in ROCm build variables before torch / cpp_extension / triton read them.
# No-op on CUDA and CPU hosts; explicit environment variables always win.
configure_rocm_env()

__all__ = ["__version__", "configure_rocm_env"]
