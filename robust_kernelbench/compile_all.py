"""Parallel compilation entry point.

Usage::

    python -m robust_kernelbench.compile_all --experiment_name exp_v3 --trial 1 --num_processes 8
"""

from __future__ import annotations

import sys

from robust_kernelbench.compile_driver import compile_cli

COMPILE_MODE = "parallel"


def main(argv=None) -> int:
    return compile_cli(
        argv,
        mode=COMPILE_MODE,
        description="Compile generated kernels in parallel (multiprocessing pool).",
    )


def cli() -> None:
    """Console-script entry point (``robust-kernelbench-compile``)."""
    sys.exit(main())


if __name__ == "__main__":
    sys.exit(main())
