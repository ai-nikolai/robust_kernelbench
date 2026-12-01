"""Sequential (crash-isolated) compilation entry point.

Usage::

    python -m robust_kernelbench.compile_all_sequential --experiment_name exp_v3 --trial 1
"""

from __future__ import annotations

import sys

from robust_kernelbench.compile_driver import compile_cli

COMPILE_MODE = "sequential"


def main(argv=None) -> int:
    return compile_cli(
        argv,
        mode=COMPILE_MODE,
        description="Compile generated kernels one subprocess at a time.",
    )


def cli() -> None:
    """Console-script entry point (``robust-kernelbench-compile-sequential``)."""
    sys.exit(main())


if __name__ == "__main__":
    sys.exit(main())
