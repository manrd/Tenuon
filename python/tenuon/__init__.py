# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tenuon compute kernel library."""

from __future__ import annotations

import atexit
import os
from pathlib import Path


def _register_windows_cuda_dll_dirs() -> None:
    """Register CUDA bin directory on Windows so CUDA and cuSOLVER DLLs resolve."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    cuda_path = os.environ.get("CUDA_PATH")
    if not cuda_path:
        return
    bin_dir = Path(cuda_path) / "bin"
    if bin_dir.is_dir():
        os.add_dll_directory(str(bin_dir))


_register_windows_cuda_dll_dirs()

from tenuon import _tenuon, ops  # noqa: E402
from tenuon._tenuon import (  # noqa: E402
    DeviceBuffer,
    Stream,
    available_backends,
    cpu_has_avx2,
    cpu_has_avx512,
    cuda_compiled,
    cusolver_compiled,
    rocm_compiled,
    rocsolver_compiled,
)

atexit.register(_tenuon._shutdown_cpu_pool)

__version__ = "0.7.0"

__all__ = [
    "__version__",
    "DeviceBuffer",
    "Stream",
    "available_backends",
    "cpu_has_avx2",
    "cpu_has_avx512",
    "cuda_compiled",
    "cusolver_compiled",
    "rocm_compiled",
    "rocsolver_compiled",
    "ops",
]
