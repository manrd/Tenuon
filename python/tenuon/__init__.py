# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tenuon compute kernel library."""

from __future__ import annotations

import atexit

from tenuon import _tenuon, ops
from tenuon._tenuon import (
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
