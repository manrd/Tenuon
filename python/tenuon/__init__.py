# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tenuon compute kernel library."""

from __future__ import annotations

from tenuon import ops
from tenuon._tenuon import (
    DeviceBuffer,
    Stream,
    available_backends,
    cpu_has_avx2,
    cuda_compiled,
    cusolver_compiled,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DeviceBuffer",
    "Stream",
    "available_backends",
    "cpu_has_avx2",
    "cuda_compiled",
    "cusolver_compiled",
    "ops",
]
