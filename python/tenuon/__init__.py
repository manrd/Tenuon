# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tenuon compute kernel library."""

from __future__ import annotations

import atexit
import importlib.util
import os
import re
from pathlib import Path

_DLL_DIR_HANDLES: list[object] = []
_SEARCHED_CUDA_DLL_DIRS: list[str] = []


def _cuda_version_key(path: Path) -> tuple[int, ...]:
    """Extract numeric version tuple from a CUDA Toolkit folder name like v12.6."""
    nums = [int(m) for m in re.findall(r"\d+", path.name)]
    return tuple(nums) if nums else (0,)


def _add_dll_dir(path: Path, seen: set[str]) -> None:
    """Register a directory once with os.add_dll_directory and keep its handle alive."""
    resolved = str(path)
    key = os.path.normcase(resolved)
    if key in seen or not path.is_dir():
        return
    seen.add(key)
    _SEARCHED_CUDA_DLL_DIRS.append(resolved)
    _DLL_DIR_HANDLES.append(os.add_dll_directory(resolved))


def _register_windows_cuda_dll_dirs() -> None:
    """Register candidate CUDA and cuSOLVER DLL directories on Windows."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    seen: set[str] = set()
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        _add_dll_dir(Path(cuda_path) / "bin", seen)

    prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    toolkit_root = Path(prog_files) / "NVIDIA GPU Computing Toolkit" / "CUDA"
    if toolkit_root.is_dir():
        candidates = sorted(
            (p for p in toolkit_root.iterdir() if p.is_dir()),
            key=_cuda_version_key,
            reverse=True,
        )
        for cand in candidates:
            _add_dll_dir(cand / "bin", seen)

    for pkg_name in (
        "nvidia.cuda_runtime",
        "nvidia.cusolver",
        "nvidia.cublas",
        "nvidia.nvjitlink",
    ):
        try:
            spec = importlib.util.find_spec(pkg_name)
        except (ImportError, ModuleNotFoundError, ValueError):
            spec = None
        if spec is None or not spec.submodule_search_locations:
            continue
        for loc in spec.submodule_search_locations:
            _add_dll_dir(Path(loc) / "bin", seen)


_register_windows_cuda_dll_dirs()

try:
    from tenuon import _tenuon, ops
except ImportError as exc:
    if os.name == "nt" and "DLL load failed" in str(exc):
        searched = ", ".join(_SEARCHED_CUDA_DLL_DIRS) if _SEARCHED_CUDA_DLL_DIRS else "<none>"
        raise ImportError(
            f"Failed to load Tenuon native extension ({exc}). "
            "CUDA/cuSOLVER runtime DLLs may be missing. "
            f"Searched DLL directories: {searched}. "
            "Set CUDA_PATH to your CUDA Toolkit root directory and retry."
        ) from exc
    raise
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
