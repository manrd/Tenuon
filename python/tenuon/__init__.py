# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tenuon compute kernel library."""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import importlib.util
import os
import re
import sys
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


def _add_cuda_dll_dirs(root: Path, seen: set[str]) -> None:
    """Register the DLL folders of a CUDA Toolkit. CUDA 13 has its DLL files in bin/x64."""
    _add_dll_dir(root / "bin", seen)
    _add_dll_dir(root / "bin" / "x64", seen)


def _register_windows_cuda_dll_dirs() -> None:
    """Register candidate CUDA and cuSOLVER DLL directories on Windows."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    seen: set[str] = set()
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        _add_cuda_dll_dirs(Path(cuda_path), seen)

    prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    toolkit_root = Path(prog_files) / "NVIDIA GPU Computing Toolkit" / "CUDA"
    if toolkit_root.is_dir():
        candidates = sorted(
            (p for p in toolkit_root.iterdir() if p.is_dir()),
            key=_cuda_version_key,
            reverse=True,
        )
        for cand in candidates:
            _add_cuda_dll_dirs(cand, seen)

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


def _register_windows_rocm_dll_dirs() -> None:
    """Register candidate HIP and ROCm DLL directories on Windows.

    The directories come from TENUON_DLL_DIRS (separated by os.pathsep), from HIP_PATH and
    ROCM_PATH (their bin folders), and from the bin folders of the AMD ROCm Python packages
    (_rocm_sdk_*) in sys.path.
    """
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    seen = {os.path.normcase(d) for d in _SEARCHED_CUDA_DLL_DIRS}
    for entry in os.environ.get("TENUON_DLL_DIRS", "").split(os.pathsep):
        if entry:
            _add_dll_dir(Path(entry), seen)
    for var in ("HIP_PATH", "ROCM_PATH"):
        root = os.environ.get(var)
        if root:
            _add_dll_dir(Path(root) / "bin", seen)
    for entry in sys.path:
        if entry and os.path.isdir(entry):
            for package in sorted(Path(entry).glob("_rocm_sdk*")):
                _add_dll_dir(package / "bin", seen)


_register_windows_cuda_dll_dirs()
_register_windows_rocm_dll_dirs()

try:
    from tenuon import _tenuon, ops
except ImportError as exc:
    if os.name == "nt" and "DLL load failed" in str(exc):
        searched = ", ".join(_SEARCHED_CUDA_DLL_DIRS) if _SEARCHED_CUDA_DLL_DIRS else "<none>"
        raise ImportError(
            f"Failed to load Tenuon native extension ({exc}). "
            "CUDA/cuSOLVER or HIP/ROCm runtime DLLs may be missing. "
            f"Searched DLL directories: {searched}. "
            "Set CUDA_PATH to your CUDA Toolkit root directory (CUDA build), or HIP_PATH to "
            "your HIP SDK root directory (ROCm build), and retry."
        ) from exc
    raise
from tenuon._tenuon import (  # noqa: E402
    DeviceBuffer,
    Stream,
    _build_metadata,
    _get_num_threads_override,
    available_backends,
    cpu_has_avx2,
    cpu_has_avx512,
    cuda_compiled,
    cusolver_compiled,
    get_force_parallel,
    get_num_threads,
    gpu_allocator,
    gpu_pool_stats,
    rocm_compiled,
    rocsolver_compiled,
    set_force_parallel,
    set_num_threads,
)

atexit.register(_tenuon._shutdown_cpu_pool)


def _preload_gpu_code() -> None:
    """Load the ROCm kernels at import, so the first operator calls do not pay for it.

    The HIP runtime loads a code object at the first launch of one of its kernels. Set
    TENUON_GPU_PRELOAD=0 to keep that behavior. CUDA builds are not changed.
    """
    if os.environ.get("TENUON_GPU_PRELOAD", "1") == "0" or "rocm" not in available_backends():
        return
    # A failed preload only moves the cost to the first operator call.
    with contextlib.suppress(Exception):
        _tenuon._gpu_preload()


_preload_gpu_code()

__version__ = "0.8.0.dev0"


def build_info() -> dict[str, object]:
    """Return compiled build metadata and a deterministic build identifier."""
    meta = _build_metadata()
    backends = sorted(available_backends())
    git_commit = str(meta["git_commit"])
    cuda_arches = str(meta["cuda_architectures"])
    rocm_arches = str(meta["rocm_architectures"])
    build_type = str(meta["build_type"])
    fast_math = bool(meta["fast_math"])
    payload = "|".join(
        [
            __version__,
            git_commit,
            ",".join(backends),
            cuda_arches,
            rocm_arches,
            "fast" if fast_math else "strict",
        ]
    )
    build_id = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return {
        "version": __version__,
        "build_id": build_id,
        "git_commit": git_commit,
        "backends": backends,
        "cuda_architectures": cuda_arches,
        "rocm_architectures": rocm_arches,
        "build_type": build_type,
        "fast_math": fast_math,
    }


def capabilities() -> dict[str, object]:
    """Return runtime capabilities, compiled features, and public operators."""
    info = build_info()
    public_ops = sorted(
        name
        for name in ops.__all__
        if not name.startswith("_") and callable(getattr(ops, name, None))
    )
    into_ops = sorted(
        name
        for name in ops.__all__
        if not name.startswith("_") and name.endswith("_into")
    )
    return {
        "version": info["version"],
        "build_id": info["build_id"],
        "git_commit": info["git_commit"],
        "backends": info["backends"],
        "cuda_compiled": bool(cuda_compiled()),
        "cusolver_compiled": bool(cusolver_compiled()),
        "rocm_compiled": bool(rocm_compiled()),
        "rocsolver_compiled": bool(rocsolver_compiled()),
        "cuda_architectures": info["cuda_architectures"],
        "rocm_architectures": info["rocm_architectures"],
        "fast_math": info["fast_math"],
        "build_type": info["build_type"],
        "cpu_isa": {
            "avx2": bool(cpu_has_avx2()),
            "avx512": bool(cpu_has_avx512()),
        },
        "operators": public_ops,
        "into_operators": into_ops,
    }


@contextlib.contextmanager
def num_threads(n: int):
    """Temporarily override the default CPU worker thread count.

    Passing ``n <= 0`` selects automatic detection inside the context block.
    The previous override setting is restored on exit.
    """
    prev = _get_num_threads_override()
    set_num_threads(int(n))
    try:
        yield
    finally:
        set_num_threads(prev)


@contextlib.contextmanager
def force_parallel(enable: bool = True):
    """Temporarily enable or disable forced parallel CPU execution."""
    prev = get_force_parallel()
    set_force_parallel(bool(enable))
    try:
        yield
    finally:
        set_force_parallel(prev)


__all__ = [
    "__version__",
    "DeviceBuffer",
    "Stream",
    "available_backends",
    "build_info",
    "capabilities",
    "cpu_has_avx2",
    "cpu_has_avx512",
    "cuda_compiled",
    "cusolver_compiled",
    "force_parallel",
    "get_force_parallel",
    "get_num_threads",
    "gpu_allocator",
    "gpu_pool_stats",
    "num_threads",
    "rocm_compiled",
    "rocsolver_compiled",
    "set_force_parallel",
    "set_num_threads",
    "ops",
]
