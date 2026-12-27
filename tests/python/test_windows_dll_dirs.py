# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests for the CUDA and ROCm DLL directory setup of the Python package on Windows."""

from __future__ import annotations

import sys

import pytest

import tenuon


@pytest.mark.skipif(sys.platform != "win32", reason="the DLL directory setup is for Windows only")
@pytest.mark.parametrize("dll_folder", ["bin", "bin/x64"])
def test_cuda_dll_directories_on_windows(tmp_path, monkeypatch, dll_folder):
    """CUDA_PATH adds the folder bin, and the folder bin/x64 of CUDA 13."""
    folder = tmp_path / dll_folder
    folder.mkdir(parents=True)
    monkeypatch.setattr(tenuon, "_SEARCHED_CUDA_DLL_DIRS", [])
    monkeypatch.setenv("CUDA_PATH", str(tmp_path))
    tenuon._register_windows_cuda_dll_dirs()
    assert tenuon._SEARCHED_CUDA_DLL_DIRS.count(str(folder)) == 1


@pytest.mark.skipif(sys.platform != "win32", reason="the DLL directory setup is for Windows only")
def test_rocm_dll_directories_on_windows(tmp_path, monkeypatch):
    """TENUON_DLL_DIRS, HIP_PATH and the ROCm packages in sys.path add DLL directories once."""
    explicit = tmp_path / "explicit"
    hip_bin = tmp_path / "hip" / "bin"
    package_bin = tmp_path / "site" / "_rocm_sdk_core" / "bin"
    for folder in (explicit, hip_bin, package_bin):
        folder.mkdir(parents=True)
    monkeypatch.setenv("TENUON_DLL_DIRS", str(explicit))
    monkeypatch.setenv("HIP_PATH", str(tmp_path / "hip"))
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.setattr(sys, "path", [str(tmp_path / "site"), *sys.path])
    tenuon._register_windows_rocm_dll_dirs()
    for folder in (explicit, hip_bin, package_bin):
        assert tenuon._SEARCHED_CUDA_DLL_DIRS.count(str(folder)) == 1
    count = len(tenuon._DLL_DIR_HANDLES)
    tenuon._register_windows_rocm_dll_dirs()
    assert len(tenuon._DLL_DIR_HANDLES) == count


@pytest.mark.skipif(sys.platform == "win32", reason="checks the behavior on other platforms")
def test_rocm_dll_directories_do_nothing_on_other_platforms(tmp_path, monkeypatch):
    """On other platforms, the setup does not change the process."""
    monkeypatch.setenv("TENUON_DLL_DIRS", str(tmp_path))
    before = len(tenuon._DLL_DIR_HANDLES)
    tenuon._register_windows_rocm_dll_dirs()
    assert len(tenuon._DLL_DIR_HANDLES) == before
