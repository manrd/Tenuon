# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the ROCm preload at import (code objects and work memory of the kernels)."""

import json
import os
import subprocess
import sys

import pytest

import tenuon

# One gradient of the 2D projected sum in a new process. It needs three work arrays when the
# sources are split.
_FIRST_CALL = """
import json
import torch
import tenuon
from tenuon import ops

def rows(n, cols, seed):
    gen = torch.Generator().manual_seed(seed)
    shape = (n, cols) if cols else (n,)
    return torch.rand(shape, generator=gen, dtype=torch.float64).cuda()

points = [rows(160, 3, seed) for seed in (1, 2, 3)]
weights = [rows(160, 0, seed) for seed in (4, 5)]
torch.cuda.synchronize()
before = tenuon.gpu_pool_stats()
ops.biot_savart_2d_proj_vjp(*points, weights[0], (0.0, 0.0, 1.0), weights[1], rc2=0.01)
torch.cuda.synchronize()
after = tenuon.gpu_pool_stats()
print(json.dumps([before, after]))
"""


def _first_call(preload: str):
    env = dict(os.environ, TENUON_GPU_PRELOAD=preload, TENUON_GPU_ALLOCATOR="pool")
    run = subprocess.run(
        [sys.executable, "-c", _FIRST_CALL], env=env, capture_output=True, text=True, timeout=300, check=False
    )
    assert run.returncode == 0, run.stderr[-2000:]
    return json.loads(run.stdout.strip().splitlines()[-1])


def test_first_call_finds_its_work_memory_in_the_pool():
    torch = pytest.importorskip("torch")
    if "rocm" not in tenuon.available_backends() or not torch.cuda.is_available():
        pytest.skip("the preload is a feature of the ROCm backend")
    before, after = _first_call("1")
    assert before["driver_allocations"] == 3
    assert before["live_bytes"] == 0
    assert after["driver_allocations"] == before["driver_allocations"]
    before, after = _first_call("0")
    assert before["driver_allocations"] == 0
