# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Float32 matrices with more than 2^31 numbers on the GPU.

The offset of an entry then needs more than 32 bits. Each test needs about 9 GB of free GPU
memory. The CPU backend gives the reference for a few rows, and all other entries must be finite.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import tenuon
from tenuon import ops

N = 46400
HALF = 32800
LIMIT = 1e-5


def _torch_gpu(shape):
    """PyTorch, when the GPU has space for a float32 array of this shape and for work memory."""
    if not ({"cuda", "rocm"} & set(tenuon.available_backends())):
        pytest.skip("No GPU backend (CUDA or ROCm) enabled in this build")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No PyTorch GPU device available")
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 4 * math.prod(shape) + 2**29:
        pytest.skip("The GPU does not have 9 GB of free memory")
    return torch


def _inputs():
    """Random float32 coordinates for all operators."""
    rng = np.random.default_rng(11)
    a = rng.uniform(-1.0, 1.0, size=(N, 3))
    b = a + rng.uniform(0.05, 0.2, size=(N, 3))
    side = rng.uniform(0.05, 0.2, size=(N, 3))
    normals = rng.normal(size=(N, 3))
    c = {
        "x": rng.uniform(-1.5, 1.5, size=(N, 3)),
        "n": normals / np.linalg.norm(normals, axis=1, keepdims=True),
        "a": a,
        "b": b,
        "path": np.stack([a, b, b + side], axis=1),
        "loop": np.stack([a, b, b + side, a + side], axis=1),
        "dirs": np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]]),
        "rc2": np.full(N, 1e-3),
    }
    c.update({f"{name}2": c[name][:, :2] for name in ("x", "a", "b")})
    return {name: np.ascontiguousarray(v, dtype=np.float32) for name, v in c.items()}


# The call of each case, for the coordinates c, targets x and normals n.
CALLS = {
    "segment_matrix": lambda c, x, n, out: ops.biot_savart_segment_matrix(x, n, c["a"], c["b"], 0.03, out=out),
    "ray_matrix": lambda c, x, n, out: ops.biot_savart_ray_matrix(x, n, c["a"], c["n"], 0.03, out=out),
    "path_matrix": lambda c, x, n, out: ops.biot_savart_open_polyline_matrix(
        x, n, c["path"], ray_dir=c["n"], rc2=c["rc2"], out=out),
    "loop_matrix": lambda c, x, n, out: ops.biot_savart_closed_loop_matrix(x, n, c["loop"], rc2=c["rc2"], out=out),
    "path_matrix_batch": lambda c, x, n, out: ops.biot_savart_open_polyline_matrix_batch(
        x, n, c["path"][:HALF], c["dirs"], rc2=c["rc2"][:HALF], out=out),
    "segment_stream": lambda c, x, n, out: ops.laplace_2d_segment_stream_const(x, c["a2"], c["b2"], out=out),
    "segment_velocity": lambda c, x, n, out: ops.laplace_2d_segment_velocity_const(x, c["a2"], c["b2"], out=out),
}
SHAPES = {"path_matrix_batch": (2, HALF, HALF), "segment_velocity": (N // 2, 2, N)}


@pytest.mark.parametrize("name", CALLS)
def test_matrix_with_more_than_2_to_31_numbers(name):
    call, shape = CALLS[name], SHAPES.get(name, (N, N))
    axis = int(name == "path_matrix_batch")
    points = "x2" if name in ("segment_stream", "segment_velocity") else "x"
    assert math.prod(shape) > 2**31
    torch = _torch_gpu(shape)
    c, nt = _inputs(), shape[axis]
    rows = np.array([0, nt // 3, nt - 100, nt - 1])
    gpu = {key: torch.as_tensor(v).cuda() for key, v in c.items()}
    out = torch.full(shape, math.nan, dtype=torch.float32, device="cuda")
    try:
        call(gpu, gpu[points][:nt], gpu["n"][:nt], out)
        # The check needs work memory, so it looks at some rows at a time.
        assert all(bool(torch.isfinite(part).all()) for part in out.split(nt // 16, dim=axis))
        got = out.index_select(axis, torch.as_tensor(rows).cuda()).cpu().numpy()
    finally:
        del out
        torch.cuda.empty_cache()
    ref = {key: v.astype(np.float64) for key, v in c.items()}
    want = call(ref, ref[points][rows], ref["n"][rows], None)
    assert got.shape == want.shape
    assert np.all(np.abs(got - want) <= LIMIT * np.max(np.abs(want), axis=-1, keepdims=True))
