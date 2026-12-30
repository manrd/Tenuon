# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU tests of the matrix layout copy and add for all layout pairs and both dtypes."""

from __future__ import annotations

import numpy as np
import pytest

import tenuon
from tenuon import ops

_LAYOUTS = ("row_major", "col_major")


def _torch_gpu():
    if not ({"cuda", "rocm"} & set(tenuon.available_backends())):
        pytest.skip("No GPU backend (CUDA or ROCm) enabled in this build")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No PyTorch GPU device available")
    return torch


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("rows,cols", [
    (1, 1), (31, 33), (200, 65),
    # From 2^19 entries AMD GPUs use a float32 kernel with tiles of 64 x 64 entries.
    (1, 524288), (33, 16000), (64, 8192), (5000, 105), (8130, 65), (729, 767),
    # For matrices above the size of the caches, the lines must start at a multiple of 256 bytes.
    (2944, 2880), (2945, 2880),
])
def test_matrix_layout_gpu_is_bit_exact(dtype, rows, cols):
    """The GPU copy and add return the exact values in the requested layout."""
    torch = _torch_gpu()
    rng = np.random.default_rng(23)
    a = rng.normal(size=(rows, cols)).astype(dtype)
    b = rng.normal(size=(rows, cols)).astype(dtype)

    def on_device(x, layout):
        if layout == "row_major":
            return torch.as_tensor(x, device="cuda")
        return torch.as_tensor(x.T.copy(), device="cuda").T

    def check(out, layout, expected):
        assert (out if layout == "row_major" else out.T).is_contiguous()
        assert np.array_equal(out.cpu().numpy(), expected)

    for lay_a in _LAYOUTS:
        for lay_out in _LAYOUTS:
            check(ops.matrix_copy_layout(on_device(a, lay_a), layout=lay_out), lay_out, a)
            for lay_b in _LAYOUTS:
                out = ops.matrix_add_layout(on_device(a, lay_a), on_device(b, lay_b), layout=lay_out)
                check(out, lay_out, a + b)


def test_matrix_layout_gpu_overlap_and_inplace():
    """GPU copy and add accept identical in-place views and reject cross-layout overlap."""
    torch = _torch_gpu()
    rng = np.random.default_rng(31)
    a_np = rng.normal(size=(8, 8)).astype(np.float64)
    b_np = rng.normal(size=(8, 8)).astype(np.float64)
    a = torch.as_tensor(a_np, device="cuda")
    b = torch.as_tensor(b_np, device="cuda")

    ops.matrix_copy_layout(a, out=a)
    assert np.array_equal(a.cpu().numpy(), a_np)
    ops.matrix_add_layout(a, b, out=a)
    assert np.array_equal(a.cpu().numpy(), a_np + b_np)

    with pytest.raises(ValueError, match="overlapping"):
        ops.matrix_copy_layout(a, out=a.T)
    with pytest.raises(ValueError, match="overlapping"):
        ops.matrix_add_layout(a, b, out=a.T)
    with pytest.raises(ValueError, match="overlapping"):
        ops.matrix_add_layout(a, b, out=b.T)
