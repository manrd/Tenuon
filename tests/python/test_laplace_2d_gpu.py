# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU parity tests for the 2D segment Laplace operators.

The GPU matrix kernels share the segment geometry of a block in shared memory, and
the GPU velocity evaluation uses tiled_reduce with one kernel per strength and mirror
case. These tests compare every case with the CPU implementation.
"""

from __future__ import annotations

import numpy as np
import pytest

import tenuon
from tenuon import ops

_TOL = {"float64": 1e-12, "float32": 1e-5}


def _torch_gpu():
    if not ({"cuda", "rocm"} & set(tenuon.available_backends())):
        pytest.skip("No GPU backend (CUDA or ROCm) enabled in this build")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No PyTorch GPU device available")
    return torch


def _segments(n_s: int, seed: int):
    rng = np.random.default_rng(seed)
    th = np.linspace(0.0, 2.0 * np.pi, n_s + 1)
    x = 0.5 * (1.0 + np.cos(th))
    y = 0.25 + 0.12 * np.sin(th) + 0.01 * rng.standard_normal(n_s + 1)
    return np.column_stack([x[:-1], y[:-1]]), np.column_stack([x[1:], y[1:]])


def _assert_close(name, got, ref, dtype_name):
    got = np.asarray(got.detach().cpu().numpy() if hasattr(got, "detach") else got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    assert got.shape == ref.shape, f"{name}: shape {got.shape} != {ref.shape}"
    scale = max(1.0, float(np.max(np.abs(ref))))
    err = float(np.max(np.abs(got - ref)))
    assert err <= _TOL[dtype_name] * scale, f"{name}: max abs error {err:.3e} (scale {scale:.3e})"


@pytest.mark.parametrize("dtype_name", ["float64", "float32"])
@pytest.mark.parametrize("n_s", [23, 300])
def test_laplace_2d_gpu_matches_cpu(dtype_name, n_s):
    torch = _torch_gpu()
    dt = np.dtype(dtype_name)
    seg_start, seg_end = _segments(n_s, seed=3)
    rng = np.random.default_rng(29)
    n_t = 300
    targets = np.column_stack([rng.uniform(-0.5, 1.5, n_t), rng.uniform(0.45, 1.8, n_t)])
    s1, s2, sc = (rng.standard_normal(n_s) for _ in range(3))
    host = [np.ascontiguousarray(a.astype(dt)) for a in (targets, seg_start, seg_end, s1, s2, sc)]
    ht, hs, he, h1, h2, hc = host
    dt_, ds, de, d1, d2, dc = (torch.as_tensor(a, device="cuda") for a in host)

    # Matrix operators (shared-memory segment geometry on the GPU).
    for got, ref, name in zip(
        ops.laplace_2d_segment_stream_linear(dt_, ds, de, mirror_y_sign=-1.0),
        ops.laplace_2d_segment_stream_linear(ht, hs, he, mirror_y_sign=-1.0),
        ("stream_linear psi1", "stream_linear psi2"),
    ):
        _assert_close(name, got, ref, dtype_name)
    for branch in ("neg_normal", "global_neg_y"):
        _assert_close(
            f"stream_const {branch}",
            ops.laplace_2d_segment_stream_const(dt_, ds, de, branch=branch, include_theta=True, mirror_y_sign=1.0),
            ops.laplace_2d_segment_stream_const(ht, hs, he, branch=branch, include_theta=True, mirror_y_sign=1.0),
            dtype_name,
        )
    for got, ref, name in zip(
        ops.laplace_2d_segment_velocity_linear(dt_, ds, de, mirror_y_sign=-1.0),
        ops.laplace_2d_segment_velocity_linear(ht, hs, he, mirror_y_sign=-1.0),
        ("velocity_linear g1", "velocity_linear g2"),
    ):
        _assert_close(name, got, ref, dtype_name)
    _assert_close(
        "velocity_const",
        ops.laplace_2d_segment_velocity_const(dt_, ds, de, mirror_y_sign=1.0),
        ops.laplace_2d_segment_velocity_const(ht, hs, he, mirror_y_sign=1.0),
        dtype_name,
    )

    # Velocity evaluation: every strength and mirror case has its own GPU kernel.
    cases = {
        "linear": ((h1, h2, None), (d1, d2, None), 0.0, 0.0),
        "linear mirror": ((h1, h2, None), (d1, d2, None), -1.0, 0.0),
        "const": ((None, None, hc), (None, None, dc), 0.0, 0.0),
        "const mirror": ((None, None, hc), (None, None, dc), 0.0, 1.0),
        "linear and const": ((h1, h2, hc), (d1, d2, dc), 0.0, 0.0),
        "linear and const mirror": ((h1, h2, hc), (d1, d2, dc), -1.0, 1.0),
    }
    for name, (hstr, dstr, lin_sign, cst_sign) in cases.items():
        ref = ops.laplace_2d_segment_velocity_eval(
            ht, hs, he, hstr[0], hstr[1], const_strength=hstr[2],
            mirror_y_linear_sign=lin_sign, mirror_y_const_sign=cst_sign,
        )
        got = ops.laplace_2d_segment_velocity_eval(
            dt_, ds, de, dstr[0], dstr[1], const_strength=dstr[2],
            mirror_y_linear_sign=lin_sign, mirror_y_const_sign=cst_sign,
        )
        _assert_close(f"velocity_eval {name}", got, ref, dtype_name)

    # No strengths: the velocity is zero.
    zero = ops.laplace_2d_segment_velocity_eval(dt_, ds, de, None, None, const_strength=None)
    assert float(torch.max(torch.abs(zero))) == 0.0


def test_laplace_2d_gpu_velocity_eval_is_deterministic():
    torch = _torch_gpu()
    seg_start, seg_end = _segments(300, seed=8)
    rng = np.random.default_rng(31)
    targets = np.column_stack([rng.uniform(-0.5, 1.5, 700), rng.uniform(0.45, 1.8, 700)])
    s1, s2, sc = (rng.standard_normal(300) for _ in range(3))
    dt_, ds, de, d1, d2, dc = (torch.as_tensor(a, device="cuda") for a in (targets, seg_start, seg_end, s1, s2, sc))
    first = ops.laplace_2d_segment_velocity_eval(
        dt_, ds, de, d1, d2, const_strength=dc, mirror_y_linear_sign=-1.0, mirror_y_const_sign=1.0
    ).clone()
    for _ in range(5):
        again = ops.laplace_2d_segment_velocity_eval(
            dt_, ds, de, d1, d2, const_strength=dc, mirror_y_linear_sign=-1.0, mirror_y_const_sign=1.0
        )
        assert torch.equal(again, first)
