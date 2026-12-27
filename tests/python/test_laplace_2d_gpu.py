# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU parity tests for the 2D segment Laplace operators.

The ROCm kernels evaluate a segment for a group of targets with separate loops for the near
field, the far field and the pairs for the reference functions. These tests compare every
operator, option, group size and special target position with the CPU implementation.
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


@pytest.mark.parametrize("n_s", [300, 3000])
def test_laplace_2d_gpu_velocity_eval_is_deterministic(n_s):
    """The ROCm backend has different kernels for small and for large numbers of pairs."""
    torch = _torch_gpu()
    seg_start, seg_end = _segments(n_s, seed=8)
    rng = np.random.default_rng(31)
    targets = np.column_stack([rng.uniform(-0.5, 1.5, 700), rng.uniform(0.45, 1.8, 700)])
    s1, s2, sc = (rng.standard_normal(n_s) for _ in range(3))
    dt_, ds, de, d1, d2, dc = (torch.as_tensor(a, device="cuda") for a in (targets, seg_start, seg_end, s1, s2, sc))
    first = ops.laplace_2d_segment_velocity_eval(
        dt_, ds, de, d1, d2, const_strength=dc, mirror_y_linear_sign=-1.0, mirror_y_const_sign=1.0
    ).clone()
    for _ in range(5):
        again = ops.laplace_2d_segment_velocity_eval(
            dt_, ds, de, d1, d2, const_strength=dc, mirror_y_linear_sign=-1.0, mirror_y_const_sign=1.0
        )
        assert torch.equal(again, first)


def _numpy(value):
    return np.asarray(value.detach().cpu().numpy() if hasattr(value, "detach") else value, dtype=np.float64)


def _assert_rows_close(name, got, ref, scale, tol, exact=None):
    """Compare all entries, also the ones that are not finite.

    A float32 result can also be close to the float64 result ``exact`` for the same input. Near an
    end point, and for many segments, the rounding errors of the float32 reference are larger than
    the tolerance.
    """
    got, ref = _numpy(got), _numpy(ref)
    assert got.shape == ref.shape, f"{name}: shape {got.shape} != {ref.shape}"
    finite = np.isfinite(ref)
    assert np.array_equal(finite, np.isfinite(got)), f"{name}: different finite entries"
    got, ref = np.where(finite, got, 0.0), np.where(finite, ref, 0.0)
    err = np.abs(got - ref)
    if exact is not None:
        exact = _numpy(exact)
        err = np.minimum(err, np.where(finite & np.isfinite(exact), np.abs(got - exact), np.inf))
    worst = np.unravel_index(np.argmax(err / scale), err.shape)
    assert np.all(err <= tol * scale), f"{name}: error {err[worst]:.3e} at {worst}"


def _all_matrices(targets, start, end, mirror, tol):
    """Every matrix operator with every option, as (name, matrix) pairs."""
    for k, m in enumerate(ops.laplace_2d_segment_stream_linear(
            targets, start, end, mirror_y_sign=mirror, clean_eta_tol=tol)):
        yield f"stream_linear {k}", m
    for k, m in enumerate(ops.laplace_2d_segment_velocity_linear(
            targets, start, end, mirror_y_sign=mirror, clean_eta_tol=tol)):
        yield f"velocity_linear {k}", m
    yield "velocity_const", ops.laplace_2d_segment_velocity_const(
        targets, start, end, mirror_y_sign=mirror, clean_eta_tol=tol)
    for branch in ("neg_normal", "pos_tangent", "global_neg_y"):
        for theta in (False, True):
            yield f"stream_const {branch} {theta}", ops.laplace_2d_segment_stream_const(
                targets, start, end, branch=branch, include_theta=theta, mirror_y_sign=mirror, clean_eta_tol=tol)


@pytest.mark.parametrize("dtype_name", ["float64", "float32"])
@pytest.mark.parametrize("shape", [(1, 1), (3, 130), (70, 65), (1100, 257)])
def test_laplace_2d_gpu_matrices_all_options(dtype_name, shape):
    """All options for near and far targets, with full and partial blocks and groups."""
    torch = _torch_gpu()
    dt = np.dtype(dtype_name)
    n_t, n_s = shape
    start, end = _segments(n_s, seed=n_s)
    rng = np.random.default_rng(n_t)
    # Distances from a part of a segment to 1000 segment lengths.
    radius = 10.0 ** rng.uniform(-1.0, 1.5, n_t)
    angle = rng.uniform(0.0, 2.0 * np.pi, n_t)
    targets = np.column_stack([0.5 + radius * np.cos(angle), 0.25 + radius * np.sin(angle)])
    host = [np.ascontiguousarray(a.astype(dt)) for a in (targets, start, end)]
    device = [torch.as_tensor(a, device="cuda") for a in host]
    for mirror in (0.0, 1.0, -0.5):
        for (name, ref), (_, got) in zip(
                _all_matrices(*host, mirror, 1.0e-12), _all_matrices(*device, mirror, 1.0e-12)):
            scale = max(1.0, float(np.max(np.abs(ref))))
            _assert_rows_close(f"{name} mirror {mirror}", got, ref, scale, _TOL[dtype_name])


def _special_positions():
    """Segments, and targets on them, at their end points, on their lines and close to them.

    The CPU code and the ROCm kernels compute the position of a target relative to a segment with the
    same fused operations. So they agree also where the last bit decides: at an end point, and for the
    side of a target that is on the line. The CUDA kernels round each product. For them, this function
    gives only targets that have a distance from the line and from the end points.
    """
    along = [-2000.0, -150.0, -1.0, 0.0, 0.25, 0.5, 1.0, 1.5, 300.0]
    across = [0.0, 1.0e-13, -1.0e-13, 3.0e-9, -3.0e-9, 5.0e-4, -5.0e-4]
    if not tenuon.rocm_compiled():
        along = [u for u in along if u not in (0.0, 1.0)]
        across = [w for w in across if abs(w) > 1.0e-12]
    start = np.array([[0.0, 0.0], [0.3, 0.2], [1.0, 1.0], [-0.5, 0.75], [0.2, 0.4], [0.7, 0.3], [0.1, 0.9]])
    end = np.array([[1.0, 0.0], [0.3, 0.9], [0.25, 1.0], [-0.5, 0.25], [0.8, 0.8], [0.1, 0.6], [0.1001, 0.9002]])
    targets = []
    for a, b in zip(start, end):
        d = b - a
        normal = np.array([-d[1], d[0]])
        for u in along:
            for w in across:
                targets.append(a + u * d + w * normal)
    return start, end, np.array(targets)


@pytest.mark.parametrize("dtype_name", ["float64", "float32"])
@pytest.mark.parametrize("clean_eta_tol", [0.0, 1.0e-12, 1.0e-8, 1.0e-3])
def test_laplace_2d_gpu_special_positions(dtype_name, clean_eta_tol):
    """Targets where the tolerance or the branch cut decides the value."""
    torch = _torch_gpu()
    dt = np.dtype(dtype_name)
    start, end, targets = _special_positions()
    host = [np.ascontiguousarray(a.astype(dt)) for a in (targets, start, end)]
    double = [np.ascontiguousarray(a.astype(np.float64)) for a in host]
    device = [torch.as_tensor(a, device="cuda") for a in host]
    at_start = np.all(host[0][:, None, :] == host[1][None, :, :], axis=2)
    for mirror in (0.0, -1.0):
        matrices = zip(*(_all_matrices(*x, mirror, clean_eta_tol) for x in (host, double, device)))
        for (name, ref), (_, exact), (_, got) in matrices:
            ref, exact, got = _numpy(ref), _numpy(exact), _numpy(got)
            if "global_neg_y" in name:
                # The start of the branch cut: the angle of a target at the start point is undefined.
                ref, exact, got = (np.where(at_start, 0.0, x) for x in (ref, exact, got))
            # A target at an end point has a large or undefined velocity.
            scale = np.maximum(1.0, np.abs(np.where(np.isfinite(ref), ref, 1.0)))
            _assert_rows_close(f"{name} mirror {mirror}", got, ref, scale, _TOL[dtype_name], exact)


@pytest.mark.parametrize("dtype_name", ["float64", "float32"])
@pytest.mark.parametrize(
    "shape", [(1, 1), (5, 300), (109, 64), (900, 129), (3000, 40), (1501, 1400), (2, 1000001), (80001, 25)])
def test_laplace_2d_gpu_velocity_eval_shapes(dtype_name, shape):
    """Full and partial target groups, constant densities with zeros, and all mirror cases."""
    torch = _torch_gpu()
    dt = np.dtype(dtype_name)
    n_t, n_s = shape
    if dtype_name == "float32" and n_s > 10**6 and not tenuon.rocm_compiled():
        pytest.skip("The float32 sum of the CUDA kernel has no compensation, so its error grows with the number of terms")
    start, end = _segments(n_s, seed=n_t)
    rng = np.random.default_rng(n_s)
    targets = np.column_stack([rng.uniform(-0.5, 1.5, n_t), rng.uniform(0.45, 1.8, n_t)])
    targets[::7] += 40.0
    s1, s2, sc = (rng.standard_normal(n_s) for _ in range(3))
    sc[::3] = 0.0
    host = [np.ascontiguousarray(a.astype(dt)) for a in (targets, start, end, s1, s2, sc)]
    double = [np.ascontiguousarray(a.astype(np.float64)) for a in host]
    device = [torch.as_tensor(a, device="cuda") for a in host]
    signs = [(-0.5, 1.0), (0.0, 0.0), (1.0, 0.0), (0.0, -1.0)]
    for linear, const in ((True, False), (False, True), (True, True)):
        for lin_sign, cst_sign in signs[:1] if n_t * n_s > 10**6 else signs:
            ref, exact, got = (
                ops.laplace_2d_segment_velocity_eval(
                    x[0], x[1], x[2], x[3] if linear else None, x[4] if linear else None,
                    const_strength=x[5] if const else None,
                    mirror_y_linear_sign=lin_sign, mirror_y_const_sign=cst_sign,
                )
                for x in (host, double, device)
            )
            scale = max(1.0, float(np.max(np.abs(ref))))
            name = f"velocity_eval {linear} {const} {lin_sign} {cst_sign}"
            _assert_rows_close(name, got, ref, scale, _TOL[dtype_name], exact)


@pytest.mark.parametrize("dtype_name", ["float64", "float32"])
@pytest.mark.parametrize("clean_eta_tol", [0.0, 1.0e-12, 1.0e-3])
def test_laplace_2d_gpu_velocity_eval_special_positions(dtype_name, clean_eta_tol):
    """The mirror image of a constant density uses the tolerance, but that of a linear one does not."""
    torch = _torch_gpu()
    dt = np.dtype(dtype_name)
    start, end, targets = _special_positions()
    # Mirrored positions, and no target at an end point of a segment or of its image.
    targets = np.concatenate([targets, targets * np.array([1.0, -1.0])])
    ends = np.concatenate([start, end, start * [1.0, -1.0], end * [1.0, -1.0]])
    distance = np.min(np.linalg.norm(targets[:, None, :] - ends[None, :, :], axis=2), axis=1)
    targets = targets[distance > 1.0e-5]
    rng = np.random.default_rng(5)
    s1, s2, sc = (rng.standard_normal(len(start)) for _ in range(3))
    host = [np.ascontiguousarray(a.astype(dt)) for a in (targets, start, end, s1, s2, sc)]
    double = [np.ascontiguousarray(a.astype(np.float64)) for a in host]
    device = [torch.as_tensor(a, device="cuda") for a in host]
    for linear, const in ((True, False), (False, True), (True, True)):
        ref, exact, got = (
            _numpy(ops.laplace_2d_segment_velocity_eval(
                x[0], x[1], x[2], x[3] if linear else None, x[4] if linear else None,
                const_strength=x[5] if const else None,
                mirror_y_linear_sign=-1.0, mirror_y_const_sign=1.0, clean_eta_tol=clean_eta_tol,
            ))
            for x in (host, double, device)
        )
        scale = max(1.0, float(np.max(np.abs(ref))))
        _assert_rows_close(f"velocity_eval {linear} {const}", got, ref, scale, _TOL[dtype_name], exact)


@pytest.mark.parametrize("exponent", [-80, 80])
def test_laplace_2d_gpu_velocity_eval_density_scale(exponent):
    """The float64 result scales with the densities, also beyond the range of float32 factors."""
    torch = _torch_gpu()
    start, end = _segments(50, seed=4)
    rng = np.random.default_rng(12)
    targets = np.column_stack([rng.uniform(-20.0, 20.0, 90), rng.uniform(-20.0, 20.0, 90)])
    device = [torch.as_tensor(a, device="cuda") for a in (targets, start, end)]
    density = [rng.standard_normal(50) for _ in range(3)]
    results = []
    for scale in (1.0, 2.0**exponent):
        s1, s2, sc = (torch.as_tensor(scale * a, device="cuda") for a in density)
        results.append(_numpy(ops.laplace_2d_segment_velocity_eval(*device, s1, s2, const_strength=sc)) / scale)
    scale = np.max(np.abs(results[0]), axis=1, keepdims=True)
    _assert_rows_close("density scale", results[1], results[0], scale, 1.0e-12)
