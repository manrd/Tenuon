# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Far-field accuracy of the 2D linear-density segment operators.

Regression test: the closed forms of the linear-density velocity and stream
integrals subtract O(len) terms to get an O(len^2 / r) result. Far from a short
segment this lost a factor r / len of precision (relative errors up to 1e-8 in
float64 and above 1 in float32). The operators now use a multipole series
beyond four segment lengths. The reference is Gauss-Legendre quadrature of the
integrands, which has no cancellation when the target is far from the segment.
"""

from __future__ import annotations

import numpy as np
import pytest

import tenuon
from tenuon import ops

_TOL = {"float64": 1.0e-12, "float32": 1.0e-5}
_FAR = 4.5


def _case(n: int = 48, seed: int = 3):
    rng = np.random.default_rng(seed)
    length = 10.0 ** rng.uniform(-4.0, -1.0, n)
    ang = rng.uniform(0.0, 2.0 * np.pi, n)
    mid = rng.uniform(-1.0, 1.0, size=(n, 2))
    half = 0.5 * length[:, None] * np.column_stack([np.cos(ang), np.sin(ang)])
    seg_start = mid - half
    seg_end = mid + half
    # Target i is far from segment i: 4.5 to 1e5 lengths from its midpoint.
    dist = length * 10.0 ** rng.uniform(np.log10(_FAR), 5.0, n)
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    phi[:4] = ang[:4] + np.array([0.0, np.pi, 0.5 * np.pi, 1.0e-3])  # on and near the segment axis
    targets = mid + dist[:, None] * np.column_stack([np.cos(phi), np.sin(phi)])
    return targets, seg_start, seg_end


def _reference(targets, seg_start, seg_end):
    """Quadrature values of (g1, g2, psi1, psi2) and the far-pair mask, in float64."""
    t = np.asarray(targets, dtype=np.float64)
    a = np.asarray(seg_start, dtype=np.float64)
    b = np.asarray(seg_end, dtype=np.float64)
    x, w = np.polynomial.legendre.leggauss(32)
    u = 0.5 * (x + 1.0)  # parameter s / len on [0, 1]
    d = b - a
    length = np.hypot(d[:, 0], d[:, 1])
    pts = a[None, :, None, :] + u[None, None, :, None] * d[None, :, None, :]  # (1, ns, q, 2)
    r = t[:, None, None, :] - pts  # (nt, ns, q, 2)
    rho2 = r[..., 0] ** 2 + r[..., 1] ** 2
    wl = 0.5 * w[None, None, :] * length[None, :, None]
    h1 = 1.0 - u[None, None, :]
    h2 = u[None, None, :]
    k2 = 1.0 / (2.0 * np.pi)
    # Point vortex velocity with the Tenuon sign convention: (ry, -rx) / (2 pi rho^2).
    vx = r[..., 1] / rho2
    vy = -r[..., 0] / rho2
    g1 = k2 * np.stack([(wl * h1 * vx).sum(-1), (wl * h1 * vy).sum(-1)], axis=1)
    g2 = k2 * np.stack([(wl * h2 * vx).sum(-1), (wl * h2 * vy).sum(-1)], axis=1)
    k4 = 1.0 / (4.0 * np.pi)
    lg = np.log(rho2)
    psi1 = k4 * (wl * h1 * lg).sum(-1)
    psi2 = k4 * (wl * h2 * lg).sum(-1)
    mid = 0.5 * (a + b)
    rmid = np.hypot(t[:, None, 0] - mid[None, :, 0], t[:, None, 1] - mid[None, :, 1])
    far = rmid > _FAR * length[None, :]
    stream_scale = k4 * length[None, :] * (1.0 + np.abs(np.log(rmid**2)))
    return g1, g2, psi1, psi2, far, stream_scale


def _check(dtype, conv, back):
    targets, seg_start, seg_end = _case()
    t32 = [np.ascontiguousarray(v.astype(dtype)) for v in (targets, seg_start, seg_end)]
    g1r, g2r, p1r, p2r, far, sscale = _reference(*t32)
    assert far.sum() > 0.9 * far.size
    args = [conv(v) for v in t32]
    g1, g2 = (back(v) for v in ops.laplace_2d_segment_velocity_linear(*args, mirror_y_sign=0.0))
    p1, p2 = (back(v) for v in ops.laplace_2d_segment_stream_linear(*args, mirror_y_sign=0.0))
    tol = _TOL[np.dtype(dtype).name]
    for name, got, ref in (("g1", g1, g1r), ("g2", g2, g2r)):
        err = np.hypot(*(got - ref).transpose(1, 0, 2))
        mag = np.hypot(*ref.transpose(1, 0, 2))
        rel = np.max(err[far] / mag[far])
        assert rel <= tol, f"{name} far-field relative error {rel:.2e} > {tol:.0e}"
    for name, got, ref in (("psi1", p1, p1r), ("psi2", p2, p2r)):
        rel = np.max(np.abs(got - ref)[far] / sscale[far])
        assert rel <= tol, f"{name} far-field relative error {rel:.2e} > {tol:.0e}"

    # Fused evaluation: the same far-field forms with random strengths.
    rng = np.random.default_rng(5)
    s1 = rng.standard_normal(seg_start.shape[0]).astype(dtype)
    s2 = rng.standard_normal(seg_start.shape[0]).astype(dtype)
    vel = back(ops.laplace_2d_segment_velocity_eval(*args, conv(s1), conv(s2)))
    contrib = g1r * s1[None, None, :] + g2r * s2[None, None, :]
    ref = np.where(far[:, None, :], contrib, 0.0).sum(-1)
    near = np.where(far[:, None, :], 0.0, contrib).sum(-1)
    # Only rows with no near pair have a pure far-field result.
    rows = ~np.any(np.abs(near) > 0.0, axis=1)
    assert rows.sum() >= 4
    scale = np.max(np.abs(np.where(far[:, None, :], contrib, 0.0)), axis=(1, 2))
    rel = np.max(np.abs(vel[rows] - ref[rows]).max(axis=1) / scale[rows])
    assert rel <= tol * 10.0, f"velocity_eval far-field relative error {rel:.2e}"


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_laplace_2d_far_field_cpu(dtype):
    _check(dtype, lambda v: v, lambda v: np.asarray(v, dtype=np.float64))


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_laplace_2d_far_field_gpu(dtype):
    if not ({"cuda", "rocm"} & set(tenuon.available_backends())):
        pytest.skip("No GPU backend (CUDA or ROCm) enabled in this build")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No PyTorch GPU device available")
    _check(
        dtype,
        lambda v: torch.as_tensor(v, device="cuda"),
        lambda v: v.detach().cpu().numpy().astype(np.float64),
    )


def _check_stream_const(dtype, conv, back):
    """Compare the constant-strength stream function with Gauss-Legendre quadrature.

    For a target outside the segment line, the value over 2 pi is the integral of
    atan2(eta, xi - s) over the segment. The integrand is smooth beyond four segment
    lengths, so 24 nodes give the float64 rounding limit.
    """
    targets, seg_start, seg_end = (np.asarray(v, dtype=np.float64) for v in _case())
    t, a, b = (np.ascontiguousarray(v.astype(dtype)) for v in (targets, seg_start, seg_end))
    got = back(ops.laplace_2d_segment_stream_const(
        conv(t), conv(a), conv(b), branch="pos_tangent", include_theta=False, mirror_y_sign=0.0))
    t, a, b = (v.astype(np.float64) for v in (t, a, b))
    d = b - a
    ln = np.hypot(d[:, 0], d[:, 1])
    tx, ty = d[:, 0] / ln, d[:, 1] / ln
    rx = t[:, None, 0] - a[None, :, 0]
    ry = t[:, None, 1] - a[None, :, 1]
    xi = rx * tx + ry * ty
    eta = -rx * ty + ry * tx
    far = np.hypot(xi - 0.5 * ln, eta) > 4.0 * ln
    # Leave out pairs within the rounding error of the branch line (eta = 0).
    far &= np.abs(eta) > 1e3 * np.finfo(dtype).eps * np.hypot(rx, ry)
    assert far.sum() > 0.5 * far.size
    nodes, weights = np.polynomial.legendre.leggauss(24)
    s = 0.5 * ln[None, :, None] * (nodes + 1.0)
    ref = np.sum(0.5 * weights * np.arctan2(eta[..., None], xi[..., None] - s), axis=-1) * ln / (2.0 * np.pi)
    ref = ref + np.where(eta < 0.0, ln, 0.0)
    rel = np.max(np.abs(got - ref)[far] / np.broadcast_to(ln, far.shape)[far])
    assert rel <= _TOL[np.dtype(dtype).name], f"stream_const far-field error over length {rel:.2e}"


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_laplace_2d_stream_const_far_field_cpu(dtype):
    _check_stream_const(dtype, lambda v: v, lambda v: np.asarray(v, dtype=np.float64))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_laplace_2d_stream_const_far_field_gpu(dtype):
    torch = pytest.importorskip("torch")
    if not ({"cuda", "rocm"} & set(tenuon.available_backends())) or not torch.cuda.is_available():
        pytest.skip("No GPU backend or device")
    _check_stream_const(
        dtype, lambda v: torch.as_tensor(v, device="cuda"), lambda v: v.cpu().numpy().astype(np.float64))


def _check_vel_const_extreme_far(dtype, ratio, conv, back):
    """Constant-density velocity stays accurate at extreme r / len without cancellation."""
    seg_start = np.ascontiguousarray(np.array([[-0.5, 0.0]], dtype=dtype))
    seg_end = np.ascontiguousarray(np.array([[0.5, 0.0]], dtype=dtype))
    angles = np.array([0.0, 0.35, 0.5 * np.pi, 2.2, np.pi], dtype=np.float64)
    targets = np.ascontiguousarray(
        np.column_stack([ratio * np.cos(angles), ratio * np.sin(angles)]).astype(dtype)
    )
    got = back(
        ops.laplace_2d_segment_velocity_const(
            conv(targets), conv(seg_start), conv(seg_end), mirror_y_sign=0.0
        )
    )[:, :, 0]
    t64 = targets.astype(np.float64)
    x, w = np.polynomial.legendre.leggauss(16)
    s = 0.5 * x[None, :]
    rx = t64[:, 0:1] - s
    ry = t64[:, 1:2]
    r2 = rx * rx + ry * ry
    ux = np.sum(0.5 * w[None, :] * rx / r2, axis=1) / (2.0 * np.pi)
    uy = np.sum(0.5 * w[None, :] * ry / r2, axis=1) / (2.0 * np.pi)
    ref = np.column_stack([ux, uy])
    err = np.hypot(got[:, 0] - ref[:, 0], got[:, 1] - ref[:, 1])
    mag = np.hypot(ref[:, 0], ref[:, 1])
    tol = 1.0e-12 if np.dtype(dtype) == np.float64 else 1.0e-5
    assert np.max(err / mag) <= tol


@pytest.mark.parametrize("dtype,ratio", [(np.float32, 1.0e6), (np.float64, 1.0e8)])
def test_laplace_2d_velocity_const_extreme_far_cpu(dtype, ratio):
    _check_vel_const_extreme_far(dtype, ratio, lambda v: v, lambda v: np.asarray(v, dtype=np.float64))


@pytest.mark.gpu
@pytest.mark.parametrize("dtype,ratio", [(np.float32, 1.0e6), (np.float64, 1.0e8)])
def test_laplace_2d_velocity_const_extreme_far_gpu(dtype, ratio):
    if not ({"cuda", "rocm"} & set(tenuon.available_backends())):
        pytest.skip("No GPU backend (CUDA or ROCm) enabled in this build")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No PyTorch GPU device available")
    _check_vel_const_extreme_far(
        dtype,
        ratio,
        lambda v: torch.as_tensor(v, device="cuda"),
        lambda v: v.detach().cpu().numpy().astype(np.float64),
    )


def test_laplace_2d_velocity_eval_zero_and_nan_const_strength():
    """Zero-strength segments at singular targets do not produce NaN, and all-NaN chunks propagate NaN."""
    import os
    import subprocess
    import sys

    n_s = 16
    xs = np.arange(n_s, dtype=np.float64)
    seg_start = np.ascontiguousarray(np.column_stack([xs, np.zeros(n_s)]))
    seg_end = np.ascontiguousarray(np.column_stack([xs + 1.0, np.zeros(n_s)]))
    targets = np.ascontiguousarray(np.tile(np.array([[0.0, 0.0]], dtype=np.float64), (10, 1)))
    sc_mixed = np.zeros(n_s, dtype=np.float64)
    sc_mixed[1] = 1.0
    sc_nan = np.full(n_s, np.nan, dtype=np.float64)

    for rows in (targets[:2], targets):
        got_mixed = np.asarray(
            ops.laplace_2d_segment_velocity_eval(rows, seg_start, seg_end, None, None, const_strength=sc_mixed)
        )
        got_nan = np.asarray(
            ops.laplace_2d_segment_velocity_eval(rows, seg_start, seg_end, None, None, const_strength=sc_nan)
        )
        assert np.all(np.isfinite(got_mixed))
        assert np.all(np.isnan(got_nan))

    got_mixed = np.asarray(
        ops.laplace_2d_segment_velocity_eval(targets, seg_start, seg_end, None, None, const_strength=sc_mixed)
    )

    code = (
        "import numpy as np; from tenuon import ops; "
        "n_s=16; xs=np.arange(n_s, dtype=np.float64); "
        "ss=np.ascontiguousarray(np.column_stack([xs, np.zeros(n_s)])); "
        "se=np.ascontiguousarray(np.column_stack([xs+1.0, np.zeros(n_s)])); "
        "t=np.ascontiguousarray(np.tile(np.array([[0.0, 0.0]]), (10, 1))); "
        "sm=np.zeros(n_s); sm[1]=1.0; sn=np.full(n_s, np.nan); "
        "gm=ops.laplace_2d_segment_velocity_eval(t, ss, se, None, None, const_strength=sm); "
        "gn=ops.laplace_2d_segment_velocity_eval(t, ss, se, None, None, const_strength=sn); "
        "assert np.all(np.isfinite(gm)) and np.all(np.isnan(gn)); "
        "print(gm[0,0], gm[0,1])"
    )
    env = os.environ.copy()
    env["TENUON_DISABLE_AVX2"] = "1"
    env["TENUON_DISABLE_AVX512"] = "1"
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, env=env)
    rx, ry = (float(v) for v in proc.stdout.strip().split())
    np.testing.assert_allclose(got_mixed[0], [rx, ry], rtol=1.0e-13, atol=1.0e-13)
