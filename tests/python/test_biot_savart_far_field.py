# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Accuracy of the line integrals of short segments that are far from the target.

Regression test: the forward kernels computed the cross product r1 x r2 of the displacements from
the two ends of a segment. The rounding error of this product is eps |r1| |r2|, but its value has
the size |r0| |r1|, with the segment vector r0. At a distance of 1000 segment lengths, a float32
matrix entry had a relative error of 4e-4. The kernels now use r0 x r1 or r0 x r2, which are equal
to r1 x r2 and have no cancellation. The reference uses the same form in float64.
"""

from __future__ import annotations

import numpy as np
import pytest

import tenuon
from tenuon import ops

_TOL = {"float64": 1.0e-12, "float32": 1.0e-5}


def _directions(rng, n):
    u = rng.normal(size=(n, 3))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def _segments(rng, n):
    """Return n target points and n short segments at 10 to 1e5 segment lengths from them."""
    length = 10.0 ** rng.uniform(-4.0, -1.0, n)
    mid = rng.uniform(-1.0, 1.0, size=(n, 3))
    half = 0.5 * length[:, None] * _directions(rng, n)
    distance = length * 10.0 ** rng.uniform(1.0, 5.0, n)
    return mid + distance[:, None] * _directions(rng, n), mid - half, mid + half


def _velocity(targets, a, b):
    """Return the velocity of each segment at each target, and the pairs with a good condition.

    A pair has a good condition when the target is not near the line of the segment and when its
    distance is larger than 10 segment lengths.
    """
    r1 = targets[:, None, :] - a[None, :, :]
    r2 = targets[:, None, :] - b[None, :, :]
    r0 = np.broadcast_to((b - a)[None, :, :], r1.shape)
    c = np.cross(r0, r1)
    n0, n1, n2 = (np.linalg.norm(v, axis=-1) for v in (r0, r1, r2))
    k = (n1 + n2) / (n1 * n2 * (n1 * n2 + np.sum(r1 * r2, axis=-1)))
    good = (np.minimum(n1, n2) > 10.0 * n0) & (np.linalg.norm(c, axis=-1) > 0.1 * n0 * n1)
    return c * (k / (4.0 * np.pi))[..., None], good


def _entries(matrix, targets, conv, back):
    """Return the velocities of a matrix operator from three calls with the axes as normals."""
    axes = np.eye(3, dtype=targets.dtype)
    columns = [
        back(matrix(conv(np.ascontiguousarray(np.broadcast_to(axis, targets.shape))))) for axis in axes
    ]
    return np.stack(columns, axis=-1)


def _largest_error(got, want, scale, good):
    assert good.sum() > 0.25 * good.size
    return np.max(np.linalg.norm(got - want, axis=-1)[good] / scale[good])


def _check(dtype, conv, back):
    rng = np.random.default_rng(9)
    tol = _TOL[np.dtype(dtype).name]

    def cast(*arrays):
        return [np.ascontiguousarray(v.astype(dtype)) for v in arrays]

    def wide(*arrays):
        return [v.astype(np.float64) for v in arrays]

    # Single segments with two core models. The core radius is zero.
    targets, a, b = cast(*_segments(rng, 40))
    want, good = _velocity(*wide(targets, a, b))
    for model in ("finite_scully", "cutoff"):
        got = _entries(
            lambda n, model=model: ops.biot_savart_segment_matrix(
                conv(targets), n, conv(a), conv(b), 0.0, regularization=model),
            targets, conv, back)
        error = _largest_error(got, want, np.linalg.norm(want, axis=-1), good)
        assert error <= tol, f"segment, {model}: relative error {error:.2e}"

    # Paths of two segments with a small angle, without the end rays.
    middle = 0.5 * (a + b) + 0.05 * np.linalg.norm(b - a, axis=1, keepdims=True) * _directions(rng, len(a))
    vertices, = cast(np.stack([a, middle, b], axis=1))
    first, good_1 = _velocity(*wide(targets, vertices[:, 0], vertices[:, 1]))
    second, good_2 = _velocity(*wide(targets, vertices[:, 1], vertices[:, 2]))
    want = first + second
    got = _entries(
        lambda n: ops.biot_savart_open_polyline_matrix(
            conv(targets), n, conv(vertices), include_rays=False),
        targets, conv, back)
    error = _largest_error(got, want, np.linalg.norm(want, axis=-1), good_1 & good_2)
    assert error <= tol, f"path: relative error {error:.2e}"

    # Loops with four sides. The sides nearly cancel, so the scale is the sum of their magnitudes.
    side = np.linalg.norm(b - a, axis=1, keepdims=True) * _directions(rng, len(a))
    corners, = cast(np.stack([a, b, b + side, a + side], axis=1))
    want = np.zeros((len(targets), len(a), 3))
    scale = np.zeros((len(targets), len(a)))
    good = np.ones((len(targets), len(a)), dtype=bool)
    for k in range(4):
        term, ok = _velocity(*wide(targets, corners[:, k], corners[:, (k + 1) % 4]))
        want += term
        scale += np.linalg.norm(term, axis=-1)
        good &= ok
    got = _entries(
        lambda n: ops.biot_savart_closed_loop_matrix(conv(targets), n, conv(corners)),
        targets, conv, back)
    error = _largest_error(got, want, scale, good)
    assert error <= tol, f"loop: error {error:.2e} of the sum of the magnitudes"


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_short_far_segments_cpu(dtype):
    _check(dtype, lambda v: v, lambda v: np.asarray(v, dtype=np.float64))


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_short_far_segments_gpu(dtype):
    if not ({"cuda", "rocm"} & set(tenuon.available_backends())):
        pytest.skip("Tenuon has no GPU backend in this build")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("PyTorch has no GPU device")
    _check(
        dtype,
        lambda v: torch.as_tensor(v, device="cuda"),
        lambda v: v.detach().cpu().numpy().astype(np.float64),
    )
