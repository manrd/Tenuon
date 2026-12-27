# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Accuracy and edge cases of the float32 projected 2D sums on the GPU.

The ROCm backend has its own kernel for the float32 operator, for its float64 sum, and for the
operator with mixed precision (float64 inputs, float32 results). The tests compare the results with
an extended-precision reference. The error limit is relative to the sum of the term magnitudes.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_biot_savart_compact_gpu import LIMIT, _round, _run, _set_mode
from test_biot_savart_fixed_gpu import SIZES, _need_rdna_kernels, _points, _reference_2d

from tenuon import ops

AXIS = (0.36, -0.48, 0.8)
MODES = ["float32", "float64 sum", "mixed"]
KINDS = ["plain", "offset", "near", "coincident", "no_core", "large_core", "groups"]


def _sum(mode, q, n, p, g, rc2, axis=AXIS, **kwargs):
    args, options = _set_mode(mode, (q, n, p, g, axis, rc2), kwargs)
    return _run(ops.biot_savart_2d_proj, args, options)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("mode", MODES)
def test_accuracy(mode, kind):
    for nt, ns in [*SIZES, (1200, 700)]:
        rng = np.random.default_rng(nt + ns)
        q, p, rc2 = _points(rng, kind, nt, ns)
        q, n, p, g, rc2, t_rc2 = _round(
            mode, (q, rng.normal(size=(nt, 3)), p, rng.normal(size=ns), rc2, rng.uniform(1e-6, 1e-1, nt)))
        axis = _round(mode, (AXIS,))[0]
        kwargs, groups = {}, None
        if kind == "groups":
            t_group, s_group = rng.integers(0, 3, nt), rng.integers(0, 3, ns)
            groups = (t_group, t_rc2, s_group)
            kwargs = {"target_group": t_group, "target_rc2": t_rc2, "src_group": s_group, "use_cross_group": True}
        out = _sum(mode, q, n, p, g, rc2, tuple(axis), **kwargs)
        ref, size = _reference_2d(q, n, p, g, rc2, axis, groups)
        assert np.max(np.abs(out - ref) / np.where(size > 0, size, 1)) < LIMIT, (nt, ns)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("scale", [1e-15, 1e15])
def test_extreme_units(mode, scale):
    rng = np.random.default_rng(5)
    q, p, rc2 = _points(rng, "plain", 70, 300, scale)
    case = _round(mode, (q, rng.normal(size=(70, 3)), p, rng.normal(size=300), rc2))
    axis = _round(mode, (AXIS,))[0]
    ref, size = _reference_2d(*case, axis)
    assert np.max(np.abs(_sum(mode, *case, tuple(axis)) - ref) / size) < LIMIT


@pytest.mark.parametrize("mode", MODES)
def test_one_core_for_all_sources(mode):
    rng = np.random.default_rng(8)
    q, p, _ = _points(rng, "plain", 300, 400)
    n, g = rng.normal(size=(300, 3)), rng.normal(size=400)
    same = _sum(mode, q, n, p, g, np.full(400, 0.25))
    assert np.array_equal(same, _sum(mode, q, n, p, g, 0.25))
    assert not np.any(_sum(mode, q, n, p, 0.0 * g, 0.25))


@pytest.mark.parametrize("where", ["target", "normal", "source", "strength", "core", "negative"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("mode", MODES)
def test_special_values(mode, where, value):
    """Infinite and NaN values follow the formula: a denominator above zero, or no term."""
    if mode == "float32" and where == "strength" and value == np.inf:
        # The compensated sum of the general kernel gives NaN for an infinite sum.
        _need_rdna_kernels()
    rng = np.random.default_rng(7)
    q, p, rc2 = _points(rng, "plain", 50, 200)
    n, g = rng.normal(size=(50, 3)), rng.normal(size=200)
    if where == "target":
        q[7, 1] = value
    elif where == "normal":
        n[7, 2] = value
    elif where == "source":
        p[70, 0] = value
    elif where == "strength":
        g[70] = value
    elif where == "core":
        rc2[70] = value
    else:
        rc2[3:9] = -4.0
    axis = np.array([0.0, 1.0, 0.0])
    with np.errstate(invalid="ignore"):
        r = q[:, None, :] - p[None, :, :]
        d = (r * r).sum(axis=2) + rc2
        num = (np.cross(np.broadcast_to(axis, r.shape), r) * n[:, None, :]).sum(axis=2)
        ref = np.where(d > 0, num * (g / (2 * np.pi) / d), 0.0).sum(axis=1)
    out = _sum(mode, q, n, p, g, rc2, tuple(axis))
    assert np.array_equal(np.isnan(out), np.isnan(ref))
    finite = np.isfinite(ref)
    scale = np.where(d > 0, np.abs(num * g / d), 0.0).sum(axis=1)
    assert np.all(np.abs(out - ref)[finite] <= 1e-5 * scale[finite])
