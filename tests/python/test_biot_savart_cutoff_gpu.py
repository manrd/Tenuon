# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Segment and ray sums and matrices with a cutoff distance on the GPU.

The core radius of a source is a cutoff distance: a target inside of it gets nothing from the
source, and other targets get the velocity without a core. The ROCm backend has its own kernels for
these operators. The tests compare them with an extended-precision reference and with the CPU.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_biot_savart_compact_gpu import LIMIT as FLOAT32_LIMIT
from test_biot_savart_compact_gpu import _round, _rows, _set_mode
from test_biot_savart_fixed_gpu import (
    GEOMETRIES,
    LD,
    MATRIX_SIZES,
    SUM_LIMIT,
    SUM_SIZES,
    _call,
    _entry_errors,
    _matrix_call,
    _matrix_inputs,
    _source_velocities,
    _sum_call,
    _sum_inputs,
)

CUTOFF = {"regularization": "cutoff"}
MODES = ["float64", "float32", "float64 sum"]


def _prepare(mode, case):
    return case if mode == "float64" else _round(mode, case)


def _arguments(mode, call):
    func, args, kwargs = call
    if mode != "float64":
        args, kwargs = _set_mode(mode, args, kwargs)
    return func, args, {**kwargs, **CUTOFF}


def _limit(mode):
    return SUM_LIMIT if mode == "float64" else FLOAT32_LIMIT


def _inside(family, x, v, rc2, d):
    """True for each source with the target x inside of its cutoff distance."""
    x, v, rc2, d = (np.asarray(a).astype(LD) for a in (x, v, rc2, d))
    r1 = x - v[:, 0]
    d1 = (r1 * r1).sum(axis=1)
    if family == "rays":
        c = np.cross(d, r1)
        return (d1 <= rc2) | (((d * r1).sum(axis=1) >= 0) & ((c * c).sum(axis=1) <= rc2))
    r2, r0 = x - v[:, 1], v[:, 1] - v[:, 0]
    d2 = (r2 * r2).sum(axis=1)
    c = np.cross(r0, np.where((d1 < d2)[:, None], r1, r2))
    beside = ((r1 * r2).sum(axis=1) < 0) & ((c * c).sum(axis=1) <= rc2 * (r0 * r0).sum(axis=1))
    return (d1 <= rc2) | (d2 <= rc2) | beside


@pytest.mark.parametrize("kind", GEOMETRIES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("family", ["segments", "rays"])
def test_sum_accuracy(family, mode, kind):
    for nt, ns in SUM_SIZES:
        case = _prepare(mode, _sum_inputs(kind, nt, ns))
        func, args, kwargs = _arguments(mode, _sum_call(family, *case))
        out = _call(func, *args, **kwargs)
        assert np.array_equal(out, _call(func, *args, **kwargs))
        q, v, g, rc2, d, _ = case
        for i in _rows(nt, 24):
            weight = np.where(_inside(family, q[i], v, rc2, d), 0.0, g)
            ref, _, limit = _source_velocities(family, q[i], v, weight, np.zeros(ns), d)
            total = limit.sum()
            err = np.abs(out[i] - ref.sum(axis=0)).max() / (total if total > 0 else 1)
            assert err < _limit(mode), (nt, ns, i, float(err))


@pytest.mark.parametrize("kind", GEOMETRIES)
@pytest.mark.parametrize("mode", ["float64", "float32"])
@pytest.mark.parametrize("family", ["segments", "rays"])
def test_matrix_accuracy(family, mode, kind):
    for nt, ns in MATRIX_SIZES[:7] if kind == "plain" else MATRIX_SIZES[:6]:
        case = _prepare(mode, _matrix_inputs(family, kind, nt, ns))
        func, args, kwargs = _arguments(mode, _matrix_call(family, *case))
        out = _call(func, *args, **kwargs)
        assert np.array_equal(out, _call(func, *args, **kwargs))
        q, v, _, rc2, d, n = case
        for i in _rows(nt, 16):
            weight = np.where(_inside(family, q[i], v, rc2, d), 0.0, 1.0)
            err = _entry_errors(family, out[i], q[i], v, weight, np.zeros(ns), d, n[i])
            assert err.max() < _limit(mode), (nt, ns, i, int(err.argmax()), float(err.max()))


@pytest.mark.parametrize("mode", ["float64", "float32"])
@pytest.mark.parametrize("family", ["segments", "rays"])
def test_targets_at_the_cutoff_distance(family, mode):
    """Targets on, just inside and just outside of the cutoff distance follow the CPU operator."""
    # The offsets have the length 5/8, so the distance is exactly the cutoff distance.
    side = np.array([[3, 4, 0], [0, -3, 4], [-4, 0, 3], [0, 5, 0], [0, 0, -5]]) / 8.0
    start = np.array([1.0, -2.0, 0.5])
    along = np.array([2.0, 0.0, 0.0])
    steps = 2.0 ** -np.arange(8.0, 53.0 if mode == "float64" else 24.0)
    factor = np.concatenate([[1.0], 1.0 + steps, 1.0 - steps])
    near_node = start + side[:, None] * factor[None, :, None]
    beside = start + 0.5 * along + side[3:, None] * factor[None, :, None]
    q = np.concatenate([near_node, near_node + along, beside]).reshape(-1, 3)
    v = np.stack([start, start + along])[None].repeat(700, axis=0)
    ns = len(v)
    d = np.tile([1.0, 0.0, 0.0], (ns, 1))
    n = np.tile([0.48, 0.6, 0.64], (len(q), 1))
    case = _prepare(mode, (q, v, np.linspace(1.0, 2.0, ns), np.full(ns, 0.625**2), d, n))
    atol = 1e-12 if mode == "float64" else 1e-5
    for call in (_sum_call(family, *case), _matrix_call(family, *case)):
        func, args, kwargs = _arguments(mode, call)
        out, ref = _call(func, *args, **kwargs), func(*args, **kwargs)
        assert np.any(ref == 0.0) and np.any(ref != 0.0)
        assert np.array_equal(out == 0.0, ref == 0.0)
        np.testing.assert_allclose(out, ref, rtol=0.0, atol=atol * np.abs(ref).max())


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("family", ["segments", "rays"])
def test_large_cutoff_removes_all_sources(family, mode):
    case = _prepare(mode, _sum_inputs("plain", 300, 140))
    q, v, g, _, d, n = case
    for radius in (30.0, 1e6, np.inf):
        func, args, kwargs = _arguments(mode, _sum_call(family, q, v, g, np.full(140, radius**2), d, n))
        assert not np.any(_call(func, *args, **kwargs))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("family", ["segments", "rays"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_sum_with_special_values(family, mode, value):
    """An operand that is not finite follows the CPU operator."""
    q, v, g, rc2, d, n = _prepare(mode, _sum_inputs("plain", 60, 300))
    g[70] = 1.0
    cases = []
    for name in ("target", "node", "strength", "core"):
        x = {"target": q.copy(), "node": v.copy(), "strength": g.copy(), "core": rc2.copy()}
        x[name][{"target": (7, 1), "node": (70, 0, 2), "strength": 70, "core": 70}[name]] = value
        cases.append((x["target"], x["node"], x["strength"], x["core"], d, n))
    for case in cases:
        func, args, kwargs = _arguments(mode, _sum_call(family, *case))
        with np.errstate(all="ignore"):
            out, ref = _call(func, *args, **kwargs), func(*args, **kwargs)
        atol = (1e-11 if mode == "float64" else 1e-5) * np.nanmax(np.abs(np.where(np.isfinite(ref), ref, 0.0)))
        np.testing.assert_allclose(out, ref, rtol=0.0, atol=atol, equal_nan=True)
