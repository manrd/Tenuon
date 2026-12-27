# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Accuracy and edge cases of the float32 line-integral sums and matrices on the GPU.

The ROCm backend has its own float32 kernels for these operators, and the mixed-precision operators
(float64 inputs, float32 results) use the same kernels. The tests compare the results with an
extended-precision reference. The error limit is relative to the sum of the term magnitudes
without the cancellation in the cross products.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_biot_savart_fixed_gpu import (
    FAMILIES,
    GEOMETRIES,
    LD,
    MATRIX_FAMILIES,
    MATRIX_SIZES,
    SUM_SIZES,
    _call,
    _entry_errors,
    _matrix_call,
    _matrix_inputs,
    _need_rdna_kernels,
    _source_velocities,
    _sum_call,
    _sum_inputs,
    _torch_gpu,
)

from tenuon import ops

LIMIT = 2e-6
POLYLINES = ("polylines", "polyline_tensor")
SUM_CASES = [(family, mode) for family in FAMILIES for mode in ("float32", "float64 sum")
             if mode == "float32" or not family.startswith("loop")] + [("polylines", "mixed")]
MATRIX_CASES = [(family, "float32") for family in MATRIX_FAMILIES] + [(family, "mixed") for family in POLYLINES]


def _set_mode(mode, args, kwargs):
    """Change the arrays of a call to float32, or select the mixed-precision operator."""

    def convert(a):
        return a.astype(np.float32) if isinstance(a, np.ndarray) and a.dtype == np.float64 else a

    if mode == "mixed":
        return args, {**kwargs, "out_dtype": "float32"}
    more = {"accumulate": "float64"} if mode == "float64 sum" else {}
    return tuple(convert(a) for a in args), {**{k: convert(v) for k, v in kwargs.items()}, **more}


def _round(mode, case):
    """Inputs as the operator sees them."""
    return case if mode == "mixed" else tuple(np.asarray(a, np.float32).astype(float) for a in case)


def _run(func, args, kwargs):
    """Result of an operator. The second call must give the same bits."""
    out = _call(func, *args, **kwargs)
    assert out.dtype == np.float32
    assert np.array_equal(out, _call(func, *args, **kwargs), equal_nan=True)
    return out


def _rows(nt, count):
    return np.unique(np.linspace(0, nt - 1, count).astype(int))


def _sum_errors(family, out, rows, case):
    """Errors of rows of a sum, relative to the sums of the limits of the terms."""
    q, v, g, rc2, d, n = case
    err = []
    for i in rows:
        velocity, _, limit = _source_velocities(family, q[i], v, g, rc2 if rc2.ndim == 1 else rc2[i], d)
        ref = velocity.sum(axis=0)
        ref = ref @ n[i].astype(LD) if family == "loop_normals" else ref
        total = limit.sum()
        err.append(np.abs(out[i] - ref).max() / (total if total > 0 else 1))
    return np.array(err)


@pytest.mark.parametrize("kind", GEOMETRIES)
@pytest.mark.parametrize("family, mode", SUM_CASES)
def test_sum_accuracy(family, mode, kind):
    for nt, ns in SUM_SIZES:
        case = _round(mode, _sum_inputs(kind, nt, ns))
        func, args, kwargs = _sum_call(family, *case)
        out = _run(func, *_set_mode(mode, args, kwargs))
        err = _sum_errors(family, out, _rows(nt, 24), case)
        assert err.max() < LIMIT, (nt, ns, float(err.max()))


@pytest.mark.parametrize("kind", GEOMETRIES)
@pytest.mark.parametrize("family, mode", MATRIX_CASES)
def test_matrix_accuracy(family, mode, kind):
    for nt, ns in MATRIX_SIZES if kind == "plain" else MATRIX_SIZES[:6]:
        case = _round(mode, _matrix_inputs(family, kind, nt, ns))
        func, args, kwargs = _matrix_call(family, *case)
        out = _run(func, *_set_mode(mode, args, kwargs))
        q, v, g, rc2, d, n = case
        for i in _rows(nt, 16):
            err = _entry_errors(family, out[i], q[i], v, g, rc2, d, n[i])
            assert err.max() < LIMIT, (nt, ns, i, int(err.argmax()), float(err.max()))


@pytest.mark.parametrize("kind", ["plain", "near", "short"])
def test_mixed_precision_far_from_the_origin(kind):
    """The differences of float64 coordinates keep the accuracy of float32 for each pair."""
    nt, ns = 900, 330
    q, v, g, rc2, d, n = _sum_inputs(kind, nt, ns)
    case = (q + 1e4, v + 1e4, g, rc2, d, n)
    func, args, kwargs = _sum_call("polylines", *case)
    out = _run(func, *_set_mode("mixed", args, kwargs))
    assert _sum_errors("polylines", out, _rows(nt, 24), case).max() < LIMIT
    for family in POLYLINES:
        func, args, kwargs = _matrix_call(family, *case)
        out = _run(func, *_set_mode("mixed", args, kwargs))
        for i in _rows(nt, 16):
            assert _entry_errors(family, out[i], case[0][i], *case[1:5], n[i]).max() < LIMIT


@pytest.mark.parametrize("family, mode", SUM_CASES)
@pytest.mark.parametrize("power", [-20, 20])
def test_sum_with_a_new_length_unit(family, mode, power):
    """A power of two as length unit changes no digit of the result.

    The general float32 form has products of eight lengths, which overflow or underflow here.
    """
    _need_rdna_kernels()
    q, v, g, rc2, d, n = _round(mode, _sum_inputs("plain", 300, 140))
    rc2 = np.full_like(rc2, 0.0625)
    unit = 2.0**power
    func, args, kwargs = _sum_call(family, q, v, g, rc2, d, n)
    base = _run(func, *_set_mode(mode, args, kwargs))
    func, args, kwargs = _sum_call(family, q * unit, v * unit, g, rc2 * unit**2, d, n)
    assert np.array_equal(_run(func, *_set_mode(mode, args, kwargs)) * np.float32(unit), base)


@pytest.mark.parametrize("family, mode", SUM_CASES)
@pytest.mark.parametrize("scale", [1e-6, 1e8])
def test_sum_with_extreme_units(family, mode, scale):
    _need_rdna_kernels()
    q, v, g, rc2, d, n = _sum_inputs("plain", 60, 70)
    case = _round(mode, (q * scale, v * scale, g, rc2 * scale**2, d, n))
    func, args, kwargs = _sum_call(family, *case)
    out = _run(func, *_set_mode(mode, args, kwargs))
    assert _sum_errors(family, out, range(60), case).max() < LIMIT


@pytest.mark.parametrize("family, mode", SUM_CASES)
def test_sum_without_strength(family, mode):
    q, v, g, rc2, d, n = _sum_inputs("near", 90, 140)
    func, args, kwargs = _sum_call(family, q, v, 0.0 * g, rc2, d, n)
    assert not np.any(_run(func, *_set_mode(mode, args, kwargs)))


@pytest.mark.parametrize("family, mode", SUM_CASES)
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_sum_with_special_values(family, mode, value):
    """A target that is not finite changes one row. A source that is not finite changes all rows."""
    q, v, g, rc2, d, n = _sum_inputs("plain", 200, 300)
    g[70] = 1.0

    def result(q, v, g, rc2):
        func, args, kwargs = _sum_call(family, q, v, g, rc2, d, n)
        return _run(func, *_set_mode(mode, args, kwargs)).reshape(len(q), -1)

    def bad_rows(*case):
        return ~np.isfinite(result(*case)).all(axis=1)

    x = q.copy()
    x[7, 1] = value
    assert np.array_equal(bad_rows(x, v, g, rc2), np.arange(len(q)) == 7)
    x = v.copy()
    x[70, 0, 2] = value
    assert bad_rows(q, x, g, rc2).all()
    x = g.copy()
    x[70] = value
    assert bad_rows(q, v, x, rc2).all()
    # A NaN as core gives a NaN, or it removes the source as on the CPU. An infinite core removes it.
    x = rc2.copy()
    x[70] = value
    out = result(q, v, g, x)
    g[70] = 0.0
    without = result(q, v, g, rc2)
    bad = np.isnan(out)
    assert np.isnan(value) or not bad.any()
    np.testing.assert_allclose(out[~bad], without[~bad], rtol=0.0, atol=1e-5 * np.abs(without).max())


@pytest.mark.parametrize("family, mode", MATRIX_CASES)
@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("nt, ns", [(60, 90), (200, 700)])
def test_matrix_with_special_values(family, mode, value, nt, ns):
    """An operand that is not finite changes only its row or its column."""
    q, v, g, rc2, d, n = _matrix_inputs(family, "plain", nt, ns)
    g[70] = 1.0

    def bad(q, v, g, rc2, n):
        func, args, kwargs = _matrix_call(family, q, v, g, rc2, d, n)
        out = _run(func, *_set_mode(mode, args, kwargs))
        assert not np.isinf(out).any() or value == np.inf
        return ~np.isfinite(out).reshape(len(q), len(v), -1).all(axis=2)

    row, column = np.zeros((nt, ns), bool), np.zeros((nt, ns), bool)
    row[7], column[:, 70] = True, True
    x = q.copy()
    x[7, 1] = value
    assert np.array_equal(bad(x, v, g, rc2, n), row)
    x = v.copy()
    x[70, 0, 2] = value
    assert np.array_equal(bad(q, x, g, rc2, n), column)
    if not family.endswith("tensor"):
        x = n.copy()
        x[7, 0] = value
        assert np.array_equal(bad(q, v, g, rc2, x), row)
    if family.startswith("polyline"):
        x = g.copy()
        x[70] = value
        assert np.array_equal(bad(q, v, x, rc2, n), column)
    x = rc2.copy()
    x[70] = value
    assert not np.any(bad(q, v, g, x, n) & ~column)


@pytest.mark.parametrize("mode", ["float32", "mixed"])
@pytest.mark.parametrize("kind", ["plain", "near", "no_core", "far_group"])
@pytest.mark.parametrize("ids", [np.int32, np.int64])
def test_polyline_sum_with_target_cores(mode, kind, ids):
    """A target adds its core to the sources of the other groups."""
    for nt, ns in SUM_SIZES:
        q, v, g, rc2, d, n = _round(mode, _sum_inputs(kind, nt, ns))
        rng = np.random.default_rng(nt)
        target, source = rng.integers(-1, 2, size=nt).astype(ids), rng.integers(-1, 2, size=ns).astype(ids)
        if ids is np.int64:  # Groups that differ only in the high word.
            target[target == 1] += 1 << 40
            source[::5] += 1 << 40
        core = rng.uniform(0.01, 0.05, size=nt).astype(np.float32).astype(float)
        core[::7], core[3::7] = 0.0, 1e6
        kwargs = {"ray_dir": d, "strength": g, "rc2": rc2, "use_cross_group": True, "target_rc2": core}
        args, kwargs = _set_mode(mode, (q, v), kwargs)
        out = _run(ops.biot_savart_open_polyline_eval, args, {**kwargs, "target_group": target, "src_group": source})
        rc2_all = rc2 + np.where(target[:, None] != source, core[:, None], 0.0)
        err = _sum_errors("polylines", out, _rows(nt, 16), (q, v, g, rc2_all, d, n))
        assert err.max() < LIMIT, (nt, ns, float(err.max()))


@pytest.mark.parametrize("family, mode", [(f, m) for f in POLYLINES for m in ("float32", "mixed")])
@pytest.mark.parametrize("kind", ["plain", "near"])
@pytest.mark.parametrize("cores", [False, True])
def test_matrix_columns_with_many_polylines(family, mode, kind, cores):
    """A column adds its polylines. One column has many of them, and some columns have none."""
    rng = np.random.default_rng(21)
    for nt, ns, n_cols in [(70, 260, 45), (257, 257, 70), (1001, 197, 130), (130, 1100, 1)]:
        q, v, g, rc2, d, n = case = _round(mode, _matrix_inputs(family, kind, nt, ns))
        column = np.where(rng.random(ns) < 0.5, 0, rng.integers(0, n_cols, size=ns))
        func, args, kwargs = _matrix_call(family, *case)
        core, groups = np.zeros((nt, ns)), {}
        if cores:
            target, source = rng.integers(0, 3, size=nt), rng.integers(0, 3, size=ns)
            target_rc2 = rng.uniform(0.01, 0.05, size=nt).astype(np.float32).astype(float)
            kwargs["target_rc2"] = target_rc2
            groups = {"use_cross_group": True, "target_group": target, "src_group": source}
            core = np.where(target[:, None] != source, target_rc2[:, None], 0.0)
        args, kwargs = _set_mode(mode, args, kwargs)
        kwargs.update(groups)
        single = _run(func, args, kwargs)
        out = _run(func, args, {**kwargs, "col_index": column, "n_cols": n_cols})
        for i in _rows(nt, 16):
            assert _entry_errors(family, single[i], q[i], v, g, rc2 + core[i], d, n[i]).max() < LIMIT, (nt, ns, i)
            ref, _, size = _source_velocities(family, q[i], v, g, rc2 + core[i], d)
            total, scale = np.zeros((n_cols, 3), LD), np.zeros(n_cols, LD)
            np.add.at(total, column, ref)
            np.add.at(scale, column, size)
            if family == "polylines":
                total = (total * n[i].astype(LD)).sum(axis=1)
            err = np.abs(out[i] - total).reshape(n_cols, -1).max(axis=1)
            assert np.all(err <= LIMIT * scale), (nt, ns, i, float(err.max()))


@pytest.mark.parametrize("family, mode", [("segments", "float32"), ("rays", "float32"), ("loops", "float32"),
                                          ("polylines", "float32"), ("polylines", "mixed")])
def test_matrix_layouts(family, mode):
    """The layout of the output does not change an entry. The operator writes no other data."""
    torch = _torch_gpu()
    for nt, ns in [(37, 45), (257, 257), (1001, 197)]:
        func, args, kwargs = _matrix_call(family, *_matrix_inputs(family, "near", nt, ns))
        args, kwargs = _set_mode(mode, args, kwargs)
        out = _run(func, args, kwargs)
        assert np.array_equal(out, _call(func, *args, **kwargs, layout="col_major"))
        for transposed in (False, True):
            space = torch.full((nt * ns + 64,), 7.0, dtype=torch.float32, device="cuda")
            part = space[32:-32].view(ns, nt).T if transposed else space[32:-32].view(nt, ns)
            _call(func, *args, **{**kwargs, "out": part})
            assert np.array_equal(part.cpu().numpy(), out)
            part[:] = 7.0
            assert bool((space == 7.0).all())


@pytest.mark.parametrize("mode", ["float32", "mixed"])
def test_polyline_parts(mode):
    """Parts of the path, numbers of vertices, and one core for all sources."""
    rng = np.random.default_rng(13)
    nt, ns = 1500, 95
    q, n = rng.uniform(-2.0, 2.0, size=(nt, 3)), rng.normal(size=(nt, 3))
    d = rng.normal(size=(ns, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    for n_verts in (2, 3, 7, 40):
        v = np.cumsum(rng.uniform(-0.5, 0.5, size=(ns, n_verts, 3)), axis=1)
        for flags in ({}, {"include_rays": False}, {"include_segments": False}):
            for func, args, unit in [
                (ops.biot_savart_open_polyline_eval, (q, v), "strength"),
                (ops.biot_savart_open_polyline_matrix, (q, n, v), "scale"),
                (ops.biot_savart_open_polyline_tensor, (q, v), "scale"),
            ]:
                args, kwargs = _set_mode(mode, args, {"ray_dir": d, "rc2": np.full(ns, 0.01), **flags})
                out = _run(func, args, kwargs)
                assert np.array_equal(out, _call(func, *args, **{**kwargs, "rc2": 0.01}))
                ones = np.ones(ns, args[0].dtype)
                assert np.array_equal(out, _call(func, *args, **{**kwargs, unit: ones}))
                ref = func(*args, **kwargs)
                assert np.max(np.abs(out - ref)) < 1e-5 * np.max(np.abs(ref))
