# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Batched line integrals on the GPU: block edges, options, accuracy and limits of the ray form.

On AMD RDNA GPUs one block evaluates up to eight cases together and shares the pair geometry.
Most tests compare all four batched operators with the float64 CPU operators. The limit is relative
to the largest value of a case. The accuracy test of the float32 operators uses the reference and
the limit of the tests for one case.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_biot_savart_compact_gpu import LIMIT as TERM_LIMIT
from test_biot_savart_fixed_gpu import (
    GEOMETRIES,
    _need_rdna_kernels,
    _reference_2d,
    _source_velocities,
    _sum_inputs,
)

import tenuon
from tenuon import ops

LIMIT = {"float64": 1e-12, "float32": 1e-5}
DTYPES = tuple(LIMIT)


def _torch_gpu():
    if not ({"cuda", "rocm"} & set(tenuon.available_backends())):
        pytest.skip("No GPU backend (CUDA or ROCm) enabled in this build")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch has no GPU device")
    return torch


def _call(func, *args, **kwargs):
    """Call an operator with torch GPU copies of the NumPy arrays."""
    torch = _torch_gpu()

    def put(a):
        if isinstance(a, tuple):
            return tuple(put(v) for v in a)
        return torch.as_tensor(a).cuda() if isinstance(a, np.ndarray) else a

    out = func(*(put(a) for a in args), **{k: put(v) for k, v in kwargs.items()})
    return out.cpu().numpy()


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _inputs(nt, ns, cases, n_verts=4, per_source=False, seed=0):
    rng = np.random.default_rng(1000 * nt + 10 * ns + cases + seed)
    steps = rng.uniform(0.1, 0.5, size=(ns, n_verts - 1, 3))
    first = rng.uniform(-1.0, 1.0, size=(ns, 1, 3))
    return {
        "targets": rng.uniform(-1.5, 1.5, size=(nt, 3)),
        "normals": _unit(rng.normal(size=(nt, 3))),
        "vertices": np.concatenate([first, first + np.cumsum(steps, axis=1)], axis=1),
        "ray_dir": _unit(rng.normal(size=(cases, ns, 3) if per_source else (cases, 3))),
        "strength": rng.uniform(-2.0, 2.0, size=(cases, ns)),
        "axis": _unit(rng.normal(size=(cases, 3))),
        "rc2": rng.uniform(1e-4, 1e-2, size=ns),
    }


def _paths(c, **options):
    """Arguments of the three path operators."""
    t, v, d = c["targets"], c["vertices"], c["ray_dir"]
    kw = {"rc2": c["rc2"], **options}
    return [
        (ops.biot_savart_open_polyline_eval_batch, (t, v, d, c["strength"]), kw),
        (ops.biot_savart_open_polyline_matrix_batch, (t, c["normals"], v, d), kw),
        (ops.biot_savart_open_polyline_tensor_batch, (t, v, d), kw),
    ]


def _projected(c, sources):
    args = (c["targets"], c["normals"], sources, c["strength"], c["axis"])
    return [(ops.biot_savart_2d_proj_batch, args, {"rc2": c["rc2"]})]


def _convert(dtype, a):
    """Array, or tuple of arrays, with another floating-point type."""
    if isinstance(a, tuple):
        return tuple(_convert(dtype, v) for v in a)
    return a.astype(dtype) if isinstance(a, np.ndarray) else a


def _rounded(dtype, c):
    """Inputs with the values that an operator of this type sees, as float64 numbers."""
    return {name: _convert("float64", _convert(dtype, a)) for name, a in c.items()}


def _run(dtype, func, args, kw):
    """Result of an operator with this type. The second call must give the same bits."""
    args, kw = _convert(dtype, tuple(args)), {name: _convert(dtype, a) for name, a in kw.items()}
    out = _call(func, *args, **kw)
    assert out.dtype == dtype, func.__name__
    assert np.array_equal(out, _call(func, *args, **kw), equal_nan=True), func.__name__
    return out


def _check(calls, dtype):
    for func, args, kw in calls:
        ref = func(*args, **kw)
        out = _run(dtype, func, args, kw)
        assert np.isfinite(ref).all(), func.__name__
        for k in range(len(ref)):
            size = np.max(np.abs(ref[k]))
            assert np.max(np.abs(out[k] - ref[k])) <= LIMIT[dtype] * size, (func.__name__, k)


SIZES = [(1, 1, 1), (3, 5, 7), (31, 2, 8), (33, 130, 9), (150, 3, 17), (5, 900, 2), (70, 700, 3)]


@pytest.mark.parametrize("per_source", [False, True])
@pytest.mark.parametrize("nt, ns, cases", SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_batch_with_partly_filled_blocks(dtype, nt, ns, cases, per_source):
    c = _rounded(dtype, _inputs(nt, ns, cases, per_source=per_source))
    _check(_paths(c) + _projected(c, c["vertices"][:, 0, :].copy()), dtype)


@pytest.mark.parametrize("n_verts", [2, 3, 6])
@pytest.mark.parametrize("segments, rays", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("dtype", DTYPES)
def test_batch_path_options(dtype, n_verts, segments, rays):
    c = _rounded(dtype, _inputs(40, 37, 5, n_verts=n_verts, seed=1))
    c["rc2"] = float(np.dtype(dtype).type(0.003))
    c["vertices"] = tuple(c["vertices"][:, m, :].copy() for m in range(n_verts))
    _check(_paths(c, include_segments=segments, include_rays=rays), dtype)


@pytest.mark.parametrize("per_source", [False, True])
@pytest.mark.parametrize("kind", GEOMETRIES)
def test_float32_batch_accuracy(kind, per_source):
    """Errors relative to the sums of the term magnitudes, as in the tests for one case."""
    for nt, ns, cases in SIZES:
        rng = np.random.default_rng(nt + ns + cases)
        q, v, _, rc2, _, n = _sum_inputs(kind, nt, ns)
        c = _inputs(nt, ns, cases, per_source=per_source)
        c.update(targets=q, vertices=v, rc2=rc2, normals=n, strength=rng.normal(size=(cases, ns)))
        c = _rounded("float32", c)
        (total, args, kw), matrix, tensor = _paths(c)
        sums = [_run("float32", total, args, {**kw, **more}) for more in ({}, {"accumulate": "float64"})]
        matrix, tensor = (_run("float32", *call) for call in (matrix, tensor))
        projected = _run("float32", *_projected(c, c["vertices"][:, 0, :].copy())[0])
        for k in np.unique(np.linspace(0, cases - 1, 4).astype(int)):
            d = np.broadcast_to(c["ray_dir"][k], (ns, 3))
            g = c["strength"][k]
            for i in np.unique(np.linspace(0, nt - 1, 6).astype(int)):
                ref, _, limit = _source_velocities("polylines", c["targets"][i], c["vertices"], np.ones(ns), c["rc2"], d)
                where = (nt, ns, cases, k, i)
                assert np.all(np.abs(tensor[k, i] - ref).max(axis=1) <= TERM_LIMIT * limit), where
                assert np.all(np.abs(matrix[k, i] - ref @ c["normals"][i]) <= TERM_LIMIT * limit), where
                for out in sums:
                    assert np.abs(out[k, i] - g @ ref).max() <= TERM_LIMIT * (np.abs(g) @ limit), where
            ref, size = _reference_2d(
                c["targets"], c["normals"], c["vertices"][:, 0, :], g, c["rc2"], c["axis"][k])
            assert np.all(np.abs(projected[k] - ref) <= TERM_LIMIT * size), (nt, ns, cases, k)


@pytest.mark.parametrize("power", [-20, 20])
def test_float32_batch_with_a_new_length_unit(power):
    """A power of two as length unit changes no digit of the result."""
    _need_rdna_kernels()
    c = _rounded("float32", _inputs(70, 90, 5, seed=6))
    c["rc2"] = np.full(90, 0.0625)
    unit = 2.0**power
    scaled = {**c, "targets": c["targets"] * unit, "vertices": c["vertices"] * unit, "rc2": c["rc2"] * unit**2}
    calls = zip(_paths(c) + _projected(c, c["vertices"][:, 0, :].copy()),
                _paths(scaled) + _projected(scaled, scaled["vertices"][:, 0, :].copy()), strict=True)
    for one, other in calls:
        out = _run("float32", *other) * np.float32(unit)
        assert np.array_equal(out, _run("float32", *one)), one[0].__name__


@pytest.mark.parametrize("core", [0.0, 2.0**-44, 2.0**-12])
@pytest.mark.parametrize("dtype", DTYPES)
def test_batch_targets_near_the_line_of_a_ray(dtype, core):
    """Targets on the line of a ray, ahead and behind, and at both path ends.

    All coordinates are short binary fractions, so the cross products are exact and the CPU
    reference has no cancellation.
    """
    small = [2.0**-30, 2.0**-21, 2.0**-19] if dtype == "float64" else [2.0**-22, 2.0**-17, 2.0**-12]
    offset = np.array([0.0, *small, 2.0**-10, 0.25])
    along = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
    a, h = (g.ravel() for g in np.meshgrid(along, offset))
    c = _inputs(1, 3, 2, seed=2)
    first, last = np.array([0.5, -0.25, 1.0]), np.array([0.75, 0.5, 1.25])
    c["vertices"] = np.array([[first, [0.625, 0.125, 0.5], last]] * 3)
    c["vertices"][1:] += np.array([8.0, 16.0, 32.0])
    near_x = np.stack([a, h, 0 * a], axis=1)
    near_z = np.stack([0 * a, h, a], axis=1)
    c["targets"] = np.concatenate([first + near_x, last + near_x, first + near_z, last + near_z])
    c["normals"] = np.tile(_unit(np.array([1.0, 2.0, -2.0])), (len(c["targets"]), 1))
    c["ray_dir"] = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    c["rc2"] = np.full(3, core)
    c = _rounded(dtype, c)
    calls = _paths(c, include_segments=False)
    tensor, args, kw = calls[2]
    velocity = np.max(np.abs(tensor(*args, **kw)), axis=(2, 3))
    for func, args, kw in calls:
        ref = func(*args, **kw)
        out = _run(dtype, func, args, kw)
        assert np.isfinite(out).all()
        # The limit is relative to the largest term of each target. In float32, it is relative to
        # the largest velocity, because the parts of a product with the normal can cancel.
        axes = tuple(range(2, ref.ndim))
        size = np.max(np.abs(ref), axis=axes, keepdims=True)
        if dtype == "float32":
            size = np.maximum(size, velocity.reshape(size.shape))
        assert np.all(np.abs(out - ref) <= LIMIT[dtype] * size), func.__name__


@pytest.mark.parametrize(
    "dtype, scale", [("float64", s) for s in (1e-70, 1e-60, 1e60, 1e70)] + [("float32", s) for s in (1e-6, 1e8)])
def test_batch_with_extreme_units(dtype, scale):
    """The product of the two float64 ray divisors leaves the range of the reciprocal at 1e-70 and 1e70.

    The CPU form of a segment overflows there, so these two scales have only the rays. The general
    float32 forms (CUDA, CDNA GPUs) are not finite at the two float32 scales.
    """
    if dtype == "float32":
        _need_rdna_kernels()
    c = _inputs(35, 40, 3, seed=3)
    for name in ("targets", "vertices"):
        c[name] = c[name] * scale
    c["rc2"] = c["rc2"] * scale**2
    c = _rounded(dtype, c)
    segments = 1e-65 < scale < 1e65
    _check(_paths(c, include_segments=segments) + _projected(c, c["vertices"][:, 0, :].copy()), dtype)


@pytest.mark.parametrize("where", ["target", "vertex", "strength", "ray_dir"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_batch_keeps_nan_in_its_case_and_target(dtype, where):
    """A NaN has the same effect as in one call for each case."""
    c = _inputs(40, 50, 10, seed=4)
    name, index = {
        "target": ("targets", (7, 1)),
        "vertex": ("vertices", (9, 0, 2)),
        "strength": ("strength", (3, 9)),
        "ray_dir": ("ray_dir", (3, 0)),
    }[where]
    c[name][index] = np.nan
    out = _run(dtype, *_paths(c)[0])
    for k in range(10):
        options = {"ray_dir": np.tile(c["ray_dir"][k], (50, 1)), "strength": c["strength"][k].copy(), "rc2": c["rc2"]}
        one = _run(dtype, ops.biot_savart_open_polyline_eval, (c["targets"], c["vertices"]), options)
        good = np.isfinite(one).all(axis=1)
        assert np.array_equal(np.isfinite(out[k]).all(axis=1), good), k
        if good.any():
            assert np.max(np.abs(out[k] - one)[good]) <= LIMIT[dtype] * np.max(np.abs(one[good])), k


@pytest.mark.parametrize("dtype", DTYPES)
def test_batch_projected_sum_skips_a_zero_divisor(dtype):
    """A source at the target without a core has no term, and its case stays finite."""
    c = _rounded(dtype, _inputs(40, 45, 9, seed=5))
    sources = c["vertices"][:, 0, :].copy()
    c["targets"][5] = sources[11]
    c["rc2"][11] = 0.0
    _check(_projected(c, sources), dtype)


@pytest.mark.parametrize("where", ["target", "normal", "strength", "axis"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_float32_projected_batch_with_special_values(where, value):
    """A special value changes the same results as in one call for each case."""
    c = _inputs(40, 50, 10, seed=7)
    sources = c["vertices"][:, 0, :].copy()
    name, index = {
        "target": ("targets", (7, 1)), "normal": ("normals", (7, 1)), "strength": ("strength", (3, 9)),
        "axis": ("axis", (3, 0)),
    }[where]
    c[name][index] = value
    out = _run("float32", *_projected(c, sources)[0])
    for k in range(10):
        one = _run("float32", ops.biot_savart_2d_proj,
                   (c["targets"], c["normals"], sources, c["strength"][k].copy(), tuple(c["axis"][k]), c["rc2"]), {})
        good = np.isfinite(one)
        assert np.array_equal(np.isfinite(out[k]), good), k
        if good.any():
            assert np.max(np.abs(out[k] - one)[good]) <= LIMIT["float32"] * np.max(np.abs(one[good])), k
