# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Float64 batched line integrals on the GPU: block edges, options and limits of the ray form.

On AMD RDNA GPUs one block evaluates up to eight cases together and shares the pair geometry.
The tests compare all four batched operators with the CPU reference. The limit is relative to
the largest value of a case.
"""

from __future__ import annotations

import numpy as np
import pytest

import tenuon
from tenuon import ops

LIMIT = 1e-12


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


def _check(calls):
    for func, args, kw in calls:
        ref = func(*args, **kw)
        out = _call(func, *args, **kw)
        assert np.array_equal(out, _call(func, *args, **kw)), func.__name__
        assert np.isfinite(ref).all(), func.__name__
        for k in range(len(ref)):
            size = np.max(np.abs(ref[k]))
            assert np.max(np.abs(out[k] - ref[k])) <= LIMIT * size, (func.__name__, k)


@pytest.mark.parametrize("per_source", [False, True])
@pytest.mark.parametrize(
    "nt, ns, cases",
    [(1, 1, 1), (3, 5, 7), (31, 2, 8), (33, 130, 9), (150, 3, 17), (5, 900, 2), (70, 700, 3)],
)
def test_batch_with_partly_filled_blocks(nt, ns, cases, per_source):
    c = _inputs(nt, ns, cases, per_source=per_source)
    _check(_paths(c) + _projected(c, c["vertices"][:, 0, :].copy()))


@pytest.mark.parametrize("n_verts", [2, 3, 6])
@pytest.mark.parametrize("segments, rays", [(True, True), (True, False), (False, True)])
def test_batch_path_options(n_verts, segments, rays):
    c = _inputs(40, 37, 5, n_verts=n_verts, seed=1)
    c["rc2"] = 0.003
    c["vertices"] = tuple(c["vertices"][:, m, :].copy() for m in range(n_verts))
    _check(_paths(c, include_segments=segments, include_rays=rays))


@pytest.mark.parametrize("core", [0.0, 2.0**-44, 2.0**-12])
def test_batch_targets_near_the_line_of_a_ray(core):
    """Targets on the line of a ray, ahead and behind, and at both path ends.

    All coordinates are short binary fractions, so the cross products are exact and the CPU
    reference has no cancellation.
    """
    offset = np.array([0.0, 2.0**-30, 2.0**-21, 2.0**-19, 2.0**-10, 0.25])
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
    for func, args, kw in _paths(c, include_segments=False):
        ref = func(*args, **kw)
        out = _call(func, *args, **kw)
        assert np.isfinite(out).all()
        # The limit is relative to the largest term of each target.
        axes = tuple(range(2, ref.ndim))
        size = np.max(np.abs(ref), axis=axes, keepdims=True)
        assert np.all(np.abs(out - ref) <= LIMIT * size), func.__name__


@pytest.mark.parametrize("scale", [1e-70, 1e-60, 1e60, 1e70])
def test_batch_with_extreme_units(scale):
    """The product of the two ray divisors leaves the range of the reciprocal at 1e-70 and 1e70.

    The CPU form of a segment overflows there, so these two scales have only the rays.
    """
    c = _inputs(35, 40, 3, seed=3)
    for name in ("targets", "vertices"):
        c[name] = c[name] * scale
    c["rc2"] = c["rc2"] * scale**2
    segments = 1e-65 < scale < 1e65
    _check(_paths(c, include_segments=segments) + _projected(c, c["vertices"][:, 0, :].copy()))


@pytest.mark.parametrize("where", ["target", "vertex", "strength", "ray_dir"])
def test_batch_keeps_nan_in_its_case_and_target(where):
    """A NaN has the same effect as in one call for each case."""
    c = _inputs(40, 50, 10, seed=4)
    name, index = {
        "target": ("targets", (7, 1)),
        "vertex": ("vertices", (9, 0, 2)),
        "strength": ("strength", (3, 9)),
        "ray_dir": ("ray_dir", (3, 0)),
    }[where]
    c[name][index] = np.nan
    func, args, kw = _paths(c)[0]
    out = _call(func, *args, **kw)
    for k in range(10):
        one = _call(
            ops.biot_savart_open_polyline_eval, c["targets"], c["vertices"],
            ray_dir=np.tile(c["ray_dir"][k], (50, 1)), strength=c["strength"][k].copy(), rc2=c["rc2"],
        )
        good = np.isfinite(one).all(axis=1)
        assert np.array_equal(np.isfinite(out[k]).all(axis=1), good), k
        if good.any():
            assert np.max(np.abs(out[k] - one)[good]) <= LIMIT * np.max(np.abs(one[good])), k


def test_batch_projected_sum_skips_a_zero_divisor():
    """A source at the target without a core has no term, and its case stays finite."""
    c = _inputs(40, 45, 9, seed=5)
    sources = c["vertices"][:, 0, :].copy()
    c["targets"][5] = sources[11]
    c["rc2"][11] = 0.0
    _check(_projected(c, sources))
