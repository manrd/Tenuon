# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU accuracy and edge-case tests for the planar polygon operators.

The CPU backend is the reference. The geometry and the densities have the type float64. The
matrices can have the type float32. The polygons contain convex, non-convex, thin, very small and
very large quadrilaterals, triangles and polygons with an edge without length. The targets contain
points in the plane of a polygon, on its corners, its edges and the lines of its edges, points
very close to the plane, and points at the exact limit between the near field and the far field.
"""

from __future__ import annotations

import numpy as np
import pytest

import tenuon
from tenuon import ops

_TOL = {"float64": (1e-12, 1e-13), "float32": (1e-5, 1e-6)}


def _torch_gpu():
    if not ({"cuda", "rocm"} & set(tenuon.available_backends())):
        pytest.skip("No GPU backend (CUDA or ROCm) enabled in this build")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No PyTorch GPU device available")
    return torch


def _polygons(n: int, seed: int) -> np.ndarray:
    """Return n quadrilaterals with the shape (n, 4, 3)."""
    rng = np.random.default_rng(seed)
    quads = np.empty((n, 4, 3))
    for i in range(n):
        base = np.array([[0.0, 0.0], [1.0, 0.1], [0.9, 0.8], [-0.1, 0.7]]) + rng.uniform(-0.1, 0.1, (4, 2))
        kind = i % 10
        if kind == 1:
            base = np.array([[0.0, 0.0], [1.0, 0.0], [0.25, 0.25], [0.0, 1.0]])  # Non-convex.
        elif kind == 2:
            base[3] = base[2]  # Triangle.
        elif kind == 3:
            base[3] = base[0]  # Triangle with the last edge without length.
        elif kind == 4:
            base[:, 1] *= 0.02  # Thin.
        elif kind == 5:
            base[1] = base[0]  # First edge without length.
        elif kind == 6:
            base = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.2, 0.2]])  # Non-convex at corner 3.
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        scale = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0e-3, 30.0, 0.3)[kind]
        warp = rng.uniform(-0.02, 0.02, 4) if kind in (0, 9) else np.zeros(4)
        local = np.concatenate([base, warp[:, None]], axis=1) * scale
        quads[i] = local @ q.T + rng.uniform(-2.0, 2.0, 3)
    return quads


def _targets(n: int, quads: np.ndarray, seed: int) -> np.ndarray:
    """Return n targets. Most of them have a special position for one of the polygons."""
    rng = np.random.default_rng(seed)
    out = rng.uniform(-3.0, 3.0, size=(n, 3))
    for i in range(n):
        q = quads[rng.integers(len(quads))]
        center = q.mean(axis=0)
        normal = np.cross(q[2] - q[0], q[3] - q[1])
        length = np.linalg.norm(normal)
        normal = normal / length if length > 0.0 else normal
        size = np.max(np.linalg.norm(q - center, axis=1))
        kind = i % 9
        if kind == 1:
            out[i] = center
        elif kind == 2:
            out[i] = q[rng.integers(4)]
        elif kind == 3:
            k = rng.integers(4)
            out[i] = 0.5 * (q[k] + q[(k + 1) % 4])
        elif kind == 4:
            k = rng.integers(4)
            out[i] = q[k] + 1.7 * (q[(k + 1) % 4] - q[k])
        elif kind == 5:
            out[i] = center + (0.1 * (q[1] - q[0])) + normal * size * 1.0e-9
        elif kind == 6:
            out[i] = center - normal * size * rng.uniform(0.0, 0.1)
        elif kind == 7:
            direction = rng.normal(size=3)
            out[i] = center + direction / np.linalg.norm(direction) * size * rng.uniform(0.5, 12.0)
    return out


def _to_numpy(x) -> np.ndarray:
    return (x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)).astype(np.float64)


def _assert_same(got, ref, dtype: str, what: str) -> None:
    """Compare two results relative to the largest finite value of the row and to each value."""
    got, ref = _to_numpy(got), _to_numpy(ref)
    assert got.shape == ref.shape
    assert np.array_equal(np.isfinite(got), np.isfinite(ref)), f"{what}: finite values differ"
    ok = np.isfinite(ref)
    rtol, atol = _TOL[dtype]
    scale = max(1.0, float(np.max(np.abs(ref[ok]), initial=0.0)))
    err = np.abs(got[ok] - ref[ok])
    limit = rtol * np.abs(ref[ok]) + atol * scale
    assert np.all(err <= limit), f"{what}: worst error {np.max(err / limit):.2e} of the limit"


def _device(torch, *arrays):
    return [torch.as_tensor(a, device="cuda") for a in arrays]


def _geometry(torch, n_t: int, n_s: int, *, offset: float = 0.0, seed: int = 5):
    quads = _polygons(n_s, seed)
    targets = _targets(n_t, quads, seed + 1) + offset
    corners = (quads + offset).reshape(-1, 3)
    index = np.arange(4 * n_s, dtype=np.int64).reshape(n_s, 4)
    host = ops.precompute_polygons_3d(corners, index)
    dev_targets, dev_corners, dev_index = _device(torch, targets, corners, index)
    return targets, host, dev_targets, ops.precompute_polygons_3d(dev_corners, dev_index)


_SIZES = [(1, 1), (3, 130), (70, 65), (200, 37), (33, 129)]
_OPTIONS = [
    {},
    {"far_field_ratio": 1.5, "plane_limit": "plus_normal"},
    {"far_field_ratio": float("inf"), "plane_limit": "principal_value"},
    {"far_field_mode": "monopole"},
    {"far_field_ratio": 20.0},
]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("n_t,n_s", _SIZES)
def test_matrices_match_cpu(dtype, n_t, n_s):
    """All forms of the matrix operator agree with the CPU backend."""
    torch = _torch_gpu()
    targets, host, dev_targets, dev = _geometry(torch, n_t, n_s)
    for options in _OPTIONS:
        for layout in ("row_major", "col_major"):
            kwargs = {"layout": layout, "out_dtype": dtype, **options}
            ref = ops.laplace_polygon_matrices(targets, host, **kwargs)
            got = ops.laplace_polygon_matrices(dev_targets, dev, **kwargs)
            for name, g, r in zip(("double", "single"), got, ref):
                _assert_same(g, r, dtype, f"{name} {layout} {options}")
        for want in ({"want_single": False}, {"want_double": False}):
            ref = ops.laplace_polygon_matrices(targets, host, out_dtype=dtype, **want, **options)
            got = ops.laplace_polygon_matrices(dev_targets, dev, out_dtype=dtype, **want, **options)
            for g, r in zip(got, ref):
                assert (g is None) == (r is None)
                if r is not None:
                    _assert_same(g, r, dtype, f"{want} {options}")


def test_undefined_targets_match_cpu():
    """Targets with an infinite or undefined coordinate give the results of the CPU backend."""
    torch = _torch_gpu()
    targets, host, _, dev = _geometry(torch, 72, 65)
    for k, value in enumerate((np.nan, np.inf, -np.inf)):
        for axis in range(3):
            targets[5 * k + axis, axis] = value
    dev_targets = _device(torch, targets)[0]
    density = np.random.default_rng(4).normal(size=65)
    dev_density = _device(torch, density)[0]
    for options in _OPTIONS:
        ref = ops.laplace_polygon_matrices(targets, host, **options)
        got = ops.laplace_polygon_matrices(dev_targets, dev, **options)
        for name, g, r in zip(("double", "single"), got, ref):
            _assert_same(g, r, "float64", f"{name} {options}")
        ref = ops.laplace_polygon_single_matvec(targets, host, density, **options)
        got = ops.laplace_polygon_single_matvec(dev_targets, dev, dev_density, **options)
        _assert_same(got, ref, "float64", f"product {options}")


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("n_t,n_s", _SIZES)
def test_velocities_match_cpu(dtype, n_t, n_s):
    """The gradients of the single layer and of the double layer agree with the CPU backend."""
    torch = _torch_gpu()
    targets, host, dev_targets, dev = _geometry(torch, n_t, n_s)
    for options in _OPTIONS:
        ref = ops.laplace_polygon_velocity_single(targets, host, out_dtype=dtype, **options)
        got = ops.laplace_polygon_velocity_single(dev_targets, dev, out_dtype=dtype, **options)
        _assert_same(got, ref, dtype, f"single {options}")
        rest = {k: v for k, v in options.items() if k != "plane_limit"}
        for reg_radius in (0.0, 0.05):
            kwargs = {"reg_radius": reg_radius, "out_dtype": dtype, **rest}
            ref = ops.laplace_polygon_velocity_double(targets, host, **kwargs)
            got = ops.laplace_polygon_velocity_double(dev_targets, dev, **kwargs)
            _assert_same(got, ref, dtype, f"double {reg_radius} {rest}")


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("n_t,n_s", [(1, 1), (70, 65), (33, 129), (260, 140)])
def test_products_match_cpu(dtype, n_t, n_s):
    """The matrix-free products and the pair operators agree with the CPU backend."""
    torch = _torch_gpu()
    targets, host, dev_targets, dev = _geometry(torch, n_t, n_s)
    _, host_b, _, dev_b = _geometry(torch, n_t, n_s, seed=23)
    rng = np.random.default_rng(3)
    for options in _OPTIONS:
        order = {
            "far_field_ratio": options.get("far_field_ratio", 5.0),
            "far_field_order": options.get("far_field_mode", "quadrupole"),
        }
        for columns in (1, 6, 9):
            density = rng.normal(size=(n_s, columns) if columns > 1 else n_s)
            dev_density = _device(torch, density)[0]
            what = f"{columns} columns {options}"
            ref = ops.laplace_polygon_single_matvec(targets, host, density, **options)
            got = ops.laplace_polygon_single_matvec(dev_targets, dev, dev_density, **options)
            _assert_same(got, ref, "float64", f"single {what}")
            ref = ops.laplace_polygon_double_matvec(targets, host, density, **order)
            got = ops.laplace_polygon_double_matvec(dev_targets, dev, dev_density, **order)
            _assert_same(got, ref, "float64", f"double {what}")
            ref = ops.laplace_polygon_pair_matvec(targets, host, host_b, -0.7, density, **order)
            got = ops.laplace_polygon_pair_matvec(dev_targets, dev, dev_b, -0.7, dev_density, **order)
            _assert_same(got, ref, "float64", f"pair {what}")
            for second, dev_second in ((host_b, dev_b), (None, None)):
                for layout in ("row_major", "col_major"):
                    kwargs = {"layout": layout, "out_dtype": dtype, **options}
                    ref = ops.laplace_polygon_pair_system(targets, host, second, 0.3, density, **kwargs)
                    got = ops.laplace_polygon_pair_system(
                        dev_targets, dev, dev_second, 0.3, dev_density, **kwargs)
                    _assert_same(got[0], ref[0], dtype, f"pair system matrix {layout} {what}")
                    _assert_same(got[1], ref[1], "float64", f"pair system sum {layout} {what}")


@pytest.mark.parametrize("n_t,n_s", [(950, 900), (6300, 130), (130, 6300)])
def test_large_products_match_cpu(n_t, n_s):
    """Products with many pairs use prepared polygons. They agree with the CPU backend and are
    repeatable, also for undefined targets and for blocks with very different coordinates."""
    torch = _torch_gpu()
    targets, host, _, dev = _geometry(torch, n_t, n_s)
    _, host_b, _, dev_b = _geometry(torch, n_t, n_s, seed=23)
    targets[5, 1] = np.nan
    targets[70, 2] = np.inf
    targets[-1] = (4.0e5, -3.0, 2.0)
    dev_targets = _device(torch, targets)[0]
    rng = np.random.default_rng(9)
    for options in ({}, {"far_field_mode": "monopole", "far_field_ratio": 4.0}, {"far_field_ratio": 20.0}):
        order = {
            "far_field_ratio": options.get("far_field_ratio", 5.0),
            "far_field_order": options.get("far_field_mode", "quadrupole"),
        }
        for columns in (1, 6, 8):
            density = rng.normal(size=(n_s, columns) if columns > 1 else n_s)
            dev_density = _device(torch, density)[0]
            what = f"{columns} columns {options}"
            ref = ops.laplace_polygon_single_matvec(targets, host, density, **options)
            got = ops.laplace_polygon_single_matvec(dev_targets, dev, dev_density, **options)
            again = ops.laplace_polygon_single_matvec(dev_targets, dev, dev_density, **options)
            assert np.array_equal(_to_numpy(got), _to_numpy(again), equal_nan=True)
            _assert_same(got, ref, "float64", f"single {what}")
            ref = ops.laplace_polygon_double_matvec(targets, host, density, **order)
            got = ops.laplace_polygon_double_matvec(dev_targets, dev, dev_density, **order)
            _assert_same(got, ref, "float64", f"double {what}")
            ref = ops.laplace_polygon_pair_matvec(targets, host, host_b, -0.7, density, **order)
            got = ops.laplace_polygon_pair_matvec(dev_targets, dev, dev_b, -0.7, dev_density, **order)
            _assert_same(got, ref, "float64", f"pair {what}")
            for second, dev_second, dtype, layout in (
                (host_b, dev_b, "float64", "row_major"),
                (host_b, dev_b, "float32", "col_major"),
                (None, None, "float32", "row_major"),
                (None, None, "float64", "col_major"),
            ):
                kwargs = {"layout": layout, "out_dtype": dtype, **options}
                ref = ops.laplace_polygon_pair_system(targets, host, second, 0.3, density, **kwargs)
                got = ops.laplace_polygon_pair_system(dev_targets, dev, dev_second, 0.3, dev_density, **kwargs)
                _assert_same(got[0], ref[0], dtype, f"pair system matrix {layout} {what}")
                _assert_same(got[1], ref[1], "float64", f"pair system sum {layout} {what}")


def test_large_products_far_from_the_origin():
    """Large coordinates do not change the accuracy or the selected functions."""
    torch = _torch_gpu()
    targets, host, dev_targets, dev = _geometry(torch, 950, 900, offset=1000.0)
    density = np.random.default_rng(11).normal(size=(900, 6))
    dev_density = _device(torch, density)[0]
    for name in ("single", "double"):
        ref = getattr(ops, f"laplace_polygon_{name}_matvec")(targets, host, density)
        got = _to_numpy(getattr(ops, f"laplace_polygon_{name}_matvec")(dev_targets, dev, dev_density))
        # Both backends work with coordinates that have a rounding error of 1e-13.
        assert np.max(np.abs(got - ref)) <= 1e-9 * np.max(np.abs(ref))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_double_sets_match_cpu(dtype):
    """The weighted sum of double-layer matrices agrees with the CPU backend for 1 to 5 sets."""
    torch = _torch_gpu()
    n_t, n_s = 90, 70
    targets, _, dev_targets, _ = _geometry(torch, n_t, n_s)
    sets = [_geometry(torch, n_t, n_s, seed=30 + k)[1::2] for k in range(5)]
    weights = np.array([1.0, -0.5, 0.25, 2.0, 0.75])
    for count in (1, 2, 5):
        host = [s[0] for s in sets[:count]]
        dev = [s[1] for s in sets[:count]]
        for w in (None, weights[:count]):
            for layout in ("row_major", "col_major"):
                ref = ops.laplace_polygon_double_sets(targets, host, w, layout=layout, out_dtype=dtype)
                got = ops.laplace_polygon_double_sets(dev_targets, dev, w, layout=layout, out_dtype=dtype)
                _assert_same(got, ref, dtype, f"{count} sets {layout}")


@pytest.mark.parametrize("n_sets", [3, 10])
def test_double_sets_float32_cancellation_accumulates_in_fp64(n_sets):
    """Cancelling large weighted sets accumulate in FP64 before casting to float32."""
    torch = _torch_gpu()
    n_t, n_s = 16, 12
    targets, host_a, dev_targets, dev_a = _geometry(torch, n_t, n_s, seed=41)
    _, host_b, _, dev_b = _geometry(torch, n_t, n_s, seed=42)
    host = [host_a, host_a] + [host_b] * (n_sets - 2)
    dev = [dev_a, dev_a] + [dev_b] * (n_sets - 2)
    weights = np.array([1.0e6, -1.0e6] + [1.0 / (n_sets - 2)] * (n_sets - 2), dtype=np.float64)
    for layout in ("row_major", "col_major"):
        ref = ops.laplace_polygon_double_sets(targets, host, weights, layout=layout, out_dtype="float32")
        got = ops.laplace_polygon_double_sets(dev_targets, dev, weights, layout=layout, out_dtype="float32")
        _assert_same(got, ref, "float32", f"cancel {n_sets} sets {layout}")


def test_velocity_double_distant_cutoff_avx2_matches_scalar():
    """Distant unregularized double-layer velocity keeps AVX2 parity with scalar CPU."""
    import os
    import subprocess
    import sys

    corners = np.array(
        [[[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]]],
        dtype=np.float64,
    )
    geom = ops.precompute_polygons_3d(corners)
    dists = np.array([1.0e3, 1.0e4, 1.0e5, 1.0e6], dtype=np.float64)
    targets = np.ascontiguousarray(np.column_stack([dists, 0.25 * np.ones_like(dists), 0.1 * np.ones_like(dists)]))
    got = np.asarray(
        ops.laplace_polygon_velocity_double(
            targets, geom, reg_radius=0.0, far_field_ratio=float("inf")
        )
    )
    code = (
        "import json, numpy as np; from tenuon import ops; "
        "c=np.array([[[-0.5,-0.5,0.0],[0.5,-0.5,0.0],[0.5,0.5,0.0],[-0.5,0.5,0.0]]]); "
        "g=ops.precompute_polygons_3d(c); "
        "d=np.array([1e3,1e4,1e5,1e6]); "
        "t=np.ascontiguousarray(np.column_stack([d,0.25*np.ones_like(d),0.1*np.ones_like(d)])); "
        "v=ops.laplace_polygon_velocity_double(t, g, reg_radius=0.0, far_field_ratio=float('inf')); "
        "print(json.dumps(v.tolist()))"
    )
    env = os.environ.copy()
    env["TENUON_DISABLE_AVX2"] = "1"
    env["TENUON_DISABLE_AVX512"] = "1"
    import json

    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, env=env)
    ref = np.asarray(json.loads(proc.stdout.strip()), dtype=np.float64)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, ref, rtol=1.0e-12, atol=1.0e-20)


@pytest.mark.parametrize("n_t,n_s", [(1, 1), (3, 130), (200, 37), (300, 260)])
def test_eval_matches_cpu(n_t, n_s):
    """The potential and the gradient of given densities agree with the CPU backend."""
    torch = _torch_gpu()
    targets, host, dev_targets, dev = _geometry(torch, n_t, n_s)
    rng = np.random.default_rng(4)
    single, double = rng.normal(size=(2, n_s))
    dev_single, dev_double = _device(torch, single, double)
    for options in _OPTIONS:
        for reg_radius in (0.0, 0.05):
            for use in ((True, True), (True, False), (False, True)):
                arg = [a if u else None for a, u in zip((single, double), use)]
                dev_arg = [a if u else None for a, u in zip((dev_single, dev_double), use)]
                ref = ops.laplace_polygon_eval(targets, host, *arg, reg_radius=reg_radius, **options)
                got = ops.laplace_polygon_eval(dev_targets, dev, *dev_arg, reg_radius=reg_radius, **options)
                for name, g, r in zip(("potential", "gradient"), got, ref):
                    _assert_same(g, r, "float64", f"{name} {use} {reg_radius} {options}")


@pytest.mark.parametrize("n_t,n_s", [(950, 900), (6300, 130), (130, 6300)])
def test_large_eval_matches_cpu(n_t, n_s):
    """The evaluation with many pairs uses prepared polygons. It agrees with the CPU backend and is
    repeatable, also for undefined targets."""
    torch = _torch_gpu()
    targets, host, _, dev = _geometry(torch, n_t, n_s)
    targets[5, 1] = np.nan
    targets[70, 2] = np.inf
    targets[-1] = (4.0e5, -3.0, 2.0)
    dev_targets = _device(torch, targets)[0]
    single, double = np.random.default_rng(14).normal(size=(2, n_s))
    dev_single, dev_double = _device(torch, single, double)
    for options in _OPTIONS:
        for use in ((True, True), (True, False), (False, True)):
            arg = [a if u else None for a, u in zip((single, double), use)]
            dev_arg = [a if u else None for a, u in zip((dev_single, dev_double), use)]
            ref = ops.laplace_polygon_eval(targets, host, *arg, **options)
            got = ops.laplace_polygon_eval(dev_targets, dev, *dev_arg, **options)
            again = ops.laplace_polygon_eval(dev_targets, dev, *dev_arg, **options)
            # Without a far field, the potential at the last target is a difference of values that are
            # 1e11 times larger. No backend has correct digits there, so the comparison omits it.
            rows = slice(None, -1) if options.get("far_field_ratio") == float("inf") else slice(None)
            for name, g, a, r in zip(("potential", "gradient"), got, again, ref):
                assert np.array_equal(_to_numpy(g), _to_numpy(a), equal_nan=True)
                _assert_same(g[rows], r[rows], "float64", f"{name} {use} {options}")


def test_far_field_limit_is_exact():
    """Targets at the exact far-field radius get the field that the CPU backend selects."""
    torch = _torch_gpu()
    corners = np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]])
    index = np.arange(4, dtype=np.int64).reshape(1, 4)
    host = ops.precompute_polygons_3d(corners, index)
    dev = ops.precompute_polygons_3d(*_device(torch, corners, index))
    radius = 1.5 * np.sqrt(2.0)
    steps = np.arange(-40, 41)
    distance = radius * (1.0 + steps * 2.0**-52)
    distance = np.concatenate([distance, radius * (1.0 + steps * 2.0**-24)])
    targets = np.stack([0.6 * distance, np.zeros_like(distance), 0.8 * distance], axis=1)
    ref = ops.laplace_polygon_matrices(targets, host, far_field_ratio=1.5)
    got = ops.laplace_polygon_matrices(_device(torch, targets)[0], dev, far_field_ratio=1.5)
    # The two fields differ by about 1e-3 at this ratio, so a wrong selection is visible.
    assert np.ptp(ref[0]) > 1e-5
    for g, r in zip(got, ref):
        _assert_same(g, r, "float64", "far-field limit")


def test_large_coordinate_offset():
    """Polygons far from the origin keep the accuracy of the CPU backend."""
    torch = _torch_gpu()
    targets, host, dev_targets, dev = _geometry(torch, 80, 66, offset=100.0)
    for g, r in zip(ops.laplace_polygon_matrices(dev_targets, dev), ops.laplace_polygon_matrices(targets, host)):
        got, ref = _to_numpy(g), _to_numpy(r)
        # Both backends work with coordinates that have a rounding error of 1e-14.
        assert np.max(np.abs(got - ref)) <= 1e-10 * max(1.0, np.max(np.abs(ref)))
