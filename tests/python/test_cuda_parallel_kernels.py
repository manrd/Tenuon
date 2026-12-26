# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity tests for the pair-parallel and source-split kernels of the GPU backends.

The GPU backends (CUDA and ROCm) give one thread to one (target, source) pair
for tensor and matrix outputs, and one warp to one target for reductions. These
tests compare every such path with the CPU float64 reference, check that
repeated calls are bitwise identical, and cover the edge cases of the column
scatter and the stream-ordered memory pool.
"""

from __future__ import annotations

import numpy as np
import pytest

import tenuon
from tenuon import ops

torch = pytest.importorskip("torch")
GPU_COMPILED = tenuon.cuda_compiled() or tenuon.rocm_compiled()
if not GPU_COMPILED or not torch.cuda.is_available():  # pragma: no cover - depends on the host
    pytest.skip("GPU backend (CUDA or ROCm) or device is not available", allow_module_level=True)

TOL = {"float64": 1.0e-12, "float32": 1.0e-5}


def _rel(got, ref) -> float:
    g = np.asarray(got.cpu().numpy() if hasattr(got, "cpu") else got, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    if r.size == 0:
        return 0.0
    return float(np.max(np.abs(g - r)) / max(float(np.max(np.abs(r))), 1.0))


def _gpu(a, dtype=None):
    t = torch.from_numpy(np.ascontiguousarray(a))
    if dtype is not None:
        t = t.to(dtype)
    return t.cuda()


def _polyline_case(n_t: int, n_s: int, n_verts: int, seed: int):
    rng = np.random.default_rng(seed)
    targets = rng.uniform(-2.0, 2.0, size=(n_t, 3))
    normals = rng.normal(size=(n_t, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    base = rng.uniform(-1.5, 1.5, size=(n_s, 1, 3))
    steps = rng.uniform(0.05, 0.4, size=(n_s, n_verts, 3))
    vertices = base + np.cumsum(steps, axis=1)
    ray = rng.normal(size=(n_s, 3))
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    return {
        "targets": targets,
        "normals": normals,
        "vertices": np.ascontiguousarray(vertices),
        "ray_dir": ray,
        "strength": rng.uniform(-2.0, 2.0, size=(n_s,)),
        "rc2": rng.uniform(0.001, 0.01, size=(n_s,)),
        "src_group": (np.arange(n_s) % 3).astype(np.int64),
        "target_group": (np.arange(n_t) % 3).astype(np.int64),
        "target_rc2": rng.uniform(0.001, 0.01, size=(n_t,)),
    }


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("n_t,n_s", [(1, 1), (1, 37), (37, 1), (64, 64), (129, 70), (700, 33), (5, 300), (64, 256)])
@pytest.mark.parametrize("regularization", ["finite_scully", "algebraic", "cutoff"])
def test_open_polyline_eval_and_tensor_parity(dtype, n_t, n_s, regularization):
    c = _polyline_case(n_t, n_s, 4, 1000 + n_t + n_s)
    tdt = torch.float64 if dtype == "float64" else torch.float32
    kw_cpu = dict(
        ray_dir=c["ray_dir"], rc2=c["rc2"], src_group=c["src_group"],
        target_group=c["target_group"], target_rc2=c["target_rc2"],
        use_cross_group=True, regularization=regularization,
    )
    kw_gpu = dict(
        ray_dir=_gpu(c["ray_dir"], tdt), rc2=_gpu(c["rc2"], tdt), src_group=_gpu(c["src_group"]),
        target_group=_gpu(c["target_group"]), target_rc2=_gpu(c["target_rc2"], tdt),
        use_cross_group=True, regularization=regularization,
    )
    tg = _gpu(c["targets"], tdt)
    vg = _gpu(c["vertices"], tdt)

    ref = ops.biot_savart_open_polyline_eval(c["targets"], c["vertices"], strength=c["strength"], **kw_cpu)
    got = ops.biot_savart_open_polyline_eval(tg, vg, strength=_gpu(c["strength"], tdt), **kw_gpu)
    again = ops.biot_savart_open_polyline_eval(tg, vg, strength=_gpu(c["strength"], tdt), **kw_gpu)
    assert _rel(got, ref) <= TOL[dtype]
    assert torch.equal(got, again)

    ref_t = ops.biot_savart_open_polyline_tensor(c["targets"], c["vertices"], scale=c["strength"], **kw_cpu)
    got_t = ops.biot_savart_open_polyline_tensor(tg, vg, scale=_gpu(c["strength"], tdt), **kw_gpu)
    assert got_t.shape == (n_t, n_s, 3)
    assert _rel(got_t, ref_t) <= TOL[dtype]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("layout", ["row_major", "col_major"])
@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
def test_open_polyline_matrix_scatter_parity(dtype, layout, index_dtype):
    n_t, n_s = 150, 301
    c = _polyline_case(n_t, n_s, 3, 77)
    tdt = torch.float64 if dtype == "float64" else torch.float32
    rng = np.random.default_rng(5)
    n_cols = 40
    # Uneven column lists: some columns get many sources and some get none.
    col = rng.integers(0, n_cols - 5, size=n_s).astype(index_dtype)
    col[:30] = 3
    sign = rng.choice([-1.0, 1.0], size=n_s)
    ref = ops.biot_savart_open_polyline_matrix(
        c["targets"], c["normals"], c["vertices"], ray_dir=c["ray_dir"], scale=sign,
        rc2=c["rc2"], col_index=col.astype(np.int64), n_cols=n_cols, layout=layout,
    )
    kw = dict(
        ray_dir=_gpu(c["ray_dir"], tdt), scale=_gpu(sign, tdt), rc2=_gpu(c["rc2"], tdt),
        col_index=_gpu(col), n_cols=n_cols, layout=layout,
    )
    got = ops.biot_savart_open_polyline_matrix(_gpu(c["targets"], tdt), _gpu(c["normals"], tdt), _gpu(c["vertices"], tdt), **kw)
    again = ops.biot_savart_open_polyline_matrix(_gpu(c["targets"], tdt), _gpu(c["normals"], tdt), _gpu(c["vertices"], tdt), **kw)
    assert got.shape == (n_t, n_cols)
    assert _rel(got, ref) <= TOL[dtype]
    assert torch.equal(got, again)
    # Columns without any source are exactly zero.
    empty = [k for k in range(n_cols) if not np.any(col == k)]
    assert empty
    assert float(got[:, empty].abs().max()) == 0.0


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("layout", ["row_major", "col_major"])
@pytest.mark.parametrize("n_t,n_s", [(1, 1), (5, 300), (300, 5), (257, 129)])
def test_open_polyline_matrix_direct_parity(dtype, layout, n_t, n_s):
    c = _polyline_case(n_t, n_s, 4, 11 + n_t)
    tdt = torch.float64 if dtype == "float64" else torch.float32
    ref = ops.biot_savart_open_polyline_matrix(
        c["targets"], c["normals"], c["vertices"], ray_dir=c["ray_dir"], scale=c["strength"],
        rc2=c["rc2"], layout=layout,
    )
    got = ops.biot_savart_open_polyline_matrix(
        _gpu(c["targets"], tdt), _gpu(c["normals"], tdt), _gpu(c["vertices"], tdt),
        ray_dir=_gpu(c["ray_dir"], tdt), scale=_gpu(c["strength"], tdt), rc2=_gpu(c["rc2"], tdt),
        layout=layout,
    )
    assert _rel(got, ref) <= TOL[dtype]


def _loop_case(n_t: int, n_s: int, seed: int):
    rng = np.random.default_rng(seed)
    targets = rng.uniform(-2.0, 2.0, size=(n_t, 3))
    normals = rng.normal(size=(n_t, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    c0 = rng.uniform(-1.5, 1.5, size=(n_s, 1, 3))
    offs = np.array([[0.0, 0.0, 0.0], [0.4, 0.03, 0.0], [0.35, 0.45, 0.04], [-0.02, 0.42, 0.03]])
    corners = np.ascontiguousarray(c0 + offs[None, :, :])
    return targets, normals, corners, rng.normal(size=(n_s,)), rng.uniform(0.01, 0.04, size=(n_s,))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("n_t,n_s", [(1, 1), (3, 200), (200, 3), (161, 97)])
def test_closed_loop_parity(dtype, n_t, n_s):
    targets, normals, corners, weight, rc2 = _loop_case(n_t, n_s, 3 + n_t + n_s)
    tdt = torch.float64 if dtype == "float64" else torch.float32
    tg, ng, cg = _gpu(targets, tdt), _gpu(normals, tdt), _gpu(corners, tdt)
    wg, rg = _gpu(weight, tdt), _gpu(rc2, tdt)

    ref = ops.biot_savart_closed_loop_eval(targets, corners, weight=weight, rc2=rc2)
    got = ops.biot_savart_closed_loop_eval(tg, cg, weight=wg, rc2=rg)
    again = ops.biot_savart_closed_loop_eval(tg, cg, weight=wg, rc2=rg)
    assert _rel(got, ref) <= TOL[dtype]
    assert torch.equal(got, again)
    for layout in ("row_major", "col_major"):
        ref_m = ops.biot_savart_closed_loop_matrix(targets, normals, corners, rc2=rc2, layout=layout)
        got_m = ops.biot_savart_closed_loop_matrix(tg, ng, cg, rc2=rg, layout=layout)
        assert _rel(got_m, ref_m) <= TOL[dtype]
    ref_t = ops.biot_savart_closed_loop_tensor(targets, corners, rc2=rc2)
    got_t = ops.biot_savart_closed_loop_tensor(tg, cg, rc2=rg)
    assert _rel(got_t, ref_t) <= TOL[dtype]


def _polygons(m: int, seed: int):
    rng = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(m)))
    corners = []
    for k in range(m):
        x0, y0 = (k % side) * 0.3, (k // side) * 0.3
        z = 0.05 * np.sin(x0)
        corners.append([[x0, y0, z], [x0 + 0.3, y0, z], [x0 + 0.3, y0 + 0.3, z], [x0, y0 + 0.3, z]])
    corners = np.asarray(corners, dtype=np.float64)
    targets = corners.mean(axis=1) + np.array([0.0, 0.0, 0.1]) + 0.01 * rng.standard_normal((m, 3))
    return np.ascontiguousarray(corners), np.ascontiguousarray(targets)


@pytest.mark.parametrize("m", [1, 7, 64, 200])
@pytest.mark.parametrize("out_dtype", ["float64", "float32"])
def test_laplace_flat_kernels_parity(m, out_dtype):
    corners, targets = _polygons(m, 9 + m)
    geom_c = ops.precompute_polygons_3d(corners)
    geom_g = ops.precompute_polygons_3d(_gpu(corners))
    tg = _gpu(targets)
    for name in ("laplace_polygon_velocity_single", "laplace_polygon_velocity_double"):
        ref = getattr(ops, name)(targets, geom_c, far_field_ratio=5.0)
        got = getattr(ops, name)(tg, geom_g, far_field_ratio=5.0, out_dtype=out_dtype)
        assert _rel(got, ref) <= TOL[out_dtype]
    for layout in ("row_major", "col_major"):
        ref = ops.laplace_polygon_matrices(targets, geom_c, far_field_ratio=5.0, layout=layout)
        got = ops.laplace_polygon_matrices(tg, geom_g, far_field_ratio=5.0, layout=layout, out_dtype=out_dtype)
        for a, b in zip(got, ref, strict=True):
            assert _rel(a, b) <= TOL[out_dtype]


def test_device_pool_reuse_after_free():
    """Geometry buffers are freed and allocated again in a loop.

    The stream-ordered pool keeps freed memory cached. Every new buffer must
    hold correct data, also when the previous buffer is already released.
    """
    corners, targets = _polygons(48, 3)
    ref = ops.laplace_polygon_velocity_single(targets, ops.precompute_polygons_3d(corners), far_field_ratio=5.0)
    cg, tg = _gpu(corners), _gpu(targets)
    for _ in range(20):
        got = ops.laplace_polygon_velocity_single(tg, ops.precompute_polygons_3d(cg), far_field_ratio=5.0)
        torch.cuda.synchronize()
        assert _rel(got, ref) <= 1.0e-12


def _lu_available() -> bool:
    import tenuon

    if not (tenuon.cusolver_compiled() or tenuon.rocsolver_compiled()):
        return False
    try:
        ops.DenseLU("float64").factorize(torch.eye(4, dtype=torch.float64, device="cuda").t().contiguous().t())
        return True
    except (RuntimeError, ValueError):
        return False


@pytest.mark.skipif(not _lu_available(), reason="DenseLU needs the cuSOLVER or rocSOLVER build")
@pytest.mark.parametrize("n", [256, 300, 700])
def test_dense_lu_mixed_precision_accuracy(n):
    rng = np.random.default_rng(n)
    a = rng.standard_normal((n, n)) / np.sqrt(n) + 4.0 * np.eye(n)
    b = rng.standard_normal((n, 5))
    ag = torch.from_numpy(np.asfortranarray(a)).cuda()
    ag = ag.t().contiguous().t() if not ag.t().is_contiguous() else ag
    bg = torch.from_numpy(np.asfortranarray(b)).cuda()
    bg = bg.t().contiguous().t() if not bg.t().is_contiguous() else bg
    lu = ops.DenseLU("float64", mixed_precision=True)
    assert lu.mixed_precision
    lu.factorize(ag)
    lu.solve(bg)
    x = bg.cpu().numpy()
    # The matrix is not overwritten in mixed mode.
    assert np.array_equal(ag.cpu().numpy(), a)
    x_ref = np.linalg.solve(a, b)
    assert np.max(np.abs(x - x_ref)) / np.max(np.abs(x_ref)) <= 1.0e-13
    assert not lu.refinement_fallback
    assert 1 <= lu.last_refinement_iterations <= 10


@pytest.mark.skipif(not _lu_available(), reason="DenseLU needs the cuSOLVER or rocSOLVER build")
def test_dense_lu_mixed_precision_fallback_on_hard_matrix():
    """A matrix with a condition number near 1e12 defeats float32 refinement.

    The solver must detect it and use the float64 LU instead.
    """
    n = 280
    rng = np.random.default_rng(1)
    q1, _ = np.linalg.qr(rng.standard_normal((n, n)))
    q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
    a = q1 @ np.diag(np.logspace(0, -12, n)) @ q2
    x_true = rng.standard_normal((n, 2))
    b = a @ x_true
    ag = torch.from_numpy(np.asfortranarray(a)).cuda().t().contiguous().t()
    bg = torch.from_numpy(np.asfortranarray(b)).cuda().t().contiguous().t()
    lu = ops.DenseLU("float64", mixed_precision=True)
    lu.factorize(ag)
    lu.solve(bg)
    x = bg.cpu().numpy()
    x64 = np.linalg.solve(a, b)
    assert lu.refinement_fallback
    assert np.max(np.abs(x - x64)) <= 1.0e-3 * np.max(np.abs(x64))
    res = np.linalg.norm(a @ x - b) / (np.linalg.norm(a) * np.linalg.norm(x) + np.linalg.norm(b))
    assert res <= 1.0e-14


@pytest.mark.skipif(not _lu_available(), reason="DenseLU needs the cuSOLVER or rocSOLVER build")
def test_dense_lu_mixed_precision_small_matrix_uses_float64():
    n = 40
    rng = np.random.default_rng(3)
    a = rng.standard_normal((n, n)) + 5.0 * np.eye(n)
    b = rng.standard_normal((n, 3))
    ag = torch.from_numpy(np.asfortranarray(a)).cuda().t().contiguous().t()
    bg = torch.from_numpy(np.asfortranarray(b)).cuda().t().contiguous().t()
    lu = ops.DenseLU("float64", mixed_precision=True)
    lu.factorize(ag)
    lu.solve(bg)
    assert lu.last_refinement_iterations == 0
    x_ref = np.linalg.solve(a, b)
    assert np.max(np.abs(bg.cpu().numpy() - x_ref)) / np.max(np.abs(x_ref)) <= 1.0e-13


@pytest.mark.skipif(not _lu_available(), reason="DenseLU needs the cuSOLVER or rocSOLVER build")
def test_dense_lu_default_mode_unchanged():
    lu = ops.DenseLU("float64")
    assert not lu.mixed_precision
    n = 50
    rng = np.random.default_rng(2)
    a = rng.standard_normal((n, n)) + 5.0 * np.eye(n)
    ag = torch.from_numpy(np.asfortranarray(a)).cuda().t().contiguous().t()
    lu.factorize(ag)
    # The default mode factorizes in place, so the matrix now holds the LU factors.
    assert not np.array_equal(ag.cpu().numpy(), a)
    assert lu.last_refinement_iterations == 0
    assert lu.last_info == 0
    assert not lu.is_singular


@pytest.mark.skipif(not _lu_available(), reason="DenseLU needs the cuSOLVER or rocSOLVER build")
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_dense_lu_transpose_solve_direct(dtype):
    n = 64
    rng = np.random.default_rng(17)
    a = rng.standard_normal((n, n)) + 4.0 * np.eye(n)
    b = rng.standard_normal((n, 3))
    np_dt = np.float64 if dtype == "float64" else np.float32
    a_dt = a.astype(np_dt)
    b_dt = b.astype(np_dt)
    ag = torch.from_numpy(np.asfortranarray(a_dt)).cuda().t().contiguous().t()
    bg = torch.from_numpy(np.asfortranarray(b_dt)).cuda().t().contiguous().t()
    lu = ops.DenseLU(dtype)
    lu.factorize(ag)
    lu.solve(bg, trans=True)
    x = bg.cpu().numpy()
    x_ref = np.linalg.solve(a_dt.T, b_dt)
    tol = 1.0e-12 if dtype == "float64" else 1.0e-5
    assert np.max(np.abs(x - x_ref)) / np.max(np.abs(x_ref)) <= tol


@pytest.mark.skipif(not _lu_available(), reason="DenseLU needs the cuSOLVER or rocSOLVER build")
def test_dense_lu_transpose_solve_mixed_precision():
    n = 300
    rng = np.random.default_rng(19)
    a = rng.standard_normal((n, n)) / np.sqrt(n) + 4.0 * np.eye(n)
    b = rng.standard_normal((n, 4))
    ag = torch.from_numpy(np.asfortranarray(a)).cuda().t().contiguous().t()
    bg = torch.from_numpy(np.asfortranarray(b)).cuda().t().contiguous().t()
    lu = ops.DenseLU("float64", mixed_precision=True)
    lu.factorize(ag)
    lu.solve(bg, trans=True)
    x = bg.cpu().numpy()
    x_ref = np.linalg.solve(a.T, b)
    assert np.array_equal(ag.cpu().numpy(), a)
    assert np.max(np.abs(x - x_ref)) / np.max(np.abs(x_ref)) <= 1.0e-13
    assert not lu.refinement_fallback
    assert 1 <= lu.last_refinement_iterations <= 10


@pytest.mark.skipif(not _lu_available(), reason="DenseLU needs the cuSOLVER or rocSOLVER build")
def test_dense_lu_non_throwing_and_async_info():
    n = 32
    rng = np.random.default_rng(23)
    a_ok = rng.standard_normal((n, n)) + 5.0 * np.eye(n)
    a_bad = a_ok.copy()
    a_bad[:, 7] = 0.0  # Exact zero column guarantees a zero pivot in getrf.

    # Non-throwing check on singular matrix.
    ag_bad = torch.from_numpy(np.asfortranarray(a_bad)).cuda().t().contiguous().t()
    lu_bad = ops.DenseLU("float64")
    lu_bad.factorize(ag_bad, check_singular=False)
    assert lu_bad.is_singular
    assert lu_bad.last_info > 0

    # Deferred sync_info on nonsingular matrix.
    ag_ok = torch.from_numpy(np.asfortranarray(a_ok)).cuda().t().contiguous().t()
    lu_ok = ops.DenseLU("float64")
    lu_ok.factorize(ag_ok, check_singular=False, sync_info=False)
    assert lu_ok.sync_info() == 0
    assert lu_ok.last_info == 0
    assert not lu_ok.is_singular

    # Deferred sync_info on singular matrix.
    ag_bad2 = torch.from_numpy(np.asfortranarray(a_bad)).cuda().t().contiguous().t()
    lu_bad2 = ops.DenseLU("float64")
    lu_bad2.factorize(ag_bad2, check_singular=False, sync_info=False)
    info = lu_bad2.sync_info()
    assert info > 0
    assert lu_bad2.last_info == info
    assert lu_bad2.is_singular


@pytest.mark.skipif(not _lu_available(), reason="DenseLU needs the cuSOLVER or rocSOLVER build")
@pytest.mark.parametrize("trans", [False, True])
def test_dense_lu_batch_solve(trans):
    batch, n, nrhs = 8, 64, 3
    bad_idx = 5
    rng = np.random.default_rng(31 + int(trans))
    mats = np.empty((batch, n, n), dtype=np.float64)
    rhs = np.empty((batch, n, nrhs), dtype=np.float64)
    for k in range(batch):
        a = rng.standard_normal((n, n)) + 5.0 * np.eye(n)
        if k == bad_idx:
            a[:, 10] = 0.0  # Exact zero column guarantees a zero pivot in getrf.
        mats[k] = a
        rhs[k] = rng.standard_normal((n, nrhs))

    # Build (K, N, N) and (K, N, M) GPU tensors with ColMajor per slice.
    mats_g = torch.from_numpy(np.ascontiguousarray(np.swapaxes(mats, 1, 2))).cuda().transpose(1, 2)
    rhs_g = torch.from_numpy(np.ascontiguousarray(np.swapaxes(rhs, 1, 2))).cuda().transpose(1, 2)
    x_g, info_g = ops.dense_lu_batch_solve(mats_g, rhs_g, trans=trans)
    info = info_g.cpu().numpy()
    x_all = x_g.cpu().numpy()

    assert info.shape == (batch,)
    assert info.dtype == np.int32
    assert info[bad_idx] > 0
    for k in range(batch):
        if k == bad_idx:
            continue
        assert info[k] == 0
        op_a = mats[k].T if trans else mats[k]
        x_ref = np.linalg.solve(op_a, rhs[k])
        assert np.max(np.abs(x_all[k] - x_ref)) / np.max(np.abs(x_ref)) <= 1.0e-12


@pytest.mark.parametrize("m,n_cols", [(1, 1), (33, 6), (200, 9)])
def test_laplace_matvec_and_pair_system_split_parity(m, n_cols):
    corners, targets = _polygons(m, 21 + m)
    corners_b = corners.copy()
    corners_b[:, :, 0] += 2.2
    corners_b[:, :, 1] *= -1.0
    rng = np.random.default_rng(m)
    sigma = rng.standard_normal((m, n_cols))
    ga, gb = ops.precompute_polygons_3d(corners), ops.precompute_polygons_3d(corners_b)
    gag, gbg = ops.precompute_polygons_3d(_gpu(corners)), ops.precompute_polygons_3d(_gpu(corners_b))
    tg, sg = _gpu(targets), _gpu(sigma)

    ref = ops.laplace_polygon_single_matvec(targets, ga, sigma, far_field_ratio=5.0)
    got = ops.laplace_polygon_single_matvec(tg, gag, sg, far_field_ratio=5.0)
    again = ops.laplace_polygon_single_matvec(tg, gag, sg, far_field_ratio=5.0)
    assert _rel(got, ref) <= 1.0e-12
    assert torch.equal(got, again)

    for layout in ("row_major", "col_major"):
        for geom_b, geom_bg in ((None, None), (gb, gbg)):
            ref_d, ref_r = ops.laplace_polygon_pair_system(
                targets, ga, geom_b, -1.0, sigma, far_field_ratio=5.0, layout=layout)
            got_d, got_r = ops.laplace_polygon_pair_system(
                tg, gag, geom_bg, -1.0, sg, far_field_ratio=5.0, layout=layout)
            assert _rel(got_d, ref_d) <= 1.0e-12
            assert _rel(got_r, ref_r) <= 1.0e-12


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("n_t,n_s", [(1, 1), (64, 64), (300, 41), (5000, 17), (17, 500)])
def test_2d_proj_split_parity(dtype, n_t, n_s):
    c = _polyline_case(n_t, n_s, 2, 400 + n_t)
    tdt = torch.float64 if dtype == "float64" else torch.float32
    sources = np.ascontiguousarray(c["vertices"][:, 0, :])
    axis = np.array([1.0, 0.0, 0.0])
    ref = ops.biot_savart_2d_proj(
        c["targets"], c["normals"], sources, c["strength"], axis, c["rc2"],
        src_group=c["src_group"], target_group=c["target_group"], target_rc2=c["target_rc2"],
        use_cross_group=True)
    got = ops.biot_savart_2d_proj(
        _gpu(c["targets"], tdt), _gpu(c["normals"], tdt), _gpu(sources, tdt), _gpu(c["strength"], tdt),
        axis.astype(np.float64 if dtype == "float64" else np.float32), _gpu(c["rc2"], tdt),
        src_group=_gpu(c["src_group"]), target_group=_gpu(c["target_group"]),
        target_rc2=_gpu(c["target_rc2"], tdt), use_cross_group=True)
    assert _rel(got, ref) <= TOL[dtype]


def test_dlpack_fast_path_default_and_side_stream():
    """Torch CUDA tensors cross as DLPack capsules only on the default stream.

    On a non-default PyTorch stream the extension receives the tensors through
    ``__dlpack__``, which orders the producer stream before the call. Both
    paths must give the CPU reference result.
    """
    rng = np.random.default_rng(7)
    n = 257
    targets = rng.uniform(-2.0, 2.0, size=(n, 3))
    seg_a = rng.uniform(-2.0, 2.0, size=(n, 3))
    seg_b = seg_a + 0.4
    strength = rng.uniform(-1.0, 1.0, size=(n,))
    rc = np.full(n, 0.05)
    ref = ops.biot_savart_segment_eval(targets, seg_a, seg_b, strength, rc)

    got = ops.biot_savart_segment_eval(_gpu(targets), _gpu(seg_a), _gpu(seg_b), _gpu(strength), _gpu(rc))
    assert _rel(got, ref) <= 1.0e-12

    side = torch.cuda.Stream()
    big = torch.rand((2048, 2048), device="cuda")
    with torch.cuda.stream(side):
        # Long work on the side stream, then the inputs are written on it.
        for _ in range(4):
            big = big @ big / 2048.0
        tg = torch.empty((n, 3), dtype=torch.float64, device="cuda")
        tg.copy_(torch.from_numpy(targets).to("cuda", non_blocking=True))
        got_side = ops.biot_savart_segment_eval(tg, _gpu(seg_a), _gpu(seg_b), _gpu(strength), _gpu(rc))
    side.synchronize()
    assert _rel(got_side, ref) <= 1.0e-12


@pytest.mark.parametrize("n_cols", [8192, 9001])
def test_open_polyline_matrix_scatter_wide_columns(n_cols):
    """Column lists in shared memory (up to 8192 columns) and in global memory (above)."""
    n_t, n_s = 9, n_cols + 400
    c = _polyline_case(n_t, n_s, 3, 31)
    rng = np.random.default_rng(n_cols)
    col = rng.integers(0, n_cols, size=n_s).astype(np.int64)
    sign = rng.choice([-1.0, 1.0], size=n_s)
    ref = ops.biot_savart_open_polyline_matrix(
        c["targets"], c["normals"], c["vertices"], ray_dir=c["ray_dir"], scale=sign,
        rc2=c["rc2"], col_index=col, n_cols=n_cols)
    got = ops.biot_savart_open_polyline_matrix(
        _gpu(c["targets"]), _gpu(c["normals"]), _gpu(c["vertices"]), ray_dir=_gpu(c["ray_dir"]),
        scale=_gpu(sign), rc2=_gpu(c["rc2"]), col_index=_gpu(col), n_cols=n_cols)
    assert _rel(got, ref) <= 1.0e-12


def _vjp_case(nt: int, ns: int, seed: int):
    rng = np.random.default_rng(seed)
    n_cols = max(4, ns // 4)

    def u(*shape):
        return rng.uniform(-2.0, 2.0, size=shape)

    c = {
        "targets": u(nt, 3), "target_vec": rng.normal(size=(nt, 3)),
        "seg_a": u(ns, 3), "seg_b": u(ns, 3), "node_a": u(ns, 3), "node_b": u(ns, 3),
        "end_a": u(ns, 3), "end_b": u(ns, 3), "chain_end_a": u(ns, 3), "chain_end_b": u(ns, 3),
    }
    rd = rng.normal(size=(ns, 3))
    c["ray_dir"] = rd / np.linalg.norm(rd, axis=1, keepdims=True)
    c["src_rc2"] = rng.uniform(5.0e-3, 5.0e-2, size=ns)
    c["target_rc2"] = rng.uniform(5.0e-3, 5.0e-2, size=nt)
    c["weight"] = rng.normal(size=ns)
    js, it = np.arange(ns), np.arange(nt)
    c["src_group"] = (js % 2).astype(np.int64)
    c["target_group"] = (it % 2).astype(np.int64)
    c["target_id"] = (it % 5).astype(np.int64)
    c["src_id"] = (js % 5).astype(np.int64)
    c["target_edge"] = (it % 11).astype(np.int64)
    c["edge_a"] = ((js * 2) % 11).astype(np.int64)
    c["edge_b"] = ((js * 2 + 1) % 11).astype(np.int64)
    c["edge_ka"] = ((js * 3) % 11).astype(np.int64)
    c["edge_kb"] = ((js * 3 + 2) % 11).astype(np.int64)
    c["col_index"] = (js % n_cols).astype(np.int64)
    c["node_flags"] = (js % 3 != 0).astype(np.int8)
    nxt = np.zeros(ns, dtype=np.int8)
    if ns > 2:
        nxt[1:-1:3] = 1
        nxt[2:-1:7] = 1  # some chains of length three
    c["chain_next"] = nxt
    c["adj_matrix"] = rng.normal(size=(nt, n_cols))
    straight = c["node_flags"] == 0
    c["node_a"][straight] = c["end_a"][straight]
    c["node_b"][straight] = c["end_b"][straight]
    return {k: np.ascontiguousarray(v) for k, v in c.items()}


def _vjp_call(c, chained, adj, to=None):
    f = (lambda x: x) if to is None else to
    extra = {}
    if chained:
        extra = {k: f(c[k]) for k in ("node_a", "node_b", "node_flags", "edge_ka", "edge_kb",
                                      "chain_end_a", "chain_end_b", "chain_next")}
    if adj:
        extra.update(col_index=f(c["col_index"]), adj_matrix=f(c["adj_matrix"]))
    return ops.biot_savart_open_polyline_vjp(
        f(c["targets"]), f(c["target_vec"]), f(c["seg_a"]), f(c["seg_b"]), f(c["end_a"]), f(c["end_b"]),
        f(c["ray_dir"]), f(c["src_rc2"]),
        target_rc2=f(c["target_rc2"]), src_group=f(c["src_group"]), target_group=f(c["target_group"]),
        target_id=f(c["target_id"]), src_id=f(c["src_id"]), target_edge=f(c["target_edge"]),
        edge_a=f(c["edge_a"]), edge_b=f(c["edge_b"]), weight=f(c["weight"]),
        use_cross_group=True, **extra)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("chained", [False, True])
@pytest.mark.parametrize("adj", [False, True])
@pytest.mark.parametrize("nt,ns", [(1, 1), (7, 300), (300, 7), (130, 129)])
def test_open_polyline_vjp_cuda_parity(dtype, chained, adj, nt, ns):
    c = _vjp_case(nt, ns, 5 + nt + ns)
    tdt = torch.float64 if dtype == "float64" else torch.float32
    float_keys = {"targets", "target_vec", "seg_a", "seg_b", "node_a", "node_b", "end_a", "end_b",
                  "chain_end_a", "chain_end_b", "ray_dir", "src_rc2", "target_rc2", "weight", "adj_matrix"}

    def to(x):
        for k, v in c.items():
            if v is x:
                return _gpu(x, tdt) if k in float_keys else _gpu(x)
        return x

    ref = _vjp_call(c, chained, adj)
    got = _vjp_call(c, chained, adj, to)
    again = _vjp_call(c, chained, adj, to)
    assert len(got) == len(ref)
    tol = 1.0e-11 if dtype == "float64" else 1.0e-5
    for g, r, g2 in zip(got, ref, again, strict=True):
        assert _rel(g, r) <= tol
        assert torch.equal(g, g2)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("nt,ns", [(1, 1), (9, 400), (400, 9), (257, 255)])
def test_2d_proj_vjp_cuda_parity(dtype, nt, ns):
    rng = np.random.default_rng(nt * 7 + ns)
    targets = rng.uniform(-2.0, 2.0, size=(nt, 3))
    normals = rng.normal(size=(nt, 3))
    sources = rng.uniform(-2.0, 2.0, size=(ns, 3))
    strength = rng.normal(size=ns)
    axis = np.array([0.0, 1.0, 0.0])
    adj = rng.normal(size=nt)
    rc2 = rng.uniform(5.0e-3, 5.0e-2, size=ns)
    trc2 = rng.uniform(5.0e-3, 5.0e-2, size=nt)
    sg = (np.arange(ns) % 2).astype(np.int64)
    tg = (np.arange(nt) % 2).astype(np.int64)
    ref = ops.biot_savart_2d_proj_vjp(targets, normals, sources, strength, axis, adj, rc2=rc2,
                                      src_group=sg, target_group=tg, target_rc2=trc2, use_cross_group=True)
    tdt = torch.float64 if dtype == "float64" else torch.float32
    args = [_gpu(x, tdt) for x in (targets, normals, sources, strength)]
    got = ops.biot_savart_2d_proj_vjp(*args, _gpu(axis, tdt), _gpu(adj, tdt), rc2=_gpu(rc2, tdt),
                                      src_group=_gpu(sg), target_group=_gpu(tg), target_rc2=_gpu(trc2, tdt),
                                      use_cross_group=True)
    tol = 1.0e-11 if dtype == "float64" else 1.0e-5
    for g, r in zip(got, ref, strict=True):
        assert _rel(g, r) <= tol


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_panel2d_velocity_linear_float32_far_field_accuracy(backend):
    """Float32 linear-vortex velocity of short panels seen from far targets.

    The closed form loses about log10(r / len) digits in float32; the far-field
    quadrature keeps the float32 result within 1e-6 of the float64 result.
    """
    rng = np.random.default_rng(11)
    n = 1500
    th = np.linspace(0.0, 2.0 * np.pi, n + 1)
    nodes = np.stack([1.5 * np.cos(th), 0.4 * np.sin(th) + 0.6], axis=1)
    s, e = np.ascontiguousarray(nodes[:-1]), np.ascontiguousarray(nodes[1:])
    targets = rng.uniform(-2.0, 2.0, size=(300, 2))
    s32, e32, t32 = (x.astype(np.float32) for x in (s, e, targets))
    ref = ops.laplace_2d_segment_velocity_linear(t32.astype(np.float64), s32.astype(np.float64), e32.astype(np.float64))
    if backend == "cuda":
        got = ops.laplace_2d_segment_velocity_linear(_gpu(t32), _gpu(s32), _gpu(e32))
    else:
        got = ops.laplace_2d_segment_velocity_linear(t32, s32, e32)
    for g, r in zip(got, ref, strict=True):
        assert _rel(g, r) <= 1.0e-6


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("nt,ns", [(1, 1), (5, 600), (200, 50), (3000, 40)])
def test_line_singularity_split_parity(dtype, nt, ns):
    rng = np.random.default_rng(nt + ns)
    t = rng.uniform(-2.0, 2.0, size=(nt, 3))
    src = rng.uniform(-0.5, 0.5, size=(ns, 3))
    mono = rng.normal(size=ns)
    dip = rng.normal(size=(ns, 3))
    ref = ops.laplace_line_singularity_eval(t, src, mono, dip)
    tdt = torch.float64 if dtype == "float64" else torch.float32
    got = ops.laplace_line_singularity_eval(_gpu(t, tdt), _gpu(src, tdt), _gpu(mono, tdt), _gpu(dip, tdt))
    again = ops.laplace_line_singularity_eval(_gpu(t, tdt), _gpu(src, tdt), _gpu(mono, tdt), _gpu(dip, tdt))
    assert _rel(got, ref) <= TOL[dtype]
    assert torch.equal(got, again)


@pytest.mark.parametrize("m,n_cols", [(1, 1), (33, 3), (200, 8)])
@pytest.mark.parametrize("ff_order", ["quadrupole", "monopole"])
def test_laplace_double_pair_matvec_and_selective_matrices_cuda(m, n_cols, ff_order):
    corners, targets = _polygons(m, 51 + m)
    corners_b = corners.copy()
    corners_b[:, :, 0] += 2.2
    corners_b[:, :, 1] *= -1.0
    rng = np.random.default_rng(100 + m + n_cols)
    density = rng.standard_normal((m, n_cols)) if n_cols > 1 else rng.standard_normal((m,))

    ga = ops.precompute_polygons_3d(corners)
    gb = ops.precompute_polygons_3d(corners_b)
    gag = ops.precompute_polygons_3d(_gpu(corners))
    gbg = ops.precompute_polygons_3d(_gpu(corners_b))
    tg, dg = _gpu(targets), _gpu(density)

    ref_d = ops.laplace_polygon_double_matvec(
        targets, ga, density, far_field_ratio=4.0, far_field_order=ff_order
    )
    got_d = ops.laplace_polygon_double_matvec(
        tg, gag, dg, far_field_ratio=4.0, far_field_order=ff_order
    )
    again_d = ops.laplace_polygon_double_matvec(
        tg, gag, dg, far_field_ratio=4.0, far_field_order=ff_order
    )
    assert _rel(got_d, ref_d) <= 1.0e-12
    assert torch.equal(got_d, again_d)

    for geom_b, geom_bg in ((None, None), (gb, gbg)):
        for scale in (1.25, -0.75):
            ref_p = ops.laplace_polygon_pair_matvec(
                targets, ga, geom_b, scale, density,
                far_field_ratio=4.0, far_field_order=ff_order,
            )
            got_p = ops.laplace_polygon_pair_matvec(
                tg, gag, geom_bg, scale, dg,
                far_field_ratio=4.0, far_field_order=ff_order,
            )
            assert _rel(got_p, ref_p) <= 1.0e-12

    ref_c, ref_b = ops.laplace_polygon_matrices(
        targets, ga, far_field_ratio=4.0, far_field_mode=ff_order
    )
    c_none, b_only = ops.laplace_polygon_matrices(
        tg, gag, far_field_ratio=4.0, far_field_mode=ff_order, want_double=False
    )
    c_only, b_none = ops.laplace_polygon_matrices(
        tg, gag, far_field_ratio=4.0, far_field_mode=ff_order, want_single=False
    )
    assert c_none is None
    assert b_none is None
    assert _rel(b_only, ref_b) <= 1.0e-12
    assert _rel(c_only, ref_c) <= 1.0e-12


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("ray_per_source", [False, True])
def test_biot_savart_batch_operators_cuda_parity(dtype, ray_per_source):
    k_batch, n_t, n_s, n_cols = 4, 33, 29, 9
    c = _polyline_case(n_t, n_s, 4, 900 + int(ray_per_source))
    rng = np.random.default_rng(910 + int(ray_per_source))
    np_dt = np.float64 if dtype == "float64" else np.float32
    tdt = torch.float64 if dtype == "float64" else torch.float32
    targets = c["targets"].astype(np_dt)
    normals = c["normals"].astype(np_dt)
    verts = c["vertices"].astype(np_dt)
    rc2 = c["rc2"].astype(np_dt)
    strength = rng.uniform(-2.0, 2.0, size=(k_batch, n_s)).astype(np_dt)
    col_idx = (np.arange(n_s) % n_cols).astype(np.int32)
    if ray_per_source:
        ray_dir = rng.normal(size=(k_batch, n_s, 3)).astype(np_dt)
        ray_dir /= np.linalg.norm(ray_dir, axis=2, keepdims=True)
    else:
        ray_dir = rng.normal(size=(k_batch, 3)).astype(np_dt)
        ray_dir /= np.linalg.norm(ray_dir, axis=1, keepdims=True)

    ref_e = ops.biot_savart_open_polyline_eval_batch(targets, verts, ray_dir, strength, rc2=rc2)
    got_e = ops.biot_savart_open_polyline_eval_batch(
        _gpu(targets, tdt), _gpu(verts, tdt), _gpu(ray_dir, tdt), _gpu(strength, tdt), rc2=_gpu(rc2, tdt)
    )
    assert _rel(got_e, ref_e) <= TOL[dtype]

    ref_m = ops.biot_savart_open_polyline_matrix_batch(
        targets, normals, verts, ray_dir, rc2=rc2, col_index=col_idx, n_cols=n_cols
    )
    got_m = ops.biot_savart_open_polyline_matrix_batch(
        _gpu(targets, tdt), _gpu(normals, tdt), _gpu(verts, tdt), _gpu(ray_dir, tdt),
        rc2=_gpu(rc2, tdt), col_index=_gpu(col_idx), n_cols=n_cols,
    )
    assert _rel(got_m, ref_m) <= TOL[dtype]

    ref_t = ops.biot_savart_open_polyline_tensor_batch(targets, verts, ray_dir, rc2=rc2)
    got_t = ops.biot_savart_open_polyline_tensor_batch(
        _gpu(targets, tdt), _gpu(verts, tdt), _gpu(ray_dir, tdt), rc2=_gpu(rc2, tdt)
    )
    assert _rel(got_t, ref_t) <= TOL[dtype]

    sources = verts[:, 0, :].copy()
    axes = rng.normal(size=(k_batch, 3)).astype(np_dt)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    ref_2d = ops.biot_savart_2d_proj_batch(targets, normals, sources, strength, axes, rc2=rc2)
    got_2d = ops.biot_savart_2d_proj_batch(
        _gpu(targets, tdt), _gpu(normals, tdt), _gpu(sources, tdt),
        _gpu(strength, tdt), _gpu(axes, tdt), rc2=_gpu(rc2, tdt),
    )
    assert _rel(got_2d, ref_2d) <= TOL[dtype]


@pytest.mark.parametrize(
    "n_s, n_cols", [(1, 1), (31, 1), (33, 2), (700, 5), (700, 1024), (2100, 1500), (900, 9001)]
)
@pytest.mark.parametrize("order", ["random", "sorted", "reversed"])
def test_scatter_adds_the_sources_of_a_column_in_ascending_order(n_s, n_cols, order):
    """The scattered matrix is, bit by bit, the ascending sum of the entries of each source."""
    n_t = 7
    c = _polyline_case(n_t, n_s, 3, 500 + n_s)
    rng = np.random.default_rng(n_s + n_cols)
    # Some indices are not valid. These sources have no column.
    col = rng.integers(-1, n_cols + 1, size=n_s).astype(np.int32)
    if order != "random":
        col = np.sort(col)[:: 1 if order == "sorted" else -1].copy()
    args = (_gpu(c["targets"]), _gpu(c["normals"]), _gpu(c["vertices"]))
    kw = {"ray_dir": _gpu(c["ray_dir"]), "scale": _gpu(c["strength"]), "rc2": _gpu(c["rc2"])}
    each = ops.biot_savart_open_polyline_matrix(*args, **kw).cpu().numpy()
    got = ops.biot_savart_open_polyline_matrix(*args, col_index=_gpu(col), n_cols=n_cols, **kw)
    ref = np.zeros((n_t, n_cols))
    for j in range(n_s):
        if 0 <= col[j] < n_cols:
            ref[:, col[j]] += each[:, j]
    assert np.array_equal(got.cpu().numpy(), ref)


def test_mixed_f64_f32_and_closed_loop_normal_eval_and_tensor_scatter_cuda():
    n_t, n_s, n_cols = 41, 35, 11
    c = _polyline_case(n_t, n_s, 4, 404)
    tg, ng, vg = _gpu(c["targets"]), _gpu(c["normals"]), _gpu(c["vertices"])
    rg, sg, rcg = _gpu(c["ray_dir"]), _gpu(c["strength"]), _gpu(c["rc2"])
    col_i32 = (np.arange(n_s) % n_cols).astype(np.int32)

    ref_e = ops.biot_savart_open_polyline_eval(
        c["targets"], c["vertices"], ray_dir=c["ray_dir"], strength=c["strength"],
        rc2=c["rc2"], out_dtype="float32",
    )
    got_e = ops.biot_savart_open_polyline_eval(
        tg, vg, ray_dir=rg, strength=sg, rc2=rcg, out_dtype="float32",
    )
    assert got_e.dtype == torch.float32
    assert _rel(got_e, ref_e) <= 1.0e-5

    ref_m = ops.biot_savart_open_polyline_matrix(
        c["targets"], c["normals"], c["vertices"], ray_dir=c["ray_dir"], scale=c["strength"],
        rc2=c["rc2"], out_dtype="float32",
    )
    got_m = ops.biot_savart_open_polyline_matrix(
        tg, ng, vg, ray_dir=rg, scale=sg, rc2=rcg, out_dtype="float32",
    )
    assert _rel(got_m, ref_m) <= 1.0e-5

    ref_ts = ops.biot_savart_open_polyline_tensor(
        c["targets"], c["vertices"], ray_dir=c["ray_dir"], scale=c["strength"],
        rc2=c["rc2"], col_index=col_i32, n_cols=n_cols,
    )
    got_ts = ops.biot_savart_open_polyline_tensor(
        tg, vg, ray_dir=rg, scale=sg, rc2=rcg, col_index=_gpu(col_i32), n_cols=n_cols,
    )
    assert _rel(got_ts, ref_ts) <= 1.0e-12

    ref_2d = ops.biot_savart_2d_proj(
        c["targets"], c["normals"], c["vertices"][:, 0, :].copy(), c["strength"],
        (1.0, 0.0, 0.0), c["rc2"], out_dtype="float32",
    )
    got_2d = ops.biot_savart_2d_proj(
        tg, ng, _gpu(c["vertices"][:, 0, :].copy()), sg,
        (1.0, 0.0, 0.0), rcg, out_dtype="float32",
    )
    assert _rel(got_2d, ref_2d) <= 1.0e-5

    targets, normals, corners, weight, rc2 = _loop_case(n_t, n_s, 405)
    ref_n = ops.biot_savart_closed_loop_normal_eval(targets, normals, corners, weight=weight, rc2=rc2)
    got_n = ops.biot_savart_closed_loop_normal_eval(
        _gpu(targets), _gpu(normals), _gpu(corners), weight=_gpu(weight), rc2=_gpu(rc2)
    )
    assert _rel(got_n, ref_n) <= 1.0e-12
