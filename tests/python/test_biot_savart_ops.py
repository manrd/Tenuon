# Author: Manuel Alejandro Rodriguez Diaz, PhD
import numpy as np
import pytest

import tenuon
from tenuon import ops


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("reg", ["finite_scully", "algebraic", "cutoff"])
def test_segment_eval_and_matrix_consistency(dtype, reg):
    rng = np.random.default_rng(123)
    nt, ns = 48, 64
    targets = rng.uniform(-2.0, 2.0, size=(nt, 3)).astype(dtype)
    normals = rng.normal(size=(nt, 3)).astype(dtype)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    seg_a = rng.uniform(-2.0, 2.0, size=(ns, 3)).astype(dtype)
    seg_b = seg_a + rng.uniform(0.2, 0.8, size=(ns, 3)).astype(dtype)
    strength = rng.uniform(-3.0, 3.0, size=(ns,)).astype(dtype)
    rc = rng.uniform(0.05, 0.15, size=(ns,)).astype(dtype)

    vel = ops.biot_savart_segment_eval(targets, seg_a, seg_b, strength, rc, regularization=reg)
    assert vel.shape == (nt, 3)
    assert vel.dtype == dtype

    mat_r = ops.biot_savart_segment_matrix(
        targets, normals, seg_a, seg_b, rc, regularization=reg, layout="row_major"
    )
    mat_c = ops.biot_savart_segment_matrix(
        targets, normals, seg_a, seg_b, rc, regularization=reg, layout="col_major"
    )
    assert mat_r.flags["C_CONTIGUOUS"]
    assert mat_c.flags["F_CONTIGUOUS"]
    assert np.array_equal(mat_r, mat_c)

    vn_from_eval = np.sum(vel * normals, axis=1)
    vn_from_mat = mat_r @ strength
    rtol = 1e-5 if dtype == np.float32 else 1e-12
    assert np.allclose(vn_from_eval, vn_from_mat, rtol=rtol, atol=rtol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("reg", ["finite_scully", "algebraic", "cutoff"])
def test_ray_eval_and_matrix_consistency(dtype, reg):
    rng = np.random.default_rng(456)
    nt, ns = 40, 50
    targets = rng.uniform(-2.0, 2.0, size=(nt, 3)).astype(dtype)
    normals = rng.normal(size=(nt, 3)).astype(dtype)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    origin = rng.uniform(-2.0, 2.0, size=(ns, 3)).astype(dtype)
    direction = rng.normal(size=(ns, 3)).astype(dtype)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    strength = rng.uniform(-2.0, 2.0, size=(ns,)).astype(dtype)
    rc = 0.08

    vel = ops.biot_savart_ray_eval(targets, origin, direction, strength, rc, regularization=reg)
    mat = ops.biot_savart_ray_matrix(targets, normals, origin, direction, rc, regularization=reg)
    vn_from_eval = np.sum(vel * normals, axis=1)
    vn_from_mat = mat @ strength
    rtol = 1e-5 if dtype == np.float32 else 1e-12
    assert np.allclose(vn_from_eval, vn_from_mat, rtol=rtol, atol=rtol)


def test_long_segment_matches_semi_infinite_ray():
    targets = np.array([[1.2, 0.4, -0.3], [-0.8, 0.5, 0.2], [0.0, 0.25, 0.0]], dtype=np.float64)
    a = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    d = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    b = a + 1.0e5 * d
    strength = np.array([2.5], dtype=np.float64)
    rc = np.array([0.15], dtype=np.float64)

    u_seg = ops.biot_savart_segment_eval(targets, a, b, strength, rc, regularization="finite_scully")
    u_ray = ops.biot_savart_ray_eval(targets, a, d, strength, rc, regularization="finite_scully")
    assert np.allclose(u_seg, u_ray, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_vec_ops_and_zero_realloc_pointer_stability(dtype):
    n = 256
    x = np.linspace(-1.0, 2.0, n, dtype=dtype)
    y = np.linspace(3.0, -2.0, n, dtype=dtype)
    z = np.linspace(0.5, 1.5, n, dtype=dtype)
    y_ref = 2.5 * x - 1.25 * y
    w_ref = 1.1 * x - 0.7 * y_ref + 0.3 * z + 2.0

    ops.axpby(2.5, x, -1.25, y)
    w = ops.axpbypcz(1.1, x, -0.7, y, 0.3, z, 2.0)
    rtol = 1e-5 if dtype == np.float32 else 1e-13
    assert np.allclose(y, y_ref, rtol=rtol, atol=rtol)
    assert np.allclose(w, w_ref, rtol=rtol, atol=rtol)

    # Zero-reallocation resize + fused_update_vec3 on DeviceBuffer.
    dtype_name = "float64" if dtype == np.float64 else "float32"
    pos = tenuon.DeviceBuffer((100, 3), dtype=dtype_name, capacity=1024 * 3, backend="cpu")
    v1 = tenuon.DeviceBuffer((100, 3), dtype=dtype_name, capacity=1024 * 3, backend="cpu")
    v2 = tenuon.DeviceBuffer((100, 3), dtype=dtype_name, capacity=1024 * 3, backend="cpu")
    base_ptr = pos.data_ptr()
    v1.copy_from(np.ones((100, 3), dtype=dtype))
    v2.copy_from(np.full((100, 3), 2.0, dtype=dtype))
    for step in range(1, 101):
        m = (step * 3) % 80 + 10
        pos.resize((m, 3))
        v1.resize((m, 3))
        v2.resize((m, 3))
        assert pos.data_ptr() == base_ptr
        ops.fused_update_vec3(pos, 0.5, v1, -0.25, v2, (0.1, 0.2, 0.3))
    arr = np.from_dlpack(pos)
    assert np.allclose(arr[0], [10.0, 20.0, 30.0], rtol=1e-4, atol=1e-4)


def test_biot_savart_non_contiguous_rejected():
    base = np.zeros((20, 3), dtype=np.float64)
    s = np.ones(10, dtype=np.float64)
    with pytest.raises(ValueError, match="C-contiguous"):
        ops.biot_savart_segment_eval(base[::2], base[:10], base[10:], s, 0.1)


def test_accumulate_mode_and_aliased_axpby():
    rng = np.random.default_rng(77)
    targets = rng.uniform(-2.0, 2.0, size=(16, 3)).astype(np.float32)
    seg_a = rng.uniform(-2.0, 2.0, size=(64, 3)).astype(np.float32)
    seg_b = seg_a + rng.uniform(0.1, 0.5, size=(64, 3)).astype(np.float32)
    strength = rng.uniform(-2.0, 2.0, size=(64,)).astype(np.float32)

    u_comp = ops.biot_savart_segment_eval(targets, seg_a, seg_b, strength, 0.05, accumulate="auto")
    u_fp64 = ops.biot_savart_segment_eval(targets, seg_a, seg_b, strength, 0.05, accumulate="float64")
    assert np.allclose(u_comp, u_fp64, rtol=1e-5, atol=1e-6)

    y = np.linspace(1.0, 10.0, 32, dtype=np.float64)
    y_ref = 3.5 * y
    ops.axpby(2.0, y, 1.5, y)
    assert np.allclose(y, y_ref, rtol=1e-14)


def test_biot_savart_parity_with_ventorum():
    vortex = pytest.importorskip("ventorum.aero.vortex")

    rng = np.random.default_rng(2026)
    nt, ns = 40, 35
    targets = rng.uniform(-3.0, 3.0, size=(nt, 3))
    seg_a = rng.uniform(-3.0, 3.0, size=(ns, 3))
    seg_b = seg_a + rng.uniform(-1.0, 1.0, size=(ns, 3))
    direction = rng.normal(size=(ns, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    strength = rng.uniform(-4.0, 4.0, size=(ns,))
    rc = rng.uniform(0.02, 0.2, size=(ns,))

    # Finite segment exact round-off parity
    ref_seg_tensor = vortex.segment_velocity(targets, seg_a, seg_b, rc)
    ref_seg_vel = np.einsum("ijk,j->ik", ref_seg_tensor, strength)
    tenuon_seg_vel = ops.biot_savart_segment_eval(
        targets, seg_a, seg_b, strength, rc, regularization="finite_scully"
    )
    assert np.allclose(tenuon_seg_vel, ref_seg_vel, rtol=1e-13, atol=1e-14)

    # Semi-infinite ray exact round-off parity
    ref_ray_tensor = vortex.ray_velocity(targets, seg_a, direction, rc)
    ref_ray_vel = np.einsum("ijk,j->ik", ref_ray_tensor, strength)
    tenuon_ray_vel = ops.biot_savart_ray_eval(
        targets, seg_a, direction, strength, rc, regularization="finite_scully"
    )
    assert np.allclose(tenuon_ray_vel, ref_ray_vel, rtol=1e-13, atol=1e-14)


def test_readonly_inputs_and_num_threads():
    rng = np.random.default_rng(42)
    targets = rng.normal(size=(16, 3))
    normals = rng.normal(size=(16, 3))
    seg_a = rng.normal(size=(24, 3))
    seg_b = seg_a + rng.normal(size=(24, 3))
    strength = rng.normal(size=24)
    reg = rng.uniform(0.01, 0.1, size=24)

    for arr in (targets, normals, seg_a, seg_b, strength, reg):
        arr.setflags(write=False)

    v_def = ops.biot_savart_segment_eval(targets, seg_a, seg_b, strength, reg)
    v_t1 = ops.biot_savart_segment_eval(targets, seg_a, seg_b, strength, reg, num_threads=1)
    v_t2 = ops.biot_savart_segment_eval(targets, seg_a, seg_b, strength, reg, num_threads=2)
    assert np.allclose(v_t1, v_def, rtol=1e-14, atol=1e-15)
    assert np.allclose(v_t2, v_def, rtol=1e-14, atol=1e-15)

    m_def = ops.biot_savart_segment_matrix(targets, normals, seg_a, seg_b, reg)
    m_t1 = ops.biot_savart_segment_matrix(targets, normals, seg_a, seg_b, reg, num_threads=1)
    assert np.array_equal(m_t1, m_def)

    with pytest.raises(ValueError, match="num_threads"):
        ops.biot_savart_segment_eval(targets, seg_a, seg_b, strength, reg, num_threads=-1)


def test_2d_proj_and_open_polyline_standalone():
    rng = np.random.default_rng(314)
    nt, ns, nv, ncols = 37, 29, 6, 11
    targets = rng.uniform(-2.0, 2.0, size=(nt, 3))
    normals = rng.normal(size=(nt, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    sources = rng.uniform(-2.0, 2.0, size=(ns, 3))
    strength = rng.uniform(-3.0, 3.0, size=ns)
    rc2 = rng.uniform(0.002, 0.04, size=ns)
    target_rc2 = rng.uniform(0.002, 0.04, size=nt)
    src_group = np.arange(ns, dtype=np.int32) % 3
    target_group = np.arange(nt, dtype=np.int32) % 3
    col_index = np.arange(ns, dtype=np.int32) % ncols
    axis = (1.0, 0.0, 0.0)

    verts = np.empty((ns, nv, 3), dtype=np.float64)
    for j in range(ns):
        cur = rng.uniform(-2.0, 2.0, size=3)
        for m in range(nv):
            if m > 0 and not (m == 1 and j % 2 == 0):
                cur = cur + np.array([0.25, 0.1, -0.05]) + rng.uniform(-0.1, 0.1, size=3)
            verts[j, m] = cur
    ray_dir = rng.normal(size=(ns, 3))
    ray_dir /= np.linalg.norm(ray_dir, axis=1, keepdims=True)
    for arr in (targets, normals, sources, strength, rc2, target_rc2, src_group, target_group, col_index, verts, ray_dir):
        arr.setflags(write=False)

    # Standalone 2D projected check.
    got_2d = ops.biot_savart_2d_proj(
        targets, normals, sources, strength, axis, rc2,
        src_group=src_group, target_group=target_group, target_rc2=target_rc2,
        use_cross_group=True, num_threads=1,
    )
    r = targets[:, None, :] - sources[None, :, :]
    v = np.cross(np.asarray(axis)[None, None, :], r)
    c2 = rc2[None, :] + np.where(target_group[:, None] != src_group[None, :], target_rc2[:, None], 0.0)
    ref_2d = np.sum(
        np.sum(v * normals[:, None, :], axis=2) * (strength[None, :] / (2.0 * np.pi))
        / (np.sum(r * r, axis=2) + c2),
        axis=1,
    )
    assert np.allclose(got_2d, ref_2d, rtol=1e-13, atol=1e-14)

    # Standalone open polyline eval vs matrix(scatter) vs tensor across parts.
    for inc_seg, inc_ray in ((True, True), (True, False), (False, True)):
        vel = ops.biot_savart_open_polyline_eval(
            targets, verts, ray_dir=ray_dir, strength=strength, rc2=rc2,
            src_group=src_group, target_group=target_group, target_rc2=target_rc2,
            use_cross_group=True, include_segments=inc_seg, include_rays=inc_ray,
        )
        tens = ops.biot_savart_open_polyline_tensor(
            targets, verts, ray_dir=ray_dir, scale=strength, rc2=rc2,
            src_group=src_group, target_group=target_group, target_rc2=target_rc2,
            use_cross_group=True, include_segments=inc_seg, include_rays=inc_ray,
        )
        mat = ops.biot_savart_open_polyline_matrix(
            targets, normals, verts, ray_dir=ray_dir, scale=strength, rc2=rc2,
            src_group=src_group, col_index=col_index, n_cols=ncols,
            target_group=target_group, target_rc2=target_rc2,
            use_cross_group=True, include_segments=inc_seg, include_rays=inc_ray,
        )
        assert np.allclose(vel, tens.sum(axis=1), rtol=1e-13, atol=1e-14)
        vn_ref = np.zeros((nt, ncols), dtype=np.float64)
        vn_src = np.sum(tens * normals[:, None, :], axis=2)
        for j in range(ns):
            vn_ref[:, col_index[j]] += vn_src[:, j]
        assert np.allclose(mat, vn_ref, rtol=1e-13, atol=1e-14)

    assert isinstance(tenuon.cpu_has_avx2(), bool)


def test_open_polyline_and_2d_proj_parity_with_ventorum():
    vortex = pytest.importorskip("ventorum.aero.vortex")

    rng = np.random.default_rng(2027)
    nt, ns, n_unk = 33, 24, 12
    targets = rng.uniform(-2.0, 2.0, size=(nt, 3))
    normals = rng.normal(size=(nt, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    a = rng.uniform(-1.5, 1.5, size=(ns, 3))
    b = a + np.array([0.0, 0.3, 0.0]) + rng.uniform(-0.05, 0.05, size=(ns, 3))
    a_kink = a + np.array([0.4, 0.0, 0.0])
    b_kink = b + np.array([0.4, 0.0, 0.0])
    a_te = a_kink + np.array([0.3, 0.0, 0.0])
    b_te = b_kink + np.array([0.3, 0.0, 0.0])
    d = np.broadcast_to(np.array([1.0, 0.0, 0.0]), (ns, 3)).copy()
    rc2 = rng.uniform(0.002, 0.03, size=ns)
    src_group = np.arange(ns, dtype=np.int32) % 2
    tg_group = np.arange(nt, dtype=np.int32) % 2
    tg_rc2 = rng.uniform(0.002, 0.03, size=nt)
    sign = rng.choice([-1.0, 1.0], size=ns)
    column = np.arange(ns, dtype=np.int64) % n_unk
    gamma = rng.uniform(-2.0, 2.0, size=ns)

    # 4-vertex and 6-vertex polylines matching Ventorum bent-horseshoe ordering.
    verts4 = np.stack([a_te, a, b, b_te], axis=1).copy()
    verts6 = np.stack([a_te, a_kink, a, b, b_kink, b_te], axis=1).copy()
    rc = np.sqrt(rc2)
    tg_rc = np.sqrt(tg_rc2)
    gamma_unk = rng.uniform(-2.0, 2.0, size=n_unk)
    gamma_src = sign * gamma_unk[column]

    hs4 = vortex.HorseshoeSet(
        a=a, b=b, a_te=a_te, b_te=b_te, wake_dir=d, rc=rc,
        sign=sign, column=column, group=src_group,
    )
    hs6 = vortex.HorseshoeSet(
        a=a, b=b, a_te=a_te, b_te=b_te, wake_dir=d, rc=rc,
        sign=sign, column=column, group=src_group, a_kink=a_kink, b_kink=b_kink,
    )
    tg = vortex.Targets(group=tg_group, rc=tg_rc)

    ref_vel = vortex.induced_velocity(targets, hs4, gamma_unk, targets=tg)
    got_vel = ops.biot_savart_open_polyline_eval(
        targets, verts4, ray_dir=d, strength=gamma_src, rc2=rc2,
        src_group=src_group, target_group=tg_group, target_rc2=tg_rc2,
        use_cross_group=True, include_segments=True, include_rays=True,
    )
    assert np.allclose(got_vel, ref_vel, rtol=1e-13, atol=1e-14)

    ref_inf = vortex.influence_matrix(targets, normals, hs4, n_unk, targets=tg)
    got_inf = ops.biot_savart_open_polyline_matrix(
        targets, normals, verts4, ray_dir=d, scale=sign, rc2=rc2,
        src_group=src_group, col_index=column, n_cols=n_unk,
        target_group=tg_group, target_rc2=tg_rc2, use_cross_group=True,
        include_segments=True, include_rays=True,
    )
    assert np.allclose(got_inf, ref_inf, rtol=1e-13, atol=1e-14)

    ref_ten = vortex.horseshoe_velocity_tensor(targets, hs4, targets=tg)
    got_ten = ops.biot_savart_open_polyline_tensor(
        targets, verts4, ray_dir=d, scale=sign, rc2=rc2,
        src_group=src_group, target_group=tg_group, target_rc2=tg_rc2,
        use_cross_group=True, include_segments=True, include_rays=True,
    )
    assert np.allclose(got_ten, ref_ten, rtol=1e-13, atol=1e-14)

    # Kinked 6-vertex parity.
    ref_kink = vortex.induced_velocity(targets, hs6, gamma_unk, targets=tg)
    got_kink = ops.biot_savart_open_polyline_eval(
        targets, verts6, ray_dir=d, strength=gamma_src, rc2=rc2,
        src_group=src_group, target_group=tg_group, target_rc2=tg_rc2,
        use_cross_group=True, include_segments=True, include_rays=True,
    )
    assert np.allclose(got_kink, ref_kink, rtol=1e-13, atol=1e-14)

    # Split parts (segments only and rays only) consistency.
    vel_seg = ops.biot_savart_open_polyline_eval(
        targets, verts4, ray_dir=d, strength=gamma_src, rc2=rc2,
        src_group=src_group, target_group=tg_group, target_rc2=tg_rc2,
        use_cross_group=True, include_segments=True, include_rays=False,
    )
    vel_ray = ops.biot_savart_open_polyline_eval(
        targets, verts4, ray_dir=d, strength=gamma_src, rc2=rc2,
        src_group=src_group, target_group=tg_group, target_rc2=tg_rc2,
        use_cross_group=True, include_segments=False, include_rays=True,
    )
    assert np.allclose(vel_seg + vel_ray, ref_vel, rtol=1e-13, atol=1e-14)

    # Trefftz 2D parity.
    ref_tr = vortex.trefftz_normalwash(
        targets, normals, a_te, gamma, d[0], rc, group=src_group, targets=tg
    )
    got_tr = ops.biot_savart_2d_proj(
        targets, normals, a_te, gamma, d[0], rc2,
        src_group=src_group, target_group=tg_group, target_rc2=tg_rc2, use_cross_group=True,
    )
    assert np.allclose(got_tr, ref_tr, rtol=1e-13, atol=1e-14)


def test_open_polyline_tuple_vertices_and_int64_indices():
    rng = np.random.default_rng(77)
    nt, ns = 35, 29
    targets = rng.uniform(-2.0, 2.0, size=(nt, 3))
    normals = rng.normal(size=(nt, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    v0 = rng.uniform(-2.0, 2.0, size=(ns, 3))
    v1 = rng.uniform(-2.0, 2.0, size=(ns, 3))
    v2 = rng.uniform(-2.0, 2.0, size=(ns, 3))
    v3 = rng.uniform(-2.0, 2.0, size=(ns, 3))
    packed = np.ascontiguousarray(np.stack([v0, v1, v2, v3], axis=1))
    ray_dir = np.tile(np.array([1.0, 0.0, 0.02], dtype=np.float64), (ns, 1))
    ray_dir /= np.linalg.norm(ray_dir, axis=1, keepdims=True)
    rc2 = rng.uniform(1e-4, 1e-2, size=ns)
    strength = rng.normal(size=ns)
    src_g64 = (np.arange(ns) % 3).astype(np.int64)
    tg_g64 = (np.arange(nt) % 3).astype(np.int64)
    col_i64 = (np.arange(ns) % 11).astype(np.int64)
    tg_rc2 = np.full(nt, 0.005, dtype=np.float64)

    for fn_name in ("eval", "matrix", "tensor"):
        if fn_name == "eval":
            ref = ops.biot_savart_open_polyline_eval(
                targets, packed, ray_dir=ray_dir, strength=strength, rc2=rc2,
                src_group=src_g64.astype(np.int32), target_group=tg_g64.astype(np.int32),
                target_rc2=tg_rc2, use_cross_group=True,
            )
            got = ops.biot_savart_open_polyline_eval(
                targets, (v0, v1, v2, v3), ray_dir=ray_dir, strength=strength, rc2=rc2,
                src_group=src_g64, target_group=tg_g64,
                target_rc2=tg_rc2, use_cross_group=True,
            )
        elif fn_name == "matrix":
            ref = ops.biot_savart_open_polyline_matrix(
                targets, normals, packed, ray_dir=ray_dir, scale=strength, rc2=rc2,
                src_group=src_g64.astype(np.int32), col_index=col_i64.astype(np.int32),
                n_cols=11, target_group=tg_g64.astype(np.int32),
                target_rc2=tg_rc2, use_cross_group=True,
            )
            got = ops.biot_savart_open_polyline_matrix(
                targets, normals, (v0, v1, v2, v3), ray_dir=ray_dir, scale=strength, rc2=rc2,
                src_group=src_g64, col_index=col_i64,
                n_cols=11, target_group=tg_g64,
                target_rc2=tg_rc2, use_cross_group=True,
            )
        else:
            ref = ops.biot_savart_open_polyline_tensor(
                targets, packed, ray_dir=ray_dir, scale=strength, rc2=rc2,
                src_group=src_g64.astype(np.int32), target_group=tg_g64.astype(np.int32),
                target_rc2=tg_rc2, use_cross_group=True,
            )
            got = ops.biot_savart_open_polyline_tensor(
                targets, (v0, v1, v2, v3), ray_dir=ray_dir, scale=strength, rc2=rc2,
                src_group=src_g64, target_group=tg_g64,
                target_rc2=tg_rc2, use_cross_group=True,
            )
        assert np.array_equal(got, ref), f"Mismatch in {fn_name} for tuple vertices + int64"


def test_closed_loop_and_polyline_diff_parity():
    rng = np.random.default_rng(404)
    nt, ns, k_max = 27, 21, 2
    targets = rng.uniform(-2.0, 2.0, size=(nt, 3))
    normals = rng.normal(size=(nt, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    corners = np.empty((ns, 4, 3), dtype=np.float64)
    for j in range(ns):
        c = rng.uniform(-1.5, 1.5, size=3)
        corners[j] = [c, c + [0.4, 0.03, 0.0], c + [0.35, 0.45, 0.04], c + [-0.02, 0.42, 0.03]]
    side_nodes = np.zeros((ns, 2, k_max, 3), dtype=np.float64)
    side_counts = np.zeros((ns, 2), dtype=np.int64)
    side_counts[1::3, 0] = 2
    side_counts[1::3, 1] = 1
    side_nodes[1::3, 0, 0] = corners[1::3, 1] + np.array([0.05, 0.15, 0.04])
    side_nodes[1::3, 0, 1] = corners[1::3, 1] + np.array([0.02, 0.30, -0.02])
    side_nodes[1::3, 1, 0] = corners[1::3, 3] + np.array([-0.04, -0.18, 0.03])
    weight = rng.normal(size=ns)
    rc2_1d = rng.uniform(1e-4, 1e-2, size=ns)
    rc2_2d = rng.uniform(1e-4, 1e-2, size=(nt, ns))

    for rc2 in (0.002, rc2_1d, rc2_2d):
        ev = ops.biot_savart_closed_loop_eval(
            targets, corners, side_nodes=side_nodes, side_counts=side_counts, weight=weight, rc2=rc2
        )
        mat = ops.biot_savart_closed_loop_matrix(
            targets, normals, corners, side_nodes=side_nodes, side_counts=side_counts, rc2=rc2
        )
        tens = ops.biot_savart_closed_loop_tensor(
            targets, corners, side_nodes=side_nodes, side_counts=side_counts, rc2=rc2
        )
        assert np.allclose(ev, np.einsum("ijk,j->ik", tens, weight), rtol=1e-12, atol=1e-13)
        assert np.allclose(mat, np.einsum("ijk,ik->ij", tens, normals), rtol=1e-12, atol=1e-13)

    # Check parity against Ventorum vortex_ring if installed.
    vr = pytest.importorskip("ventorum.aero.vortex_ring")
    rc = np.sqrt(rc2_1d)
    for use_bent in (False, True):
        sn = side_nodes if use_bent else None
        sc = side_counts if use_bent else None
        ref_t = vr.ring_velocity(targets, corners, rc, side_nodes=sn, side_counts=sc, backend="numpy")
        got_t = ops.biot_savart_closed_loop_tensor(targets, corners, side_nodes=sn, side_counts=sc, rc2=rc2_1d)
        assert np.allclose(got_t, ref_t, rtol=1e-12, atol=1e-13)
        ref_m = vr.ring_normal_influence(targets, normals, corners, rc, side_nodes=sn, side_counts=sc, backend="numpy")
        got_m = ops.biot_savart_closed_loop_matrix(
            targets, normals, corners, side_nodes=sn, side_counts=sc, rc2=rc2_1d
        )
        assert np.allclose(got_m, ref_m, rtol=1e-12, atol=1e-13)
        ref_e = vr._ring_velocity_sum(targets, corners, rc, weight, side_nodes=sn, side_counts=sc, backend="numpy")
        got_e = ops.biot_savart_closed_loop_eval(
            targets, corners, side_nodes=sn, side_counts=sc, weight=weight, rc2=rc2_1d
        )
        assert np.allclose(got_e, ref_e, rtol=1e-12, atol=1e-13)

    # Curved polyline diff parity against open_polyline and Ventorum _wake_paths._difference.
    wp = pytest.importorskip("ventorum.aero._wake_paths")
    paths = rng.uniform(-1.5, 1.5, size=(5, 4, 3))
    path_idx = np.array([0, 1, 2, 1, 3, 4, 0], dtype=np.int64)
    direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e_weight = rng.normal(size=path_idx.size)
    e_rc2 = rng.uniform(1e-4, 1e-2, size=path_idx.size)
    src_g = np.array([0, 0, 1, 1, 0, 1, 0], dtype=np.int64)
    tg_g = (np.arange(nt) % 2).astype(np.int64)
    tg_rc2 = rng.uniform(1e-4, 1e-2, size=nt)

    ref_pd_e = wp._difference(
        targets, tg_g, tg_rc2, paths, path_idx, src_g, e_rc2, direction, e_weight, False
    )[:, 0, :]
    got_pd_e = ops.biot_savart_polyline_diff_eval(
        targets, paths, path_idx, direction,
        weight=e_weight, rc2=e_rc2, src_group=src_g, target_group=tg_g,
        target_rc2=tg_rc2, use_cross_group=True,
    )
    assert np.allclose(got_pd_e, ref_pd_e, rtol=1e-12, atol=1e-13)

    ref_pd_t = wp._difference(
        targets, tg_g, tg_rc2, paths, path_idx, src_g, e_rc2, direction, np.ones(path_idx.size), True
    )
    got_pd_t = ops.biot_savart_polyline_diff_tensor(
        targets, paths, path_idx, direction,
        rc2=e_rc2, src_group=src_g, target_group=tg_g,
        target_rc2=tg_rc2, use_cross_group=True,
    )
    assert np.allclose(got_pd_t, ref_pd_t, rtol=1e-12, atol=1e-13)

    # Periodic rc2_cols check (C divides N_s).
    rc2_p = rng.uniform(1e-4, 1e-2, size=(nt, 7))
    rc2_p_full = np.tile(rc2_p, (1, 3))
    ev_p = ops.biot_savart_closed_loop_eval(targets, corners, weight=weight, rc2=rc2_p)
    ev_full = ops.biot_savart_closed_loop_eval(targets, corners, weight=weight, rc2=rc2_p_full)
    assert np.allclose(ev_p, ev_full, rtol=1e-13, atol=1e-14)


def test_biot_savart_vjp_fd_determinism_and_ventorum_parity():
    rng = np.random.default_rng(202612)
    nt, ns, nc = 73, 19, 7
    targets = rng.uniform(-2.0, 2.0, size=(nt, 3))
    tvec = rng.normal(size=(nt, 3))
    seg_a = rng.uniform(-2.0, 2.0, size=(ns, 3))
    seg_b = rng.uniform(-2.0, 2.0, size=(ns, 3))
    node_a = rng.uniform(-2.0, 2.0, size=(ns, 3))
    node_b = rng.uniform(-2.0, 2.0, size=(ns, 3))
    end_a = rng.uniform(-2.0, 2.0, size=(ns, 3))
    end_b = rng.uniform(-2.0, 2.0, size=(ns, 3))
    chain_end_a = rng.uniform(-2.0, 2.0, size=(ns, 3))
    chain_end_b = rng.uniform(-2.0, 2.0, size=(ns, 3))
    ray_dir = rng.normal(size=(ns, 3))
    ray_dir /= np.linalg.norm(ray_dir, axis=1, keepdims=True)
    src_rc2 = rng.uniform(5e-3, 5e-2, size=ns)
    target_rc2 = rng.uniform(5e-3, 5e-2, size=nt)
    weight = rng.normal(size=ns)
    src_group = (np.arange(ns) % 2).astype(np.int64)
    target_group = (np.arange(nt) % 2).astype(np.int64)
    target_id = (np.arange(nt) % 5).astype(np.int64)
    src_id = (np.arange(ns) % 5).astype(np.int64)
    target_edge = (np.arange(nt) % 11).astype(np.int64)
    edge_a = ((np.arange(ns) * 2) % 11).astype(np.int64)
    edge_b = ((np.arange(ns) * 2 + 1) % 11).astype(np.int64)
    edge_ka = ((np.arange(ns) * 3) % 11).astype(np.int64)
    edge_kb = ((np.arange(ns) * 3 + 2) % 11).astype(np.int64)
    col_index = (np.arange(ns) % nc).astype(np.int64)
    node_flags = (np.arange(ns) % 3 != 0).astype(np.int8)
    chain_next = np.zeros(ns, dtype=np.int8)
    chain_next[1:-1:4] = 1
    adj_mat = rng.normal(size=(nt, nc))

    # Bitwise invariance across CPU thread counts and central FD verification.
    h = 1e-6
    for mode in ("plain", "nodes", "chain"):
        extra = {}
        if mode in ("nodes", "chain"):
            extra.update(
                node_a=node_a,
                node_b=node_b,
                node_flags=node_flags,
                edge_ka=edge_ka,
                edge_kb=edge_kb,
            )
        if mode == "chain":
            extra.update(
                chain_end_a=chain_end_a,
                chain_end_b=chain_end_b,
                chain_next=chain_next,
            )

        g1 = ops.biot_savart_open_polyline_vjp(
            targets,
            tvec,
            seg_a,
            seg_b,
            end_a,
            end_b,
            ray_dir,
            src_rc2,
            target_rc2=target_rc2,
            src_group=src_group,
            target_group=target_group,
            target_id=target_id,
            src_id=src_id,
            target_edge=target_edge,
            edge_a=edge_a,
            edge_b=edge_b,
            weight=weight,
            col_index=col_index,
            adj_matrix=adj_mat,
            use_cross_group=True,
            num_threads=1,
            **extra,
        )
        for n_thr in (2, 4):
            gn = ops.biot_savart_open_polyline_vjp(
                targets,
                tvec,
                seg_a,
                seg_b,
                end_a,
                end_b,
                ray_dir,
                src_rc2,
                target_rc2=target_rc2,
                src_group=src_group,
                target_group=target_group,
                target_id=target_id,
                src_id=src_id,
                target_edge=target_edge,
                edge_a=edge_a,
                edge_b=edge_b,
                weight=weight,
                col_index=col_index,
                adj_matrix=adj_mat,
                use_cross_group=True,
                num_threads=n_thr,
                **extra,
            )
            for a_arr, b_arr in zip(g1, gn):
                assert np.array_equal(a_arr, b_arr), f"bitwise drift in mode={mode}"

        def _loss(
            _t=targets,
            _v=tvec,
            _tr=target_rc2,
            _sa=seg_a,
            _sb=seg_b,
            _ea=end_a,
            _eb=end_b,
            _rd=ray_dir,
            _sr=src_rc2,
            _w=weight,
            _ex=extra,
        ):
            mat = ops.biot_savart_open_polyline_masked_forward(
                _t,
                _sa,
                _sb,
                _ea,
                _eb,
                _rd,
                _sr,
                target_vec=_v,
                target_rc2=_tr,
                src_group=src_group,
                target_group=target_group,
                target_id=target_id,
                src_id=src_id,
                target_edge=target_edge,
                edge_a=edge_a,
                edge_b=edge_b,
                weight=_w,
                col_index=col_index,
                n_cols=nc,
                matrix_mode=True,
                use_cross_group=True,
                **_ex,
            )
            return float(np.sum(mat * adj_mat))

        for name, arr, grad, idx in (
            ("targets", targets, g1[0], (4, 1)),
            ("vec", tvec, g1[1], (4, 2)),
            ("target_rc2", target_rc2, g1[2], (4,)),
            ("seg_a", seg_a, g1[3], (1, 0)),
            ("seg_b", seg_b, g1[4], (1, 1)),
            ("end_a", end_a, g1[5], (1, 2)),
            ("end_b", end_b, g1[6], (1, 0)),
            ("ray_dir", ray_dir, g1[7], (1, 2)),
            ("src_rc2", src_rc2, g1[8], (1,)),
            ("weight", weight, g1[9], (1,)),
        ):
            orig = arr[idx]
            arr[idx] = orig + h
            lp = _loss()
            arr[idx] = orig - h
            lm = _loss()
            arr[idx] = orig
            fd = (lp - lm) / (2.0 * h)
            assert np.isclose(grad[idx], fd, rtol=1e-6, atol=1e-7), f"FD mismatch on {mode}/{name}"

        if mode == "chain":
            # Eval mode (adj_matrix=None) FD check on chain_end_a[1, 0].
            ge = ops.biot_savart_open_polyline_vjp(
                targets,
                tvec,
                seg_a,
                seg_b,
                end_a,
                end_b,
                ray_dir,
                src_rc2,
                target_rc2=target_rc2,
                src_group=src_group,
                target_group=target_group,
                target_id=target_id,
                src_id=src_id,
                target_edge=target_edge,
                edge_a=edge_a,
                edge_b=edge_b,
                weight=weight,
                use_cross_group=True,
                **extra,
            )

            def _loss_ev(_ex=extra):
                ev = ops.biot_savart_open_polyline_masked_forward(
                    targets,
                    seg_a,
                    seg_b,
                    end_a,
                    end_b,
                    ray_dir,
                    src_rc2,
                    target_rc2=target_rc2,
                    src_group=src_group,
                    target_group=target_group,
                    target_id=target_id,
                    src_id=src_id,
                    target_edge=target_edge,
                    edge_a=edge_a,
                    edge_b=edge_b,
                    weight=weight,
                    matrix_mode=False,
                    use_cross_group=True,
                    **_ex,
                )
                return float(np.sum(ev * tvec))

            orig = chain_end_a[1, 0]
            chain_end_a[1, 0] = orig + h
            lp = _loss_ev()
            chain_end_a[1, 0] = orig - h
            lm = _loss_ev()
            chain_end_a[1, 0] = orig
            fd = (lp - lm) / (2.0 * h)
            assert np.isclose(ge[12][1, 0], fd, rtol=1e-6, atol=1e-7)

    # 2D projected Biot-Savart VJP FD + bitwise thread-count invariance.
    p2d_src = rng.uniform(-2.0, 2.0, size=(ns, 3))
    p2d_str = rng.normal(size=ns)
    axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    adj_2d = rng.normal(size=nt)
    r2_1 = ops.biot_savart_2d_proj_vjp(
        targets,
        tvec,
        p2d_src,
        p2d_str,
        axis,
        adj_2d,
        rc2=src_rc2,
        src_group=src_group,
        target_group=target_group,
        target_rc2=target_rc2,
        use_cross_group=True,
        num_threads=1,
    )
    for n_thr in (2, 4):
        r2_n = ops.biot_savart_2d_proj_vjp(
            targets,
            tvec,
            p2d_src,
            p2d_str,
            axis,
            adj_2d,
            rc2=src_rc2,
            src_group=src_group,
            target_group=target_group,
            target_rc2=target_rc2,
            use_cross_group=True,
            num_threads=n_thr,
        )
        for a_arr, b_arr in zip(r2_1, r2_n):
            assert np.array_equal(a_arr, b_arr)

    def _loss_2d(_ax=axis):
        out = ops.biot_savart_2d_proj(
            targets,
            tvec,
            p2d_src,
            p2d_str,
            _ax,
            rc2=src_rc2,
            src_group=src_group,
            target_group=target_group,
            target_rc2=target_rc2,
            use_cross_group=True,
        )
        return float(np.sum(out * adj_2d))

    for arr, grad, idx in (
        (targets, r2_1[0], (3, 0)),
        (tvec, r2_1[1], (3, 2)),
        (target_rc2, r2_1[2], (3,)),
        (p2d_src, r2_1[3], (2, 2)),
        (p2d_str, r2_1[4], (2,)),
        (src_rc2, r2_1[5], (2,)),
    ):
        orig = arr[idx]
        arr[idx] = orig + h
        lp = _loss_2d()
        arr[idx] = orig - h
        lm = _loss_2d()
        arr[idx] = orig
        fd = (lp - lm) / (2.0 * h)
        assert np.isclose(grad[idx], fd, rtol=1e-6, atol=1e-7)

    # Ventorum vortex_vjp reference parity (when Ventorum is importable).
    vv = pytest.importorskip("ventorum.aero.vortex_vjp")
    node_a_v = node_a.copy()
    node_b_v = node_b.copy()
    straight_mask = node_flags == 0
    node_a_v[straight_mask] = end_a[straight_mask]
    node_b_v[straight_mask] = end_b[straight_mask]
    kink_vv = (node_a_v, node_b_v, edge_ka, edge_kb, node_flags, chain_end_a, chain_end_b, chain_next)
    m_ref = vv.horseshoe_forward(
        targets,
        tvec,
        seg_a,
        seg_b,
        end_a,
        end_b,
        ray_dir,
        src_rc2,
        target_rc2,
        src_group,
        target_group,
        target_id,
        src_id,
        target_edge,
        edge_a,
        edge_b,
        weight,
        col_index,
        nc,
        0,
        True,
        kink_vv,
    )
    m_got = ops.biot_savart_open_polyline_masked_forward(
        targets,
        seg_a,
        seg_b,
        end_a,
        end_b,
        ray_dir,
        src_rc2,
        target_vec=tvec,
        target_rc2=target_rc2,
        src_group=src_group,
        target_group=target_group,
        target_id=target_id,
        src_id=src_id,
        target_edge=target_edge,
        edge_a=edge_a,
        edge_b=edge_b,
        weight=weight,
        col_index=col_index,
        node_a=node_a_v,
        node_b=node_b_v,
        node_flags=node_flags,
        edge_ka=edge_ka,
        edge_kb=edge_kb,
        chain_end_a=chain_end_a,
        chain_end_b=chain_end_b,
        chain_next=chain_next,
        n_cols=nc,
        matrix_mode=True,
        use_cross_group=True,
    )
    assert np.allclose(m_got, m_ref, rtol=1e-12, atol=1e-13)

    g_ref = vv.horseshoe_vjp(
        targets,
        tvec,
        seg_a,
        seg_b,
        end_a,
        end_b,
        ray_dir,
        src_rc2,
        target_rc2,
        src_group,
        target_group,
        target_id,
        src_id,
        target_edge,
        edge_a,
        edge_b,
        weight,
        col_index,
        adj_mat,
        True,
        kink_vv,
    )
    g_got = ops.biot_savart_open_polyline_vjp(
        targets,
        tvec,
        seg_a,
        seg_b,
        end_a,
        end_b,
        ray_dir,
        src_rc2,
        target_rc2=target_rc2,
        src_group=src_group,
        target_group=target_group,
        target_id=target_id,
        src_id=src_id,
        target_edge=target_edge,
        edge_a=edge_a,
        edge_b=edge_b,
        weight=weight,
        col_index=col_index,
        adj_matrix=adj_mat,
        use_cross_group=True,
        node_a=node_a_v,
        node_b=node_b_v,
        node_flags=node_flags,
        edge_ka=edge_ka,
        edge_kb=edge_kb,
        chain_end_a=chain_end_a,
        chain_end_b=chain_end_b,
        chain_next=chain_next,
    )
    for idx_g, (got_a, ref_a) in enumerate(zip(g_got, g_ref)):
        assert np.allclose(got_a, ref_a, rtol=1e-12, atol=1e-13), f"vortex_vjp mismatch idx={idx_g}"

    t_ref = vv.trefftz_vjp(
        targets,
        tvec,
        p2d_src,
        p2d_str,
        axis,
        src_rc2,
        target_rc2,
        src_group,
        target_group,
        True,
        adj_2d,
    )
    for idx_t, (got_a, ref_a) in enumerate(zip(r2_1, t_ref)):
        assert np.allclose(got_a, ref_a, rtol=1e-12, atol=1e-13), f"trefftz_vjp mismatch idx={idx_t}"


def test_fp64_geom_fp32_out_close_proximity_accuracy():
    """FP64 coordinate subtraction with FP32 kernel body achieves <= 1e-6 error near offset 10.0."""
    rng = np.random.default_rng(2028)
    offset = np.array([10.0, 10.0, 10.0], dtype=np.float64)
    ns = 32
    nt = 24
    # Place polylines near offset 10.0 with a target passing 1e-3 from ray/segment.
    base_y = np.linspace(-1.0, 1.0, ns)
    verts = np.empty((ns, 4, 3), dtype=np.float64)
    verts[:, 0, :] = offset + np.column_stack([np.full(ns, 0.5), base_y, np.zeros(ns)])
    verts[:, 1, :] = offset + np.column_stack([np.zeros(ns), base_y, np.zeros(ns)])
    verts[:, 2, :] = offset + np.column_stack([np.zeros(ns), base_y + 0.08, np.zeros(ns)])
    verts[:, 3, :] = offset + np.column_stack([np.full(ns, 0.5), base_y + 0.08, np.zeros(ns)])

    targets = np.empty((nt, 3), dtype=np.float64)
    targets[:, 0] = offset[0] + np.linspace(0.1, 0.9, nt)
    targets[:, 1] = offset[1] + base_y[:nt] + 1.0e-3
    targets[:, 2] = offset[2] + 1.0e-3
    normals = rng.normal(size=(nt, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    ray_dir = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float64), (ns, 1))
    strength = rng.uniform(-2.0, 2.0, size=ns)
    rc2 = np.full(ns, 1.0e-6, dtype=np.float64)
    col_index = (np.arange(ns) % 8).astype(np.int32)

    def _rel_err(got, ref):
        denom = max(float(np.max(np.abs(ref))), 1.0e-30)
        return float(np.max(np.abs(np.asarray(got, dtype=np.float64) - ref)) / denom)

    # Open polyline eval.
    ref_e = ops.biot_savart_open_polyline_eval(
        targets, verts, ray_dir=ray_dir, strength=strength, rc2=rc2
    )
    got_e = ops.biot_savart_open_polyline_eval(
        targets, verts, ray_dir=ray_dir, strength=strength, rc2=rc2, out_dtype="float32"
    )
    assert got_e.dtype == np.float32
    assert _rel_err(got_e, ref_e) <= 1.0e-6

    # Compare against pre-rounded FP32 inputs (expected to be significantly less accurate).
    pre_e = ops.biot_savart_open_polyline_eval(
        targets.astype(np.float32),
        verts.astype(np.float32),
        ray_dir=ray_dir.astype(np.float32),
        strength=strength.astype(np.float32),
        rc2=rc2.astype(np.float32),
    )
    assert _rel_err(got_e, ref_e) < _rel_err(pre_e, ref_e)

    # Open polyline matrix (direct and scattered).
    ref_m = ops.biot_savart_open_polyline_matrix(
        targets, normals, verts, ray_dir=ray_dir, scale=strength, rc2=rc2
    )
    got_m = ops.biot_savart_open_polyline_matrix(
        targets, normals, verts, ray_dir=ray_dir, scale=strength, rc2=rc2, out_dtype="float32"
    )
    assert got_m.dtype == np.float32
    assert _rel_err(got_m, ref_m) <= 1.0e-6

    ref_ms = ops.biot_savart_open_polyline_matrix(
        targets, normals, verts, ray_dir=ray_dir, scale=strength, rc2=rc2,
        col_index=col_index, n_cols=8,
    )
    got_ms = ops.biot_savart_open_polyline_matrix(
        targets, normals, verts, ray_dir=ray_dir, scale=strength, rc2=rc2,
        col_index=col_index, n_cols=8, out_dtype="float32",
    )
    assert got_ms.dtype == np.float32
    assert _rel_err(got_ms, ref_ms) <= 1.0e-6

    # Open polyline tensor (direct and scattered).
    ref_t = ops.biot_savart_open_polyline_tensor(
        targets, verts, ray_dir=ray_dir, scale=strength, rc2=rc2
    )
    got_t = ops.biot_savart_open_polyline_tensor(
        targets, verts, ray_dir=ray_dir, scale=strength, rc2=rc2, out_dtype="float32"
    )
    assert got_t.dtype == np.float32
    assert _rel_err(got_t, ref_t) <= 1.0e-6

    ref_ts = ops.biot_savart_open_polyline_tensor(
        targets, verts, ray_dir=ray_dir, scale=strength, rc2=rc2,
        col_index=col_index, n_cols=8,
    )
    got_ts = ops.biot_savart_open_polyline_tensor(
        targets, verts, ray_dir=ray_dir, scale=strength, rc2=rc2,
        col_index=col_index, n_cols=8, out_dtype="float32",
    )
    assert got_ts.dtype == np.float32
    assert _rel_err(got_ts, ref_ts) <= 1.0e-6

    # 2D projected Biot-Savart.
    sources = verts[:, 0, :].copy()
    axis = (1.0, 0.0, 0.0)
    ref_2d = ops.biot_savart_2d_proj(targets, normals, sources, strength, axis, rc2)
    got_2d = ops.biot_savart_2d_proj(
        targets, normals, sources, strength, axis, rc2, out_dtype="float32"
    )
    assert got_2d.dtype == np.float32
    assert _rel_err(got_2d, ref_2d) <= 1.0e-6


def test_2d_proj_accumulate_modes_fp32():
    rng = np.random.default_rng(91)
    nt, ns = 32, 128
    targets = rng.uniform(-2.0, 2.0, size=(nt, 3)).astype(np.float32)
    normals = rng.normal(size=(nt, 3)).astype(np.float32)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    sources = rng.uniform(-2.0, 2.0, size=(ns, 3)).astype(np.float32)
    strength = rng.uniform(-3.0, 3.0, size=ns).astype(np.float32)
    rc2 = np.full(ns, 0.02, dtype=np.float32)
    axis = (1.0, 0.0, 0.0)

    out_comp = ops.biot_savart_2d_proj(
        targets, normals, sources, strength, axis, rc2, accumulate="compensated"
    )
    out_f64 = ops.biot_savart_2d_proj(
        targets, normals, sources, strength, axis, rc2, accumulate="float64"
    )
    assert out_comp.dtype == np.float32
    assert out_f64.dtype == np.float32
    assert np.allclose(out_comp, out_f64, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("ray_per_source", [False, True])
def test_biot_savart_batch_operators_cpu(dtype, ray_per_source):
    rng = np.random.default_rng(555 + int(ray_per_source))
    k_batch, nt, ns, nv, ncols = 4, 21, 17, 4, 7
    targets = rng.uniform(-2.0, 2.0, size=(nt, 3)).astype(dtype)
    normals = rng.normal(size=(nt, 3)).astype(dtype)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    base = rng.uniform(-1.5, 1.5, size=(ns, 1, 3)).astype(dtype)
    steps = rng.uniform(0.1, 0.35, size=(ns, nv, 3)).astype(dtype)
    verts = np.ascontiguousarray(base + np.cumsum(steps, axis=1))
    rc2 = rng.uniform(0.005, 0.03, size=ns).astype(dtype)
    strength = rng.uniform(-2.0, 2.0, size=(k_batch, ns)).astype(dtype)
    col_index = (np.arange(ns) % ncols).astype(np.int32)

    if ray_per_source:
        ray_dir = rng.normal(size=(k_batch, ns, 3)).astype(dtype)
        ray_dir /= np.linalg.norm(ray_dir, axis=2, keepdims=True)
    else:
        ray_dir = rng.normal(size=(k_batch, 3)).astype(dtype)
        ray_dir /= np.linalg.norm(ray_dir, axis=1, keepdims=True)

    tol = 1.0e-13 if dtype == np.float64 else 1.0e-5

    out_eval = ops.biot_savart_open_polyline_eval_batch(
        targets, verts, ray_dir, strength, rc2=rc2
    )
    out_mat = ops.biot_savart_open_polyline_matrix_batch(
        targets, normals, verts, ray_dir, rc2=rc2
    )
    out_mat_sc = ops.biot_savart_open_polyline_matrix_batch(
        targets, normals, verts, ray_dir, rc2=rc2, col_index=col_index, n_cols=ncols
    )
    out_ten = ops.biot_savart_open_polyline_tensor_batch(
        targets, verts, ray_dir, rc2=rc2
    )
    assert out_eval.shape == (k_batch, nt, 3)
    assert out_mat.shape == (k_batch, nt, ns)
    assert out_mat_sc.shape == (k_batch, nt, ncols)
    assert out_ten.shape == (k_batch, nt, ns, 3)

    for k in range(k_batch):
        rd_k = ray_dir[k] if ray_per_source else np.broadcast_to(ray_dir[k], (ns, 3)).copy()
        ref_e = ops.biot_savart_open_polyline_eval(
            targets, verts, ray_dir=rd_k, strength=strength[k], rc2=rc2
        )
        ref_m = ops.biot_savart_open_polyline_matrix(
            targets, normals, verts, ray_dir=rd_k, rc2=rc2
        )
        ref_ms = ops.biot_savart_open_polyline_matrix(
            targets, normals, verts, ray_dir=rd_k, rc2=rc2, col_index=col_index, n_cols=ncols
        )
        ref_t = ops.biot_savart_open_polyline_tensor(
            targets, verts, ray_dir=rd_k, rc2=rc2
        )
        assert np.allclose(out_eval[k], ref_e, rtol=tol, atol=tol)
        assert np.allclose(out_mat[k], ref_m, rtol=tol, atol=tol)
        assert np.allclose(out_mat_sc[k], ref_ms, rtol=tol, atol=tol)
        assert np.allclose(out_ten[k], ref_t, rtol=tol, atol=tol)

    # 2D projected batch.
    sources = verts[:, 0, :].copy()
    axes = rng.normal(size=(k_batch, 3)).astype(dtype)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    out_2d = ops.biot_savart_2d_proj_batch(targets, normals, sources, strength, axes, rc2=rc2)
    assert out_2d.shape == (k_batch, nt)
    for k in range(k_batch):
        ref_2d = ops.biot_savart_2d_proj(targets, normals, sources, strength[k], axes[k], rc2)
        assert np.allclose(out_2d[k], ref_2d, rtol=tol, atol=tol)

    # Empty batch returns empty array without error.
    empty_str = np.empty((0, ns), dtype=dtype)
    empty_rd = np.empty((0, ns, 3) if ray_per_source else (0, 3), dtype=dtype)
    assert ops.biot_savart_open_polyline_eval_batch(targets, verts, empty_rd, empty_str, rc2=rc2).shape == (0, nt, 3)
    assert ops.biot_savart_2d_proj_batch(targets, normals, sources, empty_str, np.empty((0, 3), dtype=dtype), rc2=rc2).shape == (0, nt)


def test_closed_loop_normal_eval_and_tensor_scatter_cpu():
    rng = np.random.default_rng(707)
    nt, ns, ncols = 35, 29, 9
    targets = rng.uniform(-2.0, 2.0, size=(nt, 3))
    normals = rng.normal(size=(nt, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    c0 = rng.uniform(-1.5, 1.5, size=(ns, 1, 3))
    offs = np.array([[0.0, 0.0, 0.0], [0.4, 0.03, 0.0], [0.35, 0.45, 0.04], [-0.02, 0.42, 0.03]])
    corners = np.ascontiguousarray(c0 + offs[None, :, :])
    weight = rng.normal(size=ns)
    rc2 = rng.uniform(0.01, 0.04, size=ns)

    vel = ops.biot_savart_closed_loop_eval(targets, corners, weight=weight, rc2=rc2)
    ref_n = np.einsum("ij,ij->i", vel, normals)
    got_n = ops.biot_savart_closed_loop_normal_eval(targets, normals, corners, weight=weight, rc2=rc2)
    assert got_n.shape == (nt,)
    assert np.allclose(got_n, ref_n, rtol=1e-13, atol=1e-14)

    # Open polyline tensor column scatter with both int32 and int64 col_index.
    verts = np.ascontiguousarray(corners)
    ray_dir = rng.normal(size=(ns, 3))
    ray_dir /= np.linalg.norm(ray_dir, axis=1, keepdims=True)
    full_t = ops.biot_savart_open_polyline_tensor(
        targets, verts, ray_dir=ray_dir, scale=weight, rc2=rc2
    )
    for idt in (np.int32, np.int64):
        col_idx = (np.arange(ns) % ncols).astype(idt)
        ref_sc = np.zeros((nt, ncols, 3), dtype=np.float64)
        for j in range(ns):
            ref_sc[:, col_idx[j], :] += full_t[:, j, :]
        got_sc = ops.biot_savart_open_polyline_tensor(
            targets, verts, ray_dir=ray_dir, scale=weight, rc2=rc2,
            col_index=col_idx, n_cols=ncols,
        )
        assert got_sc.shape == (nt, ncols, 3)
        assert np.allclose(got_sc, ref_sc, rtol=1e-13, atol=1e-14)


def test_short_far_segment_vjp_finite_difference_cpu():
    """Short far segments (length 1e-3, distance 10.0) match FD in both AVX2 and scalar CPU paths."""
    import os
    import subprocess
    import sys
    import tempfile

    script = r"""
import sys
import numpy as np
from tenuon import _tenuon, ops

rng = np.random.default_rng(2029)
length = 1.0e-3
dist = 10.0
nt, ns = 8, 8
mid = rng.uniform(-0.5, 0.5, size=(ns, 3))
u = rng.normal(size=(ns, 3))
u /= np.linalg.norm(u, axis=1, keepdims=True)
seg_a = np.ascontiguousarray(mid - 0.5 * length * u)
seg_b = np.ascontiguousarray(mid + 0.5 * length * u)
end_a = seg_a.copy()
end_b = seg_b.copy()
t_dir = rng.normal(size=(nt, 3))
t_dir /= np.linalg.norm(t_dir, axis=1, keepdims=True)
targets = np.ascontiguousarray(np.mean(mid, axis=0, keepdims=True) + dist * t_dir)
tvec = np.ascontiguousarray(rng.normal(size=(nt, 3)))
ray_dir = np.tile(np.array([1.0, 0.0, 0.0]), (ns, 1))
src_rc2 = np.full(ns, 1.0e-8, dtype=np.float64)
weight = np.ascontiguousarray(rng.normal(size=ns))
adj = np.ascontiguousarray(rng.normal(size=(nt, ns)))
col = np.arange(ns, dtype=np.int64)

def run_vjp(t, a, b):
    return ops.biot_savart_open_polyline_vjp(
        t, tvec, a, b, end_a, end_b, ray_dir, src_rc2,
        target_id=np.full(nt, -1, dtype=np.int64), src_id=np.arange(ns, dtype=np.int64),
        target_edge=np.zeros(nt, dtype=np.int64), edge_a=np.zeros(ns, dtype=np.int64),
        edge_b=np.zeros(ns, dtype=np.int64), weight=weight, col_index=col, adj_matrix=adj,
    )

def loss(t, a, b):
    mat = ops.biot_savart_open_polyline_masked_forward(
        t, a, b, end_a, end_b, ray_dir, src_rc2, target_vec=tvec,
        target_id=np.full(nt, -1, dtype=np.int64), src_id=np.arange(ns, dtype=np.int64),
        target_edge=np.zeros(nt, dtype=np.int64), edge_a=np.zeros(ns, dtype=np.int64),
        edge_b=np.zeros(ns, dtype=np.int64), weight=weight, col_index=col, n_cols=ns,
        matrix_mode=True,
    )
    return float(np.sum(mat * adj))

out = run_vjp(targets, seg_a, seg_b)
eps = 1.0e-4
for arr_name, out_idx, arr, idx, fd_tol in (
    ("targets", 0, targets, (0, 1), 1.0e-6),
    ("seg_a", 3, seg_a, (0, 2), 1.0e-9),
    ("seg_b", 4, seg_b, (0, 0), 1.0e-9),
):
    ap, am = arr.copy(), arr.copy()
    ap[idx] += eps
    am[idx] -= eps
    args_p = [targets, seg_a, seg_b]
    args_m = [targets, seg_a, seg_b]
    slot = 0 if arr_name == "targets" else (1 if arr_name == "seg_a" else 2)
    args_p[slot], args_m[slot] = ap, am
    fd = (loss(*args_p) - loss(*args_m)) / (2.0 * eps)
    got = float(out[out_idx][idx])
    scale = max(abs(fd), abs(got), 1.0e-12)
    assert abs(got - fd) / scale <= fd_tol, f"{arr_name}: got={got} fd={fd}"
np.savez(sys.argv[1], g_t=out[0], g_a=out[3], g_b=out[4])
"""
    results = []
    with tempfile.TemporaryDirectory() as td:
        for flag in ("0", "1"):
            path = os.path.join(td, f"vjp_{flag}.npz")
            env = dict(os.environ)
            env["TENUON_DISABLE_AVX2"] = flag
            subprocess.run([sys.executable, "-c", script, path], check=True, env=env)
            with np.load(path) as data:
                results.append((data["g_t"], data["g_a"], data["g_b"]))
    for a, b in zip(results[0], results[1], strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_biot_savart_nan_and_inf_consistency_cpu(dtype):
    """NaN targets propagate NaN and compensated FP32 handles +inf strength."""
    q = np.array([[0.0, np.nan, 0.0], [1.0, 2.0, 0.5], [0.0, 0.0, 0.0]], dtype=dtype)
    n = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=dtype)
    p = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0]], dtype=dtype)
    g = np.array([1.0, -0.5], dtype=dtype)
    rc2 = np.array([0.05, 0.05], dtype=dtype)
    out_2d = ops.biot_savart_2d_proj(q, n, p, g, (1.0, 0.0, 0.0), rc2)
    assert np.isnan(out_2d[0])
    assert np.isfinite(out_2d[1]) and np.isfinite(out_2d[2])

    # Empty source list leaves NaN target output at zero (empty sum).
    empty = np.empty((0, 3), dtype=dtype)
    empty_1 = np.empty((0,), dtype=dtype)
    assert np.all(ops.biot_savart_2d_proj(q[:1], n[:1], empty, empty_1, (1.0, 0.0, 0.0), empty_1) == 0.0)

    # Cutoff regularization propagates NaN target on segment, ray, and open polyline,
    # while keeping exact zero at finite singular/vertex points.
    a = np.array([[0.0, 0.0, 0.0]], dtype=dtype)
    b = np.array([[1.0, 0.0, 0.0]], dtype=dtype)
    d = np.array([[1.0, 0.0, 0.0]], dtype=dtype)
    verts = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=dtype)
    s = np.array([1.0], dtype=dtype)
    rc = np.array([0.01], dtype=dtype)

    seg = ops.biot_savart_segment_eval(q, a, b, s, rc, regularization="cutoff")
    assert np.all(np.isnan(seg[0]))
    assert np.all(np.isfinite(seg[1]))
    assert np.all(seg[2] == 0.0)

    ray = ops.biot_savart_ray_eval(q, a, d, s, rc, regularization="cutoff")
    assert np.all(np.isnan(ray[0]))
    assert np.all(np.isfinite(ray[1]))
    assert np.all(ray[2] == 0.0)

    poly = ops.biot_savart_open_polyline_eval(
        q, verts, ray_dir=d, strength=s, rc2=rc, regularization="cutoff"
    )
    assert np.all(np.isnan(poly[0]))
    assert np.all(np.isfinite(poly[1]))
    assert np.all(poly[2] == 0.0)

    # Compensated FP32 2D projected sum preserves +inf strength instead of Inf - Inf = NaN.
    if dtype == np.float32:
        g_inf = np.array([np.inf, 1.0], dtype=np.float32)
        out_inf = ops.biot_savart_2d_proj(
            q[1:2], n[1:2], p, g_inf, (1.0, 0.0, 0.0), rc2, accumulate="compensated"
        )
        assert np.isinf(out_inf[0]) and not np.isnan(out_inf[0])
        g_both = np.array([np.inf, -np.inf], dtype=np.float32)
        out_both = ops.biot_savart_2d_proj(
            q[1:2], n[1:2], p, g_both, (1.0, 0.0, 0.0), rc2, accumulate="compensated"
        )
        assert np.isnan(out_both[0])


def test_2d_proj_special_source_coords_simd_parity():
    """NaN and Inf source coordinates in biot_savart_2d_proj match scalar CPU across SIMD paths."""
    import os
    import subprocess
    import sys
    import tempfile

    script = r"""
import sys
import numpy as np
from tenuon import ops

rng = np.random.default_rng(808)
q = rng.normal(size=(16, 3))
n = rng.normal(size=(16, 3))
p_nan = rng.normal(size=(8, 3))
p_nan[2, 0] = np.nan
p_inf = rng.normal(size=(8, 3))
p_inf[5, 1] = np.inf
g = rng.normal(size=8)
rc2 = np.full(8, 0.05)
out_nan = ops.biot_savart_2d_proj(q, n, p_nan, g, (0.3, -0.4, 0.8), rc2)
out_inf = ops.biot_savart_2d_proj(q, n, p_inf, g, (0.3, -0.4, 0.8), rc2)
np.savez(sys.argv[1], out_nan=out_nan, out_inf=out_inf)
"""
    outs = []
    with tempfile.TemporaryDirectory() as td:
        for flag in ("0", "1"):
            path = os.path.join(td, f"proj_{flag}.npz")
            env = dict(os.environ)
            env["TENUON_DISABLE_AVX2"] = flag
            subprocess.run([sys.executable, "-c", script, path], check=True, env=env)
            with np.load(path) as data:
                outs.append((data["out_nan"], data["out_inf"]))
    assert np.all(np.isfinite(outs[0][0])) and np.all(np.isfinite(outs[1][0]))
    np.testing.assert_allclose(outs[0][0], outs[1][0], rtol=1e-13, atol=1e-14)
    assert np.array_equal(np.isnan(outs[0][1]), np.isnan(outs[1][1]))
    np.testing.assert_allclose(outs[0][1], outs[1][1], rtol=1e-13, atol=1e-14)
    if "cuda" in tenuon.available_backends():
        torch = pytest.importorskip("torch")
        if torch.cuda.is_available():
            rng = np.random.default_rng(808)
            q = rng.normal(size=(16, 3))
            n = rng.normal(size=(16, 3))
            p_nan = rng.normal(size=(8, 3))
            p_nan[2, 0] = np.nan
            p_inf = rng.normal(size=(8, 3))
            p_inf[5, 1] = np.inf
            g = rng.normal(size=8)
            rc2 = np.full(8, 0.05)
            qt, nt_t, gt, rc2t = (torch.from_numpy(a).cuda() for a in (q, n, g, rc2))
            gpu_nan = ops.biot_savart_2d_proj(
                qt, nt_t, torch.from_numpy(p_nan).cuda(), gt, (0.3, -0.4, 0.8), rc2t
            ).cpu().numpy()
            gpu_inf = ops.biot_savart_2d_proj(
                qt, nt_t, torch.from_numpy(p_inf).cuda(), gt, (0.3, -0.4, 0.8), rc2t
            ).cpu().numpy()
            assert np.all(np.isfinite(gpu_nan))
            np.testing.assert_allclose(gpu_nan, outs[1][0], rtol=1e-13, atol=1e-14)
            assert np.array_equal(np.isnan(gpu_inf), np.isnan(outs[1][1]))


def test_2d_proj_vjp_coincident_zero_core_cpu():
    """Coincident target-source pairs with rc2 == 0 return finite zero gradients on CPU."""
    for dtype in (np.float64, np.float32):
        # Include 5 targets to exercise both the 4-wide AVX2 loop and the scalar tail.
        p = np.zeros((5, 3), dtype=dtype)
        n = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=dtype), (5, 1))
        s = np.zeros((1, 3), dtype=dtype)
        g = np.ones(1, dtype=dtype)
        adj = np.ones(5, dtype=dtype)
        grads = ops.biot_savart_2d_proj_vjp(p, n, s, g, (1.0, 0.0, 0.0), adj, rc2=0.0)
        for arr in grads:
            assert np.all(np.isfinite(arr))
            assert np.all(arr == 0.0)
