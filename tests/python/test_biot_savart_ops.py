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
