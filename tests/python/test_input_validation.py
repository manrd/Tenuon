# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Input rank and shape validation regression tests for extension entry points."""

import numpy as np
import pytest

from tenuon import _tenuon


def _make_polyline_vjp_args(nt: int = 3, ns: int = 4):
    rng = np.random.default_rng(42)

    def vec3_t():
        return rng.standard_normal((nt, 3)).astype(np.float64)

    def vec3_s():
        return rng.standard_normal((ns, 3)).astype(np.float64)
    return dict(
        targets=vec3_t(),
        target_vec=vec3_t(),
        seg_a=vec3_s(),
        seg_b=vec3_s(),
        end_a=vec3_s(),
        end_b=vec3_s(),
        ray_dir=vec3_s(),
        src_rc2=np.full((ns,), 0.01, dtype=np.float64),
        node_a=vec3_s(),
        node_b=vec3_s(),
        chain_end_a=vec3_s(),
        chain_end_b=vec3_s(),
        g_targets=np.zeros((nt, 3), dtype=np.float64),
        g_vec=np.zeros((nt, 3), dtype=np.float64),
        g_target_rc2=np.zeros((nt,), dtype=np.float64),
        g_seg_a=np.zeros((ns, 3), dtype=np.float64),
        g_seg_b=np.zeros((ns, 3), dtype=np.float64),
        g_end_a=np.zeros((ns, 3), dtype=np.float64),
        g_end_b=np.zeros((ns, 3), dtype=np.float64),
        g_ray_dir=np.zeros((ns, 3), dtype=np.float64),
        g_src_rc2=np.zeros((ns,), dtype=np.float64),
        g_weight=np.zeros((ns,), dtype=np.float64),
        g_node_a=np.zeros((ns, 3), dtype=np.float64),
        g_node_b=np.zeros((ns, 3), dtype=np.float64),
        g_chain_end_a=np.zeros((ns, 3), dtype=np.float64),
        g_chain_end_b=np.zeros((ns, 3), dtype=np.float64),
    )


@pytest.mark.parametrize(
    "field,expected",
    [
        ("g_targets", 3),
        ("g_vec", 3),
        ("g_seg_a", 4),
        ("g_seg_b", 4),
        ("g_end_a", 4),
        ("g_end_b", 4),
        ("g_ray_dir", 4),
        ("g_node_a", 4),
        ("g_node_b", 4),
        ("g_chain_end_a", 4),
        ("g_chain_end_b", 4),
    ],
)
@pytest.mark.parametrize("delta", [-1, 1])
def test_biot_savart_open_polyline_vjp_rejects_bad_grad_lengths(field, expected, delta):
    kwargs = _make_polyline_vjp_args(nt=3, ns=4)
    kwargs[field] = np.zeros((expected + delta, 3), dtype=np.float64)
    with pytest.raises(ValueError, match=field):
        _tenuon.biot_savart_open_polyline_vjp_into(**kwargs)


@pytest.mark.parametrize(
    "field,expected",
    [
        ("g_targets", 3),
        ("g_normals", 3),
        ("g_sources", 4),
    ],
)
@pytest.mark.parametrize("delta", [-1, 1])
def test_biot_savart_2d_proj_vjp_rejects_bad_grad_lengths(field, expected, delta):
    nt, ns = 3, 4
    rng = np.random.default_rng(7)
    kwargs = dict(
        targets=rng.standard_normal((nt, 3)),
        normals=rng.standard_normal((nt, 3)),
        sources=rng.standard_normal((ns, 3)),
        strength=np.ones((ns,), dtype=np.float64),
        axis=(0.0, 0.0, 1.0),
        adj_out=np.ones((nt,), dtype=np.float64),
        g_targets=np.zeros((nt, 3), dtype=np.float64),
        g_normals=np.zeros((nt, 3), dtype=np.float64),
        g_target_rc2=np.zeros((nt,), dtype=np.float64),
        g_sources=np.zeros((ns, 3), dtype=np.float64),
        g_weight=np.zeros((ns,), dtype=np.float64),
        g_src_rc2=np.zeros((ns,), dtype=np.float64),
        g_axis=np.zeros((3,), dtype=np.float64),
    )
    kwargs[field] = np.zeros((expected + delta, 3), dtype=np.float64)
    with pytest.raises(ValueError, match=field):
        _tenuon.biot_savart_2d_proj_vjp_into(**kwargs)


@pytest.mark.parametrize("bad_shape", [(), (3,)])
def test_block3_and_residual_reject_low_rank_inputs(bad_shape):
    bad_f64 = np.zeros(bad_shape, dtype=np.float64)
    dummy_2d = np.zeros((1, 3), dtype=np.float64)
    dummy_3d = np.zeros((1, 3, 3), dtype=np.float64)
    dummy_i64_2 = np.zeros((1, 1), dtype=np.int64)
    dummy_i64_3 = np.zeros((1, 1, 2), dtype=np.int64)
    dummy_b0 = np.zeros((3, 1, 1), dtype=np.float64)
    dummy_bad = np.zeros((1,), dtype=np.bool_)
    dummy_scale = np.zeros((1, 1, 2, 3), dtype=np.float64)
    dummy_a = np.zeros((3, 1, 1, 1), dtype=np.float64)
    dummy_ju = np.zeros((1, 3, 1), dtype=np.float64)
    dummy_dd = np.zeros((1, 1), dtype=np.float64)
    dummy_m = np.zeros((1, 1, 1), dtype=np.float64)

    with pytest.raises(ValueError, match="rhs"):
        _tenuon.block3_schur_rhs_reduce_into(
            dummy_3d,
            bad_f64,
            dummy_i64_2,
            dummy_i64_3,
            dummy_b0,
            dummy_bad,
            dummy_i64_3,
            dummy_scale,
            dummy_b0,
        )

    with pytest.raises(ValueError, match="x1"):
        _tenuon.block3_schur_recover_into(
            dummy_a,
            dummy_b0,
            bad_f64,
            dummy_bad,
            dummy_2d,
        )

    with pytest.raises(ValueError, match="jac"):
        _tenuon.sparse_dense_chain_update_into(
            bad_f64,
            dummy_ju,
            dummy_dd,
            dummy_dd,
            dummy_m,
        )

    with pytest.raises(ValueError, match="rhs"):
        _tenuon.linear_residual_check_into(
            dummy_3d,
            bad_f64,
            dummy_2d,
            dummy_bad,
        )


def test_matrix_layout_overlap_and_inplace():
    from tenuon import ops

    rng = np.random.default_rng(11)
    a = rng.standard_normal((5, 5)).astype(np.float64)
    b = rng.standard_normal((5, 5)).astype(np.float64)
    a_orig = a.copy()

    # Same-layout identical pointer copy is a safe no-op.
    ops.matrix_copy_layout(a, out=a)
    assert np.array_equal(a, a_orig)

    # Same-layout identical pointer add works safely for out=a and out=b.
    ops.matrix_add_layout(a, b, out=a)
    assert np.array_equal(a, a_orig + b)
    b_orig = b.copy()
    ops.matrix_add_layout(a, b, out=b)
    assert np.array_equal(b, a + b_orig)

    # Cross-layout overlapping out=a.T must raise ValueError.
    with pytest.raises(ValueError, match="overlapping"):
        ops.matrix_copy_layout(a, out=a.T)
    with pytest.raises(ValueError, match="overlapping"):
        ops.matrix_add_layout(a, b, out=a.T)
    with pytest.raises(ValueError, match="overlapping"):
        ops.matrix_add_layout(a, b, out=b.T)


def test_block3_and_laplace_2d_reject_negative_num_threads_and_oob_indices():
    targets = np.zeros((2, 2), dtype=np.float64)
    seg_s = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    seg_e = np.array([[1.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    out2 = np.zeros((2, 2), dtype=np.float64)
    out3 = np.zeros((2, 2, 2), dtype=np.float64)
    out_vel = np.zeros((2, 2), dtype=np.float64)

    with pytest.raises(ValueError, match="num_threads"):
        _tenuon.laplace_2d_segment_stream_linear_into(
            targets, seg_s, seg_e, 0.0, 1.0e-12, out2, out2, None, -1
        )
    with pytest.raises(ValueError, match="num_threads"):
        _tenuon.laplace_2d_segment_stream_const_into(
            targets, seg_s, seg_e, "neg_normal", False, 0.0, 1.0e-12, out2, None, -1
        )
    with pytest.raises(ValueError, match="num_threads"):
        _tenuon.laplace_2d_segment_velocity_linear_into(
            targets, seg_s, seg_e, 0.0, out3, out3, None, -1, 1.0e-12
        )
    with pytest.raises(ValueError, match="num_threads"):
        _tenuon.laplace_2d_segment_velocity_const_into(
            targets, seg_s, seg_e, 0.0, 1.0e-12, out3, None, -1
        )
    with pytest.raises(ValueError, match="num_threads"):
        _tenuon.laplace_2d_segment_velocity_eval_into(
            targets, seg_s, seg_e, None, None, None, 0.0, 0.0, 1.0e-12, out_vel, None, -1
        )

    jac = np.zeros((1, 6, 6), dtype=np.float64)
    rhs = np.zeros((1, 6), dtype=np.float64)
    order = np.array([[0, 1]], dtype=np.int64)
    parents = np.array([[[-1, -1], [0, -1]]], dtype=np.int64)
    a = np.zeros((3, 1, 2, 2), dtype=np.float64)
    b = np.zeros((3, 1, 2), dtype=np.float64)
    bad = np.zeros((1,), dtype=np.bool_)
    pivots = np.zeros((1, 2, 2), dtype=np.int64)
    scale = np.zeros((1, 2, 2, 3), dtype=np.float64)
    x1 = np.zeros((1, 2), dtype=np.float64)
    rec = np.zeros((1, 6), dtype=np.float64)
    ju = np.zeros((1, 6, 2), dtype=np.float64)
    dd = np.zeros((1, 2), dtype=np.float64)
    mat_m = np.zeros((1, 2, 2), dtype=np.float64)

    with pytest.raises(ValueError, match="num_threads"):
        _tenuon.block3_schur_reduce_into(
            jac, rhs, order, parents, a, b, bad, pivots, scale, None, -1
        )
    with pytest.raises(ValueError, match="num_threads"):
        _tenuon.block3_schur_rhs_reduce_into(
            jac, rhs, order, parents, b, bad, pivots, scale, b, None, -1
        )
    with pytest.raises(ValueError, match="num_threads"):
        _tenuon.block3_schur_recover_into(a, b, x1, bad, rec, None, -1)
    with pytest.raises(ValueError, match="num_threads"):
        _tenuon.sparse_dense_chain_update_into(jac, ju, dd, dd, mat_m, None, -1)
    with pytest.raises(ValueError, match="num_threads"):
        _tenuon.linear_residual_check_into(jac, rhs, rec, bad, None, -1)

    with pytest.raises(IndexError):
        _tenuon.block3_schur_reduce_into(
            jac, rhs, np.array([[0, 2]], dtype=np.int64), parents, a, b, bad, pivots, scale
        )
    with pytest.raises(IndexError):
        _tenuon.block3_schur_reduce_into(
            jac, rhs, order, np.array([[[-2, -1], [0, -1]]], dtype=np.int64), a, b, bad, pivots, scale
        )
