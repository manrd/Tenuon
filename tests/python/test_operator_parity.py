import numpy as np
import pytest

from tenuon import ops


def test_laplace_polygon_stokes_and_greens_identity():
    # Axis-aligned square in xy plane.
    sq = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]], dtype=np.float64)
    geom = ops.precompute_polygons_3d(sq)
    assert geom.count == 1
    assert geom.dtype == "float64"

    # On-plane jump limits at centroid, edge midpoint, corner, exterior.
    pts = np.array(
        [[0.5, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.5, 0.0]],
        dtype=np.float64,
    )
    mat_d, mat_s = ops.laplace_polygon_matrices(pts, geom, plane_limit="minus_normal", far_field_ratio=np.inf)
    assert np.allclose(mat_d[:, 0], [0.5, 0.25, 0.125, 0.0], atol=1e-14)
    assert mat_s[0, 0] < 0.0

    mat_d_plus, _ = ops.laplace_polygon_matrices(pts, geom, plane_limit="plus_normal", far_field_ratio=np.inf)
    assert np.allclose(mat_d_plus[:, 0], [-0.5, -0.25, -0.125, 0.0], atol=1e-14)

    mat_d_pv, _ = ops.laplace_polygon_matrices(pts, geom, plane_limit="principal_value", far_field_ratio=np.inf)
    assert np.allclose(mat_d_pv[:, 0], 0.0, atol=1e-14)

    # Stokes' theorem equivalence: double-layer gradient equals closed biot_savart_segment loop.
    off_pts = np.array([[0.4, 0.6, 0.3], [-0.5, 0.2, -0.4], [1.2, 0.7, 0.15]], dtype=np.float64)
    _, grad_d = ops.laplace_polygon_eval(
        off_pts, geom, double_density=np.array([1.0]), far_field_ratio=np.inf
    )
    seg_a = sq[0]
    seg_b = np.roll(sq[0], -1, axis=0)
    loop = ops.biot_savart_segment_eval(
        off_pts, seg_a, seg_b, np.ones(4, dtype=np.float64), 1e-12, regularization="cutoff"
    )
    assert np.allclose(grad_d, loop, rtol=1e-13, atol=1e-14)


def test_laplace_polygon_indexed_mesh_and_col_major():
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.5, 0.2],
        ],
        dtype=np.float64,
    )
    indices = np.array([[0, 1, 2, 3], [1, 4, 2, 2]], dtype=np.int32)
    n_verts = np.array([4, 3], dtype=np.int32)
    geom = ops.precompute_polygons_3d(verts, indices, n_verts)
    assert geom.count == 2

    targets = np.array([[0.5, 0.5, 0.2], [1.2, 0.4, -0.3], [0.8, 0.2, 0.1]], dtype=np.float64)
    d_row, s_row = ops.laplace_polygon_matrices(targets, geom, layout="row_major")
    d_col, s_col = ops.laplace_polygon_matrices(targets, geom, layout="col_major")
    assert d_row.flags["C_CONTIGUOUS"]
    assert d_col.flags["F_CONTIGUOUS"]
    assert np.array_equal(d_row, d_col)
    assert np.array_equal(s_row, s_col)

    sigma = np.array([[1.0, -0.5, 2.0], [0.3, 1.2, -0.7]], dtype=np.float64)
    rhs = ops.laplace_polygon_single_matvec(targets, geom, sigma)
    assert np.allclose(rhs, s_row @ sigma, rtol=1e-14, atol=1e-14)


def test_operator_parity_with_ventorum_panel3d():
    p3d = pytest.importorskip("ventorum.panel3d.kernels")

    rng = np.random.default_rng(777)
    # Mix of axis-aligned quads, tilted non-planar quads, and triangles (p4 == p3).
    n_quads = 16
    n_tris = 8
    panels = np.empty((n_quads + n_tris, 4, 3), dtype=np.float64)
    for k in range(n_quads):
        c = rng.uniform(-2.0, 2.0, size=3)
        e1 = rng.normal(size=3)
        e1 /= np.linalg.norm(e1)
        e2 = rng.normal(size=3)
        e2 -= np.dot(e2, e1) * e1
        e2 /= np.linalg.norm(e2)
        nrm = np.cross(e1, e2)
        s1 = rng.uniform(0.15, 0.5)
        s2 = rng.uniform(0.15, 0.5)
        warp = rng.uniform(-0.02, 0.02)
        panels[k, 0] = c - s1 * e1 - s2 * e2 + warp * nrm
        panels[k, 1] = c + s1 * e1 - s2 * e2 - warp * nrm
        panels[k, 2] = c + 0.9 * s1 * e1 + s2 * e2 + warp * nrm
        panels[k, 3] = c - s1 * e1 + 1.1 * s2 * e2 - warp * nrm
    for k in range(n_tris):
        c = rng.uniform(-2.0, 2.0, size=3)
        e1 = rng.normal(size=3)
        e1 /= np.linalg.norm(e1)
        e2 = rng.normal(size=3)
        e2 -= np.dot(e2, e1) * e1
        e2 /= np.linalg.norm(e2)
        p0 = c
        p1 = c + rng.uniform(0.2, 0.6) * e1
        p2 = c + rng.uniform(0.2, 0.6) * e2
        panels[n_quads + k] = [p0, p1, p2, p2]

    # Targets: panel collocation points (on-plane self terms), near-field, and far-field!
    geom_ref = p3d._precompute_geometry(panels)
    targets = np.vstack(
        [
            geom_ref.centroid,
            geom_ref.centroid + 1e-4 * geom_ref.normal,
            geom_ref.centroid - 1e-4 * geom_ref.normal,
            rng.uniform(-12.0, 12.0, size=(30, 3)),
        ]
    )

    geom = ops.precompute_polygons_3d(panels)

    for far_ratio in (5.0, np.inf):
        ref_b, ref_c = p3d.influence_matrices(targets, panels, far_ratio=far_ratio)
        mat_d, mat_s = ops.laplace_polygon_matrices(
            targets,
            geom,
            plane_limit="minus_normal",
            far_field_ratio=far_ratio,
            far_field_mode="quadrupole",
        )
        assert np.allclose(mat_d, ref_c, rtol=1e-13, atol=1e-14)
        assert np.allclose(mat_s, ref_b, rtol=1e-13, atol=1e-14)

    # Matrix-free single-layer multi-column RHS parity with Ventorum source_rhs.
    sigma_6 = rng.normal(size=(panels.shape[0], 6))
    ref_rhs = p3d.source_rhs(targets, panels, sigma_6, far_ratio=5.0)
    tenuon_rhs = ops.laplace_polygon_single_matvec(targets, geom, sigma_6, far_field_ratio=5.0)
    assert np.allclose(tenuon_rhs, ref_rhs, rtol=1e-13, atol=1e-14)

    # Matrix-free combined potential and gradient parity with Ventorum source_velocity + doublet_velocity.
    sigma_1 = rng.normal(size=(panels.shape[0],))
    mu_1 = rng.normal(size=(panels.shape[0],))
    eval_pts = np.vstack(
        [
            geom_ref.centroid + 0.05 * geom_ref.normal,
            rng.uniform(-10.0, 10.0, size=(20, 3)),
        ]
    )
    ref_phi = (
        p3d.source_potential(eval_pts, panels, far_ratio=5.0) @ sigma_1
        + p3d.doublet_potential(eval_pts, panels, far_ratio=5.0) @ mu_1
    )
    ref_grad = (
        np.einsum("ijk,j->ik", p3d.source_velocity(eval_pts, panels, far_ratio=5.0), sigma_1)
        + np.einsum("ijk,j->ik", p3d.doublet_velocity(eval_pts, panels, far_ratio=5.0), mu_1)
    )
    tenuon_phi, tenuon_grad = ops.laplace_polygon_eval(
        eval_pts, geom, single_density=sigma_1, double_density=mu_1, far_field_ratio=5.0
    )
    assert np.allclose(tenuon_phi, ref_phi, rtol=1e-13, atol=1e-14)
    assert np.allclose(tenuon_grad, ref_grad, rtol=1e-12, atol=1e-13)
