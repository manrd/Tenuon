# Author: Manuel Alejandro Rodriguez Diaz, PhD
import pathlib

import numpy as np
import pytest

import tenuon
from tenuon import ops


def _build_unit_icosphere_triangles(subdivisions: int = 2) -> np.ndarray:
    """Build closed triangulated unit sphere with outward CCW normals, shape (M, 4, 3)."""
    phi = 0.5 * (1.0 + np.sqrt(5.0))
    verts = [
        np.array(v, dtype=np.float64)
        for v in [
            (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
            (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
            (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1),
        ]
    ]
    verts = [v / np.linalg.norm(v) for v in verts]
    tris = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    for _ in range(subdivisions):
        next_tris = []
        for a, b, c in tris:
            ab = verts[a] + verts[b]
            ab /= np.linalg.norm(ab)
            bc = verts[b] + verts[c]
            bc /= np.linalg.norm(bc)
            ca = verts[c] + verts[a]
            ca /= np.linalg.norm(ca)
            iab = len(verts)
            verts.append(ab)
            ibc = len(verts)
            verts.append(bc)
            ica = len(verts)
            verts.append(ca)
            next_tris.extend([(a, iab, ica), (b, ibc, iab), (c, ica, ibc), (iab, ibc, ica)])
        tris = next_tris

    corners = np.empty((len(tris), 4, 3), dtype=np.float64)
    for k, (a, b, c) in enumerate(tris):
        p0, p1, p2 = verts[a], verts[b], verts[c]
        if np.dot(np.cross(p1 - p0, p2 - p0), (p0 + p1 + p2) / 3.0) < 0.0:
            p1, p2 = p2, p1
        corners[k] = [p0, p1, p2, p2]
    return corners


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

    # Closed-surface Green's identity on unit sphere: +1 interior, 0 exterior.
    sphere_corners = _build_unit_icosphere_triangles(subdivisions=2)
    sphere_geom = ops.precompute_polygons_3d(sphere_corners)
    probe = np.array([[0.15, -0.2, 0.1], [2.5, -1.3, 0.9]], dtype=np.float64)
    ones = np.ones(sphere_geom.count, dtype=np.float64)
    phi_sphere, _ = ops.laplace_polygon_eval(
        probe, sphere_geom, double_density=ones, far_field_ratio=np.inf
    )
    assert np.allclose(phi_sphere, [1.0, 0.0], atol=1e-12)


def test_laplace_polygon_indexed_mesh_col_major_and_validation():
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

    # FP64 assembly cast directly to FP32 outputs.
    d_f32, s_f32 = ops.laplace_polygon_matrices(targets, geom, out_dtype="float32")
    assert d_f32.dtype == np.float32
    assert s_f32.dtype == np.float32
    assert np.allclose(d_f32, d_row.astype(np.float32), rtol=1e-6, atol=1e-7)
    assert np.allclose(s_f32, s_row.astype(np.float32), rtol=1e-6, atol=1e-7)

    # Float32 geometry corners must be rejected per precision contract.
    with pytest.raises(ValueError, match="float64"):
        ops.precompute_polygons_3d(verts.astype(np.float32), indices, n_verts)

    # Non-positive far_field_ratio values must be rejected.
    with pytest.raises(ValueError, match="strictly positive"):
        ops.laplace_polygon_matrices(targets, geom, far_field_ratio=0.0)
    with pytest.raises(ValueError, match="strictly positive"):
        ops.laplace_polygon_matrices(targets, geom, far_field_ratio=-2.0)

    # Negative indices, out-of-bounds indices, and invalid vertex counts must be rejected.
    with pytest.raises(ValueError, match="lie in"):
        ops.precompute_polygons_3d(verts, np.array([[0, -1, 2, 3]], dtype=np.int32))
    with pytest.raises(ValueError, match="lie in"):
        ops.precompute_polygons_3d(verts, np.array([[0, 1, 2, 99]], dtype=np.int32))
    with pytest.raises(ValueError, match="3 or 4"):
        ops.precompute_polygons_3d(verts, indices, np.array([4, 5], dtype=np.int32))

    sigma = np.array([[1.0, -0.5, 2.0], [0.3, 1.2, -0.7]], dtype=np.float64)
    rhs = ops.laplace_polygon_single_matvec(targets, geom, sigma)
    assert np.allclose(rhs, s_row @ sigma, rtol=1e-14, atol=1e-14)


def test_dense_lu_available_or_clean_stub():
    lu = ops.DenseLU("float64")
    assert lu.dtype == "float64"
    assert not lu.is_factorized
    if not tenuon.cusolver_compiled():
        mat = np.eye(4, dtype=np.float64, order="F")
        with pytest.raises(ValueError, match="CUDA"):
            lu.factorize(mat)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype_name", ["float64", "float32"])
@pytest.mark.parametrize("nrhs", [1, 3])
def test_dense_lu_gpu_solve(dtype_name, nrhs):
    # Regression: an (n, 1) F-contiguous rhs is also C-contiguous. DenseLU.solve rejected it.
    if not (tenuon.cusolver_compiled() or tenuon.rocsolver_compiled()):
        pytest.skip("Neither cuSOLVER nor rocSOLVER is compiled")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No PyTorch GPU device available")
    rng = np.random.default_rng(77 + nrhs)
    n = 193
    dt = np.float64 if dtype_name == "float64" else np.float32
    a = (rng.standard_normal((n, n)) / np.sqrt(n) + 4.0 * np.eye(n)).astype(dt)
    b = rng.standard_normal((n, nrhs)).astype(dt)
    # F-contiguous GPU tensors: transpose of a C-contiguous tensor.
    a_g = torch.as_tensor(np.ascontiguousarray(a.T), device="cuda").T
    b_g = torch.as_tensor(np.ascontiguousarray(b.T), device="cuda").T
    lu = ops.DenseLU(dtype_name)
    lu.factorize(a_g)
    assert lu.is_factorized
    lu.solve(b_g)
    torch.cuda.synchronize()
    x = b_g.cpu().numpy().astype(np.float64)
    x_ref = np.linalg.solve(a.astype(np.float64), b.astype(np.float64))
    tol = 1e-12 if dtype_name == "float64" else 1e-5
    assert np.max(np.abs(x - x_ref)) <= tol * max(1.0, float(np.max(np.abs(x_ref))))


def test_laplace_polygon_static_reference_fixture():
    fixture_path = (
        pathlib.Path(__file__).resolve().parent / "fixtures" / "laplace_polygon_reference.npz"
    )
    data = np.load(fixture_path)
    geom = ops.precompute_polygons_3d(data["corners"])

    d_ff, s_ff = ops.laplace_polygon_matrices(
        data["targets"], geom, plane_limit="minus_normal", far_field_ratio=5.0
    )
    assert np.allclose(d_ff, data["ref_double_ff"], rtol=1e-13, atol=1e-14)
    assert np.allclose(s_ff, data["ref_single_ff"], rtol=1e-13, atol=1e-14)

    d_ex, s_ex = ops.laplace_polygon_matrices(
        data["targets"], geom, plane_limit="minus_normal", far_field_ratio=np.inf
    )
    assert np.allclose(d_ex, data["ref_double_exact"], rtol=1e-13, atol=1e-14)
    assert np.allclose(s_ex, data["ref_single_exact"], rtol=1e-13, atol=1e-14)

    rhs = ops.laplace_polygon_single_matvec(
        data["targets"], geom, data["sigma_3"], far_field_ratio=5.0
    )
    assert np.allclose(rhs, data["ref_rhs"], rtol=1e-13, atol=1e-14)

    phi, grad = ops.laplace_polygon_eval(
        data["eval_pts"],
        geom,
        single_density=data["sigma_1"],
        double_density=data["mu_1"],
        far_field_ratio=5.0,
    )
    assert np.allclose(phi, data["ref_phi"], rtol=1e-13, atol=1e-14)
    assert np.allclose(grad, data["ref_grad"], rtol=1e-12, atol=1e-13)


def test_operator_parity_with_ventorum_panel3d():
    p3d = pytest.importorskip("ventorum.panel3d.kernels")

    rng = np.random.default_rng(777)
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

    sigma_6 = rng.normal(size=(panels.shape[0], 6))
    ref_rhs = p3d.source_rhs(targets, panels, sigma_6, far_ratio=5.0)
    tenuon_rhs = ops.laplace_polygon_single_matvec(targets, geom, sigma_6, far_field_ratio=5.0)
    assert np.allclose(tenuon_rhs, ref_rhs, rtol=1e-13, atol=1e-14)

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


@pytest.mark.gpu
def test_laplace_gpu_parity_torch():
    # PyTorch exposes both CUDA and ROCm devices as "cuda".
    if not ({"cuda", "rocm"} & set(tenuon.available_backends())):
        pytest.skip("No GPU backend (CUDA or ROCm) enabled in this build")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No PyTorch GPU device available")

    corners_np = _build_unit_icosphere_triangles(subdivisions=1)
    corners_b_np = corners_np.copy()
    corners_b_np[:, :, 0] += 2.2
    corners_b_np[:, :, 1] *= -1.0
    targets_np = np.array([[0.1, -0.2, 0.05], [3.0, -1.5, 0.8]], dtype=np.float64)
    sigma_np = np.linspace(-1.0, 1.0, corners_np.shape[0] * 6, dtype=np.float64).reshape(-1, 6)

    geom_cpu = ops.precompute_polygons_3d(corners_np)
    geom_b_cpu = ops.precompute_polygons_3d(corners_b_np)
    d_cpu, s_cpu = ops.laplace_polygon_matrices(targets_np, geom_cpu)
    rhs_cpu = ops.laplace_polygon_single_matvec(targets_np, geom_cpu, sigma_np)
    pair_d_cpu, pair_r_cpu = ops.laplace_polygon_pair_system(
        targets_np, geom_cpu, geom_b_cpu, -1.0, sigma_np
    )

    corners_gpu = torch.as_tensor(corners_np, device="cuda")
    corners_b_gpu = torch.as_tensor(corners_b_np, device="cuda")
    targets_gpu = torch.as_tensor(targets_np, device="cuda")
    sigma_gpu = torch.as_tensor(sigma_np, device="cuda")

    geom_gpu = ops.precompute_polygons_3d(corners_gpu)
    geom_b_gpu = ops.precompute_polygons_3d(corners_b_gpu)
    d_gpu, s_gpu = ops.laplace_polygon_matrices(targets_gpu, geom_gpu)
    rhs_gpu = ops.laplace_polygon_single_matvec(targets_gpu, geom_gpu, sigma_gpu)
    pair_d_gpu, pair_r_gpu = ops.laplace_polygon_pair_system(
        targets_gpu, geom_gpu, geom_b_gpu, -1.0, sigma_gpu
    )
    torch.cuda.synchronize()

    assert np.allclose(d_gpu.cpu().numpy(), d_cpu, rtol=1e-12, atol=1e-13)
    assert np.allclose(s_gpu.cpu().numpy(), s_cpu, rtol=1e-12, atol=1e-13)
    assert np.allclose(rhs_gpu.cpu().numpy(), rhs_cpu, rtol=1e-12, atol=1e-13)
    assert np.allclose(pair_d_gpu.cpu().numpy(), pair_d_cpu, rtol=1e-12, atol=1e-13)
    assert np.allclose(pair_r_gpu.cpu().numpy(), pair_r_cpu, rtol=1e-12, atol=1e-13)


@pytest.mark.cuda
def test_cuda_interact_dispatch_parity():
    """Verify CUDA paths that instantiate the shared interact templates."""
    if "cuda" not in tenuon.available_backends():
        pytest.skip("CUDA backend not enabled in this build")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No CUDA GPU available")

    def to_gpu(arr):
        return torch.as_tensor(arr, device="cuda")

    rng = np.random.default_rng(20261220)
    for dtype, tol in ((np.float64, 1e-12), (np.float32, 1e-5)):
        n = 131
        x = rng.standard_normal(n).astype(dtype)
        y = rng.standard_normal(n).astype(dtype)
        z = rng.standard_normal(n).astype(dtype)

        y_cpu = y.copy()
        ops.axpby(2.5, x, -0.75, y_cpu)
        w_cpu = np.empty_like(x)
        ops.axpbypcz(1.25, x, -0.5, y, 0.375, z, 0.125, out=w_cpu)

        x_gpu = to_gpu(x)
        y_gpu = to_gpu(y)
        z_gpu = to_gpu(z)
        y_ax_gpu = y_gpu.clone()
        ops.axpby(2.5, x_gpu, -0.75, y_ax_gpu)
        w_gpu = torch.empty_like(x_gpu)
        ops.axpbypcz(1.25, x_gpu, -0.5, y_gpu, 0.375, z_gpu, 0.125, out=w_gpu)
        torch.cuda.synchronize()
        np.testing.assert_allclose(y_ax_gpu.cpu().numpy(), y_cpu, rtol=tol, atol=tol)
        np.testing.assert_allclose(w_gpu.cpu().numpy(), w_cpu, rtol=tol, atol=tol)

        px = rng.standard_normal((37, 3)).astype(dtype)
        v1 = rng.standard_normal((37, 3)).astype(dtype)
        v2 = rng.standard_normal((37, 3)).astype(dtype)
        px_cpu = px.copy()
        ops.fused_update_vec3(px_cpu, 0.5, v1, -0.25, v2, (0.1, 0.2, 0.3))
        px_gpu = to_gpu(px)
        ops.fused_update_vec3(px_gpu, 0.5, to_gpu(v1), -0.25, to_gpu(v2), (0.1, 0.2, 0.3))
        torch.cuda.synchronize()
        np.testing.assert_allclose(px_gpu.cpu().numpy(), px_cpu, rtol=tol, atol=tol)

        nt, ns = 9, 13
        targets = rng.uniform(-2.0, 2.0, size=(nt, 3)).astype(dtype)
        normals = rng.normal(size=(nt, 3)).astype(dtype)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        seg_a = rng.uniform(-2.0, 2.0, size=(ns, 3)).astype(dtype)
        seg_b = seg_a + rng.uniform(0.2, 0.8, size=(ns, 3)).astype(dtype)
        strength = rng.uniform(-2.0, 2.0, size=(ns,)).astype(dtype)
        ray_dir = rng.normal(size=(ns, 3)).astype(dtype)
        ray_dir /= np.linalg.norm(ray_dir, axis=1, keepdims=True)

        seg_eval_cpu = ops.biot_savart_segment_eval(
            targets, seg_a, seg_b, strength, 0.05, regularization="finite_scully"
        )
        seg_eval_gpu = ops.biot_savart_segment_eval(
            to_gpu(targets), to_gpu(seg_a), to_gpu(seg_b), to_gpu(strength), 0.05,
            regularization="finite_scully",
        )
        seg_mat_cpu = ops.biot_savart_segment_matrix(
            targets, normals, seg_a, seg_b, 0.05, regularization="finite_scully"
        )
        seg_mat_gpu = ops.biot_savart_segment_matrix(
            to_gpu(targets), to_gpu(normals), to_gpu(seg_a), to_gpu(seg_b), 0.05,
            regularization="finite_scully",
        )
        ray_eval_cpu = ops.biot_savart_ray_eval(
            targets, seg_a, ray_dir, strength, 0.05, regularization="algebraic"
        )
        ray_eval_gpu = ops.biot_savart_ray_eval(
            to_gpu(targets), to_gpu(seg_a), to_gpu(ray_dir), to_gpu(strength), 0.05,
            regularization="algebraic",
        )
        ray_mat_cpu = ops.biot_savart_ray_matrix(
            targets, normals, seg_a, ray_dir, 0.05, regularization="algebraic"
        )
        ray_mat_gpu = ops.biot_savart_ray_matrix(
            to_gpu(targets), to_gpu(normals), to_gpu(seg_a), to_gpu(ray_dir), 0.05,
            regularization="algebraic",
        )
        torch.cuda.synchronize()
        for gpu_arr, cpu_arr in (
            (seg_eval_gpu, seg_eval_cpu),
            (seg_mat_gpu, seg_mat_cpu),
            (ray_eval_gpu, ray_eval_cpu),
            (ray_mat_gpu, ray_mat_cpu),
        ):
            np.testing.assert_allclose(gpu_arr.cpu().numpy(), cpu_arr, rtol=tol, atol=tol)

    corners = _build_unit_icosphere_triangles(subdivisions=1)
    tgt = np.array([[0.1, -0.2, 0.05], [3.0, -1.5, 0.8]], dtype=np.float64)
    single = rng.standard_normal(corners.shape[0])
    double = rng.standard_normal(corners.shape[0])
    geom_cpu = ops.precompute_polygons_3d(corners)
    phi_cpu, grad_cpu = ops.laplace_polygon_eval(
        tgt, geom_cpu, single_density=single, double_density=double, far_field_ratio=5.0
    )
    geom_gpu = ops.precompute_polygons_3d(to_gpu(corners))
    phi_gpu, grad_gpu = ops.laplace_polygon_eval(
        to_gpu(tgt), geom_gpu, single_density=to_gpu(single),
        double_density=to_gpu(double), far_field_ratio=5.0,
    )
    torch.cuda.synchronize()
    np.testing.assert_allclose(phi_gpu.cpu().numpy(), phi_cpu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(grad_gpu.cpu().numpy(), grad_cpu, rtol=1e-12, atol=1e-12)


def test_laplace_readonly_inputs_and_num_threads():
    corners = _build_unit_icosphere_triangles(subdivisions=1)
    targets = np.array([[0.1, -0.2, 0.05], [3.0, -1.5, 0.8], [0.5, 0.2, -0.4]], dtype=np.float64)
    sigma = np.linspace(-1.0, 1.0, corners.shape[0] * 3, dtype=np.float64).reshape(-1, 3)
    for arr in (corners, targets, sigma):
        arr.setflags(write=False)

    geom_def = ops.precompute_polygons_3d(corners)
    geom_t1 = ops.precompute_polygons_3d(corners, num_threads=1)
    d_def, s_def = ops.laplace_polygon_matrices(targets, geom_def)
    d_t1, s_t1 = ops.laplace_polygon_matrices(targets, geom_t1, num_threads=1)
    d_t2, s_t2 = ops.laplace_polygon_matrices(targets, geom_def, num_threads=2)
    assert np.array_equal(d_t1, d_def)
    assert np.array_equal(s_t1, s_def)
    assert np.array_equal(d_t2, d_def)
    assert np.array_equal(s_t2, s_def)

    r_def = ops.laplace_polygon_single_matvec(targets, geom_def, sigma)
    r_t1 = ops.laplace_polygon_single_matvec(targets, geom_def, sigma, num_threads=1)
    assert np.array_equal(r_t1, r_def)

    with pytest.raises(ValueError, match="num_threads"):
        ops.laplace_polygon_matrices(targets, geom_def, num_threads=-1)


def test_laplace_polygon_pair_system_standalone():
    corners_a = _build_unit_icosphere_triangles(subdivisions=1)
    corners_b = corners_a.copy()
    corners_b[:, :, 0] += 2.2
    corners_b[:, :, 1] *= -1.0
    targets = np.array(
        [[0.1, -0.2, 0.05], [2.2, 0.1, 0.0], [3.0, -1.5, 0.8], [0.5, 0.2, -0.4]],
        dtype=np.float64,
    )
    rng = np.random.default_rng(123)
    sigma_8 = rng.normal(size=(corners_a.shape[0], 8))
    sigma_1 = rng.normal(size=(corners_a.shape[0],))
    for arr in (corners_a, corners_b, targets, sigma_8, sigma_1):
        arr.setflags(write=False)

    geom_a = ops.precompute_polygons_3d(corners_a)
    geom_b = ops.precompute_polygons_3d(corners_b)
    d_a, s_a = ops.laplace_polygon_matrices(targets, geom_a)
    d_b, s_b = ops.laplace_polygon_matrices(targets, geom_b)

    for scale in (1.0, -1.0):
        c_pair, r_pair = ops.laplace_polygon_pair_system(
            targets, geom_a, geom_b, scale, sigma_8, num_threads=1
        )
        assert np.allclose(c_pair, d_a + scale * d_b, rtol=1e-13, atol=1e-14)
        assert np.allclose(r_pair, (s_a + scale * s_b) @ sigma_8, rtol=1e-12, atol=1e-13)

        c_only, r_none = ops.laplace_polygon_pair_system(
            targets, geom_a, geom_b, scale, None, layout="col_major", out_dtype="float32"
        )
        assert r_none is None
        assert c_only.flags["F_CONTIGUOUS"]
        assert c_only.dtype == np.float32
        assert np.allclose(c_only, (d_a + scale * d_b).astype(np.float32), rtol=1e-6, atol=1e-7)

        c_none, r_only = ops.laplace_polygon_pair_system(
            targets, geom_a, geom_b, scale, sigma_1, want_double=False
        )
        assert c_none is None
        assert r_only.shape == (targets.shape[0],)
        assert np.allclose(r_only, (s_a + scale * s_b) @ sigma_1, rtol=1e-13, atol=1e-14)

    c_single, r_single = ops.laplace_polygon_pair_system(targets, geom_a, None, -1.0, sigma_8)
    assert np.allclose(c_single, d_a, rtol=1e-13, atol=1e-14)
    assert np.allclose(r_single, s_a @ sigma_8, rtol=1e-12, atol=1e-13)

    with pytest.raises(ValueError, match="density must be provided"):
        ops.laplace_polygon_pair_system(
            targets, geom_a, None, 1.0, None, out_rhs=np.empty((4, 2))
        )
    with pytest.raises(ValueError, match="At least one"):
        ops.laplace_polygon_pair_system(targets, geom_a, None, 1.0, None, want_double=False)


def test_laplace_polygon_pair_system_parity_with_ventorum():
    p3d = pytest.importorskip("ventorum.panel3d.kernels")

    rng = np.random.default_rng(2026)
    n_p = 20
    panels_a = np.empty((n_p, 4, 3), dtype=np.float64)
    for k in range(n_p):
        c = rng.uniform(-2.0, 2.0, size=3)
        c[1] = abs(c[1]) + 0.5
        e1 = rng.normal(size=3)
        e1 /= np.linalg.norm(e1)
        e2 = rng.normal(size=3)
        e2 -= np.dot(e2, e1) * e1
        e2 /= np.linalg.norm(e2)
        s1 = rng.uniform(0.15, 0.4)
        s2 = rng.uniform(0.15, 0.4)
        panels_a[k] = [
            c - s1 * e1 - s2 * e2,
            c + s1 * e1 - s2 * e2,
            c + 0.9 * s1 * e1 + s2 * e2,
            c - s1 * e1 + 1.05 * s2 * e2,
        ]
    # Mirror panels across y = 0 with reversed corner ordering for outward normal.
    panels_b = panels_a[:, ::-1, :].copy()
    panels_b[:, :, 1] *= -1.0

    geom_ref = p3d._precompute_geometry(panels_a)
    targets = np.vstack([geom_ref.centroid, rng.uniform(-8.0, 8.0, size=(25, 3))])
    sigma_6 = rng.normal(size=(n_p, 6))

    geom_a = ops.precompute_polygons_3d(panels_a)
    geom_b = ops.precompute_polygons_3d(panels_b)

    for sign in (1.0, -1.0):
        ref_c, ref_r = p3d.pair_system(targets, panels_a, panels_b, sign, sigma_6, far_ratio=5.0)
        got_c, got_r = ops.laplace_polygon_pair_system(
            targets, geom_a, geom_b, sign, sigma_6, far_field_ratio=5.0
        )
        assert np.allclose(got_c, ref_c, rtol=1e-13, atol=1e-14)
        assert np.allclose(got_r, ref_r, rtol=1e-12, atol=1e-13)

        ref_c_only = p3d.doublet_pair_matrix(targets, panels_a, panels_b, sign, far_ratio=5.0)
        got_c_only, _ = ops.laplace_polygon_pair_system(
            targets, geom_a, geom_b, sign, None, far_field_ratio=5.0
        )
        assert np.allclose(got_c_only, ref_c_only, rtol=1e-13, atol=1e-14)

        ref_r_only = p3d.source_pair_rhs(targets, panels_a, panels_b, sign, sigma_6, far_ratio=5.0)
        _, got_r_only = ops.laplace_polygon_pair_system(
            targets, geom_a, geom_b, sign, sigma_6, far_field_ratio=5.0, want_double=False
        )
        assert np.allclose(got_r_only, ref_r_only, rtol=1e-12, atol=1e-13)


def test_avx2_fma3_matches_scalar_subprocess():
    import os
    import subprocess
    import sys

    if not tenuon.cpu_has_avx2():
        pytest.skip("AVX2+FMA3 dispatch not active on this CPU")

    code = """
import sys, numpy as np
import tenuon
from tenuon import ops

rng = np.random.default_rng(2026)
n_p, n_t, n_c = 45, 67, 6
panels_a = np.zeros((n_p, 4, 3), dtype=np.float64)
for k in range(n_p):
    c = np.array([(k % 9) * 0.6, (k // 9) * 0.7, 0.05 * (k % 5)], dtype=np.float64)
    panels_a[k] = [c, c + [0.45, 0.05, 0.0], c + [0.4, 0.42, 0.03], c + [-0.02, 0.38, 0.03]]
panels_b = panels_a[:, ::-1, :].copy()
panels_b[:, :, 2] = -panels_b[:, :, 2] - 1.5
targets = rng.uniform(-1.0, 5.5, size=(n_t, 3))
normals = rng.normal(size=(n_t, 3))
normals /= np.linalg.norm(normals, axis=1, keepdims=True)
sigma = rng.normal(size=(n_p, n_c))

ga = ops.precompute_polygons_3d(panels_a)
gb = ops.precompute_polygons_3d(panels_b)
md, ms = ops.laplace_polygon_matrices(targets, ga, far_field_ratio=3.0)
md_only, ms_none = ops.laplace_polygon_matrices(targets, ga, far_field_ratio=3.0, want_single=False)
md_none, ms_only = ops.laplace_polygon_matrices(targets, ga, far_field_ratio=3.0, want_double=False)
assert ms_none is None and md_none is None
mv = ops.laplace_polygon_single_matvec(targets, ga, sigma, far_field_ratio=3.0)
dmv = ops.laplace_polygon_double_matvec(targets, ga, sigma, far_field_ratio=3.0)
pmv = ops.laplace_polygon_pair_matvec(targets, ga, gb, -1.0, sigma, far_field_ratio=3.0)
pd, pr = ops.laplace_polygon_pair_system(targets, ga, gb, -1.0, sigma, far_field_ratio=3.0)
dsets = ops.laplace_polygon_double_sets(targets, [ga, gb], weights=[1.0, -0.5], far_field_ratio=3.0)
vs = ops.laplace_polygon_velocity_single(targets, ga, far_field_ratio=3.0)
vd = ops.laplace_polygon_velocity_double(targets, ga, far_field_ratio=3.0)
mc = ops.matrix_copy_layout(md, layout="col_major")
ma = ops.matrix_add_layout(md, mc, layout="col_major")

verts = rng.uniform(-2.0, 2.0, size=(33, 4, 3))
ray_dir = np.tile(np.array([1.0, 0.0, 0.05], dtype=np.float64), (33, 1))
ray_dir /= np.linalg.norm(ray_dir, axis=1, keepdims=True)
rc2 = rng.uniform(1e-4, 1e-2, size=33)
strength = rng.normal(size=33)
ev = ops.biot_savart_open_polyline_eval(targets, verts, ray_dir=ray_dir, strength=strength, rc2=rc2)
mat = ops.biot_savart_open_polyline_matrix(targets, normals, verts, ray_dir=ray_dir, rc2=rc2)
ten = ops.biot_savart_open_polyline_tensor(targets, verts, ray_dir=ray_dir, rc2=rc2)

lc = rng.uniform(-2.0, 2.0, size=(25, 4, 3))
lw = rng.normal(size=25)
lrc2 = rng.uniform(1e-4, 1e-2, size=25)
cl_ev = ops.biot_savart_closed_loop_eval(targets, lc, weight=lw, rc2=lrc2)
cl_mat = ops.biot_savart_closed_loop_matrix(targets, normals, lc, rc2=lrc2)
cl_ten = ops.biot_savart_closed_loop_tensor(targets, lc, rc2=lrc2)
pp = rng.uniform(-2.0, 2.0, size=(6, 4, 3))
pidx = np.array([0, 1, 2, 3, 4, 5, 0, 2], dtype=np.int64)
pdir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
pw = rng.normal(size=8)
prc2 = rng.uniform(1e-4, 1e-2, size=8)
pd_ev = ops.biot_savart_polyline_diff_eval(targets, pp, pidx, pdir, weight=pw, rc2=prc2)
pd_ten = ops.biot_savart_polyline_diff_tensor(targets, pp, pidx, pdir, rc2=prc2)

vns = 19
vsa = rng.uniform(-2.0, 2.0, size=(vns, 3))
vsb = rng.uniform(-2.0, 2.0, size=(vns, 3))
vna = rng.uniform(-2.0, 2.0, size=(vns, 3))
vnb = rng.uniform(-2.0, 2.0, size=(vns, 3))
vea = rng.uniform(-2.0, 2.0, size=(vns, 3))
veb = rng.uniform(-2.0, 2.0, size=(vns, 3))
vca = rng.uniform(-2.0, 2.0, size=(vns, 3))
vcb = rng.uniform(-2.0, 2.0, size=(vns, 3))
vrd = rng.normal(size=(vns, 3))
vrd /= np.linalg.norm(vrd, axis=1, keepdims=True)
vrc2 = rng.uniform(5e-3, 5e-2, size=vns)
vtrc2 = rng.uniform(5e-3, 5e-2, size=n_t)
vw = rng.normal(size=vns)
vsg = (np.arange(vns) % 2).astype(np.int64)
vtg = (np.arange(n_t) % 2).astype(np.int64)
vnf = (np.arange(vns) % 3 != 0).astype(np.int8)
vcn = np.zeros(vns, dtype=np.int8)
vcn[1:-1:4] = 1
vcidx = (np.arange(vns) % 7).astype(np.int64)
vadj = rng.normal(size=(n_t, 7))
vf_m = ops.biot_savart_open_polyline_masked_forward(
    targets, vsa, vsb, vea, veb, vrd, vrc2, target_vec=normals, target_rc2=vtrc2,
    src_group=vsg, target_group=vtg, weight=vw, col_index=vcidx, n_cols=7,
    node_a=vna, node_b=vnb, node_flags=vnf, chain_end_a=vca, chain_end_b=vcb, chain_next=vcn,
    matrix_mode=True, use_cross_group=True,
)
vf_e = ops.biot_savart_open_polyline_masked_forward(
    targets, vsa, vsb, vea, veb, vrd, vrc2, target_rc2=vtrc2,
    src_group=vsg, target_group=vtg, weight=vw,
    node_a=vna, node_b=vnb, node_flags=vnf, chain_end_a=vca, chain_end_b=vcb, chain_next=vcn,
    matrix_mode=False, use_cross_group=True,
)
vg_plain = ops.biot_savart_open_polyline_vjp(
    targets, normals, vsa, vsb, vea, veb, vrd, vrc2, target_rc2=vtrc2,
    src_group=vsg, target_group=vtg, weight=vw, col_index=vcidx, adj_matrix=vadj,
    use_cross_group=True,
)
vg_chain = ops.biot_savart_open_polyline_vjp(
    targets, normals, vsa, vsb, vea, veb, vrd, vrc2, target_rc2=vtrc2,
    src_group=vsg, target_group=vtg, weight=vw, col_index=vcidx, adj_matrix=vadj,
    node_a=vna, node_b=vnb, node_flags=vnf, chain_end_a=vca, chain_end_b=vcb, chain_next=vcn,
    use_cross_group=True,
)
vg_2d = ops.biot_savart_2d_proj_vjp(
    targets, normals, vsa, vw, np.array([0.0, 1.0, 0.0]), np.ascontiguousarray(vadj[:, 0]), rc2=vrc2,
    src_group=vsg, target_group=vtg, target_rc2=vtrc2, use_cross_group=True,
)

np.savez(
    sys.argv[1],
    avx2=np.array([int(tenuon.cpu_has_avx2())]),
    md=md, ms=ms, md_only=md_only, ms_only=ms_only, mv=mv, dmv=dmv, pmv=pmv, pd=pd, pr=pr, dsets=dsets, vs=vs, vd=vd, mc=mc, ma=ma,
    ev=ev, mat=mat, ten=ten, cl_ev=cl_ev, cl_mat=cl_mat, cl_ten=cl_ten,
    pd_ev=pd_ev, pd_ten=pd_ten, vf_m=vf_m, vf_e=vf_e,
    vg_pt=vg_plain[0], vg_pa=vg_plain[3], vg_pw=vg_plain[9],
    vg_ct=vg_chain[0], vg_ca=vg_chain[3], vg_ck=vg_chain[10], vg_cc=vg_chain[12],
    vg_2t=vg_2d[0], vg_2s=vg_2d[3], vg_2w=vg_2d[4], vg_2a=vg_2d[6],
)
"""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        f_avx = Path(tmp) / "avx.npz"
        f_scl = Path(tmp) / "scl.npz"
        env_avx = os.environ.copy()
        env_avx.pop("TENUON_DISABLE_AVX2", None)
        env_scl = os.environ.copy()
        env_scl["TENUON_DISABLE_AVX2"] = "1"
        subprocess.run([sys.executable, "-c", code, str(f_avx)], env=env_avx, check=True)
        subprocess.run([sys.executable, "-c", code, str(f_scl)], env=env_scl, check=True)
        with np.load(f_avx) as a, np.load(f_scl) as s:
            assert int(a["avx2"][0]) == 1
            assert int(s["avx2"][0]) == 0
            for key in (
                "md", "ms", "md_only", "ms_only", "mv", "dmv", "pmv", "pd", "pr", "dsets", "vs", "vd", "mc", "ma",
                "ev", "mat", "ten", "cl_ev", "cl_mat", "cl_ten", "pd_ev", "pd_ten",
                "vf_m", "vf_e", "vg_pt", "vg_pa", "vg_pw", "vg_ct", "vg_ca",
                "vg_ck", "vg_cc", "vg_2t", "vg_2s", "vg_2w", "vg_2a",
            ):
                assert np.allclose(a[key], s[key], rtol=1e-13, atol=1e-14), f"mismatch on {key}"


def test_double_sets_velocities_and_matrix_layout():
    rng = np.random.default_rng(314)
    n_p = 18
    panels_a = np.empty((n_p, 4, 3), dtype=np.float64)
    for k in range(n_p):
        c = rng.uniform(-1.5, 1.5, size=3)
        c[1] = abs(c[1]) + 0.4
        e1 = rng.normal(size=3)
        e1 /= np.linalg.norm(e1)
        e2 = rng.normal(size=3)
        e2 -= np.dot(e2, e1) * e1
        e2 /= np.linalg.norm(e2)
        s1 = rng.uniform(0.15, 0.35)
        s2 = rng.uniform(0.15, 0.35)
        p0 = c - s1 * e1 - s2 * e2
        p1 = c + s1 * e1 - s2 * e2
        p2 = c + 0.9 * s1 * e1 + s2 * e2
        p3 = p2 if (k % 3 == 2) else (c - s1 * e1 + s2 * e2)
        panels_a[k] = [p0, p1, p2, p3]
    panels_b = panels_a[:, ::-1, :].copy()
    panels_b[:, :, 1] *= -1.0
    panels_c = panels_a[:, ::-1, :].copy()
    panels_c[:, :, 2] = -panels_c[:, :, 2] - 2.0
    panels_d = panels_b[:, ::-1, :].copy()
    panels_d[:, :, 2] = -panels_d[:, :, 2] - 2.0

    geoms = [ops.precompute_polygons_3d(p) for p in (panels_a, panels_b, panels_c, panels_d)]
    targets = rng.uniform(-4.0, 4.0, size=(27, 3))
    targets.setflags(write=False)

    d_mats = [ops.laplace_polygon_matrices(targets, g, far_field_ratio=4.0)[0] for g in geoms]
    got_4 = ops.laplace_polygon_double_sets(targets, geoms, far_field_ratio=4.0)
    assert np.allclose(got_4, sum(d_mats), rtol=1e-13, atol=1e-14)
    w = np.array([1.0, -0.5, 0.25, 2.0], dtype=np.float64)
    got_w = ops.laplace_polygon_double_sets(
        targets, geoms, weights=w, far_field_ratio=4.0, layout="col_major", num_threads=2
    )
    assert got_w.flags["F_CONTIGUOUS"]
    expected_w = sum(wi * di for wi, di in zip(w, d_mats))
    assert np.allclose(got_w, expected_w, rtol=1e-13, atol=1e-14)

    vs = ops.laplace_polygon_velocity_single(targets, geoms[0], far_field_ratio=4.0, num_threads=2)
    vd = ops.laplace_polygon_velocity_double(targets, geoms[0], far_field_ratio=4.0, num_threads=2)
    assert vs.shape == (targets.shape[0], n_p, 3)
    assert vd.shape == (targets.shape[0], n_p, 3)

    sigma = rng.normal(size=(n_p,))
    mu = rng.normal(size=(n_p,))
    _, grad_ref = ops.laplace_polygon_eval(
        targets, geoms[0], single_density=sigma, double_density=mu, far_field_ratio=4.0
    )
    grad_got = np.einsum("ijk,j->ik", vs, sigma) + np.einsum("ijk,j->ik", vd, mu)
    assert np.allclose(grad_got, grad_ref, rtol=1e-12, atol=1e-13)

    # Bit-exact layout copy and add across all layout combinations and dtypes.
    for dt in (np.float32, np.float64):
        a_c = rng.normal(size=(73, 131)).astype(dt)
        b_c = rng.normal(size=(73, 131)).astype(dt)
        a_f = np.asfortranarray(a_c)
        b_f = np.asfortranarray(b_c)
        a_c.setflags(write=False)
        b_c.setflags(write=False)
        a_f.setflags(write=False)
        b_f.setflags(write=False)
        for src in (a_c, a_f):
            for lay, exp_f in (("col_major", True), ("row_major", False)):
                cp = ops.matrix_copy_layout(src, layout=lay, num_threads=2)
                assert cp.flags["F_CONTIGUOUS"] == exp_f
                assert np.array_equal(cp, a_c)
                for b in (b_c, b_f):
                    ad = ops.matrix_add_layout(src, b, layout=lay, num_threads=2)
                    assert ad.flags["F_CONTIGUOUS"] == exp_f
                    assert np.array_equal(ad, a_c + b_c)


def test_double_sets_velocities_layout_parity_with_ventorum():
    p3d = pytest.importorskip("ventorum.panel3d.kernels")
    p3d_nb = pytest.importorskip("ventorum.panel3d.kernels_numba")

    rng = np.random.default_rng(4242)
    n_p = 16
    panels_a = np.empty((n_p, 4, 3), dtype=np.float64)
    for k in range(n_p):
        c = rng.uniform(-1.5, 1.5, size=3)
        c[1] = abs(c[1]) + 0.5
        e1 = rng.normal(size=3)
        e1 /= np.linalg.norm(e1)
        e2 = rng.normal(size=3)
        e2 -= np.dot(e2, e1) * e1
        e2 /= np.linalg.norm(e2)
        s1, s2 = rng.uniform(0.15, 0.35, size=2)
        panels_a[k] = [
            c - s1 * e1 - s2 * e2,
            c + s1 * e1 - s2 * e2,
            c + 0.9 * s1 * e1 + s2 * e2,
            c - s1 * e1 + 1.05 * s2 * e2,
        ]
    panels_b = panels_a[:, ::-1, :].copy()
    panels_b[:, :, 1] *= -1.0
    panels_c = panels_a[:, ::-1, :].copy()
    panels_c[:, :, 2] = -panels_c[:, :, 2] - 2.0
    panels_d = panels_b[:, ::-1, :].copy()
    panels_d[:, :, 2] = -panels_d[:, :, 2] - 2.0
    sets = [panels_a, panels_b, panels_c, panels_d]
    geoms = [ops.precompute_polygons_3d(p) for p in sets]
    targets = rng.uniform(-5.0, 5.0, size=(24, 3))

    ref_ds = p3d_nb.doublet_pair_sets_numba(targets, sets, far_ratio=5.0)
    got_ds = ops.laplace_polygon_double_sets(targets, geoms, far_field_ratio=5.0)
    assert np.allclose(got_ds, ref_ds, rtol=1e-13, atol=1e-14)

    for fr in (5.0, np.inf):
        ref_vs = p3d.source_velocity(targets, panels_a, far_ratio=fr)
        got_vs = ops.laplace_polygon_velocity_single(targets, geoms[0], far_field_ratio=fr)
        assert np.allclose(got_vs, ref_vs, rtol=1e-12, atol=1e-13)

        ref_vd = p3d.doublet_velocity(targets, panels_a, far_ratio=fr)
        got_vd = ops.laplace_polygon_velocity_double(targets, geoms[0], far_field_ratio=fr)
        assert np.allclose(got_vd, ref_vd, rtol=1e-12, atol=1e-13)

    a = rng.normal(size=(65, 97))
    b = rng.normal(size=(65, 97))
    assert np.array_equal(ops.matrix_copy_layout(a, layout="col_major"), p3d_nb.copy_to_fortran_numba(a))
    assert np.array_equal(ops.matrix_add_layout(a, b, layout="col_major"), p3d_nb.add_to_fortran_numba(a, b))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_laplace_line_singularity_eval_parity_and_edges(dtype):
    rng = np.random.default_rng(707)
    nt, ns = 37, 23
    targets = rng.uniform(-2.0, 2.0, size=(nt, 3)).astype(dtype)
    sources = rng.uniform(-1.5, 1.5, size=(ns, 3)).astype(dtype)
    # Shift targets away from sources to avoid accidental exact coincidence.
    targets[:, 2] += dtype(3.0)
    monopole = rng.normal(size=(ns,)).astype(dtype)
    dipole = rng.normal(size=(ns, 3)).astype(dtype)

    delta = targets[:, None, :].astype(np.float64) - sources[None, :, :].astype(np.float64)
    r2 = np.einsum("ijk,ijk->ij", delta, delta)
    radial = monopole[None, :].astype(np.float64) - 3.0 * np.einsum(
        "ijk,jk->ij", delta, dipole.astype(np.float64)
    ) / r2
    ref = np.sum(
        (radial[:, :, None] * delta + dipole[None, :, :].astype(np.float64))
        / (r2 * np.sqrt(r2))[:, :, None],
        axis=1,
    ) / (4.0 * np.pi)

    got = ops.laplace_line_singularity_eval(targets, sources, monopole, dipole)
    assert got.dtype == dtype
    assert got.shape == (nt, 3)
    rtol = 1e-12 if dtype == np.float64 else 1e-5
    atol = 1e-13 if dtype == np.float64 else 1e-6
    assert np.allclose(got, ref.astype(dtype), rtol=rtol, atol=atol)

    # Preallocated output path.
    out = np.empty_like(targets)
    res = ops.laplace_line_singularity_eval(targets, sources, monopole, dipole, out=out, num_threads=2)
    assert res is out
    assert np.allclose(out, ref.astype(dtype), rtol=rtol, atol=atol)

    # Coincident singularity raises ValueError on CPU.
    bad_targets = targets.copy()
    bad_targets[5] = sources[3]
    with pytest.raises(ValueError, match="coincides"):
        ops.laplace_line_singularity_eval(bad_targets, sources, monopole, dipole)

    # Empty edge cases (N_t = 0 and N_s = 0).
    empty_t = np.empty((0, 3), dtype=dtype)
    empty_out = ops.laplace_line_singularity_eval(empty_t, sources, monopole, dipole)
    assert empty_out.shape == (0, 3)
    assert empty_out.dtype == dtype

    empty_s = np.empty((0, 3), dtype=dtype)
    empty_m = np.empty((0,), dtype=dtype)
    zero_out = ops.laplace_line_singularity_eval(targets, empty_s, empty_m, empty_s)
    assert zero_out.shape == (nt, 3)
    assert zero_out.dtype == dtype
    assert np.all(zero_out == 0)


def test_laplace_polygon_double_and_pair_matvec_and_selective_matrices():
    rng = np.random.default_rng(20261226)
    corners_a = _build_unit_icosphere_triangles(subdivisions=1)
    corners_b = corners_a.copy()
    corners_b[:, :, 0] += 2.2
    corners_b[:, :, 1] *= -1.0
    n_p = corners_a.shape[0]
    targets = np.vstack(
        [
            corners_a[:6].mean(axis=1),
            np.array([[0.1, -0.2, 0.05], [2.2, 0.1, 0.0], [8.5, -6.2, 4.1]], dtype=np.float64),
            rng.uniform(-4.0, 4.0, size=(24, 3)),
        ]
    )
    mu_1 = rng.normal(size=(n_p,))
    mu_3 = rng.normal(size=(n_p, 3))
    mu_8 = rng.normal(size=(n_p, 8))
    for arr in (corners_a, corners_b, targets, mu_1, mu_3, mu_8):
        arr.setflags(write=False)

    geom_a = ops.precompute_polygons_3d(corners_a)
    geom_b = ops.precompute_polygons_3d(corners_b)

    def _rel(got: np.ndarray, ref: np.ndarray) -> float:
        return float(np.max(np.abs(got - ref)) / max(float(np.max(np.abs(ref))), 1.0))

    assert "laplace_polygon_double_matvec" in ops.__all__
    assert "laplace_polygon_pair_matvec" in ops.__all__

    for ff_order in ("quadrupole", "monopole"):
        c_a, b_a = ops.laplace_polygon_matrices(
            targets, geom_a, far_field_ratio=3.0, far_field_mode=ff_order
        )
        c_b, _ = ops.laplace_polygon_matrices(
            targets, geom_b, far_field_ratio=3.0, far_field_mode=ff_order
        )

        # Selective matrix outputs.
        c_none, b_only = ops.laplace_polygon_matrices(
            targets, geom_a, far_field_ratio=3.0, far_field_mode=ff_order, want_double=False
        )
        assert c_none is None
        assert b_only is not None
        assert np.allclose(b_only, b_a, rtol=1e-13, atol=1e-14)

        c_only, b_none = ops.laplace_polygon_matrices(
            targets, geom_a, far_field_ratio=3.0, far_field_mode=ff_order, want_single=False
        )
        assert b_none is None
        assert c_only is not None
        assert np.allclose(c_only, c_a, rtol=1e-13, atol=1e-14)

        # Single-layer matvec sanity check plus double-layer matvec parity (1D, 3-col, 8-col).
        for mu in (mu_1, mu_3, mu_8):
            ref_d = c_a @ mu
            got_d = ops.laplace_polygon_double_matvec(
                targets, geom_a, mu, far_field_ratio=3.0, far_field_mode=ff_order
            )
            assert got_d.shape == ref_d.shape
            assert _rel(got_d, ref_d) <= 1.0e-12

            for scale in (1.5, -0.75):
                ref_p = (c_a + scale * c_b) @ mu
                got_p = ops.laplace_polygon_pair_matvec(
                    targets, geom_a, geom_b, scale, mu,
                    far_field_ratio=3.0, far_field_mode=ff_order,
                )
                assert got_p.shape == ref_p.shape
                assert _rel(got_p, ref_p) <= 1.0e-12

        # Preallocated output path and geom_b=None.
        out_buf = np.empty((targets.shape[0], 3), dtype=np.float64)
        ret = ops.laplace_polygon_double_matvec(
            targets, geom_a, mu_3, far_field_ratio=3.0, far_field_mode=ff_order, out=out_buf
        )
        assert ret is out_buf
        assert _rel(out_buf, c_a @ mu_3) <= 1.0e-12

        out_pair = np.empty((targets.shape[0],), dtype=np.float64)
        ret_p = ops.laplace_polygon_pair_matvec(
            targets, geom_a, None, -2.0, mu_1,
            far_field_ratio=3.0, far_field_mode=ff_order, out=out_pair,
        )
        assert ret_p is out_pair
        assert _rel(out_pair, c_a @ mu_1) <= 1.0e-12

    # Legacy alias far_field_order works and rejects conflicts with far_field_mode.
    ref_mono = ops.laplace_polygon_double_matvec(
        targets, geom_a, mu_1, far_field_ratio=3.0, far_field_mode="monopole"
    )
    alias_mono = ops.laplace_polygon_double_matvec(
        targets, geom_a, mu_1, far_field_ratio=3.0, far_field_order="monopole"
    )
    assert np.array_equal(alias_mono, ref_mono)
    alias_pair = ops.laplace_polygon_pair_matvec(
        targets, geom_a, geom_b, -0.5, mu_1, far_field_ratio=3.0, far_field_order="monopole"
    )
    ref_pair = ops.laplace_polygon_pair_matvec(
        targets, geom_a, geom_b, -0.5, mu_1, far_field_ratio=3.0, far_field_mode="monopole"
    )
    assert np.array_equal(alias_pair, ref_pair)
    with pytest.raises(ValueError, match="Conflicting"):
        ops.laplace_polygon_double_matvec(
            targets, geom_a, mu_1,
            far_field_ratio=3.0, far_field_mode="quadrupole", far_field_order="monopole",
        )
    with pytest.raises(ValueError, match="Conflicting"):
        ops.laplace_polygon_pair_matvec(
            targets, geom_a, geom_b, -0.5, mu_1,
            far_field_ratio=3.0, far_field_mode="monopole", far_field_order="quadrupole",
        )

    # Selective matrix validation errors.
    with pytest.raises(ValueError, match="At least one"):
        ops.laplace_polygon_matrices(targets, geom_a, want_double=False, want_single=False)
    dummy = np.empty((targets.shape[0], n_p), dtype=np.float64)
    with pytest.raises(ValueError, match="out_double"):
        ops.laplace_polygon_matrices(targets, geom_a, want_double=False, out_double=dummy)
    with pytest.raises(ValueError, match="out_single"):
        ops.laplace_polygon_matrices(targets, geom_a, want_single=False, out_single=dummy)

    # Col-major selective outputs match full call.
    c_col, b_col = ops.laplace_polygon_matrices(targets, geom_a, layout="col_major")
    _, b_col_only = ops.laplace_polygon_matrices(
        targets, geom_a, layout="col_major", want_double=False
    )
    c_col_only, _ = ops.laplace_polygon_matrices(
        targets, geom_a, layout="col_major", want_single=False
    )
    assert b_col_only.flags["F_CONTIGUOUS"]
    assert c_col_only.flags["F_CONTIGUOUS"]
    assert np.allclose(b_col_only, b_col, rtol=1e-13, atol=1e-14)
    assert np.allclose(c_col_only, c_col, rtol=1e-13, atol=1e-14)

    # Bitwise thread-count invariance with force_parallel(True).
    with tenuon.force_parallel(True):
        d1 = ops.laplace_polygon_double_matvec(targets, geom_a, mu_3, far_field_ratio=3.0, num_threads=1)
        d4 = ops.laplace_polygon_double_matvec(targets, geom_a, mu_3, far_field_ratio=3.0, num_threads=4)
        assert np.array_equal(d1, d4)

        p1 = ops.laplace_polygon_pair_matvec(
            targets, geom_a, geom_b, -0.75, mu_3, far_field_ratio=3.0, num_threads=1
        )
        p4 = ops.laplace_polygon_pair_matvec(
            targets, geom_a, geom_b, -0.75, mu_3, far_field_ratio=3.0, num_threads=4
        )
        assert np.array_equal(p1, p4)
