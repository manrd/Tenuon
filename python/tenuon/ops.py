"""Domain-neutral mathematical operators for Tenuon."""

from __future__ import annotations

import numpy as np

from tenuon import _tenuon
from tenuon._tenuon import Polygon3DGeom

__all__ = [
    "Polygon3DGeom",
    "axpby",
    "axpbypcz",
    "biot_savart_ray_eval",
    "biot_savart_ray_matrix",
    "biot_savart_segment_eval",
    "biot_savart_segment_matrix",
    "fused_update_vec3",
    "laplace_polygon_eval",
    "laplace_polygon_matrices",
    "laplace_polygon_single_matvec",
    "precompute_polygons_3d",
]


def _alloc_like(ref, shape: tuple[int, ...], *, order: str = "C"):
    """Allocate an uninitialized array matching the device and dtype of *ref*."""
    if isinstance(ref, np.ndarray):
        return np.empty(shape, dtype=ref.dtype, order=order)
    if isinstance(ref, _tenuon.DeviceBuffer):
        if order != "C":
            raise ValueError("DeviceBuffer output allocation currently supports C order only.")
        return _tenuon.DeviceBuffer(list(shape), dtype=ref.dtype, backend=ref.backend)
    if hasattr(ref, "new_empty"):
        # PyTorch tensor (CPU or CUDA)
        if order == "F" and len(shape) == 2:
            return ref.new_empty((shape[1], shape[0])).transpose(0, 1)
        return ref.new_empty(shape)
    if hasattr(ref, "__cuda_array_interface__"):
        # CuPy or compatible CUDA array
        import cupy as cp

        return cp.empty(shape, dtype=ref.dtype, order=order)
    return np.empty(shape, dtype=np.asarray(ref).dtype, order=order)


def _split_reg_radius(reg_radius):
    """Split scalar or 1D array regularization radius into (array_or_None, scalar)."""
    if np.ndim(reg_radius) == 0:
        return None, float(reg_radius)
    return reg_radius, 0.0


def biot_savart_segment_eval(
    targets,
    seg_a,
    seg_b,
    strength,
    reg_radius=0.0,
    *,
    regularization: str = "finite_scully",
    out=None,
    stream=None,
):
    """Evaluate regularized Biot-Savart velocity sums from finite segments.

    Parameters
    ----------
    targets : array_like
        Target point coordinates, shape ``(N_t, 3)``, C-contiguous.
    seg_a, seg_b : array_like
        Segment start and end coordinates, shape ``(N_s, 3)``, C-contiguous.
    strength : array_like
        Scalar strength per segment, shape ``(N_s,)``, C-contiguous.
    reg_radius : float or array_like, default=0.0
        Smoothing core radius (scalar or shape ``(N_s,)``).
    regularization : str, default="finite_scully"
        Regularization model: ``"finite_scully"``, ``"algebraic"``, or ``"cutoff"``.
    out : array_like or None, optional
        Preallocated output array of shape ``(N_t, 3)``.
    stream : Stream or None, optional
        Explicit execution stream.

    Returns
    -------
    array_like
        Evaluated vector field of shape ``(N_t, 3)``.
    """
    if out is None:
        out = _alloc_like(targets, (int(targets.shape[0]), 3))
    reg_arr, reg_scalar = _split_reg_radius(reg_radius)
    _tenuon.biot_savart_segment_eval_into(
        targets, seg_a, seg_b, strength, reg_arr, reg_scalar, out, regularization, stream
    )
    return out


def biot_savart_segment_matrix(
    targets,
    normals,
    seg_a,
    seg_b,
    reg_radius=0.0,
    *,
    regularization: str = "finite_scully",
    layout: str = "row_major",
    out=None,
    stream=None,
):
    """Assemble normal-projected Biot-Savart influence matrix for finite segments.

    Parameters
    ----------
    targets, normals : array_like
        Target coordinates and unit projection vectors, shape ``(N_t, 3)``.
    seg_a, seg_b : array_like
        Segment start and end coordinates, shape ``(N_s, 3)``.
    reg_radius : float or array_like, default=0.0
        Smoothing core radius (scalar or shape ``(N_s,)``).
    regularization : str, default="finite_scully"
        Regularization model: ``"finite_scully"``, ``"algebraic"``, or ``"cutoff"``.
    layout : str, default="row_major"
        Output matrix layout when *out* is None: ``"row_major"`` or ``"col_major"``.
    out : array_like or None, optional
        Preallocated output matrix of shape ``(N_t, N_s)``.
    stream : Stream or None, optional
        Explicit execution stream.

    Returns
    -------
    array_like
        Normal-projected matrix of shape ``(N_t, N_s)``.
    """
    if out is None:
        if layout not in ("row_major", "col_major"):
            raise ValueError(f"Unknown layout {layout!r}; expected 'row_major' or 'col_major'.")
        order = "C" if layout == "row_major" else "F"
        out = _alloc_like(targets, (int(targets.shape[0]), int(seg_a.shape[0])), order=order)
    reg_arr, reg_scalar = _split_reg_radius(reg_radius)
    _tenuon.biot_savart_segment_matrix_into(
        targets, normals, seg_a, seg_b, reg_arr, reg_scalar, out, regularization, stream
    )
    return out


def biot_savart_ray_eval(
    targets,
    origin,
    direction,
    strength,
    reg_radius=0.0,
    *,
    regularization: str = "finite_scully",
    out=None,
    stream=None,
):
    """Evaluate regularized Biot-Savart velocity sums from semi-infinite rays.

    Parameters
    ----------
    targets : array_like
        Target coordinates, shape ``(N_t, 3)``.
    origin, direction : array_like
        Ray start coordinates and unit directions, shape ``(N_s, 3)``.
    strength : array_like
        Scalar strength per ray, shape ``(N_s,)``.
    reg_radius : float or array_like, default=0.0
        Smoothing core radius (scalar or shape ``(N_s,)``).
    regularization : str, default="finite_scully"
        Regularization model: ``"finite_scully"`` or ``"algebraic"``.
    out : array_like or None, optional
        Preallocated output array of shape ``(N_t, 3)``.
    stream : Stream or None, optional
        Explicit execution stream.

    Returns
    -------
    array_like
        Evaluated vector field of shape ``(N_t, 3)``.
    """
    if out is None:
        out = _alloc_like(targets, (int(targets.shape[0]), 3))
    reg_arr, reg_scalar = _split_reg_radius(reg_radius)
    _tenuon.biot_savart_ray_eval_into(
        targets, origin, direction, strength, reg_arr, reg_scalar, out, regularization, stream
    )
    return out


def biot_savart_ray_matrix(
    targets,
    normals,
    origin,
    direction,
    reg_radius=0.0,
    *,
    regularization: str = "finite_scully",
    layout: str = "row_major",
    out=None,
    stream=None,
):
    """Assemble normal-projected Biot-Savart influence matrix for semi-infinite rays.

    Parameters
    ----------
    targets, normals : array_like
        Target coordinates and unit projection vectors, shape ``(N_t, 3)``.
    origin, direction : array_like
        Ray start coordinates and unit directions, shape ``(N_s, 3)``.
    reg_radius : float or array_like, default=0.0
        Smoothing core radius (scalar or shape ``(N_s,)``).
    regularization : str, default="finite_scully"
        Regularization model: ``"finite_scully"`` or ``"algebraic"``.
    layout : str, default="row_major"
        Output matrix layout when *out* is None: ``"row_major"`` or ``"col_major"``.
    out : array_like or None, optional
        Preallocated output matrix of shape ``(N_t, N_s)``.
    stream : Stream or None, optional
        Explicit execution stream.

    Returns
    -------
    array_like
        Normal-projected matrix of shape ``(N_t, N_s)``.
    """
    if out is None:
        if layout not in ("row_major", "col_major"):
            raise ValueError(f"Unknown layout {layout!r}; expected 'row_major' or 'col_major'.")
        order = "C" if layout == "row_major" else "F"
        out = _alloc_like(targets, (int(targets.shape[0]), int(origin.shape[0])), order=order)
    reg_arr, reg_scalar = _split_reg_radius(reg_radius)
    _tenuon.biot_savart_ray_matrix_into(
        targets, normals, origin, direction, reg_arr, reg_scalar, out, regularization, stream
    )
    return out


def axpby(alpha: float, x, beta: float, y, *, stream=None):
    """Update ``y <- alpha * x + beta * y`` in place.

    Parameters
    ----------
    alpha, beta : float
        Scalar multipliers.
    x, y : array_like
        Contiguous arrays of identical size and dtype.
    stream : Stream or None, optional
        Explicit execution stream.

    Returns
    -------
    array_like
        The updated *y* array.
    """
    _tenuon.axpby(float(alpha), x, float(beta), y, stream)
    return y


def axpbypcz(
    alpha: float,
    x,
    beta: float,
    y,
    gamma: float,
    z,
    delta: float = 0.0,
    *,
    out=None,
    stream=None,
):
    """Compute ``w <- alpha * x + beta * y + gamma * z + delta``.

    Parameters
    ----------
    alpha, beta, gamma, delta : float
        Scalar coefficients.
    x, y, z : array_like
        Contiguous input arrays of identical shape and dtype.
    out : array_like or None, optional
        Preallocated output array.
    stream : Stream or None, optional
        Explicit execution stream.

    Returns
    -------
    array_like
        Output array *w*.
    """
    if out is None:
        out = _alloc_like(x, tuple(x.shape))
    _tenuon.axpbypcz(float(alpha), x, float(beta), y, float(gamma), z, float(delta), out, stream)
    return out


def fused_update_vec3(
    x,
    c1: float,
    v1,
    c2: float,
    v2,
    c0: tuple[float, float, float] = (0.0, 0.0, 0.0),
    *,
    stream=None,
):
    """Update ``x <- x + c1 * v1 + c2 * v2 + c0`` in place on ``(N, 3)`` arrays.

    Parameters
    ----------
    x, v1, v2 : array_like
        Contiguous ``(N, 3)`` arrays.
    c1, c2 : float
        Scalar weights for *v1* and *v2*.
    c0 : tuple of 3 floats, default=(0.0, 0.0, 0.0)
        Constant 3-vector offset.
    stream : Stream or None, optional
        Explicit execution stream.

    Returns
    -------
    array_like
        The updated *x* array.
    """
    _tenuon.fused_update_vec3(
        x,
        float(c1),
        v1,
        float(c2),
        v2,
        (float(c0[0]), float(c0[1]), float(c0[2])),
        stream,
    )
    return x


def precompute_polygons_3d(
    vertices,
    indices=None,
    n_verts=None,
    *,
    stream=None,
) -> Polygon3DGeom:
    """Precompute planar 3D polygon geometry for Laplace layer-potential operators.

    Accepts either direct corner coordinates of shape ``(M, 4, 3)`` (triangles
    with corner 3 equal to corner 2), or indexed vertex coordinates ``(V, 3)``
    with polygon vertex indices ``(M, 3)`` or ``(M, 4)``.

    Parameters
    ----------
    vertices : array_like
        Either direct polygon corners of shape ``(M, 4, 3)`` when *indices* is
        None, or shared vertex coordinates of shape ``(V, 3)``.
    indices : array_like or None, optional
        Integer polygon vertex indices of shape ``(M, 3)`` or ``(M, 4)``.
    n_verts : array_like or None, optional
        Optional per-polygon vertex count (3 or 4) of shape ``(M,)`` when
        *indices* has shape ``(M, 4)`` with mixed triangles and quads.
    stream : Stream or None, optional
        Explicit execution stream.

    Returns
    -------
    Polygon3DGeom
        Precomputed geometry handle on the same backend and dtype as *vertices*.
    """
    if indices is None:
        return _tenuon.precompute_polygons_3d_corners(vertices, stream)

    verts = np.asarray(vertices)
    idx = np.asarray(indices, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"Expected vertices of shape (V, 3), got {verts.shape}.")
    if idx.ndim != 2 or idx.shape[1] not in (3, 4):
        raise ValueError(f"Expected indices of shape (M, 3) or (M, 4), got {idx.shape}.")

    if idx.shape[1] == 3:
        idx4 = np.empty((idx.shape[0], 4), dtype=np.int64)
        idx4[:, :3] = idx
        idx4[:, 3] = idx[:, 2]
    else:
        idx4 = idx.copy()
        if n_verts is not None:
            nv = np.asarray(n_verts)
            if nv.shape != (idx.shape[0],):
                raise ValueError(f"Expected n_verts of shape ({idx.shape[0]},), got {nv.shape}.")
            tri = nv == 3
            idx4[tri, 3] = idx4[tri, 2]

    corners = np.ascontiguousarray(verts[idx4])
    return _tenuon.precompute_polygons_3d_corners(corners, stream)


def laplace_polygon_matrices(
    targets,
    poly_geom: Polygon3DGeom,
    *,
    plane_limit: str = "minus_normal",
    far_field_ratio: float = 5.0,
    far_field_mode: str = "quadrupole",
    layout: str = "row_major",
    out_double=None,
    out_single=None,
    stream=None,
):
    """Assemble double-layer and single-layer Laplace matrices in a fused pass.

    Parameters
    ----------
    targets : array_like
        Target point coordinates, shape ``(N_t, 3)``.
    poly_geom : Polygon3DGeom
        Precomputed polygon geometry from :func:`precompute_polygons_3d`.
    plane_limit : str, default="minus_normal"
        On-plane jump limit: ``"minus_normal"``, ``"plus_normal"``, or
        ``"principal_value"``.
    far_field_ratio : float, default=5.0
        Distance-to-diameter threshold for far-field multipole evaluation.
        Pass ``float("inf")`` to force exact near-field integration everywhere.
    far_field_mode : str, default="quadrupole"
        Multipole order: ``"quadrupole"`` or ``"monopole"``.
    layout : str, default="row_major"
        Output matrix layout when allocating outputs: ``"row_major"`` or
        ``"col_major"``.
    out_double, out_single : array_like or None, optional
        Preallocated output matrices of shape ``(N_t, N_p)``. When both are
        None, both matrices are allocated and returned as ``(double, single)``.
    stream : Stream or None, optional
        Explicit execution stream.

    Returns
    -------
    tuple of (array_like or None, array_like or None)
        ``(out_double, out_single)``.
    """
    if out_double is None and out_single is None:
        if layout not in ("row_major", "col_major"):
            raise ValueError(f"Unknown layout {layout!r}; expected 'row_major' or 'col_major'.")
        order = "C" if layout == "row_major" else "F"
        shp = (int(targets.shape[0]), int(poly_geom.count))
        out_double = _alloc_like(targets, shp, order=order)
        out_single = _alloc_like(targets, shp, order=order)

    _tenuon.laplace_polygon_matrices_into(
        targets,
        poly_geom,
        plane_limit,
        float(far_field_ratio),
        far_field_mode,
        out_double,
        out_single,
        stream,
    )
    return out_double, out_single


def laplace_polygon_eval(
    targets,
    poly_geom: Polygon3DGeom,
    single_density=None,
    double_density=None,
    *,
    reg_radius: float = 0.0,
    plane_limit: str = "minus_normal",
    far_field_ratio: float = 5.0,
    far_field_mode: str = "quadrupole",
    out_phi=None,
    out_grad=None,
    stream=None,
):
    """Evaluate matrix-free Laplace layer potential and gradient over polygons.

    Parameters
    ----------
    targets : array_like
        Target coordinates, shape ``(N_t, 3)``.
    poly_geom : Polygon3DGeom
        Precomputed polygon geometry.
    single_density, double_density : array_like or None, optional
        Per-polygon single-layer and double-layer densities, shape ``(N_p,)``.
    reg_radius : float, default=0.0
        Regularization radius for near-field double-layer boundary gradients.
        Zero uses exact singular cutoff matching Stokes' theorem finite part.
    plane_limit : str, default="minus_normal"
        On-plane jump limit flag.
    far_field_ratio : float, default=5.0
        Far-field distance-to-diameter ratio threshold.
    far_field_mode : str, default="quadrupole"
        Multipole order: ``"quadrupole"`` or ``"monopole"``.
    out_phi : array_like or None, optional
        Preallocated scalar potential output, shape ``(N_t,)``.
    out_grad : array_like or None, optional
        Preallocated gradient vector output, shape ``(N_t, 3)``.
    stream : Stream or None, optional
        Explicit execution stream.

    Returns
    -------
    tuple of (array_like or None, array_like or None)
        ``(out_phi, out_grad)``.
    """
    if out_phi is None and out_grad is None:
        nt = int(targets.shape[0])
        out_phi = _alloc_like(targets, (nt,))
        out_grad = _alloc_like(targets, (nt, 3))

    _tenuon.laplace_polygon_eval_into(
        targets,
        poly_geom,
        single_density,
        double_density,
        float(reg_radius),
        plane_limit,
        float(far_field_ratio),
        far_field_mode,
        out_phi,
        out_grad,
        stream,
    )
    return out_phi, out_grad


def laplace_polygon_single_matvec(
    targets,
    poly_geom: Polygon3DGeom,
    density,
    *,
    plane_limit: str = "minus_normal",
    far_field_ratio: float = 5.0,
    far_field_mode: str = "quadrupole",
    out=None,
    stream=None,
):
    """Compute matrix-free single-layer product ``B @ density`` without storing ``B``.

    Parameters
    ----------
    targets : array_like
        Target coordinates, shape ``(N_t, 3)``.
    poly_geom : Polygon3DGeom
        Precomputed polygon geometry.
    density : array_like
        Single-layer densities of shape ``(N_p,)`` or ``(N_p, K)``.
    plane_limit : str, default="minus_normal"
        On-plane jump limit flag.
    far_field_ratio : float, default=5.0
        Far-field distance-to-diameter threshold.
    far_field_mode : str, default="quadrupole"
        Multipole order: ``"quadrupole"`` or ``"monopole"``.
    out : array_like or None, optional
        Preallocated output of shape ``(N_t,)`` or ``(N_t, K)``.
    stream : Stream or None, optional
        Explicit execution stream.

    Returns
    -------
    array_like
        Matrix-free single-layer product matching the column rank of *density*.
    """
    is_1d = len(density.shape) == 1
    sig_2d = density.reshape((-1, 1)) if is_1d else density
    nt = int(targets.shape[0])
    ncols = int(sig_2d.shape[1])
    if out is None:
        out_2d = _alloc_like(targets, (nt, ncols))
    else:
        out_2d = out.reshape((nt, 1)) if is_1d else out

    _tenuon.laplace_polygon_single_matvec_into(
        targets,
        poly_geom,
        sig_2d,
        plane_limit,
        float(far_field_ratio),
        far_field_mode,
        out_2d,
        stream,
    )
    if out is not None:
        return out
    return out_2d.reshape((nt,)) if is_1d else out_2d

