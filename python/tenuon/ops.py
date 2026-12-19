"""Domain-neutral mathematical operators for Tenuon."""

from __future__ import annotations

import numpy as np

from tenuon import _tenuon

__all__ = [
    "axpby",
    "axpbypcz",
    "biot_savart_ray_eval",
    "biot_savart_ray_matrix",
    "biot_savart_segment_eval",
    "biot_savart_segment_matrix",
    "fused_update_vec3",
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
