# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Domain-neutral mathematical operators for Tenuon."""

from __future__ import annotations

import sys

import numpy as np

from tenuon import _tenuon as _tenuon_ext
from tenuon._tenuon import DenseLU as _ExtensionDenseLU
from tenuon._tenuon import Polygon3DGeom


def _torch_on_default_stream(torch, device_index: int) -> bool:
    """Return True when the current PyTorch stream of the device is the legacy default stream."""
    raw = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    if raw is not None:
        return int(raw(device_index)) == 0
    return int(torch.cuda.current_stream(device_index).cuda_stream) == 0


def _dlpack_fast_call(fn):
    """Wrap an extension function so that PyTorch CUDA tensors cross as DLPack capsules.

    ``torch.Tensor.__dlpack__`` is a Python-level method that costs several
    microseconds per tensor. When the current PyTorch stream is the legacy
    default stream, ``__dlpack__`` does not synchronize any stream, so the
    capsule of ``torch.utils.dlpack.to_dlpack`` gives the same result at a
    fraction of the cost. In every other case the arguments pass unchanged.
    """

    def call(*args, **kwargs):
        torch = sys.modules.get("torch")
        if torch is None:
            return fn(*args, **kwargs)
        tensor_type = getattr(torch, "Tensor", None)
        if tensor_type is None:
            return fn(*args, **kwargs)
        devices: set[int] = set()
        for value in args:
            if type(value) is tensor_type and value.is_cuda:
                devices.add(value.get_device())
        if kwargs:
            for value in kwargs.values():
                if type(value) is tensor_type and value.is_cuda:
                    devices.add(value.get_device())
        if not devices:
            return fn(*args, **kwargs)
        for device in devices:
            if not _torch_on_default_stream(torch, device):
                return fn(*args, **kwargs)
        torch_utils = getattr(torch, "utils", None)
        dlpack_mod = getattr(torch_utils, "dlpack", None) if torch_utils is not None else None
        to_capsule = getattr(dlpack_mod, "to_dlpack", None) if dlpack_mod is not None else None
        if to_capsule is None:
            return fn(*args, **kwargs)
        args = [
            to_capsule(v) if (type(v) is tensor_type and v.is_cuda and not v.requires_grad) else v
            for v in args
        ]
        if kwargs:
            kwargs = {
                k: (to_capsule(v) if (type(v) is tensor_type and v.is_cuda and not v.requires_grad) else v)
                for k, v in kwargs.items()
            }
        return fn(*args, **kwargs)

    call.__name__ = getattr(fn, "__name__", "call")
    call.__doc__ = getattr(fn, "__doc__", None)
    return call


_dlpack_lu_factorize = _dlpack_fast_call(_ExtensionDenseLU.factorize)
_dlpack_lu_solve = _dlpack_fast_call(_ExtensionDenseLU.solve)


class DenseLU(_ExtensionDenseLU):
    """GPU-resident dense LU factorization and solve with the DLPack fast path."""

    __doc__ = _ExtensionDenseLU.__doc__

    def factorize(
        self,
        matrix,
        stream=None,
        check_singular: bool = True,
        sync_info: bool = True,
    ):
        """Factorize a square ColMajor GPU matrix in place."""
        result = _dlpack_lu_factorize(
            self,
            matrix,
            stream=_coerce_stream(stream),
            check_singular=check_singular,
            sync_info=sync_info,
        )
        self._set_matrix_keepalive(matrix)
        return result

    def solve(self, rhs, stream=None, trans: bool = False):
        """Solve ``op(A) * X = B`` in place for a ColMajor GPU rhs matrix."""
        return _dlpack_lu_solve(self, rhs, stream=_coerce_stream(stream), trans=trans)

    def sync_info(self, stream=None) -> int:
        """Synchronize the factorization status code from device and return it."""
        return _ExtensionDenseLU.sync_info(self, stream=_coerce_stream(stream))

    factorize.__doc__ = _ExtensionDenseLU.factorize.__doc__
    solve.__doc__ = _ExtensionDenseLU.solve.__doc__
    sync_info.__doc__ = _ExtensionDenseLU.sync_info.__doc__


class _DefaultFarFieldMode:
    def __repr__(self) -> str:
        return "'quadrupole'"


_DEFAULT_FAR_FIELD_MODE = _DefaultFarFieldMode()


def _resolve_far_field_mode(far_field_mode, far_field_order: str | None) -> str:
    """Resolve primary far_field_mode with optional legacy far_field_order alias."""
    if far_field_order is None:
        return "quadrupole" if far_field_mode is _DEFAULT_FAR_FIELD_MODE else far_field_mode
    if far_field_mode is not _DEFAULT_FAR_FIELD_MODE and far_field_mode != far_field_order:
        raise ValueError(
            "Conflicting values for far_field_mode and far_field_order: "
            f"{far_field_mode!r} != {far_field_order!r}."
        )
    return far_field_order


class _ExtensionProxy:
    """Attribute proxy over the compiled extension with the DLPack fast path on its functions."""

    def __init__(self, module) -> None:
        self._module = module

    def __getattr__(self, name: str):
        value = getattr(self._module, name)
        if callable(value) and not isinstance(value, type):
            value = _dlpack_fast_call(value)
        setattr(self, name, value)
        return value


_tenuon = _ExtensionProxy(_tenuon_ext)

_F64_DTYPE = np.dtype(np.float64)
_F32_DTYPE = np.dtype(np.float32)
_INT32_DTYPE = np.dtype(np.int32)
_INT64_DTYPE = np.dtype(np.int64)

__all__ = [
    "DenseLU",
    "Polygon3DGeom",
    "axpby",
    "axpbypcz",
    "biot_savart_2d_proj",
    "biot_savart_2d_proj_batch",
    "biot_savart_2d_proj_into",
    "biot_savart_2d_proj_vjp",
    "biot_savart_closed_loop_eval",
    "biot_savart_closed_loop_matrix",
    "biot_savart_closed_loop_normal_eval",
    "biot_savart_closed_loop_tensor",
    "biot_savart_open_polyline_eval",
    "biot_savart_open_polyline_eval_batch",
    "biot_savart_open_polyline_masked_forward",
    "biot_savart_open_polyline_matrix",
    "biot_savart_open_polyline_matrix_batch",
    "biot_savart_open_polyline_tensor",
    "biot_savart_open_polyline_tensor_batch",
    "biot_savart_open_polyline_vjp",
    "biot_savart_polyline_diff_eval",
    "biot_savart_polyline_diff_tensor",
    "biot_savart_ray_eval",
    "biot_savart_ray_matrix",
    "biot_savart_segment_eval",
    "biot_savart_segment_matrix",
    "block3_schur_recover",
    "block3_schur_reduce",
    "block3_schur_rhs_reduce",
    "block3_schur_rhs_reduce_into",
    "dense_lu_batch_solve",
    "fused_update_vec3",
    "laplace_2d_segment_stream_const",
    "laplace_2d_segment_stream_linear",
    "laplace_2d_segment_velocity_const",
    "laplace_2d_segment_velocity_eval",
    "laplace_2d_segment_velocity_eval_into",
    "laplace_2d_segment_velocity_linear",
    "laplace_line_singularity_eval",
    "laplace_line_singularity_eval_into",
    "laplace_polygon_double_matvec",
    "laplace_polygon_double_sets",
    "laplace_polygon_eval",
    "laplace_polygon_matrices",
    "laplace_polygon_pair_matvec",
    "laplace_polygon_pair_system",
    "laplace_polygon_single_matvec",
    "laplace_polygon_velocity_double",
    "laplace_polygon_velocity_single",
    "linear_residual_check",
    "matrix_add_layout",
    "matrix_copy_layout",
    "precompute_polygons_3d",
    "sparse_dense_chain_update",
]


def _coerce_stream(stream):
    """Wrap external PyTorch or CuPy GPU stream objects into a non-owning tenuon.Stream."""
    if stream is None:
        return None
    if isinstance(stream, _tenuon.Stream):
        return stream
    gpu_backend = "rocm" if _tenuon.rocm_compiled() else "cuda"
    if hasattr(stream, "hip_stream"):
        raw = int(stream.hip_stream)
        return None if raw == 0 else _tenuon.Stream.from_raw_handle(raw, "rocm")
    if hasattr(stream, "cuda_stream"):
        raw = int(stream.cuda_stream)
        return None if raw == 0 else _tenuon.Stream.from_raw_handle(raw, gpu_backend)
    if hasattr(stream, "ptr"):
        raw = int(stream.ptr)
        return None if raw == 0 else _tenuon.Stream.from_raw_handle(raw, gpu_backend)
    raise TypeError(f"Unsupported stream object of type {type(stream).__name__}.")


def _resolve_dtype_name(dtype) -> str:
    """Normalize a dtype specifier to 'float64' or 'float32'."""
    if dtype is None:
        return "float64"
    key = str(dtype).replace("torch.", "").strip().lower()
    if key in ("float64", "f64", "<class 'numpy.float64'>"):
        return "float64"
    if key in ("float32", "f32", "<class 'numpy.float32'>"):
        return "float32"
    try:
        dt = np.dtype(dtype)
        if dt == np.float64:
            return "float64"
        if dt == np.float32:
            return "float32"
    except TypeError:
        pass
    raise ValueError(f"Unsupported dtype {dtype!r}; expected 'float64' or 'float32'.")


def _alloc_like(ref, shape: tuple[int, ...], *, order: str = "C", dtype=None):
    """Allocate an uninitialized array matching the device of *ref* and optional *dtype*."""
    if type(ref) is np.ndarray:
        if dtype is None:
            return np.empty(shape, dtype=ref.dtype, order=order)
        return np.empty(shape, dtype=np.dtype(_resolve_dtype_name(dtype)), order=order)
    if dtype is None and order == "C" and hasattr(ref, "new_empty"):
        return ref.new_empty(shape)
    if isinstance(ref, np.ndarray):
        np_dt = ref.dtype if dtype is None else np.dtype(_resolve_dtype_name(dtype))
        return np.empty(shape, dtype=np_dt, order=order)
    if isinstance(ref, _tenuon.DeviceBuffer):
        if order != "C":
            raise ValueError("DeviceBuffer output allocation currently supports C order only.")
        dt_name = ref.dtype if dtype is None else _resolve_dtype_name(dtype)
        return _tenuon.DeviceBuffer(list(shape), dtype=dt_name, backend=ref.backend)
    if hasattr(ref, "new_empty"):
        import torch

        t_dt = ref.dtype if dtype is None else (
            torch.float32 if _resolve_dtype_name(dtype) == "float32" else torch.float64
        )
        if order == "F" and len(shape) == 2:
            return ref.new_empty((shape[1], shape[0]), dtype=t_dt).transpose(0, 1)
        return ref.new_empty(shape, dtype=t_dt)
    if hasattr(ref, "__cuda_array_interface__"):
        import cupy as cp

        cp_dt = ref.dtype if dtype is None else cp.dtype(_resolve_dtype_name(dtype))
        return cp.empty(shape, dtype=cp_dt, order=order)
    np_dt = np.asarray(ref).dtype if dtype is None else np.dtype(_resolve_dtype_name(dtype))
    return np.empty(shape, dtype=np_dt, order=order)


def _alloc_group(ref, shapes: tuple[tuple[int, ...], ...]) -> list:
    """Allocate one uninitialized array for each shape, like :func:`_alloc_like`.

    An operator with many outputs saves the repeated type checks. They cost some
    microseconds, because the processor caches are cold after a wait for the GPU.
    """
    if type(ref) is not np.ndarray and hasattr(ref, "new_empty"):
        new_empty = ref.new_empty
        return [new_empty(shape) for shape in shapes]
    return [_alloc_like(ref, shape) for shape in shapes]


def _coerce_num_threads(num_threads: int | None) -> int:
    """Normalize optional CPU OpenMP thread count to 0 (default) or a positive integer."""
    if num_threads is None:
        return 0
    val = int(num_threads)
    if val < 0:
        raise ValueError(f"num_threads must be >= 0 or None, got {val}.")
    return val


def _split_reg_radius(reg_radius):
    """Split scalar or 1D array regularization radius into (array_or_None, scalar)."""
    if isinstance(reg_radius, (int, float)):
        return None, float(reg_radius)
    if np.ndim(reg_radius) == 0:
        return None, float(reg_radius)
    return reg_radius, 0.0


def _coerce_index_array(arr):
    """Pass contiguous int32/int64 arrays zero-copy; coerce other integer arrays to int64."""
    if arr is None:
        return None
    if type(arr) is np.ndarray and arr.flags.c_contiguous and (
        arr.dtype == _INT64_DTYPE or arr.dtype == _INT32_DTYPE
    ):
        return arr
    if isinstance(arr, np.ndarray):
        if arr.dtype in (np.int32, np.int64) and arr.flags["C_CONTIGUOUS"]:
            return arr
        return np.ascontiguousarray(arr, dtype=np.int64)
    if hasattr(arr, "is_cuda") and hasattr(arr, "to"):
        import torch

        if arr.dtype in (torch.int32, torch.int64) and arr.is_contiguous():
            return arr
        return arr.to(dtype=torch.int64).contiguous()
    if hasattr(arr, "__cuda_array_interface__"):
        import cupy as cp

        if arr.dtype in (cp.int32, cp.int64) and arr.flags.c_contiguous:
            return arr
        return cp.ascontiguousarray(arr, dtype=cp.int64)
    return np.ascontiguousarray(arr, dtype=np.int64)


def _polyline_source_count(vertices) -> int:
    """Return source count for packed ``(N_s, V, 3)`` or a sequence of ``(N_s, 3)`` arrays."""
    if isinstance(vertices, (tuple, list)):
        if len(vertices) == 0:
            raise ValueError("vertices sequence must contain at least 2 (N_s, 3) arrays.")
        return int(vertices[0].shape[0])
    return int(vertices.shape[0])


def biot_savart_2d_proj_into(
    targets,
    normals,
    sources,
    strength,
    axis,
    rc2_arr=None,
    rc2_scalar: float = 0.0,
    src_group=None,
    target_group=None,
    target_rc2=None,
    use_cross_group: bool = False,
    *,
    out,
    stream=None,
    num_threads: int = 0,
):
    """Write normal-projected 2D regularized Biot-Savart sums into *out*.

    Allocates no arrays and forwards directly to the compiled kernel.
    Because ``out`` is required and follows optional parameters in the native
    signature, ``out``, ``stream``, and ``num_threads`` are keyword-only.

    Parameters
    ----------
    targets, normals : array_like
        Target coordinates and projection vectors, shape ``(N_t, 3)``.
    sources : array_like
        Line-source coordinates, shape ``(N_s, 3)``.
    strength : array_like
        Source strengths, shape ``(N_s,)``.
    axis : sequence of 3 floats
        Shared line-source direction vector.
    rc2_arr : array_like or None, optional
        Optional per-source squared smoothing core radius, shape ``(N_s,)``.
    rc2_scalar : float, default=0.0
        Scalar squared smoothing core radius used when *rc2_arr* is None.
    src_group, target_group : array_like or None, optional
        Optional contiguous ``int32`` or ``int64`` group ID arrays.
    target_rc2 : array_like or None, optional
        Optional per-target squared core radius added for cross-group pairs.
    use_cross_group : bool, default=False
        When True, add *target_rc2[i]* when ``target_group[i] != src_group[j]``.
    out : array_like
        Preallocated C-contiguous output vector of shape ``(N_t,)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int, default=0
        CPU worker thread count (0 uses the active default pool setting).

    Returns
    -------
    array_like
        The same *out* buffer passed by the caller.
    """
    _tenuon.biot_savart_2d_proj_into(
        targets,
        normals,
        sources,
        strength,
        (float(axis[0]), float(axis[1]), float(axis[2])),
        rc2_arr,
        float(rc2_scalar),
        src_group,
        target_group,
        target_rc2,
        bool(use_cross_group),
        out,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def biot_savart_2d_proj(
    targets,
    normals,
    sources,
    strength,
    axis,
    rc2=0.0,
    *,
    src_group=None,
    target_group=None,
    target_rc2=None,
    use_cross_group: bool = False,
    accumulate: str = "compensated",
    out_dtype=None,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate normal-projected 2D regularized Biot-Savart sums.

    Computes ``sum_j dot(cross(axis, targets[i] - sources[j]), normals[i])
    * (strength[j] / (2 * pi)) / (|r|^2 + rc2_eff)``.

    Parameters
    ----------
    targets, normals : array_like
        Target coordinates and projection vectors, shape ``(N_t, 3)``.
    sources : array_like
        Line-source coordinates, shape ``(N_s, 3)``.
    strength : array_like
        Source strengths, shape ``(N_s,)``.
    axis : sequence of 3 floats
        Shared line-source unit direction vector.
    rc2 : float or array_like, default=0.0
        Squared smoothing core radius (scalar or shape ``(N_s,)``).
    src_group, target_group : array_like or None, optional
        Optional integer group IDs for cross-group regularization.
    target_rc2 : array_like or None, optional
        Optional per-target squared core radius added for cross-group pairs.
    use_cross_group : bool, default=False
        When True, add *target_rc2[i]* when ``target_group[i] != src_group[j]``.
    accumulate : str, default="compensated"
        Accumulation mode for float32 inputs: ``"compensated"`` (Neumaier FP32)
        or ``"float64"``.
    out_dtype : str or dtype or None, optional
        Optional output dtype (``"float32"`` or ``"float64"``). When inputs
        are float64 and ``out_dtype="float32"``, relative coordinate subtraction
        and accumulation run in float64 while the kernel body runs in float32.
    out : array_like or None, optional
        Preallocated output vector of shape ``(N_t,)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU OpenMP thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Normal-projected sums of shape ``(N_t,)``.
    """
    if out is None:
        out_dt = None if out_dtype is None else _resolve_dtype_name(out_dtype)
        out = _alloc_like(targets, (int(targets.shape[0]),), dtype=out_dt)
    rc_arr, rc_scalar = _split_reg_radius(rc2)
    ax = (float(axis[0]), float(axis[1]), float(axis[2]))
    _tenuon.biot_savart_2d_proj_into(
        targets,
        normals,
        sources,
        strength,
        ax,
        rc_arr,
        rc_scalar,
        _coerce_index_array(src_group),
        _coerce_index_array(target_group),
        target_rc2,
        bool(use_cross_group),
        out,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
        accumulate,
    )
    return out


def biot_savart_2d_proj_batch(
    targets,
    normals,
    sources,
    strength,
    axis,
    *,
    rc2=0.0,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate normal-projected 2D regularized Biot-Savart sums for a batch of K cases.

    Parameters
    ----------
    targets, normals : array_like
        Shared target coordinates and projection vectors, shape ``(N_t, 3)``.
    sources : array_like
        Shared line-source coordinates, shape ``(N_s, 3)``.
    strength : array_like
        Per-case source strengths, shape ``(K, N_s)``.
    axis : array_like
        Per-case shared unit axis vector, shape ``(K, 3)``.
    rc2 : float or array_like, default=0.0
        Squared smoothing core radius (scalar or shape ``(N_s,)``).
    out : array_like or None, optional
        Preallocated output array of shape ``(K, N_t)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU worker thread count.

    Returns
    -------
    array_like
        Normal-projected sums of shape ``(K, N_t)``.
    """
    if out is None:
        out = _alloc_like(targets, (int(strength.shape[0]), int(targets.shape[0])))
    rc_arr, rc_scalar = _split_reg_radius(rc2)
    _tenuon.biot_savart_2d_proj_batch_into(
        targets,
        normals,
        sources,
        strength,
        axis,
        rc_arr,
        rc_scalar,
        out,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def biot_savart_open_polyline_eval(
    targets,
    vertices,
    *,
    ray_dir=None,
    strength=None,
    rc2=0.0,
    src_group=None,
    target_group=None,
    target_rc2=None,
    use_cross_group: bool = False,
    include_segments: bool = True,
    include_rays: bool = True,
    regularization: str = "finite_scully",
    accumulate: str = "auto",
    out_dtype=None,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate regularized Biot-Savart velocity sums from open polylines.

    Parameters
    ----------
    targets : array_like
        Target point coordinates, shape ``(N_t, 3)``.
    vertices : array_like or sequence of array_like
        Ordered polyline vertices, either packed with shape ``(N_s, n_verts, 3)``
        or a tuple/list of 2 to 8 arrays each of shape ``(N_s, 3)``.
    ray_dir : array_like or None, optional
        Unit end-ray directions, shape ``(N_s, 3)`` (negative ray at vertex 0,
        positive ray at the last vertex).
    strength : array_like or None, optional
        Per-polyline scalar strength, shape ``(N_s,)`` (defaults to 1).
    rc2 : float or array_like, default=0.0
        Squared smoothing core radius (scalar or shape ``(N_s,)``).
    src_group, target_group : array_like or None, optional
        Optional integer group IDs for cross-group regularization.
    target_rc2 : array_like or None, optional
        Optional per-target squared core radius added for cross-group pairs.
    use_cross_group : bool, default=False
        Enable cross-group regularization core addition.
    include_segments, include_rays : bool, default=True
        Select whether finite segments and/or semi-infinite end rays are summed.
    regularization : str, default="finite_scully"
        Regularization model: ``"finite_scully"``, ``"algebraic"``, or ``"cutoff"``.
    accumulate : str, default="auto"
        Accumulation mode: ``"auto"``, ``"compensated"``, or ``"float64"``.
    out_dtype : str or dtype or None, optional
        Optional output dtype (``"float32"`` or ``"float64"``). When inputs
        are float64 and ``out_dtype="float32"``, relative coordinate subtraction
        and accumulation run in float64 while the kernel body runs in float32.
    out : array_like or None, optional
        Preallocated output array of shape ``(N_t, 3)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU OpenMP thread count.

    Returns
    -------
    array_like
        Evaluated vector field of shape ``(N_t, 3)``.
    """
    if out is None:
        out_dt = None if out_dtype is None else _resolve_dtype_name(out_dtype)
        out = _alloc_like(targets, (int(targets.shape[0]), 3), dtype=out_dt)
    rc_arr, rc_scalar = _split_reg_radius(rc2)
    _tenuon.biot_savart_open_polyline_eval_into(
        targets,
        vertices,
        ray_dir,
        strength,
        rc_arr,
        rc_scalar,
        _coerce_index_array(src_group),
        _coerce_index_array(target_group),
        target_rc2,
        bool(use_cross_group),
        bool(include_segments),
        bool(include_rays),
        out,
        regularization,
        accumulate,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def biot_savart_open_polyline_eval_batch(
    targets,
    vertices,
    ray_dir,
    strength,
    *,
    rc2=0.0,
    include_segments: bool = True,
    include_rays: bool = True,
    regularization: str = "finite_scully",
    accumulate: str = "auto",
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate regularized Biot-Savart velocity sums across a batch of K cases.

    Parameters
    ----------
    targets : array_like
        Shared target point coordinates, shape ``(N_t, 3)``.
    vertices : array_like or sequence of array_like
        Shared ordered polyline vertices, shape ``(N_s, n_verts, 3)`` or tuple/list.
    ray_dir : array_like
        Unit end-ray directions, shape ``(K, 3)`` or ``(K, N_s, 3)``.
    strength : array_like
        Per-case polyline strengths, shape ``(K, N_s)``.
    rc2 : float or array_like, default=0.0
        Squared smoothing core radius (scalar or shape ``(N_s,)``).
    include_segments, include_rays : bool, default=True
        Select whether finite segments and/or semi-infinite end rays are summed.
    regularization : str, default="finite_scully"
        Regularization model.
    accumulate : str, default="auto"
        Accumulation mode: ``"auto"``, ``"compensated"``, or ``"float64"``.
    out : array_like or None, optional
        Preallocated output array of shape ``(K, N_t, 3)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU worker thread count.

    Returns
    -------
    array_like
        Evaluated vector fields of shape ``(K, N_t, 3)``.
    """
    if out is None:
        out = _alloc_like(targets, (int(strength.shape[0]), int(targets.shape[0]), 3))
    rc_arr, rc_scalar = _split_reg_radius(rc2)
    _tenuon.biot_savart_open_polyline_eval_batch_into(
        targets,
        vertices,
        ray_dir,
        strength,
        rc_arr,
        rc_scalar,
        bool(include_segments),
        bool(include_rays),
        out,
        regularization,
        accumulate,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def biot_savart_open_polyline_matrix(
    targets,
    normals,
    vertices,
    *,
    ray_dir=None,
    scale=None,
    rc2=0.0,
    src_group=None,
    col_index=None,
    n_cols: int | None = None,
    target_group=None,
    target_rc2=None,
    use_cross_group: bool = False,
    include_segments: bool = True,
    include_rays: bool = True,
    regularization: str = "finite_scully",
    layout: str = "row_major",
    out_dtype=None,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Assemble normal-projected open-polyline matrix with optional column scatter.

    Parameters
    ----------
    targets, normals : array_like
        Target coordinates and projection vectors, shape ``(N_t, 3)``.
    vertices : array_like
        Ordered polyline vertices, shape ``(N_s, n_verts, 3)``.
    ray_dir : array_like or None, optional
        Unit end-ray directions, shape ``(N_s, 3)``.
    scale : array_like or None, optional
        Optional per-source scalar multiplier, shape ``(N_s,)``.
    rc2 : float or array_like, default=0.0
        Squared smoothing core radius (scalar or shape ``(N_s,)``).
    src_group, target_group : array_like or None, optional
        Optional integer group IDs for cross-group regularization.
    col_index : array_like or None, optional
        Optional destination column index per source, shape ``(N_s,)``.
        Requires *n_cols* (or preallocated *out*).
    n_cols : int or None, optional
        Output column count when *out* is None and *col_index* is set.
    target_rc2 : array_like or None, optional
        Optional per-target squared core radius added for cross-group pairs.
    use_cross_group : bool, default=False
        Enable cross-group regularization core addition.
    include_segments, include_rays : bool, default=True
        Select whether finite segments and/or semi-infinite end rays are summed.
    regularization : str, default="finite_scully"
        Regularization model.
    layout : str, default="row_major"
        Output matrix layout when *out* is None.
    out_dtype : str or dtype or None, optional
        Optional output dtype (``"float32"`` or ``"float64"``). When inputs
        are float64 and ``out_dtype="float32"``, relative coordinate subtraction
        and accumulation run in float64 while the kernel body runs in float32.
    out : array_like or None, optional
        Preallocated output matrix of shape ``(N_t, n_cols)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU OpenMP thread count.

    Returns
    -------
    array_like
        Normal-projected matrix of shape ``(N_t, n_cols)``.
    """
    if out is None:
        if layout not in ("row_major", "col_major"):
            raise ValueError(f"Unknown layout {layout!r}; expected 'row_major' or 'col_major'.")
        order = "C" if layout == "row_major" else "F"
        cols = _polyline_source_count(vertices) if n_cols is None else int(n_cols)
        if col_index is not None and n_cols is None:
            raise ValueError("n_cols must be provided when col_index is set and out is None.")
        out_dt = None if out_dtype is None else _resolve_dtype_name(out_dtype)
        out = _alloc_like(targets, (int(targets.shape[0]), cols), order=order, dtype=out_dt)
    rc_arr, rc_scalar = _split_reg_radius(rc2)
    _tenuon.biot_savart_open_polyline_matrix_into(
        targets,
        normals,
        vertices,
        ray_dir,
        scale,
        rc_arr,
        rc_scalar,
        _coerce_index_array(src_group),
        _coerce_index_array(col_index),
        _coerce_index_array(target_group),
        target_rc2,
        bool(use_cross_group),
        bool(include_segments),
        bool(include_rays),
        out,
        regularization,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def biot_savart_open_polyline_matrix_batch(
    targets,
    normals,
    vertices,
    ray_dir,
    *,
    rc2=0.0,
    col_index=None,
    n_cols: int | None = None,
    include_segments: bool = True,
    include_rays: bool = True,
    regularization: str = "finite_scully",
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Assemble normal-projected open-polyline matrices across a batch of K cases.

    Parameters
    ----------
    targets, normals : array_like
        Shared target coordinates and projection vectors, shape ``(N_t, 3)``.
    vertices : array_like or sequence of array_like
        Shared ordered polyline vertices, shape ``(N_s, n_verts, 3)`` or tuple/list.
    ray_dir : array_like
        Unit end-ray directions, shape ``(K, 3)`` or ``(K, N_s, 3)``.
    rc2 : float or array_like, default=0.0
        Squared smoothing core radius (scalar or shape ``(N_s,)``).
    col_index : array_like or None, optional
        Optional shared destination column index per source, shape ``(N_s,)``.
    n_cols : int or None, optional
        Output column count when *out* is None and *col_index* is set.
    include_segments, include_rays : bool, default=True
        Select whether finite segments and/or semi-infinite end rays are summed.
    regularization : str, default="finite_scully"
        Regularization model.
    out : array_like or None, optional
        Preallocated output array of shape ``(K, N_t, n_cols)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU worker thread count.

    Returns
    -------
    array_like
        Batched normal-projected matrices of shape ``(K, N_t, n_cols)``.
    """
    if out is None:
        cols = _polyline_source_count(vertices) if n_cols is None else int(n_cols)
        if col_index is not None and n_cols is None:
            raise ValueError("n_cols must be provided when col_index is set and out is None.")
        out = _alloc_like(targets, (int(ray_dir.shape[0]), int(targets.shape[0]), cols))
    rc_arr, rc_scalar = _split_reg_radius(rc2)
    _tenuon.biot_savart_open_polyline_matrix_batch_into(
        targets,
        normals,
        vertices,
        ray_dir,
        rc_arr,
        rc_scalar,
        _coerce_index_array(col_index),
        bool(include_segments),
        bool(include_rays),
        out,
        regularization,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def biot_savart_open_polyline_tensor(
    targets,
    vertices,
    *,
    ray_dir=None,
    scale=None,
    rc2=0.0,
    src_group=None,
    col_index=None,
    n_cols: int | None = None,
    target_group=None,
    target_rc2=None,
    use_cross_group: bool = False,
    include_segments: bool = True,
    include_rays: bool = True,
    regularization: str = "finite_scully",
    out_dtype=None,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Assemble full open-polyline velocity tensor of shape ``(N_t, n_cols, 3)``.

    Parameters
    ----------
    targets : array_like
        Target coordinates, shape ``(N_t, 3)``.
    vertices : array_like
        Ordered polyline vertices, shape ``(N_s, n_verts, 3)``.
    ray_dir : array_like or None, optional
        Unit end-ray directions, shape ``(N_s, 3)``.
    scale : array_like or None, optional
        Optional per-source scalar multiplier, shape ``(N_s,)``.
    rc2 : float or array_like, default=0.0
        Squared smoothing core radius (scalar or shape ``(N_s,)``).
    src_group, target_group : array_like or None, optional
        Optional integer group IDs for cross-group regularization.
    col_index : array_like or None, optional
        Optional destination column index per source, shape ``(N_s,)``.
        Requires *n_cols* (or preallocated *out*). Accumulates in ascending
        source order.
    n_cols : int or None, optional
        Output column count when *out* is None and *col_index* is set.
    target_rc2 : array_like or None, optional
        Optional per-target squared core radius added for cross-group pairs.
    use_cross_group : bool, default=False
        Enable cross-group regularization core addition.
    include_segments, include_rays : bool, default=True
        Select whether finite segments and/or semi-infinite end rays are summed.
    regularization : str, default="finite_scully"
        Regularization model.
    out_dtype : str or dtype or None, optional
        Optional output dtype (``"float32"`` or ``"float64"``). When inputs
        are float64 and ``out_dtype="float32"``, relative coordinate subtraction
        and accumulation run in float64 while the kernel body runs in float32.
    out : array_like or None, optional
        Preallocated output tensor of shape ``(N_t, n_cols, 3)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU OpenMP thread count.

    Returns
    -------
    array_like
        Velocity tensor of shape ``(N_t, n_cols, 3)``.
    """
    if out is None:
        cols = _polyline_source_count(vertices) if n_cols is None else int(n_cols)
        if col_index is not None and n_cols is None:
            raise ValueError("n_cols must be provided when col_index is set and out is None.")
        out_dt = None if out_dtype is None else _resolve_dtype_name(out_dtype)
        out = _alloc_like(targets, (int(targets.shape[0]), cols, 3), dtype=out_dt)
    rc_arr, rc_scalar = _split_reg_radius(rc2)
    _tenuon.biot_savart_open_polyline_tensor_into(
        targets,
        vertices,
        ray_dir,
        scale,
        rc_arr,
        rc_scalar,
        _coerce_index_array(src_group),
        _coerce_index_array(target_group),
        target_rc2,
        bool(use_cross_group),
        bool(include_segments),
        bool(include_rays),
        out,
        regularization,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
        _coerce_index_array(col_index),
    )
    return out


def biot_savart_open_polyline_tensor_batch(
    targets,
    vertices,
    ray_dir,
    *,
    rc2=0.0,
    include_segments: bool = True,
    include_rays: bool = True,
    regularization: str = "finite_scully",
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Assemble open-polyline velocity tensors across a batch of K cases.

    Parameters
    ----------
    targets : array_like
        Shared target coordinates, shape ``(N_t, 3)``.
    vertices : array_like or sequence of array_like
        Shared ordered polyline vertices, shape ``(N_s, n_verts, 3)`` or tuple/list.
    ray_dir : array_like
        Unit end-ray directions, shape ``(K, 3)`` or ``(K, N_s, 3)``.
    rc2 : float or array_like, default=0.0
        Squared smoothing core radius (scalar or shape ``(N_s,)``).
    include_segments, include_rays : bool, default=True
        Select whether finite segments and/or semi-infinite end rays are summed.
    regularization : str, default="finite_scully"
        Regularization model.
    out : array_like or None, optional
        Preallocated output tensor of shape ``(K, N_t, N_s, 3)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU worker thread count.

    Returns
    -------
    array_like
        Batched velocity tensors of shape ``(K, N_t, N_s, 3)``.
    """
    if out is None:
        out = _alloc_like(
            targets,
            (int(ray_dir.shape[0]), int(targets.shape[0]), _polyline_source_count(vertices), 3),
        )
    rc_arr, rc_scalar = _split_reg_radius(rc2)
    _tenuon.biot_savart_open_polyline_tensor_batch_into(
        targets,
        vertices,
        ray_dir,
        rc_arr,
        rc_scalar,
        bool(include_segments),
        bool(include_rays),
        out,
        regularization,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def biot_savart_segment_eval(
    targets,
    seg_a,
    seg_b,
    strength,
    reg_radius=0.0,
    *,
    regularization: str = "finite_scully",
    accumulate: str = "auto",
    out=None,
    stream=None,
    num_threads: int | None = None,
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
    accumulate : str, default="auto"
        Accumulation mode: ``"auto"`` (compensated FP32 for float32, FP64 for float64)
        or ``"float64"``.
    out : array_like or None, optional
        Preallocated output array of shape ``(N_t, 3)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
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
        targets, seg_a, seg_b, strength, reg_arr, reg_scalar, out,
        regularization, accumulate, _coerce_stream(stream), _coerce_num_threads(num_threads),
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
    num_threads: int | None = None,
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
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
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
        targets, normals, seg_a, seg_b, reg_arr, reg_scalar, out,
        regularization, _coerce_stream(stream), _coerce_num_threads(num_threads),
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
    accumulate: str = "auto",
    out=None,
    stream=None,
    num_threads: int | None = None,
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
        Regularization model: ``"finite_scully"``, ``"algebraic"``, or ``"cutoff"``.
    accumulate : str, default="auto"
        Accumulation mode: ``"auto"`` or ``"float64"``.
    out : array_like or None, optional
        Preallocated output array of shape ``(N_t, 3)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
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
        targets, origin, direction, strength, reg_arr, reg_scalar, out,
        regularization, accumulate, _coerce_stream(stream), _coerce_num_threads(num_threads),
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
    num_threads: int | None = None,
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
        Regularization model: ``"finite_scully"``, ``"algebraic"``, or ``"cutoff"``.
    layout : str, default="row_major"
        Output matrix layout when *out* is None: ``"row_major"`` or ``"col_major"``.
    out : array_like or None, optional
        Preallocated output matrix of shape ``(N_t, N_s)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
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
        targets, normals, origin, direction, reg_arr, reg_scalar, out,
        regularization, _coerce_stream(stream), _coerce_num_threads(num_threads),
    )
    return out


def axpby(alpha: float, x, beta: float, y, *, stream=None, num_threads: int | None = None):
    """Update ``y <- alpha * x + beta * y`` in place.

    Parameters
    ----------
    alpha, beta : float
        Scalar multipliers.
    x, y : array_like
        Contiguous arrays of identical size and dtype.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.

    Returns
    -------
    array_like
        The updated *y* array.
    """
    _tenuon.axpby(float(alpha), x, float(beta), y, _coerce_stream(stream), _coerce_num_threads(num_threads))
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
    num_threads: int | None = None,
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
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.

    Returns
    -------
    array_like
        Output array *w*.
    """
    if out is None:
        out = _alloc_like(x, tuple(x.shape))
    _tenuon.axpbypcz(
        float(alpha), x, float(beta), y, float(gamma), z, float(delta), out,
        _coerce_stream(stream), _coerce_num_threads(num_threads),
    )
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
    num_threads: int | None = None,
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
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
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
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return x


def _gather_indexed_corners(vertices, indices, n_verts):
    """Validate indexed mesh inputs and gather contiguous (M, 4, 3) corners on CPU or CUDA."""
    is_torch = hasattr(vertices, "is_cuda") and hasattr(vertices, "new_empty")
    is_cupy = hasattr(vertices, "__cuda_array_interface__") and not is_torch

    if is_torch:
        import torch

        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(f"Expected vertices of shape (V, 3), got {tuple(vertices.shape)}.")
        idx = indices if isinstance(indices, torch.Tensor) else torch.as_tensor(indices, device=vertices.device)
        if idx.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"Expected integer indices, got {idx.dtype}.")
        if idx.ndim != 2 or idx.shape[1] not in (3, 4):
            raise ValueError(f"Expected indices of shape (M, 3) or (M, 4), got {tuple(idx.shape)}.")
        n_v = int(vertices.shape[0])
        if idx.numel() > 0:
            if bool((idx < 0).any()) or bool((idx >= n_v).any()):
                raise ValueError(f"Vertex indices must lie in [0, {n_v}).")
        idx_long = idx.to(dtype=torch.int64, device=vertices.device)
        if idx_long.shape[1] == 3:
            idx4 = torch.cat([idx_long, idx_long[:, 2:3]], dim=1)
        else:
            idx4 = idx_long.clone()
            if n_verts is not None:
                nv = n_verts if isinstance(n_verts, torch.Tensor) else torch.as_tensor(n_verts, device=vertices.device)
                if tuple(nv.shape) != (idx4.shape[0],):
                    raise ValueError(f"Expected n_verts of shape ({idx4.shape[0]},), got {tuple(nv.shape)}.")
                if nv.numel() > 0 and bool(((nv != 3) & (nv != 4)).any()):
                    raise ValueError("All n_verts entries must be 3 or 4.")
                tri = nv == 3
                idx4[tri, 3] = idx4[tri, 2]
        return vertices[idx4].contiguous()

    if is_cupy:
        import cupy as cp

        verts = vertices
        if verts.ndim != 2 or verts.shape[1] != 3:
            raise ValueError(f"Expected vertices of shape (V, 3), got {verts.shape}.")
        idx = cp.asarray(indices)
        if not cp.issubdtype(idx.dtype, cp.integer):
            raise ValueError(f"Expected integer indices, got {idx.dtype}.")
        if idx.ndim != 2 or idx.shape[1] not in (3, 4):
            raise ValueError(f"Expected indices of shape (M, 3) or (M, 4), got {idx.shape}.")
        n_v = int(verts.shape[0])
        if idx.size > 0 and (bool((idx < 0).any()) or bool((idx >= n_v).any())):
            raise ValueError(f"Vertex indices must lie in [0, {n_v}).")
        if idx.shape[1] == 3:
            idx4 = cp.concatenate([idx, idx[:, 2:3]], axis=1)
        else:
            idx4 = idx.copy()
            if n_verts is not None:
                nv = cp.asarray(n_verts)
                if nv.shape != (idx4.shape[0],):
                    raise ValueError(f"Expected n_verts of shape ({idx4.shape[0]},), got {nv.shape}.")
                if nv.size > 0 and bool(((nv != 3) & (nv != 4)).any()):
                    raise ValueError("All n_verts entries must be 3 or 4.")
                tri = nv == 3
                idx4[tri, 3] = idx4[tri, 2]
        return cp.ascontiguousarray(verts[idx4])

    verts = np.asarray(vertices)
    idx = np.asarray(indices)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"Expected vertices of shape (V, 3), got {verts.shape}.")
    if not np.issubdtype(idx.dtype, np.integer):
        raise ValueError(f"Expected integer indices, got {idx.dtype}.")
    if idx.ndim != 2 or idx.shape[1] not in (3, 4):
        raise ValueError(f"Expected indices of shape (M, 3) or (M, 4), got {idx.shape}.")
    n_v = int(verts.shape[0])
    if idx.size > 0:
        if int(idx.min()) < 0 or int(idx.max()) >= n_v:
            raise ValueError(f"Vertex indices must lie in [0, {n_v}).")

    if idx.shape[1] == 3:
        idx4 = np.empty((idx.shape[0], 4), dtype=np.int64)
        idx4[:, :3] = idx
        idx4[:, 3] = idx[:, 2]
    else:
        idx4 = idx.astype(np.int64, copy=True)
        if n_verts is not None:
            nv = np.asarray(n_verts)
            if nv.shape != (idx.shape[0],):
                raise ValueError(f"Expected n_verts of shape ({idx.shape[0]},), got {nv.shape}.")
            if not np.issubdtype(nv.dtype, np.integer) or (nv.size > 0 and bool(np.any((nv != 3) & (nv != 4)))):
                raise ValueError("All n_verts entries must be 3 or 4.")
            tri = nv == 3
            idx4[tri, 3] = idx4[tri, 2]

    return np.ascontiguousarray(verts[idx4])


def precompute_polygons_3d(
    vertices,
    indices=None,
    n_verts=None,
    *,
    stream=None,
    num_threads: int | None = None,
) -> Polygon3DGeom:
    """Precompute planar 3D polygon geometry in float64 for Laplace layer operators.

    Accepts either direct float64 corner coordinates of shape ``(M, 4, 3)``
    (triangles with corner 3 equal to corner 2), or indexed float64 vertex
    coordinates ``(V, 3)`` with integer polygon vertex indices ``(M, 3)`` or
    ``(M, 4)``.

    Parameters
    ----------
    vertices : array_like
        Either direct polygon corners of shape ``(M, 4, 3)`` when *indices* is
        None, or shared vertex coordinates of shape ``(V, 3)`` (float64).
    indices : array_like or None, optional
        Integer polygon vertex indices of shape ``(M, 3)`` or ``(M, 4)``.
    n_verts : array_like or None, optional
        Optional per-polygon vertex count (3 or 4) of shape ``(M,)`` when
        *indices* has shape ``(M, 4)`` with mixed triangles and quads.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.

    Returns
    -------
    Polygon3DGeom
        Precomputed float64 geometry handle on the same backend as *vertices*.
    """
    st = _coerce_stream(stream)
    nt = _coerce_num_threads(num_threads)
    if indices is None:
        return _tenuon.precompute_polygons_3d_corners(vertices, st, nt)
    corners = _gather_indexed_corners(vertices, indices, n_verts)
    return _tenuon.precompute_polygons_3d_corners(corners, st, nt)


def laplace_polygon_matrices(
    targets,
    poly_geom: Polygon3DGeom,
    *,
    plane_limit: str = "minus_normal",
    far_field_ratio: float = 5.0,
    far_field_mode: str = "quadrupole",
    layout: str = "row_major",
    out_dtype=None,
    want_double: bool = True,
    want_single: bool = True,
    out_double=None,
    out_single=None,
    stream=None,
    num_threads: int | None = None,
):
    """Assemble double-layer and single-layer Laplace matrices in a fused FP64 pass.

    Assembly arithmetic always runs in float64. Set ``out_dtype="float32"`` (or
    pass float32 preallocated outputs) to store the assembled matrices in
    float32 and halve VRAM usage.

    Parameters
    ----------
    targets : array_like
        Target point coordinates, shape ``(N_t, 3)``, float64.
    poly_geom : Polygon3DGeom
        Precomputed float64 polygon geometry from :func:`precompute_polygons_3d`.
    plane_limit : str, default="minus_normal"
        On-plane jump limit: ``"minus_normal"``, ``"plus_normal"``, or
        ``"principal_value"``.
    far_field_ratio : float, default=5.0
        Strictly positive distance-to-diameter threshold for far-field multipole
        evaluation (note: switching at finite ratio produces an O((D/r)^3)
        discontinuity of roughly 1e-4 at r = 5*D; pass ``float("inf")`` for
        smooth exact integration everywhere).
    far_field_mode : str, default="quadrupole"
        Multipole order: ``"quadrupole"`` or ``"monopole"``.
    layout : str, default="row_major"
        Output matrix layout when allocating outputs: ``"row_major"`` or
        ``"col_major"``.
    out_dtype : str or dtype or None, optional
        Output matrix dtype (``"float64"`` or ``"float32"``) when allocating
        outputs. Defaults to ``"float64"``.
    want_double : bool, default=True
        When True, compute and return the double-layer matrix.
    want_single : bool, default=True
        When True, compute and return the single-layer matrix.
    out_double, out_single : array_like or None, optional
        Preallocated output matrices of shape ``(N_t, N_p)`` (float64 or
        float32). When both are None, the requested matrices are allocated and
        returned.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.

    Returns
    -------
    tuple of (array_like or None, array_like or None)
        ``(out_double, out_single)``.
    """
    if not want_double and not want_single:
        raise ValueError("At least one of want_double or want_single must be True.")
    if not want_double and out_double is not None:
        raise ValueError("out_double cannot be provided when want_double is False.")
    if not want_single and out_single is not None:
        raise ValueError("out_single cannot be provided when want_single is False.")
    if out_double is None and out_single is None:
        if layout not in ("row_major", "col_major"):
            raise ValueError(f"Unknown layout {layout!r}; expected 'row_major' or 'col_major'.")
        order = "C" if layout == "row_major" else "F"
        shp = (int(targets.shape[0]), int(poly_geom.count))
        if want_double:
            out_double = _alloc_like(targets, shp, order=order, dtype=out_dtype)
        if want_single:
            out_single = _alloc_like(targets, shp, order=order, dtype=out_dtype)

    _tenuon.laplace_polygon_matrices_into(
        targets,
        poly_geom,
        plane_limit,
        float(far_field_ratio),
        far_field_mode,
        out_double,
        out_single,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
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
    num_threads: int | None = None,
):
    """Evaluate matrix-free Laplace layer potential and gradient in float64.

    Parameters
    ----------
    targets : array_like
        Target coordinates, shape ``(N_t, 3)``, float64.
    poly_geom : Polygon3DGeom
        Precomputed float64 polygon geometry.
    single_density, double_density : array_like or None, optional
        Per-polygon single-layer and double-layer densities, shape ``(N_p,)``,
        float64.
    reg_radius : float, default=0.0
        Regularization radius for near-field double-layer boundary gradients.
        Zero uses exact singular cutoff matching Stokes' theorem finite part.
    plane_limit : str, default="minus_normal"
        On-plane jump limit flag.
    far_field_ratio : float, default=5.0
        Strictly positive far-field distance-to-diameter ratio threshold.
    far_field_mode : str, default="quadrupole"
        Multipole order: ``"quadrupole"`` or ``"monopole"``.
    out_phi : array_like or None, optional
        Preallocated scalar potential output, shape ``(N_t,)``, float64.
    out_grad : array_like or None, optional
        Preallocated gradient vector output, shape ``(N_t, 3)``, float64.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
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
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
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
    num_threads: int | None = None,
):
    """Compute matrix-free single-layer product ``B @ density`` in float64.

    Parameters
    ----------
    targets : array_like
        Target coordinates, shape ``(N_t, 3)``, float64.
    poly_geom : Polygon3DGeom
        Precomputed float64 polygon geometry.
    density : array_like
        Single-layer densities of shape ``(N_p,)`` or ``(N_p, K)``, float64.
    plane_limit : str, default="minus_normal"
        On-plane jump limit flag.
    far_field_ratio : float, default=5.0
        Strictly positive far-field distance-to-diameter threshold.
    far_field_mode : str, default="quadrupole"
        Multipole order: ``"quadrupole"`` or ``"monopole"``.
    out : array_like or None, optional
        Preallocated output of shape ``(N_t,)`` or ``(N_t, K)``, float64.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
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
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    if out is not None:
        return out
    return out_2d.reshape((nt,)) if is_1d else out_2d


def laplace_polygon_double_matvec(
    targets,
    poly_geom: Polygon3DGeom,
    density,
    *,
    far_field_ratio: float = 5.0,
    far_field_mode: str = _DEFAULT_FAR_FIELD_MODE,
    far_field_order: str | None = None,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Compute matrix-free double-layer product ``C @ density`` in float64.

    Parameters
    ----------
    targets : array_like
        Target coordinates, shape ``(N_t, 3)``, float64.
    poly_geom : Polygon3DGeom
        Precomputed float64 polygon geometry.
    density : array_like
        Double-layer densities of shape ``(N_p,)`` or ``(N_p, K)``, float64.
    far_field_ratio : float, default=5.0
        Strictly positive far-field distance-to-diameter threshold.
    far_field_mode : str, default="quadrupole"
        Multipole order: ``"quadrupole"`` or ``"monopole"``.
    far_field_order : str or None, optional
        Deprecated alias for *far_field_mode*.
    out : array_like or None, optional
        Preallocated output of shape ``(N_t,)`` or ``(N_t, K)``, float64.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU worker thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Matrix-free double-layer product matching the column rank of *density*.
    """
    ff_mode = _resolve_far_field_mode(far_field_mode, far_field_order)
    ndim = len(density.shape)
    if ndim not in (1, 2):
        raise ValueError(f"density must have shape (N_p,) or (N_p, K), got {density.shape}.")
    is_1d = ndim == 1
    mu_2d = density.reshape((-1, 1)) if is_1d else density
    nt = int(targets.shape[0])
    ncols = int(mu_2d.shape[1])
    if out is None:
        out_2d = _alloc_like(targets, (nt, ncols), dtype="float64")
    else:
        out_2d = out.reshape((nt, 1)) if is_1d else out

    _tenuon.laplace_polygon_double_matvec_into(
        targets,
        poly_geom,
        mu_2d,
        "minus_normal",
        float(far_field_ratio),
        ff_mode,
        out_2d,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    if out is not None:
        return out
    return out_2d.reshape((nt,)) if is_1d else out_2d


def laplace_polygon_pair_matvec(
    targets,
    geom_a: Polygon3DGeom,
    geom_b: Polygon3DGeom | None,
    pair_scale: float,
    double_density,
    *,
    far_field_ratio: float = 5.0,
    far_field_mode: str = _DEFAULT_FAR_FIELD_MODE,
    far_field_order: str | None = None,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Compute matrix-free paired double-layer product ``(C_a + pair_scale * C_b) @ double_density``.

    When *geom_b* is None, only polygon set A is evaluated.

    Parameters
    ----------
    targets : array_like
        Target coordinates, shape ``(N_t, 3)``, float64.
    geom_a : Polygon3DGeom
        Primary precomputed float64 polygon geometry.
    geom_b : Polygon3DGeom or None
        Secondary precomputed float64 polygon geometry with matching count, or None.
    pair_scale : float
        Scalar multiplier applied to *geom_b* contributions.
    double_density : array_like
        Double-layer densities of shape ``(N_p,)`` or ``(N_p, K)``, float64.
    far_field_ratio : float, default=5.0
        Strictly positive far-field distance-to-diameter threshold.
    far_field_mode : str, default="quadrupole"
        Multipole order: ``"quadrupole"`` or ``"monopole"``.
    far_field_order : str or None, optional
        Deprecated alias for *far_field_mode*.
    out : array_like or None, optional
        Preallocated output of shape ``(N_t,)`` or ``(N_t, K)``, float64.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU worker thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Matrix-free paired double-layer product matching the column rank of *double_density*.
    """
    ff_mode = _resolve_far_field_mode(far_field_mode, far_field_order)
    ndim = len(double_density.shape)
    if ndim not in (1, 2):
        raise ValueError(
            f"double_density must have shape (N_p,) or (N_p, K), got {double_density.shape}."
        )
    is_1d = ndim == 1
    mu_2d = double_density.reshape((-1, 1)) if is_1d else double_density
    nt = int(targets.shape[0])
    ncols = int(mu_2d.shape[1])
    if out is None:
        out_2d = _alloc_like(targets, (nt, ncols), dtype="float64")
    else:
        out_2d = out.reshape((nt, 1)) if is_1d else out

    _tenuon.laplace_polygon_pair_matvec_into(
        targets,
        geom_a,
        geom_b,
        float(pair_scale),
        mu_2d,
        "minus_normal",
        float(far_field_ratio),
        ff_mode,
        out_2d,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    if out is not None:
        return out
    return out_2d.reshape((nt,)) if is_1d else out_2d


def laplace_polygon_pair_system(
    targets,
    poly_geom_a: Polygon3DGeom,
    poly_geom_b: Polygon3DGeom | None = None,
    pair_scale: float = 1.0,
    density=None,
    *,
    plane_limit: str = "minus_normal",
    far_field_ratio: float = 5.0,
    far_field_mode: str = "quadrupole",
    layout: str = "row_major",
    out_dtype=None,
    want_double: bool = True,
    out_double=None,
    out_rhs=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate paired double-layer matrix and single-layer RHS in a fused pass.

    Computes ``Phi_D(A) + pair_scale * Phi_D(B)`` and/or
    ``(Phi_S(A) + pair_scale * Phi_S(B)) @ density`` in float64 arithmetic.
    When *poly_geom_b* is None, only polygon set A is evaluated.

    Parameters
    ----------
    targets : array_like
        Target point coordinates, shape ``(N_t, 3)``, float64.
    poly_geom_a : Polygon3DGeom
        Primary precomputed float64 polygon geometry.
    poly_geom_b : Polygon3DGeom or None, optional
        Secondary precomputed float64 polygon geometry with matching count.
    pair_scale : float, default=1.0
        Scalar multiplier applied to *poly_geom_b* contributions.
    density : array_like or None, optional
        Single-layer densities of shape ``(N_p,)`` or ``(N_p, K)``, float64.
    plane_limit : str, default="minus_normal"
        On-plane jump limit: ``"minus_normal"``, ``"plus_normal"``, or
        ``"principal_value"``.
    far_field_ratio : float, default=5.0
        Strictly positive far-field distance-to-diameter threshold.
    far_field_mode : str, default="quadrupole"
        Multipole order: ``"quadrupole"`` or ``"monopole"``.
    layout : str, default="row_major"
        Output matrix layout when allocating *out_double*: ``"row_major"`` or
        ``"col_major"``.
    out_dtype : str or dtype or None, optional
        Output dtype for *out_double* (``"float64"`` or ``"float32"``).
    want_double : bool, default=True
        Allocate and return *out_double* when *out_double* is None.
    out_double : array_like or None, optional
        Preallocated output matrix of shape ``(N_t, N_p)``.
    out_rhs : array_like or None, optional
        Preallocated output RHS of shape ``(N_t,)`` or ``(N_t, K)``, float64.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU OpenMP thread count (0 or None uses the default pool).

    Returns
    -------
    tuple of (array_like or None, array_like or None)
        ``(out_double, out_rhs)``.
    """
    nt = int(targets.shape[0])
    np_a = int(poly_geom_a.count)
    if out_double is None and want_double:
        if layout not in ("row_major", "col_major"):
            raise ValueError(f"Unknown layout {layout!r}; expected 'row_major' or 'col_major'.")
        order = "C" if layout == "row_major" else "F"
        out_double = _alloc_like(targets, (nt, np_a), order=order, dtype=out_dtype)

    is_1d = False
    sig_2d = None
    rhs_2d = None
    if density is not None:
        is_1d = len(density.shape) == 1
        sig_2d = density.reshape((-1, 1)) if is_1d else density
        ncols = int(sig_2d.shape[1])
        if out_rhs is None:
            rhs_2d = _alloc_like(targets, (nt, ncols), dtype="float64")
        else:
            rhs_2d = out_rhs.reshape((nt, 1)) if is_1d else out_rhs
    elif out_rhs is not None:
        raise ValueError("density must be provided when out_rhs is requested.")

    _tenuon.laplace_polygon_pair_system_into(
        targets,
        poly_geom_a,
        poly_geom_b,
        float(pair_scale),
        sig_2d,
        plane_limit,
        float(far_field_ratio),
        far_field_mode,
        out_double,
        rhs_2d,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    if out_rhs is None and rhs_2d is not None and is_1d:
        out_rhs_ret = rhs_2d.reshape((nt,))
    else:
        out_rhs_ret = out_rhs if out_rhs is not None else rhs_2d
    return out_double, out_rhs_ret


def laplace_polygon_double_sets(
    targets,
    poly_geoms,
    weights=None,
    *,
    plane_limit: str = "minus_normal",
    far_field_ratio: float = 5.0,
    far_field_mode: str = "quadrupole",
    layout: str = "row_major",
    out_dtype=None,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate a left-to-right weighted sum of double-layer polygon matrices.

    Parameters
    ----------
    targets : array_like
        Target point coordinates, shape ``(N_t, 3)``, float64.
    poly_geoms : sequence of Polygon3DGeom
        One or more precomputed float64 polygon geometry sets with matching counts.
    weights : array_like or None, optional
        Optional CPU float64 weights of shape ``(len(poly_geoms),)``.
    plane_limit : str, default="minus_normal"
        On-plane jump limit: ``"minus_normal"``, ``"plus_normal"``, or
        ``"principal_value"``.
    far_field_ratio : float, default=5.0
        Strictly positive far-field distance-to-diameter threshold.
    far_field_mode : str, default="quadrupole"
        Multipole order: ``"quadrupole"`` or ``"monopole"``.
    layout : str, default="row_major"
        Output matrix layout when *out* is None: ``"row_major"`` or ``"col_major"``.
    out_dtype : str or dtype or None, optional
        Output dtype (``"float64"`` or ``"float32"``).
    out : array_like or None, optional
        Preallocated output matrix of shape ``(N_t, N_p)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Weighted double-layer potential sum matrix of shape ``(N_t, N_p)``.
    """
    geoms_list = list(poly_geoms)
    if not geoms_list:
        raise ValueError("poly_geoms must contain at least one Polygon3DGeom.")
    nt = int(targets.shape[0])
    np_count = int(geoms_list[0].count)
    if out is None:
        if layout not in ("row_major", "col_major"):
            raise ValueError(f"Unknown layout {layout!r}; expected 'row_major' or 'col_major'.")
        order = "C" if layout == "row_major" else "F"
        out = _alloc_like(targets, (nt, np_count), order=order, dtype=out_dtype)
    w_arr = None if weights is None else np.ascontiguousarray(weights, dtype=np.float64)
    _tenuon.laplace_polygon_double_sets_into(
        targets,
        geoms_list,
        w_arr,
        plane_limit,
        float(far_field_ratio),
        far_field_mode,
        out,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def laplace_polygon_velocity_single(
    targets,
    poly_geom: Polygon3DGeom,
    *,
    plane_limit: str = "minus_normal",
    far_field_ratio: float = 5.0,
    far_field_mode: str = "quadrupole",
    out_dtype=None,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate unit-density single-layer velocity tensor ``+grad(Phi_S)``.

    Parameters
    ----------
    targets : array_like
        Target point coordinates, shape ``(N_t, 3)``, float64.
    poly_geom : Polygon3DGeom
        Precomputed float64 polygon geometry.
    plane_limit : str, default="minus_normal"
        On-plane jump limit for the normal component.
    far_field_ratio : float, default=5.0
        Strictly positive far-field distance-to-diameter threshold.
    far_field_mode : str, default="quadrupole"
        Multipole order: ``"quadrupole"`` or ``"monopole"``.
    out_dtype : str or dtype or None, optional
        Output dtype (``"float64"`` or ``"float32"``).
    out : array_like or None, optional
        Preallocated output array of shape ``(N_t, N_p, 3)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Velocity tensor of shape ``(N_t, N_p, 3)``.
    """
    nt = int(targets.shape[0])
    np_count = int(poly_geom.count)
    if out is None:
        out = _alloc_like(targets, (nt, np_count, 3), dtype=out_dtype)
    _tenuon.laplace_polygon_velocity_single_into(
        targets,
        poly_geom,
        plane_limit,
        float(far_field_ratio),
        far_field_mode,
        out,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def laplace_polygon_velocity_double(
    targets,
    poly_geom: Polygon3DGeom,
    *,
    reg_radius: float = 0.0,
    far_field_ratio: float = 5.0,
    far_field_mode: str = "quadrupole",
    out_dtype=None,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate unit-density double-layer velocity tensor ``+grad(Phi_D)``.

    Parameters
    ----------
    targets : array_like
        Target point coordinates, shape ``(N_t, 3)``, float64.
    poly_geom : Polygon3DGeom
        Precomputed float64 polygon geometry.
    reg_radius : float, default=0.0
        Edge core radius (<= 0 selects exact cutoff finite part).
    far_field_ratio : float, default=5.0
        Strictly positive far-field distance-to-diameter threshold.
    far_field_mode : str, default="quadrupole"
        Multipole order: ``"quadrupole"`` or ``"monopole"``.
    out_dtype : str or dtype or None, optional
        Output dtype (``"float64"`` or ``"float32"``).
    out : array_like or None, optional
        Preallocated output array of shape ``(N_t, N_p, 3)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Velocity tensor of shape ``(N_t, N_p, 3)``.
    """
    nt = int(targets.shape[0])
    np_count = int(poly_geom.count)
    if out is None:
        out = _alloc_like(targets, (nt, np_count, 3), dtype=out_dtype)
    _tenuon.laplace_polygon_velocity_double_into(
        targets,
        poly_geom,
        float(reg_radius),
        float(far_field_ratio),
        far_field_mode,
        out,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def matrix_copy_layout(
    a,
    *,
    layout: str = "col_major",
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Copy a 2-D matrix into the requested contiguous layout preserving bit patterns.

    Parameters
    ----------
    a : array_like
        Two-dimensional C- or F-contiguous float32 or float64 matrix.
    layout : str, default="col_major"
        Destination layout when *out* is None: ``"col_major"`` or ``"row_major"``.
    out : array_like or None, optional
        Preallocated writable destination matrix with matching shape and dtype.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Copied matrix in the destination layout.
    """
    if out is None:
        if layout not in ("row_major", "col_major"):
            raise ValueError(f"Unknown layout {layout!r}; expected 'row_major' or 'col_major'.")
        order = "C" if layout == "row_major" else "F"
        out = _alloc_like(a, (int(a.shape[0]), int(a.shape[1])), order=order)
    _tenuon.matrix_copy_layout_into(
        a, out, _coerce_stream(stream), _coerce_num_threads(num_threads)
    )
    return out


def matrix_add_layout(
    a,
    b,
    *,
    layout: str = "col_major",
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Add two 2-D matrices into the requested contiguous layout.

    Parameters
    ----------
    a, b : array_like
        Two-dimensional C- or F-contiguous float32 or float64 matrices of matching shape.
    layout : str, default="col_major"
        Destination layout when *out* is None: ``"col_major"`` or ``"row_major"``.
    out : array_like or None, optional
        Preallocated writable destination matrix with matching shape and dtype.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Sum matrix ``a + b`` in the destination layout.
    """
    if out is None:
        if layout not in ("row_major", "col_major"):
            raise ValueError(f"Unknown layout {layout!r}; expected 'row_major' or 'col_major'.")
        order = "C" if layout == "row_major" else "F"
        out = _alloc_like(a, (int(a.shape[0]), int(a.shape[1])), order=order)
    _tenuon.matrix_add_layout_into(
        a, b, out, _coerce_stream(stream), _coerce_num_threads(num_threads)
    )
    return out


def _split_rc2(rc2):
    """Split scalar or array squared core radius into (arr_or_none, scalar)."""
    if rc2 is None:
        return None, 0.0
    if isinstance(rc2, (int, float, np.floating, np.integer)):
        return None, float(rc2)
    arr = np.asarray(rc2) if not (hasattr(rc2, "ndim") and hasattr(rc2, "shape")) else rc2
    if arr.ndim == 0:
        return None, float(arr)
    return arr, 0.0


def biot_savart_closed_loop_eval(
    targets,
    corners,
    *,
    side_nodes=None,
    side_counts=None,
    weight=None,
    rc2=0.0,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate strength-weighted Biot-Savart velocity of closed 4-corner loops.

    Parameters
    ----------
    targets : array_like
        Target point coordinates, shape ``(N_t, 3)``.
    corners : array_like
        Cyclic loop corner coordinates, shape ``(N_s, 4, 3)``.
    side_nodes : array_like or None, optional
        Optional intermediate side-edge polyline nodes, shape ``(N_s, 2, K, 3)``.
    side_counts : array_like or None, optional
        Active intermediate node counts per side edge, shape ``(N_s, 2)``, int64.
    weight : array_like or None, optional
        Per-loop weights, shape ``(N_s,)``. None uses unit weight.
    rc2 : float or array_like, default=0.0
        Squared core radius: scalar, ``(N_s,)``, ``(C,)``, ``(N_t, N_s)``, or
        ``(N_t, C)`` with ``N_s % C == 0`` for periodic repetition.
    out : array_like or None, optional
        Preallocated output velocity array of shape ``(N_t, 3)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Induced velocity sum of shape ``(N_t, 3)``.
    """
    nt = int(targets.shape[0])
    if out is None:
        out = _alloc_like(targets, (nt, 3))
    rc2_arr, rc2_scalar = _split_rc2(rc2)
    _tenuon.biot_savart_closed_loop_eval_into(
        targets,
        corners,
        side_nodes,
        side_counts,
        weight,
        rc2_arr,
        rc2_scalar,
        out,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def biot_savart_closed_loop_normal_eval(
    targets,
    normals,
    corners,
    *,
    side_nodes=None,
    side_counts=None,
    weight=None,
    rc2=0.0,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate normal-projected Biot-Savart velocity of closed 4-corner loops.

    Fuses the closed-loop velocity evaluation and dot product with *normals*
    without allocating an ``(N_t, 3)`` intermediate buffer.

    Parameters
    ----------
    targets, normals : array_like
        Target point coordinates and projection vectors, shape ``(N_t, 3)``.
    corners : array_like
        Cyclic loop corner coordinates, shape ``(N_s, 4, 3)``.
    side_nodes : array_like or None, optional
        Optional intermediate side-edge polyline nodes, shape ``(N_s, 2, K, 3)``.
    side_counts : array_like or None, optional
        Active intermediate node counts per side edge, shape ``(N_s, 2)``, int64.
    weight : array_like or None, optional
        Per-loop weights, shape ``(N_s,)``. None uses unit weight.
    rc2 : float or array_like, default=0.0
        Squared core radius: scalar, ``(N_s,)``, ``(C,)``, ``(N_t, N_s)``, or
        ``(N_t, C)`` with ``N_s % C == 0`` for periodic repetition.
    out : array_like or None, optional
        Preallocated output vector of shape ``(N_t,)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Normal-projected induced velocity of shape ``(N_t,)``.
    """
    nt = int(targets.shape[0])
    if out is None:
        out = _alloc_like(targets, (nt,))
    rc2_arr, rc2_scalar = _split_rc2(rc2)
    _tenuon.biot_savart_closed_loop_normal_eval_into(
        targets,
        normals,
        corners,
        side_nodes,
        side_counts,
        weight,
        rc2_arr,
        rc2_scalar,
        out,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def biot_savart_closed_loop_matrix(
    targets,
    normals,
    corners,
    *,
    side_nodes=None,
    side_counts=None,
    rc2=0.0,
    layout: str = "row_major",
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Assemble normal-projected Biot-Savart influence matrix for closed 4-corner loops.

    Parameters
    ----------
    targets, normals : array_like
        Target point coordinates and projection vectors, shape ``(N_t, 3)``.
    corners : array_like
        Cyclic loop corner coordinates, shape ``(N_s, 4, 3)``.
    side_nodes, side_counts : array_like or None, optional
        Optional intermediate side-edge polyline nodes and int64 counts.
    rc2 : float or array_like, default=0.0
        Squared core radius: scalar, ``(N_s,)``, ``(C,)``, ``(N_t, N_s)``, or
        ``(N_t, C)`` with ``N_s % C == 0`` for periodic repetition.
    layout : str, default="row_major"
        Output matrix layout when *out* is None: ``"row_major"`` or ``"col_major"``.
    out : array_like or None, optional
        Preallocated output matrix of shape ``(N_t, N_s)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Normal-projected influence matrix of shape ``(N_t, N_s)``.
    """
    nt = int(targets.shape[0])
    ns = int(corners.shape[0])
    if out is None:
        if layout not in ("row_major", "col_major"):
            raise ValueError(f"Unknown layout {layout!r}; expected 'row_major' or 'col_major'.")
        order = "C" if layout == "row_major" else "F"
        out = _alloc_like(targets, (nt, ns), order=order)
    rc2_arr, rc2_scalar = _split_rc2(rc2)
    _tenuon.biot_savart_closed_loop_matrix_into(
        targets,
        normals,
        corners,
        side_nodes,
        side_counts,
        rc2_arr,
        rc2_scalar,
        out,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def biot_savart_closed_loop_tensor(
    targets,
    corners,
    *,
    side_nodes=None,
    side_counts=None,
    rc2=0.0,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate unit-weight Biot-Savart velocity tensor for closed 4-corner loops.

    Parameters
    ----------
    targets : array_like
        Target point coordinates, shape ``(N_t, 3)``.
    corners : array_like
        Cyclic loop corner coordinates, shape ``(N_s, 4, 3)``.
    side_nodes, side_counts : array_like or None, optional
        Optional intermediate side-edge polyline nodes and int64 counts.
    rc2 : float or array_like, default=0.0
        Squared core radius: scalar, ``(N_s,)``, ``(C,)``, ``(N_t, N_s)``, or
        ``(N_t, C)`` with ``N_s % C == 0`` for periodic repetition.
    out : array_like or None, optional
        Preallocated output tensor of shape ``(N_t, N_s, 3)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Velocity influence tensor of shape ``(N_t, N_s, 3)``.
    """
    nt = int(targets.shape[0])
    ns = int(corners.shape[0])
    if out is None:
        out = _alloc_like(targets, (nt, ns, 3))
    rc2_arr, rc2_scalar = _split_rc2(rc2)
    _tenuon.biot_savart_closed_loop_tensor_into(
        targets,
        corners,
        side_nodes,
        side_counts,
        rc2_arr,
        rc2_scalar,
        out,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def biot_savart_polyline_diff_eval(
    targets,
    paths,
    path_index,
    direction,
    *,
    weight=None,
    rc2=0.0,
    src_group=None,
    target_group=None,
    target_rc2=None,
    use_cross_group: bool = False,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate weighted velocity sum of curved polylines minus reference outgoing rays.

    Parameters
    ----------
    targets : array_like
        Target point coordinates, shape ``(N_t, 3)``.
    paths : array_like
        Polyline node coordinates, shape ``(N_p, L, 3)``.
    path_index : array_like
        Integer path index per source entry, shape ``(N_e,)`` (int32 or int64).
    direction : array_like
        Shared unit direction vector for reference semi-infinite rays, length 3.
    weight : array_like or None, optional
        Per-entry weights, shape ``(N_e,)``.
    rc2 : float or array_like, default=0.0
        Squared core radius (scalar or shape ``(N_e,)``).
    src_group, target_group, target_rc2 : array_like or None, optional
        Optional cross-group core regularization arrays.
    use_cross_group : bool, default=False
        Enable cross-group core radius addition when groups differ.
    out : array_like or None, optional
        Preallocated output velocity array of shape ``(N_t, 3)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Induced velocity difference sum of shape ``(N_t, 3)``.
    """
    nt = int(targets.shape[0])
    if out is None:
        out = _alloc_like(targets, (nt, 3))
    rc2_arr, rc2_scalar = _split_rc2(rc2)
    d = (float(direction[0]), float(direction[1]), float(direction[2]))
    _tenuon.biot_savart_polyline_diff_eval_into(
        targets,
        paths,
        path_index,
        d,
        weight,
        rc2_arr,
        rc2_scalar,
        src_group,
        target_group,
        target_rc2,
        bool(use_cross_group),
        out,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def biot_savart_polyline_diff_tensor(
    targets,
    paths,
    path_index,
    direction,
    *,
    rc2=0.0,
    src_group=None,
    target_group=None,
    target_rc2=None,
    use_cross_group: bool = False,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate unit-weight velocity tensor of curved polylines minus reference rays.

    Parameters
    ----------
    targets : array_like
        Target point coordinates, shape ``(N_t, 3)``.
    paths : array_like
        Polyline node coordinates, shape ``(N_p, L, 3)``.
    path_index : array_like
        Integer path index per source entry, shape ``(N_e,)`` (int32 or int64).
    direction : array_like
        Shared unit direction vector for reference semi-infinite rays, length 3.
    rc2 : float or array_like, default=0.0
        Squared core radius (scalar or shape ``(N_e,)``).
    src_group, target_group, target_rc2 : array_like or None, optional
        Optional cross-group core regularization arrays.
    use_cross_group : bool, default=False
        Enable cross-group core radius addition when groups differ.
    out : array_like or None, optional
        Preallocated output tensor of shape ``(N_t, N_e, 3)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Velocity difference tensor of shape ``(N_t, N_e, 3)``.
    """
    nt = int(targets.shape[0])
    ne = int(path_index.shape[0])
    if out is None:
        out = _alloc_like(targets, (nt, ne, 3))
    rc2_arr, rc2_scalar = _split_rc2(rc2)
    d = (float(direction[0]), float(direction[1]), float(direction[2]))
    _tenuon.biot_savart_polyline_diff_tensor_into(
        targets,
        paths,
        path_index,
        d,
        rc2_arr,
        rc2_scalar,
        src_group,
        target_group,
        target_rc2,
        bool(use_cross_group),
        out,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def biot_savart_open_polyline_masked_forward(
    targets,
    seg_a,
    seg_b,
    end_a,
    end_b,
    ray_dir,
    src_rc2,
    *,
    target_vec=None,
    target_rc2=None,
    src_group=None,
    target_group=None,
    target_id=None,
    src_id=None,
    target_edge=None,
    edge_a=None,
    edge_b=None,
    weight=None,
    col_index=None,
    node_a=None,
    node_b=None,
    node_flags=None,
    edge_ka=None,
    edge_kb=None,
    chain_end_a=None,
    chain_end_b=None,
    chain_next=None,
    n_cols: int | None = None,
    matrix_mode: bool = False,
    use_cross_group: bool = False,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate masked 5-part open-polyline Biot-Savart matrix rows or vector sums.

    Supports optional split side nodes and continuation chains with
    topology exclusion masks matching :func:`biot_savart_open_polyline_vjp`.

    Parameters
    ----------
    targets : array_like
        Target point coordinates, shape ``(N_t, 3)``.
    seg_a, seg_b, end_a, end_b, ray_dir : array_like
        Source polyline segment endpoints, outer endpoints, and unit ray
        directions, each of shape ``(N_s, 3)``.
    src_rc2 : array_like
        Squared source core radii, shape ``(N_s,)``.
    target_vec : array_like or None, optional
        Projection vectors of shape ``(N_t, 3)`` when *matrix_mode* is True.
    target_rc2 : array_like or None, optional
        Cross-group squared target core radii, shape ``(N_t,)``.
    src_group, target_group : array_like or None, optional
        Integer group identifiers for cross-group cores.
    target_id, src_id, target_edge, edge_a, edge_b : array_like or None, optional
        Integer topology exclusion identifiers.
    weight : array_like or None, optional
        Source scalar weights, shape ``(N_s,)``.
    col_index : array_like or None, optional
        Destination column indices for matrix mode, shape ``(N_s,)``.
    node_a, node_b, node_flags, edge_ka, edge_kb : array_like or None, optional
        Optional intermediate side split nodes, flags, and edge identifiers.
    chain_end_a, chain_end_b, chain_next : array_like or None, optional
        Optional chain continuation endpoints and flags.
    n_cols : int or None, optional
        Output column count in matrix mode. Defaults to ``N_s``.
    matrix_mode : bool, default=False
        If True, assemble matrix of shape ``(N_t, n_cols)``. Otherwise return
        vector sum of shape ``(N_t, 3)``.
    use_cross_group : bool, default=False
        Enable cross-group core addition when groups differ.
    out : array_like or None, optional
        Optional preallocated output array.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Matrix of shape ``(N_t, n_cols)`` or vector sum of shape ``(N_t, 3)``.
    """
    nt = int(targets.shape[0])
    ns = int(seg_a.shape[0])
    nc = ns if n_cols is None else int(n_cols)
    if out is None:
        out = _alloc_like(targets, (nt, nc) if matrix_mode else (nt, 3))
    _tenuon.biot_savart_open_polyline_masked_forward_into(
        targets,
        target_vec,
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
        node_a,
        node_b,
        node_flags,
        edge_ka,
        edge_kb,
        chain_end_a,
        chain_end_b,
        chain_next,
        nc,
        bool(matrix_mode),
        bool(use_cross_group),
        out,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def biot_savart_open_polyline_vjp(
    targets,
    target_vec,
    seg_a,
    seg_b,
    end_a,
    end_b,
    ray_dir,
    src_rc2,
    *,
    target_rc2=None,
    src_group=None,
    target_group=None,
    target_id=None,
    src_id=None,
    target_edge=None,
    edge_a=None,
    edge_b=None,
    weight=None,
    col_index=None,
    adj_matrix=None,
    node_a=None,
    node_b=None,
    node_flags=None,
    edge_ka=None,
    edge_kb=None,
    chain_end_a=None,
    chain_end_b=None,
    chain_next=None,
    use_cross_group: bool = False,
    stream=None,
    num_threads: int | None = None,
):
    """Compute deterministic reverse-mode VJP of masked open-polyline Biot-Savart.

    Uses a fixed row-block partition depending only on ``N_t`` and sums source
    block contributions in ascending order, so outputs are bitwise identical
    across CPU thread counts.

    Parameters
    ----------
    targets, target_vec : array_like
        Target positions and projection/adjoint vectors, shape ``(N_t, 3)``.
    seg_a, seg_b, end_a, end_b, ray_dir : array_like
        Source polyline geometry arrays, shape ``(N_s, 3)``.
    src_rc2 : array_like
        Squared source core radii, shape ``(N_s,)``.
    adj_matrix : array_like or None, optional
        Matrix-mode output adjoint of shape ``(N_t, n_cols)``. None selects
        vector-eval mode where *target_vec* holds the output velocity adjoint.
    node_a, node_b, node_flags, edge_ka, edge_kb : array_like or None, optional
        Optional intermediate side split nodes, flags, and edge identifiers.
    chain_end_a, chain_end_b, chain_next : array_like or None, optional
        Optional chain continuation endpoints and flags.
    use_cross_group : bool, default=False
        Enable cross-group core addition when groups differ.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    tuple of array_like
        ``(g_targets, g_vec, g_target_rc2, g_seg_a, g_seg_b, g_end_a, g_end_b,
        g_ray_dir, g_src_rc2, g_weight)``, plus ``(g_node_a, g_node_b)`` when
        split nodes are provided, plus ``(g_chain_end_a, g_chain_end_b)`` when
        chain endpoints are provided.
    """
    nt = int(targets.shape[0])
    ns = int(seg_a.shape[0])
    has_nodes = node_a is not None and node_b is not None
    has_chain = chain_end_a is not None and chain_end_b is not None
    t3, s3 = (nt, 3), (ns, 3)
    (
        g_targets, g_vec, g_target_rc2, g_seg_a, g_seg_b, g_end_a, g_end_b, g_ray_dir, g_src_rc2, g_weight,
    ) = _alloc_group(targets, (t3, t3, (nt,), s3, s3, s3, s3, s3, (ns,), (ns,)))
    g_node_a, g_node_b = _alloc_group(targets, (s3, s3)) if has_nodes else (None, None)
    g_chain_end_a, g_chain_end_b = _alloc_group(targets, (s3, s3)) if has_chain else (None, None)

    _tenuon.biot_savart_open_polyline_vjp_into(
        targets,
        target_vec,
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
        adj_matrix,
        node_a,
        node_b,
        node_flags,
        edge_ka,
        edge_kb,
        chain_end_a,
        chain_end_b,
        chain_next,
        bool(use_cross_group),
        g_targets,
        g_vec,
        g_target_rc2,
        g_seg_a,
        g_seg_b,
        g_end_a,
        g_end_b,
        g_ray_dir,
        g_src_rc2,
        g_weight,
        g_node_a,
        g_node_b,
        g_chain_end_a,
        g_chain_end_b,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    res = (
        g_targets,
        g_vec,
        g_target_rc2,
        g_seg_a,
        g_seg_b,
        g_end_a,
        g_end_b,
        g_ray_dir,
        g_src_rc2,
        g_weight,
    )
    if has_chain:
        return res + (g_node_a, g_node_b, g_chain_end_a, g_chain_end_b)
    if has_nodes:
        return res + (g_node_a, g_node_b)
    return res


def biot_savart_2d_proj_vjp(
    targets,
    normals,
    sources,
    strength,
    axis,
    adj_out,
    *,
    rc2=0.0,
    src_group=None,
    target_group=None,
    target_rc2=None,
    use_cross_group: bool = False,
    stream=None,
    num_threads: int | None = None,
):
    """Compute deterministic reverse-mode VJP of :func:`biot_savart_2d_proj`.

    Parameters
    ----------
    targets, normals : array_like
        Target coordinates and unit projection vectors, shape ``(N_t, 3)``.
    sources : array_like
        Source point coordinates, shape ``(N_s, 3)``.
    strength : array_like
        Per-source scalar strengths, shape ``(N_s,)``.
    axis : array_like
        Unit projection axis vector of length 3.
    adj_out : array_like
        Output adjoint vector of shape ``(N_t,)``.
    rc2 : float or array_like, default=0.0
        Squared core radius (scalar or shape ``(N_s,)``).
    src_group, target_group, target_rc2 : array_like or None, optional
        Optional cross-group core regularization arrays.
    use_cross_group : bool, default=False
        Enable cross-group core addition when groups differ.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    tuple of array_like
        ``(g_targets, g_normals, g_target_rc2, g_sources, g_weight, g_src_rc2,
        g_axis)``.
    """
    nt = int(targets.shape[0])
    ns = int(sources.shape[0])
    g_targets, g_normals, g_target_rc2, g_sources, g_weight, g_src_rc2, g_axis = _alloc_group(
        targets, ((nt, 3), (nt, 3), (nt,), (ns, 3), (ns,), (ns,), (3,)))
    rc2_arr, rc2_scalar = _split_rc2(rc2)
    ax = (float(axis[0]), float(axis[1]), float(axis[2]))
    _tenuon.biot_savart_2d_proj_vjp_into(
        targets,
        normals,
        sources,
        strength,
        ax,
        rc2_arr,
        rc2_scalar,
        src_group,
        target_group,
        target_rc2,
        bool(use_cross_group),
        adj_out,
        g_targets,
        g_normals,
        g_target_rc2,
        g_sources,
        g_weight,
        g_src_rc2,
        g_axis,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return g_targets, g_normals, g_target_rc2, g_sources, g_weight, g_src_rc2, g_axis


def _alloc_typed_like(ref, shape: tuple[int, ...], kind: str):
    """Allocate a C-contiguous bool, int32, or int64 array on the same device as *ref*."""
    if kind == "bool":
        np_dt = np.bool_
    elif kind == "int32":
        np_dt = np.int32
    else:
        np_dt = np.int64
    if type(ref) is np.ndarray:
        return np.empty(shape, dtype=np_dt, order="C")
    if isinstance(ref, np.ndarray):
        return np.empty(shape, dtype=np_dt, order="C")
    if isinstance(ref, _tenuon_ext.DeviceBuffer):
        if kind == "int32":
            return _tenuon_ext.DeviceBuffer(shape, dtype="int32", backend=ref.backend)
        raise TypeError(f"DeviceBuffer does not support temporary dtype '{kind}'")
    if hasattr(ref, "new_empty"):
        import torch

        if kind == "bool":
            t_dt = torch.bool
        elif kind == "int32":
            t_dt = torch.int32
        else:
            t_dt = torch.int64
        return ref.new_empty(shape, dtype=t_dt)
    if hasattr(ref, "__cuda_array_interface__"):
        import cupy as cp

        if kind == "bool":
            cp_dt = cp.bool_
        elif kind == "int32":
            cp_dt = cp.int32
        else:
            cp_dt = cp.int64
        return cp.empty(shape, dtype=cp_dt, order="C")
    return np.empty(shape, dtype=np_dt, order="C")


def _ensure_int64_contig(arr):
    """Return *arr* as a C-contiguous int64 array on the same device."""
    if type(arr) is np.ndarray and arr.dtype == _INT64_DTYPE and arr.flags.c_contiguous:
        return arr
    if type(arr) is np.ndarray:
        return np.ascontiguousarray(arr, dtype=_INT64_DTYPE)
    if isinstance(arr, np.ndarray):
        if arr.dtype == np.int64 and arr.flags.c_contiguous:
            return arr
        return np.ascontiguousarray(arr, dtype=np.int64)
    if hasattr(arr, "new_empty"):
        import torch

        if arr.dtype == torch.int64 and arr.is_contiguous():
            return arr
        return arr.to(dtype=torch.int64).contiguous()
    if hasattr(arr, "__cuda_array_interface__"):
        import cupy as cp

        return cp.ascontiguousarray(arr, dtype=cp.int64)
    return np.ascontiguousarray(arr, dtype=np.int64)


def laplace_2d_segment_stream_linear(
    targets,
    seg_start,
    seg_end,
    *,
    mirror_y_sign: float = 0.0,
    clean_eta_tol: float = 1.0e-12,
    out_1=None,
    out_2=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate linear-density 2D logarithmic stream-function influence matrices.

    Parameters
    ----------
    targets : array_like
        Target coordinates, shape ``(N_t, 2)``.
    seg_start, seg_end : array_like
        Segment start and end coordinates, shape ``(N_s, 2)``.
    mirror_y_sign : float, default=0.0
        Multiplier for the reflected image segment across ``y = 0`` (0 disables).
    clean_eta_tol : float, default=1e-12
        Relative normal-distance tolerance below which ``eta`` snaps to ``+0``
        for the primary segment.
    out_1, out_2 : array_like or None, optional
        Optional preallocated output arrays of shape ``(N_t, N_s)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    tuple of array_like
        ``(psi_1, psi_2)`` matrices of shape ``(N_t, N_s)``.
    """
    nt = int(targets.shape[0])
    ns = int(seg_start.shape[0])
    o1 = _alloc_like(targets, (nt, ns)) if out_1 is None else out_1
    o2 = _alloc_like(targets, (nt, ns)) if out_2 is None else out_2
    _tenuon.laplace_2d_segment_stream_linear_into(
        targets,
        seg_start,
        seg_end,
        float(mirror_y_sign),
        float(clean_eta_tol),
        o1,
        o2,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return o1, o2


def laplace_2d_segment_stream_const(
    targets,
    seg_start,
    seg_end,
    *,
    branch: str = "neg_normal",
    include_theta: bool = False,
    mirror_y_sign: float = 0.0,
    clean_eta_tol: float = 1.0e-12,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate constant-density 2D angular stream-function influence matrix.

    Parameters
    ----------
    targets : array_like
        Target coordinates, shape ``(N_t, 2)``.
    seg_start, seg_end : array_like
        Segment start and end coordinates, shape ``(N_s, 2)``.
    branch : {'neg_normal', 'pos_tangent', 'global_neg_y'}, default='neg_normal'
        Branch-cut convention for the multivalued polar angle integral.
    include_theta : bool, default=False
        Add ``theta * L / (2 * pi)`` to convert from local to global angle.
    mirror_y_sign : float, default=0.0
        Multiplier for the reflected image segment across ``y = 0`` (uses
        ``'global_neg_y'`` branch when nonzero).
    clean_eta_tol : float, default=1e-12
        Relative normal-distance tolerance below which ``eta`` snaps to ``+0``.
    out : array_like or None, optional
        Optional preallocated output array of shape ``(N_t, N_s)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Stream-function influence matrix of shape ``(N_t, N_s)``.
    """
    nt = int(targets.shape[0])
    ns = int(seg_start.shape[0])
    o = _alloc_like(targets, (nt, ns)) if out is None else out
    _tenuon.laplace_2d_segment_stream_const_into(
        targets,
        seg_start,
        seg_end,
        str(branch),
        bool(include_theta),
        float(mirror_y_sign),
        float(clean_eta_tol),
        o,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return o


def laplace_2d_segment_velocity_linear(
    targets,
    seg_start,
    seg_end,
    *,
    mirror_y_sign: float = 0.0,
    clean_eta_tol: float = 1.0e-12,
    out_1=None,
    out_2=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate linear-density 2D segment velocity influence tensors.

    Parameters
    ----------
    targets : array_like
        Target coordinates, shape ``(N_t, 2)``.
    seg_start, seg_end : array_like
        Segment start and end coordinates, shape ``(N_s, 2)``.
    mirror_y_sign : float, default=0.0
        Multiplier for the reflected image segment across ``y = 0`` (0 disables).
    clean_eta_tol : float, default=1e-12
        Relative normal-distance tolerance below which ``eta`` snaps to ``+0``.
    out_1, out_2 : array_like or None, optional
        Optional preallocated output arrays of shape ``(N_t, 2, N_s)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    tuple of array_like
        ``(g1, g2)`` tensors of shape ``(N_t, 2, N_s)``.
    """
    nt = int(targets.shape[0])
    ns = int(seg_start.shape[0])
    o1 = _alloc_like(targets, (nt, 2, ns)) if out_1 is None else out_1
    o2 = _alloc_like(targets, (nt, 2, ns)) if out_2 is None else out_2
    _tenuon.laplace_2d_segment_velocity_linear_into(
        targets,
        seg_start,
        seg_end,
        float(mirror_y_sign),
        o1,
        o2,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
        float(clean_eta_tol),
    )
    return o1, o2


def laplace_2d_segment_velocity_const(
    targets,
    seg_start,
    seg_end,
    *,
    mirror_y_sign: float = 0.0,
    clean_eta_tol: float = 1.0e-12,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate constant-density 2D segment velocity influence tensor.

    Parameters
    ----------
    targets : array_like
        Target coordinates, shape ``(N_t, 2)``.
    seg_start, seg_end : array_like
        Segment start and end coordinates, shape ``(N_s, 2)``.
    mirror_y_sign : float, default=0.0
        Multiplier for the reflected image segment across ``y = 0`` (0 disables).
    clean_eta_tol : float, default=1e-12
        Relative normal-distance tolerance below which ``eta`` snaps to ``+0``.
    out : array_like or None, optional
        Optional preallocated output array of shape ``(N_t, 2, N_s)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Velocity influence tensor of shape ``(N_t, 2, N_s)``.
    """
    nt = int(targets.shape[0])
    ns = int(seg_start.shape[0])
    o = _alloc_like(targets, (nt, 2, ns)) if out is None else out
    _tenuon.laplace_2d_segment_velocity_const_into(
        targets,
        seg_start,
        seg_end,
        float(mirror_y_sign),
        float(clean_eta_tol),
        o,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return o


def laplace_2d_segment_velocity_eval_into(
    targets,
    seg_start,
    seg_end,
    strength_1=None,
    strength_2=None,
    const_strength=None,
    mirror_y_linear_sign: float = 0.0,
    mirror_y_const_sign: float = 0.0,
    clean_eta_tol: float = 1.0e-12,
    *,
    out,
    stream=None,
    num_threads: int = 0,
):
    """Write matrix-free 2D segment velocity sums into *out*.

    Allocates no arrays and forwards directly to the compiled kernel.
    Because ``out`` is required and follows optional parameters in the native
    signature, ``out``, ``stream``, and ``num_threads`` are keyword-only.

    Parameters
    ----------
    targets : array_like
        Target coordinates, shape ``(N_t, 2)``, C-contiguous.
    seg_start, seg_end : array_like
        Segment start and end coordinates, shape ``(N_s, 2)``, C-contiguous.
    strength_1, strength_2 : array_like or None, optional
        Linear sheet start and end strengths, shape ``(N_s,)``.
    const_strength : array_like or None, optional
        Constant sheet strengths, shape ``(N_s,)``.
    mirror_y_linear_sign : float, default=0.0
        Mirror multiplier across ``y = 0`` for the linear term.
    mirror_y_const_sign : float, default=0.0
        Mirror multiplier across ``y = 0`` for the constant term.
    clean_eta_tol : float, default=1e-12
        Relative normal-distance tolerance below which ``eta`` snaps to ``+0``.
    out : array_like
        Preallocated C-contiguous output array of shape ``(N_t, 2)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int, default=0
        CPU worker thread count (0 uses the active default pool setting).

    Returns
    -------
    array_like
        The same *out* buffer passed by the caller.
    """
    _tenuon.laplace_2d_segment_velocity_eval_into(
        targets,
        seg_start,
        seg_end,
        strength_1,
        strength_2,
        const_strength,
        float(mirror_y_linear_sign),
        float(mirror_y_const_sign),
        float(clean_eta_tol),
        out,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def laplace_2d_segment_velocity_eval(
    targets,
    seg_start,
    seg_end,
    strength_1,
    strength_2=None,
    *,
    const_strength=None,
    mirror_y_linear_sign: float = 0.0,
    mirror_y_const_sign: float = 0.0,
    clean_eta_tol: float = 1.0e-12,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate matrix-free 2D velocity induced by linear and optional constant sheets.

    Parameters
    ----------
    targets : array_like
        Target coordinates, shape ``(N_t, 2)``.
    seg_start, seg_end : array_like
        Segment start and end coordinates, shape ``(N_s, 2)``.
    strength_1 : array_like or None
        Linear sheet start strength, shape ``(N_s,)``.
    strength_2 : array_like or None, optional
        Linear sheet end strength, shape ``(N_s,)``.
    const_strength : array_like or None, optional
        Optional constant sheet strength, shape ``(N_s,)``.
    mirror_y_linear_sign : float, default=0.0
        Mirror multiplier across ``y = 0`` for the linear term.
    mirror_y_const_sign : float, default=0.0
        Mirror multiplier across ``y = 0`` for the constant term.
    clean_eta_tol : float, default=1e-12
        Relative normal-distance tolerance below which ``eta`` snaps to ``+0``.
    out : array_like or None, optional
        Optional preallocated output array of shape ``(N_t, 2)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Induced velocity array of shape ``(N_t, 2)``.
    """
    nt = int(targets.shape[0])
    o = _alloc_like(targets, (nt, 2)) if out is None else out
    _tenuon.laplace_2d_segment_velocity_eval_into(
        targets,
        seg_start,
        seg_end,
        strength_1,
        strength_2,
        const_strength,
        float(mirror_y_linear_sign),
        float(mirror_y_const_sign),
        float(clean_eta_tol),
        o,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return o


def block3_schur_reduce(
    jac,
    rhs,
    order,
    parents,
    *,
    stream=None,
    num_threads: int | None = None,
):
    """Eliminate local DOFs ``(3g, 3g+2)`` of a batched 3-DOF block-DAG system.

    Parameters
    ----------
    jac : array_like
        System matrices, shape ``(B, 3N, 3N)``.
    rhs : array_like
        Right-hand sides, shape ``(B, 3N)``.
    order : array_like
        Topological elimination order per batch item, shape ``(B, N)``.
    parents : array_like
        At most two upstream parent node indices per node (``-1`` if absent),
        shape ``(B, N, 2)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    tuple of array_like
        ``(a, b, bad, pivots, scale)`` with shapes ``(3, B, N, N)``,
        ``(3, B, N)``, ``(B,)`` (bool), ``(B, N, 2)`` (int64), and
        ``(B, N, 2, 3)``.
    """
    batch = int(rhs.shape[0])
    n = int(rhs.shape[1]) // 3
    order_i = _ensure_int64_contig(order)
    parents_i = _ensure_int64_contig(parents)
    a = _alloc_like(jac, (3, batch, n, n))
    b = _alloc_like(jac, (3, batch, n))
    bad = _alloc_typed_like(jac, (batch,), "bool")
    pivots = _alloc_typed_like(jac, (batch, n, 2), "int64")
    scale = _alloc_like(jac, (batch, n, 2, 3))
    _tenuon.block3_schur_reduce_into(
        jac,
        rhs,
        order_i,
        parents_i,
        a,
        b,
        bad,
        pivots,
        scale,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return a, b, bad, pivots, scale


def block3_schur_rhs_reduce_into(
    jac,
    rhs,
    order,
    parents,
    b0,
    bad,
    pivots,
    scale,
    b,
    stream=None,
    num_threads: int = 0,
):
    """Apply saved 3-DOF block-DAG Schur RHS elimination directly into *b*.

    Allocates no arrays and forwards directly to the compiled kernel.
    Integer index inputs (*order*, *parents*, *pivots*) must be contiguous
    ``int64`` arrays, and *bad* must be a contiguous ``bool`` array.

    Parameters
    ----------
    jac : array_like
        System matrices, shape ``(B, 3N, 3N)``, C-contiguous.
    rhs : array_like
        New right-hand sides, shape ``(B, 3N)``, C-contiguous.
    order : array_like
        Topological elimination order, shape ``(B, N)``, contiguous ``int64``.
    parents : array_like
        Parent indices per node, shape ``(B, N, 2)``, contiguous ``int64``.
    b0 : array_like
        Right-hand sides from factorization, shape ``(3, B, N)``, C-contiguous.
    bad : array_like
        Singularity flags, shape ``(B,)``, contiguous ``bool``.
    pivots : array_like
        Saved pivot row indices, shape ``(B, N, 2)``, contiguous ``int64``.
    scale : array_like
        Saved elimination factors, shape ``(B, N, 2, 3)``, C-contiguous.
    b : array_like
        Preallocated output buffer, shape ``(3, B, N)``, C-contiguous.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int, default=0
        CPU worker thread count (0 uses the active default pool setting).

    Returns
    -------
    array_like
        The same *b* buffer passed by the caller.
    """
    _tenuon.block3_schur_rhs_reduce_into(
        jac,
        rhs,
        order,
        parents,
        b0,
        bad,
        pivots,
        scale,
        b,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return b


def block3_schur_rhs_reduce(
    jac,
    rhs,
    order,
    parents,
    b0,
    bad,
    pivots,
    scale,
    *,
    stream=None,
    num_threads: int | None = None,
):
    """Apply saved 3-DOF block-DAG Schur elimination operations to a new RHS.

    Parameters
    ----------
    jac : array_like
        System matrices, shape ``(B, 3N, 3N)``.
    rhs : array_like
        New right-hand sides, shape ``(B, 3N)``.
    order : array_like
        Topological elimination order per batch item, shape ``(B, N)``.
    parents : array_like
        Upstream parent indices per node, shape ``(B, N, 2)``.
    b0 : array_like
        Right-hand sides from the initial factorization, shape ``(3, B, N)``.
    bad : array_like
        Boolean singularity flags, shape ``(B,)``.
    pivots : array_like
        Saved pivot row indices, shape ``(B, N, 2)``.
    scale : array_like
        Saved pivot values and elimination factors, shape ``(B, N, 2, 3)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Reduced right-hand side array ``b`` of shape ``(3, B, N)``.
    """
    order_i = _ensure_int64_contig(order)
    parents_i = _ensure_int64_contig(parents)
    pivots_i = _ensure_int64_contig(pivots)
    b = _alloc_like(jac, tuple(b0.shape))
    _tenuon.block3_schur_rhs_reduce_into(
        jac,
        rhs,
        order_i,
        parents_i,
        b0,
        bad,
        pivots_i,
        scale,
        b,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return b


def block3_schur_recover(
    a,
    b,
    x1,
    bad,
    *,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Recover local DOFs ``(3g, 3g+2)`` from the reduced solution ``x1``.

    Parameters
    ----------
    a : array_like
        Elimination coefficients, shape ``(3, B, N, N)``.
    b : array_like
        Elimination right-hand sides, shape ``(3, B, N)``.
    x1 : array_like
        Reduced system solution, shape ``(B, N)``.
    bad : array_like
        Boolean singularity flags, shape ``(B,)``.
    out : array_like or None, optional
        Optional preallocated output array of shape ``(B, 3N)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Full solution array of shape ``(B, 3N)``.
    """
    batch = int(x1.shape[0])
    n = int(x1.shape[1])
    o = _alloc_like(a, (batch, 3 * n)) if out is None else out
    _tenuon.block3_schur_recover_into(
        a,
        b,
        x1,
        bad,
        o,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return o


def sparse_dense_chain_update(
    jac,
    ju,
    dd_dx,
    dd_du,
    mat_m,
    *,
    stream=None,
    num_threads: int | None = None,
):
    """Update columns ``3j+1`` of ``jac`` in place via sparse-dense chain rule.

    Computes ``jac[b, r, 3j+1] = jac[b, r, 3j+1] * dd_dx[b, j] + sum_k g[k] * mat_m[b, k, j]``
    with ``g[k] = ju[b, r, k] + jac[b, r, 3k+1] * dd_du[b, k]``, skipping zero ``g[k]``.

    Parameters
    ----------
    jac : array_like
        Jacobian array updated in place, shape ``(B, 3N, 3N)``.
    ju : array_like
        Sensitivity with respect to the coupled variable, shape ``(B, 3N, N)``.
    dd_dx, dd_du : array_like
        Chain derivatives, shape ``(B, N)``.
    mat_m : array_like
        Dense coupling sensitivity matrix, shape ``(B, N, N)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        The updated ``jac`` array.
    """
    _tenuon.sparse_dense_chain_update_into(
        jac,
        ju,
        dd_dx,
        dd_du,
        mat_m,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return jac


def linear_residual_check(
    jac,
    rhs,
    step,
    *,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Check row-wise backward error for a batched linear solve.

    Parameters
    ----------
    jac : array_like
        System matrices, shape ``(B, M, M)``.
    rhs : array_like
        Right-hand sides, shape ``(B, M)``.
    step : array_like
        Candidate solutions, shape ``(B, M)``.
    out : array_like or None, optional
        Optional preallocated bool output array of shape ``(B,)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Boolean mask of shape ``(B,)`` marking cases that pass every row bound.
    """
    batch = int(rhs.shape[0])
    o = _alloc_typed_like(jac, (batch,), "bool") if out is None else out
    _tenuon.linear_residual_check_into(
        jac,
        rhs,
        step,
        o,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return o


def laplace_line_singularity_eval_into(
    targets,
    sources,
    monopole,
    dipole,
    out,
    stream=None,
    num_threads: int = 0,
):
    """Write 3D point monopole and dipole Laplace vector sums into *out*.

    Allocates no arrays and forwards directly to the compiled kernel.

    Parameters
    ----------
    targets : array_like
        Evaluation point coordinates, shape ``(N_t, 3)``, C-contiguous.
    sources : array_like
        Singularity coordinates, shape ``(N_s, 3)``, C-contiguous.
    monopole : array_like
        Scalar monopole strengths, shape ``(N_s,)``, C-contiguous.
    dipole : array_like
        Vector dipole strengths, shape ``(N_s, 3)``, C-contiguous.
    out : array_like
        Preallocated output array, shape ``(N_t, 3)``, C-contiguous.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int, default=0
        CPU worker thread count (0 uses the active default pool setting).

    Returns
    -------
    array_like
        The same *out* buffer passed by the caller.
    """
    _tenuon.laplace_line_singularity_eval_into(
        targets,
        sources,
        monopole,
        dipole,
        out,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def laplace_line_singularity_eval(
    targets,
    sources,
    monopole,
    dipole,
    *,
    out=None,
    stream=None,
    num_threads: int | None = None,
):
    """Evaluate 3D point monopole and dipole Laplace vector sums.

    Computes ``(1 / (4 * pi)) * sum_j (1 / r^3) *
    ((monopole[j] - 3 * dot(r, dipole[j]) / r^2) * r + dipole[j])``
    where ``r = targets[i] - sources[j]``.

    Parameters
    ----------
    targets : array_like
        Evaluation point coordinates, shape ``(N_t, 3)``, C-contiguous.
    sources : array_like
        Singularity coordinates, shape ``(N_s, 3)``, C-contiguous.
    monopole : array_like
        Scalar monopole strengths, shape ``(N_s,)``, C-contiguous.
    dipole : array_like
        Vector dipole strengths, shape ``(N_s, 3)``, C-contiguous.
    out : array_like or None, optional
        Preallocated output array of shape ``(N_t, 3)``.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.
    num_threads : int or None, optional
        Optional CPU thread count (0 or None uses the default pool).

    Returns
    -------
    array_like
        Induced vector field of shape ``(N_t, 3)``.
    """
    if out is None:
        out = _alloc_like(targets, (int(targets.shape[0]), 3))
    _tenuon.laplace_line_singularity_eval_into(
        targets,
        sources,
        monopole,
        dipole,
        out,
        _coerce_stream(stream),
        _coerce_num_threads(num_threads),
    )
    return out


def dense_lu_batch_solve(
    matrices,
    rhs,
    *,
    trans: bool = False,
    info_out=None,
    stream=None,
):
    """Factorize and solve a batch of dense linear systems on GPU in place.

    Solves ``op(matrices[k]) @ X[k] = rhs[k]`` for each slice ``k`` without
    host synchronization. Both *matrices* and *rhs* are overwritten in place.

    Parameters
    ----------
    matrices : array_like
        3D GPU array of shape ``(K, N, N)`` (float32 or float64). Each slice
        must have ColMajor layout with batch stride ``N * N`` and slice strides
        ``(1, N)``.
    rhs : array_like
        3D GPU array of shape ``(K, N, M)`` matching *matrices* dtype and
        backend. Each slice must have ColMajor layout with batch stride
        ``N * M`` and slice strides ``(1, N)``.
    trans : bool, default=False
        When False solve ``A * X = B``; when True solve ``A.T * X = B``.
    info_out : array_like or None, optional
        Preallocated 1D contiguous ``int32`` GPU array of shape ``(K,)`` to
        receive per-slice factorization status codes. Allocated when None.
    stream : Stream, torch.cuda.Stream, cupy.cuda.Stream, or None, optional
        Explicit execution stream.

    Returns
    -------
    tuple of array_like
        ``(rhs, info_out)``, where *rhs* holds the solved right-hand sides in
        place and *info_out* holds per-slice factorization status codes.
    """
    if info_out is None:
        info_out = _alloc_typed_like(matrices, (int(matrices.shape[0]),), "int32")
    _tenuon.dense_lu_batch_solve_into(
        matrices,
        rhs,
        info_out,
        _coerce_stream(stream),
        bool(trans),
    )
    return rhs, info_out
