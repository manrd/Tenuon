# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Portable GPU benchmark suite for Tenuon (CUDA, ROCm, and CPU smoke mode).

Compares Tenuon GPU kernels against Tenuon CPU, optional PyTorch GPU baselines,
and optional NVIDIA Warp kernels using explicit stream synchronization and
alternating measurement rounds. Every figure in the optional Markdown report is
generated strictly from the recorded JSON metrics.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import platform
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np

import tenuon
from tenuon import ops

INV_4PI = 0.07957747154594766788444188168626
EPS_FLOOR_F64 = 1.0e-30
EPS_FLOOR_F32 = 1.0e-12


def _has_tenuon_flag(name: str) -> bool:
    """Safely evaluate a boolean capability helper on the tenuon module."""
    fn = getattr(tenuon, name, None)
    return bool(fn()) if callable(fn) else False


def _detect_backend(requested: str, allow_cpu_smoke: bool) -> str:
    """Resolve the active execution backend from CLI flags and build capabilities."""
    avail = set(tenuon.available_backends())
    cuda_ok = _has_tenuon_flag("cuda_compiled") and ("cuda" in avail)
    rocm_ok = _has_tenuon_flag("rocm_compiled") and ("rocm" in avail)

    if requested == "cuda":
        if cuda_ok:
            return "cuda"
        if allow_cpu_smoke:
            return "cpu"
        raise RuntimeError(
            "CUDA backend was requested, but Tenuon is not compiled with CUDA "
            "or no CUDA device is available. Pass --allow-cpu-smoke to run on CPU."
        )
    if requested == "rocm":
        if rocm_ok:
            return "rocm"
        if allow_cpu_smoke:
            return "cpu"
        raise RuntimeError(
            "ROCm backend was requested, but Tenuon is not compiled with ROCm "
            "or no ROCm device is available. Pass --allow-cpu-smoke to run on CPU."
        )

    if cuda_ok:
        return "cuda"
    if rocm_ok:
        return "rocm"
    if allow_cpu_smoke:
        return "cpu"
    raise RuntimeError(
        "No compiled GPU backend (CUDA or ROCm) is available. "
        "Pass --allow-cpu-smoke to verify this script on CPU."
    )


def _import_torch_gpu() -> Any | None:
    """Return the torch module if a CUDA or ROCm GPU device is accessible."""
    try:
        import torch
    except ImportError:
        return None
    if torch.cuda.is_available():
        return torch
    return None


def _import_warp_cuda() -> Any | None:
    """Return the warp module if CUDA is available and Warp initializes cleanly."""
    try:
        import warp as wp
    except ImportError:
        return None
    try:
        wp.init()
        if wp.is_cuda_available():
            return wp
    except Exception:
        return None
    return None


def _import_scipy_linalg() -> Any | None:
    """Return scipy.linalg when installed."""
    try:
        import scipy.linalg as sla
    except ImportError:
        return None
    return sla


def _free_vram_bytes(torch_mod: Any | None) -> int | None:
    """Query free device memory in bytes via PyTorch when available."""
    if torch_mod is None or not torch_mod.cuda.is_available():
        return None
    try:
        free_b, _total_b = torch_mod.cuda.mem_get_info()
        return int(free_b)
    except Exception:
        return None


def _collect_environment(active_backend: str, torch_mod: Any | None, wp_mod: Any | None) -> dict[str, Any]:
    """Collect hardware, software, and compiler capability metadata."""
    env: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "tenuon_version": tenuon.__version__,
        "active_backend": active_backend,
        "available_backends": list(tenuon.available_backends()),
        "cpu_has_avx2": _has_tenuon_flag("cpu_has_avx2"),
        "cpu_has_avx512": _has_tenuon_flag("cpu_has_avx512"),
        "cuda_compiled": _has_tenuon_flag("cuda_compiled"),
        "cusolver_compiled": _has_tenuon_flag("cusolver_compiled"),
        "rocm_compiled": _has_tenuon_flag("rocm_compiled"),
        "rocsolver_compiled": _has_tenuon_flag("rocsolver_compiled"),
        "torch_gpu_available": torch_mod is not None,
        "warp_cuda_available": wp_mod is not None,
    }
    if torch_mod is not None:
        env["torch_version"] = torch_mod.__version__
        env["torch_cuda_version"] = getattr(torch_mod.version, "cuda", None)
        env["torch_hip_version"] = getattr(torch_mod.version, "hip", None)
        try:
            props = torch_mod.cuda.get_device_properties(0)
            env["gpu_name"] = str(props.name)
            env["gpu_total_memory_bytes"] = int(props.total_memory)
            env["gpu_free_memory_bytes"] = _free_vram_bytes(torch_mod)
            env["gpu_major"] = int(props.major)
            env["gpu_minor"] = int(props.minor)
            env["gpu_multiprocessor_count"] = int(props.multi_processor_count)
        except Exception as exc:
            env["gpu_query_error"] = str(exc)
    if wp_mod is not None:
        env["warp_version"] = getattr(wp_mod, "__version__", None)
    return env


def _summarize_ms(samples_ms: list[float]) -> dict[str, float]:
    """Compute robust summary statistics in milliseconds."""
    arr = np.asarray(samples_ms, dtype=np.float64)
    q10, q25, q50, q75, q90 = np.percentile(arr, [10.0, 25.0, 50.0, 75.0, 90.0])
    return {
        "n": float(arr.size),
        "median_ms": float(q50),
        "mean_ms": float(np.mean(arr)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "p10_ms": float(q10),
        "p90_ms": float(q90),
        "iqr_ms": float(q75 - q25),
    }


def _max_rel_err(got: np.ndarray, ref: np.ndarray) -> float:
    """Compute global relative L-inf error with unit floor for near-zero references."""
    g = np.asarray(got, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    diff = np.max(np.abs(g - r)) if g.size else 0.0
    scale = max(float(np.max(np.abs(r))) if r.size else 0.0, 1.0)
    return float(diff / scale)


def _parity_tol(dtype_name: str) -> float:
    """Return the required relative parity tolerance for a floating-point dtype."""
    return 1.0e-12 if dtype_name == "float64" else 1.0e-5


def _time_cpu_call(fn: Callable[[], Any]) -> float:
    """Measure one CPU callable in milliseconds."""
    t0 = time.perf_counter()
    fn()
    t1 = time.perf_counter()
    return (t1 - t0) * 1.0e3


def _make_gpu_timer(
    torch_mod: Any | None,
    tenuon_stream: Any | None,
    use_torch_events: bool,
) -> Callable[[Callable[[], Any]], float]:
    """Build a synchronized GPU timing function returning elapsed milliseconds."""
    if use_torch_events and torch_mod is not None:
        def _timer(fn: Callable[[], Any]) -> float:
            if tenuon_stream is not None:
                tenuon_stream.synchronize()
            torch_mod.cuda.synchronize()
            ev_start = torch_mod.cuda.Event(enable_timing=True)
            ev_end = torch_mod.cuda.Event(enable_timing=True)
            ev_start.record()
            fn()
            ev_end.record()
            if tenuon_stream is not None:
                tenuon_stream.synchronize()
            torch_mod.cuda.synchronize()
            return float(ev_start.elapsed_time(ev_end))

        return _timer

    def _fallback_timer(fn: Callable[[], Any]) -> float:
        if tenuon_stream is not None:
            tenuon_stream.synchronize()
        t0 = time.perf_counter()
        fn()
        if tenuon_stream is not None:
            tenuon_stream.synchronize()
        t1 = time.perf_counter()
        return (t1 - t0) * 1.0e3

    return _fallback_timer


def _run_alternating(
    competitors: list[tuple[str, Callable[[], Any], Callable[[Callable[[], Any]], float]]],
    warmup: int,
    rounds: int,
) -> dict[str, dict[str, float]]:
    """Run warmup and alternating rounds across competitors to limit drift bias."""
    for _name, fn, timer in competitors:
        for _ in range(warmup):
            timer(fn)

    samples: dict[str, list[float]] = {name: [] for name, _fn, _timer in competitors}
    for r in range(rounds):
        order = competitors if (r % 2 == 0) else list(reversed(competitors))
        for name, fn, timer in order:
            samples[name].append(timer(fn))

    return {name: _summarize_ms(vals) for name, vals in samples.items()}


def _to_gpu_tensor(torch_mod: Any, arr: np.ndarray) -> Any:
    """Copy a NumPy array to a contiguous CUDA/ROCm PyTorch tensor."""
    return torch_mod.from_numpy(np.ascontiguousarray(arr)).to("cuda")


def _to_cpu_numpy(obj: Any) -> np.ndarray:
    """Convert a NumPy array, PyTorch tensor, or DeviceBuffer to a host NumPy array."""
    if isinstance(obj, np.ndarray):
        return obj
    if hasattr(obj, "detach") and hasattr(obj, "cpu"):
        return obj.detach().cpu().numpy()
    return np.from_dlpack(obj)


def _numpy_segment_vel(
    targets: np.ndarray,
    xa: np.ndarray,
    xb: np.ndarray,
    rc2: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Compute unscaled FiniteScully finite-segment Biot-Savart tensor (N_t, N_s, 3)."""
    r1 = targets[:, None, :] - xa[None, :, :]
    r2 = targets[:, None, :] - xb[None, :, :]
    r0 = xb - xa
    c = np.cross(r1, r2)
    cr2 = np.sum(c * c, axis=-1)
    r0_sq = np.sum(r0 * r0, axis=-1)[None, :]
    d1 = np.sum(r1 * r1, axis=-1) + eps
    d2 = np.sum(r2 * r2, axis=-1) + eps
    n1 = np.sqrt(d1)
    n2 = np.sqrt(d2)
    nn = n1 * n2
    dt = np.sum(r1 * r2, axis=-1)
    d01 = np.sum(r0[None, :, :] * r1, axis=-1)
    d02 = np.sum(r0[None, :, :] * r2, axis=-1)
    rc2_row = rc2[None, :]

    out_mask = (d01 < 0.0) | (d02 > 0.0)
    e = nn + dt
    big_d2 = np.where(d01 < 0.0, d1, d2)
    k_out = np.where(e > eps, ((n1 + n2) / np.maximum(nn * e, eps)) * (big_d2 / (big_d2 + rc2_row)), 0.0)

    denom = cr2 + rc2_row * r0_sq
    proj = np.where(
        dt >= 0.0,
        (n1 + n2) * cr2 / np.maximum(nn * np.maximum(nn + dt, eps), eps),
        (n1 + n2) * (nn - dt) / np.maximum(nn, eps),
    )
    k_in = np.where((denom > eps) & (nn > eps), proj / np.maximum(denom, eps), 0.0)
    k = np.where(out_mask, k_out, k_in)
    return c * k[..., None]


def _numpy_ray_vel(
    targets: np.ndarray,
    xa: np.ndarray,
    d: np.ndarray,
    rc2: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Compute unscaled FiniteScully semi-infinite ray Biot-Savart tensor (N_t, N_s, 3)."""
    r = targets[:, None, :] - xa[None, :, :]
    d_row = d[None, :, :]
    c = np.cross(d_row, r)
    cr2 = np.sum(c * c, axis=-1)
    a = np.sum(d_row * r, axis=-1)
    d2 = np.sum(r * r, axis=-1) + eps
    rn = np.sqrt(d2)
    rc2_row = rc2[None, :]

    e = rn * (rn - a)
    k_neg = np.where(e > eps, (1.0 / np.maximum(e, eps)) * (d2 / (d2 + rc2_row)), 0.0)
    denom = cr2 + rc2_row
    k_pos = np.where(denom > eps, (1.0 + a / rn) / np.maximum(denom, eps), 0.0)
    k = np.where(a < 0.0, k_neg, k_pos)
    return c * k[..., None]


def _numpy_open_polyline_tensor(
    targets: np.ndarray,
    verts: np.ndarray,
    ray_dir: np.ndarray,
    rc2: np.ndarray,
    dtype_name: str,
) -> np.ndarray:
    """Compute reference FiniteScully open-polyline velocity tensor (N_t, N_s, 3)."""
    eps = EPS_FLOOR_F64 if dtype_name == "float64" else EPS_FLOOR_F32
    t64 = np.asarray(targets, dtype=np.float64)
    v64 = np.asarray(verts, dtype=np.float64)
    d64 = np.asarray(ray_dir, dtype=np.float64)
    rc64 = np.asarray(rc2, dtype=np.float64)

    acc = np.zeros((t64.shape[0], v64.shape[0], 3), dtype=np.float64)
    # Negative ray at vertex 0 (equivalent to direction -ray_dir with +1 or +ray_dir with -1).
    acc -= _numpy_ray_vel(t64, v64[:, 0, :], d64, rc64, eps)
    # Positive ray at last vertex.
    acc += _numpy_ray_vel(t64, v64[:, -1, :], d64, rc64, eps)
    # Finite segments connecting consecutive vertices.
    for k in range(v64.shape[1] - 1):
        acc += _numpy_segment_vel(t64, v64[:, k, :], v64[:, k + 1, :], rc64, eps)
    acc *= INV_4PI
    return acc.astype(np.float64 if dtype_name == "float64" else np.float32)


def _torch_open_polyline_matrix(
    torch_mod: Any,
    targets: Any,
    normals: Any,
    verts: Any,
    ray_dir: Any,
    rc2: Any,
    chunk_t: int = 128,
) -> Any:
    """Clean-room chunked PyTorch GPU FiniteScully open-polyline matrix."""
    eps = EPS_FLOOR_F64 if targets.dtype == torch_mod.float64 else EPS_FLOOR_F32
    nt = targets.shape[0]
    ns = verts.shape[0]
    n_verts = verts.shape[1]
    out = torch_mod.empty((nt, ns), dtype=targets.dtype, device=targets.device)
    rc2_row = rc2[None, :]

    def _seg_vel(tp: Any, xa: Any, xb: Any) -> Any:
        r1 = tp[:, None, :] - xa[None, :, :]
        r2 = tp[:, None, :] - xb[None, :, :]
        r0 = xb - xa
        c = torch_mod.linalg.cross(r1, r2, dim=-1)
        cr2 = (c * c).sum(dim=-1)
        r0_sq = (r0 * r0).sum(dim=-1)[None, :]
        d1 = (r1 * r1).sum(dim=-1) + eps
        d2 = (r2 * r2).sum(dim=-1) + eps
        n1 = torch_mod.sqrt(d1)
        n2 = torch_mod.sqrt(d2)
        nn = n1 * n2
        dt = (r1 * r2).sum(dim=-1)
        d01 = (r0[None, :, :] * r1).sum(dim=-1)
        d02 = (r0[None, :, :] * r2).sum(dim=-1)
        out_mask = (d01 < 0.0) | (d02 > 0.0)
        e = nn + dt
        big_d2 = torch_mod.where(d01 < 0.0, d1, d2)
        k_out = torch_mod.where(
            e > eps,
            ((n1 + n2) / torch_mod.clamp(nn * e, min=eps)) * (big_d2 / (big_d2 + rc2_row)),
            torch_mod.zeros_like(e),
        )
        denom = cr2 + rc2_row * r0_sq
        proj = torch_mod.where(
            dt >= 0.0,
            (n1 + n2) * cr2 / torch_mod.clamp(nn * torch_mod.clamp(nn + dt, min=eps), min=eps),
            (n1 + n2) * (nn - dt) / torch_mod.clamp(nn, min=eps),
        )
        k_in = torch_mod.where(
            (denom > eps) & (nn > eps),
            proj / torch_mod.clamp(denom, min=eps),
            torch_mod.zeros_like(denom),
        )
        k = torch_mod.where(out_mask, k_out, k_in)
        return c * k.unsqueeze(-1)

    def _ray_vel(tp: Any, xa: Any, d: Any) -> Any:
        r = tp[:, None, :] - xa[None, :, :]
        d_row = d[None, :, :]
        c = torch_mod.linalg.cross(d_row.expand_as(r), r, dim=-1)
        cr2 = (c * c).sum(dim=-1)
        a = (d_row * r).sum(dim=-1)
        d2 = (r * r).sum(dim=-1) + eps
        rn = torch_mod.sqrt(d2)
        e = rn * (rn - a)
        k_neg = torch_mod.where(
            e > eps,
            (1.0 / torch_mod.clamp(e, min=eps)) * (d2 / (d2 + rc2_row)),
            torch_mod.zeros_like(e),
        )
        denom = cr2 + rc2_row
        k_pos = torch_mod.where(
            denom > eps,
            (1.0 + a / rn) / torch_mod.clamp(denom, min=eps),
            torch_mod.zeros_like(denom),
        )
        k = torch_mod.where(a < 0.0, k_neg, k_pos)
        return c * k.unsqueeze(-1)

    for start in range(0, nt, chunk_t):
        stop = min(start + chunk_t, nt)
        tp = targets[start:stop]
        np_blk = normals[start:stop]
        acc = _ray_vel(tp, verts[:, -1, :], ray_dir) - _ray_vel(tp, verts[:, 0, :], ray_dir)
        for k in range(n_verts - 1):
            acc = acc + _seg_vel(tp, verts[:, k, :], verts[:, k + 1, :])
        out[start:stop] = (acc * np_blk[:, None, :]).sum(dim=-1) * INV_4PI
    return out


def _torch_line_singularity_eval(
    torch_mod: Any,
    targets: Any,
    sources: Any,
    monopole: Any,
    dipole: Any,
    chunk_t: int = 256,
) -> Any:
    """Clean-room chunked PyTorch GPU reference for laplace_line_singularity_eval."""
    nt = targets.shape[0]
    out = torch_mod.empty((nt, 3), dtype=targets.dtype, device=targets.device)
    for start in range(0, nt, chunk_t):
        stop = min(start + chunk_t, nt)
        r = targets[start:stop, None, :] - sources[None, :, :]
        r2 = (r * r).sum(dim=-1)
        inv_r2 = 1.0 / r2
        inv_r3 = inv_r2 / torch_mod.sqrt(r2)
        dot_rd = (r * dipole[None, :, :]).sum(dim=-1)
        radial = monopole[None, :] - 3.0 * dot_rd * inv_r2
        term = (radial.unsqueeze(-1) * r + dipole[None, :, :]) * inv_r3.unsqueeze(-1)
        out[start:stop] = term.sum(dim=1) * INV_4PI
    return out


def _numpy_line_singularity_eval(
    targets: np.ndarray,
    sources: np.ndarray,
    monopole: np.ndarray,
    dipole: np.ndarray,
    chunk_t: int = 128,
) -> np.ndarray:
    """Independent NumPy reference for laplace_line_singularity_eval."""
    t64 = np.asarray(targets, dtype=np.float64)
    s64 = np.asarray(sources, dtype=np.float64)
    m64 = np.asarray(monopole, dtype=np.float64)
    d64 = np.asarray(dipole, dtype=np.float64)
    nt = t64.shape[0]
    out = np.empty((nt, 3), dtype=np.float64)
    for start in range(0, nt, chunk_t):
        stop = min(start + chunk_t, nt)
        r = t64[start:stop, None, :] - s64[None, :, :]
        r2 = np.sum(r * r, axis=-1)
        inv_r2 = 1.0 / r2
        inv_r3 = inv_r2 / np.sqrt(r2)
        dot_rd = np.sum(r * d64[None, :, :], axis=-1)
        radial = m64[None, :] - 3.0 * dot_rd * inv_r2
        term = (radial[..., None] * r + d64[None, :, :]) * inv_r3[..., None]
        out[start:stop] = np.sum(term, axis=1) * INV_4PI
    return out


def _numpy_stream_linear(
    targets: np.ndarray,
    seg_start: np.ndarray,
    seg_end: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent NumPy reference for laplace_2d_segment_stream_linear."""
    tiny = 1.0e-300
    dx = seg_end[:, 0] - seg_start[:, 0]
    dy = seg_end[:, 1] - seg_start[:, 1]
    length = np.hypot(dx, dy)
    inv_len = 1.0 / length
    tx = dx * inv_len
    ty = dy * inv_len

    rx = targets[:, 0:1] - seg_start[None, :, 0]
    ry = targets[:, 1:2] - seg_start[None, :, 1]
    xi = rx * tx[None, :] + ry * ty[None, :]
    eta = -rx * ty[None, :] + ry * tx[None, :]
    len_r = length[None, :]
    inv_l = inv_len[None, :]
    eta = np.where(np.abs(eta) < 1.0e-12 * len_r, 0.0, eta)

    xc = xi - 0.5 * len_r
    far = (xc * xc + eta * eta) > (4.0 * len_r * len_r)

    def _f0(t: np.ndarray, e: np.ndarray) -> np.ndarray:
        d2 = t * t + e * e
        safe = np.maximum(d2, tiny)
        safe_e = np.where(np.abs(e) < tiny, 1.0, e)
        ang = np.where(np.abs(e) < tiny, 0.0, 2.0 * e * np.arctan(t / safe_e))
        return t * np.log(safe) - 2.0 * t + ang

    def _f1(t: np.ndarray, e: np.ndarray) -> np.ndarray:
        d2 = t * t + e * e
        safe = np.maximum(d2, tiny)
        return 0.5 * d2 * (np.log(safe) - 1.0)

    i0_near = _f0(xi, eta) - _f0(xi - len_r, eta)
    df1_near = _f1(xi, eta) - _f1(xi - len_r, eta)
    t_rel = xi * inv_l
    df1_l = df1_near * inv_l
    psi1_n = INV_4PI * ((1.0 - t_rel) * i0_near + df1_l)
    psi2_n = INV_4PI * (t_rel * i0_near - df1_l)

    b = xi - len_r
    rb2 = np.maximum(b * b + eta * eta, tiny)
    ra2 = np.maximum(xi * xi + eta * eta, tiny)
    arg = (2.0 * xc * len_r) / rb2
    lam = np.log1p(np.where(arg > -1.0, arg, 0.0))
    i0_far = np.arctan2(eta * len_r, eta * eta + xi * b)
    p0 = 0.5 * len_r * (np.log(ra2) + np.log(rb2)) + xc * lam - 2.0 * len_r + 2.0 * eta * i0_far
    p1 = 0.5 * lam * (xc * xc - 0.25 * len_r * len_r - eta * eta) - xc * len_r + 2.0 * xc * eta * i0_far
    p1_l = p1 * inv_l
    psi1_f = INV_4PI * (0.5 * p0 - p1_l)
    psi2_f = INV_4PI * (0.5 * p0 + p1_l)

    psi1 = np.where(far, psi1_f, psi1_n)
    psi2 = np.where(far, psi2_f, psi2_n)
    return psi1, psi2


def _make_warp_line_singularity_kernel(wp_mod: Any) -> Any | None:
    """Compile a clean-room Warp CUDA kernel for laplace_line_singularity_eval (FP64)."""
    try:
        def _k_line_sing_f64(
            targets,
            sources,
            monopole,
            dipole,
            out,
            n_s,
        ):
            i = wp_mod.tid()
            tx = targets[i, 0]
            ty = targets[i, 1]
            tz = targets[i, 2]
            ux = wp_mod.float64(0.0)
            uy = wp_mod.float64(0.0)
            uz = wp_mod.float64(0.0)
            for j in range(n_s):
                rx = tx - sources[j, 0]
                ry = ty - sources[j, 1]
                rz = tz - sources[j, 2]
                r2 = rx * rx + ry * ry + rz * rz
                inv_r2 = wp_mod.float64(1.0) / r2
                inv_r3 = inv_r2 / wp_mod.sqrt(r2)
                dx = dipole[j, 0]
                dy = dipole[j, 1]
                dz = dipole[j, 2]
                dot_rd = rx * dx + ry * dy + rz * dz
                radial = monopole[j] - wp_mod.float64(3.0) * dot_rd * inv_r2
                ux = ux + (radial * rx + dx) * inv_r3
                uy = uy + (radial * ry + dy) * inv_r3
                uz = uz + (radial * rz + dz) * inv_r3
            inv4p = wp_mod.float64(0.07957747154594766788444188168626)
            out[i, 0] = ux * inv4p
            out[i, 1] = uy * inv4p
            out[i, 2] = uz * inv4p

        _k_line_sing_f64.__annotations__ = {
            "targets": wp_mod.array(dtype=wp_mod.float64, ndim=2),
            "sources": wp_mod.array(dtype=wp_mod.float64, ndim=2),
            "monopole": wp_mod.array(dtype=wp_mod.float64, ndim=1),
            "dipole": wp_mod.array(dtype=wp_mod.float64, ndim=2),
            "out": wp_mod.array(dtype=wp_mod.float64, ndim=2),
            "n_s": int,
        }
        return wp_mod.kernel(_k_line_sing_f64)
    except Exception:
        return None


def _make_polygons_grid(m_target: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Build planar non-degenerate quad corners (M, 4, 3) and offset targets (M, 3)."""
    rng = np.random.default_rng(seed)
    nx = max(2, int(math.sqrt(m_target)))
    ny = max(2, int(math.ceil(m_target / nx)))
    xs = np.linspace(-2.0, 2.0, nx + 1)
    ys = np.linspace(-2.0, 2.0, ny + 1)
    corners = []
    centers = []
    for ix in range(nx):
        for iy in range(ny):
            if len(corners) >= m_target:
                break
            x0, x1 = xs[ix], xs[ix + 1]
            y0, y1 = ys[iy], ys[iy + 1]
            z0 = 0.05 * math.sin(0.7 * x0) * math.cos(0.7 * y0)
            c0 = np.array([x0, y0, z0], dtype=np.float64)
            c1 = np.array([x1, y0, z0], dtype=np.float64)
            c2 = np.array([x1, y1, z0], dtype=np.float64)
            c3 = np.array([x0, y1, z0], dtype=np.float64)
            corners.append(np.stack([c0, c1, c2, c3], axis=0))
            centers.append(0.25 * (c0 + c1 + c2 + c3) + np.array([0.0, 0.0, 0.15]))
        if len(corners) >= m_target:
            break
    corners_arr = np.ascontiguousarray(np.stack(corners, axis=0), dtype=np.float64)
    targets_arr = np.ascontiguousarray(np.stack(centers, axis=0) + 0.01 * rng.standard_normal((len(centers), 3)))
    return corners_arr, targets_arr


def _make_segments_2d(n_s: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build closed 2D polygonal segments and well-separated target points."""
    rng = np.random.default_rng(seed)
    th = np.linspace(0.0, 2.0 * np.pi, n_s + 1)
    x = 0.5 * (1.0 + np.cos(th))
    y = 0.25 + 0.12 * np.sin(th) + 0.005 * rng.standard_normal(n_s + 1)
    seg_start = np.ascontiguousarray(np.column_stack([x[:-1], y[:-1]]), dtype=np.float64)
    seg_end = np.ascontiguousarray(np.column_stack([x[1:], y[1:]]), dtype=np.float64)
    targets = np.ascontiguousarray(
        np.column_stack([rng.uniform(-0.5, 1.5, n_s), rng.uniform(0.65, 1.85, n_s)]),
        dtype=np.float64,
    )
    return targets, seg_start, seg_end


def _make_block_dag_case(batch: int, n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a well-conditioned batched 3-DOF block-DAG Jacobian and RHS."""
    rng = np.random.default_rng(seed)
    n3 = 3 * n
    jac = np.zeros((batch, n3, n3), dtype=np.float64)
    rhs = rng.standard_normal((batch, n3))
    order = np.zeros((batch, n), dtype=np.int64)
    parents = np.full((batch, n, 2), -1, dtype=np.int64)
    for k in range(batch):
        split = n // 3
        wall = (2 * n) // 3
        seq = []
        for i in range(n):
            g = split - i if i <= split else i
            seq.append(g)
            if g == wall:
                parents[k, g] = (0, wall - 1)
            elif g > wall:
                parents[k, g] = (g - 1, -1)
            elif g <= split:
                parents[k, g] = (g + 1 if g < split else -1, g + 2 if g + 2 <= split else -1)
            else:
                parents[k, g] = (g - 1 if g - 1 > split else -1, g - 2 if g - 2 > split else -1)
        order[k] = seq
        for g in range(n):
            for r in range(3):
                row = 3 * g + r
                jac[k, row, 3 * g] = rng.standard_normal()
                jac[k, row, 3 * g + 2] = rng.standard_normal()
                jac[k, row, 1::3] = rng.standard_normal(n) * 0.05
                for u in parents[k, g]:
                    if u >= 0:
                        jac[k, row, 3 * u] = rng.standard_normal() * 0.25
                        jac[k, row, 3 * u + 2] = rng.standard_normal() * 0.25
            jac[k, 3 * g, 3 * g] += 6.0
            jac[k, 3 * g + 1, 3 * g + 1] += 6.0
            jac[k, 3 * g + 2, 3 * g + 2] += 6.0
    return jac, rhs, order, parents


def _make_open_polyline_inputs(
    n: int,
    seed: int,
    dtype_name: str,
) -> dict[str, np.ndarray]:
    """Generate deterministic 4-vertex open-polyline inputs."""
    rng = np.random.default_rng(seed)
    dt_np = np.float64 if dtype_name == "float64" else np.float32
    targets = rng.uniform(-2.0, 2.0, size=(n, 3)).astype(dt_np)
    normals = rng.normal(size=(n, 3))
    normals = (normals / np.linalg.norm(normals, axis=1, keepdims=True)).astype(dt_np)
    a = rng.uniform(-1.5, 1.5, size=(n, 3))
    b = a + np.array([0.0, 0.25, 0.0]) + 0.05 * rng.normal(size=(n, 3))
    a_end = a + np.array([0.5, 0.0, 0.0])
    b_end = b + np.array([0.5, 0.0, 0.0])
    verts = np.ascontiguousarray(np.stack([a_end, a, b, b_end], axis=1), dtype=dt_np)
    ray_dir = np.ascontiguousarray(np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=dt_np), (n, 3)).copy())
    rc2 = np.ascontiguousarray(rng.uniform(0.01, 0.05, size=(n,)).astype(dt_np))
    return {
        "targets": np.ascontiguousarray(targets),
        "normals": np.ascontiguousarray(normals),
        "vertices": verts,
        "ray_dir": ray_dir,
        "rc2": rc2,
    }


def _make_vjp_chained_inputs(n: int, seed: int) -> dict[str, np.ndarray]:
    """Generate deterministic chained inputs for biot_savart_open_polyline_vjp."""
    rng = np.random.default_rng(seed)
    nc = max(4, n // 4)
    targets = rng.uniform(-2.0, 2.0, size=(n, 3))
    tvec = rng.normal(size=(n, 3))
    seg_a = rng.uniform(-2.0, 2.0, size=(n, 3))
    seg_b = rng.uniform(-2.0, 2.0, size=(n, 3))
    node_a = rng.uniform(-2.0, 2.0, size=(n, 3))
    node_b = rng.uniform(-2.0, 2.0, size=(n, 3))
    end_a = rng.uniform(-2.0, 2.0, size=(n, 3))
    end_b = rng.uniform(-2.0, 2.0, size=(n, 3))
    chain_end_a = rng.uniform(-2.0, 2.0, size=(n, 3))
    chain_end_b = rng.uniform(-2.0, 2.0, size=(n, 3))
    ray_dir = rng.normal(size=(n, 3))
    ray_dir /= np.linalg.norm(ray_dir, axis=1, keepdims=True)
    src_rc2 = rng.uniform(5.0e-3, 5.0e-2, size=(n,))
    target_rc2 = rng.uniform(5.0e-3, 5.0e-2, size=(n,))
    weight = rng.normal(size=(n,))
    src_group = (np.arange(n) % 2).astype(np.int64)
    target_group = (np.arange(n) % 2).astype(np.int64)
    target_id = (np.arange(n) % 5).astype(np.int64)
    src_id = (np.arange(n) % 5).astype(np.int64)
    target_edge = (np.arange(n) % 11).astype(np.int64)
    edge_a = ((np.arange(n) * 2) % 11).astype(np.int64)
    edge_b = ((np.arange(n) * 2 + 1) % 11).astype(np.int64)
    edge_ka = ((np.arange(n) * 3) % 11).astype(np.int64)
    edge_kb = ((np.arange(n) * 3 + 2) % 11).astype(np.int64)
    col_index = (np.arange(n) % nc).astype(np.int64)
    node_flags = (np.arange(n) % 3 != 0).astype(np.int8)
    chain_next = np.zeros(n, dtype=np.int8)
    if n > 2:
        chain_next[1:-1:4] = 1
    adj_matrix = rng.normal(size=(n, nc))
    return {
        "targets": np.ascontiguousarray(targets),
        "target_vec": np.ascontiguousarray(tvec),
        "seg_a": np.ascontiguousarray(seg_a),
        "seg_b": np.ascontiguousarray(seg_b),
        "end_a": np.ascontiguousarray(end_a),
        "end_b": np.ascontiguousarray(end_b),
        "ray_dir": np.ascontiguousarray(ray_dir),
        "src_rc2": np.ascontiguousarray(src_rc2),
        "target_rc2": np.ascontiguousarray(target_rc2),
        "src_group": np.ascontiguousarray(src_group),
        "target_group": np.ascontiguousarray(target_group),
        "target_id": np.ascontiguousarray(target_id),
        "src_id": np.ascontiguousarray(src_id),
        "target_edge": np.ascontiguousarray(target_edge),
        "edge_a": np.ascontiguousarray(edge_a),
        "edge_b": np.ascontiguousarray(edge_b),
        "weight": np.ascontiguousarray(weight),
        "col_index": np.ascontiguousarray(col_index),
        "adj_matrix": np.ascontiguousarray(adj_matrix),
        "node_a": np.ascontiguousarray(node_a),
        "node_b": np.ascontiguousarray(node_b),
        "node_flags": np.ascontiguousarray(node_flags),
        "edge_ka": np.ascontiguousarray(edge_ka),
        "edge_kb": np.ascontiguousarray(edge_kb),
        "chain_end_a": np.ascontiguousarray(chain_end_a),
        "chain_end_b": np.ascontiguousarray(chain_end_b),
        "chain_next": np.ascontiguousarray(chain_next),
        "n_cols": np.array([nc], dtype=np.int64),
    }


def _gpu_dict(torch_mod: Any, host_dict: dict[str, np.ndarray], skip_keys: set[str] | None = None) -> dict[str, Any]:
    """Transfer dictionary arrays to GPU tensors."""
    skip = skip_keys or set()
    return {k: _to_gpu_tensor(torch_mod, v) for k, v in host_dict.items() if k not in skip}


def _bench_biot_savart_matrix(
    active_backend: str,
    sizes: list[int],
    dtype_name: str,
    warmup: int,
    rounds: int,
    seed: int,
    torch_mod: Any | None,
    tenuon_stream: Any | None,
) -> list[dict[str, Any]]:
    """Benchmark biot_savart_open_polyline_matrix across sizes."""
    results: list[dict[str, Any]] = []
    tol = _parity_tol(dtype_name)
    gpu_on = active_backend in ("cuda", "rocm") and torch_mod is not None
    gpu_timer = _make_gpu_timer(torch_mod, tenuon_stream, use_torch_events=gpu_on)

    for n in sizes:
        inp = _make_open_polyline_inputs(n, seed + n, dtype_name)
        out_cpu = np.empty((n, n), dtype=inp["targets"].dtype)

        def _run_cpu(i: dict[str, np.ndarray] = inp, o: np.ndarray = out_cpu) -> Any:
            return ops.biot_savart_open_polyline_matrix(
                i["targets"], i["normals"], i["vertices"],
                ray_dir=i["ray_dir"], rc2=i["rc2"], out=o,
            )

        _run_cpu()
        ref_t = _numpy_open_polyline_tensor(inp["targets"], inp["vertices"], inp["ray_dir"], inp["rc2"], dtype_name)
        ref_m = np.sum(ref_t * inp["normals"][:, None, :], axis=2)
        cpu_rel_err = _max_rel_err(out_cpu, ref_m)

        competitors: list[tuple[str, Callable[[], Any], Callable[[Callable[[], Any]], float]]] = [
            ("tenuon_cpu", _run_cpu, _time_cpu_call),
        ]
        parity: dict[str, float] = {"cpu_vs_ref": cpu_rel_err}

        if gpu_on:
            ginp = _gpu_dict(torch_mod, inp)
            out_gpu = torch_mod.empty((n, n), dtype=ginp["targets"].dtype, device="cuda")

            def _run_gpu(gi: dict[str, Any] = ginp, go: Any = out_gpu) -> Any:
                return ops.biot_savart_open_polyline_matrix(
                    gi["targets"], gi["normals"], gi["vertices"],
                    ray_dir=gi["ray_dir"], rc2=gi["rc2"], out=go, stream=tenuon_stream,
                )

            _run_gpu()
            if tenuon_stream is not None:
                tenuon_stream.synchronize()
            torch_mod.cuda.synchronize()
            parity["gpu_vs_cpu"] = _max_rel_err(_to_cpu_numpy(out_gpu), out_cpu)
            competitors.insert(0, (f"tenuon_{active_backend}", _run_gpu, gpu_timer))

            def _run_torch(gi: dict[str, Any] = ginp) -> Any:
                return _torch_open_polyline_matrix(
                    torch_mod, gi["targets"], gi["normals"], gi["vertices"], gi["ray_dir"], gi["rc2"],
                )

            torch_out = _run_torch()
            torch_mod.cuda.synchronize()
            parity["torch_vs_cpu"] = _max_rel_err(_to_cpu_numpy(torch_out), out_cpu)
            competitors.append(("torch_gpu", _run_torch, gpu_timer))

        timings = _run_alternating(competitors, warmup=warmup, rounds=rounds)
        passed = all(v <= tol for v in parity.values())
        results.append({
            "operator": "biot_savart_open_polyline_matrix",
            "case": f"N={n}",
            "dtype": dtype_name,
            "status": "ok",
            "parity_rel_err": parity,
            "tolerance": tol,
            "parity_passed": passed,
            "timings": timings,
        })
    return results


def _bench_biot_savart_tensor(
    active_backend: str,
    sizes: list[int],
    dtype_name: str,
    warmup: int,
    rounds: int,
    seed: int,
    torch_mod: Any | None,
    tenuon_stream: Any | None,
) -> list[dict[str, Any]]:
    """Benchmark biot_savart_open_polyline_tensor across sizes."""
    results: list[dict[str, Any]] = []
    tol = _parity_tol(dtype_name)
    gpu_on = active_backend in ("cuda", "rocm") and torch_mod is not None
    gpu_timer = _make_gpu_timer(torch_mod, tenuon_stream, use_torch_events=gpu_on)

    for n in sizes:
        inp = _make_open_polyline_inputs(n, seed + 1000 + n, dtype_name)
        out_cpu = np.empty((n, n, 3), dtype=inp["targets"].dtype)

        def _run_cpu(i: dict[str, np.ndarray] = inp, o: np.ndarray = out_cpu) -> Any:
            return ops.biot_savart_open_polyline_tensor(
                i["targets"], i["vertices"], ray_dir=i["ray_dir"], rc2=i["rc2"], out=o,
            )

        _run_cpu()
        ref_t = _numpy_open_polyline_tensor(inp["targets"], inp["vertices"], inp["ray_dir"], inp["rc2"], dtype_name)
        parity: dict[str, float] = {"cpu_vs_ref": _max_rel_err(out_cpu, ref_t)}

        competitors: list[tuple[str, Callable[[], Any], Callable[[Callable[[], Any]], float]]] = [
            ("tenuon_cpu", _run_cpu, _time_cpu_call),
        ]

        if gpu_on:
            ginp = _gpu_dict(torch_mod, inp)
            out_gpu = torch_mod.empty((n, n, 3), dtype=ginp["targets"].dtype, device="cuda")

            def _run_gpu(gi: dict[str, Any] = ginp, go: Any = out_gpu) -> Any:
                return ops.biot_savart_open_polyline_tensor(
                    gi["targets"], gi["vertices"], ray_dir=gi["ray_dir"], rc2=gi["rc2"],
                    out=go, stream=tenuon_stream,
                )

            _run_gpu()
            if tenuon_stream is not None:
                tenuon_stream.synchronize()
            torch_mod.cuda.synchronize()
            parity["gpu_vs_cpu"] = _max_rel_err(_to_cpu_numpy(out_gpu), out_cpu)
            competitors.insert(0, (f"tenuon_{active_backend}", _run_gpu, gpu_timer))

        timings = _run_alternating(competitors, warmup=warmup, rounds=rounds)
        results.append({
            "operator": "biot_savart_open_polyline_tensor",
            "case": f"N={n}",
            "dtype": dtype_name,
            "status": "ok",
            "parity_rel_err": parity,
            "tolerance": tol,
            "parity_passed": all(v <= tol for v in parity.values()),
            "timings": timings,
        })
    return results


def _bench_biot_savart_vjp(
    active_backend: str,
    sizes: list[int],
    warmup: int,
    rounds: int,
    seed: int,
    torch_mod: Any | None,
    tenuon_stream: Any | None,
) -> list[dict[str, Any]]:
    """Benchmark chained biot_savart_open_polyline_vjp (FP64)."""
    results: list[dict[str, Any]] = []
    tol = _parity_tol("float64")
    gpu_on = active_backend in ("cuda", "rocm") and torch_mod is not None
    gpu_timer = _make_gpu_timer(torch_mod, tenuon_stream, use_torch_events=gpu_on)

    for n in sizes:
        inp = _make_vjp_chained_inputs(n, seed + 2000 + n)
        nc = int(inp["n_cols"][0])

        def _call_vjp(d: dict[str, Any], st: Any = None, nt_arg: int | None = None) -> tuple[Any, ...]:
            return ops.biot_savart_open_polyline_vjp(
                d["targets"], d["target_vec"], d["seg_a"], d["seg_b"],
                d["end_a"], d["end_b"], d["ray_dir"], d["src_rc2"],
                target_rc2=d["target_rc2"], src_group=d["src_group"], target_group=d["target_group"],
                target_id=d["target_id"], src_id=d["src_id"], target_edge=d["target_edge"],
                edge_a=d["edge_a"], edge_b=d["edge_b"], weight=d["weight"],
                col_index=d["col_index"], adj_matrix=d["adj_matrix"],
                node_a=d["node_a"], node_b=d["node_b"], node_flags=d["node_flags"],
                edge_ka=d["edge_ka"], edge_kb=d["edge_kb"],
                chain_end_a=d["chain_end_a"], chain_end_b=d["chain_end_b"], chain_next=d["chain_next"],
                use_cross_group=True, stream=st, num_threads=nt_arg,
            )

        out_cpu = _call_vjp(inp)
        out_cpu_1t = _call_vjp(inp, nt_arg=1)
        max_thr_err = max(_max_rel_err(a, b) for a, b in zip(out_cpu, out_cpu_1t, strict=True))

        # Exact linear adjoint consistency check on weight via masked forward.
        fwd_w1 = ops.biot_savart_open_polyline_masked_forward(
            inp["targets"], inp["seg_a"], inp["seg_b"], inp["end_a"], inp["end_b"],
            inp["ray_dir"], inp["src_rc2"],
            target_vec=inp["target_vec"], target_rc2=inp["target_rc2"],
            src_group=inp["src_group"], target_group=inp["target_group"],
            target_id=inp["target_id"], src_id=inp["src_id"], target_edge=inp["target_edge"],
            edge_a=inp["edge_a"], edge_b=inp["edge_b"], weight=inp["weight"],
            col_index=inp["col_index"],
            node_a=inp["node_a"], node_b=inp["node_b"], node_flags=inp["node_flags"],
            edge_ka=inp["edge_ka"], edge_kb=inp["edge_kb"],
            chain_end_a=inp["chain_end_a"], chain_end_b=inp["chain_end_b"], chain_next=inp["chain_next"],
            n_cols=nc, matrix_mode=True, use_cross_group=True,
        )
        lhs = float(np.sum(fwd_w1 * inp["adj_matrix"]))
        rhs = float(np.sum(out_cpu[9] * inp["weight"]))
        adj_err = abs(lhs - rhs) / max(abs(lhs), 1.0)

        parity: dict[str, float] = {
            "cpu_threads_vs_1t": max_thr_err,
            "adjoint_weight_linearity": adj_err,
        }
        competitors: list[tuple[str, Callable[[], Any], Callable[[Callable[[], Any]], float]]] = [
            ("tenuon_cpu", lambda i=inp: _call_vjp(i), _time_cpu_call),
        ]

        if gpu_on:
            ginp = _gpu_dict(torch_mod, inp, skip_keys={"n_cols"})
            out_gpu = _call_vjp(ginp, st=tenuon_stream)
            if tenuon_stream is not None:
                tenuon_stream.synchronize()
            torch_mod.cuda.synchronize()
            gpu_err = max(
                _max_rel_err(_to_cpu_numpy(g), c) for g, c in zip(out_gpu, out_cpu, strict=True)
            )
            parity["gpu_vs_cpu"] = gpu_err
            competitors.insert(
                0, (f"tenuon_{active_backend}", lambda gi=ginp: _call_vjp(gi, st=tenuon_stream), gpu_timer)
            )

        timings = _run_alternating(competitors, warmup=warmup, rounds=rounds)
        results.append({
            "operator": "biot_savart_open_polyline_vjp",
            "case": f"N={n}_chained",
            "dtype": "float64",
            "status": "ok",
            "parity_rel_err": parity,
            "tolerance": tol,
            "parity_passed": all(v <= tol for v in parity.values()),
            "timings": timings,
        })
    return results


def _bench_laplace_polygons(
    active_backend: str,
    sizes: list[int],
    warmup: int,
    rounds: int,
    seed: int,
    torch_mod: Any | None,
    tenuon_stream: Any | None,
) -> list[dict[str, Any]]:
    """Benchmark precompute_polygons_3d -> laplace_polygon_matrices (FP64)."""
    results: list[dict[str, Any]] = []
    tol = _parity_tol("float64")
    gpu_on = active_backend in ("cuda", "rocm") and torch_mod is not None
    gpu_timer = _make_gpu_timer(torch_mod, tenuon_stream, use_torch_events=gpu_on)

    for m in sizes:
        rng = np.random.default_rng(seed + 3000 + m)
        corners, targets = _make_polygons_grid(m, seed + 3000 + m)
        actual_m = int(corners.shape[0])
        geom_cpu = ops.precompute_polygons_3d(corners)
        out_d_cpu = np.empty((actual_m, actual_m), dtype=np.float64)
        out_s_cpu = np.empty((actual_m, actual_m), dtype=np.float64)

        def _run_cpu(
            t: np.ndarray = targets,
            g: Any = geom_cpu,
            od: np.ndarray = out_d_cpu,
            os_: np.ndarray = out_s_cpu,
        ) -> Any:
            return ops.laplace_polygon_matrices(t, g, out_double=od, out_single=os_)

        _run_cpu()
        sig = rng.standard_normal(actual_m)
        mu = rng.standard_normal(actual_m)
        phi_eval, _ = ops.laplace_polygon_eval(targets, geom_cpu, single_density=sig, double_density=mu)
        phi_mat = out_d_cpu @ mu + out_s_cpu @ sig
        parity: dict[str, float] = {"cpu_mat_vs_eval": _max_rel_err(phi_mat, phi_eval)}

        competitors: list[tuple[str, Callable[[], Any], Callable[[Callable[[], Any]], float]]] = [
            ("tenuon_cpu", _run_cpu, _time_cpu_call),
        ]

        if gpu_on:
            corners_gpu = _to_gpu_tensor(torch_mod, corners)
            targets_gpu = _to_gpu_tensor(torch_mod, targets)
            geom_gpu = ops.precompute_polygons_3d(corners_gpu, stream=tenuon_stream)
            out_d_gpu = torch_mod.empty((actual_m, actual_m), dtype=torch_mod.float64, device="cuda")
            out_s_gpu = torch_mod.empty((actual_m, actual_m), dtype=torch_mod.float64, device="cuda")

            def _run_gpu(
                tg: Any = targets_gpu,
                gg: Any = geom_gpu,
                od: Any = out_d_gpu,
                os_: Any = out_s_gpu,
            ) -> Any:
                return ops.laplace_polygon_matrices(tg, gg, out_double=od, out_single=os_, stream=tenuon_stream)

            _run_gpu()
            if tenuon_stream is not None:
                tenuon_stream.synchronize()
            torch_mod.cuda.synchronize()
            parity["gpu_vs_cpu_double"] = _max_rel_err(_to_cpu_numpy(out_d_gpu), out_d_cpu)
            parity["gpu_vs_cpu_single"] = _max_rel_err(_to_cpu_numpy(out_s_gpu), out_s_cpu)
            competitors.insert(0, (f"tenuon_{active_backend}", _run_gpu, gpu_timer))

        timings = _run_alternating(competitors, warmup=warmup, rounds=rounds)
        results.append({
            "operator": "laplace_polygon_matrices",
            "case": f"M={actual_m}",
            "dtype": "float64",
            "status": "ok",
            "parity_rel_err": parity,
            "tolerance": tol,
            "parity_passed": all(v <= tol for v in parity.values()),
            "timings": timings,
        })
    return results


def _bench_laplace_2d_stream_linear(
    active_backend: str,
    sizes: list[int],
    warmup: int,
    rounds: int,
    seed: int,
    torch_mod: Any | None,
    tenuon_stream: Any | None,
) -> list[dict[str, Any]]:
    """Benchmark laplace_2d_segment_stream_linear (FP64)."""
    results: list[dict[str, Any]] = []
    tol = _parity_tol("float64")
    gpu_on = active_backend in ("cuda", "rocm") and torch_mod is not None
    gpu_timer = _make_gpu_timer(torch_mod, tenuon_stream, use_torch_events=gpu_on)

    for n in sizes:
        targets, seg_start, seg_end = _make_segments_2d(n, seed + 4000 + n)
        o1_cpu = np.empty((n, n), dtype=np.float64)
        o2_cpu = np.empty((n, n), dtype=np.float64)

        def _run_cpu(
            t: np.ndarray = targets,
            s0: np.ndarray = seg_start,
            s1: np.ndarray = seg_end,
            a: np.ndarray = o1_cpu,
            b: np.ndarray = o2_cpu,
        ) -> Any:
            return ops.laplace_2d_segment_stream_linear(t, s0, s1, out_1=a, out_2=b)

        _run_cpu()
        ref1, ref2 = _numpy_stream_linear(targets, seg_start, seg_end)
        parity: dict[str, float] = {
            "cpu_vs_ref": max(_max_rel_err(o1_cpu, ref1), _max_rel_err(o2_cpu, ref2)),
        }
        competitors: list[tuple[str, Callable[[], Any], Callable[[Callable[[], Any]], float]]] = [
            ("tenuon_cpu", _run_cpu, _time_cpu_call),
        ]

        if gpu_on:
            t_gpu = _to_gpu_tensor(torch_mod, targets)
            s0_gpu = _to_gpu_tensor(torch_mod, seg_start)
            s1_gpu = _to_gpu_tensor(torch_mod, seg_end)
            o1_gpu = torch_mod.empty((n, n), dtype=torch_mod.float64, device="cuda")
            o2_gpu = torch_mod.empty((n, n), dtype=torch_mod.float64, device="cuda")

            def _run_gpu(
                tg: Any = t_gpu,
                a0: Any = s0_gpu,
                a1: Any = s1_gpu,
                g1: Any = o1_gpu,
                g2: Any = o2_gpu,
            ) -> Any:
                return ops.laplace_2d_segment_stream_linear(tg, a0, a1, out_1=g1, out_2=g2, stream=tenuon_stream)

            _run_gpu()
            if tenuon_stream is not None:
                tenuon_stream.synchronize()
            torch_mod.cuda.synchronize()
            parity["gpu_vs_cpu"] = max(
                _max_rel_err(_to_cpu_numpy(o1_gpu), o1_cpu),
                _max_rel_err(_to_cpu_numpy(o2_gpu), o2_cpu),
            )
            competitors.insert(0, (f"tenuon_{active_backend}", _run_gpu, gpu_timer))

        timings = _run_alternating(competitors, warmup=warmup, rounds=rounds)
        results.append({
            "operator": "laplace_2d_segment_stream_linear",
            "case": f"N={n}",
            "dtype": "float64",
            "status": "ok",
            "parity_rel_err": parity,
            "tolerance": tol,
            "parity_passed": all(v <= tol for v in parity.values()),
            "timings": timings,
        })
    return results


def _bench_block3_schur_reduce(
    active_backend: str,
    cases: list[tuple[int, int]],
    warmup: int,
    rounds: int,
    seed: int,
    torch_mod: Any | None,
    tenuon_stream: Any | None,
) -> list[dict[str, Any]]:
    """Benchmark block3_schur_reduce (FP64)."""
    results: list[dict[str, Any]] = []
    tol = _parity_tol("float64")
    gpu_on = active_backend in ("cuda", "rocm") and torch_mod is not None
    gpu_timer = _make_gpu_timer(torch_mod, tenuon_stream, use_torch_events=gpu_on)

    for batch, n in cases:
        jac, rhs, order, parents = _make_block_dag_case(batch, n, seed + 5000 + n)
        a_cpu, b_cpu, bad_cpu, _piv_cpu, _sc_cpu = ops.block3_schur_reduce(jac, rhs, order, parents)
        x1 = np.linalg.solve(a_cpu[2], b_cpu[2][..., None])[..., 0]
        full = ops.block3_schur_recover(a_cpu, b_cpu, x1, bad_cpu)
        ref = np.linalg.solve(jac, rhs[..., None])[..., 0]
        parity: dict[str, float] = {"cpu_solve_vs_numpy": _max_rel_err(full, ref)}
        competitors: list[tuple[str, Callable[[], Any], Callable[[Callable[[], Any]], float]]] = [
            ("tenuon_cpu", lambda j=jac, r=rhs, o=order, p=parents: ops.block3_schur_reduce(j, r, o, p), _time_cpu_call),
        ]

        if gpu_on:
            jac_gpu = _to_gpu_tensor(torch_mod, jac)
            rhs_gpu = _to_gpu_tensor(torch_mod, rhs)
            ord_gpu = _to_gpu_tensor(torch_mod, order)
            par_gpu = _to_gpu_tensor(torch_mod, parents)
            a_gpu, b_gpu, bad_gpu, _piv_g, _sc_g = ops.block3_schur_reduce(
                jac_gpu, rhs_gpu, ord_gpu, par_gpu, stream=tenuon_stream,
            )
            if tenuon_stream is not None:
                tenuon_stream.synchronize()
            torch_mod.cuda.synchronize()
            parity["gpu_vs_cpu"] = max(
                _max_rel_err(_to_cpu_numpy(a_gpu), a_cpu),
                _max_rel_err(_to_cpu_numpy(b_gpu), b_cpu),
            )
            assert not bool(np.any(_to_cpu_numpy(bad_gpu)))
            competitors.insert(
                0,
                (
                    f"tenuon_{active_backend}",
                    lambda j=jac_gpu, r=rhs_gpu, o=ord_gpu, p=par_gpu: ops.block3_schur_reduce(
                        j, r, o, p, stream=tenuon_stream
                    ),
                    gpu_timer,
                ),
            )

        timings = _run_alternating(competitors, warmup=warmup, rounds=rounds)
        results.append({
            "operator": "block3_schur_reduce",
            "case": f"B={batch},N={n}",
            "dtype": "float64",
            "status": "ok",
            "parity_rel_err": parity,
            "tolerance": tol,
            "parity_passed": all(v <= tol for v in parity.values()),
            "timings": timings,
        })
    return results


def _bench_sparse_dense_chain_update(
    active_backend: str,
    cases: list[tuple[int, int]],
    warmup: int,
    rounds: int,
    seed: int,
    torch_mod: Any | None,
    tenuon_stream: Any | None,
) -> list[dict[str, Any]]:
    """Benchmark sparse_dense_chain_update (FP64)."""
    results: list[dict[str, Any]] = []
    tol = _parity_tol("float64")
    gpu_on = active_backend in ("cuda", "rocm") and torch_mod is not None
    gpu_timer = _make_gpu_timer(torch_mod, tenuon_stream, use_torch_events=gpu_on)

    for batch, n in cases:
        rng = np.random.default_rng(seed + 6000 + n)
        n3 = 3 * n
        jac = rng.standard_normal((batch, n3, n3))
        ju = rng.standard_normal((batch, n3, n))
        ju *= (rng.random(ju.shape) < 0.25)
        dd_dx = rng.standard_normal((batch, n))
        dd_du = rng.standard_normal((batch, n))
        mat_m = rng.standard_normal((batch, n, n))

        jd = jac[:, :, 1::3].copy()
        ref = jac.copy()
        ref[:, :, 1::3] = jd * dd_dx[:, None, :] + (ju + jd * dd_du[:, None, :]) @ mat_m

        out_cpu = jac.copy()
        ops.sparse_dense_chain_update(out_cpu, ju, dd_dx, dd_du, mat_m)
        parity: dict[str, float] = {"cpu_vs_numpy": _max_rel_err(out_cpu, ref)}

        def _run_cpu(
            buf: np.ndarray = out_cpu,
            src: np.ndarray = jac,
            j_u: np.ndarray = ju,
            dx: np.ndarray = dd_dx,
            du: np.ndarray = dd_du,
            mm: np.ndarray = mat_m,
        ) -> Any:
            # Copy source outside update or benchmark in-place? Keep deterministic input state.
            np.copyto(buf, src)
            return ops.sparse_dense_chain_update(buf, j_u, dx, du, mm)

        competitors: list[tuple[str, Callable[[], Any], Callable[[Callable[[], Any]], float]]] = [
            ("tenuon_cpu", _run_cpu, _time_cpu_call),
        ]

        if gpu_on:
            jac_src_g = _to_gpu_tensor(torch_mod, jac)
            out_gpu = jac_src_g.clone()
            ju_g = _to_gpu_tensor(torch_mod, ju)
            dx_g = _to_gpu_tensor(torch_mod, dd_dx)
            du_g = _to_gpu_tensor(torch_mod, dd_du)
            mm_g = _to_gpu_tensor(torch_mod, mat_m)
            ops.sparse_dense_chain_update(out_gpu, ju_g, dx_g, du_g, mm_g, stream=tenuon_stream)
            if tenuon_stream is not None:
                tenuon_stream.synchronize()
            torch_mod.cuda.synchronize()
            parity["gpu_vs_cpu"] = _max_rel_err(_to_cpu_numpy(out_gpu), out_cpu)

            def _run_gpu(
                buf: Any = out_gpu,
                src: Any = jac_src_g,
                j_u: Any = ju_g,
                dx: Any = dx_g,
                du: Any = du_g,
                mm: Any = mm_g,
            ) -> Any:
                buf.copy_(src)
                return ops.sparse_dense_chain_update(buf, j_u, dx, du, mm, stream=tenuon_stream)

            competitors.insert(0, (f"tenuon_{active_backend}", _run_gpu, gpu_timer))

        timings = _run_alternating(competitors, warmup=warmup, rounds=rounds)
        results.append({
            "operator": "sparse_dense_chain_update",
            "case": f"B={batch},N={n}",
            "dtype": "float64",
            "status": "ok",
            "parity_rel_err": parity,
            "tolerance": tol,
            "parity_passed": all(v <= tol for v in parity.values()),
            "timings": timings,
            "note": "Includes pre-call buffer restore copy so every round updates identical data.",
        })
    return results


def _bench_laplace_line_singularity(
    active_backend: str,
    cases: list[tuple[int, int]],
    warmup: int,
    rounds: int,
    seed: int,
    torch_mod: Any | None,
    wp_mod: Any | None,
    tenuon_stream: Any | None,
) -> list[dict[str, Any]]:
    """Benchmark laplace_line_singularity_eval (FP64) vs CPU, PyTorch GPU, and Warp."""
    results: list[dict[str, Any]] = []
    tol = _parity_tol("float64")
    gpu_on = active_backend in ("cuda", "rocm") and torch_mod is not None
    gpu_timer = _make_gpu_timer(torch_mod, tenuon_stream, use_torch_events=gpu_on)
    wp_kernel = _make_warp_line_singularity_kernel(wp_mod) if (gpu_on and wp_mod is not None and active_backend == "cuda") else None

    for nt, ns in cases:
        rng = np.random.default_rng(seed + 7000 + nt + ns)
        targets = np.ascontiguousarray(rng.uniform(-2.0, 2.0, size=(nt, 3)))
        sources = np.ascontiguousarray(rng.uniform(-2.0, 2.0, size=(ns, 3)) + np.array([0.0, 0.0, 4.0]))
        monopole = np.ascontiguousarray(rng.standard_normal(ns))
        dipole = np.ascontiguousarray(rng.standard_normal((ns, 3)))
        out_cpu = np.empty((nt, 3), dtype=np.float64)

        def _run_cpu(
            t: np.ndarray = targets,
            s: np.ndarray = sources,
            m: np.ndarray = monopole,
            d: np.ndarray = dipole,
            o: np.ndarray = out_cpu,
        ) -> Any:
            return ops.laplace_line_singularity_eval(t, s, m, d, out=o)

        _run_cpu()
        ref = _numpy_line_singularity_eval(targets, sources, monopole, dipole)
        parity: dict[str, float] = {"cpu_vs_ref": _max_rel_err(out_cpu, ref)}
        competitors: list[tuple[str, Callable[[], Any], Callable[[Callable[[], Any]], float]]] = [
            ("tenuon_cpu", _run_cpu, _time_cpu_call),
        ]

        if gpu_on:
            t_g = _to_gpu_tensor(torch_mod, targets)
            s_g = _to_gpu_tensor(torch_mod, sources)
            m_g = _to_gpu_tensor(torch_mod, monopole)
            d_g = _to_gpu_tensor(torch_mod, dipole)
            o_g = torch_mod.empty((nt, 3), dtype=torch_mod.float64, device="cuda")

            def _run_gpu(tg: Any = t_g, sg: Any = s_g, mg: Any = m_g, dg: Any = d_g, og: Any = o_g) -> Any:
                return ops.laplace_line_singularity_eval(tg, sg, mg, dg, out=og, stream=tenuon_stream)

            _run_gpu()
            if tenuon_stream is not None:
                tenuon_stream.synchronize()
            torch_mod.cuda.synchronize()
            parity["gpu_vs_cpu"] = _max_rel_err(_to_cpu_numpy(o_g), out_cpu)
            competitors.insert(0, (f"tenuon_{active_backend}", _run_gpu, gpu_timer))

            def _run_torch(tg: Any = t_g, sg: Any = s_g, mg: Any = m_g, dg: Any = d_g) -> Any:
                return _torch_line_singularity_eval(torch_mod, tg, sg, mg, dg)

            t_out = _run_torch()
            torch_mod.cuda.synchronize()
            parity["torch_vs_cpu"] = _max_rel_err(_to_cpu_numpy(t_out), out_cpu)
            competitors.append(("torch_gpu", _run_torch, gpu_timer))

            if wp_kernel is not None and wp_mod is not None:
                wt = wp_mod.from_torch(t_g)
                ws = wp_mod.from_torch(s_g)
                wm = wp_mod.from_torch(m_g)
                wd = wp_mod.from_torch(d_g)
                wo_t = torch_mod.empty((nt, 3), dtype=torch_mod.float64, device="cuda")
                wo = wp_mod.from_torch(wo_t)

                def _run_warp(
                    a_t: Any = wt,
                    a_s: Any = ws,
                    a_m: Any = wm,
                    a_d: Any = wd,
                    a_o: Any = wo,
                    count_t: int = nt,
                    count_s: int = ns,
                ) -> Any:
                    wp_mod.launch(
                        wp_kernel,
                        dim=count_t,
                        inputs=[a_t, a_s, a_m, a_d, a_o, count_s],
                        device="cuda",
                    )
                    wp_mod.synchronize()

                _run_warp()
                parity["warp_vs_cpu"] = _max_rel_err(_to_cpu_numpy(wo_t), out_cpu)
                competitors.append(("warp_cuda", _run_warp, gpu_timer))

        timings = _run_alternating(competitors, warmup=warmup, rounds=rounds)
        results.append({
            "operator": "laplace_line_singularity_eval",
            "case": f"T{nt}_P{ns}",
            "dtype": "float64",
            "status": "ok",
            "parity_rel_err": parity,
            "tolerance": tol,
            "parity_passed": all(v <= tol for v in parity.values()),
            "timings": timings,
        })
    return results


def _bench_dense_lu(
    active_backend: str,
    sizes: list[int],
    dtype_name: str,
    warmup: int,
    rounds: int,
    seed: int,
    torch_mod: Any | None,
    scipy_la: Any | None,
    tenuon_stream: Any | None,
) -> list[dict[str, Any]]:
    """Benchmark tenuon.ops.DenseLU vs scipy.linalg.lu_factor and torch.linalg.lu_factor."""
    results: list[dict[str, Any]] = []
    solver_compiled = _has_tenuon_flag("cusolver_compiled") or _has_tenuon_flag("rocsolver_compiled")
    gpu_on = active_backend in ("cuda", "rocm") and torch_mod is not None
    if not gpu_on or not solver_compiled:
        reason = "No GPU backend active" if not gpu_on else "Neither cuSOLVER nor rocSOLVER is compiled"
        results.append({
            "operator": "DenseLU",
            "case": "all",
            "dtype": dtype_name,
            "status": "skipped",
            "reason": reason,
            "parity_rel_err": {},
            "tolerance": _parity_tol(dtype_name),
            "parity_passed": True,
            "timings": {},
        })
        return results

    tol = _parity_tol(dtype_name)
    dt_np = np.float64 if dtype_name == "float64" else np.float32
    itemsize = 8 if dtype_name == "float64" else 4
    free_vram = _free_vram_bytes(torch_mod)
    gpu_timer = _make_gpu_timer(torch_mod, tenuon_stream, use_torch_events=True)
    lu_obj = ops.DenseLU(dtype_name)

    for n in sizes:
        est_bytes = 3 * n * n * itemsize
        if free_vram is not None and est_bytes > int(0.65 * free_vram):
            results.append({
                "operator": "DenseLU",
                "case": f"N={n}",
                "dtype": dtype_name,
                "status": "skipped",
                "reason": f"Insufficient free VRAM (est {est_bytes / 1e9:.2f} GB > 65% of {free_vram / 1e9:.2f} GB)",
                "parity_rel_err": {},
                "tolerance": tol,
                "parity_passed": True,
                "timings": {},
            })
            continue

        rng = np.random.default_rng(seed + 8000 + n)
        a_host = (rng.standard_normal((n, n)) / math.sqrt(n)).astype(dt_np)
        a_host += (4.0 * np.eye(n, dtype=dt_np))
        a_f = np.asfortranarray(a_host)
        b_f = np.asfortranarray(rng.standard_normal((n, 1)).astype(dt_np))

        a_src_g = _to_gpu_tensor(torch_mod, a_f.T).T
        a_work_g = a_src_g.T.clone().T
        b_src_g = _to_gpu_tensor(torch_mod, b_f.T).T
        b_work_g = b_src_g.T.clone().T

        # Verify solve parity against CPU reference for modest N or torch on large N.
        lu_obj.factorize(a_work_g, stream=tenuon_stream)
        lu_obj.solve(b_work_g, stream=tenuon_stream)
        if tenuon_stream is not None:
            tenuon_stream.synchronize()
        torch_mod.cuda.synchronize()
        x_tenuon = _to_cpu_numpy(b_work_g)
        res = a_f.astype(np.float64) @ x_tenuon.astype(np.float64) - b_f.astype(np.float64)
        rel_res = float(np.linalg.norm(res) / (np.linalg.norm(a_f.astype(np.float64)) * np.linalg.norm(x_tenuon.astype(np.float64)) + np.linalg.norm(b_f.astype(np.float64))))
        parity: dict[str, float] = {"tenuon_backward_err": rel_res}

        def _run_tenuon(
            lu_inst: Any = lu_obj,
            aw: Any = a_work_g,
            asrc: Any = a_src_g,
            bw: Any = b_work_g,
            bsrc: Any = b_src_g,
        ) -> Any:
            aw.copy_(asrc)
            bw.copy_(bsrc)
            lu_inst.factorize(aw, stream=tenuon_stream)
            lu_inst.solve(bw, stream=tenuon_stream)

        def _run_torch_lu(asrc: Any = a_src_g, bsrc: Any = b_src_g) -> Any:
            lu_f, piv = torch_mod.linalg.lu_factor(asrc)
            return torch_mod.linalg.lu_solve(lu_f, piv, bsrc)

        x_torch = _to_cpu_numpy(_run_torch_lu())
        parity["tenuon_vs_torch"] = _max_rel_err(x_tenuon, x_torch)

        competitors: list[tuple[str, Callable[[], Any], Callable[[Callable[[], Any]], float]]] = [
            (f"tenuon_{active_backend}", _run_tenuon, gpu_timer),
            ("torch_gpu", _run_torch_lu, gpu_timer),
        ]

        if scipy_la is not None and n <= 4000:
            def _run_scipy(mat: np.ndarray = a_f, rhs: np.ndarray = b_f) -> Any:
                lu_s, piv_s = scipy_la.lu_factor(mat, check_finite=False)
                return scipy_la.lu_solve((lu_s, piv_s), rhs, check_finite=False)

            competitors.append(("scipy_cpu", _run_scipy, _time_cpu_call))

        timings = _run_alternating(competitors, warmup=warmup, rounds=rounds)
        results.append({
            "operator": "DenseLU",
            "case": f"N={n}",
            "dtype": dtype_name,
            "status": "ok",
            "parity_rel_err": parity,
            "tolerance": tol,
            "parity_passed": all(v <= tol for v in parity.values()),
            "timings": timings,
        })
    return results


def _render_markdown(payload: dict[str, Any]) -> str:
    """Render a Markdown report strictly from recorded JSON benchmark metrics."""
    env = payload["environment"]
    cfg = payload["config"]
    lines: list[str] = [
        "# Tenuon Portable GPU Benchmark Suite Report",
        "",
        "Every numerical figure in this document is generated directly from the paired JSON file.",
        "",
        "## Environment",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Timestamp (UTC) | `{env['timestamp_utc']}` |",
        f"| Platform | `{env['platform']}` |",
        f"| Python | `{env['python']}` |",
        f"| NumPy | `{env['numpy']}` |",
        f"| Tenuon | `{env['tenuon_version']}` |",
        f"| Active backend | `{env['active_backend']}` |",
        f"| Available backends | `{env['available_backends']}` |",
        f"| CPU AVX2 / AVX-512 | `{env['cpu_has_avx2']}` / `{env['cpu_has_avx512']}` |",
        f"| CUDA / cuSOLVER compiled | `{env['cuda_compiled']}` / `{env['cusolver_compiled']}` |",
        f"| ROCm / rocSOLVER compiled | `{env['rocm_compiled']}` / `{env['rocsolver_compiled']}` |",
        f"| PyTorch GPU / Warp CUDA | `{env['torch_gpu_available']}` / `{env['warp_cuda_available']}` |",
    ]
    if "gpu_name" in env:
        lines.append(f"| GPU device | `{env['gpu_name']}` |")
        lines.append(f"| GPU total VRAM | `{env['gpu_total_memory_bytes'] / 1e9:.2f} GB` |")
    lines.extend([
        "",
        "## Configuration",
        "",
        f"- Mode: `{'smoke' if cfg['smoke'] else 'full'}`",
        f"- Dtype: `{cfg['dtype']}`",
        f"- Rounds: `{cfg['rounds']}` (warmup: `{cfg['warmup']}`)",
        f"- Seed: `{cfg['seed']}`",
        "",
        "## Results",
        "",
        "| Operator | Case | Dtype | Status | Median Timings (ms) | Speedup vs CPU | Max Parity Rel Err | Pass |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    active_gpu_key = f"tenuon_{env['active_backend']}"
    for row in payload["results"]:
        if row["status"] != "ok":
            reason = row.get("reason", "")
            lines.append(
                f"| `{row['operator']}` | `{row['case']}` | `{row['dtype']}` | `{row['status']}` "
                f"| {reason} | n/a | n/a | n/a |"
            )
            continue
        timings = row["timings"]
        t_parts = [f"{k}: {v['median_ms']:.4f}" for k, v in timings.items()]
        timing_str = "<br>".join(t_parts)
        speedup_str = "n/a"
        if active_gpu_key in timings and "tenuon_cpu" in timings:
            gpu_ms = timings[active_gpu_key]["median_ms"]
            cpu_ms = timings["tenuon_cpu"]["median_ms"]
            if gpu_ms > 0.0:
                speedup_str = f"{cpu_ms / gpu_ms:.2f}x"
        max_err = max(row["parity_rel_err"].values()) if row["parity_rel_err"] else 0.0
        lines.append(
            f"| `{row['operator']}` | `{row['case']}` | `{row['dtype']}` | `{row['status']}` "
            f"| {timing_str} | {speedup_str} | `{max_err:.3e}` | `{row['parity_passed']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Portable GPU benchmark suite for Tenuon (CUDA, ROCm, CPU smoke)."
    )
    parser.add_argument(
        "--backend",
        choices=("cuda", "rocm", "auto"),
        default="auto",
        help="Target backend to benchmark (default: auto).",
    )
    parser.add_argument(
        "--allow-cpu-smoke",
        action="store_true",
        help="Allow running on CPU when neither CUDA nor ROCm is available.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run 1 round with tiny sizes to verify script correctness and parity.",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=15,
        help="Number of alternating timed rounds per operator (default: 15).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="Number of warmup iterations per competitor (default: 3).",
    )
    parser.add_argument(
        "--dtype",
        choices=("float64", "float32"),
        default="float64",
        help="Primary dtype for Biot-Savart and DenseLU benchmarks (default: float64).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic input generation.",
    )
    parser.add_argument("--out-json", type=str, default=None, help="Output JSON report path.")
    parser.add_argument("--out-md", type=str, default=None, help="Output Markdown report path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark suite, verify parity, and optionally write reports."""
    args = _parse_args(argv)
    active_backend = _detect_backend(args.backend, args.allow_cpu_smoke)
    torch_mod = _import_torch_gpu() if active_backend in ("cuda", "rocm") else None
    wp_mod = _import_warp_cuda() if active_backend == "cuda" else None
    scipy_la = _import_scipy_linalg()

    if active_backend in ("cuda", "rocm") and torch_mod is None:
        print(
            "ERROR: PyTorch GPU runtime is required to allocate GPU input buffers "
            "and time CUDA/ROCm events in this suite.",
            file=sys.stderr,
        )
        return 2

    # Use a blocking stream so default-stream torch.cuda.Event brackets wait for Tenuon kernels.
    tenuon_stream = (
        tenuon.Stream(active_backend, blocking=True) if active_backend in ("cuda", "rocm") else None
    )
    rounds = 1 if args.smoke else max(1, int(args.rounds))
    warmup = 1 if args.smoke else max(0, int(args.warmup))

    if args.smoke:
        bs_mat_sizes = [24]
        bs_tens_sizes = [24]
        bs_vjp_sizes = [24]
        poly_sizes = [16]
        lap2d_sizes = [24]
        schur_cases = [(2, 16)]
        chain_cases = [(2, 16)]
        sing_cases = [(32, 64)]
        lu_sizes = [64]
    else:
        bs_mat_sizes = [160, 960, 3200]
        bs_tens_sizes = [160, 960]
        bs_vjp_sizes = [160, 960]
        poly_sizes = [168, 656, 1620]
        lap2d_sizes = [120, 320, 640]
        schur_cases = [(8, 200)]
        chain_cases = [(8, 200)]
        sing_cases = [(256, 512), (1024, 1024)]
        lu_sizes = [160, 960, 1620, 4000, 8000, 12000]

    env = _collect_environment(active_backend, torch_mod, wp_mod)
    results: list[dict[str, Any]] = []
    results.extend(
        _bench_biot_savart_matrix(
            active_backend, bs_mat_sizes, args.dtype, warmup, rounds, args.seed, torch_mod, tenuon_stream
        )
    )
    results.extend(
        _bench_biot_savart_tensor(
            active_backend, bs_tens_sizes, args.dtype, warmup, rounds, args.seed, torch_mod, tenuon_stream
        )
    )
    results.extend(
        _bench_biot_savart_vjp(
            active_backend, bs_vjp_sizes, warmup, rounds, args.seed, torch_mod, tenuon_stream
        )
    )
    results.extend(
        _bench_laplace_polygons(
            active_backend, poly_sizes, warmup, rounds, args.seed, torch_mod, tenuon_stream
        )
    )
    results.extend(
        _bench_laplace_2d_stream_linear(
            active_backend, lap2d_sizes, warmup, rounds, args.seed, torch_mod, tenuon_stream
        )
    )
    results.extend(
        _bench_block3_schur_reduce(
            active_backend, schur_cases, warmup, rounds, args.seed, torch_mod, tenuon_stream
        )
    )
    results.extend(
        _bench_sparse_dense_chain_update(
            active_backend, chain_cases, warmup, rounds, args.seed, torch_mod, tenuon_stream
        )
    )
    results.extend(
        _bench_laplace_line_singularity(
            active_backend, sing_cases, warmup, rounds, args.seed, torch_mod, wp_mod, tenuon_stream
        )
    )
    results.extend(
        _bench_dense_lu(
            active_backend, lu_sizes, args.dtype, warmup, rounds, args.seed, torch_mod, scipy_la, tenuon_stream
        )
    )

    all_passed = all(row["parity_passed"] for row in results)
    payload: dict[str, Any] = {
        "environment": env,
        "config": {
            "backend_requested": args.backend,
            "allow_cpu_smoke": bool(args.allow_cpu_smoke),
            "smoke": bool(args.smoke),
            "dtype": args.dtype,
            "rounds": rounds,
            "warmup": warmup,
            "seed": int(args.seed),
        },
        "all_parity_passed": all_passed,
        "results": results,
    }

    if args.out_json:
        out_json = pathlib.Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md_text = _render_markdown(payload)
    if args.out_md:
        out_md = pathlib.Path(args.out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8")

    print(md_text)
    if not all_passed:
        print("ERROR: One or more parity checks exceeded tolerance.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
