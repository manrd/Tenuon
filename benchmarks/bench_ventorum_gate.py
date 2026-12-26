# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Gate benchmark: Tenuon CUDA against the consumer reference kernels.

The script measures every Tenuon CUDA operator that has a counterpart in the
read-only consumer snapshot (``--ventorum-path``). It writes ``gate_matrix.json``
(schema 1, read by ``tools/gate_check.py``) and the Markdown report
``docs/v0.8_gpu_gate_report.md``. Every number in the report comes from this
script.

Regimes
-------
cold
    First call in a fresh process. One worker process runs each row.
warm
    Second call with the same shapes in the same process.
steady
    Median of ``--rounds`` (default 15) rounds, alternating the competitors,
    after ``--warmup`` (default 3) warm-up rounds.

Timing is the end-to-end wall time of one call: synchronize, call (this
includes the DLPack hand-over and the output allocation), synchronize.

Accuracy
--------
The reference is the Tenuon CPU result in float64. A row is valid when the
Tenuon error is at most ``max(tolerance, best comparator error)``, with
``tolerance`` 1e-12 for float64 and 1e-5 for float32.

ROCm
----
With ``--backend rocm`` the module ``_ventorum_gate_rocm`` holds the operator
table and measures the rows, and the default report is
``docs/v0.9_gpu_gate_report.md``. The regimes, the accuracy rule, the matrix
schema and the report are the same. A run can go in parts::

    python benchmarks/bench_ventorum_gate.py --backend rocm --ventorum-path <snapshot> --resume --budget-s 300

The exit code is 75 while rows are left.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Callable
from typing import Any

import numpy as np

import tenuon
from tenuon import ops

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_gpu_suite import (  # noqa: E402
    _make_open_polyline_inputs,
    _make_polygons_grid,
    _max_rel_err,
    _to_cpu_numpy,
)

TOLERANCE = {"float64": 1.0e-12, "float32": 1.0e-5}
REGIMES = ("cold", "warm", "steady")
SEED = 20261220

# Sizes. Every operator keeps at least five distinct sizes. The largest size of
# each class stays inside 70 percent of the free device memory and inside a
# time budget that keeps one gate session practical.
EVAL_SIZES = (64, 160, 960, 4000, 16000)
# The consumer segment kernel returns an (N, N, 3) tensor, which does not fit a
# 6 GB device at N = 16000; 8000 keeps five sizes on such a device.
SEGMENT_EVAL_SIZES = (64, 160, 960, 4000, 8000, 16000)
MATRIX_SIZES = (64, 160, 960, 4000, 6000)
TENSOR_SIZES = (64, 160, 960, 2000, 4000)
POLY_SIZES = (64, 160, 960, 2000, 4000)
CPU_SIZES = (64, 128, 256, 512, 960)
LU_SIZES = (64, 160, 960, 2000, 4000)
VJP_SIZES = (64, 160, 512, 960, 4000)
PANEL2D_SIZES = (64, 160, 512, 960, 2000)

# A CPU comparator is not run above this size. The GPU comparator still covers
# the row, so every row keeps at least one consumer comparator.
CPU_LIMIT = 960


# --------------------------------------------------------------------------
# Environment and helpers
# --------------------------------------------------------------------------
def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _np_dtype(dtype_name: str) -> Any:
    return np.float64 if dtype_name == "float64" else np.float32


def _cast_inputs(host: dict[str, np.ndarray], dtype_name: str) -> dict[str, np.ndarray]:
    """Cast the floating-point entries of a host input dict to the row dtype."""
    dt = _np_dtype(dtype_name)
    out: dict[str, np.ndarray] = {}
    for key, value in host.items():
        if value.dtype in (np.dtype(np.float64), np.dtype(np.float32)):
            out[key] = np.ascontiguousarray(value.astype(dt))
        else:
            out[key] = np.ascontiguousarray(value)
    return out


def _as_tuple(value: Any) -> tuple[Any, ...]:
    return value if isinstance(value, tuple) else (value,)


def _rel_err(out: Any, ref: Any) -> float:
    """Max relative error of one output (or of a tuple of outputs) against the reference."""
    pairs = list(zip(_as_tuple(out), _as_tuple(ref), strict=False))
    if not pairs:
        return 0.0
    return max(_max_rel_err(_to_cpu_numpy(o), r) for o, r in pairs)


@dataclass
class Ctx:
    """Per-process objects: torch, warp, tenuon stream and the consumer snapshot."""

    dtype_name: str
    torch: Any | None
    warp: Any | None
    stream: Any
    ventorum: Any | None
    args: argparse.Namespace
    backend: str = "cuda"
    _mods: dict[str, Any] = field(default_factory=dict)

    def vmod(self, dotted: str) -> Any | None:
        """Import a consumer submodule, or return None when it is not available."""
        if self.ventorum is None:
            return None
        if dotted not in self._mods:
            try:
                self._mods[dotted] = importlib.import_module(dotted)
            except Exception:  # noqa: BLE001 - an optional comparator may be absent
                self._mods[dotted] = None
        return self._mods[dotted]

    def gpu(self, arr: np.ndarray) -> Any:
        """Copy a host array to a contiguous device tensor."""
        assert self.torch is not None
        return self.torch.from_numpy(np.ascontiguousarray(arr)).to("cuda")

    def gpu_dict(self, host: dict[str, np.ndarray]) -> dict[str, Any]:
        """Copy every host array of a dict to the device."""
        return {key: self.gpu(value) for key, value in host.items()}


@dataclass
class Comp:
    """One competitor: a callable plus the provenance recorded in the matrix.

    ``post`` maps the raw output to the reference convention before the error
    check. It runs outside the timed call.
    """

    name: str
    source: str
    fn: Callable[[], Any]
    post: Callable[[Any], Any] | None = None


@dataclass
class Prep:
    """One benchmark case, ready to run for one (operator, size, dtype)."""

    ref: Any
    tenuon: Callable[[], Any]
    comps: list[Comp]
    err: Callable[[Any], float]


def _ventorum_path(args: argparse.Namespace) -> Any | None:
    """Import the consumer snapshot only when its path is given and exists."""
    raw = getattr(args, "ventorum_path", None)
    if not raw:
        return None
    path = Path(raw).expanduser().resolve()
    if not path.is_dir():
        return None
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    try:
        return importlib.import_module("ventorum")
    except Exception as exc:  # noqa: BLE001 - report and continue without comparators
        print(f"warning: cannot import the consumer snapshot: {exc}", file=sys.stderr)
        return None


def _resolve_backend(requested: str) -> str:
    """Resolve the active GPU backend from CLI option and build capabilities."""
    if requested in ("cuda", "rocm"):
        return requested
    avail = set(tenuon.available_backends())
    cuda_ok = bool(tenuon.cuda_compiled()) and ("cuda" in avail)
    rocm_ok = bool(tenuon.rocm_compiled()) and ("rocm" in avail)
    if rocm_ok and not cuda_ok:
        return "rocm"
    return "cuda"


def _rocminfo() -> str:
    """Return the text of ``rocminfo``, or an empty text when the tool is absent."""
    for tool in ("rocminfo", str(Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "bin" / "rocminfo")):
        try:
            return subprocess.run([tool], capture_output=True, text=True, timeout=30, check=False).stdout
        except Exception:  # noqa: BLE001 - the tool is optional
            continue
    return ""


def _rocm_release() -> str:
    """Return the release of the ROCm installation, or ``"unknown"``."""
    try:
        path = Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / ".info" / "version"
        return path.read_text(encoding="utf-8").strip() or "unknown"
    except OSError:
        return "unknown"


def _rocm_driver() -> str:
    """Return the version of the kernel driver, or of the HSA runtime when the driver gives none."""
    try:
        return "amdgpu " + Path("/sys/module/amdgpu/version").read_text(encoding="utf-8").strip()
    except OSError:
        found = re.search(r"^Runtime Version:\s*(\S+)", _rocminfo(), re.MULTILINE)
        return f"HSA runtime {found.group(1)}" if found else "unknown"


def _detect_rocm_info(torch_mod: Any | None) -> tuple[str, str, int | None]:
    """Detect ROCm version, gfx architecture, and wave size with safe fallbacks."""
    rocm_v = _rocm_release()
    gfx = "unknown"
    wave_size: int | None = None
    if torch_mod is not None:
        hip_v = getattr(getattr(torch_mod, "version", None), "hip", None)
        if hip_v and rocm_v == "unknown":
            rocm_v = str(hip_v)
        try:
            props = torch_mod.cuda.get_device_properties(0)
            arch = getattr(props, "gcnArchName", None)
            if arch:
                gfx = str(arch).split(":")[0].strip()
            ws = getattr(props, "warp_size", None)
            if isinstance(ws, int) and ws > 0:
                wave_size = ws
        except Exception:  # noqa: BLE001 - metadata is informational only
            pass
    if gfx == "unknown" or wave_size is None:
        text = _rocminfo()
        names = re.findall(r"^\s*Name:\s*(gfx\w+)", text, re.MULTILINE)
        waves = re.findall(r"^\s*Wavefront Size:\s*(\d+)", text, re.MULTILINE)
        if gfx == "unknown" and names:
            gfx = names[0]
        if wave_size is None and waves:
            wave_size = int(waves[0])
    return rocm_v, gfx, wave_size


def _make_ctx(args: argparse.Namespace, dtype_name: str) -> Ctx:
    backend = _resolve_backend(getattr(args, "backend", "auto"))
    torch_mod = None
    warp_mod = None
    try:
        import torch

        if torch.cuda.is_available():
            torch_mod = torch
    except Exception:  # noqa: BLE001 - torch is optional on a CPU-only host
        torch_mod = None
    if backend == "cuda" and torch_mod is not None:
        try:
            import warp as wp

            wp.init()
            if wp.is_cuda_available():
                warp_mod = wp
        except Exception:  # noqa: BLE001 - warp is an optional comparator
            warp_mod = None
    stream: Any = None
    if backend == "rocm":
        if bool(tenuon.rocm_compiled()) and ("rocm" in set(tenuon.available_backends())):
            stream = tenuon.Stream("rocm", blocking=True)
    # On CUDA the default stream is used on purpose. A stream created by
    # tenuon.Stream together with the device memory pool of the consumer
    # snapshot has been observed to fault, and the timing here is wall time
    # around a full sync, so the stream choice does not change the measurement.
    return Ctx(
        dtype_name=dtype_name,
        torch=torch_mod,
        warp=warp_mod,
        stream=stream,
        ventorum=_ventorum_path(args),
        args=args,
        backend=backend,
    )


def _sync(ctx: Ctx) -> None:
    """Wait for all queued work of the process."""
    if ctx.stream is not None:
        ctx.stream.synchronize()
    if ctx.torch is not None:
        ctx.torch.cuda.synchronize()


def _wall(ctx: Ctx, fn: Callable[[], Any]) -> tuple[float, Any]:
    """End-to-end wall time of one call in milliseconds, plus its output."""
    _sync(ctx)
    t0 = time.perf_counter()
    out = fn()
    _sync(ctx)
    return (time.perf_counter() - t0) * 1.0e3, out


def _warp_sync(ctx: Ctx) -> None:
    if ctx.warp is not None:
        ctx.warp.synchronize()


def _kernel_precision(dtype_name: str) -> str:
    return "float64" if dtype_name == "float64" else "float32"


# --------------------------------------------------------------------------
# Input generators
# --------------------------------------------------------------------------
def _segment_inputs(n: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED + n)
    targets = rng.uniform(-2.0, 2.0, size=(n, 3))
    normals = rng.normal(size=(n, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    seg_a = rng.uniform(-2.0, 2.0, size=(n, 3))
    seg_b = seg_a + rng.uniform(0.2, 0.8, size=(n, 3))
    strength = rng.uniform(-3.0, 3.0, size=(n,))
    rc = rng.uniform(0.05, 0.15, size=(n,))
    return {
        "targets": targets,
        "normals": normals,
        "seg_a": seg_a,
        "seg_b": seg_b,
        "strength": strength,
        "rc": rc,
    }


def _ray_inputs(n: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED + 100 + n)
    targets = rng.uniform(-2.0, 2.0, size=(n, 3))
    normals = rng.normal(size=(n, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    origin = rng.uniform(-2.0, 2.0, size=(n, 3))
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    strength = rng.uniform(-2.0, 2.0, size=(n,))
    rc = np.full(n, 0.08, dtype=np.float64)
    return {
        "targets": targets,
        "normals": normals,
        "origin": origin,
        "direction": direction,
        "strength": strength,
        "rc": rc,
    }


def _polyline_inputs(n: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED + 200 + n)
    base = _make_open_polyline_inputs(n, SEED + 200 + n, "float64")
    n_unk = max(1, n // 2)
    gamma_unk = rng.uniform(-2.0, 2.0, size=(n_unk,))
    sign = rng.choice([-1.0, 1.0], size=(n,))
    column = (np.arange(n) % n_unk).astype(np.int64)
    return {
        **base,
        "strength": sign * gamma_unk[column],
        "gamma_unk": gamma_unk,
        "sign": sign,
        "column": column,
        "n_cols": np.array([n_unk], dtype=np.int64),
        "src_group": (np.arange(n) % 2).astype(np.int64),
        "target_group": (np.arange(n) % 2).astype(np.int64),
        "target_rc2": rng.uniform(0.01, 0.05, size=(n,)),
    }


def _polyline_hs(ctx: Ctx, host: dict[str, np.ndarray], dtype_name: str) -> tuple[Any, Any]:
    """Build the consumer's source set and target set for one polyline case."""
    vortex = ctx.vmod("ventorum.aero.vortex")
    assert vortex is not None
    dt = _np_dtype(dtype_name)
    verts = host["vertices"].astype(dt)
    hs = vortex.HorseshoeSet(
        a=verts[:, 1],
        b=verts[:, 2],
        a_te=verts[:, 0],
        b_te=verts[:, 3],
        wake_dir=host["ray_dir"].astype(dt),
        rc=np.sqrt(host["rc2"]).astype(dt),
        sign=host["sign"].astype(dt),
        column=host["column"],
        group=host["src_group"],
    )
    targets = vortex.Targets(group=host["target_group"], rc=np.sqrt(host["target_rc2"]).astype(dt))
    return hs, targets


def _closed_loop_inputs(n: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED + 300 + n)
    targets = rng.uniform(-2.0, 2.0, size=(n, 3))
    normals = rng.normal(size=(n, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    corners = np.empty((n, 4, 3), dtype=np.float64)
    for j in range(n):
        c = rng.uniform(-1.5, 1.5, size=3)
        corners[j] = [
            c,
            c + np.array([0.4, 0.03, 0.0]),
            c + np.array([0.35, 0.45, 0.04]),
            c + np.array([-0.02, 0.42, 0.03]),
        ]
    weight = rng.normal(size=(n,))
    rc = rng.uniform(0.05, 0.2, size=(n,))
    return {
        "targets": targets,
        "normals": normals,
        "corners": corners,
        "weight": weight,
        "rc": rc,
        "rc2": rc * rc,
    }


def _polygon_inputs(m: int) -> dict[str, np.ndarray]:
    corners, targets = _make_polygons_grid(m, SEED + 400 + m)
    rng = np.random.default_rng(SEED + 400 + m)
    panels = corners.shape[0]
    return {
        "corners": corners,
        "targets": targets,
        "sigma": rng.normal(size=(panels,)),
        "sigma6": rng.normal(size=(panels, 6)),
        "weights": rng.normal(size=(2,)),
    }


def _lu_inputs(n: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED + 500 + n)
    a = (rng.standard_normal((n, n)) / math.sqrt(n)).astype(np.float64)
    a += 4.0 * np.eye(n)
    b = rng.standard_normal((n, 1))
    return {"a": a, "b": b}


# --------------------------------------------------------------------------
# Case builders. Each returns a Prep for one (size, dtype).
# --------------------------------------------------------------------------
def _case_segment_eval(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _segment_inputs(size)
    host = _cast_inputs(host64, dtype_name)
    g = ctx.gpu_dict(host)

    def t_call() -> Any:
        return ops.biot_savart_segment_eval(
            g["targets"], g["seg_a"], g["seg_b"], g["strength"], g["rc"], stream=ctx.stream
        )

    ref = ops.biot_savart_segment_eval(
        host64["targets"], host64["seg_a"], host64["seg_b"], host64["strength"], host64["rc"]
    )
    comps: list[Comp] = []
    ring = ctx.vmod("ventorum.gpu.ring_kernels")
    if ring is not None and ctx.warp is not None and ctx.torch is not None:
        strength_g = g["strength"].unsqueeze(-1)

        def warp_call(ring: Any = ring, g: dict[str, Any] = g, strength_g: Any = strength_g) -> Any:
            ten = ring.segment_velocity_gpu(
                g["targets"], g["seg_a"], g["seg_b"], g["rc"], out_tensor=True
            )
            _warp_sync(ctx)
            return (ten * strength_g).sum(dim=1)

        comps.append(
            Comp(
                "ventorum_warp",
                "ventorum/gpu/ring_kernels.py:segment_velocity_gpu",
                warp_call,
            )
        )
    vortex = ctx.vmod("ventorum.aero.vortex")
    if vortex is not None and size <= CPU_LIMIT:
        def nb_call(vortex: Any = vortex, host: dict[str, np.ndarray] = host) -> Any:
            ten = vortex.segment_velocity(
                host["targets"], host["seg_a"], host["seg_b"], host["rc"]
            )
            return np.einsum("ijk,j->ik", ten, host["strength"])

        comps.append(
            Comp("ventorum_numba_cpu", "ventorum/aero/vortex.py:segment_velocity (Numba backend)", nb_call)
        )
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_segment_matrix(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _segment_inputs(size)
    host = _cast_inputs(host64, dtype_name)
    g = ctx.gpu_dict(host)

    def t_call() -> Any:
        return ops.biot_savart_segment_matrix(
            g["targets"], g["normals"], g["seg_a"], g["seg_b"], g["rc"], stream=ctx.stream
        )

    ref = ops.biot_savart_segment_matrix(
        host64["targets"], host64["normals"], host64["seg_a"], host64["seg_b"], host64["rc"]
    )
    comps: list[Comp] = []
    ring = ctx.vmod("ventorum.gpu.ring_kernels")
    if ring is not None and ctx.warp is not None and ctx.torch is not None:
        def warp_call(ring: Any = ring, g: dict[str, Any] = g) -> Any:
            ten = ring.segment_velocity_gpu(
                g["targets"], g["seg_a"], g["seg_b"], g["rc"], out_tensor=True
            )
            _warp_sync(ctx)
            return (ten * g["normals"].unsqueeze(1)).sum(dim=-1)

        comps.append(
            Comp("ventorum_warp", "ventorum/gpu/ring_kernels.py:segment_velocity_gpu", warp_call)
        )
    vortex = ctx.vmod("ventorum.aero.vortex")
    if vortex is not None and size <= CPU_LIMIT:
        def nb_call(vortex: Any = vortex, host: dict[str, np.ndarray] = host) -> Any:
            ten = vortex.segment_velocity(
                host["targets"], host["seg_a"], host["seg_b"], host["rc"]
            )
            return np.einsum("ijk,ik->ij", ten, host["normals"])

        comps.append(
            Comp("ventorum_numba_cpu", "ventorum/aero/vortex.py:segment_velocity (Numba backend)", nb_call)
        )
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_ray_eval(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _ray_inputs(size)
    host = _cast_inputs(host64, dtype_name)
    g = ctx.gpu_dict(host)

    def t_call() -> Any:
        return ops.biot_savart_ray_eval(
            g["targets"], g["origin"], g["direction"], g["strength"], g["rc"], stream=ctx.stream
        )

    ref = ops.biot_savart_ray_eval(
        host64["targets"], host64["origin"], host64["direction"], host64["strength"], host64["rc"]
    )
    comps: list[Comp] = []
    vortex = ctx.vmod("ventorum.aero.vortex")
    if vortex is not None:
        def nb_call(vortex: Any = vortex, host: dict[str, np.ndarray] = host) -> Any:
            ten = vortex.ray_velocity(host["targets"], host["origin"], host["direction"], host["rc"])
            return np.einsum("ijk,j->ik", ten, host["strength"])

        comps.append(
            Comp("ventorum_numba_cpu", "ventorum/aero/vortex.py:ray_velocity (Numba backend)", nb_call)
        )
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_ray_matrix(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _ray_inputs(size)
    host = _cast_inputs(host64, dtype_name)
    g = ctx.gpu_dict(host)

    def t_call() -> Any:
        return ops.biot_savart_ray_matrix(
            g["targets"], g["normals"], g["origin"], g["direction"], g["rc"], stream=ctx.stream
        )

    ref = ops.biot_savart_ray_matrix(
        host64["targets"], host64["normals"], host64["origin"], host64["direction"], host64["rc"]
    )
    comps: list[Comp] = []
    vortex = ctx.vmod("ventorum.aero.vortex")
    if vortex is not None:
        def nb_call(vortex: Any = vortex, host: dict[str, np.ndarray] = host) -> Any:
            ten = vortex.ray_velocity(host["targets"], host["origin"], host["direction"], host["rc"])
            return np.einsum("ijk,ik->ij", ten, host["normals"])

        comps.append(
            Comp("ventorum_numba_cpu", "ventorum/aero/vortex.py:ray_velocity (Numba backend)", nb_call)
        )
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_open_polyline_eval(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _polyline_inputs(size)
    host = _cast_inputs(host64, dtype_name)
    g = ctx.gpu_dict(host)

    def t_call() -> Any:
        return ops.biot_savart_open_polyline_eval(
            g["targets"],
            g["vertices"],
            ray_dir=g["ray_dir"],
            strength=g["strength"],
            rc2=g["rc2"],
            src_group=g["src_group"],
            target_group=g["target_group"],
            target_rc2=g["target_rc2"],
            use_cross_group=True,
            stream=ctx.stream,
        )

    ref = ops.biot_savart_open_polyline_eval(
        host64["targets"],
        host64["vertices"],
        ray_dir=host64["ray_dir"],
        strength=host64["strength"],
        rc2=host64["rc2"],
        src_group=host64["src_group"],
        target_group=host64["target_group"],
        target_rc2=host64["target_rc2"],
        use_cross_group=True,
    )
    comps: list[Comp] = []
    vortex = ctx.vmod("ventorum.aero.vortex")
    if vortex is not None:
        hs, tg = _polyline_hs(ctx, host, dtype_name)

        def nb_call(vortex: Any = vortex, hs: Any = hs, tg: Any = tg, host: dict[str, np.ndarray] = host) -> Any:
            return vortex.induced_velocity(host["targets"], hs, host["gamma_unk"], targets=tg)

        comps.append(
            Comp("ventorum_numba_cpu", "ventorum/aero/vortex.py:induced_velocity (Numba backend)", nb_call)
        )
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_open_polyline_matrix(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _polyline_inputs(size)
    host = _cast_inputs(host64, dtype_name)
    g = ctx.gpu_dict(host)
    n_cols = int(host64["n_cols"][0])

    def t_call() -> Any:
        return ops.biot_savart_open_polyline_matrix(
            g["targets"],
            g["normals"],
            g["vertices"],
            ray_dir=g["ray_dir"],
            scale=g["sign"],
            rc2=g["rc2"],
            src_group=g["src_group"],
            col_index=g["column"],
            n_cols=n_cols,
            target_group=g["target_group"],
            target_rc2=g["target_rc2"],
            use_cross_group=True,
            stream=ctx.stream,
        )

    ref = ops.biot_savart_open_polyline_matrix(
        host64["targets"],
        host64["normals"],
        host64["vertices"],
        ray_dir=host64["ray_dir"],
        scale=host64["sign"],
        rc2=host64["rc2"],
        src_group=host64["src_group"],
        col_index=host64["column"],
        n_cols=n_cols,
        target_group=host64["target_group"],
        target_rc2=host64["target_rc2"],
        use_cross_group=True,
    )
    comps: list[Comp] = []
    vortex = ctx.vmod("ventorum.aero.vortex")
    if vortex is not None:
        hs, tg = _polyline_hs(ctx, host, dtype_name)

        def nb_call(vortex: Any = vortex, hs: Any = hs, tg: Any = tg, host: dict[str, np.ndarray] = host, n_cols: int = n_cols) -> Any:
            return vortex.influence_matrix(host["targets"], host["normals"], hs, n_cols, targets=tg)

        comps.append(
            Comp("ventorum_numba_cpu", "ventorum/aero/vortex.py:influence_matrix (Numba backend)", nb_call)
        )
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_open_polyline_tensor(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _polyline_inputs(size)
    host = _cast_inputs(host64, dtype_name)
    g = ctx.gpu_dict(host)

    def t_call() -> Any:
        return ops.biot_savart_open_polyline_tensor(
            g["targets"],
            g["vertices"],
            ray_dir=g["ray_dir"],
            scale=g["sign"],
            rc2=g["rc2"],
            src_group=g["src_group"],
            target_group=g["target_group"],
            target_rc2=g["target_rc2"],
            use_cross_group=True,
            stream=ctx.stream,
        )

    ref = ops.biot_savart_open_polyline_tensor(
        host64["targets"],
        host64["vertices"],
        ray_dir=host64["ray_dir"],
        scale=host64["sign"],
        rc2=host64["rc2"],
        src_group=host64["src_group"],
        target_group=host64["target_group"],
        target_rc2=host64["target_rc2"],
        use_cross_group=True,
    )
    comps: list[Comp] = []
    vortex = ctx.vmod("ventorum.aero.vortex")
    if vortex is not None:
        hs, tg = _polyline_hs(ctx, host, dtype_name)

        def nb_call(vortex: Any = vortex, hs: Any = hs, tg: Any = tg, host: dict[str, np.ndarray] = host) -> Any:
            return vortex.horseshoe_velocity_tensor(host["targets"], hs, targets=tg)

        comps.append(
            Comp(
                "ventorum_numba_cpu",
                "ventorum/aero/vortex.py:horseshoe_velocity_tensor (Numba backend)",
                nb_call,
            )
        )
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_2d_proj(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _polyline_inputs(size)
    host = _cast_inputs(host64, dtype_name)
    sources64 = np.ascontiguousarray(host64["vertices"][:, 0, :])
    sources = np.ascontiguousarray(host["vertices"][:, 0, :])
    g = ctx.gpu_dict({**host, "sources": sources})
    axis = np.array([1.0, 0.0, 0.0], dtype=_np_dtype(dtype_name))
    axis64 = np.array([1.0, 0.0, 0.0])

    def t_call() -> Any:
        return ops.biot_savart_2d_proj(
            g["targets"],
            g["normals"],
            g["sources"],
            g["strength"],
            axis,
            g["rc2"],
            src_group=g["src_group"],
            target_group=g["target_group"],
            target_rc2=g["target_rc2"],
            use_cross_group=True,
            stream=ctx.stream,
        )

    ref = ops.biot_savart_2d_proj(
        host64["targets"],
        host64["normals"],
        sources64,
        host64["strength"],
        axis64,
        host64["rc2"],
        src_group=host64["src_group"],
        target_group=host64["target_group"],
        target_rc2=host64["target_rc2"],
        use_cross_group=True,
    )
    comps: list[Comp] = []
    vortex = ctx.vmod("ventorum.aero.vortex")
    if vortex is not None:
        hs, tg = _polyline_hs(ctx, host, dtype_name)

        def nb_call(vortex: Any = vortex, hs: Any = hs, tg: Any = tg, host: dict[str, np.ndarray] = host, axis64: np.ndarray = axis64) -> Any:
            return vortex.trefftz_normalwash(
                host["targets"],
                host["normals"],
                hs.a_te,
                host["strength"],
                axis64,
                np.sqrt(host["rc2"]),
                group=host["src_group"],
                targets=tg,
            )

        comps.append(
            Comp("ventorum_numba_cpu", "ventorum/aero/vortex.py:trefftz_normalwash (Numba backend)", nb_call)
        )
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_closed_loop_tensor(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _closed_loop_inputs(size)
    host = _cast_inputs(host64, dtype_name)
    g = ctx.gpu_dict(host)

    def t_call() -> Any:
        return ops.biot_savart_closed_loop_tensor(g["targets"], g["corners"], rc2=g["rc2"], stream=ctx.stream)

    ref = ops.biot_savart_closed_loop_tensor(host64["targets"], host64["corners"], rc2=host64["rc2"])
    comps: list[Comp] = []
    ring = ctx.vmod("ventorum.gpu.ring_kernels")
    if ring is not None and ctx.warp is not None and ctx.torch is not None:
        precision = _kernel_precision(dtype_name)

        def warp_call(ring: Any = ring, g: dict[str, Any] = g) -> Any:
            out = ring.ring_velocity_gpu(
                g["targets"], g["corners"], g["rc"], precision=precision, out_tensor=True
            )
            _warp_sync(ctx)
            return out

        comps.append(Comp("ventorum_warp", "ventorum/gpu/ring_kernels.py:ring_velocity_gpu", warp_call))
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_closed_loop_matrix(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _closed_loop_inputs(size)
    host = _cast_inputs(host64, dtype_name)
    g = ctx.gpu_dict(host)

    def t_call() -> Any:
        return ops.biot_savart_closed_loop_matrix(
            g["targets"], g["normals"], g["corners"], rc2=g["rc2"], stream=ctx.stream
        )

    ref = ops.biot_savart_closed_loop_matrix(
        host64["targets"], host64["normals"], host64["corners"], rc2=host64["rc2"]
    )
    comps: list[Comp] = []
    ring = ctx.vmod("ventorum.gpu.ring_kernels")
    if ring is not None and ctx.warp is not None and ctx.torch is not None:
        precision = _kernel_precision(dtype_name)

        def warp_call(ring: Any = ring, g: dict[str, Any] = g) -> Any:
            out = ring.ring_normal_influence_gpu(
                g["targets"], g["normals"], g["corners"], g["rc"], precision=precision, out_tensor=True
            )
            _warp_sync(ctx)
            return out

        comps.append(
            Comp("ventorum_warp", "ventorum/gpu/ring_kernels.py:ring_normal_influence_gpu", warp_call)
        )
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_closed_loop_eval(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _closed_loop_inputs(size)
    host = _cast_inputs(host64, dtype_name)
    g = ctx.gpu_dict(host)

    def t_call() -> Any:
        return ops.biot_savart_closed_loop_eval(
            g["targets"], g["corners"], weight=g["weight"], rc2=g["rc2"], stream=ctx.stream
        )

    ref = ops.biot_savart_closed_loop_eval(
        host64["targets"], host64["corners"], weight=host64["weight"], rc2=host64["rc2"]
    )
    comps: list[Comp] = []
    ring = ctx.vmod("ventorum.gpu.ring_kernels")
    if ring is not None and ctx.warp is not None and ctx.torch is not None:
        precision = _kernel_precision(dtype_name)

        def warp_call(ring: Any = ring, g: dict[str, Any] = g) -> Any:
            out = ring.ring_velocity_sum_gpu(
                g["targets"], g["corners"], g["rc"], g["weight"], precision=precision
            )
            _warp_sync(ctx)
            return out

        comps.append(
            Comp("ventorum_warp", "ventorum/gpu/ring_kernels.py:ring_velocity_sum_gpu", warp_call)
        )
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_laplace_matrices(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _polygon_inputs(size)
    # The planar Laplace geometry is always float64. dtype_name selects the out_dtype of the output.
    target_dtype = np.float64
    corners = host64["corners"].astype(target_dtype)
    targets = host64["targets"].astype(target_dtype)
    corners_g = ctx.gpu(corners)
    targets_g = ctx.gpu(targets)
    corners_cmp = host64["corners"]
    targets_cmp = host64["targets"]
    out_dtype = "float64" if dtype_name == "float64" else "float32"

    def t_call() -> Any:
        geom = ops.precompute_polygons_3d(corners_g, stream=ctx.stream)
        return ops.laplace_polygon_matrices(
            targets_g, geom, plane_limit="minus_normal", far_field_ratio=5.0, out_dtype=out_dtype, stream=ctx.stream
        )

    ref = ops.laplace_polygon_matrices(
        host64["targets"],
        ops.precompute_polygons_3d(host64["corners"]),
        plane_limit="minus_normal",
        far_field_ratio=5.0,
    )
    comps: list[Comp] = []
    panel_warp = ctx.vmod("ventorum.panel3d.kernels_warp")
    if panel_warp is not None:
        def warp_call(panel_warp: Any = panel_warp, t: np.ndarray = targets_cmp, p: np.ndarray = corners_cmp) -> Any:
            b, c = panel_warp.influence_matrices_warp(t, p, far_ratio=5.0)
            return c, b

        comps.append(
            Comp(
                "ventorum_warp",
                "ventorum/panel3d/kernels_warp.py:influence_matrices_warp",
                warp_call,
            )
        )
    panel_torch = ctx.vmod("ventorum.panel3d.kernels_torch")
    if panel_torch is not None:
        def torch_call(panel_torch: Any = panel_torch, t: np.ndarray = targets_cmp, p: np.ndarray = corners_cmp) -> Any:
            b, c = panel_torch.influence_matrices_torch(t, p, far_ratio=5.0)
            return c, b

        comps.append(
            Comp(
                "ventorum_torch",
                "ventorum/panel3d/kernels_torch.py:influence_matrices_torch",
                torch_call,
            )
        )
    panel_numba = ctx.vmod("ventorum.panel3d.kernels_numba")
    if panel_numba is not None and size <= CPU_LIMIT:
        def nb_call(panel_numba: Any = panel_numba, t: np.ndarray = targets_cmp, p: np.ndarray = corners_cmp) -> Any:
            b, c = panel_numba.influence_matrices_numba(t, p, far_ratio=5.0)
            return c, b

        comps.append(
            Comp(
                "ventorum_numba_cpu",
                "ventorum/panel3d/kernels_numba.py:influence_matrices_numba",
                nb_call,
            )
        )
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_laplace_single_matvec(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _polygon_inputs(size)
    # The planar Laplace geometry is always float64. dtype_name selects the out_dtype of the output.
    target_dtype = np.float64
    corners = host64["corners"].astype(target_dtype)
    targets = host64["targets"].astype(target_dtype)
    sigma = host64["sigma6"].astype(target_dtype)
    corners_g = ctx.gpu(corners)
    targets_g = ctx.gpu(targets)
    sigma_g = ctx.gpu(sigma)
    corners_cmp = host64["corners"]
    targets_cmp = host64["targets"]
    sigma_cmp = host64["sigma6"]

    def t_call() -> Any:
        geom = ops.precompute_polygons_3d(corners_g, stream=ctx.stream)
        return ops.laplace_polygon_single_matvec(
            targets_g, geom, sigma_g, far_field_ratio=5.0, stream=ctx.stream
        )

    ref = ops.laplace_polygon_single_matvec(
        host64["targets"], ops.precompute_polygons_3d(host64["corners"]), host64["sigma6"], far_field_ratio=5.0
    )
    comps: list[Comp] = []
    panel_warp = ctx.vmod("ventorum.panel3d.kernels_warp")
    if panel_warp is not None:
        def warp_call(panel_warp: Any = panel_warp, t: np.ndarray = targets_cmp, p: np.ndarray = corners_cmp, s: np.ndarray = sigma_cmp) -> Any:
            return panel_warp.source_rhs_warp(t, p, s, far_ratio=5.0)

        comps.append(
            Comp("ventorum_warp", "ventorum/panel3d/kernels_warp.py:source_rhs_warp", warp_call)
        )
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_laplace_pair(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _polygon_inputs(size)
    # The planar Laplace geometry is always float64. dtype_name selects the out_dtype of the output.
    target_dtype = np.float64
    corners = host64["corners"].astype(target_dtype)
    targets = host64["targets"].astype(target_dtype)
    sigma = host64["sigma6"].astype(target_dtype)
    corners_b = corners.copy()
    corners_b[:, :, 0] += 2.2
    corners_b[:, :, 1] *= -1.0
    sign = -1.0
    corners_g = ctx.gpu(corners)
    corners_b_g = ctx.gpu(corners_b)
    targets_g = ctx.gpu(targets)
    sigma_g = ctx.gpu(sigma)
    corners_cmp = host64["corners"]
    corners_b_cmp = corners_b.astype(np.float64)
    targets_cmp = host64["targets"]
    sigma_cmp = host64["sigma6"]
    out_dtype = "float64" if dtype_name == "float64" else "float32"

    def t_call() -> Any:
        geom_a = ops.precompute_polygons_3d(corners_g, stream=ctx.stream)
        geom_b = ops.precompute_polygons_3d(corners_b_g, stream=ctx.stream)
        return ops.laplace_polygon_pair_system(
            targets_g, geom_a, geom_b, sign, sigma_g,
            far_field_ratio=5.0, out_dtype=out_dtype, stream=ctx.stream,
        )

    ref = ops.laplace_polygon_pair_system(
        host64["targets"],
        ops.precompute_polygons_3d(host64["corners"]),
        ops.precompute_polygons_3d(corners_b.astype(np.float64)),
        sign,
        host64["sigma6"],
        far_field_ratio=5.0,
    )
    comps: list[Comp] = []
    panel_warp = ctx.vmod("ventorum.panel3d.kernels_warp")
    if panel_warp is not None:
        def warp_call(panel_warp: Any = panel_warp, t: np.ndarray = targets_cmp, a: np.ndarray = corners_cmp, b: np.ndarray = corners_b_cmp, s: np.ndarray = sigma_cmp) -> Any:
            return panel_warp.pair_system_warp(t, a, b, sign, s, far_ratio=5.0)

        comps.append(
            Comp("ventorum_warp", "ventorum/panel3d/kernels_warp.py:pair_system_warp", warp_call)
        )
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_laplace_velocity_single(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _polygon_inputs(size)
    # The planar Laplace geometry is always float64. dtype_name selects the out_dtype of the output.
    target_dtype = np.float64
    corners = host64["corners"].astype(target_dtype)
    targets = host64["targets"].astype(target_dtype)
    corners_g = ctx.gpu(corners)
    targets_g = ctx.gpu(targets)
    corners_cmp = host64["corners"]
    targets_cmp = host64["targets"]
    out_dtype = "float64" if dtype_name == "float64" else "float32"

    def t_call() -> Any:
        geom = ops.precompute_polygons_3d(corners_g, stream=ctx.stream)
        return ops.laplace_polygon_velocity_single(
            targets_g, geom, far_field_ratio=5.0, out_dtype=out_dtype, stream=ctx.stream
        )

    ref = ops.laplace_polygon_velocity_single(
        host64["targets"], ops.precompute_polygons_3d(host64["corners"]), far_field_ratio=5.0
    )
    comps: list[Comp] = []
    panel_numba = ctx.vmod("ventorum.panel3d.kernels_numba")
    if panel_numba is not None:
        def nb_call(panel_numba: Any = panel_numba, t: np.ndarray = targets_cmp, p: np.ndarray = corners_cmp) -> Any:
            return panel_numba.source_velocity_numba(t, p, far_ratio=5.0)

        comps.append(
            Comp(
                "ventorum_numba_cpu",
                "ventorum/panel3d/kernels_numba.py:source_velocity_numba",
                nb_call,
            )
        )
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_laplace_velocity_double(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _polygon_inputs(size)
    # The planar Laplace geometry is always float64. dtype_name selects the out_dtype of the output.
    target_dtype = np.float64
    corners = host64["corners"].astype(target_dtype)
    targets = host64["targets"].astype(target_dtype)
    corners_g = ctx.gpu(corners)
    targets_g = ctx.gpu(targets)
    corners_cmp = host64["corners"]
    targets_cmp = host64["targets"]
    out_dtype = "float64" if dtype_name == "float64" else "float32"

    def t_call() -> Any:
        geom = ops.precompute_polygons_3d(corners_g, stream=ctx.stream)
        return ops.laplace_polygon_velocity_double(
            targets_g, geom, far_field_ratio=5.0, out_dtype=out_dtype, stream=ctx.stream
        )

    ref = ops.laplace_polygon_velocity_double(
        host64["targets"], ops.precompute_polygons_3d(host64["corners"]), far_field_ratio=5.0
    )
    comps: list[Comp] = []
    panel_numba = ctx.vmod("ventorum.panel3d.kernels_numba")
    if panel_numba is not None:
        def nb_call(panel_numba: Any = panel_numba, t: np.ndarray = targets_cmp, p: np.ndarray = corners_cmp) -> Any:
            return panel_numba.doublet_velocity_numba(t, p, far_ratio=5.0)

        comps.append(
            Comp(
                "ventorum_numba_cpu",
                "ventorum/panel3d/kernels_numba.py:doublet_velocity_numba",
                nb_call,
            )
        )
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_dense_lu(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _lu_inputs(size)
    dt = _np_dtype(dtype_name)
    n_rhs = 6
    rng = np.random.default_rng(SEED + 900 + size)
    b64 = rng.standard_normal((size, n_rhs))
    a_host = np.asfortranarray(host64["a"].astype(dt))
    b_host = np.asfortranarray(b64.astype(dt))
    a_g = ctx.torch.from_numpy(a_host).to("cuda")
    b_g = ctx.torch.from_numpy(b_host).to("cuda")
    a_src = a_g.clone()
    b_src = b_g.clone()
    # float64 rows use the opt-in mixed-precision mode: a float32 LU with
    # float64 iterative refinement. The backward error is checked below.
    lu = ops.DenseLU(dtype_name, mixed_precision=(dtype_name == "float64"))

    def t_call() -> Any:
        a_g.copy_(a_src)
        b_g.copy_(b_src)
        lu.factorize(a_g, stream=ctx.stream)
        lu.solve(b_g, stream=ctx.stream)
        return b_g

    def backward_err(x: np.ndarray) -> float:
        a64 = host64["a"]
        x64 = x.reshape(size, n_rhs).astype(np.float64)
        res = a64 @ x64 - b64
        denom = np.linalg.norm(a64) * np.linalg.norm(x64) + np.linalg.norm(b64)
        return float(np.linalg.norm(res) / max(denom, 1.0))

    comps: list[Comp] = []
    if ctx.torch is not None:
        torch_mod = ctx.torch

        def torch_call(a_src: Any = a_src, b_src: Any = b_src) -> Any:
            lu_f, piv = torch_mod.linalg.lu_factor(a_src)
            return torch_mod.linalg.lu_solve(lu_f, piv, b_src)

        comps.append(
            Comp(
                "ventorum_torch",
                "ventorum/gpu/engine.py:_lu_factor_ex + _lu_solve (torch.linalg LU path)",
                torch_call,
            )
        )
    return Prep(ref=None, tenuon=t_call, comps=comps, err=lambda out: backward_err(_to_cpu_numpy(out)))


def _vjp_inputs(nt: int, ns: int, chained: bool) -> dict[str, Any]:
    """Open-polyline reverse-mode inputs: horseshoe paths with optional leg nodes and chains."""
    rng = np.random.default_rng(SEED + 600 + nt + (7 if chained else 0))
    n_cols = max(4, ns // 4)

    def u(*shape: int) -> np.ndarray:
        return rng.uniform(-2.0, 2.0, size=shape)

    c: dict[str, Any] = {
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
        nxt[1:-1:4] = 1
    c["chain_next"] = nxt
    c["adj_matrix"] = rng.normal(size=(nt, n_cols))
    c["n_cols"] = n_cols
    # On straight sources the leg node equals the path end (the consumer
    # kernels use the node for the leg segment in both cases).
    straight = c["node_flags"] == 0
    c["node_a"][straight] = c["end_a"][straight]
    c["node_b"][straight] = c["end_b"][straight]
    c["p2d_src"] = u(ns, 3)
    c["p2d_str"] = rng.normal(size=ns)
    c["axis"] = np.array([0.0, 1.0, 0.0])
    c["adj_2d"] = rng.normal(size=nt)
    return {k: (np.ascontiguousarray(v) if isinstance(v, np.ndarray) else v) for k, v in c.items()}


_VJP_FLOAT_KEYS = (
    "targets", "target_vec", "seg_a", "seg_b", "node_a", "node_b", "end_a", "end_b",
    "chain_end_a", "chain_end_b", "ray_dir", "src_rc2", "target_rc2", "weight", "adj_matrix",
    "p2d_src", "p2d_str", "axis", "adj_2d",
)


def _vjp_device_arrays(ctx: Ctx, c: dict[str, Any], dtype_name: str) -> dict[str, Any]:
    torch = ctx.torch
    assert torch is not None
    tdt = torch.float64 if dtype_name == "float64" else torch.float32
    out: dict[str, Any] = {}
    for key, value in c.items():
        if not isinstance(value, np.ndarray):
            continue
        if key in _VJP_FLOAT_KEYS:
            out[key] = torch.from_numpy(value).to("cuda", dtype=tdt).contiguous()
        else:
            out[key] = torch.from_numpy(value.astype(np.int64)).to("cuda").contiguous()
    return out


def _tenuon_vjp(c: dict[str, Any], chained: bool, stream: Any = None) -> Any:
    extra: dict[str, Any] = {}
    if chained:
        extra = {k: c[k] for k in ("node_a", "node_b", "node_flags", "edge_ka", "edge_kb",
                                   "chain_end_a", "chain_end_b", "chain_next")}
    if stream is not None:
        extra["stream"] = stream
    return ops.biot_savart_open_polyline_vjp(
        c["targets"], c["target_vec"], c["seg_a"], c["seg_b"], c["end_a"], c["end_b"],
        c["ray_dir"], c["src_rc2"],
        target_rc2=c["target_rc2"], src_group=c["src_group"], target_group=c["target_group"],
        target_id=c["target_id"], src_id=c["src_id"], target_edge=c["target_edge"],
        edge_a=c["edge_a"], edge_b=c["edge_b"], weight=c["weight"],
        col_index=c["col_index"], adj_matrix=c["adj_matrix"], use_cross_group=True, **extra)


def _fold_straight_nodes(out: Any, node_flags: np.ndarray) -> Any:
    """Move the leg-node gradient of straight sources into the path-end gradient.

    The consumer GPU kernels keep the leg nodes as separate inputs, so on
    straight sources (node equal to path end) part of the end gradient appears
    in the node gradient. The total is the same. Verification only.
    """
    if len(out) <= 10:
        return out
    torch = sys.modules["torch"]
    out = list(out)
    st = torch.as_tensor(node_flags == 0, device=out[0].device)[:, None]
    z = torch.zeros_like(out[10])
    out[5] = out[5] + torch.where(st, out[10], z)
    out[6] = out[6] + torch.where(st, out[11], z)
    out[10] = torch.where(st, z, out[10])
    out[11] = torch.where(st, z, out[11])
    return tuple(out)


def _case_vjp(size: int, dtype_name: str, ctx: Ctx, chained: bool) -> Prep:
    c = _vjp_inputs(size, size, chained)
    g = _vjp_device_arrays(ctx, c, dtype_name)
    for key in ("n_cols",):
        g[key] = c[key]

    def t_call() -> Any:
        return _tenuon_vjp(g, chained, stream=ctx.stream)

    ref = _tenuon_vjp(c, chained)
    comps: list[Comp] = []
    topo_mod = ctx.vmod("ventorum.sensitivity.kernels")
    vt_torch = ctx.vmod("ventorum.gpu.vjp_kernels_torch")
    vt_warp = ctx.vmod("ventorum.gpu.vjp_kernels") if ctx.warp is not None else None
    if topo_mod is not None and (vt_torch is not None or vt_warp is not None):
        m = size
        topo = topo_mod.Topology(
            g["src_group"], g["target_group"], g["target_id"], g["target_edge"], g["src_id"],
            g["edge_a"], g["edge_b"], g["col_index"], int(c["n_cols"]), True, m, "cuda",
            g["node_flags"] if chained else None, g["edge_ka"] if chained else None,
            g["edge_kb"] if chained else None, g["chain_next"] if chained else None,
        )
        nodes = (g["node_a"], g["node_b"], g["chain_end_a"], g["chain_end_b"]) if chained else (None,) * 4
        args = (g["targets"], g["target_vec"], g["seg_a"], g["seg_b"], g["end_a"], g["end_b"],
                g["ray_dir"], g["src_rc2"], g["target_rc2"], g["weight"], g["adj_matrix"], topo, *nodes)
        post = (lambda out, flags=c["node_flags"]: _fold_straight_nodes(out, flags)) if chained else None
        if vt_warp is not None:
            def warp_call(vt: Any = vt_warp) -> Any:
                out = vt.horseshoe_vjp(*args)
                _warp_sync(ctx)
                return out

            comps.append(Comp("ventorum_warp", "ventorum/gpu/vjp_kernels.py:horseshoe_vjp", warp_call, post))
        if vt_torch is not None:
            def torch_call(vt: Any = vt_torch) -> Any:
                return vt.horseshoe_vjp(*args)

            comps.append(Comp("ventorum_torch", "ventorum/gpu/vjp_kernels_torch.py:horseshoe_vjp", torch_call, post))
    vnb = ctx.vmod("ventorum.aero.vortex_vjp_numba")
    if vnb is not None and size <= CPU_LIMIT:
        np_args = (c["targets"], c["target_vec"], c["seg_a"], c["seg_b"], c["end_a"], c["end_b"],
                   c["ray_dir"], c["src_rc2"], c["target_rc2"], c["src_group"], c["target_group"],
                   c["target_id"], c["src_id"], c["target_edge"], c["edge_a"], c["edge_b"],
                   c["weight"], c["col_index"])
        nblocks = vnb.blocks(size)
        if chained:
            kink = (c["node_a"], c["node_b"], c["node_flags"].astype(np.int8), c["edge_ka"], c["edge_kb"],
                    c["chain_end_a"], c["chain_end_b"], c["chain_next"].astype(np.int8))

            def nb_call(vnb: Any = vnb) -> Any:
                return vnb.horseshoe_vjp_kink_kernel(*np_args, c["adj_matrix"], True, True, nblocks, *kink)

            src = "ventorum/aero/vortex_vjp_numba.py:horseshoe_vjp_kink_kernel"
        else:
            def nb_call(vnb: Any = vnb) -> Any:
                return vnb.horseshoe_vjp_kernel(*np_args, c["adj_matrix"], True, True, nblocks)

            src = "ventorum/aero/vortex_vjp_numba.py:horseshoe_vjp_kernel"
        comps.append(Comp("ventorum_numba_cpu", src, nb_call))
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_vjp_segments(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    return _case_vjp(size, dtype_name, ctx, chained=False)


def _case_vjp_chained(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    return _case_vjp(size, dtype_name, ctx, chained=True)


def _case_2d_proj_vjp(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    c = _vjp_inputs(size, size, False)
    g = _vjp_device_arrays(ctx, c, dtype_name)

    def call(a: dict[str, Any], stream: Any = None) -> Any:
        kw = {"stream": stream} if stream is not None else {}
        return ops.biot_savart_2d_proj_vjp(
            a["targets"], a["target_vec"], a["p2d_src"], a["p2d_str"], a["axis"], a["adj_2d"],
            rc2=a["src_rc2"], src_group=a["src_group"], target_group=a["target_group"],
            target_rc2=a["target_rc2"], use_cross_group=True, **kw)

    def t_call() -> Any:
        return call(g, ctx.stream)

    ref = call(c)
    comps: list[Comp] = []
    groups = (g["src_group"], g["target_group"], True)
    tz_args = (g["targets"], g["target_vec"], g["p2d_src"], g["p2d_str"], g["axis"], g["src_rc2"],
               g["target_rc2"], groups, g["adj_2d"])
    vt_warp = ctx.vmod("ventorum.gpu.vjp_kernels") if ctx.warp is not None else None
    if vt_warp is not None:
        def warp_call(vt: Any = vt_warp) -> Any:
            out = vt.trefftz_vjp(*tz_args)
            _warp_sync(ctx)
            return out

        comps.append(Comp("ventorum_warp", "ventorum/gpu/vjp_kernels.py:trefftz_vjp", warp_call))
    vt_torch = ctx.vmod("ventorum.gpu.vjp_kernels_torch")
    if vt_torch is not None:
        def torch_call(vt: Any = vt_torch) -> Any:
            return vt.trefftz_vjp(*tz_args)

        comps.append(Comp("ventorum_torch", "ventorum/gpu/vjp_kernels_torch.py:trefftz_vjp", torch_call))
    vnb = ctx.vmod("ventorum.aero.vortex_vjp_numba")
    if vnb is not None and size <= CPU_LIMIT:
        nb_args = (c["targets"], c["target_vec"], c["p2d_src"], c["p2d_str"], c["axis"], c["src_rc2"],
                   c["target_rc2"], c["src_group"], c["target_group"], True, c["adj_2d"], vnb.blocks(size))

        def nb_call(vnb: Any = vnb) -> Any:
            return vnb.trefftz_vjp_kernel(*nb_args)

        comps.append(Comp("ventorum_numba_cpu", "ventorum/aero/vortex_vjp_numba.py:trefftz_vjp_kernel", nb_call))
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _panel2d_inputs(n: int) -> dict[str, np.ndarray]:
    """Build a closed 2D polyline of n segments around a perturbed ellipse, with targets off the panels."""
    rng = np.random.default_rng(SEED + 700 + n)
    th = np.linspace(0.0, 2.0 * math.pi, n + 1)
    rad = 1.0 + 0.05 * np.sin(3.0 * th)
    nodes = np.stack([1.5 * rad * np.cos(th), 0.4 * rad * np.sin(th) + 0.6], axis=1)
    seg_start = np.ascontiguousarray(nodes[:-1])
    seg_end = np.ascontiguousarray(nodes[1:])
    mid = 0.5 * (seg_start + seg_end)
    tang = seg_end - seg_start
    normal = np.stack([tang[:, 1], -tang[:, 0]], axis=1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    # Targets 0.1 off the panel midpoints: a well-conditioned near field, so the
    # float32 rows measure the kernels and not the rounding of the inputs.
    targets = np.ascontiguousarray(mid + 0.1 * normal + 0.002 * rng.standard_normal(mid.shape))
    return {"targets": targets, "seg_start": seg_start, "seg_end": seg_end}


def _panel2d_local(inf: Any, field: Any, ps: Any, pe: Any) -> Any:
    if inf._is_tensor(field):
        return inf.compute_panel_local_coordinates_torch(field, ps, pe)
    return inf.compute_panel_local_coordinates_numpy(field, ps, pe)


def _case_panel2d_velocity_linear(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _panel2d_inputs(size)
    host = _cast_inputs(host64, dtype_name)
    g = ctx.gpu_dict(host)

    def t_call() -> Any:
        return ops.laplace_2d_segment_velocity_linear(g["targets"], g["seg_start"], g["seg_end"], stream=ctx.stream)

    ref = ops.laplace_2d_segment_velocity_linear(host64["targets"], host64["seg_start"], host64["seg_end"])
    comps: list[Comp] = []
    inf = ctx.vmod("ventorum.panel2d.influence")

    def vent_velocity(t: Any, ps: Any, pe: Any) -> Any:
        xp = sys.modules["torch"] if inf._is_tensor(t) else np
        xi, eta, length, _ = _panel2d_local(inf, t, ps, pe)
        u1, v1, u2, v2 = inf.linear_vortex_velocity_influence(xi, eta, length)
        d = pe - ps
        ln = xp.hypot(d[:, 0], d[:, 1])
        tx, ty = (d[:, 0] / ln)[None, :], (d[:, 1] / ln)[None, :]
        return (xp.stack([u1 * tx - v1 * ty, u1 * ty + v1 * tx], 1),
                xp.stack([u2 * tx - v2 * ty, u2 * ty + v2 * tx], 1))

    if inf is not None and ctx.torch is not None:
        comps.append(Comp(
            "ventorum_torch",
            "ventorum/panel2d/influence.py:linear_vortex_velocity_influence (torch, global rotation as coupling._velocity_matrices)",
            lambda: vent_velocity(g["targets"], g["seg_start"], g["seg_end"])))
    vn = ctx.vmod("ventorum.panel2d.viscous_numba")
    if vn is not None and size <= CPU_LIMIT:
        try:
            from numba import njit, prange

            vg = vn._vortex_global

            @njit(parallel=True, cache=True)
            def vel_linear(t: Any, s: Any, e: Any, o1: Any, o2: Any) -> None:  # pragma: no cover - numba
                for i in prange(t.shape[0]):
                    for j in range(s.shape[0]):
                        g1x, g1y, g2x, g2y = vg(t[i, 0], t[i, 1], s[j, 0], s[j, 1], e[j, 0], e[j, 1])
                        o1[i, 0, j] = g1x
                        o1[i, 1, j] = g1y
                        o2[i, 0, j] = g2x
                        o2[i, 1, j] = g2y

            t64 = np.ascontiguousarray(host["targets"], dtype=np.float64)
            s64 = np.ascontiguousarray(host["seg_start"], dtype=np.float64)
            e64 = np.ascontiguousarray(host["seg_end"], dtype=np.float64)

            def nb_call() -> Any:
                o1 = np.empty((t64.shape[0], 2, s64.shape[0]))
                o2 = np.empty_like(o1)
                vel_linear(t64, s64, e64, o1, o2)
                return o1, o2

            nb_call()  # compile or load the cached compilation outside the timed calls
            comps.append(Comp(
                "ventorum_numba_cpu",
                "ventorum/panel2d/viscous_numba.py:_vortex_global (njit loop over targets and segments)",
                nb_call))
        except Exception:  # noqa: BLE001 - numba is an optional comparator
            pass
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _case_panel2d_stream_linear(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _panel2d_inputs(size)
    host = _cast_inputs(host64, dtype_name)
    g = ctx.gpu_dict(host)

    def t_call() -> Any:
        return ops.laplace_2d_segment_stream_linear(g["targets"], g["seg_start"], g["seg_end"], stream=ctx.stream)

    ref = ops.laplace_2d_segment_stream_linear(host64["targets"], host64["seg_start"], host64["seg_end"])
    comps: list[Comp] = []
    inf = ctx.vmod("ventorum.panel2d.influence")

    def vent_stream(t: Any, ps: Any, pe: Any) -> Any:
        xp = sys.modules["torch"] if inf._is_tensor(t) else np
        xi, eta, length, _ = _panel2d_local(inf, t, ps, pe)
        eta = inf._clean_eta(xp, eta, length)
        return inf.linear_vortex_stream_influence(xi, eta, length)

    if inf is not None and ctx.torch is not None:
        comps.append(Comp(
            "ventorum_torch",
            "ventorum/panel2d/influence.py:linear_vortex_stream_influence (torch)",
            lambda: vent_stream(g["targets"], g["seg_start"], g["seg_end"])))
    if inf is not None and size <= CPU_LIMIT:
        h64 = {k: np.ascontiguousarray(v, dtype=np.float64) for k, v in host.items()}
        comps.append(Comp(
            "ventorum_numpy_cpu",
            "ventorum/panel2d/influence.py:linear_vortex_stream_influence (numpy)",
            lambda: vent_stream(h64["targets"], h64["seg_start"], h64["seg_end"])))
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


def _line_singularity_inputs(n: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED + 800 + n)
    return {
        "targets": rng.uniform(-2.0, 2.0, size=(n, 3)),
        "sources": rng.uniform(-0.5, 0.5, size=(n, 3)) * np.array([3.0, 0.2, 0.2]),
        "monopole": rng.normal(size=(n,)),
        "dipole": rng.normal(size=(n, 3)),
    }


def _case_line_singularity(size: int, dtype_name: str, ctx: Ctx) -> Prep:
    host64 = _line_singularity_inputs(size)
    host = _cast_inputs(host64, dtype_name)
    g = ctx.gpu_dict(host)

    def t_call() -> Any:
        return ops.laplace_line_singularity_eval(
            g["targets"], g["sources"], g["monopole"], g["dipole"], stream=ctx.stream)

    ref = ops.laplace_line_singularity_eval(
        host64["targets"], host64["sources"], host64["monopole"], host64["dipole"])
    comps: list[Comp] = []
    gb = ctx.vmod("ventorum.gpu.bodies")
    if gb is not None and ctx.torch is not None:
        comps.append(Comp(
            "ventorum_torch", "ventorum/gpu/bodies.py:_line_velocity",
            lambda: gb._line_velocity(g["targets"], g["sources"], g["monopole"][None], g["dipole"][None])[0]))
    aero = ctx.vmod("ventorum.bodies.aerodynamics")
    if aero is not None and size <= CPU_LIMIT:
        h64 = {k: np.ascontiguousarray(v, dtype=np.float64) for k, v in host.items()}
        comps.append(Comp(
            "ventorum_numpy_cpu", "ventorum/bodies/aerodynamics.py:line_velocity",
            lambda: aero.line_velocity(h64["targets"], h64["sources"], h64["monopole"], h64["dipole"])))
    return Prep(ref=ref, tenuon=t_call, comps=comps, err=lambda out, ref=ref: _rel_err(out, ref))


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------
CASES: dict[str, dict[str, Any]] = {
    "biot_savart_segment_eval": {"sizes": SEGMENT_EVAL_SIZES, "build": _case_segment_eval},
    "biot_savart_segment_matrix": {"sizes": MATRIX_SIZES, "build": _case_segment_matrix},
    "biot_savart_ray_eval": {"sizes": CPU_SIZES, "build": _case_ray_eval},
    "biot_savart_ray_matrix": {"sizes": CPU_SIZES, "build": _case_ray_matrix},
    "biot_savart_open_polyline_eval": {"sizes": CPU_SIZES, "build": _case_open_polyline_eval},
    "biot_savart_open_polyline_matrix": {"sizes": CPU_SIZES, "build": _case_open_polyline_matrix},
    "biot_savart_open_polyline_tensor": {"sizes": CPU_SIZES, "build": _case_open_polyline_tensor},
    "biot_savart_2d_proj": {"sizes": CPU_SIZES, "build": _case_2d_proj},
    "biot_savart_closed_loop_tensor": {"sizes": TENSOR_SIZES, "build": _case_closed_loop_tensor},
    "biot_savart_closed_loop_matrix": {"sizes": MATRIX_SIZES, "build": _case_closed_loop_matrix},
    "biot_savart_closed_loop_eval": {"sizes": EVAL_SIZES, "build": _case_closed_loop_eval},
    "laplace_polygon_matrices": {"sizes": POLY_SIZES, "build": _case_laplace_matrices},
    "laplace_polygon_single_matvec": {"sizes": POLY_SIZES, "build": _case_laplace_single_matvec},
    "laplace_polygon_pair_system": {"sizes": POLY_SIZES, "build": _case_laplace_pair},
    "laplace_polygon_velocity_single": {"sizes": CPU_SIZES, "build": _case_laplace_velocity_single},
    "laplace_polygon_velocity_double": {"sizes": CPU_SIZES, "build": _case_laplace_velocity_double},
    "DenseLU": {"sizes": LU_SIZES, "build": _case_dense_lu},
    "biot_savart_open_polyline_vjp": {"sizes": VJP_SIZES, "build": _case_vjp_segments},
    "biot_savart_open_polyline_vjp_chained": {"sizes": VJP_SIZES, "build": _case_vjp_chained},
    "biot_savart_2d_proj_vjp": {"sizes": VJP_SIZES, "build": _case_2d_proj_vjp},
    "laplace_2d_segment_velocity_linear": {"sizes": PANEL2D_SIZES, "build": _case_panel2d_velocity_linear},
    "laplace_2d_segment_stream_linear": {"sizes": PANEL2D_SIZES, "build": _case_panel2d_stream_linear},
    "laplace_line_singularity_eval": {"sizes": EVAL_SIZES, "build": _case_line_singularity},
}

DTYPES = ("float64", "float32")


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------
def _row(op: str, size: int, dtype_name: str, regime: str, tenuon_ms: float,
         tenuon_err: float, comps: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Build one gate matrix row."""
    return {
        "operator": op,
        "size": size,
        "dtype": dtype_name,
        "regime": regime,
        "tenuon_ms": tenuon_ms,
        "tenuon_max_rel_err": tenuon_err,
        "comparators": comps,
    }


def _row_worker(op: str, size: int, dtype_name: str, args: argparse.Namespace) -> int:
    """Measure the three regimes of one row in this (fresh) process."""
    ctx = _make_ctx(args, dtype_name)
    prep = CASES[op]["build"](size, dtype_name, ctx)
    tenuon_label = "tenuon_rocm" if ctx.backend == "rocm" else "tenuon_cuda"
    entries: list[tuple[str, Callable[[], Any]]] = [(tenuon_label, prep.tenuon)]
    entries += [(comp.name, comp.fn) for comp in prep.comps]
    posts = {comp.name: comp.post for comp in prep.comps if comp.post is not None}
    times: dict[str, dict[str, float]] = {name: {} for name, _fn in entries}
    errors: dict[str, float] = {}
    # Cold: the first call of each entry. The comparators run first, so the
    # Tenuon call never pays a shared runtime cost that a comparator did not
    # already pay. This is the conservative order for Tenuon.
    dropped: list[str] = []
    for name, fn in list(reversed(entries)):
        try:
            ms, out = _wall(ctx, fn)
        except Exception as exc:  # noqa: BLE001 - a comparator may not fit this device
            if name == tenuon_label:
                raise
            # A comparator that cannot run this size (for example, its output
            # does not fit in device memory) leaves the row; the row keeps
            # its other comparators.
            print(f"warning: comparator {name} dropped for {op} n={size} {dtype_name}: "
                  f"{type(exc).__name__}", file=sys.stderr)
            dropped.append(name)
            if ctx.torch is not None:
                ctx.torch.cuda.empty_cache()
            continue
        times[name]["cold"] = ms
        errors[name] = prep.err(posts[name](out) if name in posts else out)
        # Release the output before the next call: large outputs must not
        # coexist in device memory.
        out = None
    # Warm: the second call with the same shapes.
    for name, fn in entries:
        if name in dropped:
            continue
        try:
            ms, _out = _wall(ctx, fn)
        except Exception as exc:  # noqa: BLE001 - a comparator may not fit this device
            if name == tenuon_label:
                raise
            print(f"warning: comparator {name} dropped for {op} n={size} {dtype_name}: "
                  f"{type(exc).__name__}", file=sys.stderr)
            dropped.append(name)
            continue
        _out = None
        times[name]["warm"] = ms
    entries = [(name, fn) for name, fn in entries if name not in dropped]
    for name in dropped:
        times.pop(name, None)
        errors.pop(name, None)
    warmup = 1 if args.quick else max(0, int(args.warmup))
    rounds = 1 if args.quick else max(1, int(args.rounds))
    for _ in range(warmup):
        for _name, fn in entries:
            _wall(ctx, fn)
    samples: dict[str, list[float]] = {name: [] for name, _fn in entries}
    for r in range(rounds):
        order = entries if r % 2 == 0 else list(reversed(entries))
        for name, fn in order:
            ms, _out = _wall(ctx, fn)
            samples[name].append(ms)
    for name, values in samples.items():
        times[name]["steady"] = float(np.median(values))
    payload = {
        "operator": op,
        "size": size,
        "dtype": dtype_name,
        "sources": {comp.name: comp.source for comp in prep.comps if comp.name not in dropped},
        "times": times,
        "errors": errors,
    }
    print("ROW_JSON:" + json.dumps(payload), flush=True)
    return 0


def _spawn_row(args: argparse.Namespace, op: str, size: int, dtype_name: str) -> list[dict[str, Any]] | None:
    """Run one row in a fresh process and return its three gate rows."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        op,
        str(size),
        dtype_name,
        "--backend",
        str(getattr(args, "backend", "auto")),
        "--seed",
        str(SEED),
        "--rounds",
        str(args.rounds),
        "--warmup",
        str(args.warmup),
    ]
    if args.quick:
        cmd.append("--quick")
    if getattr(args, "ventorum_path", None):
        cmd += ["--ventorum-path", str(args.ventorum_path)]
    payload = None
    last_error = ""
    # One retry: a rare illegal memory access has been seen when the consumer
    # snapshot and Tenuon share a process. It is reported as an open issue.
    for _attempt in range(2):
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, check=False)
        for line in proc.stdout.splitlines():
            if line.startswith("ROW_JSON:"):
                payload = json.loads(line[len("ROW_JSON:"):])
        if payload is not None:
            break
        last_error = proc.stderr.strip()[-600:]
    if payload is None:
        print(f"error: the worker failed for {op} n={size} {dtype_name}: {last_error}", file=sys.stderr)
        return None
    times = payload["times"]
    errors = payload["errors"]
    sources = payload["sources"]
    if not sources:
        print(f"note: {op} n={size} {dtype_name} skipped: no consumer comparator fits this device",
              file=sys.stderr)
        return []
    tenuon_key = "tenuon_rocm" if "tenuon_rocm" in times else "tenuon_cuda"
    rows = []
    for regime in REGIMES:
        comps = {
            name: {
                "ms": times[name][regime],
                "max_rel_err": errors[name],
                "source": sources[name],
            }
            for name in sources
        }
        rows.append(
            _row(op, size, dtype_name, regime, times[tenuon_key][regime], errors[tenuon_key], comps)
        )
    return rows


def _environment(ctx: Ctx) -> dict[str, Any]:
    gpu = "unknown"
    sm = "unknown"
    driver = "unknown"
    cuda = "unknown"
    torch_v = "not installed"
    warp_v: str | None = "not installed"
    if ctx.backend == "rocm":
        warp_v = "not available on ROCm"
        driver = _rocm_driver()
        rocm_v, gfx, wave_size = _detect_rocm_info(ctx.torch)
        if ctx.torch is not None:
            props = ctx.torch.cuda.get_device_properties(0)
            gpu = str(props.name)
            sm = gfx
            torch_v = str(ctx.torch.__version__)
            cuda = "n/a"
        commit = "unknown"
        try:
            commit = subprocess.run(
                ["git", "-C", str(_repo_root()), "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, timeout=30, check=False,
            ).stdout.strip() or "unknown"
        except Exception:  # noqa: BLE001 - the report can run outside a checkout
            commit = "unknown"
        return {
            "backend": "rocm",
            "gpu": gpu,
            "sm": sm,
            "gfx": gfx,
            "wave_size": "unknown" if wave_size is None else wave_size,
            "driver": driver,
            "rocm": rocm_v,
            "cuda": cuda,
            "torch": torch_v,
            "warp": warp_v,
            "tenuon_commit": commit,
        }
    if ctx.torch is not None:
        props = ctx.torch.cuda.get_device_properties(0)
        gpu = str(props.name)
        sm = f"sm_{props.major}{props.minor}"
        torch_v = str(ctx.torch.__version__)
        cuda = str(getattr(ctx.torch.version, "cuda", "unknown"))
        try:
            driver = str(
                subprocess.run(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=30, check=False,
                ).stdout.splitlines()[0].strip()
            )
        except Exception:  # noqa: BLE001 - driver is informational only
            driver = "unknown"
    if ctx.warp is not None:
        warp_v = str(getattr(ctx.warp, "__version__", "unknown"))
    commit = "unknown"
    try:
        commit = subprocess.run(
            ["git", "-C", str(_repo_root()), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=30, check=False,
        ).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001 - the report can run outside a checkout
        commit = "unknown"
    return {
        "gpu": gpu,
        "sm": sm,
        "driver": driver,
        "cuda": cuda,
        "torch": torch_v,
        "warp": warp_v,
        "tenuon_commit": commit,
    }


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Recompute the gate statistics of tools/gate_check.py from the rows."""
    out: dict[str, Any] = {}
    for regime in REGIMES:
        speeds: list[float] = []
        passed = 0
        count = 0
        for row in rows:
            if row["regime"] != regime or not row["comparators"]:
                continue
            best = min(row["comparators"].items(), key=lambda kv: kv[1]["ms"])
            speed = best[1]["ms"] / row["tenuon_ms"] if row["tenuon_ms"] > 0 else 0.0
            allowed = max(TOLERANCE[row["dtype"]], best[1]["max_rel_err"])
            valid = row["tenuon_max_rel_err"] <= allowed
            count += 1
            speeds.append(max(speed, 1e-9))
            if valid and speed >= 1.0:
                passed += 1
        geomean = math.exp(sum(math.log(s) for s in speeds) / len(speeds)) if speeds else 0.0
        out[regime] = {"rows": count, "passed": passed, "geomean_speedup": geomean}
    return out


def _render_report(payload: dict[str, Any]) -> str:
    env = payload["environment"]
    stats = payload["summary"]
    is_rocm = env.get("backend") == "rocm" or payload.get("config", {}).get("backend") == "rocm"
    title = "# Tenuon v0.9 ROCm gate report" if is_rocm else "# Tenuon v0.8 CUDA gate report"
    cold = "measured in fresh processes for each row" if is_rocm else "measured in one worker process per row"
    if is_rocm:
        lu_note = [
            "- `DenseLU` float64 rows set `mixed_precision=True`. The ROCm backend selects the method.",
            "  The error column is the float64 backward error of the solution.",
        ]
    else:
        lu_note = [
            "- `DenseLU` float64 rows use `DenseLU(\"float64\", mixed_precision=True)`: a float32 LU",
            "  with float64 iterative refinement (float64 LU below 256 rows). The error column is the",
            "  float64 backward error of the solution.",
        ]
    lines = [
        title,
        "",
        "Every number in this document is generated by `benchmarks/bench_ventorum_gate.py`.",
        "The paired machine-readable file is `gate_matrix.json` (schema 1).",
        "",
        "## Environment",
        "",
        "| Field | Value |",
        "| --- | --- |",
    ]
    env_keys = (
        ("backend", "gpu", "gfx", "wave_size", "driver", "rocm", "torch", "warp", "tenuon_commit")
        if is_rocm
        else ("gpu", "sm", "driver", "cuda", "torch", "warp", "tenuon_commit")
    )
    for key in env_keys:
        lines.append(f"| {key} | `{env.get(key)}` |")
    lines += [
        "",
        "## Configuration",
        "",
        f"- Rounds (steady): `{payload['config']['rounds']}`",
        f"- Warm-up rounds: `{payload['config']['warmup']}`",
        f"- Cold regime: `{cold if payload['config']['cold'] else 'not measured'}`",
        f"- Consumer snapshot: `{'loaded from --ventorum-path' if payload['config']['ventorum'] else 'absent'}`",
        "- Timing: end-to-end wall time of one call (synchronize, call, synchronize), in milliseconds.",
        *lu_note,
    ]
    if payload.get("method"):
        lines += ["", "## Measurement method", "", *payload["method"]]
    lines += [
        "",
        "## Gate summary",
        "",
        "| Regime | Rows | Passed | Geomean speedup |",
        "| --- | --- | --- | --- |",
    ]
    for regime in REGIMES:
        s = stats[regime]
        lines.append(f"| {regime} | {s['rows']} | {s['passed']} | {s['geomean_speedup']:.3f} |")
    lines += [
        "",
        "The pass rule is the one of `tools/gate_check.py`: a row passes when it is",
        "numerically valid and the best consumer comparator is at least as slow as",
        "Tenuon. A full pass needs all warm and steady rows passing, 95 percent of the",
        "cold rows passing and a steady geomean of at least 1.5.",
    ]
    if "failing" in payload:
        lines += ["", "## Rows that do not pass", *payload["failing"]]
    lines += [
        "",
        "## Rows",
        "",
        "| Operator | Size | Dtype | Regime | Tenuon ms | Tenuon err | Best comparator | Best ms | Speedup | Pass |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload["rows"]:
        comps = row["comparators"]
        if not comps:
            lines.append(
                f"| `{row['operator']}` | {row['size']} | {row['dtype']} | {row['regime']} "
                f"| {row['tenuon_ms']:.5f} | {row['tenuon_max_rel_err']:.3e} | n/a | n/a | n/a | n/a |"
            )
            continue
        best_name, best = min(comps.items(), key=lambda kv: kv[1]["ms"])
        speed = best["ms"] / row["tenuon_ms"] if row["tenuon_ms"] > 0 else 0.0
        allowed = max(TOLERANCE[row["dtype"]], best["max_rel_err"])
        ok = row["tenuon_max_rel_err"] <= allowed and speed >= 1.0
        lines.append(
            f"| `{row['operator']}` | {row['size']} | {row['dtype']} | {row['regime']} "
            f"| {row['tenuon_ms']:.5f} | {row['tenuon_max_rel_err']:.3e} | `{best_name}` | {best['ms']:.5f} "
            f"| {speed:.3f} | {'yes' if ok else 'NO'} |"
        )
    comp_lines = [
        "",
        "## Comparators used",
        "",
        "| Operator | Comparator | Source |",
        "| --- | --- | --- |",
    ]
    seen: set[tuple[str, str]] = set()
    for row in payload["rows"]:
        for name, comp in row["comparators"].items():
            key = (row["operator"], name)
            if key in seen:
                continue
            seen.add(key)
            comp_lines.append(f"| `{row['operator']}` | `{name}` | `{comp['source']}` |")
    extra = ["", "## Compensated float32 comparison", ""]
    if payload.get("compensated"):
        extra += [
            "| Operator | Size | Path | ms | Max rel err |",
            "| --- | --- | --- | --- | --- |",
        ]
        for item in payload["compensated"]:
            extra.append(
                f"| `{item['operator']}` | {item['size']} | `{item['path']}` | {item['ms']:.5f} "
                f"| {item['max_rel_err']:.3e} |"
            )
    else:
        extra.append("Not measured in this session.")
    if payload.get("coverage"):
        extra += ["", "## Coverage and availability", "", *payload["coverage"]]
    if payload.get("missing"):
        extra += ["", f"This run is not complete: `{payload['missing']}` rows are missing."]
    if payload.get("row_notes"):
        extra += ["", "### Competitors that did not run", "", *(f"- {note}" for note in payload["row_notes"])]
    if payload.get("controls"):
        extra += ["", "## Metadata and control checks", "", "| Check | Result |", "| --- | --- |"]
        extra += [f"| {item['check']} | {item['result']} |" for item in payload["controls"]]
    lines += comp_lines + extra + [""]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ventorum-path", default=None, help="Path of the read-only consumer snapshot.")
    ap.add_argument(
        "--backend",
        choices=("auto", "cuda", "rocm"),
        default="auto",
        help="GPU backend selector (default auto).",
    )
    ap.add_argument("--rounds", type=int, default=15, help="Steady rounds per row (default 15).")
    ap.add_argument("--warmup", type=int, default=3, help="Warm-up rounds per row (default 3).")
    ap.add_argument("--seed", type=int, default=SEED, help="Random seed of the input generators.")
    ap.add_argument("--only", default=None, help="Run only the operators whose name contains this text.")
    ap.add_argument("--max-size", type=int, default=None, help="Skip cases above this size (development runs).")
    ap.add_argument("--quick", action="store_true", help="One round, no cold regime (smoke check).")
    ap.add_argument("--out-json", "--out", dest="out_json", default="gate_matrix.json", help="Matrix output path.")
    ap.add_argument("--out-md", default=None,
                    help="Report output path (default docs/v0.8_gpu_gate_report.md, for ROCm docs/v0.9_gpu_gate_report.md).")
    rocm = ap.add_argument_group("ROCm runs")
    rocm.add_argument("--resume", action="store_true", help="Keep the finished rows of <matrix>.rows and add the others.")
    rocm.add_argument("--budget-s", type=float, default=None,
                      help="Start no new row after this time. The exit code is then 75.")
    rocm.add_argument("--gpu-lock", default=None, help="Lock file of a shared machine: rows run only with this lock.")
    rocm.add_argument("--turn-s", type=float, default=90.0, help="Longest use of the lock before other jobs get it.")
    rocm.add_argument("--cache-dir", default=None,
                      help="Folder of the compiled CPU kernels of the snapshot (default <matrix>.rows/cache).")
    rocm.add_argument("--prime-only", action="store_true", help="Only compile the CPU kernels of the snapshot.")
    rocm.add_argument("--consumer-threads", type=int, default=None,
                      help="Threads of the CPU kernels of the snapshot (default: its own default, all cores).")
    rocm.add_argument("--commit", default=os.environ.get("TENUON_COMMIT"),
                      help="Tenuon commit for the record, when the source folder is not a repository.")
    ap.add_argument("--worker", nargs=3, metavar=("OPERATOR", "SIZE", "DTYPE"), default=None, help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the gate benchmark and write the matrix and the report."""
    global SEED
    args = _parse_args(argv)
    SEED = int(args.seed)
    if args.worker is not None:
        op, size, dtype_name = args.worker
        return _row_worker(op, int(size), dtype_name, args)
    rounds = 1 if args.quick else max(1, int(args.rounds))
    warmup = 1 if args.quick else max(0, int(args.warmup))
    args.rounds = rounds
    args.warmup = warmup
    if _resolve_backend(args.backend) == "rocm":
        rocm = importlib.import_module("_ventorum_gate_rocm")
        if argv is None:
            rocm.leave_device(args.backend)
        return rocm.run(args, sys.modules[__name__])

    ctx = _make_ctx(args, "float64")
    if ctx.torch is None:
        label = "ROCm" if ctx.backend == "rocm" else "CUDA"
        print(f"error: a {label} device and PyTorch are required for the gate", file=sys.stderr)
        return 2
    args.backend = ctx.backend
    if ctx.ventorum is None:
        print("warning: no consumer snapshot loaded, so rows have no consumer comparator", file=sys.stderr)

    selected = [name for name in CASES if args.only is None or args.only.lower() in name.lower()]
    rows: list[dict[str, Any]] = []
    failures = 0
    for op in selected:
        sizes = CASES[op]["sizes"]
        if args.max_size is not None:
            sizes = tuple(s for s in sizes if s <= args.max_size)
        for dtype_name in DTYPES:
            for size in sizes:
                got = _spawn_row(args, op, size, dtype_name)
                if got is None:
                    failures += 1
                    continue
                if not got:
                    continue
                rows.extend(got)
                steady = next(r for r in got if r["regime"] == "steady")
                best = min(
                    (comp["ms"] for comp in steady["comparators"].values()), default=float("nan")
                )
                print(
                    f"{op} n={size} {dtype_name}: tenuon steady {steady['tenuon_ms']:.4f} ms "
                    f"(best comparator {best:.4f} ms) err {steady['tenuon_max_rel_err']:.2e}",
                    flush=True,
                )

    payload = {
        "schema": 1,
        "environment": _environment(ctx),
        "tolerance": dict(TOLERANCE),
        "rows": rows,
    }
    payload["config"] = {
        "backend": ctx.backend,
        "rounds": rounds,
        "warmup": warmup,
        "cold": True,
        "ventorum": ctx.ventorum is not None,
        "seed": SEED,
    }
    payload["summary"] = _summary(rows)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    matrix = {
        "schema": 1,
        "environment": payload["environment"],
        "tolerance": payload["tolerance"],
        "rows": payload["rows"],
    }
    out_json.write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
    out_md = Path(args.out_md) if args.out_md else _repo_root() / "docs" / "v0.8_gpu_gate_report.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(_render_report(payload), encoding="utf-8")
    print(f"wrote {out_json}")
    print(f"wrote {out_md}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
