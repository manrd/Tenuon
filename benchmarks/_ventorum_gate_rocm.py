# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""ROCm rows of bench_ventorum_gate.py: operator table, measurement and run loop.

A row server imports PyTorch, Numba and the consumer snapshot. It does not import
Tenuon and does not use the device. It forks two fresh child processes per row: one for
the CPU competitors and one for the device competitors. So the cold regime starts from a
new Tenuon import and a new HIP context, and no device context disturbs the CPU
competitors. A platform without ``os.fork`` gets new interpreters.

Each finished row is a JSON file in the folder ``<matrix>.rows``. A run with
``--resume`` skips these rows, so a run can stop and continue.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import multiprocessing
import os
import signal
import statistics
import subprocess
import sys
import textwrap
import time
import traceback
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

import _ventorum_gate_adapters as adapters
from _ventorum_gate_adapters import Comp

#: Exit code of a run that stopped at its time budget with rows left.
EXIT_PARTIAL = 75
#: Name of the measured backend.
LABEL = "tenuon_rocm"
#: Error value of an output that is not finite (JSON has no NaN).
NOT_FINITE = 1.0e300

# Measurement method. The report describes these values.
IDLE_S = 0.010  # wait after a CPU competitor: its worker threads stop to spin
BLOCK_MS = 5  # spin time of the LLVM OpenMP threads after a call (their default is 200 ms)
RAMP_S = 0.010  # duration of the untimed calls before a timed call
RAMP_CALLS = (3, 10)  # smallest and largest number of the untimed calls, one for a call above RAMP_S
LONG_S = 0.100  # a call of this duration needs no untimed call before it
SLOW_FACTOR = 2.5  # ratio of two times that no noise can change
SLOW_MS = 5.0  # a competitor with a shorter call always gets all rounds
SLOW_S = 0.5  # total time of the steady rounds of a competitor that is not a contender
SLOW_ROUNDS = 3  # smallest number of these rounds
QUIET_CORES = 0.5  # largest load of other programs on a quiet machine, in CPU cores
ROW_TIMEOUT_S = 600.0
RESERVE_LIMIT = 3 << 30  # larger PyTorch caches go back to the device between competitors
CASES_PER_BATCH = 8
CHAINS_PER_BATCH = 16
RIGHT_SIDES = 6

EVAL = (64, 160, 960, 4000, 16000)
MATRIX = (64, 160, 960, 4000, 8000)
TENSOR = (64, 160, 960, 2000, 4000)
BATCH = (64, 160, 480, 960, 2000)
PLANE = (64, 160, 512, 960, 2000)
CHAIN = (16, 32, 64, 128, 256)
SOLVE = (64, 160, 960, 2000, 4000)
SOLVE_BATCH = (64, 128, 256, 512, 960)
BOTH = ("float64", "float32")


# --------------------------------------------------------------------------
# Inputs (the generators of the gate script, plus what the ROCm rows add)
# --------------------------------------------------------------------------
def _polyline_inputs(gate: Any, n: int) -> dict[str, Any]:
    x = gate._polyline_inputs(n)
    rng = np.random.default_rng(gate.SEED + 1000 + n)
    angle = np.linspace(-0.1, 0.1, CASES_PER_BATCH)
    rays = np.stack([np.cos(angle), np.zeros_like(angle), np.sin(angle)], axis=1)
    return {
        **x,
        "sources": np.ascontiguousarray(x["vertices"][:, 0]),
        "axis": np.array([1.0, 0.0, 0.0]),
        "ray_dirs": rays,
        "axes": rays.copy(),
        "strengths": rng.uniform(-2.0, 2.0, size=(CASES_PER_BATCH, n)),
    }


def _polygon_inputs(gate: Any, n: int) -> dict[str, Any]:
    x = gate._polygon_inputs(n)
    other = x["corners"].copy()
    other[:, :, 0] += 2.2
    other[:, :, 1] *= -1.0
    rng = np.random.default_rng(gate.SEED + 1100 + n)
    return {**x, "corners_b": other, "mu": rng.normal(size=x["sigma"].shape)}


def _plane_inputs(gate: Any, n: int) -> dict[str, Any]:
    """Return the closed 2D polyline of the gate script with linear segment strengths.

    The strengths are the values of a smooth periodic function at the nodes. Two
    independent random values at the ends of each short segment are a badly
    conditioned input: then the rounding error of each implementation is above the
    tolerance, and the row does not measure the kernels.
    """
    rng = np.random.default_rng(gate.SEED + 1200 + n)
    turns = np.linspace(0.0, 2.0 * np.pi, n + 1)[:, None] * np.arange(1, 5)
    nodal = rng.normal() + np.cos(turns) @ rng.normal(size=4) + np.sin(turns) @ rng.normal(size=4)
    return {**gate._panel2d_inputs(n), "strength_1": nodal[:-1].copy(), "strength_2": nodal[1:].copy()}


def _on_segment_inputs(gate: Any, n: int) -> dict[str, Any]:
    """Return targets on the segments with a normal distance of round-off size of both signs."""
    x = _plane_inputs(gate, n)
    along = x["seg_end"] - x["seg_start"]
    normal = np.stack([along[:, 1], -along[:, 0]], axis=1)
    side = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)[:, None]
    return {**x, "targets": 0.5 * (x["seg_start"] + x["seg_end"]) + 1.0e-15 * side * normal}


def _layout_inputs(gate: Any, n: int) -> dict[str, Any]:
    rng = np.random.default_rng(gate.SEED + 1300 + n)
    return {"a": rng.standard_normal((n, n)), "b": rng.standard_normal((n, n))}


def block_topology(n: int, split: int, wall: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the elimination order (n,) and the two parents (n, 2) of each block row.

    The blocks before *split* go backward and the blocks after it go forward, with two
    parents each. The block *wall* joins the two ends, and the blocks after it are a
    simple chain.
    """
    g = np.arange(n)
    order = np.where(g <= split, split - g, g).astype(np.int64)
    parents = np.full((n, 2), -1, dtype=np.int64)
    for k in range(1, 3):
        back = np.where(g + k <= split, g + k, -1)
        ahead = np.where(g - k > split, g - k, -1)
        parents[:, k - 1] = np.where(g <= split, back, ahead)
    tail = g > wall
    parents[tail] = np.stack([g[tail] - 1, np.full(int(tail.sum()), -1)], axis=1)
    if wall < n:
        parents[wall] = (0, wall - 1)
    return order, parents


def _block_inputs(split: Callable[[int], int], wall: Callable[[int], int]) -> Callable[[Any, int], dict[str, Any]]:
    def make(gate: Any, n: int) -> dict[str, Any]:
        rng = np.random.default_rng(gate.SEED + 1400 + n)
        batch, s, w = CHAINS_PER_BATCH, split(n), wall(n)
        order, parents = block_topology(n, s, w)
        jac = np.zeros((batch, 3 * n, 3 * n))
        for g in range(n):
            rows = slice(3 * g, 3 * g + 3)
            jac[:, rows, 1::3] = 0.05 * rng.standard_normal((batch, 3, n))
            for u, scale in ((g, 1.0), *((int(p), 0.25) for p in parents[g] if p >= 0)):
                jac[:, rows, 3 * u] = scale * rng.standard_normal((batch, 3))
                jac[:, rows, 3 * u + 2] = scale * rng.standard_normal((batch, 3))
        index = np.arange(3 * n)
        jac[:, index, index] += 6.0
        return {
            "jac": jac, "rhs": rng.standard_normal((batch, 3 * n)),
            "order": np.tile(order, (batch, 1)), "parents": np.tile(parents, (batch, 1, 1)),
            "split": np.full(batch, s, dtype=np.int64), "wall": np.array([w], dtype=np.int64),
        }

    return make


def _solve_inputs(batch: int | None) -> Callable[[Any, int], dict[str, Any]]:
    def make(gate: Any, n: int) -> dict[str, Any]:
        rng = np.random.default_rng(gate.SEED + 1500 + n)
        lead = () if batch is None else (batch,)
        a = rng.standard_normal((*lead, n, n)) / math.sqrt(n) + 4.0 * np.eye(n)
        return {"a": a, "b": rng.standard_normal((*lead, n, RIGHT_SIDES))}

    return make


# --------------------------------------------------------------------------
# Tenuon calls. A binder gets the module tenuon.ops, the inputs and the row dtype and
# returns the call to time.
# --------------------------------------------------------------------------
Binder = Callable[[Any, dict[str, Any], str], Callable[[], Any]]


def _value(x: dict[str, Any], key: Any) -> Any:
    if not isinstance(key, str):
        return key
    if key == "n_cols":
        return int(np.asarray(x[key]).reshape(-1)[0])
    if key == "axis":
        return tuple(float(v) for v in x[key])
    return x[key]


def _call(function: str, args: tuple[Any, ...], arrays: dict[str, str] | None = None, *, groups: bool = False,
          out: bool = False, **fixed: Any) -> Binder:
    """Bind one operator: array arguments by input key, fixed options by value."""

    def bind(ops: Any, x: dict[str, Any], dtype: str) -> Callable[[], Any]:
        fn = getattr(ops, function)
        pos = tuple(_value(x, k) for k in args)
        kw = {name: _value(x, key) for name, key in (arrays or {}).items()} | fixed
        if groups:
            kw |= {k: x[k] for k in ("src_group", "target_group", "target_rc2")} | {"use_cross_group": True}
        if out:
            kw["out_dtype"] = dtype
        return lambda: fn(*pos, **kw)

    return bind


def _polygon_call(function: str, sets: tuple[str, ...] = ("corners",), args: tuple[Any, ...] = (), *,
                  listed: bool = False, out: bool = False, **fixed: Any) -> Binder:
    """Bind one polygon operator. The panel geometry is a part of the timed call."""

    def bind(ops: Any, x: dict[str, Any], dtype: str) -> Callable[[], Any]:
        fn, geometry = getattr(ops, function), ops.precompute_polygons_3d
        targets, corners = x["targets"], [x[k] for k in sets]
        tail = tuple(_value(x, k) for k in args)
        kw = {"far_field_ratio": adapters.FAR_RATIO, **fixed}
        if out:
            kw["out_dtype"] = dtype
        if listed:
            return lambda: fn(targets, [geometry(c) for c in corners], *tail, **kw)
        return lambda: fn(targets, *[geometry(c) for c in corners], *tail, **kw)

    return bind


def _vjp_call(chained: bool) -> Binder:
    def bind(ops: Any, x: dict[str, Any], dtype: str) -> Callable[[], Any]:
        gate = importlib.import_module("bench_ventorum_gate")
        return lambda: gate._tenuon_vjp(x, chained)

    return bind


def _lu_call(trans: bool) -> Binder:
    """Bind DenseLU as the gate does for CUDA: float64 rows use the mixed-precision mode."""

    def bind(ops: Any, x: dict[str, Any], dtype: str) -> Callable[[], Any]:
        a, b = x["a"], x["b"]
        a_work, b_work = a.clone(), b.clone()
        lu = ops.DenseLU(dtype, mixed_precision=(dtype == "float64"))

        def call() -> Any:
            a_work.copy_(a)
            b_work.copy_(b)
            lu.factorize(a_work)
            lu.solve(b_work, trans=trans)
            return b_work

        return call

    return bind


def _lu_batch_call(ops: Any, x: dict[str, Any], dtype: str) -> Callable[[], Any]:
    a, b = x["a"], x["b"]
    a_work, b_work = a.clone(), b.clone()

    def call() -> Any:
        a_work.copy_(a)
        b_work.copy_(b)
        return ops.dense_lu_batch_solve(a_work, b_work)[0]

    return call


# --------------------------------------------------------------------------
# Operator table
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Op:
    """One operator of the ROCm gate.

    ``family`` and ``options`` select the builder of the consumer competitors.
    ``wide`` keeps float64 inputs in the float32 rows (float32 output only). ``solve``
    marks the dense solves: backward error, column-major inputs, no CPU backend.
    """

    name: str
    sizes: tuple[int, ...]
    make: Callable[[Any, int], dict[str, Any]]
    bind: Binder
    family: str
    options: dict[str, Any] = field(default_factory=dict)
    dtypes: tuple[str, ...] = BOTH
    wide: bool = False
    solve: str = ""
    pick: Callable[[Any], Any] | None = None


_OL = "biot_savart_open_polyline_"
_CL = "biot_savart_closed_loop_"
_LP = "laplace_polygon_"
_L2 = "laplace_2d_segment_"
_SUM = {"ray_dir": "ray_dir", "strength": "strength", "rc2": "rc2"}
_MAT = {"ray_dir": "ray_dir", "scale": "sign", "rc2": "rc2"}
_PLAIN = {"ray_dir": "ray_dir", "rc2": "rc2"}
_COL = {"col_index": "column", "n_cols": "n_cols"}
_TV = ("targets", "vertices")
_TNV = ("targets", "normals", "vertices")
_PROJ = ("targets", "normals", "sources", "strength", "axis", "rc2")
_SEG = ("targets", "seg_a", "seg_b", "strength", "rc")
_PLANE = ("targets", "seg_start", "seg_end")
_F32 = ("float32",)
_F64 = ("float64",)


def _table() -> dict[str, Op]:
    def loops(gate: Any, n: int) -> dict[str, Any]:
        return gate._closed_loop_inputs(n)

    def segments(gate: Any, n: int) -> dict[str, Any]:
        return gate._segment_inputs(n)

    def rays(gate: Any, n: int) -> dict[str, Any]:
        return gate._ray_inputs(n)

    def lines(gate: Any, n: int) -> dict[str, Any]:
        return gate._line_singularity_inputs(n)

    def vjp(chained: bool) -> Callable[[Any, int], dict[str, Any]]:
        return lambda gate, n: gate._vjp_inputs(n, n, chained)

    line, poly, plane, layout = _polyline_inputs, _polygon_inputs, _plane_inputs, _layout_inputs
    ops = [
        Op(_OL + "eval", EVAL, line, _call(_OL + "eval", _TV, _SUM, groups=True), "polyline", {"kind": "eval"}),
        Op(_OL + "matrix", MATRIX, line, _call(_OL + "matrix", _TNV, _MAT | _COL, groups=True), "polyline",
           {"kind": "matrix", "columns": True}),
        Op(_OL + "matrix_plain", MATRIX, line, _call(_OL + "matrix", _TNV, _PLAIN), "polyline",
           {"kind": "matrix", "plain": True}),
        Op(_OL + "tensor", TENSOR, line, _call(_OL + "tensor", _TV, _MAT, groups=True), "polyline", {"kind": "tensor"}),
        Op(_OL + "tensor_columns", TENSOR, line, _call(_OL + "tensor", _TV, _MAT | _COL, groups=True), "polyline",
           {"kind": "tensor", "columns": True}),
        Op("biot_savart_2d_proj", EVAL, line, _call("biot_savart_2d_proj", _PROJ, groups=True), "projected"),
        # float64 geometry with float32 output, and float64 accumulation of float32 inputs.
        Op(_OL + "eval_mixed", EVAL, line, _call(_OL + "eval", _TV, _SUM, groups=True, out=True), "polyline",
           {"kind": "eval"}, _F32, wide=True),
        Op(_OL + "matrix_mixed", MATRIX, line, _call(_OL + "matrix", _TNV, _MAT | _COL, groups=True, out=True),
           "polyline", {"kind": "matrix", "columns": True}, _F32, wide=True),
        Op(_OL + "tensor_mixed", TENSOR, line, _call(_OL + "tensor", _TV, _MAT, groups=True, out=True), "polyline",
           {"kind": "tensor"}, _F32, wide=True),
        Op("biot_savart_2d_proj_mixed", EVAL, line, _call("biot_savart_2d_proj", _PROJ, groups=True, out=True),
           "projected", {}, _F32, wide=True),
        Op(_OL + "eval_acc64", EVAL, line, _call(_OL + "eval", _TV, _SUM, groups=True, accumulate="float64"),
           "polyline", {"kind": "eval"}, _F32),
        Op("biot_savart_2d_proj_acc64", EVAL, line,
           _call("biot_savart_2d_proj", _PROJ, groups=True, accumulate="float64"), "projected", {}, _F32),
        Op(_OL + "eval_batch", BATCH, line, _call(_OL + "eval_batch", (*_TV, "ray_dirs", "strengths"), {"rc2": "rc2"}),
           "polyline", {"kind": "eval", "batch": True}),
        Op(_OL + "matrix_batch", BATCH, line, _call(_OL + "matrix_batch", (*_TNV, "ray_dirs"), {"rc2": "rc2"}),
           "polyline", {"kind": "matrix", "batch": True}),
        Op(_OL + "tensor_batch", BATCH, line, _call(_OL + "tensor_batch", (*_TV, "ray_dirs"), {"rc2": "rc2"}),
           "polyline", {"kind": "tensor", "batch": True}),
        Op("biot_savart_2d_proj_batch", BATCH, line,
           _call("biot_savart_2d_proj_batch", ("targets", "normals", "sources", "strengths", "axes"), {"rc2": "rc2"}),
           "projected", {"batch": True}),
        Op(_CL + "eval", EVAL, loops, _call(_CL + "eval", ("targets", "corners"), {"weight": "weight", "rc2": "rc2"}),
           "closed_loop", {"kind": "eval"}),
        Op(_CL + "normal_eval", EVAL, loops,
           _call(_CL + "normal_eval", ("targets", "normals", "corners"), {"weight": "weight", "rc2": "rc2"}),
           "closed_loop", {"kind": "normal_eval"}),
        Op(_CL + "matrix", MATRIX, loops, _call(_CL + "matrix", ("targets", "normals", "corners"), {"rc2": "rc2"}),
           "closed_loop", {"kind": "matrix"}),
        Op(_CL + "tensor", TENSOR, loops, _call(_CL + "tensor", ("targets", "corners"), {"rc2": "rc2"}),
           "closed_loop", {"kind": "tensor"}),
        Op("biot_savart_segment_eval", EVAL, segments, _call("biot_savart_segment_eval", _SEG), "filament",
           {"shape": "segment", "kind": "eval"}),
        Op("biot_savart_segment_eval_cutoff", EVAL, segments,
           _call("biot_savart_segment_eval", _SEG, regularization="cutoff"), "cutoff_segment"),
        Op("biot_savart_segment_matrix", MATRIX, segments,
           _call("biot_savart_segment_matrix", ("targets", "normals", "seg_a", "seg_b", "rc")), "filament",
           {"shape": "segment", "kind": "matrix"}),
        Op("biot_savart_ray_eval", EVAL, rays,
           _call("biot_savart_ray_eval", ("targets", "origin", "direction", "strength", "rc")), "filament",
           {"shape": "ray", "kind": "eval"}),
        Op("biot_savart_ray_matrix", MATRIX, rays,
           _call("biot_savart_ray_matrix", ("targets", "normals", "origin", "direction", "rc")), "filament",
           {"shape": "ray", "kind": "matrix"}),
        Op(_OL + "vjp", TENSOR, vjp(False), _vjp_call(False), "polyline_vjp", {"chained": False}),
        Op(_OL + "vjp_chained", TENSOR, vjp(True), _vjp_call(True), "polyline_vjp", {"chained": True}),
        Op("biot_savart_2d_proj_vjp", TENSOR, vjp(False),
           _call("biot_savart_2d_proj_vjp", ("targets", "target_vec", "p2d_src", "p2d_str", "axis", "adj_2d"),
                 {"rc2": "src_rc2"}, groups=True), "projected_vjp"),
        Op(_LP + "matrices", TENSOR, poly, _polygon_call(_LP + "matrices", out=True), "polygons",
           {"kind": "matrices"}, wide=True),
        Op(_LP + "matrices_double_only", TENSOR, poly,
           _polygon_call(_LP + "matrices", out=True, want_single=False), "polygons", {"kind": "double"}, wide=True,
           pick=lambda out: out[0]),
        Op(_LP + "matrices_single_only", TENSOR, poly,
           _polygon_call(_LP + "matrices", out=True, want_double=False), "polygons", {"kind": "single"}, wide=True,
           pick=lambda out: out[1]),
        Op(_LP + "eval", TENSOR, poly, _polygon_call(_LP + "eval", args=("sigma", "mu")), "polygons",
           {"kind": "eval"}, _F64),
        Op(_LP + "single_matvec", MATRIX, poly, _polygon_call(_LP + "single_matvec", args=("sigma6",)), "polygons",
           {"kind": "single_matvec"}, _F64),
        Op(_LP + "double_matvec", MATRIX, poly, _polygon_call(_LP + "double_matvec", args=("sigma6",)), "polygons",
           {"kind": "double_matvec"}, _F64),
        Op(_LP + "pair_matvec", MATRIX, poly,
           _polygon_call(_LP + "pair_matvec", ("corners", "corners_b"), (-1.0, "sigma6")), "polygons",
           {"kind": "pair_matvec"}, _F64),
        Op(_LP + "pair_system", TENSOR, poly,
           _polygon_call(_LP + "pair_system", ("corners", "corners_b"), (-1.0, "sigma6"), out=True), "polygons",
           {"kind": "pair_system"}, wide=True),
        Op(_LP + "double_sets", TENSOR, poly,
           _polygon_call(_LP + "double_sets", ("corners", "corners_b"), listed=True, out=True), "polygons",
           {"kind": "sets"}, wide=True),
        Op(_LP + "velocity_single", TENSOR, poly, _polygon_call(_LP + "velocity_single", out=True), "polygons",
           {"kind": "velocity_single"}, wide=True),
        Op(_LP + "velocity_double", TENSOR, poly, _polygon_call(_LP + "velocity_double", out=True), "polygons",
           {"kind": "velocity_double"}, wide=True),
        Op("matrix_copy_layout", MATRIX, layout, _call("matrix_copy_layout", ("a",)), "layout", {"kind": "copy"}),
        Op("matrix_add_layout", MATRIX, layout, _call("matrix_add_layout", ("a", "b")), "layout", {"kind": "add"}),
        Op("laplace_line_singularity_eval", EVAL, lines,
           _call("laplace_line_singularity_eval", ("targets", "sources", "monopole", "dipole")), "line_sum"),
        Op(_L2 + "stream_linear", PLANE, plane, _call(_L2 + "stream_linear", _PLANE), "segments_2d",
           {"kind": "stream_linear"}),
        Op(_L2 + "stream_const", PLANE, plane, _call(_L2 + "stream_const", _PLANE), "segments_2d",
           {"kind": "stream_const"}),
        Op(_L2 + "velocity_linear", PLANE, plane, _call(_L2 + "velocity_linear", _PLANE), "segments_2d",
           {"kind": "velocity_linear"}),
        Op(_L2 + "velocity_linear_clean", PLANE, _on_segment_inputs,
           _call(_L2 + "velocity_linear", _PLANE, clean_eta_tol=1.0e-12), "segments_2d",
           {"kind": "velocity_linear", "clean": True}, _F64),
        Op(_L2 + "velocity_const", PLANE, plane, _call(_L2 + "velocity_const", _PLANE), "segments_2d",
           {"kind": "velocity_const"}),
        Op(_L2 + "velocity_eval", PLANE, plane,
           _call(_L2 + "velocity_eval", (*_PLANE, "strength_1", "strength_2")), "segments_2d",
           {"kind": "velocity_eval"}),
        Op("block3_schur_reduce_chain", CHAIN, _block_inputs(lambda n: 0, lambda n: 2),
           _call("block3_schur_reduce", ("jac", "rhs", "order", "parents")), "block_chain", pick=lambda out: out[:2]),
        Op("block3_schur_reduce_graph", CHAIN, _block_inputs(lambda n: n // 3, lambda n: 2 * n // 3),
           _call("block3_schur_reduce", ("jac", "rhs", "order", "parents")), "block_chain", pick=lambda out: out[:2]),
        Op("DenseLU", SOLVE, _solve_inputs(None), _lu_call(False), "dense_lu", solve="A"),
        Op("DenseLU_trans", SOLVE, _solve_inputs(None), _lu_call(True), "dense_lu", {"trans": True}, solve="T"),
        Op("dense_lu_batch_solve", SOLVE_BATCH, _solve_inputs(CASES_PER_BATCH), _lu_batch_call, "dense_lu",
           {"batch": True}, solve="A"),
    ]
    return {op.name: op for op in ops}


OPS = _table()
#: Inputs that stay on the host for the device calls.
HOST_KEYS = ("axis", "n_cols", "split", "wall")


def select(names: list[str], only: str | None) -> list[str]:
    """Return the names that contain one of the comma-separated texts of *only* (``=name`` is exact)."""
    if not only:
        return list(names)
    texts = [t.strip().lower() for t in only.split(",") if t.strip()]
    return [n for n in names if any(n.lower() == t[1:] if t.startswith("=") else t in n.lower() for t in texts)]


def plan(only: str | None = None, max_size: int | None = None, dtypes: tuple[str, ...] = BOTH) -> list[tuple[str, int, str]]:
    """Return the rows (operator, size, dtype) of one run."""
    return [
        (name, size, dtype)
        for name in select(list(OPS), only)
        for dtype in OPS[name].dtypes if dtype in dtypes
        for size in OPS[name].sizes if max_size is None or size <= max_size
    ]


# --------------------------------------------------------------------------
# Accuracy
# --------------------------------------------------------------------------
def _parts(value: Any) -> tuple[Any, ...]:
    return tuple(value) if isinstance(value, (tuple, list)) else (value,)


def max_rel_err(torch: Any, out: Any, ref: Any, device: str = "cuda", block: int = 1 << 25) -> float:
    """Return the global relative error of the gate, evaluated in blocks on the device.

    The value is the largest absolute difference divided by the largest absolute
    reference value, with a floor of 1 (the rule of bench_gpu_suite.py), and the
    largest value over the outputs.
    """
    got, want = _parts(out), _parts(ref)
    if len(got) < len(want):
        raise ValueError(f"{len(got)} outputs, but the reference has {len(want)}")
    worst = 0.0
    for a, r in zip(got, want, strict=False):
        a = a if isinstance(a, torch.Tensor) else torch.from_numpy(np.array(a, copy=None))
        r = r if isinstance(r, torch.Tensor) else torch.from_numpy(np.array(r, copy=None))
        if tuple(a.shape) != tuple(r.shape):
            raise ValueError(f"output shape {tuple(a.shape)}, but the reference has {tuple(r.shape)}")
        if r.numel() == 0:
            continue
        rows = max(1, block // max(1, r[0].numel()))
        diff = scale = 0.0
        for i in range(0, r.shape[0], rows):
            x = a[i:i + rows].to(device, torch.float64)
            y = r[i:i + rows].to(device, torch.float64)
            d, s = float((x - y).abs().max()), float(y.abs().max())
            if not (math.isfinite(d) and math.isfinite(s)):
                return NOT_FINITE
            diff, scale = max(diff, d), max(scale, s)
        worst = max(worst, diff / max(scale, 1.0))
    return worst


def backward_error(torch: Any, a: Any, b: Any, x: Any) -> float:
    """Return the largest normwise backward error of the solutions of ``a x = b`` in float64."""
    x64 = x.to(torch.float64)
    res = torch.linalg.matrix_norm(a @ x64 - b)
    size = torch.linalg.matrix_norm(a) * torch.linalg.matrix_norm(x64) + torch.linalg.matrix_norm(b)
    err = float((res / size.clamp(min=1.0)).max())
    return err if math.isfinite(err) else NOT_FINITE


# --------------------------------------------------------------------------
# Measurement of one row
# --------------------------------------------------------------------------
class Clock:
    """Wall time of single calls, with the state that a fair time needs before each call."""

    def __init__(self, sync: Callable[[], Any], idle_s: float = IDLE_S) -> None:
        self.sync = sync
        self.idle_s = idle_s

    def time(self, comp: Comp) -> tuple[float, Any]:
        """Return the wall time of one call in milliseconds and its output."""
        if comp.cpu:
            t0 = time.perf_counter()
            out = comp.fn()
            return (time.perf_counter() - t0) * 1.0e3, out
        self.sync()
        t0 = time.perf_counter()
        out = comp.fn()
        self.sync()
        return (time.perf_counter() - t0) * 1.0e3, out

    def rest(self, comp: Comp) -> None:
        """Wait after a CPU competitor until its worker threads stop to spin."""
        if comp.cpu:
            time.sleep(self.idle_s)

    def steady(self, comp: Comp, expected_ms: float) -> float:
        """Return the time of one call that directly follows untimed calls of the same competitor."""
        if expected_ms < LONG_S * 1.0e3:
            least, most = RAMP_CALLS if expected_ms < RAMP_S * 1.0e3 else (1, 1)
            stop = time.perf_counter() + RAMP_S
            for count in range(1, most + 1):
                self.time(comp)
                if count >= least and time.perf_counter() >= stop:
                    break
        ms = self.time(comp)[0]
        self.rest(comp)
        return ms


class Side:
    """The competitors of one row that share a process: the CPU side or the device side.

    The ROCm runtime can keep threads that wait in a busy loop. They take CPU cores from
    the CPU competitors, so the process of the CPU side has no device context.
    """

    def __init__(self, cfg: dict[str, Any], snapshot: adapters.Snapshot | None, cpu: bool, name: str, size: int,
                 dtype: str) -> None:
        if cpu:
            os.environ["TENUON_GPU_PRELOAD"] = "0"
        import tenuon
        import torch

        gate = importlib.import_module("bench_ventorum_gate")
        ops, gate.SEED = tenuon.ops, int(cfg["seed"])
        op = OPS[name]
        self.torch, self.cpu, self.solve = torch, cpu, op.solve
        self.notes: list[str] = []
        self.warm: dict[str, float] = {}
        row, exact = _row_inputs(op, gate, size, dtype)
        pick = op.pick or (lambda out: out)
        self.reference = lambda: pick(op.bind(ops, exact, "float64")())
        self.exact_run = dtype == "float64"
        self.ref: Any = None
        self.comps: list[Comp] = []
        own: list[Comp] = []
        if cpu:
            if snapshot is not None and cfg.get("consumer_threads"):
                adapters.set_threads(int(cfg["consumer_threads"]))
            self.comps.append(Comp("tenuon_cpu", "Tenuon CPU backend", op.bind(ops, row, dtype), cpu=True, post=pick))
        else:
            if "rocm" not in tenuon.available_backends():
                raise RuntimeError("the Tenuon package has no usable ROCm backend")
            suite = importlib.import_module("bench_gpu_suite")
            x = _upload(torch, op, row)
            self.comps += _clean_torch(op, suite, torch, x, dtype)
            own = [Comp(LABEL, "Tenuon ROCm backend", op.bind(ops, x, dtype), post=pick)]
            if op.solve:
                a64, b64 = (torch.from_numpy(exact[k]).to("cuda") for k in ("a", "b"))
                self.system = (a64.mT if op.solve == "T" else a64, b64)
        if snapshot is not None:
            pack = adapters.Row(snapshot.mods, None if cpu else torch, exact, dtype, size)
            try:
                self.comps += [c for c in adapters.BUILDERS[op.family](pack, **op.options) if c.cpu == cpu]
            except Exception as exc:  # noqa: BLE001 - the row keeps its other competitors
                self.notes.append(f"consumer competitors not built: {_short(exc)}")
        self.comps += own
        self.clock = Clock(torch.cuda.synchronize)

    def _error(self, comp: Comp, out: Any) -> float:
        value = comp.post(out) if comp.post is not None else out
        if self.solve:
            return backward_error(self.torch, *self.system, value)
        if self.ref is None:
            # The reference is the Tenuon CPU result in float64.
            self.ref = value if comp.name == "tenuon_cpu" and self.exact_run else self.reference()
            time.sleep(IDLE_S)
        return max_rel_err(self.torch, value, self.ref, "cpu" if self.cpu else "cuda")

    def first_calls(self) -> dict[str, Any]:
        """Return the cold time, the warm time and the error of each competitor."""
        done: dict[str, Any] = {}
        for comp in list(self.comps):
            try:
                cold, out = self.clock.time(comp)
                out = None
                warm, out = self.clock.time(comp)
                done[comp.name] = {"cold": cold, "warm": warm, "max_rel_err": self._error(comp, out), "source": comp.source}
                self.warm[comp.name] = warm
            except Exception as exc:  # noqa: BLE001 - a competitor may not fit this device
                if comp.name == LABEL:
                    raise
                self.notes.append(f"{comp.name} dropped: {_short(exc)}")
                self.comps.remove(comp)
            out = None
            self.clock.rest(comp)
            if not self.cpu and self.torch.cuda.memory_reserved() > RESERVE_LIMIT:
                self.torch.cuda.empty_cache()
        return {"competitors": done, "notes": self.notes}

    def steady(self, names: list[str]) -> list[float]:
        """Return one steady time of each named competitor, in the given order."""
        comps = {c.name: c for c in self.comps}
        return [self.clock.steady(comps[n], self.warm[n]) for n in names]


def round_plan(warm_ms: dict[str, float], main: str, rounds: int) -> dict[str, int]:
    """Return the number of steady rounds of each competitor.

    Tenuon (*main*) and all contenders get all rounds. A competitor with a long call is
    not a contender when it is much slower than the best competitor, or when the best
    competitor is much slower than Tenuon. It gets the rounds that fit in ``SLOW_S``.
    """
    best = min((ms for name, ms in warm_ms.items() if name != main), default=0.0)
    limit = max(SLOW_MS, SLOW_FACTOR * best if best <= SLOW_FACTOR * warm_ms[main] else 0.0)
    return {
        name: rounds if name == main or ms <= limit else min(rounds, max(SLOW_ROUNDS, int(SLOW_S * 1.0e3 / ms)))
        for name, ms in warm_ms.items()
    }


def steady_rounds(sides: list[Any], counts: dict[str, int], warmup: int, rounds: int) -> dict[str, list[float]]:
    """Alternate the competitors round by round and return the samples of each one.

    Each side has the attribute ``names`` and the method ``steady(names)``. The order of
    the competitors changes from round to round. A competitor with fewer rounds has no
    warm-up round, and its rounds have equal distances.
    """
    samples: dict[str, list[float]] = {name: [] for name in counts}

    def due(name: str, r: int) -> bool:
        n = counts[name]
        return n >= rounds or (r >= 0 and r % (rounds // n) == 0 and len(samples[name]) < n)

    for r in range(-warmup, rounds):
        step = 1 if r % 2 == 0 else -1
        for side in sides[::step]:
            names = [n for n in side.names[::step] if due(n, r)]
            times = side.steady(names) if names else []
            if r >= 0:
                for name, ms in zip(names, times, strict=True):
                    samples[name].append(ms)
    return samples


def spread(values: list[float]) -> float:
    """Return the range of the middle half of the samples (of all, if there are few) relative to the median."""
    if len(values) < 4:
        low, high = min(values), max(values)
    else:
        low, _, high = statistics.quantiles(values, n=4)
    return (high - low) / statistics.median(values)


def _row_inputs(op: Op, gate: Any, size: int, dtype: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the host inputs in the row dtype and the same values in float64."""
    kind = np.float32 if dtype == "float32" and not op.wide else np.float64
    row, exact = {}, {}
    for key, value in op.make(gate, size).items():
        if isinstance(value, np.ndarray) and value.dtype.kind == "f":
            row[key] = np.ascontiguousarray(value, dtype=kind)
            exact[key] = np.ascontiguousarray(row[key], dtype=np.float64)
        else:
            row[key] = exact[key] = value
    return row, exact


def _upload(torch: Any, op: Op, row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in row.items():
        if not isinstance(value, np.ndarray) or key in HOST_KEYS:
            out[key] = value
        elif op.solve:
            out[key] = torch.from_numpy(np.ascontiguousarray(np.swapaxes(value, -1, -2))).to("cuda").mT
        else:
            value = value if value.dtype.kind == "f" else value.astype(np.int64)
            out[key] = torch.from_numpy(np.ascontiguousarray(value)).to("cuda")
    return out


def _clean_torch(op: Op, suite: Any, torch: Any, x: dict[str, Any], dtype: str) -> list[Comp]:
    """Return the clean-room PyTorch competitor of a row, where one exists."""

    def add(source: str, fn: Callable[[], Any]) -> list[Comp]:
        return [Comp("clean_torch", source, fn)]

    if op.name == _OL + "matrix_plain":
        args = (x["targets"], x["normals"], x["vertices"], x["ray_dir"], x["rc2"])
        return add("benchmarks/bench_gpu_suite.py:_torch_open_polyline_matrix",
                   lambda: suite._torch_open_polyline_matrix(torch, *args))
    if op.name == "laplace_line_singularity_eval":
        args = (x["targets"], x["sources"], x["monopole"], x["dipole"])
        return add("benchmarks/bench_gpu_suite.py:_torch_line_singularity_eval",
                   lambda: suite._torch_line_singularity_eval(torch, *args))
    if op.family == "layout":
        a, b = x["a"], x["b"]

        def layout() -> Any:
            out = torch.empty((a.shape[1], a.shape[0]), dtype=a.dtype, device=a.device)
            if op.name == "matrix_copy_layout":
                out.copy_(a.T)
            else:
                torch.add(a.T, b.T, out=out)
            return out.T

        return add("PyTorch: transposed copy" if op.name == "matrix_copy_layout" else "PyTorch: transposed addition", layout)
    if op.solve:
        a, b = (x["a"].mT if op.solve == "T" else x["a"]), x["b"]
        if dtype == "float64" and not op.options.get("batch"):

            def refined() -> Any:
                lu, piv = torch.linalg.lu_factor(a.to(torch.float32))
                sol = torch.linalg.lu_solve(lu, piv, b.to(torch.float32)).to(torch.float64)
                for _ in range(2):
                    sol = sol + torch.linalg.lu_solve(lu, piv, (b - a @ sol).to(torch.float32)).to(torch.float64)
                return sol

            return add("PyTorch: float32 torch.linalg LU and two float64 refinements", refined)
        return add("PyTorch: torch.linalg.lu_factor and lu_solve",
                   lambda: torch.linalg.lu_solve(*torch.linalg.lu_factor(a), b))
    return []


def _short(exc: BaseException) -> str:
    text = " ".join(str(exc).split())
    return f"{type(exc).__name__}: {text}"[:200]


def measure_row(cfg: dict[str, Any], name: str, size: int, dtype: str) -> dict[str, Any]:
    """Measure the three regimes of one row in two fresh processes.

    The CPU side makes its first calls before the device side starts. In the steady rounds
    each process is paused while the other one runs.
    """
    started = time.perf_counter()
    sides: list[Child] = []
    try:
        for kind in ("device",) if OPS[name].solve else ("cpu", "device"):
            sides.append(Child(cfg, [kind, name, size, dtype]))
            sides[-1].first = sides[-1].answer()
        for side in sides:
            side.pauses = [other for other in sides if other is not side]
        first = {key: entry for side in sides for key, entry in side.first["competitors"].items()}
        rounds = int(cfg["rounds"])
        counts = round_plan({key: entry["warm"] for key, entry in first.items()}, LABEL, rounds)
        samples = steady_rounds(sides, counts, int(cfg["warmup"]), rounds)
    finally:
        for side in sides:
            side.close()
    for key, values in samples.items():
        first[key] |= {"steady": statistics.median(values), "rounds": len(values), "spread": spread(values)}
    return {
        "operator": name, "size": size, "dtype": dtype, "tenuon": first.pop(LABEL), "comparators": first,
        "notes": [note for side in sides for note in side.first["notes"]], "seconds": time.perf_counter() - started,
    }


def _prime(cfg: dict[str, Any], snapshot: adapters.Snapshot, name: str) -> dict[str, Any]:
    """Compile the Numba kernels of one operator into the cache (no timing, no device)."""
    os.environ["TENUON_GPU_PRELOAD"] = "0"
    gate = importlib.import_module("bench_ventorum_gate")
    gate.SEED = int(cfg["seed"])
    op = OPS[name]
    size = min(op.sizes)
    _row, exact = _row_inputs(op, gate, size, "float64")
    done = []
    for comp in adapters.BUILDERS[op.family](adapters.Row(snapshot.mods, None, exact, "float64", size), **op.options):
        comp.fn()
        done.append(comp.name)
    return {"operator": name, "compiled": done}


# --------------------------------------------------------------------------
# Environment and control checks
# --------------------------------------------------------------------------
def _environment(cfg: dict[str, Any], snapshot: adapters.Snapshot | None) -> dict[str, Any]:
    """Return the environment record and the checks of the controls (in a child process)."""
    import tenuon
    import torch

    gate = importlib.import_module("bench_ventorum_gate")
    ctx = gate.Ctx(dtype_name="float64", torch=torch, warp=None, stream=None, ventorum=None, args=None, backend="rocm")
    env = gate._environment(ctx)
    if cfg.get("commit"):
        env["tenuon_commit"] = str(cfg["commit"])
    elif env["tenuon_commit"] == "unknown":
        env["tenuon_commit"] = str(tenuon.build_info().get("git_commit") or "unknown")
    env["tenuon_version"] = str(tenuon.__version__)
    record: dict[str, Any] = {"environment": env, "idle": _idle_state(torch), "controls": _controls(tenuon, torch)}
    record["availability"] = dict(snapshot.notes) if snapshot is not None else {}
    record["cpu_threads"] = {"tenuon_cpu": int(tenuon.get_num_threads())}
    if snapshot is not None:
        if cfg.get("consumer_threads"):
            adapters.set_threads(int(cfg["consumer_threads"]))
        record["cpu_threads"]["consumer"] = adapters.threads()
    return record


def _idle_state(torch: Any) -> dict[str, float]:
    """Measure the two reasons for the timing method.

    Returns
    -------
    dict of str to float
        ``cores``: the CPU cores that this process uses while it only waits. ``busy_ms``
        and ``pause_ms``: the time of a small kernel call directly after other calls and
        after a pause.
    """
    x = torch.ones(64, device="cuda")

    def call() -> float:
        t0 = time.perf_counter()
        x.add_(1.0)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1.0e3

    def after(pause_s: float) -> float:
        for _ in range(2 * RAMP_CALLS[1]):
            call()
        if pause_s:
            time.sleep(pause_s)
        return call()

    busy, pause = (statistics.median(after(p) for _ in range(15)) for p in (0.0, IDLE_S))
    cpu, wall = time.process_time(), time.perf_counter()
    time.sleep(0.3)
    cores = (time.process_time() - cpu) / (time.perf_counter() - wall)
    return {"cores": cores, "busy_ms": busy, "pause_ms": pause}


def _controls(tenuon: Any, torch: Any) -> list[dict[str, str]]:
    """Check the metadata, the thread controls and the entry points with an output argument."""
    ops, rng, checks = tenuon.ops, np.random.default_rng(7), []

    def check(name: str, fn: Callable[[], bool]) -> None:
        try:
            result = "ok" if fn() else "FAILED"
        except Exception as exc:  # noqa: BLE001 - the report shows the reason
            result = f"FAILED ({_short(exc)})"
        checks.append({"check": name, "result": result})

    def dev(a: np.ndarray) -> Any:
        return torch.from_numpy(np.ascontiguousarray(a)).to("cuda")

    def same(a: Any, b: Any) -> bool:
        return all(bool(torch.equal(p, q)) for p, q in zip(_parts(a), _parts(b), strict=True))

    n = 200
    t, s, nrm = rng.normal(size=(n, 3)), rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    g, rc2, axis = rng.normal(size=n), np.full(n, 0.01), (1.0, 0.0, 0.0)
    host = ops.biot_savart_2d_proj(t, nrm, s, g, axis, rc2)
    check("build_info() names the ROCm build", lambda: bool(tenuon.build_info()) and bool(tenuon.rocm_compiled()))
    check("capabilities() lists the ROCm backend", lambda: "rocm" in str(tenuon.capabilities()).lower())

    def limited() -> bool:
        with tenuon.num_threads(2):
            return bool(np.array_equal(ops.biot_savart_2d_proj(t, nrm, s, g, axis, rc2), host))

    def forced() -> bool:
        with tenuon.force_parallel():
            return bool(np.array_equal(ops.biot_savart_2d_proj(t, nrm, s, g, axis, rc2), host))

    check("num_threads(2) gives the same CPU result", limited)
    check("force_parallel() gives the same CPU result", forced)
    dt, ds, dn, dg, dr = dev(t), dev(s), dev(nrm), dev(g), dev(rc2)

    def projected() -> bool:
        out = torch.empty(n, dtype=torch.float64, device="cuda")
        ops.biot_savart_2d_proj_into(dt, dn, ds, dg, axis, dr, out=out)
        return same(out, ops.biot_savart_2d_proj(dt, dn, ds, dg, axis, dr))

    def lines() -> bool:
        out = torch.empty((n, 3), dtype=torch.float64, device="cuda")
        ops.laplace_line_singularity_eval_into(dt, ds, dg, dn, out)
        return same(out, ops.laplace_line_singularity_eval(dt, ds, dg, dn))

    def plane() -> bool:
        a, b, c = dev(t[:, :2] + 9.0), dev(s[:, :2]), dev(s[:, :2] + 0.1)
        out = torch.empty((n, 2), dtype=torch.float64, device="cuda")
        ops.laplace_2d_segment_velocity_eval_into(a, b, c, dg, dr, out=out)
        return same(out, ops.laplace_2d_segment_velocity_eval(a, b, c, dg, dr))

    def chain() -> bool:
        gate = importlib.import_module("bench_ventorum_gate")
        x = {k: dev(v) for k, v in OPS["block3_schur_reduce_graph"].make(gate, 16).items()}
        graph = (x["jac"], 2.0 * x["rhs"], x["order"], x["parents"])
        saved = ops.block3_schur_reduce(x["jac"], x["rhs"], x["order"], x["parents"])[1:]
        out = torch.empty_like(saved[0])
        ops.block3_schur_rhs_reduce_into(*graph, *saved, out)
        return same(out, ops.block3_schur_rhs_reduce(*graph, *saved))

    check("biot_savart_2d_proj_into equals the allocating call", projected)
    check("laplace_line_singularity_eval_into equals the allocating call", lines)
    check("laplace_2d_segment_velocity_eval_into equals the allocating call", plane)
    check("block3_schur_rhs_reduce_into equals the allocating call", chain)

    def singular_raises() -> bool:
        lu = ops.DenseLU("float64")
        try:
            lu.factorize(torch.zeros((32, 32), dtype=torch.float64, device="cuda").mT)
        except RuntimeError:
            return True
        return False

    def singular_deferred() -> bool:
        lu = ops.DenseLU("float64")
        lu.factorize(torch.zeros((32, 32), dtype=torch.float64, device="cuda").mT, check_singular=False, sync_info=False)
        info = lu.sync_info()
        return info > 0 and lu.last_info == info and bool(lu.is_singular)

    check("DenseLU.factorize raises for a singular matrix", singular_raises)
    check("DenseLU reports a singular matrix after a deferred check", singular_deferred)
    return checks


# --------------------------------------------------------------------------
# Row server
# --------------------------------------------------------------------------
def row_file(folder: Path, name: str, size: int, dtype: str) -> Path:
    """Return the result file of one row."""
    return folder / f"{name}__{size}__{dtype}.json"


def _write(path: Path, data: Any) -> None:
    text = json.dumps(data, indent=1, allow_nan=False) + "\n"
    part = path.with_suffix(".part")
    part.write_text(text, encoding="utf-8")
    part.replace(path)


_FORK = hasattr(os, "fork")
_CONTEXT = multiprocessing.get_context("fork" if _FORK else "spawn")
#: The consumer kernels of the server. A forked child gets them without a new import.
_SNAPSHOT: list[adapters.Snapshot] = []


def _consumer(cfg: dict[str, Any]) -> adapters.Snapshot | None:
    if not cfg.get("ventorum"):
        return None
    if not _SNAPSHOT:
        _SNAPSHOT.append(adapters.load(cfg["ventorum"], cfg.get("cython_dir")))
    return _SNAPSHOT[0]


def _end_with_parent() -> None:
    """Ask Linux to end this process with its parent. This includes a paused process."""
    if sys.platform == "linux":
        import ctypes

        ctypes.CDLL(None).prctl(1, int(signal.SIGKILL))  # 1 is PR_SET_PDEATHSIG


def _child(cfg: dict[str, Any], task: list[Any], conn: Any) -> None:
    """Run one task of the server in a child process and send its results."""
    code = 1
    try:
        _end_with_parent()
        sink = os.open(Path(cfg["folder"]) / "log.txt", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(sink, 1)
        os.dup2(sink, 2)
        kind, *rest = task
        snapshot = _consumer(cfg)
        if kind == "prime":
            conn.send(_prime(cfg, snapshot, *rest))
        elif kind == "environment":
            conn.send(_environment(cfg, snapshot))
        else:
            side = Side(cfg, snapshot, kind == "cpu", *rest)
            conn.send(side.first_calls())
            while (names := conn.recv()) is not None:
                conn.send(side.steady(names))
        code = 0
    except BaseException:  # noqa: BLE001 - the log keeps the reason, and the child must end here
        print("task", task, flush=True)
        traceback.print_exc()
        sys.stderr.flush()
    finally:
        conn.close()
        # The exit handlers belong to the server process.
        os._exit(code)


class Child:
    """One child process of the server: a side of a row, or a single task."""

    def __init__(self, cfg: dict[str, Any], task: list[Any]) -> None:
        self.pauses: list[Child] = []
        self.first: dict[str, Any] = {}
        self.conn, far = _CONTEXT.Pipe()
        self.process = _CONTEXT.Process(target=_child, args=(cfg, task, far), daemon=True)
        self.process.start()
        far.close()

    @property
    def names(self) -> list[str]:
        """Return the names of the competitors that gave a result."""
        return list(self.first["competitors"])

    def answer(self) -> Any:
        """Return the next result of the process."""
        if not self.conn.poll(ROW_TIMEOUT_S):
            raise RuntimeError("a child process gave no answer in time")
        try:
            return self.conn.recv()
        except EOFError:
            raise RuntimeError("a child process failed") from None

    def steady(self, names: list[str]) -> list[float]:
        """Return one steady time of each named competitor, while the other side is paused."""
        for other in self.pauses:
            other.pause()
        try:
            self.conn.send(names)
            return self.answer()
        finally:
            for other in self.pauses:
                other.resume()

    def pause(self) -> None:
        """Stop all threads of the process, where the platform can do this."""
        if hasattr(signal, "SIGSTOP"):
            os.kill(self.process.pid, signal.SIGSTOP)
            os.waitid(os.P_PID, self.process.pid, os.WSTOPPED | os.WEXITED | os.WNOWAIT)

    def resume(self) -> None:
        """Continue a paused process."""
        if hasattr(signal, "SIGCONT"):
            os.kill(self.process.pid, signal.SIGCONT)

    def close(self) -> None:
        """End the process."""
        try:
            self.conn.send(None)
        except OSError:
            pass
        self.conn.close()
        self.process.join(10.0)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()


def _single(cfg: dict[str, Any], tasks: list[list[Any]]) -> list[Any]:
    """Run single tasks at the same time and return their results (None for a failed task)."""
    children, results = [Child(cfg, task) for task in tasks], []
    for child in children:
        try:
            results.append(child.answer())
        except RuntimeError:
            results.append(None)
        child.close()
    return results


#: One busy loop. It prints the share of its time that other programs took (arguments: core, start, duration).
_LOOP = """
import os, sys, time
core, start, seconds = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
if hasattr(os, "sched_setaffinity"):
    os.sched_setaffinity(0, {core})
while time.time() < start:
    pass
lost, first = 0.0, time.perf_counter()
last = first
while last - first < seconds:
    now = time.perf_counter()
    if now - last > 1.0e-4:
        lost += now - last
    last = now
print(lost / (last - first))
"""


def core_loads(seconds: float) -> dict[int, float]:
    """Return the load of other programs on each CPU core of this process (0 to 1).

    A busy loop runs on each core, and the time that a loop loses is the time of the other
    programs. This includes the programs outside a virtual machine. The process list and the load
    average of the virtual machine do not show them.
    """
    cores = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else range(os.cpu_count() or 1)
    start = str(time.time() + 0.3)
    loops = [subprocess.Popen([sys.executable, "-I", "-S", "-c", _LOOP, str(core), start, str(seconds)],
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
             for core in cores]
    return {core: float(loop.communicate(timeout=60.0)[0]) for core, loop in zip(cores, loops, strict=True)}


def other_cores(seconds: float = 0.3) -> float:
    """Return the number of CPU cores that other programs use now."""
    return sum(core_loads(seconds).values())


def plan_cores(gpu_lock: str | None = None) -> dict[str, Any]:
    """Choose the CPU cores of a run.

    A kernel that uses all cores waits for its slowest thread. When another program keeps one core
    busy, a short kernel is many times slower than on a quiet machine. So the run leaves as many
    cores free as other programs use.

    Returns
    -------
    dict
        ``used``: the cores of the run. ``all``: the number of cores without this limit.
        ``load``: the measured load of other programs, in cores.
    """
    turns = Turns(gpu_lock, 0.0)
    turns.hold()
    try:
        loads = core_loads(2.0)
    finally:
        turns.release()
    load = sum(loads.values())
    busy = max(0, math.ceil(load - QUIET_CORES)) if hasattr(os, "sched_setaffinity") else 0
    return {"used": sorted(sorted(loads, key=loads.get)[:max(1, len(loads) - busy)]), "all": len(loads), "load": load}


@contextlib.contextmanager
def limited_cores(cores: list[int] | None) -> Iterator[None]:
    """Let this process and its new child processes use only the CPU cores *cores* (None: no limit)."""
    if cores is None or not hasattr(os, "sched_setaffinity"):
        yield
        return
    before = os.sched_getaffinity(0)
    os.sched_setaffinity(0, cores)
    try:
        yield
    finally:
        os.sched_setaffinity(0, before)


class Turns:
    """Exclusive use of the device in turns, for a machine that several jobs share."""

    def __init__(self, path: str | None, turn_s: float) -> None:
        self.path, self.turn_s = path, turn_s
        self.handle: Any = None
        self.end = -math.inf

    def hold(self) -> bool:
        """Take the lock, and give it to other jobs at the end of each turn. Return True at the start of a turn."""
        if time.monotonic() < self.end:
            return False
        if self.handle is not None:
            self.release()
            time.sleep(1.0)
        if self.path:
            import fcntl

            self.handle = open(self.path, "a")  # noqa: SIM115 - the handle holds the lock
            fcntl.flock(self.handle, fcntl.LOCK_EX)
        self.end = time.monotonic() + self.turn_s
        return True

    def release(self) -> None:
        """Release the lock and end the turn."""
        self.end = -math.inf
        if self.handle is not None:
            self.handle.close()
            self.handle = None


def serve(cfg: dict[str, Any], todo: list[tuple[str, int, str]]) -> int:
    """Run the rows of *todo* and return 0, 1 for failed rows, or EXIT_PARTIAL."""
    started, folder = time.monotonic(), Path(cfg["folder"])
    if _FORK and _consumer(cfg) is not None:
        import torch  # noqa: F401 - the children get the loaded library
    if cfg.get("ventorum"):
        fresh = [n for n in dict.fromkeys(r[0] for r in todo) if not (folder / f"prime__{n}.json").exists()]
        jobs = max(1, min(6, (os.cpu_count() or 2) // 2))
        for i in range(0, len(fresh), jobs):
            part = fresh[i:i + jobs]
            for name, done in zip(part, _single(cfg, [["prime", n] for n in part]), strict=True):
                if done is None:
                    print(f"warning: the CPU kernels of {name} did not compile, see the log", flush=True)
                _write(folder / f"prime__{name}.json", done or {"operator": name, "compiled": []})
    if cfg.get("prime_only"):
        return 0
    turns, failed, load = Turns(cfg.get("gpu_lock"), float(cfg["turn_s"])), 0, 0.0

    def hold() -> None:
        nonlocal load
        if turns.hold():
            load = other_cores()
            if load > QUIET_CORES:
                print(f"warning: other programs use {load:.1f} CPU cores, so the CPU competitors are too slow", flush=True)

    try:
        if not (folder / "environment.json").exists():
            hold()
            record = _single(cfg, [["environment"]])[0]
            if record is None:
                print("error: the environment record failed, see the log", flush=True)
                return 1
            _write(folder / "environment.json", record)
        for index, (name, size, dtype) in enumerate(todo):
            if cfg.get("budget_s") and time.monotonic() - started > float(cfg["budget_s"]):
                print(f"time budget reached: {len(todo) - index} rows left", flush=True)
                return EXIT_PARTIAL
            row = None
            for _attempt in range(2):
                hold()
                try:
                    row = {**measure_row(cfg, name, size, dtype), "other_cores": load}
                    break
                except (RuntimeError, OSError) as exc:
                    reason = _short(exc)
            if row is None:
                failed += 1
                print(f"error: {name} n={size} {dtype} failed ({reason}), see the log", flush=True)
                continue
            _write(row_file(folder, name, size, dtype), row)
            print(_line(row), flush=True)
    finally:
        turns.release()
    return 1 if failed else 0


def _line(row: dict[str, Any]) -> str:
    """Return the progress line of one row."""
    parts = []
    for regime in ("cold", "warm", "steady"):
        own = row["tenuon"][regime]
        if row["comparators"]:
            name, best = min(row["comparators"].items(), key=lambda kv: kv[1][regime])
            parts.append(f"{regime} {own:.4f} ms x{best[regime] / own:.2f} {name}")
        else:
            parts.append(f"{regime} {own:.4f} ms")
    return (f"{row['operator']} n={row['size']} {row['dtype']}: " + ", ".join(parts)
            + f", err {row['tenuon']['max_rel_err']:.1e}, {row['seconds']:.1f} s"
            + "".join(f" [{n}]" for n in row["notes"]))


# --------------------------------------------------------------------------
# Matrix and report
# --------------------------------------------------------------------------
def gate_rows(record: dict[str, Any], regimes: tuple[str, ...] = ("cold", "warm", "steady")) -> list[dict[str, Any]]:
    """Return the schema 1 rows of one measured row."""
    return [
        {
            "operator": record["operator"], "size": record["size"], "dtype": record["dtype"], "regime": regime,
            "tenuon_ms": record["tenuon"][regime], "tenuon_max_rel_err": record["tenuon"]["max_rel_err"],
            "comparators": {
                name: {"ms": c[regime], "max_rel_err": c["max_rel_err"], "source": c["source"]}
                for name, c in record["comparators"].items()
            },
        }
        for regime in regimes
    ]


def judge(row: dict[str, Any], tolerance: dict[str, float]) -> dict[str, Any]:
    """Apply the pass rule of tools/gate_check.py to one schema 1 row."""
    name, best = min(row["comparators"].items(), key=lambda kv: kv[1]["ms"])
    speedup = best["ms"] / row["tenuon_ms"]
    valid = row["tenuon_max_rel_err"] <= max(tolerance[row["dtype"]], best["max_rel_err"])
    return {"best": name, "best_ms": best["ms"], "speedup": speedup, "valid": valid, "pass": valid and speedup >= 1.0}


def failing_rows(rows: list[dict[str, Any]], tolerance: dict[str, float]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Return the rows that do not pass, with their judgement, slowest first."""
    judged = [(row, judge(row, tolerance)) for row in rows if row["comparators"]]
    return sorted((p for p in judged if not p[1]["pass"]), key=lambda p: p[1]["speedup"])


def failing_table(rows: list[dict[str, Any]], tolerance: dict[str, float]) -> list[str]:
    """Return the Markdown lines of the failing rows, one table for each regime."""
    failing = failing_rows(rows, tolerance)
    lines: list[str] = []
    for regime in ("steady", "warm", "cold"):
        part = [p for p in failing if p[0]["regime"] == regime]
        lines += ["", f"### {regime}: {len(part)} rows", ""]
        if not part:
            lines.append("All rows pass.")
            continue
        lines += ["| Operator | Size | Dtype | Speedup | Tenuon ms | Best competitor | Best ms | Accuracy |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        lines += [
            f"| `{r['operator']}` | {r['size']} | {r['dtype']} | {j['speedup']:.3f} | {r['tenuon_ms']:.4f} "
            f"| `{j['best']}` | {j['best_ms']:.4f} | {'valid' if j['valid'] else 'INVALID'} |"
            for r, j in part
        ]
    return lines


def compensated_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the float32 accumulation paths side by side (steady regime)."""
    paths = {"": "tenuon float32, default accumulation", "_acc64": "tenuon float32, accumulate=float64",
             "_mixed": "tenuon float64 geometry, float32 output"}
    out = []
    for base in (_OL + "eval", "biot_savart_2d_proj"):
        for rec in records:
            if rec["dtype"] != "float32" or not rec["operator"].startswith(base):
                continue
            path = paths.get(rec["operator"][len(base):])
            if path is None:
                continue
            out.append({"operator": base, "size": rec["size"], "path": path, "ms": rec["tenuon"]["steady"],
                        "max_rel_err": rec["tenuon"]["max_rel_err"]})
            torch_row = rec["comparators"].get("ventorum_torch")
            if torch_row and rec["operator"] == base:
                out.append({"operator": base, "size": rec["size"], "path": "ventorum_torch float32",
                            "ms": torch_row["steady"], "max_rel_err": torch_row["max_rel_err"]})
    return sorted(out, key=lambda r: (r["operator"], r["size"], r["path"]))


def _bullets(texts: list[str]) -> list[str]:
    """Return the lines of a Markdown list."""
    wrap = {"width": 100, "subsequent_indent": "  ", "break_long_words": False, "break_on_hyphens": False}
    return [line for text in texts for line in textwrap.wrap("- " + text, **wrap)]


def method_lines(config: dict[str, Any], record: dict[str, Any]) -> list[str]:
    """Return the description of the timing method for the report.

    *record* is the environment record. Its optional part ``idle`` has the measured
    reasons for the method (see :func:`_idle_state`). Its optional part ``load`` has the load of
    other programs for each row (see :func:`other_cores`).
    """
    count = {"tenuon_cpu": "all", "consumer": "all", **record.get("cpu_threads", {})}
    choice = "the value of `--consumer-threads`" if config.get("consumer_threads") else "its default"
    idle, cores, late = record.get("idle"), "", ""
    if idle:
        cores = f" In this run an idle process with a device context used {idle['cores']:.1f} CPU cores."
        late = (f" In this run a small kernel call needed {idle['busy_ms']:.2f} ms directly after other calls and"
                f" {idle['pause_ms']:.2f} ms after a pause of {IDLE_S * 1e3:.0f} ms.")
    load, state = record.get("load", []), ""
    plan, use, quiet = record.get("cores"), "", "So the machine was quiet."
    if plan and len(plan["used"]) < plan["all"]:
        use = (f" In this run other programs used {plan['load']:.1f} CPU cores at the start, so all processes of the run"
               f" use {len(plan['used'])} of the {plan['all']} cores.")
        quiet = "So the cores of the run were quiet."
    elif plan:
        use = f" This run uses all {plan['all']} cores."
    known = [x for x in load if x < math.inf]
    busy = len(load) - sum(x <= QUIET_CORES for x in known)
    if known:
        state = f" The largest load of this run was {max(known):.2f} CPU cores."
    if busy:
        state += (f" In {busy} of {len(load)} rows the load was larger or not measured. On a quiet machine the CPU"
                  " competitors of these rows can be faster.")
    elif known:
        state += " " + quiet
    return _bullets([
        "Two fresh processes measure each row. One holds the CPU competitors and the other one holds the device"
        " competitors. The cold time is the first call of a competitor in its process. The warm time is the second"
        " call, directly after the first call. The calls of Tenuon come last.",
        "The threads of the ROCm runtime can wait in a busy loop and take CPU cores." + cores + " So the process of"
        " the CPU competitors and the main process have no device context. In the steady rounds each process is paused"
        " while the other one runs.",
        "The time of a device competitor is the wall time between two device synchronizations. It holds the hand-over"
        " of the arrays and the allocation of the output. The inputs are on the device.",
        f"The steady time is the median of {config['rounds']} rounds after {config['warmup']} warm-up rounds. The"
        " rounds alternate the competitors and change their order.",
        "The GPU saves power when it has no work, and the next kernel then starts late." + late + " So each timed"
        " steady call of every competitor directly follows untimed calls of the same competitor:"
        f" {RAMP_CALLS[0]} to {RAMP_CALLS[1]} calls, until {RAMP_S * 1e3:.0f} ms pass. A competitor makes one untimed"
        f" call if a call needs more than {RAMP_S * 1e3:.0f} ms, and none if it needs more than {LONG_S * 1e3:.0f} ms.",
        "The worker threads of a CPU competitor continue to spin for some milliseconds. So a wait of"
        f" {IDLE_S * 1e3:.0f} ms follows each CPU competitor. The LLVM OpenMP threads of the Tenuon CPU backend get a"
        f" spin time of {BLOCK_MS} ms (`KMP_BLOCKTIME`). This is longer than each gap between two consecutive calls,"
        " so it does not change their speed.",
        f"Tenuon and all contenders get all rounds. A competitor with a warm time above {SLOW_MS:.0f} ms is not a"
        f" contender when it is more than {SLOW_FACTOR} times slower than the best competitor, or when the best"
        f" competitor is more than {SLOW_FACTOR} times slower than Tenuon. It gets the rounds that fit in"
        f" {SLOW_S:g} s, and at least {SLOW_ROUNDS} rounds.",
        f"The CPU kernels of the consumer use {count['consumer']} threads ({choice}). The Tenuon CPU backend uses"
        f" {count['tenuon_cpu']} threads (its default).",
        "A kernel that uses all cores waits for its slowest thread, so one other busy program can make a short CPU"
        " kernel many times slower. So a run leaves the cores free that other programs use at its start." + use +
        " During the run the script regularly measures the load of other programs with one busy loop on each core of"
        f" the run. The limit for a quiet machine is {QUIET_CORES} CPU cores." + state,
        "All competitors of a float32 row and the float64 reference use the same rounded input values.",
        "The time of Tenuon for a polygon operator includes the panel geometry. The PyTorch competitor gets the"
        " prepared geometry.",
    ])


def note_lines(payload: dict[str, Any]) -> list[str]:
    """Return the availability notes of the report."""
    state = payload.get("availability", {})
    cython = state.get("ventorum_cython_cpu", "not built")
    return _bullets([
        "Warp: not available on ROCm. `ventorum_warp` is not a competitor.",
        f"`ventorum_cython_cpu`: {cython}" + (" outside the snapshot." if cython == "built" else "."),
        "`ventorum_numpy_cpu`: only for functions without a compiled CPU kernel, up to size"
        f" {adapters.NUMPY_LIMIT}.",
        "The compensated float32 kernels of the consumer (`ventorum/gpu/compensated.py`) are Warp code. They cannot"
        " run on ROCm. The section on compensated sums compares with its float32 PyTorch path.",
        "Tenuon has no fused normal evaluation for open polylines. The row `biot_savart_closed_loop_normal_eval`"
        " covers the fused form.",
        "The consumer has no algebraic core for segments and rays, and no cutoff core for rays.",
        "The matrix-free polygon operators of Tenuon are float64 only, so they have no float32 rows.",
        *(f"`{k}`: {v}" for k, v in sorted(state.items()) if k != "ventorum_cython_cpu"),
    ])


def _collect(folder: Path, rows: list[tuple[str, int, str]]) -> list[dict[str, Any]]:
    files = (row_file(folder, *r) for r in rows)
    return [json.loads(f.read_text(encoding="utf-8")) for f in files if f.exists()]


def leave_device(backend: str) -> None:
    """Start the gate script again without a device context, where it can have one (POSIX).

    The script only waits for the row server. The runtime threads of a device context would
    take CPU cores from the CPU competitors during this time.
    """
    if os.name == "posix" and (backend != "rocm" or os.environ.get("TENUON_GPU_PRELOAD") != "0"):
        sys.stdout.flush()
        os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:], "--backend", "rocm"],
                  {**os.environ, "TENUON_GPU_PRELOAD": "0"})


def run(args: argparse.Namespace, gate: Any) -> int:
    """Run the ROCm gate: start the row server, then write the matrix and the report."""
    out_json = Path(args.out_json).resolve()
    folder = out_json.with_name(out_json.name + ".rows")
    folder.mkdir(parents=True, exist_ok=True)
    rows = plan(args.only, args.max_size)
    if not args.resume:
        for old in [*folder.glob("*__*.json"), folder / "environment.json", folder / "log.txt"]:
            if not old.name.startswith("prime__"):
                old.unlink(missing_ok=True)
    snapshot = Path(args.ventorum_path).expanduser().resolve() if args.ventorum_path else None
    if snapshot is None or not snapshot.is_dir():
        print("warning: no consumer snapshot loaded, so rows have no consumer comparator", file=sys.stderr)
        snapshot = None
    cache = Path(args.cache_dir).expanduser().resolve() if args.cache_dir else folder / "cache"
    cython = "not built"
    if snapshot is not None:
        cython = adapters.build_cython(snapshot, cache / "cython")
        print(f"Cython kernels of the consumer: {cython}", flush=True)
    todo = [r for r in rows if not row_file(folder, *r).exists()]
    cfg = {
        "folder": str(folder), "ventorum": str(snapshot) if snapshot else "", "cython_dir": str(cache / "cython"),
        "seed": int(args.seed), "rounds": int(args.rounds), "warmup": int(args.warmup), "budget_s": args.budget_s,
        "gpu_lock": args.gpu_lock, "turn_s": args.turn_s, "commit": args.commit, "prime_only": args.prime_only,
        "consumer_threads": args.consumer_threads,
    }
    start, config = bool(todo) or not (folder / "environment.json").exists(), folder / "config.json"
    # All parts of a run use the same number of cores.
    cores = json.loads(config.read_text(encoding="utf-8")).get("cores") if args.resume and config.exists() else None
    if start and cores is None and not args.prime_only:
        cores = plan_cores(args.gpu_lock)
        if len(cores["used"]) < cores["all"]:
            print(f"other programs use {cores['load']:.1f} CPU cores, so this run uses {len(cores['used'])} of the"
                  f" {cores['all']} cores", flush=True)
    _write(config, {**cfg, "cores": cores, "todo": todo})
    env = {k: v for k, v in os.environ.items() if k != "TENUON_GPU_PRELOAD"}
    # The caches of Numba and Python stay outside the snapshot, which is read-only.
    env.setdefault("NUMBA_CACHE_DIR", str(cache / "numba"))
    env["PYTHONPYCACHEPREFIX"] = str(cache / "pyc")
    env.setdefault("KMP_BLOCKTIME", str(BLOCK_MS))
    here = Path(__file__).resolve()
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(here.parent), env.get("PYTHONPATH", "")) if p)
    code = 0
    if start:
        with limited_cores(cores and cores["used"]):
            code = subprocess.run([sys.executable, str(here), "--config", str(config)], env=env, check=False).returncode
    if args.prime_only:
        return code
    records = _collect(folder, rows)
    if not (folder / "environment.json").exists():
        return code or 1
    base = json.loads((folder / "environment.json").read_text(encoding="utf-8"))
    base["availability"]["ventorum_cython_cpu"] = cython
    matrix_rows = [r for rec in records for r in gate_rows(rec)]
    payload = {
        "schema": 1, "environment": base["environment"], "tolerance": dict(gate.TOLERANCE), "rows": matrix_rows,
        "config": {"backend": "rocm", "rounds": int(args.rounds), "warmup": int(args.warmup), "cold": True,
                   "ventorum": snapshot is not None, "seed": int(args.seed), "consumer_threads": args.consumer_threads},
        "summary": gate._summary(matrix_rows), "compensated": compensated_rows(records),
        "availability": base["availability"], "controls": base["controls"],
        "row_notes": [f"`{r['operator']}` n={r['size']} {r['dtype']}: {n}" for r in records for n in r["notes"]],
        "missing": len(rows) - len(records), "seconds": sum(r["seconds"] for r in records),
    }
    base["cores"] = cores
    base["load"] = [r.get("other_cores", math.inf) for r in records]
    payload["method"] = method_lines(payload["config"], base)
    payload["coverage"] = note_lines(payload)
    payload["failing"] = failing_table(matrix_rows, payload["tolerance"])
    out_json.write_text(json.dumps({k: payload[k] for k in ("schema", "environment", "tolerance", "rows")}, indent=2,
                                   allow_nan=False) + "\n", encoding="utf-8")
    out_md = Path(args.out_md) if args.out_md else gate._repo_root() / "docs" / "v0.9_gpu_gate_report.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(gate._render_report(payload), encoding="utf-8")
    print(f"wrote {out_json}")
    print(f"wrote {out_md}")
    for regime, s in payload["summary"].items():
        print(f"{regime}: {s['passed']} of {s['rows']} rows pass, geometric mean speedup {s['geomean_speedup']:.3f}")
    return code


def main(argv: list[str] | None = None) -> int:
    """Run the row server."""
    ap = argparse.ArgumentParser(description="Row server of bench_ventorum_gate.py (internal).")
    ap.add_argument("--config", required=True, help="Configuration file of the run.")
    cfg = json.loads(Path(ap.parse_args(argv).config).read_text(encoding="utf-8"))
    _end_with_parent()
    return serve(cfg, [(r[0], int(r[1]), r[2]) for r in cfg["todo"]])


if __name__ == "__main__":
    raise SystemExit(main())
