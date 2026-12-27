# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Wide line stores for large float32 matrices and tensors on the GPU.

On AMD RDNA GPUs, outputs at or above 256 KiB per SIMD unit (4 * multi_processor_count * 256 KiB)
use 64-column work units aligned to 256-byte lines. Each entry depends only on its target, source,
and case. A full call above the limit must therefore be bitwise equal to the same call run in
target slices strictly below the limit.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import tenuon
from tenuon import ops

GUARD = float(np.float32(-987654.25))
PAD = 64
OFFSETS = (0, 1, 37)
ROW_LENGTHS = (63, 65, 1000, 1001, 1016, 4096)


def _torch_gpu():
    if not ({"cuda", "rocm"} & set(tenuon.available_backends())):
        pytest.skip("No GPU backend (CUDA or ROCm) enabled in this build")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No PyTorch GPU device available")
    return torch


def _limit_floats(torch) -> int:
    """Output size limit in float32 elements: 4 * multi_processor_count * 256 KiB."""
    mp = int(torch.cuda.get_device_properties(0).multi_processor_count)
    return 4 * mp * 64 * 1024


def _unit_vectors(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    v = rng.normal(size=shape)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.ascontiguousarray(v / np.where(norm > 0.0, norm, 1.0), dtype=np.float32)


def _balanced_slices(nt: int, n_slices: int) -> list[tuple[int, int]]:
    """Split nt targets into n_slices contiguous ranges of nearly equal length."""
    base, rem = divmod(nt, n_slices)
    out = []
    pos = 0
    for idx in range(n_slices):
        step = base + (1 if idx < rem else 0)
        if step > 0:
            out.append((pos, pos + step))
            pos += step
    return out


def _rows_above_limit(limit: int, row_floats: int, *, multiple_of: int = 1, odd: bool = False) -> int:
    """Return a target count whose total float count exceeds limit."""
    target = (limit + row_floats) // row_floats + 3
    if multiple_of > 1:
        target = ((target + multiple_of - 1) // multiple_of) * multiple_of
    if odd and target % 2 == 0:
        target += multiple_of if multiple_of % 2 == 1 else 1
    assert target * row_floats > limit
    return target


def _run_guarded_and_compare(
    torch,
    shape: tuple[int, ...],
    target_axis: int,
    offset: int,
    limit: int,
    call_full,
    call_slice,
) -> None:
    """Run call_full into a guarded buffer slice and compare bitwise with sliced calls."""
    total_floats = math.prod(shape)
    assert total_floats > limit
    nt = shape[target_axis]
    n_slices = max(3, math.ceil(total_floats / (limit // 2)))
    if n_slices > nt:
        n_slices = nt
    slices = _balanced_slices(nt, n_slices)
    for start, stop in slices:
        slice_floats = total_floats // nt * (stop - start)
        assert slice_floats < limit

    buf = torch.full((PAD + offset + total_floats + PAD,), GUARD, dtype=torch.float32, device="cuda")
    out_view = buf[PAD + offset : PAD + offset + total_floats].view(shape)
    out_view.fill_(math.nan)

    call_full(out_view)

    assert bool(torch.isfinite(out_view).all()), "An output entry stayed unwritten or non-finite"
    assert bool((buf[: PAD + offset] == GUARD).all()), "Guard values before out changed"
    assert bool((buf[PAD + offset + total_floats :] == GUARD).all()), "Guard values after out changed"

    for start, stop in slices:
        ref = call_slice(start, stop)
        got = out_view.narrow(target_axis, start, stop - start)
        assert bool(torch.equal(got, ref)), f"Mismatch on slice [{start}:{stop}] at offset {offset}"

    del buf
    torch.cuda.empty_cache()


def _make_targets(torch, rng: np.random.Generator, nt: int):
    x = torch.as_tensor(rng.uniform(-1.5, 1.5, size=(nt, 3)).astype(np.float32), device="cuda")
    n = torch.as_tensor(_unit_vectors(rng, (nt, 3)), device="cuda")
    return x, n


@pytest.mark.parametrize("ns", ROW_LENGTHS)
@pytest.mark.parametrize("offset", OFFSETS)
def test_segment_matrix_line_stores(ns: int, offset: int):
    """Segment matrix matches target slices across row lengths and buffer offsets."""
    torch = _torch_gpu()
    limit = _limit_floats(torch)
    nt = _rows_above_limit(limit, ns)
    rng = np.random.default_rng(100 + ns + offset)
    x, n = _make_targets(torch, rng, nt)
    a = rng.uniform(-1.0, 1.0, size=(ns, 3)).astype(np.float32)
    b = (a + rng.uniform(0.05, 0.25, size=(ns, 3))).astype(np.float32)
    ga = torch.as_tensor(a, device="cuda")
    gb = torch.as_tensor(b, device="cuda")

    _run_guarded_and_compare(
        torch,
        (nt, ns),
        0,
        offset,
        limit,
        lambda out: ops.biot_savart_segment_matrix(x, n, ga, gb, 0.03, out=out),
        lambda s, e: ops.biot_savart_segment_matrix(x[s:e], n[s:e], ga, gb, 0.03),
    )


def test_segment_matrix_few_long_rows():
    """Few very long odd rows trigger the row_order fallback and stay bitwise exact."""
    torch = _torch_gpu()
    limit = _limit_floats(torch)
    nt = 7
    ns = (limit // nt) + 129
    if ns % 2 == 0:
        ns += 1
    rng = np.random.default_rng(777)
    x, n = _make_targets(torch, rng, nt)
    a = rng.uniform(-1.0, 1.0, size=(ns, 3)).astype(np.float32)
    b = (a + rng.uniform(0.05, 0.25, size=(ns, 3))).astype(np.float32)
    ga = torch.as_tensor(a, device="cuda")
    gb = torch.as_tensor(b, device="cuda")

    for offset in OFFSETS:
        _run_guarded_and_compare(
            torch,
            (nt, ns),
            0,
            offset,
            limit,
            lambda out: ops.biot_savart_segment_matrix(x, n, ga, gb, 0.03, out=out),
            lambda s, e: ops.biot_savart_segment_matrix(x[s:e], n[s:e], ga, gb, 0.03),
        )


@pytest.mark.parametrize("ns", (63, 65, 1001, 4096))
@pytest.mark.parametrize("offset", OFFSETS)
def test_ray_matrix_line_stores(ns: int, offset: int):
    """Ray matrix matches target slices across alignments and buffer offsets."""
    torch = _torch_gpu()
    limit = _limit_floats(torch)
    nt = _rows_above_limit(limit, ns)
    rng = np.random.default_rng(200 + ns + offset)
    x, n = _make_targets(torch, rng, nt)
    origin = torch.as_tensor(rng.uniform(-1.0, 1.0, size=(ns, 3)).astype(np.float32), device="cuda")
    direction = torch.as_tensor(_unit_vectors(rng, (ns, 3)), device="cuda")

    _run_guarded_and_compare(
        torch,
        (nt, ns),
        0,
        offset,
        limit,
        lambda out: ops.biot_savart_ray_matrix(x, n, origin, direction, 0.03, out=out),
        lambda s, e: ops.biot_savart_ray_matrix(x[s:e], n[s:e], origin, direction, 0.03),
    )


@pytest.mark.parametrize("mode", ("plain", "col_index", "target_cores"))
@pytest.mark.parametrize("cols", (63, 1001, 1016))
def test_polyline_tensor_line_stores(mode: str, cols: int):
    """Open-polyline tensor matches target slices, including col_index and target cores."""
    torch = _torch_gpu()
    limit = _limit_floats(torch)
    nt = _rows_above_limit(limit, cols * 3)
    rng = np.random.default_rng(300 + cols + len(mode))
    x, _ = _make_targets(torch, rng, nt)
    ns = cols + 17 if mode == "col_index" else cols
    first = rng.uniform(-1.0, 1.0, size=(ns, 1, 3)).astype(np.float32)
    steps = rng.uniform(0.05, 0.25, size=(ns, 2, 3)).astype(np.float32)
    verts = torch.as_tensor(
        np.ascontiguousarray(np.concatenate([first, first + np.cumsum(steps, axis=1)], axis=1), dtype=np.float32),
        device="cuda",
    )
    ray_dir = torch.as_tensor(_unit_vectors(rng, (ns, 3)), device="cuda")
    rc2 = torch.as_tensor(rng.uniform(1e-4, 1e-2, size=ns).astype(np.float32), device="cuda")

    kw_full = {"ray_dir": ray_dir, "rc2": rc2}
    if mode == "col_index":
        col_index = np.arange(ns, dtype=np.int32) % cols
        kw_full["col_index"] = torch.as_tensor(col_index, device="cuda")
        kw_full["n_cols"] = cols
    elif mode == "target_cores":
        kw_full["src_group"] = torch.as_tensor(rng.integers(0, 4, size=ns, dtype=np.int32), device="cuda")
        target_group = torch.as_tensor(rng.integers(0, 4, size=nt, dtype=np.int32), device="cuda")
        target_rc2 = torch.as_tensor(rng.uniform(1e-4, 5e-3, size=nt).astype(np.float32), device="cuda")
        kw_full["use_cross_group"] = True

    def make_kw(s: int | None, e: int | None):
        kw = dict(kw_full)
        if mode == "target_cores":
            kw["target_group"] = target_group if s is None else target_group[s:e]
            kw["target_rc2"] = target_rc2 if s is None else target_rc2[s:e]
        return kw

    for offset in OFFSETS:
        _run_guarded_and_compare(
            torch,
            (nt, cols, 3),
            0,
            offset,
            limit,
            lambda out: ops.biot_savart_open_polyline_tensor(x, verts, out=out, **make_kw(None, None)),
            lambda s, e: ops.biot_savart_open_polyline_tensor(x[s:e], verts, **make_kw(s, e)),
        )


@pytest.mark.parametrize("ns", (65, 1000, 1001))
@pytest.mark.parametrize("offset", OFFSETS)
def test_closed_loop_tensor_line_stores(ns: int, offset: int):
    """Closed-loop tensor matches target slices across alignments and buffer offsets."""
    torch = _torch_gpu()
    limit = _limit_floats(torch)
    nt = _rows_above_limit(limit, ns * 3)
    rng = np.random.default_rng(400 + ns + offset)
    x, _ = _make_targets(torch, rng, nt)
    c0 = rng.uniform(-1.0, 1.0, size=(ns, 3)).astype(np.float32)
    u = rng.uniform(0.05, 0.2, size=(ns, 3)).astype(np.float32)
    v = rng.uniform(0.05, 0.2, size=(ns, 3)).astype(np.float32)
    corners = torch.as_tensor(
        np.ascontiguousarray(np.stack([c0, c0 + u, c0 + u + v, c0 + v], axis=1), dtype=np.float32),
        device="cuda",
    )
    rc2 = torch.as_tensor(rng.uniform(1e-4, 1e-2, size=ns).astype(np.float32), device="cuda")

    _run_guarded_and_compare(
        torch,
        (nt, ns, 3),
        0,
        offset,
        limit,
        lambda out: ops.biot_savart_closed_loop_tensor(x, corners, rc2=rc2, out=out),
        lambda s, e: ops.biot_savart_closed_loop_tensor(x[s:e], corners, rc2=rc2),
    )


@pytest.mark.parametrize("kind", ("matrix", "tensor"))
@pytest.mark.parametrize(
    "ns, cases, aligned_case",
    ((1000, 3, True), (1001, 3, True), (1001, 3, False), (65, 3, True), (65, 3, False), (1001, 1, False)),
)
def test_batch_line_stores(kind: str, ns: int, cases: int, aligned_case: bool):
    """Batched matrix and tensor match target slices for aligned and unaligned case sizes."""
    torch = _torch_gpu()
    limit = _limit_floats(torch)
    k_values = 1 if kind == "matrix" else 3
    if aligned_case:
        nt = _rows_above_limit(limit, cases * ns * k_values, multiple_of=64)
        assert (nt * ns) % 64 == 0
    else:
        nt = _rows_above_limit(limit, cases * ns * k_values, odd=True)
        assert (nt * ns) % 64 != 0

    rng = np.random.default_rng(500 + ns + cases * 31 + int(aligned_case) * 10 + k_values)
    x, n = _make_targets(torch, rng, nt)
    first = rng.uniform(-1.0, 1.0, size=(ns, 1, 3)).astype(np.float32)
    steps = rng.uniform(0.05, 0.25, size=(ns, 2, 3)).astype(np.float32)
    verts = torch.as_tensor(
        np.ascontiguousarray(np.concatenate([first, first + np.cumsum(steps, axis=1)], axis=1), dtype=np.float32),
        device="cuda",
    )
    ray_dir = torch.as_tensor(_unit_vectors(rng, (cases, 3)), device="cuda")
    rc2 = torch.as_tensor(rng.uniform(1e-4, 1e-2, size=ns).astype(np.float32), device="cuda")

    if kind == "matrix":
        shape = (cases, nt, ns)

        def full_fn(out):
            return ops.biot_savart_open_polyline_matrix_batch(x, n, verts, ray_dir, rc2=rc2, out=out)

        def slice_fn(s, e):
            return ops.biot_savart_open_polyline_matrix_batch(x[s:e], n[s:e], verts, ray_dir, rc2=rc2)
    else:
        shape = (cases, nt, ns, 3)

        def full_fn(out):
            return ops.biot_savart_open_polyline_tensor_batch(x, verts, ray_dir, rc2=rc2, out=out)

        def slice_fn(s, e):
            return ops.biot_savart_open_polyline_tensor_batch(x[s:e], verts, ray_dir, rc2=rc2)

    for offset in OFFSETS:
        _run_guarded_and_compare(torch, shape, 1, offset, limit, full_fn, slice_fn)
