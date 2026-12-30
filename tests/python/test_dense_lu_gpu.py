# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the dense LU operators on the GPU backend of the build (CUDA or ROCm).

The matrices need row interchanges, and the sizes include the block boundaries of
the ROCm kernels. Each test skips when the build has no GPU solver.
"""

from __future__ import annotations

import numpy as np
import pytest

import tenuon
from tenuon import ops

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover - depends on the host
    pytest.skip("No GPU device is available", allow_module_level=True)
if not (tenuon.cusolver_compiled() or tenuon.rocsolver_compiled()):  # pragma: no cover
    pytest.skip("DenseLU needs a build with cuSOLVER or rocSOLVER", allow_module_level=True)

DTYPES = ["float64", "float32"]


def _colmajor(a, dtype):
    """Return a ColMajor (F-contiguous) GPU copy of a 2D array."""
    t = torch.from_numpy(np.ascontiguousarray(np.asarray(a, dtype=dtype).T)).cuda()
    return t.t()


def _matrix(rng, n, kind):
    g = rng.standard_normal((n, n))
    if kind == "dominant":
        return g / np.sqrt(n) + 4.0 * np.eye(n)
    if kind == "reversed":
        return 0.5 * g / np.sqrt(n) + 8.0 * np.eye(n)[::-1]
    return g


def _backward_error(a, x, b):
    """Return the largest normwise backward error of the columns in units of eps."""
    eps = np.finfo(x.dtype).eps
    a, x, b = (np.asarray(v, dtype=np.float64) for v in (a, x, b))
    r = np.max(np.abs(b - a @ x), axis=0)
    scale = np.max(np.sum(np.abs(a), axis=1)) * np.max(np.abs(x), axis=0) + np.max(np.abs(b), axis=0)
    return float(np.max(r / scale) / eps)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 2, 7, 16, 33, 64, 129, 160, 257, 320, 700])
def test_factorize_and_solve(dtype, n):
    rng = np.random.default_rng(n)
    for kind in ("random", "dominant", "reversed"):
        a = _matrix(rng, n, kind).astype(dtype)
        b = rng.standard_normal((n, 6)).astype(dtype)
        ag, bg, btg = _colmajor(a, dtype), _colmajor(b, dtype), _colmajor(b, dtype)
        lu = ops.DenseLU(dtype)
        lu.factorize(ag)
        lu.solve(bg)
        lu.solve(btg, trans=True)
        limit = 4.0 * np.sqrt(n) + 4.0
        assert _backward_error(a, bg.cpu().numpy(), b) <= limit
        assert _backward_error(a.T, btg.cpu().numpy(), b) <= limit
        assert lu.last_info == 0
        assert not lu.is_singular
        assert lu.last_refinement_iterations == 0


@pytest.mark.parametrize("dtype", DTYPES)
def test_factors_have_lapack_format(dtype):
    """The matrix holds L and U after the call: rebuild a row permutation of A from them."""
    n = 150
    a = _matrix(np.random.default_rng(5), n, "random").astype(dtype)
    ag = _colmajor(a, dtype)
    ops.DenseLU(dtype).factorize(ag)
    f = ag.cpu().numpy().astype(np.float64)
    lower = np.tril(f, -1) + np.eye(n)
    assert np.max(np.abs(np.tril(f, -1))) <= 1.0 + 1.0e-6
    pa = lower @ np.triu(f)
    # Each row of L U is one row of A.
    order = [int(np.argmin(np.sum(np.abs(a - row), axis=1))) for row in pa]
    assert sorted(order) == list(range(n))
    assert np.max(np.abs(pa - a[order])) <= 100.0 * n * np.finfo(dtype).eps


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("blocking", [False, True])
def test_explicit_stream_and_pending_work(dtype, blocking):
    """The factorization must see the values of a copy that the default stream still runs."""
    n = 96
    rng = np.random.default_rng(11)
    stream = tenuon.Stream("rocm" if tenuon.rocm_compiled() else "cuda", blocking=blocking)
    sources = []
    for _ in range(4):
        a = _matrix(rng, n, "random").astype(dtype)
        b = rng.standard_normal((n, 2)).astype(dtype)
        sources.append((a, b, _colmajor(a, dtype), _colmajor(b, dtype)))
    ag, bg = sources[0][2].t().clone().t(), sources[0][3].t().clone().t()
    lu = ops.DenseLU(dtype)
    for k in range(40):
        a, b, a_src, b_src = sources[k % 4]
        ag.copy_(a_src)
        bg.copy_(b_src)
        if not blocking:
            torch.cuda.synchronize()
        lu.factorize(ag, stream=stream)
        lu.solve(bg, stream=stream)
        stream.synchronize()
        assert _backward_error(a, bg.cpu().numpy(), b) <= 4.0 * np.sqrt(n) + 4.0


@pytest.mark.parametrize("dtype,mixed", [("float64", False), ("float64", True), ("float32", False)])
@pytest.mark.parametrize("n", [50, 64, 200, 1000, 2200])
def test_results_are_the_same_in_all_runs(dtype, mixed, n):
    """The bits of the results do not depend on the timing, also with work on another stream."""
    rng = np.random.default_rng(n + 1)
    a, b = rng.standard_normal((n, n)), rng.standard_normal((n, 5))
    other = _colmajor(rng.standard_normal((n, n)), dtype)
    streams = [tenuon.Stream("rocm" if tenuon.rocm_compiled() else "cuda") for _ in range(2)]
    first = None
    for run in range(6):
        solvers = [ops.DenseLU(dtype, mixed_precision=mixed) for _ in streams]
        ag, bg, load = _colmajor(a, dtype), _colmajor(b, dtype), other.clone(memory_format=torch.preserve_format)
        torch.cuda.synchronize()
        # Odd runs share the GPU with a second factorization.
        if run % 2 == 1:
            solvers[1].factorize(load, stream=streams[1], sync_info=False)
        solvers[0].factorize(ag, stream=streams[0], sync_info=False)
        solvers[0].solve(bg, stream=streams[0])
        for stream in streams:
            stream.synchronize()
        result = (ag.cpu().numpy(), bg.cpu().numpy())
        if first is None:
            first = result
            assert _backward_error(a, result[1], b) <= 4.0 * np.sqrt(n) + 4.0
        assert np.array_equal(result[0], first[0])
        assert np.array_equal(result[1], first[1])


@pytest.mark.parametrize("blocking", [False, True])
def test_stream_can_end_before_the_solver(blocking):
    """The solver keeps its stream alive: a dead stream crashed the next allocation."""
    a = np.eye(96) + 0.01
    for _ in range(3):
        stream = tenuon.Stream("rocm" if tenuon.rocm_compiled() else "cuda", blocking=blocking)
        lu = ops.DenseLU("float64")
        ag, bg = _colmajor(a, "float64"), _colmajor(np.ones((96, 2)), "float64")
        torch.cuda.synchronize()
        lu.factorize(ag, stream=stream)
        lu.solve(bg, stream=stream)
        stream.synchronize()
        del stream
        del lu
        others = [ops.DenseLU("float64") for _ in range(3)]
        for other in others:
            other.factorize(_colmajor(a, "float64"))
        assert _backward_error(a, bg.cpu().numpy(), np.ones((96, 2))) <= 4.0 * np.sqrt(96) + 4.0


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [32, 200])
def test_singular_matrix_and_deferred_info(dtype, n):
    rng = np.random.default_rng(23)
    ok = rng.standard_normal((n, n)) + 5.0 * np.eye(n)
    bad = ok.copy()
    bad[:, 7] = 0.0  # An exact zero column gives a zero pivot in the same column.

    with pytest.raises(RuntimeError, match=r"U\(8,8\)"):
        ops.DenseLU(dtype).factorize(_colmajor(bad, dtype))

    lu = ops.DenseLU(dtype)
    bad_g = _colmajor(bad, dtype)
    lu.factorize(bad_g, check_singular=False)
    assert lu.is_factorized
    assert lu.is_singular
    assert lu.last_info == 8

    ok_g = _colmajor(ok, dtype)
    lu.factorize(ok_g, check_singular=False, sync_info=False)
    assert lu.last_info == 0
    assert lu.sync_info() == 0
    assert not lu.is_singular

    bad_g = _colmajor(bad, dtype)
    lu.factorize(bad_g, sync_info=False)
    assert not lu.is_singular  # The status is not known before sync_info().
    assert lu.sync_info() == 8
    assert lu.last_info == 8
    assert lu.is_singular


@pytest.mark.parametrize("dtype", DTYPES)
def test_solver_accepts_all_tensor_kinds(dtype):
    """A vector-shaped right-hand side, a tensor subclass and a second torch stream give the same result."""
    n = 40
    rng = np.random.default_rng(3)
    a = _matrix(rng, n, "random").astype(dtype)
    b = rng.standard_normal((n, 1)).astype(dtype)
    limit = 4.0 * np.sqrt(n) + 4.0

    class Tagged(torch.Tensor):
        pass

    ag, bg = _colmajor(a, dtype), _colmajor(b, dtype)
    lu = ops.DenseLU(dtype)
    lu.factorize(matrix=ag)
    lu.solve(rhs=bg)
    assert _backward_error(a, bg.cpu().numpy(), b) <= limit

    ag, bg = _colmajor(a, dtype).as_subclass(Tagged), _colmajor(b, dtype).as_subclass(Tagged)
    lu.factorize(ag)
    lu.solve(bg)
    assert _backward_error(a, bg.as_subclass(torch.Tensor).cpu().numpy(), b) <= limit

    with torch.cuda.stream(torch.cuda.Stream()):
        ag, bg = _colmajor(a, dtype), _colmajor(b, dtype)
        lu.factorize(ag)
        lu.solve(bg)
        torch.cuda.synchronize()
        assert _backward_error(a, bg.cpu().numpy(), b) <= limit


@pytest.mark.parametrize("dtype", DTYPES)
def test_torch_cuda_stream_accepted_directly(dtype):
    """DenseLU accepts a non-default torch.cuda.Stream in factorize, solve, and sync_info."""
    n = 48
    rng = np.random.default_rng(17)
    a = _matrix(rng, n, "random").astype(dtype)
    b = rng.standard_normal((n, 3)).astype(dtype)
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        ag, bg = _colmajor(a, dtype), _colmajor(b, dtype)
        lu = ops.DenseLU(dtype)
        lu.factorize(ag, stream=side, sync_info=False)
        info = lu.sync_info(stream=side)
        lu.solve(bg, stream=side)
    side.synchronize()
    assert info == 0
    assert lu.last_info == 0
    assert not lu.is_singular
    assert _backward_error(a, bg.cpu().numpy(), b) <= 4.0 * np.sqrt(n) + 4.0


def test_solve_before_factorize_and_wrong_arguments():
    lu = ops.DenseLU("float64")
    with pytest.raises((RuntimeError, ValueError)):
        lu.solve(_colmajor(np.ones((4, 1)), "float64"))
    with pytest.raises(ValueError):
        lu.factorize(_colmajor(np.ones((4, 4)), "float32"))
    with pytest.raises(ValueError):
        lu.factorize(torch.ones((4, 5), dtype=torch.float64, device="cuda"))
    with pytest.raises(ValueError):
        ops.DenseLU("int32")
    lu.factorize(_colmajor(np.eye(4), "float64"))
    with pytest.raises(ValueError):
        lu.solve(_colmajor(np.ones((5, 1)), "float64"))


@pytest.mark.parametrize("mixed", [False, True])
def test_factorize_keeps_matrix_alive_after_drop(mixed):
    import gc

    rng = np.random.default_rng(77)
    n = 300 if mixed else 16
    a_np = _matrix(rng, n, "dominant")
    b_np = rng.standard_normal((n, 2))
    lu = ops.DenseLU("float64", mixed_precision=mixed)

    a_tmp = _colmajor(a_np, "float64")
    lu.factorize(a_tmp.clone())
    gc.collect()
    rhs_g = _colmajor(b_np, "float64")
    lu.solve(rhs_g)
    torch.cuda.synchronize()
    assert _backward_error(a_np, rhs_g.cpu().numpy(), b_np) <= np.sqrt(n) + 2.0

    lu.factorize(a_tmp)
    del a_tmp
    gc.collect()
    rhs_g2 = _colmajor(b_np, "float64")
    lu.solve(rhs_g2)
    torch.cuda.synchronize()
    assert _backward_error(a_np, rhs_g2.cpu().numpy(), b_np) <= np.sqrt(n) + 2.0


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("trans", [False, True])
@pytest.mark.parametrize(("batch", "n", "nrhs"), [(0, 8, 2), (1, 5, 1), (8, 64, 3), (3, 130, 2), (40, 17, 1)])
def test_batch_solve(dtype, trans, batch, n, nrhs):
    rng = np.random.default_rng(31 + int(trans) + n)
    mats = rng.standard_normal((batch, n, n)).astype(dtype)
    rhs = rng.standard_normal((batch, n, nrhs)).astype(dtype)
    bad = batch // 2 if batch > 2 else -1
    if bad >= 0:
        mats[bad][:, 3] = 0.0
    mats_g = torch.from_numpy(np.ascontiguousarray(np.swapaxes(mats, 1, 2))).cuda().transpose(1, 2)
    rhs_g = torch.from_numpy(np.ascontiguousarray(np.swapaxes(rhs, 1, 2))).cuda().transpose(1, 2)
    x_g, info_g = ops.dense_lu_batch_solve(mats_g, rhs_g, trans=trans)
    torch.cuda.synchronize()
    info = info_g.cpu().numpy()
    assert info.shape == (batch,)
    assert info.dtype == np.int32
    x = x_g.cpu().numpy()
    for k in range(batch):
        if k == bad:
            assert info[k] == 4
            continue
        assert info[k] == 0
        op_a = mats[k].T if trans else mats[k]
        assert _backward_error(op_a, x[k], rhs[k]) <= 4.0 * np.sqrt(n) + 4.0


@pytest.mark.parametrize("trans", [False, True])
@pytest.mark.parametrize("n", [256, 300, 513, 700, 1100])
def test_mixed_precision_accuracy(n, trans):
    """Refinement with a float32 LU gives float64 accuracy and does not change the matrix."""
    rng = np.random.default_rng(n)
    for kind, nrhs in (("dominant", 6), ("reversed", 1), ("dominant", 11)):
        a = _matrix(rng, n, kind)
        b = rng.standard_normal((n, nrhs))
        ag, bg = _colmajor(a, "float64"), _colmajor(b, "float64")
        lu = ops.DenseLU("float64", mixed_precision=True)
        assert lu.mixed_precision
        lu.factorize(ag)
        lu.solve(bg, trans=trans)
        assert np.array_equal(ag.cpu().numpy(), a)
        assert not lu.refinement_fallback
        assert 1 <= lu.last_refinement_iterations <= 10
        op_a = a.T if trans else a
        x = bg.cpu().numpy()
        x_ref = np.linalg.solve(op_a, b)
        assert np.max(np.abs(x - x_ref)) / np.max(np.abs(x_ref)) <= 1.0e-13
        # The stopping test permits a residual of sqrt(n) eps |A| |x|.
        assert _backward_error(op_a, x, b) <= np.sqrt(n) + 1.0


@pytest.mark.parametrize("trans", [False, True])
@pytest.mark.parametrize("kind", ["one large", "geometric", "scaled rows", "nearly singular"])
def test_mixed_precision_runs_to_the_attainable_accuracy(kind, trans):
    """The refinement must not stop at the first acceptable residual.

    Matrices with one large singular value have a small residual long before the error of the
    solution is small. The limit sqrt(n) eps alone accepted errors that were some hundred times
    larger than the errors of the float64 LU. The float32 factors have no correct information
    about a nearly singular matrix or about columns with very different scales. Then the solver
    must use the float64 LU, also if the residual is small.
    """
    n = 320
    rng = np.random.default_rng(11)
    q1 = np.linalg.qr(rng.standard_normal((n, n)))[0]
    q2 = np.linalg.qr(rng.standard_normal((n, n)))[0]
    if kind == "one large":
        s = np.full(n, 1.0e-6)
        s[0] = 1.0
        a = (q1 * s) @ q2
    elif kind == "geometric":
        a = (q1 * np.logspace(0.0, -5.0, n)) @ q2
    elif kind == "scaled rows":
        a = rng.standard_normal((n, n)) * 10.0 ** rng.uniform(-6.0, 6.0, n)[:, None]
    else:
        a = rng.standard_normal((n, n))
        a[-1] = a[:-1].mean(axis=0) + 1.0e-13 * rng.standard_normal(n)
    op_a = a.T if trans else a
    x_true = rng.standard_normal((n, 4))
    b = op_a @ x_true
    results = {}
    fallback = {}
    for mixed in (True, False):
        lu = ops.DenseLU("float64", mixed_precision=mixed)
        ag, bg = _colmajor(a, "float64"), _colmajor(b, "float64")
        lu.factorize(ag)
        lu.solve(bg, trans=trans)
        results[mixed] = bg.cpu().numpy()
        fallback[mixed] = lu.refinement_fallback
    assert not fallback[False]
    difference = np.abs(results[True] - results[False]).max() / np.abs(x_true).max()
    # The cuSOLVER path accepts the first residual below sqrt(n) eps |A| |x|.
    rocm = tenuon.rocm_compiled()
    if kind == "nearly singular" or (kind == "scaled rows" and trans):
        if rocm:
            assert fallback[True]
            assert difference == 0.0
        return
    assert not fallback[True]
    assert _backward_error(op_a, results[True], b) <= (1.0 if rocm else np.sqrt(n) + 1.0)
    assert difference <= (2.0e-10 if rocm else 1.0e-7)


def test_mixed_precision_repeated_solves():
    """One factorization solves for A and for its transpose, with more columns in a later call."""
    n = 320
    rng = np.random.default_rng(8)
    a = _matrix(rng, n, "dominant")
    lu = ops.DenseLU("float64", mixed_precision=True)
    ag = _colmajor(a, "float64")
    for _ in range(2):
        lu.factorize(ag)
        for nrhs, trans in ((1, False), (3, True), (2, False), (40, False), (40, True), (6, False)):
            b = rng.standard_normal((n, nrhs))
            bg = _colmajor(b, "float64")
            lu.solve(bg, trans=trans)
            assert not lu.refinement_fallback
            assert 1 <= lu.last_refinement_iterations <= 10
            assert _backward_error(a.T if trans else a, bg.cpu().numpy(), b) <= np.sqrt(n) + 1.0


def test_mixed_precision_small_matrix_uses_float64():
    n = 40
    rng = np.random.default_rng(3)
    a = rng.standard_normal((n, n)) + 5.0 * np.eye(n)
    b = rng.standard_normal((n, 3))
    lu = ops.DenseLU("float64", mixed_precision=True)
    ag, bg = _colmajor(a, "float64"), _colmajor(b, "float64")
    lu.factorize(ag)
    lu.solve(bg)
    assert lu.last_refinement_iterations == 0
    assert not np.array_equal(ag.cpu().numpy(), a)
    assert _backward_error(a, bg.cpu().numpy(), b) <= 4.0 * np.sqrt(n) + 4.0


@pytest.mark.parametrize("trans", [False, True])
def test_mixed_precision_fallback_on_hard_matrix(trans):
    """A condition number near 1e12 defeats the float32 factors: the solver uses the float64 LU."""
    n = 280
    rng = np.random.default_rng(1)
    q1, _ = np.linalg.qr(rng.standard_normal((n, n)))
    q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
    a = q1 @ np.diag(np.logspace(0, -12, n)) @ q2
    op_a = a.T if trans else a
    b = op_a @ rng.standard_normal((n, 2))
    lu = ops.DenseLU("float64", mixed_precision=True)
    ag = _colmajor(a, "float64")  # The matrix must stay unchanged until the last solve.
    lu.factorize(ag)
    x64 = np.linalg.solve(op_a, b)
    for k in range(2):  # The second call uses the float64 factors of the first call.
        bg = _colmajor(b, "float64")
        lu.solve(bg, trans=trans)
        x = bg.cpu().numpy()
        assert lu.refinement_fallback
        assert k == 0 or lu.last_refinement_iterations == 0
        assert np.max(np.abs(x - x64)) <= 1.0e-3 * np.max(np.abs(x64))
        res = np.linalg.norm(op_a @ x - b) / (np.linalg.norm(op_a) * np.linalg.norm(x) + np.linalg.norm(b))
        assert res <= 1.0e-14


@pytest.mark.parametrize("scale", [1.0e200, 1.0e-200])
def test_mixed_precision_outside_the_float32_range(scale):
    """The float32 copy overflows or becomes zero: the solver uses the float64 LU."""
    n = 260
    rng = np.random.default_rng(6)
    a = _matrix(rng, n, "dominant") * scale
    b = rng.standard_normal((n, 2))
    lu = ops.DenseLU("float64", mixed_precision=True)
    ag = _colmajor(a, "float64")
    lu.factorize(ag)
    bg = _colmajor(b, "float64")
    lu.solve(bg)
    assert lu.refinement_fallback
    assert not lu.is_singular
    assert _backward_error(a, bg.cpu().numpy(), b) <= 4.0 * np.sqrt(n) + 4.0


def test_mixed_precision_singular_matrix():
    n = 260
    rng = np.random.default_rng(2)
    ok = _matrix(rng, n, "dominant")
    bad = ok.copy()
    bad[:, 9] = 0.0
    with pytest.raises(RuntimeError, match=r"U\(10,10\)"):
        ops.DenseLU("float64", mixed_precision=True).factorize(_colmajor(bad, "float64"))

    lu = ops.DenseLU("float64", mixed_precision=True)
    bad_g = _colmajor(bad, "float64")
    lu.factorize(bad_g, sync_info=False)
    assert lu.last_info == 0
    assert lu.sync_info() == 10
    assert lu.is_singular
    assert lu.refinement_fallback

    # The same object works for the next matrix, also without an explicit sync_info().
    ok_g = _colmajor(ok, "float64")
    lu.factorize(ok_g, sync_info=False)
    b = rng.standard_normal((n, 2))
    bg = _colmajor(b, "float64")
    lu.solve(bg)
    assert lu.last_info == 0
    assert not lu.is_singular
    assert not lu.refinement_fallback
    assert _backward_error(ok, bg.cpu().numpy(), b) <= np.sqrt(n) + 1.0
