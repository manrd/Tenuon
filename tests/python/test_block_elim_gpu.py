# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU tests of the batched 3-DOF block elimination against the CPU reference."""

from __future__ import annotations

import numpy as np
import pytest

import tenuon
from tenuon import ops

_TOL = {"float64": 1e-12, "float32": 1e-5}


def _torch_gpu():
    if not ({"cuda", "rocm"} & set(tenuon.available_backends())):
        pytest.skip("No GPU backend (CUDA or ROCm) enabled in this build")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No PyTorch GPU device available")
    return torch


def _graph(kind: str, n: int, rng):
    """Return the elimination order and the parents of one case."""
    parents = np.full((n, 2), -1, dtype=np.int64)
    if kind == "chain":
        order = np.arange(n)
        parents[1:, 0] = np.arange(n - 1)
    elif kind == "ladder":
        order = np.arange(n)[::-1].copy()
        parents[:-1, 0] = np.arange(1, n)
        parents[:-2, 1] = np.arange(2, n)
    else:
        # Any earlier node can be a parent, so most values come from global memory.
        order = rng.permutation(n)
        for i in range(1, n):
            count = min(i, int(rng.integers(0, 3)))
            slots = rng.permutation(2)[:count]
            parents[order[i], slots] = order[rng.choice(i, size=count, replace=False)]
    return order, parents


def _case(kind: str, batch: int, n: int, dtype: str):
    rng = np.random.default_rng(1000 * batch + n)
    jac = np.zeros((batch, 3 * n, 3 * n))
    order = np.zeros((batch, n), dtype=np.int64)
    parents = np.zeros((batch, n, 2), dtype=np.int64)
    for k in range(batch):
        order[k], parents[k] = _graph(kind, n, rng)
        for g in range(n):
            rows = slice(3 * g, 3 * g + 3)
            jac[k, rows, 1::3] = 0.1 * rng.standard_normal((3, n)) / n
            for u in parents[k, g]:
                if u >= 0:
                    jac[k, rows, 3 * u] = 0.3 * rng.standard_normal(3)
                    jac[k, rows, 3 * u + 2] = 0.3 * rng.standard_normal(3)
            jac[k, rows, 3 * g] = rng.standard_normal(3)
            jac[k, rows, 3 * g + 2] = rng.standard_normal(3)
            # Large entries in changing rows, so that all pivot rows occur.
            pivot_rows = rng.permutation(3)
            jac[k, 3 * g + pivot_rows[0], 3 * g] += 4.0
            jac[k, 3 * g + pivot_rows[1], 3 * g + 2] += 4.0
            jac[k, 3 * g + 1, 3 * g + 1] += 1.0
    rhs = rng.standard_normal((batch, 3 * n))
    return jac.astype(dtype), rhs.astype(dtype), order, parents


def _to_gpu(torch, *arrays):
    return [torch.as_tensor(np.ascontiguousarray(a), device="cuda") for a in arrays]


def _rel_err(got, ref) -> float:
    ref = ref.astype(np.float64)
    return float(np.linalg.norm(got.cpu().numpy().astype(np.float64) - ref) / np.linalg.norm(ref))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("kind", ["chain", "ladder", "random"])
@pytest.mark.parametrize(
    "batch,n",
    [(1, 1), (3, 2), (17, 13), (5, 31), (5, 32), (4, 33), (3, 64), (3, 65), (3, 97), (3, 127), (3, 128), (2, 150)],
)
def test_block3_reduce_gpu_matches_cpu(dtype, kind, batch, n):
    """All outputs of the reduction and of the recovery match the CPU reference."""
    torch = _torch_gpu()
    host = _case(kind, batch, n, dtype)
    ref = ops.block3_schur_reduce(*host)
    got = ops.block3_schur_reduce(*_to_gpu(torch, *host))
    assert not np.any(ref[2])
    assert np.array_equal(got[2].cpu().numpy(), ref[2])
    assert np.array_equal(got[3].cpu().numpy(), ref[3])
    assert _rel_err(got[0], ref[0]) <= _TOL[dtype]
    assert _rel_err(got[1], ref[1]) <= _TOL[dtype]
    assert _rel_err(got[4], ref[4]) <= _TOL[dtype]
    x1 = np.random.default_rng(3).standard_normal((batch, n)).astype(dtype)
    full = ops.block3_schur_recover(got[0], got[1], *_to_gpu(torch, x1), got[2])
    assert _rel_err(full, ops.block3_schur_recover(ref[0], ref[1], x1, ref[2])) <= _TOL[dtype]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("kind,batch,n", [("chain", 40, 9), ("random", 6, 32), ("ladder", 4, 64), ("random", 3, 140)])
def test_block3_rhs_replay_gpu_gives_the_same_bits(dtype, kind, batch, n):
    """The replay for a new right-hand side equals a fresh reduction bit for bit."""
    torch = _torch_gpu()
    jac, rhs, order, parents = _to_gpu(torch, *_case(kind, batch, n, dtype))
    _a, b, bad, pivots, scale = ops.block3_schur_reduce(jac, rhs, order, parents)
    rhs2 = torch.flip(rhs, dims=(1,)) * 1.25
    replay = ops.block3_schur_rhs_reduce(jac, rhs2, order, parents, b, bad, pivots, scale)
    fresh = ops.block3_schur_reduce(jac, rhs2, order, parents)[1]
    assert torch.equal(replay, fresh)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("n", [10, 40, 200])
@pytest.mark.parametrize("position", ["first", "middle", "last"])
@pytest.mark.parametrize("column", [0, 2])
def test_block3_failed_pivot_gpu(dtype, n, position, column):
    """A zero pivot marks only its case, and the reduced system of that case is the identity."""
    torch = _torch_gpu()
    jac, rhs, order, parents = _case("chain", 4, n, dtype)
    g = int(order[2, {"first": 0, "middle": n // 2, "last": n - 1}[position]])
    jac[2, 3 * g : 3 * g + 3, 3 * g + column] = 0.0
    dev = _to_gpu(torch, jac, rhs, order, parents)
    a, b, bad, pivots, scale = ops.block3_schur_reduce(*dev)
    ref = ops.block3_schur_reduce(jac, rhs, order, parents)
    assert bad.cpu().tolist() == [False, False, True, False] == ref[2].tolist()
    assert np.array_equal(a[2, 2].cpu().numpy(), np.eye(n, dtype=dtype))
    assert not np.any(b[2, 2].cpu().numpy())
    good = [0, 1, 3]
    assert _rel_err(a[:, good], ref[0][:, good]) <= _TOL[dtype]
    assert _rel_err(b[:, good], ref[1][:, good]) <= _TOL[dtype]
    x1 = torch.ones((4, n), dtype=a.dtype, device="cuda")
    assert not np.any(ops.block3_schur_recover(a, b, x1, bad)[2].cpu().numpy())
    # The replay copies the stored result of a failed case.
    replay = ops.block3_schur_rhs_reduce(dev[0], 2.0 * dev[1], dev[2], dev[3], b, bad, pivots, scale)
    assert torch.equal(replay[2, 2], b[2, 2])


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("batch,n", [(1, 1), (3, 19), (2, 64), (2, 130)])
def test_chain_update_and_residual_gpu_match_cpu(dtype, batch, n):
    """The sparse-dense update and the residual check match the CPU reference."""
    torch = _torch_gpu()
    rng = np.random.default_rng(n)
    ju = rng.standard_normal((batch, 3 * n, n)) * (rng.random((batch, 3 * n, n)) < 0.25)
    host = [
        a.astype(dtype)
        for a in (
            rng.standard_normal((batch, 3 * n, 3 * n)),
            ju,
            rng.standard_normal((batch, n)),
            rng.standard_normal((batch, n)),
            rng.standard_normal((batch, n, n)),
        )
    ]
    dev = _to_gpu(torch, *host)
    ops.sparse_dense_chain_update(*dev)
    ops.sparse_dense_chain_update(*host)
    assert _rel_err(dev[0], host[0]) <= _TOL[dtype]

    jac, rhs, _order, _parents = _case("ladder", batch, n, dtype)
    step = np.linalg.solve(jac.astype(np.float64), rhs.astype(np.float64)[..., None])[..., 0]
    wrong = step.copy()
    wrong[batch - 1, n // 2] += 1.0
    for guess in (step, wrong):
        guess = guess.astype(dtype)
        ok = ops.linear_residual_check(*_to_gpu(torch, jac, rhs, guess))
        assert np.array_equal(ok.cpu().numpy(), ops.linear_residual_check(jac, rhs, guess))


def test_block3_out_of_range_indices_flagged_bad_on_gpu():
    """Out-of-range order or parent indices set bad[k] without crashing on GPU."""
    torch = _torch_gpu()
    jac, rhs, order, parents = _case("chain", 3, 4, "float64")
    order_bad = order.copy()
    order_bad[1, 1] = 4
    parents_bad = parents.copy()
    parents_bad[2, 1, 0] = -2
    a, b, bad, _piv, _scl = ops.block3_schur_reduce(*_to_gpu(torch, jac, rhs, order_bad, parents_bad))
    assert bad.cpu().tolist() == [False, True, True]
    assert np.array_equal(a[2, 1].cpu().numpy(), np.eye(4))
    assert np.array_equal(a[2, 2].cpu().numpy(), np.eye(4))
    assert not np.any(b[2, 1].cpu().numpy())
    assert not np.any(b[2, 2].cpu().numpy())
