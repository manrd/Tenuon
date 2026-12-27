# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU accuracy and edge-case tests for the 3D line-singularity evaluation."""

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


def _case(n_t: int, n_s: int, dtype: str):
    rng = np.random.default_rng(17)
    targets = rng.uniform(-2.0, 2.0, size=(n_t, 3))
    sources = rng.uniform(-1.5, 1.5, size=(n_s, 3))
    return [a.astype(dtype) for a in (targets, sources, rng.normal(size=n_s), rng.normal(size=(n_s, 3)))]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize(
    "n_t,n_s", [(1, 1), (5, 200), (300, 7), (300, 1000), (129, 129), (1900, 130), (3600, 40), (30001, 3),
                (70, 60001), (2049, 2000)])
def test_line_singularity_gpu_matches_direct_sum(dtype, n_t, n_s):
    """The GPU result matches an independent float64 sum of the documented formula.

    The ROCm backend has different kernels for small and for large numbers of pairs.
    """
    torch = _torch_gpu()
    targets, sources, mono, dip = _case(n_t, n_s, dtype)
    got = ops.laplace_line_singularity_eval(*(torch.as_tensor(a, device="cuda") for a in (targets, sources, mono, dip)))
    t, s, m, d = (a.astype(np.float64) for a in (targets, sources, mono, dip))
    ref = np.empty_like(t)
    step = max(1, 100000 // n_s)
    for i in range(0, n_t, step):
        r = t[i:i + step, None, :] - s[None, :, :]
        r2 = np.sum(r * r, axis=-1)
        radial = m[None, :] - 3.0 * np.einsum("ijk,jk->ij", r, d) / r2
        ref[i:i + step] = np.sum((radial[..., None] * r + d) / (r2 * np.sqrt(r2))[..., None], axis=1) / (4.0 * np.pi)
    err = np.max(np.abs(got.cpu().numpy().astype(np.float64) - ref)) / np.max(np.abs(ref))
    assert err <= _TOL[dtype], f"relative error {err:.2e}"


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("n_t,n_s", [(200, 500), (2100, 2000)])
def test_line_singularity_gpu_coincident_target_and_no_sources(dtype, n_t, n_s):
    """A target on a source gets NaN, the other targets stay finite, and no source gives zero."""
    torch = _torch_gpu()
    targets, sources, mono, dip = _case(n_t, n_s, dtype)
    targets[137] = sources[401]
    dev = [torch.as_tensor(a, device="cuda") for a in (targets, sources, mono, dip)]
    out = ops.laplace_line_singularity_eval(*dev).cpu().numpy()
    again = ops.laplace_line_singularity_eval(*dev).cpu().numpy()
    assert np.array_equal(out, again, equal_nan=True)
    assert np.all(np.isnan(out[137]))
    assert np.all(np.isfinite(np.delete(out, 137, axis=0)))
    empty = [dev[0], dev[1][:0], dev[2][:0], dev[3][:0]]
    assert float(torch.max(torch.abs(ops.laplace_line_singularity_eval(*empty)))) == 0.0


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_line_singularity_gpu_extreme_distances(dtype):
    """Very small and very large distances give the exact field of each source."""
    torch = _torch_gpu()
    small, large = {"float64": (1.0e-18, 1.0e17), "float32": (5.0e-13, 4.0e11)}[dtype]
    direction = np.array([0.6, -0.48, 0.64])
    targets = np.concatenate([np.outer(small * np.array([1.0, 3.0, 9.0]), direction),
                              np.outer(large * np.array([1.0, 2.0, 5.0]), direction)]).astype(dtype)
    source, mono = np.zeros((1, 3), dtype), np.array([0.75], dtype)
    for dipole in (np.zeros((1, 3), dtype), small * np.array([[0.3, 0.2, -0.5]], dtype)):
        got = ops.laplace_line_singularity_eval(
            *(torch.as_tensor(a, device="cuda") for a in (targets, source, mono, dipole.astype(dtype))))
        r, d = targets.astype(np.float64), dipole.astype(dtype).astype(np.float64)
        dist = np.linalg.norm(r, axis=1, keepdims=True)
        n = r / dist
        ref = ((mono - 3.0 * (n @ d.T) / dist) * n / dist**2 + d / dist**3) / (4.0 * np.pi)
        err = np.max(np.abs(got.cpu().numpy().astype(np.float64) - ref) / np.linalg.norm(ref, axis=1, keepdims=True))
        assert err <= _TOL[dtype], f"relative error {err:.2e}"
