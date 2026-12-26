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
@pytest.mark.parametrize("n_t,n_s", [(1, 1), (300, 7), (300, 1000), (129, 129)])
def test_line_singularity_gpu_matches_direct_sum(dtype, n_t, n_s):
    """The GPU result matches an independent float64 sum of the documented formula."""
    torch = _torch_gpu()
    targets, sources, mono, dip = _case(n_t, n_s, dtype)
    got = ops.laplace_line_singularity_eval(*(torch.as_tensor(a, device="cuda") for a in (targets, sources, mono, dip)))
    t, s, m, d = (a.astype(np.float64) for a in (targets, sources, mono, dip))
    r = t[:, None, :] - s[None, :, :]
    r2 = np.sum(r * r, axis=-1)
    radial = m[None, :] - 3.0 * np.einsum("ijk,jk->ij", r, d) / r2
    ref = np.sum((radial[..., None] * r + d[None, :, :]) / (r2 * np.sqrt(r2))[..., None], axis=1) / (4.0 * np.pi)
    err = np.max(np.abs(got.cpu().numpy().astype(np.float64) - ref)) / np.max(np.abs(ref))
    assert err <= _TOL[dtype], f"relative error {err:.2e}"


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_line_singularity_gpu_coincident_target_and_no_sources(dtype):
    """A target on a source gets NaN, the other targets stay finite, and no source gives zero."""
    torch = _torch_gpu()
    targets, sources, mono, dip = _case(200, 500, dtype)
    targets[137] = sources[401]
    dev = [torch.as_tensor(a, device="cuda") for a in (targets, sources, mono, dip)]
    out = ops.laplace_line_singularity_eval(*dev).cpu().numpy()
    assert np.all(np.isnan(out[137]))
    assert np.all(np.isfinite(np.delete(out, 137, axis=0)))
    empty = [dev[0], dev[1][:0], dev[2][:0], dev[3][:0]]
    assert float(torch.max(torch.abs(ops.laplace_line_singularity_eval(*empty)))) == 0.0
