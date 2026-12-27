# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU tests of the 2D projected sum for every kind of axis.

The float64 GPU kernel leaves out the coordinate along a coordinate axis. The tests
compare each coordinate axis and a general axis with the CPU result.
"""

from __future__ import annotations

import numpy as np
import pytest

import tenuon
from tenuon import ops

AXES = {
    "x": (1.0, 0.0, 0.0),
    "y": (0.0, -2.0, 0.0),
    "z": (0.0, 0.0, 0.5),
    "in_plane_xy": (0.6, 0.8, 0.0),
    "general": (0.3, -0.5, 0.8),
    "zero": (0.0, 0.0, 0.0),
}


def _torch_gpu():
    if not ({"cuda", "rocm"} & set(tenuon.available_backends())):
        pytest.skip("No GPU backend (CUDA or ROCm) enabled in this build")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No PyTorch GPU device available")
    return torch


@pytest.mark.parametrize("axis", AXES.values(), ids=AXES.keys())
@pytest.mark.parametrize(("dtype", "tol"), [(np.float64, 1e-12), (np.float32, 1e-5)])
def test_projected_sum_matches_cpu_for_each_axis(axis, dtype, tol):
    """The GPU sum agrees with the CPU sum for every kind of axis."""
    torch = _torch_gpu()
    rng = np.random.default_rng(31)
    for n_targets, n_sources in ((3, 5), (150, 300)):
        targets = rng.uniform(-1.0, 1.0, (n_targets, 3)).astype(dtype)
        normals = rng.normal(size=(n_targets, 3)).astype(dtype)
        sources = rng.uniform(-1.0, 1.0, (n_sources, 3)).astype(dtype)
        strength = rng.normal(size=n_sources).astype(dtype)
        # The first target is on a source without a core radius: this pair adds nothing.
        targets[0] = sources[1]
        rc2 = rng.uniform(1e-4, 1e-2, n_sources).astype(dtype)
        rc2[1] = 0.0
        args = (targets, normals, sources, strength)
        ref = ops.biot_savart_2d_proj(*args, axis, rc2)
        got = ops.biot_savart_2d_proj(*(torch.as_tensor(a, device="cuda") for a in args), axis,
                                      torch.as_tensor(rc2, device="cuda"))
        got = torch.as_tensor(got).cpu().numpy()
        assert np.all(np.isfinite(got))
        scale = max(float(np.max(np.abs(ref))), 1.0)
        assert float(np.max(np.abs(got - ref))) <= tol * scale


@pytest.mark.parametrize("axis", [AXES["y"], AXES["general"]], ids=["y", "general"])
def test_projected_sum_with_cross_group_core_matches_cpu(axis):
    """The cross-group core radius gives the same result on the GPU and on the CPU."""
    torch = _torch_gpu()
    rng = np.random.default_rng(32)
    n_targets, n_sources = 70, 200
    arrays = {
        "targets": rng.uniform(-1.0, 1.0, (n_targets, 3)),
        "normals": rng.normal(size=(n_targets, 3)),
        "sources": rng.uniform(-1.0, 1.0, (n_sources, 3)),
        "strength": rng.normal(size=n_sources),
        "rc2": rng.uniform(1e-4, 1e-2, n_sources),
        "src_group": rng.integers(0, 3, n_sources).astype(np.int32),
        "target_group": rng.integers(0, 3, n_targets).astype(np.int32),
        "target_rc2": rng.uniform(1e-3, 1e-1, n_targets),
    }

    def run(a):
        return ops.biot_savart_2d_proj(
            a["targets"], a["normals"], a["sources"], a["strength"], axis, a["rc2"],
            src_group=a["src_group"], target_group=a["target_group"],
            target_rc2=a["target_rc2"], use_cross_group=True,
        )

    ref = run(arrays)
    got = torch.as_tensor(run({k: torch.as_tensor(v, device="cuda") for k, v in arrays.items()})).cpu().numpy()
    assert float(np.max(np.abs(got - ref))) <= 1e-12 * max(float(np.max(np.abs(ref))), 1.0)
