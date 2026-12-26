# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Accuracy and edge cases of the float64 line-integral sums on the GPU.

The ROCm backend evaluates these sums in block fixed-point arithmetic on GPUs with a slow
float64 unit. The tests compare the results with an extended-precision reference. The error
limit is relative to the sum of the term magnitudes, so it is a limit for the arithmetic and
not for the cancellation in the sum.
"""

from __future__ import annotations

import numpy as np
import pytest

from tenuon import ops

LD = np.longdouble
# A platform without extended precision has the rounding errors of the reference in the limit.
LIMIT = 1e-15 if np.finfo(LD).eps < 1e-17 else 1e-13

# Numbers of targets and sources: single pairs, partial waves, and each kernel layout.
SIZES = [(1, 1), (3, 31), (17, 33), (130, 129), (900, 260), (3500, 40), (3500, 300)]


def _torch_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch has no GPU device")
    return torch


def _call(func, *args, **kwargs):
    """Call an operator with torch GPU copies of the NumPy arrays."""
    torch = _torch_gpu()

    def put(a):
        return torch.as_tensor(a).cuda() if isinstance(a, np.ndarray) else a

    out = func(*(put(a) for a in args), **{k: put(v) for k, v in kwargs.items()})
    return out.cpu().numpy()


def _points(rng, kind, nt, ns, scale=1.0):
    """Targets, sources and squared core radii of one geometry kind."""
    q = rng.normal(size=(nt, 3)) * scale
    p = rng.normal(size=(ns, 3)) * scale
    rc2 = rng.uniform(1e-6, 1e-2, size=ns) * scale**2
    pick = np.arange(nt // 2) % ns
    if kind == "offset":  # A small cluster far from the origin.
        q += 1e4 * scale
        p += 1e4 * scale
    elif kind == "near":  # Pairs with a very small distance.
        q[: nt // 2] = p[pick] + rng.normal(size=(nt // 2, 3)) * 1e-6 * scale
    elif kind == "coincident":
        q[: nt // 2] = p[pick]
    elif kind == "no_core":
        q[: nt // 2] = p[pick]
        rc2[:] = 0.0
    elif kind == "large_core":
        rc2 *= 1e4
    return q, p, rc2


def _reference_2d(q, n, p, g, rc2, axis, groups=None):
    """Extended-precision sums and the sums of the term magnitudes."""
    out = np.zeros(len(q), LD)
    size = np.zeros(len(q), LD)
    n, g, axis = n.astype(LD), g.astype(LD), np.asarray(axis, LD)
    for i in range(len(q)):
        r = q[i].astype(LD) - p.astype(LD)
        core = rc2.astype(LD)
        if groups is not None:
            t_group, t_rc2, s_group = groups
            core = core + np.where(s_group != t_group[i], LD(t_rc2[i]), LD(0))
        d = (r * r).sum(axis=1) + core
        fac = np.where(d > 0, g / np.where(d > 0, d, 1), 0) / (2 * LD(np.pi))
        cross = np.cross(np.broadcast_to(axis, r.shape), r)
        out[i] = ((cross @ n[i]) * fac).sum()
        bound = np.sqrt((r * r).sum(axis=1) * (n[i] ** 2).sum() * (axis**2).sum())
        size[i] = (bound * np.abs(fac)).sum()
    return out, size


@pytest.mark.parametrize("nt, ns", SIZES)
@pytest.mark.parametrize(
    "kind", ["plain", "offset", "near", "coincident", "no_core", "large_core", "groups"]
)
def test_projected_sum_accuracy(kind, nt, ns):
    rng = np.random.default_rng(nt + ns)
    q, p, rc2 = _points(rng, kind, nt, ns)
    n = rng.normal(size=(nt, 3))
    g = rng.normal(size=ns)
    axis = np.array([0.36, -0.48, 0.8])
    kwargs, groups = {}, None
    if kind == "groups":
        t_group = rng.integers(0, 3, nt)
        s_group = rng.integers(0, 3, ns)
        t_rc2 = rng.uniform(1e-6, 1e-1, nt)
        groups = (t_group, t_rc2, s_group)
        kwargs = {
            "target_group": t_group,
            "target_rc2": t_rc2,
            "src_group": s_group,
            "use_cross_group": True,
        }
    ref, size = _reference_2d(q, n, p, g, rc2, axis, groups)
    out = _call(ops.biot_savart_2d_proj, q, n, p, g, tuple(axis), rc2, **kwargs)
    again = _call(ops.biot_savart_2d_proj, q, n, p, g, tuple(axis), rc2, **kwargs)
    assert np.array_equal(out, again)
    assert np.max(np.abs(out - ref) / np.where(size > 0, size, 1)) < LIMIT


@pytest.mark.parametrize("scale", [1e-90, 1e90])
def test_projected_sum_with_extreme_units(scale):
    rng = np.random.default_rng(5)
    q, p, rc2 = _points(rng, "near", 70, 90, scale)
    n = rng.normal(size=(70, 3))
    g = rng.normal(size=90)
    ref, size = _reference_2d(q, n, p, g, rc2, (0.0, 0.0, 1.0))
    out = _call(ops.biot_savart_2d_proj, q, n, p, g, (0.0, 0.0, 1.0), rc2)
    assert np.max(np.abs(out - ref) / size) < LIMIT


def test_projected_sum_with_mixed_magnitudes():
    """Source groups with growing coordinates change the unit of the integer coordinates."""
    rng = np.random.default_rng(6)
    q, p, rc2 = _points(rng, "plain", 40, 400)
    p *= 10.0 ** np.linspace(-12, 9, 400)[:, None]
    q *= 10.0 ** np.linspace(-6, 3, 40)[:, None]
    g = rng.normal(size=400) * 10.0 ** rng.uniform(-30, 30, 400)
    g[::7] = 0.0
    n = rng.normal(size=(40, 3))
    ref, size = _reference_2d(q, n, p, g, rc2, (1.0, 0.0, 0.0))
    out = _call(ops.biot_savart_2d_proj, q, n, p, g, (1.0, 0.0, 0.0), rc2)
    assert np.max(np.abs(out - ref) / size) < LIMIT


@pytest.mark.parametrize("where", ["target", "normal", "source", "strength", "core", "negative"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_projected_sum_with_special_values(where, value):
    """Infinite and NaN values follow the float64 formula: a denominator above zero, or no term."""
    rng = np.random.default_rng(7)
    q, p, rc2 = _points(rng, "plain", 50, 200)
    n = rng.normal(size=(50, 3))
    g = rng.normal(size=200)
    if where == "target":
        q[7, 1] = value
    elif where == "normal":
        n[7, 2] = value
    elif where == "source":
        p[70, 0] = value
    elif where == "strength":
        g[70] = value
    elif where == "core":
        rc2[70] = value
    else:
        rc2[3:9] = -4.0
    axis = np.array([0.0, 1.0, 0.0])
    with np.errstate(invalid="ignore"):
        r = q[:, None, :] - p[None, :, :]
        d = (r * r).sum(axis=2) + rc2
        num = (np.cross(np.broadcast_to(axis, r.shape), r) * n[:, None, :]).sum(axis=2)
        ref = np.where(d > 0, num * (g / (2 * np.pi) / d), 0.0).sum(axis=1)
    out = _call(ops.biot_savart_2d_proj, q, n, p, g, tuple(axis), rc2)
    assert np.array_equal(np.isnan(out), np.isnan(ref))
    np.testing.assert_allclose(out, ref, rtol=1e-11, atol=1e-13)
