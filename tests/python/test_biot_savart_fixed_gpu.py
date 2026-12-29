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

import tenuon
from tenuon import ops

LD = np.longdouble
# A platform without extended precision has the rounding errors of the reference in the limit.
LIMIT = 1e-15 if np.finfo(LD).eps < 1e-17 else 1e-13

# Numbers of targets and sources: single pairs, partial waves, and each kernel layout.
SIZES = [(1, 1), (3, 31), (17, 33), (130, 129), (900, 260), (3500, 40), (3500, 300)]


def _torch_gpu():
    if not ({"cuda", "rocm"} & set(tenuon.available_backends())):
        pytest.skip("No GPU backend (CUDA or ROCm) enabled in this build")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch has no GPU device")
    return torch


def _has_rdna_kernels() -> bool:
    """Return True if the line integrals use the kernels for RDNA GPUs (GFX10 to GFX12 with ROCm)."""
    torch = _torch_gpu()
    return tenuon.rocm_compiled() and not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx9")


def _need_rdna_kernels() -> None:
    """Skip a test of a property that the general kernels (CUDA, CDNA GPUs) do not have."""
    if not _has_rdna_kernels():
        pytest.skip("Only the kernels for RDNA GPUs have this property")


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
        if len(p) > 0:
            ref = np.where(np.isnan(q).any(axis=1), np.nan, ref)
    out = _call(ops.biot_savart_2d_proj, q, n, p, g, tuple(axis), rc2)
    assert np.array_equal(np.isnan(out), np.isnan(ref))
    np.testing.assert_allclose(out, ref, rtol=1e-11, atol=1e-13)


# ---------------------------------------------------------------------------
# Velocity sums of segments, rays, closed loops and open polylines
# ---------------------------------------------------------------------------

# Every number of targets per wave of the kernels, partly filled blocks and partly filled waves.
SUM_SIZES = [(1, 1), (5, 33), (70, 130), (700, 97), (1800, 140), (3500, 66), (4001, 70), (2100, 7)]
FAMILIES = ["segments", "rays", "loops", "loop_normals", "polylines"]
GEOMETRIES = ["plain", "long", "near", "collinear", "no_core", "short", "far_group"]
# A single term has a larger error than a long sum.
SUM_LIMIT = 2e-13 if np.finfo(LD).eps < 1e-17 else 2e-11


def _sum_case(rng, kind, nt, ns):
    """Targets, chains of four nodes and squared core radii."""
    q = rng.uniform(-2.0, 2.0, size=(nt, 3))
    length = {"long": 40.0, "short": 1e-3}.get(kind, 0.5)
    steps = rng.uniform(-1.0, 1.0, size=(ns, 4, 3)) * length
    steps[:, 0] = rng.uniform(-2.0, 2.0, size=(ns, 3))
    v = np.cumsum(steps, axis=1)
    rc2 = rng.uniform(0.05, 0.15, size=ns) ** 2
    pick = np.arange(nt // 2) % ns
    if kind == "near":  # Targets next to nodes and on nodes.
        q[: nt // 2] = v[pick, pick % 4] + rng.normal(size=(nt // 2, 3)) * 1e-5
        q[: nt // 4] = v[pick[: nt // 4], pick[: nt // 4] % 4]
    elif kind == "collinear":  # Targets on or next to the line of a segment.
        t = rng.uniform(-1.0, 2.0, size=(nt // 2, 1))
        q[: nt // 2] = v[pick, 0] + t * (v[pick, 1] - v[pick, 0])
        q[: nt // 4] += rng.normal(size=(nt // 4, 3)) * 1e-4
    elif kind == "no_core":
        rc2[:] = 0.0
    elif kind == "far_group":  # Sources far away change the unit of the integer coordinates.
        v[ns // 2 :] *= 300.0
    v[::11, 2] = v[::11, 1]  # Legs without a length.
    return q, v, rc2


def _sum_call(family, q, v, g, rc2, d, n):
    """Operator, positional arguments and keyword arguments."""
    first, second = v[:, 0].copy(), v[:, 1].copy()
    if family == "segments":
        return ops.biot_savart_segment_eval, (q, first, second, g, np.sqrt(rc2)), {}
    if family == "rays":
        return ops.biot_savart_ray_eval, (q, first, d, g, np.sqrt(rc2)), {}
    if family == "loops":
        return ops.biot_savart_closed_loop_eval, (q, v), {"rc2": rc2, "weight": g}
    if family == "loop_normals":
        return ops.biot_savart_closed_loop_normal_eval, (q, n, v), {"rc2": rc2, "weight": g}
    return ops.biot_savart_open_polyline_eval, (q, v), {"ray_dir": d, "strength": g, "rc2": rc2}


def _segment_terms(q, a, b, rc2):
    """Extended-precision velocities of segments at one target, without the factor 1 / (4 pi).

    The second result is a limit for the velocity without the cancellation in the cross product.
    """
    r1, r2, r0 = q - a, q - b, b - a
    d1, d2, dt = ((x * y).sum(axis=1) for x, y in ((r1, r1), (r2, r2), (r1, r2)))
    c = np.cross(r0, np.where((d1 < d2)[:, None], r1, r2))
    cc = (c * c).sum(axis=1)
    p = np.sqrt(d1) * np.sqrt(d2)
    before, after = (r0 * r1).sum(axis=1) < 0, (r0 * r2).sum(axis=1) > 0
    end = np.where(before, d1, d2)
    den = cc + rc2 * (r0 * r0).sum(axis=1)
    k = np.where(dt >= 0, cc / den / (p * (p + dt)), (p - dt) / (p * den))
    k = np.where(before | after, end / (end + rc2) / (p * (p + dt)), k) * (np.sqrt(d1) + np.sqrt(d2))
    k = np.where(cc > 0, k, 0)
    c[cc == 0] = 0
    return k[:, None] * c, k * np.sqrt((r0 * r0).sum(axis=1) * np.minimum(d1, d2))


def _ray_terms(q, o, d, rc2):
    r = q - o
    c = np.cross(d, r)
    cc, dd, a = (c * c).sum(axis=1), (r * r).sum(axis=1), (d * r).sum(axis=1)
    n = np.sqrt(dd)
    k = np.where(a < 0, dd / (n * (n + np.abs(a)) * (dd + rc2)), (n + a) / (n * (cc + rc2)))
    k = np.where(cc > 0, k, 0)
    c[cc == 0] = 0
    return k[:, None] * c, k * n


def _source_velocities(family, x, v, g, rc2, d):
    """Extended-precision velocity of each source at the target x.

    The other results are the sums of the magnitudes and of the limits of its parts.
    """
    x, v, g, rc2, d = (np.asarray(a).astype(LD) for a in (x, v, g, rc2, d))
    legs = {"segments": [(0, 1)], "loop": [(0, 1), (1, 2), (2, 3), (3, 0)], "polyline": [(0, 1), (1, 2), (2, 3)]}
    rays = {"rays": [(0, 1)], "polyline": [(0, -1), (3, 1)]}
    kind = family if family in ("segments", "rays") else family.split("_")[0].rstrip("s")
    out, size, limit = np.zeros((len(v), 3), LD), np.zeros(len(v), LD), np.zeros(len(v), LD)
    g = g / (4 * LD(np.pi))
    with np.errstate(all="ignore"):
        parts = [(*_segment_terms(x, v[:, a], v[:, b], rc2), 1) for a, b in legs.get(kind, [])]
        parts += [(*_ray_terms(x, v[:, a], d, rc2), sign) for a, sign in rays.get(kind, [])]
        for velocity, bound, sign in parts:
            part = velocity * (g * sign)[:, None]
            out += part
            size += np.sqrt((part * part).sum(axis=1))
            limit += bound * np.abs(g)
    return out, size, limit


def _sum_reference(family, q, v, g, rc2, d, n):
    """Extended-precision sums and the sums of the term magnitudes."""
    terms = [_source_velocities(family, x, v, g, rc2, d) for x in q]
    out, size = np.array([t[0].sum(axis=0) for t in terms]), np.array([t[1].sum() for t in terms])
    if family == "loop_normals":
        return (out * n.astype(LD)).sum(axis=1), size
    return out, size


def _sum_inputs(kind, nt, ns, seed=0):
    rng = np.random.default_rng(seed + nt + ns)
    q, v, rc2 = _sum_case(rng, kind, nt, ns)
    g = rng.normal(size=ns)
    g[::13] = 0.0
    d, n = rng.normal(size=(ns, 3)), rng.normal(size=(nt, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    n /= np.linalg.norm(n, axis=1)[:, None]
    return q, v, g, rc2, d, n


@pytest.mark.parametrize("kind", GEOMETRIES)
@pytest.mark.parametrize("family", FAMILIES)
def test_velocity_sum_accuracy(family, kind):
    for nt, ns in SUM_SIZES:
        case = _sum_inputs(kind, nt, ns)
        func, args, kwargs = _sum_call(family, *case)
        out = _call(func, *args, **kwargs)
        assert np.array_equal(out, _call(func, *args, **kwargs))
        # The reference is slow, so it covers a part of the targets.
        rows = np.unique(np.linspace(0, nt - 1, 24).astype(int))
        q, v, g, rc2, d, n = case
        ref, size = _sum_reference(family, q[rows], v, g, rc2, d, n[rows])
        err = np.abs(out[rows] - ref).reshape(len(rows), -1).max(axis=1) / np.where(size > 0, size, 1)
        assert err.max() < SUM_LIMIT, (nt, ns, float(err.max()))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("power", [-40, 40])
def test_velocity_sum_with_a_new_length_unit(family, power):
    """A power of two as length unit changes no digit of the result."""
    q, v, g, rc2, d, n = _sum_inputs("plain", 300, 140)
    rc2 = np.full_like(rc2, 0.0625)
    unit = 2.0**power
    func, args, kwargs = _sum_call(family, q, v, g, rc2, d, n)
    base = _call(func, *args, **kwargs)
    func, args, kwargs = _sum_call(family, q * unit, v * unit, g, rc2 * unit**2, d, n)
    assert np.array_equal(_call(func, *args, **kwargs) * unit, base)


@pytest.mark.parametrize("family", FAMILIES)
def test_velocity_sum_without_strength(family):
    q, v, g, rc2, d, n = _sum_inputs("near", 90, 140)
    func, args, kwargs = _sum_call(family, q, v, 0.0 * g, rc2, d, n)
    assert not np.any(_call(func, *args, **kwargs))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_velocity_sum_with_special_values(family, value):
    """A target that is not finite changes one row. A source that is not finite changes all rows.

    The kernels for RDNA GPUs give NaN for these rows. The general kernels give an infinite sum for an
    infinite strength, and a NaN core radius does not change all their pairs.
    """
    rdna = _has_rdna_kernels()
    q, v, g, rc2, d, n = _sum_inputs("plain", 200, 300)
    g[70] = 1.0

    def bad_rows(q, v, g, rc2):
        func, args, kwargs = _sum_call(family, q, v, g, rc2, d, n)
        out = _call(func, *args, **kwargs)
        return (np.isnan(out) if rdna else ~np.isfinite(out)).reshape(len(q), -1).any(axis=1)

    x = q.copy()
    x[7, 1] = value
    assert np.array_equal(bad_rows(x, v, g, rc2), np.arange(len(q)) == 7)
    x = v.copy()
    x[70, 0, 2] = value
    assert bad_rows(q, x, g, rc2).all()
    x = g.copy()
    x[70] = value
    assert bad_rows(q, v, x, rc2).all()
    if np.isnan(value) and rdna:
        x = rc2.copy()
        x[70] = value
        assert bad_rows(q, v, g, x).all()


def test_polyline_sum_arguments():
    """Parts of the path, numbers of vertices, vertex arrays, and one core for all sources."""
    rng = np.random.default_rng(11)
    q = rng.uniform(-2.0, 2.0, size=(150, 3))
    d = rng.normal(size=(45, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    g = rng.normal(size=45)
    for n_verts in (2, 3, 7):
        v = np.cumsum(rng.uniform(-0.5, 0.5, size=(45, n_verts, 3)), axis=1)
        for flags in ({}, {"include_rays": False}, {"include_segments": False}):
            kwargs = {"ray_dir": d, "strength": g, "rc2": 0.01, **flags}
            out = _call(ops.biot_savart_open_polyline_eval, q, v, **kwargs)
            cpu = ops.biot_savart_open_polyline_eval(q, v, **kwargs)
            assert np.max(np.abs(out - cpu)) < 1e-12 * np.max(np.abs(cpu))
            same = _call(ops.biot_savart_open_polyline_eval, q, v, **{**kwargs, "rc2": np.full(45, 0.01)})
            assert np.array_equal(out, same)
    unit = _call(ops.biot_savart_open_polyline_eval, q, v, ray_dir=d, rc2=0.01)
    ones = _call(ops.biot_savart_open_polyline_eval, q, v, ray_dir=d, strength=np.ones(45), rc2=0.01)
    assert np.array_equal(unit, ones)


@pytest.mark.parametrize("kind", ["plain", "long", "near", "no_core", "far_group"])
@pytest.mark.parametrize("ids", [np.int32, np.int64])
def test_polyline_sum_with_target_cores(kind, ids):
    """A target adds its core to the sources of the other groups."""
    for nt, ns in SUM_SIZES:
        q, v, g, rc2, d, n = _sum_inputs(kind, nt, ns)
        rng = np.random.default_rng(nt)
        target, source = rng.integers(-1, 2, size=nt).astype(ids), rng.integers(-1, 2, size=ns).astype(ids)
        if ids is np.int64:  # Groups that differ only in the high word.
            target[target == 1] += 1 << 40
            source[::5] += 1 << 40
        core = rng.uniform(0.01, 0.05, size=nt)
        core[::7], core[3::7] = 0.0, 1e6
        kwargs = {"ray_dir": d, "strength": g, "rc2": rc2, "use_cross_group": True}
        kwargs.update(target_group=target, src_group=source, target_rc2=core)
        out = _call(ops.biot_savart_open_polyline_eval, q, v, **kwargs)
        assert np.array_equal(out, _call(ops.biot_savart_open_polyline_eval, q, v, **kwargs))
        for i in np.unique(np.linspace(0, nt - 1, 16).astype(int)):
            rc2_i = rc2 + np.where(target[i] != source, core[i], 0.0)
            ref, size = _sum_reference("polylines", q[i : i + 1], v, g, rc2_i, d, n)
            assert np.abs(out[i] - ref[0]).max() < SUM_LIMIT * (size[0] if size[0] > 0 else 1), (nt, ns, i)
        if nt > 7:
            core[7] = np.nan
            bad = np.isnan(_call(ops.biot_savart_open_polyline_eval, q, v, **kwargs)).any(axis=1)
            assert np.array_equal(bad, np.arange(nt) == 7)


def test_loop_sum_arguments():
    """One core for all loops, repeated core columns, and side nodes."""
    rng = np.random.default_rng(12)
    q = rng.uniform(-2.0, 2.0, size=(150, 3))
    v = rng.uniform(-2.0, 2.0, size=(48, 1, 3)) + rng.uniform(-0.4, 0.4, size=(48, 4, 3))
    out = _call(ops.biot_savart_closed_loop_eval, q, v, rc2=0.01)
    assert np.array_equal(out, _call(ops.biot_savart_closed_loop_eval, q, v, rc2=np.full(48, 0.01)))
    assert np.array_equal(out, _call(ops.biot_savart_closed_loop_eval, q, v, rc2=0.01, weight=np.ones(48)))
    side = rng.uniform(-2.0, 2.0, size=(48, 2, 2, 3))
    counts = rng.integers(0, 3, size=(48, 2))
    kwargs = {"side_nodes": side, "side_counts": counts, "rc2": 0.01}
    cpu = ops.biot_savart_closed_loop_eval(q, v, **kwargs)
    got = _call(ops.biot_savart_closed_loop_eval, q, v, **kwargs)
    assert np.max(np.abs(got - cpu)) < 1e-12 * np.max(np.abs(cpu))


# ---------------------------------------------------------------------------
# Influence matrices and tensors
# ---------------------------------------------------------------------------

# Small matrices use kernels with one thread for each entry. The larger ones have both numbers of
# targets per wave, partly filled waves, waves with more than one unit of work, and waves with
# more than one group of targets.
MATRIX_SIZES = [
    (1, 1), (5, 33), (70, 130), (257, 257), (1001, 97), (130, 900), (4001, 530), (60001, 33), (1, 60001),
]
MATRIX_FAMILIES = ["segments", "rays", "loops", "loop_tensor", "polylines", "polyline_tensor"]


def _matrix_call(family, q, v, g, rc2, d, n):
    """Operator, positional arguments and keyword arguments. Only polylines have a strength."""
    first, second = v[:, 0].copy(), v[:, 1].copy()
    if family == "segments":
        return ops.biot_savart_segment_matrix, (q, n, first, second, np.sqrt(rc2)), {}
    if family == "rays":
        return ops.biot_savart_ray_matrix, (q, n, first, d, np.sqrt(rc2)), {}
    if family == "loops":
        return ops.biot_savart_closed_loop_matrix, (q, n, v), {"rc2": rc2}
    if family == "loop_tensor":
        return ops.biot_savart_closed_loop_tensor, (q, v), {"rc2": rc2}
    kwargs = {"ray_dir": d, "scale": g, "rc2": rc2}
    if family == "polylines":
        return ops.biot_savart_open_polyline_matrix, (q, n, v), kwargs
    return ops.biot_savart_open_polyline_tensor, (q, v), kwargs


def _matrix_inputs(family, kind, nt, ns, seed=5):
    q, v, g, rc2, d, n = _sum_inputs(kind, nt, ns, seed)
    return q, v, g if family.startswith("polyline") else np.ones(ns), rc2, d, n


def _entry_errors(family, row, x, v, g, rc2, d, n):
    """Errors of the entries of one row, relative to the sums of the limits of the parts."""
    ref, _, limit = _source_velocities(family, x, v, g, rc2, d)
    if not family.endswith("tensor"):
        ref = (ref * n.astype(LD)).sum(axis=1)
    err = np.abs(row - ref).reshape(len(v), -1).max(axis=1)
    return err / np.where(limit > 0, limit, 1)


@pytest.mark.parametrize("kind", GEOMETRIES)
@pytest.mark.parametrize("family", MATRIX_FAMILIES)
def test_matrix_accuracy(family, kind):
    for nt, ns in MATRIX_SIZES if kind == "plain" else MATRIX_SIZES[:6]:
        case = _matrix_inputs(family, kind, nt, ns)
        func, args, kwargs = _matrix_call(family, *case)
        out = _call(func, *args, **kwargs)
        assert np.array_equal(out, _call(func, *args, **kwargs))
        q, v, g, rc2, d, n = case
        for i in np.unique(np.linspace(0, nt - 1, 16).astype(int)):
            err = _entry_errors(family, out[i], q[i], v, g, rc2, d, n[i])
            assert err.max() < SUM_LIMIT, (nt, ns, i, int(err.argmax()), float(err.max()))


@pytest.mark.parametrize("family", ["segments", "rays", "loops", "polylines"])
def test_matrix_layouts(family):
    """The layout of the output does not change an entry. The operator writes no other data."""
    torch = _torch_gpu()
    for nt, ns in [(37, 45), (257, 257), (1001, 197)]:
        func, args, kwargs = _matrix_call(family, *_matrix_inputs(family, "near", nt, ns))
        out = _call(func, *args, **kwargs)
        assert np.array_equal(out, _call(func, *args, **kwargs, layout="col_major"))
        for transposed in (False, True):
            space = torch.full((nt * ns + 64,), 7.0, dtype=torch.float64, device="cuda")
            part = space[32:-32].view(ns, nt).T if transposed else space[32:-32].view(nt, ns)
            _call(func, *args, **kwargs, out=part)
            assert np.array_equal(part.cpu().numpy(), out)
            part[:] = 7.0
            assert bool((space == 7.0).all())


@pytest.mark.parametrize("family", MATRIX_FAMILIES)
@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("nt, ns", [(60, 90), (200, 700)])
def test_matrix_with_special_values(family, value, nt, ns):
    """An operand that is not finite changes only its row or its column."""
    q, v, g, rc2, d, n = _matrix_inputs(family, "plain", nt, ns)
    g[70] = 1.0

    def bad(q, v, g, rc2, n):
        func, args, kwargs = _matrix_call(family, q, v, g, rc2, d, n)
        out = _call(func, *args, **kwargs)
        assert not np.isinf(out).any() or value == np.inf
        return ~np.isfinite(out).reshape(len(q), len(v), -1).all(axis=2)

    row, column = np.zeros((nt, ns), bool), np.zeros((nt, ns), bool)
    row[7], column[:, 70] = True, True
    x = q.copy()
    x[7, 1] = value
    assert np.array_equal(bad(x, v, g, rc2, n), row)
    x = v.copy()
    x[70, 0, 2] = value
    assert np.array_equal(bad(q, x, g, rc2, n), column)
    if not family.endswith("tensor"):
        x = n.copy()
        x[7, 0] = value
        assert np.array_equal(bad(q, v, g, rc2, x), row)
    if family.startswith("polyline"):
        x = g.copy()
        x[70] = value
        assert np.array_equal(bad(q, v, x, rc2, n), column)
    if np.isnan(value) and _has_rdna_kernels():
        # In the general kernels, a NaN core radius does not change all pairs.
        x = rc2.copy()
        x[70] = value
        assert np.array_equal(bad(q, v, g, x, n), column)


@pytest.mark.parametrize("family", ["polylines", "polyline_tensor"])
@pytest.mark.parametrize("kind", ["plain", "near", "long"])
@pytest.mark.parametrize("cores", [False, True])
def test_matrix_columns_with_many_polylines(family, kind, cores):
    """A column adds its polylines. One column has many of them, and some columns have none."""
    rng = np.random.default_rng(21)
    for nt, ns, n_cols in [(70, 260, 45), (257, 257, 70), (1001, 197, 130), (130, 1100, 1)]:
        q, v, g, rc2, d, n = _matrix_inputs(family, kind, nt, ns)
        column = np.where(rng.random(ns) < 0.5, 0, rng.integers(0, n_cols, size=ns))
        func, args, kwargs = _matrix_call(family, q, v, g, rc2, d, n)
        core = np.zeros((nt, ns))
        if cores:
            target, source = rng.integers(0, 3, size=nt), rng.integers(0, 3, size=ns)
            target_rc2 = rng.uniform(0.01, 0.05, size=nt)
            kwargs.update(use_cross_group=True, target_group=target, src_group=source, target_rc2=target_rc2)
            core = np.where(target[:, None] != source, target_rc2[:, None], 0.0)
        single = _call(func, *args, **kwargs)
        out = _call(func, *args, **kwargs, col_index=column, n_cols=n_cols)
        for i in np.unique(np.linspace(0, nt - 1, 16).astype(int)):
            assert _entry_errors(family, single[i], q[i], v, g, rc2 + core[i], d, n[i]).max() < SUM_LIMIT, (nt, ns, i)
            ref, _, size = _source_velocities(family, q[i], v, g, rc2 + core[i], d)
            total, scale = np.zeros((n_cols, 3), LD), np.zeros(n_cols, LD)
            np.add.at(total, column, ref)
            np.add.at(scale, column, size)
            if family == "polylines":
                total = (total * n[i].astype(LD)).sum(axis=1)
            err = np.abs(out[i] - total).reshape(n_cols, -1).max(axis=1)
            assert np.all(err <= SUM_LIMIT * scale), (nt, ns, i, float(err.max()))


@pytest.mark.parametrize("nt, ns", [(150, 45), (1500, 95)])
def test_matrix_parts(nt, ns):
    """Parts of the path, numbers of vertices, and one core for all sources."""
    rng = np.random.default_rng(13)
    q, n = rng.uniform(-2.0, 2.0, size=(nt, 3)), rng.normal(size=(nt, 3))
    d = rng.normal(size=(ns, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    n[11] = 0.0
    for n_verts in (2, 3, 7, 40):
        v = np.cumsum(rng.uniform(-0.5, 0.5, size=(ns, n_verts, 3)), axis=1)
        for flags in ({}, {"include_rays": False}, {"include_segments": False}):
            kwargs = {"ray_dir": d, "rc2": 0.01, **flags}
            matrix, tensor = ops.biot_savart_open_polyline_matrix, ops.biot_savart_open_polyline_tensor
            for func, args in [(matrix, (q, n, v)), (tensor, (q, v))]:
                out, cpu = _call(func, *args, **kwargs), func(*args, **kwargs)
                assert np.max(np.abs(out - cpu)) < 1e-12 * np.max(np.abs(cpu))
                assert np.array_equal(out, _call(func, *args, **{**kwargs, "rc2": np.full(ns, 0.01)}))
                assert np.array_equal(out, _call(func, *args, **kwargs, scale=np.ones(ns)))
                assert out.ndim == 3 or not np.any(out[11])
