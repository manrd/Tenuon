# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU parity of biot_savart_open_polyline_vjp against the CPU backend.

The GPU kernels give one thread to one source and split the sources into blocks and
waves (warps) of 32 lanes. These tests use enough sources for several blocks and chain
runs of different lengths, so the boundaries of waves and blocks meet chains.

The ROCm float64 kernels have two forms. A block takes 128 sources, or its four waves take the
same 32 sources and different targets. The launch selects the second form for a small problem
when the last block of 128 sources is not full. So the tests of special cases use a multiple of
128 sources and another number.
"""

import numpy as np
import pytest

import tenuon
from tenuon import ops

_INT_KEYS = ("src_group", "target_group", "target_id", "src_id", "target_edge", "edge_a", "edge_b",
             "col_index", "node_flags", "edge_ka", "edge_kb", "chain_next")
_CHAIN_KEYS = ("node_a", "node_b", "node_flags", "edge_ka", "edge_kb", "chain_end_a", "chain_end_b", "chain_next")


def _case(nt: int, ns: int, chained: bool, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    nc = max(4, ns // 4)
    seg_a = rng.uniform(-2.0, 2.0, size=(ns, 3))
    seg_b = seg_a + rng.uniform(-0.4, 0.4, size=(ns, 3))
    end_a = seg_a + np.array([0.4, 0.0, 0.0]) + 0.05 * rng.normal(size=(ns, 3))
    end_b = seg_b + np.array([0.4, 0.0, 0.0]) + 0.05 * rng.normal(size=(ns, 3))
    d = {
        "targets": rng.uniform(-2.0, 2.0, size=(nt, 3)), "target_vec": rng.normal(size=(nt, 3)),
        "seg_a": seg_a, "seg_b": seg_b, "end_a": end_a, "end_b": end_b,
        "ray_dir": np.broadcast_to(np.array([1.0, 0.0, 0.0]), (ns, 3)).copy(),
        "src_rc2": rng.uniform(5e-3, 5e-2, ns), "target_rc2": rng.uniform(5e-3, 5e-2, nt),
        "src_group": (np.arange(ns) % 2).astype(np.int64), "target_group": (np.arange(nt) % 2).astype(np.int64),
        "target_id": (np.arange(nt) % 5).astype(np.int64), "src_id": (np.arange(ns) % 5).astype(np.int64),
        "target_edge": (np.arange(nt) % 11).astype(np.int64),
        "edge_a": ((np.arange(ns) * 2) % 11).astype(np.int64), "edge_b": ((np.arange(ns) * 2 + 1) % 11).astype(np.int64),
        "weight": rng.normal(size=ns), "col_index": (np.arange(ns) % nc).astype(np.int64),
        "adj_matrix": rng.normal(size=(nt, nc)),
    }
    if chained:
        flags = (np.arange(ns) % 3 != 0).astype(np.int8)
        node_a = seg_a + 0.5 * (end_a - seg_a)
        node_b = seg_b + 0.5 * (end_b - seg_b)
        node_a[flags == 0] = end_a[flags == 0]
        node_b[flags == 0] = end_b[flags == 0]
        # Chain runs of 1 to 6 sources: chain_next[j] = 1 links source j to j + 1.
        nxt = np.zeros(ns, dtype=np.int8)
        j = 0
        run = 1
        while j < ns:
            last = min(ns, j + run) - 1
            nxt[j:last] = 1
            j = last + 1
            run = run % 6 + 1
        d.update({
            "node_a": node_a, "node_b": node_b, "node_flags": flags,
            "edge_ka": ((np.arange(ns) * 3) % 11).astype(np.int64), "edge_kb": ((np.arange(ns) * 3 + 2) % 11).astype(np.int64),
            "chain_end_a": end_a + np.array([0.3, 0.0, 0.0]), "chain_end_b": end_b + np.array([0.3, 0.0, 0.0]),
            "chain_next": nxt,
        })
    return d


def _call(x: dict):
    kw = {k: x[k] for k in _CHAIN_KEYS if k in x}
    return ops.biot_savart_open_polyline_vjp(
        x["targets"], x["target_vec"], x["seg_a"], x["seg_b"], x["end_a"], x["end_b"], x["ray_dir"], x["src_rc2"],
        target_rc2=x["target_rc2"], src_group=x["src_group"], target_group=x["target_group"],
        target_id=x["target_id"], src_id=x["src_id"], target_edge=x["target_edge"],
        edge_a=x["edge_a"], edge_b=x["edge_b"], weight=x["weight"], col_index=x["col_index"],
        adj_matrix=x["adj_matrix"], use_cross_group=True, **kw)


def _torch():
    if not ({"cuda", "rocm"} & set(tenuon.available_backends())):
        pytest.skip("No GPU backend (CUDA or ROCm) enabled in this build")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No PyTorch GPU device available")
    return torch


def _check(d: dict, tol: float = 1e-12, dtype: str = "float64", cpu: dict | None = None) -> None:
    """Compare two GPU calls with the CPU float64 result, relative to the largest value.

    The dictionary ``cpu`` replaces inputs of the CPU call.
    """
    torch = _torch()
    ref = _call(d | (cpu or {}))
    g = {}
    for k, v in d.items():
        t = torch.as_tensor(np.ascontiguousarray(v), device="cuda")
        g[k] = t if k in _INT_KEYS else t.to(getattr(torch, dtype))
    out1 = [t.cpu().numpy() for t in _call(g)]
    out2 = [t.cpu().numpy() for t in _call(g)]
    assert len(out1) == len(ref)
    for k, (r, a, b) in enumerate(zip(ref, out1, out2)):
        r = np.asarray(r, dtype=np.float64)
        assert np.all(np.isfinite(r)) and np.all(np.isfinite(a)), f"output {k} is not finite"
        scale = max(float(np.max(np.abs(r))), 1e-300)
        assert float(np.max(np.abs(a - r))) / scale <= tol, f"output {k}"
        assert np.array_equal(a, b), f"output {k} is not deterministic"


@pytest.mark.gpu
@pytest.mark.parametrize("chained", [False, True])
def test_gpu_vjp_matches_cpu_and_is_deterministic(chained):
    _check(_case(nt=173, ns=1531, chained=chained, seed=11 + int(chained)))


@pytest.mark.gpu
@pytest.mark.parametrize(
    "nt,ns", [(1, 1), (3, 33), (17, 129), (33, 160), (64, 64), (30, 130), (16, 257), (300, 40), (1001, 7), (130, 33)])
@pytest.mark.parametrize("chained", [False, True])
def test_gpu_vjp_partly_filled_blocks(nt, ns, chained):
    """Blocks and waves with no source or with few sources, and waves with few or no targets."""
    _check(_case(nt=nt, ns=ns, chained=chained, seed=nt + ns))


def _fill_free_memory_with_nan(torch) -> None:
    """Fill the free blocks of the PyTorch allocator. An output that an operator does not write is then NaN."""
    blocks = [torch.full((1 << 16,), float("nan"), dtype=torch.float64, device="cuda") for _ in range(16)]
    torch.cuda.synchronize()
    del blocks


@pytest.mark.gpu
@pytest.mark.parametrize("nt,ns", [(0, 12), (9, 0)])
@pytest.mark.parametrize("chained", [False, True])
def test_gpu_vjp_without_targets_or_sources(nt, ns, chained):
    """The gradients of an empty sum are zero."""
    torch = _torch()
    d = _case(nt=nt, ns=ns, chained=chained, seed=5)
    ref = _call(d)
    g = {k: torch.as_tensor(np.ascontiguousarray(v), device="cuda") for k, v in d.items()}
    _fill_free_memory_with_nan(torch)
    got = _call(g)
    for k, (r, a) in enumerate(zip(ref, got, strict=True)):
        assert np.array_equal(a.cpu().numpy(), r), f"output {k}"
        assert not np.any(r), f"output {k}"


@pytest.mark.gpu
@pytest.mark.parametrize("nt,ns", [(0, 12), (9, 0)])
def test_gpu_2d_proj_vjp_without_targets_or_sources(nt, ns):
    torch = _torch()
    args = (np.ones((nt, 3)), np.ones((nt, 3)), np.ones((ns, 3)), np.ones(ns), (1.0, 0.0, 0.0), np.ones(nt))
    ref = ops.biot_savart_2d_proj_vjp(*args, rc2=0.01)
    gargs = tuple(torch.from_numpy(a).to("cuda") if isinstance(a, np.ndarray) else a for a in args)
    _fill_free_memory_with_nan(torch)
    got = ops.biot_savart_2d_proj_vjp(*gargs, rc2=0.01)
    for k, (r, a) in enumerate(zip(ref, got, strict=True)):
        assert np.array_equal(a.cpu().numpy(), r), f"output {k}"
        assert not np.any(r), f"output {k}"


@pytest.mark.gpu
@pytest.mark.parametrize("ns", [640, 700])
def test_gpu_vjp_long_chains(ns):
    """Leg chains that cross waves of 32 lanes and blocks of 128 sources."""
    d = _case(nt=40, ns=ns, chained=True, seed=3)
    d["chain_next"][:] = 1
    d["chain_next"][[0, 95, 96, 420, ns - 1]] = 0
    _check(d, tol=2e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("ns", [256, 300])
@pytest.mark.parametrize("chained", [False, True])
def test_gpu_vjp_target_on_a_node(chained, ns):
    """Targets at the nodes of a path. The kernels switch to other forms for such legs."""
    d = _case(nt=64, ns=ns, chained=chained, seed=21)
    names = ["seg_a", "seg_b", "end_a", "end_b"]
    names += ["node_a", "node_b", "chain_end_a", "chain_end_b"] if chained else []
    for i, name in enumerate(names):
        for m, j in enumerate((5 + i, 40 + i, 130 + i, ns - 1 - i)):
            d["targets"][4 * i + m] = d[name][j]
    _check(d)


@pytest.mark.gpu
@pytest.mark.parametrize("ns", [256, 270])
@pytest.mark.parametrize("chained", [False, True])
def test_gpu_vjp_legs_without_length(chained, ns):
    """A leg between coincident nodes has no velocity and no gradient.

    The masks switch these legs off in the CPU call. The GPU call has no masks.
    """
    d = _case(nt=50, ns=ns, chained=chained, seed=22)
    masks = ["src_id", "edge_a", "edge_b"] + (["edge_ka", "edge_kb"] if chained else [])
    for k in masks:
        d[k][:] = 1
    d["target_id"][:] = 0
    d["target_edge"][:] = 0
    cpu = {k: d[k].copy() for k in masks}

    def join(first, name, other, mask):
        d[name][first::7] = d[other][first::7]
        cpu[mask][first::7] = 0

    join(0, "seg_b", "seg_a", "src_id")
    if chained:
        d["node_flags"][:] = 1
        join(1, "node_a", "seg_a", "edge_a")
        join(2, "node_b", "seg_b", "edge_b")
        join(3, "chain_end_a", "node_a", "edge_ka")
        join(4, "chain_end_b", "node_b", "edge_kb")
    else:
        join(1, "end_a", "seg_a", "edge_a")
        join(2, "end_b", "seg_b", "edge_b")
    _check(d, cpu=cpu)


@pytest.mark.gpu
@pytest.mark.parametrize("chained", [False, True])
@pytest.mark.parametrize("scale", [1.0, 2.0**-130, 2.0**110])
@pytest.mark.parametrize("ns", [200, 256])
def test_gpu_vjp_without_core_and_with_extreme_scales(chained, scale, ns):
    """No core radius, and lengths with squares outside the range of the compact forms."""
    d = _case(nt=48, ns=ns, chained=chained, seed=23)
    for k in ("targets", "seg_a", "seg_b", "end_a", "end_b", "node_a", "node_b", "chain_end_a", "chain_end_b"):
        if k in d:
            d[k] = d[k] * scale
    d["src_rc2"] = d["src_rc2"] * (0.0 if scale == 1.0 else scale * scale)
    d["target_rc2"] = d["target_rc2"] * (0.0 if scale == 1.0 else scale * scale)
    _check(d, tol=1e-11)


@pytest.mark.gpu
@pytest.mark.parametrize("chained", [False, True])
def test_gpu_vjp_float32(chained):
    _check(_case(nt=173, ns=1531, chained=chained, seed=31 + int(chained)), tol=1e-5, dtype="float32")


def _check_2d(nt: int, ns: int, *, groups=None, scalar_core=False, dtype="float64", scale=1.0, on_source=False) -> None:
    """Compare biot_savart_2d_proj_vjp on the GPU with the CPU backend in float64."""
    torch = _torch()
    rng = np.random.default_rng(1000 * nt + ns)
    axis = np.array([0.36, 0.48, 0.8])
    x = {
        "targets": rng.uniform(-2.0, 2.0, size=(nt, 3)) * scale, "normals": rng.normal(size=(nt, 3)),
        "sources": rng.uniform(-2.0, 2.0, size=(ns, 3)) * scale, "strength": rng.normal(size=ns),
        "adj_out": rng.normal(size=nt),
    }
    if on_source:
        k = min(nt, ns)
        x["targets"][:k] = x["sources"][:k]
    kw = {"rc2": 0.01 * scale**2 if scalar_core else rng.uniform(5e-3, 5e-2, ns) * scale**2}
    if groups is not None:
        kw.update(src_group=(np.arange(ns) % 3).astype(groups), target_group=(np.arange(nt) % 3).astype(groups),
                  target_rc2=rng.uniform(5e-3, 5e-2, nt) * scale**2, use_cross_group=True)
    if dtype == "float32":
        x = {k: v.astype(np.float32) for k, v in x.items()}
        kw = {k: v.astype(np.float32) if isinstance(v, np.ndarray) and v.dtype.kind == "f" else v for k, v in kw.items()}
    ref = ops.biot_savart_2d_proj_vjp(
        axis=axis, **{k: v.astype(np.float64) for k, v in x.items()},
        **{k: v.astype(np.float64) if isinstance(v, np.ndarray) and v.dtype.kind == "f" else v for k, v in kw.items()})
    gx = {k: torch.from_numpy(v).to("cuda") for k, v in x.items()}
    gkw = {k: torch.from_numpy(v).to("cuda") if isinstance(v, np.ndarray) else v for k, v in kw.items()}
    got = ops.biot_savart_2d_proj_vjp(axis=axis, **gx, **gkw)
    again = ops.biot_savart_2d_proj_vjp(axis=axis, **gx, **gkw)
    tol = 1e-12 if dtype == "float64" else 1e-5
    names = ("g_targets", "g_normals", "g_target_rc2", "g_sources", "g_weight", "g_src_rc2", "g_axis")
    for name, g, h, r in zip(names, got, again, ref, strict=True):
        assert torch.equal(g, h), f"{name}: two runs give different bits"
        err = np.max(np.abs(g.cpu().numpy().astype(np.float64) - r))
        assert err <= tol * max(np.max(np.abs(r)), np.finfo(np.float64).tiny), f"{name}: error {err:.2e}"


@pytest.mark.gpu
@pytest.mark.parametrize("nt,ns", [(1, 1), (5, 31), (32, 33), (33, 96), (63, 129), (160, 160), (97, 513), (700, 1100)])
@pytest.mark.parametrize("groups", [None, np.int32, np.int64])
def test_gpu_2d_proj_vjp_partly_filled_blocks(nt, ns, groups):
    _check_2d(nt, ns, groups=groups)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("scalar_core", [False, True])
@pytest.mark.parametrize("on_source", [False, True])
def test_gpu_2d_proj_vjp_core_and_dtype(dtype, scalar_core, on_source):
    _check_2d(161, 299, groups=np.int64, dtype=dtype, scalar_core=scalar_core, on_source=on_source)


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [2.0**-130, 2.0**-60, 2.0**110])
def test_gpu_2d_proj_vjp_extreme_scales(scale):
    _check_2d(40, 70, scale=scale)


@pytest.mark.gpu
def test_gpu_2d_proj_vjp_zero_distance_without_core_is_zero():
    """Coincident pairs with rc2 == 0 are skipped and give finite zero gradients on CPU and GPU."""
    torch = _torch()
    p = np.zeros((1, 3))
    n = np.array([[0.0, 0.0, 1.0]])
    one = np.ones(1)
    args = (p, n, p, one, (1.0, 0.0, 0.0), one)
    ref = ops.biot_savart_2d_proj_vjp(*args, rc2=0.0)
    got = ops.biot_savart_2d_proj_vjp(
        *(torch.from_numpy(a).to("cuda") if isinstance(a, np.ndarray) else a for a in args), rc2=0.0
    )
    for g, r in zip(got, ref, strict=True):
        gn = g.cpu().numpy()
        assert np.all(np.isfinite(r)) and np.all(np.isfinite(gn))
        assert np.all(r == 0.0) and np.all(gn == 0.0)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_gpu_vjp_collinear_interior_zero_core(dtype):
    """Target on a segment interior with rc2 == 0 gives finite gradients matching CPU."""
    ns = 4
    nt = 4
    # Use exact binary coordinates so every midpoint lies exactly on its segment in FP32 and FP64.
    seg_a = np.array([[0.0, 0.0, 0.0], [2.0, 0.5, 0.5], [0.5, 2.0, -0.5], [2.0, 2.5, 1.0]])
    seg_b = seg_a + np.array([[1.0, 0.0, 0.0], [1.0, 0.5, -0.5], [1.0, -0.5, 0.5], [1.0, 0.5, 0.5]])
    end_a = seg_a.copy()
    end_b = seg_b.copy()
    targets = 0.5 * (seg_a + seg_b)
    rng = np.random.default_rng(909)
    ray_dir = rng.normal(size=(ns, 3))
    ray_dir /= np.linalg.norm(ray_dir, axis=1, keepdims=True)
    d = {
        "targets": np.ascontiguousarray(targets),
        "target_vec": np.ascontiguousarray(rng.normal(size=(nt, 3))),
        "seg_a": np.ascontiguousarray(seg_a),
        "seg_b": np.ascontiguousarray(seg_b),
        "end_a": np.ascontiguousarray(end_a),
        "end_b": np.ascontiguousarray(end_b),
        "ray_dir": np.ascontiguousarray(ray_dir),
        "src_rc2": np.zeros(ns, dtype=np.float64),
        "target_rc2": np.zeros(nt, dtype=np.float64),
        "src_group": np.zeros(ns, dtype=np.int64),
        "target_group": np.zeros(nt, dtype=np.int64),
        "target_id": np.full(nt, -1, dtype=np.int64),
        "src_id": np.arange(ns, dtype=np.int64),
        "target_edge": np.zeros(nt, dtype=np.int64),
        "edge_a": np.zeros(ns, dtype=np.int64),
        "edge_b": np.zeros(ns, dtype=np.int64),
        "weight": np.ascontiguousarray(rng.normal(size=ns)),
        "col_index": np.arange(ns, dtype=np.int64),
        "adj_matrix": np.ascontiguousarray(rng.normal(size=(nt, ns))),
    }
    _check(d, tol=1e-12 if dtype == "float64" else 1e-5, dtype=dtype)


def _short_far_vjp_case(nt: int = 8, ns: int = 8, seed: int = 101) -> dict:
    """Short segments (length 1e-3) at distance 10.0 from targets."""
    rng = np.random.default_rng(seed)
    length = 1.0e-3
    dist = 10.0
    mid = rng.uniform(-0.5, 0.5, size=(ns, 3))
    u = rng.normal(size=(ns, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    seg_a = mid - 0.5 * length * u
    seg_b = mid + 0.5 * length * u
    # Collapse side legs onto endpoints so only the short segment and end rays contribute.
    end_a = seg_a.copy()
    end_b = seg_b.copy()
    t_dir = rng.normal(size=(nt, 3))
    t_dir /= np.linalg.norm(t_dir, axis=1, keepdims=True)
    targets = np.mean(mid, axis=0, keepdims=True) + dist * t_dir
    ray_dir = np.tile(np.array([1.0, 0.0, 0.0]), (ns, 1))
    return {
        "targets": np.ascontiguousarray(targets),
        "target_vec": np.ascontiguousarray(rng.normal(size=(nt, 3))),
        "seg_a": np.ascontiguousarray(seg_a),
        "seg_b": np.ascontiguousarray(seg_b),
        "end_a": np.ascontiguousarray(end_a),
        "end_b": np.ascontiguousarray(end_b),
        "ray_dir": np.ascontiguousarray(ray_dir),
        "src_rc2": np.full(ns, 1.0e-8, dtype=np.float64),
        "target_rc2": np.zeros(nt, dtype=np.float64),
        "src_group": np.zeros(ns, dtype=np.int64),
        "target_group": np.zeros(nt, dtype=np.int64),
        "target_id": np.full(nt, -1, dtype=np.int64),
        "src_id": np.arange(ns, dtype=np.int64),
        "target_edge": np.zeros(nt, dtype=np.int64),
        "edge_a": np.zeros(ns, dtype=np.int64),
        "edge_b": np.zeros(ns, dtype=np.int64),
        "weight": np.ascontiguousarray(rng.normal(size=ns)),
        "col_index": np.arange(ns, dtype=np.int64),
        "adj_matrix": np.ascontiguousarray(rng.normal(size=(nt, ns))),
    }


@pytest.mark.gpu
@pytest.mark.parametrize("dtype,tol", [("float64", 1e-11), ("float32", 5e-4)])
def test_gpu_vjp_short_far_segments(dtype, tol):
    """Short far segments match CPU and central finite differences on GPU."""
    d = _short_far_vjp_case(nt=8, ns=8, seed=101)
    _check(d, tol=tol, dtype=dtype)
    if dtype == "float64":
        ref = _call(d)
        eps = 1.0e-4
        adj = d["adj_matrix"]

        def loss(x: dict) -> float:
            mat = ops.biot_savart_open_polyline_masked_forward(
                x["targets"], x["seg_a"], x["seg_b"], x["end_a"], x["end_b"],
                x["ray_dir"], x["src_rc2"], target_vec=x["target_vec"], target_rc2=x["target_rc2"],
                src_group=x["src_group"], target_group=x["target_group"],
                target_id=x["target_id"], src_id=x["src_id"],
                target_edge=x["target_edge"], edge_a=x["edge_a"], edge_b=x["edge_b"],
                weight=x["weight"], col_index=x["col_index"], n_cols=adj.shape[1],
                use_cross_group=True, matrix_mode=True,
            )
            return float(np.sum(mat * adj))

        for name, out_idx, idx, fd_tol in (
            ("targets", 0, (0, 1), 1.0e-6),
            ("seg_a", 3, (0, 2), 1.0e-9),
            ("seg_b", 4, (0, 0), 1.0e-9),
        ):
            xp = dict(d)
            xm = dict(d)
            ap = d[name].copy()
            am = d[name].copy()
            ap[idx] += eps
            am[idx] -= eps
            xp[name] = ap
            xm[name] = am
            fd = (loss(xp) - loss(xm)) / (2.0 * eps)
            got = float(ref[out_idx][idx])
            scale = max(abs(fd), abs(got), 1.0e-12)
            assert abs(got - fd) / scale <= fd_tol, f"{name}[{idx}]: got={got}, fd={fd}"
