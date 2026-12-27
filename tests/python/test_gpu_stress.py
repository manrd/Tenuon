# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU determinism and multi-stream stress tests (CUDA or ROCm through PyTorch).

* Every deterministic GPU operator gives bitwise identical results in 50 repeated calls.
* The same operators, launched on two PyTorch streams in an interleaved order, give
  bitwise identical results to serial calls on the default stream.
* Inputs produced on a non-default PyTorch stream are consumed in the correct order
  when the same stream is given to the operator.
* The same three checks for all operator families in both precisions, and calls from
  threads that end, so that the pool holds memory blocks of streams that do not exist.
"""

import threading

import numpy as np
import pytest

import tenuon
from tenuon import ops

N_REPEAT = 50


def _torch_gpu():
    if not ({"cuda", "rocm"} & set(tenuon.available_backends())):
        pytest.skip("No GPU backend (CUDA or ROCm) enabled in this build")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No PyTorch GPU device available")
    return torch


def _make_cases(torch, seed: int):
    """Return a list of (name, callable(stream)) GPU operator cases on fresh inputs."""
    rng = np.random.default_rng(seed)
    dev = "cuda"
    nt, ns, n_p = 333, 257, 97

    def t(a, dtype=torch.float64):
        return torch.as_tensor(np.ascontiguousarray(a), device=dev, dtype=dtype)

    tgt = rng.uniform(-1.5, 1.5, size=(nt, 3))
    nrm = rng.normal(size=(nt, 3))
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    seg_a = rng.uniform(-1.5, 1.5, size=(ns, 3))
    seg_b = seg_a + rng.uniform(-0.3, 0.3, size=(ns, 3))
    gam = rng.uniform(-1.0, 1.0, size=(ns,))
    verts = rng.uniform(-1.5, 1.5, size=(ns, 3, 3))
    ray = rng.normal(size=(ns, 3))
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    rc2 = rng.uniform(1e-3, 1e-2, size=(ns,))

    centers = rng.uniform(-1.0, 1.0, size=(n_p, 3))
    corners = np.empty((n_p, 4, 3))
    for k in range(n_p):
        c = centers[k]
        w = 0.2 + 0.05 * (k % 3)
        corners[k] = [c, c + [w, 0, 0], c + [w, w, 0.02], c + [0, w, 0.02]]

    th = np.linspace(0.0, 2.0 * np.pi, 66)
    s2a = np.column_stack([0.5 * (1 + np.cos(th[:-1])), 0.4 + 0.15 * np.sin(th[:-1])])
    s2b = np.column_stack([0.5 * (1 + np.cos(th[1:])), 0.4 + 0.15 * np.sin(th[1:])])
    t2d = np.column_stack([rng.uniform(-0.8, 1.8, nt), rng.uniform(0.7, 2.5, nt)])
    st1 = rng.standard_normal(65)
    st2 = rng.standard_normal(65)

    ls_src = rng.uniform(-1.5, 1.5, size=(ns, 3))
    ls_tgt = rng.uniform(-2.0, 2.0, size=(nt, 3))
    ls_tgt[:, 2] += 2.5
    mono = rng.normal(size=(ns,))
    dip = rng.normal(size=(ns, 3))

    g = {
        "tgt": t(tgt), "nrm": t(nrm), "seg_a": t(seg_a), "seg_b": t(seg_b), "gam": t(gam),
        "verts": t(verts), "ray": t(ray), "rc2": t(rc2),
        "tgt32": t(tgt, torch.float32), "nrm32": t(nrm, torch.float32), "verts32": t(verts, torch.float32),
        "ray32": t(ray, torch.float32), "rc232": t(rc2, torch.float32),
        "corners": t(corners), "t2d": t(t2d), "s2a": t(s2a), "s2b": t(s2b), "st1": t(st1), "st2": t(st2),
        "ls_src": t(ls_src), "ls_tgt": t(ls_tgt), "mono": t(mono), "dip": t(dip),
    }
    geom = ops.precompute_polygons_3d(g["corners"])

    cases = [
        ("segment_eval_f64", lambda s: ops.biot_savart_segment_eval(
            g["tgt"], g["seg_a"], g["seg_b"], g["gam"], 0.01, stream=s)),
        ("open_polyline_matrix_f64", lambda s: ops.biot_savart_open_polyline_matrix(
            g["tgt"], g["nrm"], g["verts"], ray_dir=g["ray"], rc2=g["rc2"], stream=s)),
        ("open_polyline_matrix_f32", lambda s: ops.biot_savart_open_polyline_matrix(
            g["tgt32"], g["nrm32"], g["verts32"], ray_dir=g["ray32"], rc2=g["rc232"], stream=s)),
        ("open_polyline_eval_f64", lambda s: ops.biot_savart_open_polyline_eval(
            g["tgt"], g["verts"], ray_dir=g["ray"], strength=g["gam"], rc2=g["rc2"], stream=s)),
        ("polygon_matrices_f64", lambda s: torch.stack(ops.laplace_polygon_matrices(
            g["tgt"], geom, far_field_ratio=4.0, stream=s))),
        ("polygon_velocity_double_f64", lambda s: ops.laplace_polygon_velocity_double(
            g["tgt"], geom, stream=s)),
        ("panel2d_velocity_eval_f64", lambda s: ops.laplace_2d_segment_velocity_eval(
            g["t2d"], g["s2a"], g["s2b"], g["st1"], g["st2"], stream=s)),
        ("line_singularity_f64", lambda s: ops.laplace_line_singularity_eval(
            g["ls_tgt"], g["ls_src"], g["mono"], g["dip"], stream=s)),
    ]
    return cases


def test_gpu_operators_are_bitwise_deterministic():
    torch = _torch_gpu()
    for name, fn in _make_cases(torch, 11):
        ref = fn(None).clone()
        torch.cuda.synchronize()
        for _ in range(N_REPEAT):
            out = fn(None)
            torch.cuda.synchronize()
            assert torch.equal(out, ref), f"{name}: result changed between repeated calls"


def test_gpu_two_stream_stress_matches_serial():
    torch = _torch_gpu()
    cases_a = _make_cases(torch, 21)
    cases_b = _make_cases(torch, 22)
    serial_a = [fn(None).clone() for _, fn in cases_a]
    serial_b = [fn(None).clone() for _, fn in cases_b]
    torch.cuda.synchronize()

    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    # Inputs were written on the default stream. Make both side streams wait for it.
    s1.wait_stream(torch.cuda.current_stream())
    s2.wait_stream(torch.cuda.current_stream())
    for _round in range(5):
        outs_a = []
        outs_b = []
        for (name, fa), (_, fb) in zip(cases_a, cases_b):
            with torch.cuda.stream(s1):
                outs_a.append((name, fa(s1)))
            with torch.cuda.stream(s2):
                outs_b.append((name, fb(s2)))
        torch.cuda.synchronize()
        for (name, out), ref in zip(outs_a, serial_a):
            assert torch.equal(out, ref), f"{name}: stream 1 result differs from serial result"
        for (name, out), ref in zip(outs_b, serial_b):
            assert torch.equal(out, ref), f"{name}: stream 2 result differs from serial result"


def test_gpu_consumes_input_from_non_default_torch_stream():
    torch = _torch_gpu()
    side = torch.cuda.Stream()
    n = 1 << 20
    x_ref = torch.linspace(-1.0, 2.0, n, dtype=torch.float64, device="cuda")
    y_ref = torch.linspace(0.5, -1.5, n, dtype=torch.float64, device="cuda")
    # Serial reference on the default stream (the kernel uses one FMA per element,
    # so the PyTorch expression 2.5 * x - 0.75 * y can differ in the last bit).
    expect = y_ref.clone()
    ops.axpby(2.5, x_ref, -0.75, expect)
    torch.cuda.synchronize()
    assert torch.allclose(expect, 2.5 * x_ref - 0.75 * y_ref, rtol=1e-15, atol=1e-15)
    for _ in range(10):
        with torch.cuda.stream(side):
            # Long producer chain on the side stream. The operator must run after it.
            x = x_ref.clone()
            y = y_ref.clone()
            for _k in range(20):
                y.mul_(1.0)
            ops.axpby(2.5, x, -0.75, y, stream=side)
        side.synchronize()
        assert torch.equal(y, expect)


def test_gpu_steady_loop_does_not_reallocate():
    """Repeated calls with scratch memory reuse pool blocks (no new driver allocations)."""
    torch = _torch_gpu()
    if tenuon.gpu_allocator() != "pool":
        pytest.skip("GPU allocator is not the Tenuon pool")
    cases = dict(_make_cases(torch, 31))
    fn = cases["polygon_matrices_f64"]
    for _ in range(3):
        fn(None)
    torch.cuda.synchronize()
    before = tenuon.gpu_pool_stats()
    for _ in range(20):
        fn(None)
    torch.cuda.synchronize()
    after = tenuon.gpu_pool_stats()
    assert after["driver_allocations"] == before["driver_allocations"]


# --------------------------------------------------------------------------
# All operator families
# --------------------------------------------------------------------------
_VJP_CHAIN = ("node_a", "node_b", "node_flags", "edge_ka", "edge_kb", "chain_end_a", "chain_end_b", "chain_next")
_VJP_MASKS = ("src_group", "target_group", "target_id", "src_id", "target_edge", "edge_a", "edge_b")


def _family_inputs(torch, seed: int, dtype: str, nt: int, ns: int) -> dict:
    """Return the device inputs of all families: real arrays in *dtype* and integer arrays."""
    rng = np.random.default_rng(seed)
    real = getattr(torch, dtype)

    def unit(a):
        return a / np.linalg.norm(a, axis=-1, keepdims=True)

    n_dense, n_blocks, batch = 150, 21, 3
    edges = rng.uniform(-0.3, 0.3, size=(ns, 3, 3))
    verts = rng.uniform(-1.5, 1.5, size=(ns, 1, 3)) + np.cumsum(edges, axis=1)
    origin = rng.uniform(-1.0, 1.0, size=(ns, 3))
    square = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.2, 0.2, 0.02], [0.0, 0.2, 0.02]])
    angle = np.linspace(0.0, 2.0 * np.pi, ns + 1)
    ring = np.column_stack([0.5 * (1 + np.cos(angle)), 0.4 + 0.15 * np.sin(angle)])
    jac = 0.05 * rng.standard_normal((batch, 3 * n_blocks, 3 * n_blocks)) + 6.0 * np.eye(3 * n_blocks)
    side_a, side_b = verts[:, 1] + [0.4, 0.0, 0.0], verts[:, 2] + [0.4, 0.0, 0.0]
    x = {
        "tgt": rng.uniform(-1.5, 1.5, size=(nt, 3)), "nrm": unit(rng.normal(size=(nt, 3))),
        "verts": verts, "seg_a": verts[:, 0], "seg_b": verts[:, 1], "ray": unit(rng.normal(size=(ns, 3))),
        "gam": rng.uniform(-1.0, 1.0, ns), "rc": rng.uniform(0.02, 0.1, ns), "rc2": rng.uniform(1e-3, 1e-2, ns),
        "target_rc2": rng.uniform(1e-3, 1e-2, nt), "direction": np.array([1.0, 0.0, 0.0]),
        "rays": unit(rng.normal(size=(batch, 3))), "gams": rng.uniform(-1.0, 1.0, (batch, ns)),
        "corners": origin[:, None] + square, "corners_b": origin[:, None] * [1.0, -1.0, 1.0] + square,
        "side_nodes": origin[:, None, None] + rng.uniform(0.0, 0.2, size=(ns, 2, 2, 3)),
        "plane_t": np.column_stack([rng.uniform(-0.8, 1.8, nt), rng.uniform(0.7, 2.5, nt)]),
        "plane_a": ring[:-1], "plane_b": ring[1:], "st1": rng.standard_normal(ns), "st2": rng.standard_normal(ns),
        "dip": rng.normal(size=(ns, 3)), "a": rng.standard_normal((nt, ns)), "b": rng.standard_normal((nt, ns)),
        "v1": rng.normal(size=(nt, 3)), "v2": rng.normal(size=(nt, 3)),
        "jac": jac, "rhs": rng.standard_normal((batch, 3 * n_blocks)), "x1": rng.standard_normal((batch, n_blocks)),
        "ju": rng.standard_normal((batch, 3 * n_blocks, n_blocks)), "mat_m": rng.standard_normal((batch, n_blocks, n_blocks)),
        "lu": rng.standard_normal((batch, n_dense, n_dense)) / 12.0 + 4.0 * np.eye(n_dense),
        "lu_b": rng.standard_normal((batch, n_dense, 3)),
        # Inputs of the masked sums and of their gradients.
        "end_a": side_a, "end_b": side_b, "node_a": 0.5 * (verts[:, 1] + side_a), "node_b": 0.5 * (verts[:, 2] + side_b),
        "chain_end_a": side_a + [0.3, 0.0, 0.0], "chain_end_b": side_b + [0.3, 0.0, 0.0],
        "adj_2d": rng.normal(size=(nt,)), "adj_matrix": rng.normal(size=(nt, 40)),
    }
    k, m = np.arange(ns), np.arange(nt)
    parents = np.full((batch, n_blocks, 2), -1)
    parents[:, 1:, 0], parents[:, 2:, 1] = np.arange(n_blocks - 1), np.arange(n_blocks - 2)
    ints = {
        "src_group": k % 2, "target_group": m % 2, "col": k % 40, "path_index": k % (ns // 2),
        "side_counts": np.column_stack([k % 3, (k + 1) % 3]), "order": np.tile(np.arange(n_blocks), (batch, 1)),
        "parents": parents, "target_id": m % 5, "src_id": k % 5, "target_edge": m % 11, "edge_a": (2 * k) % 11,
        "edge_b": (2 * k + 1) % 11, "edge_ka": (3 * k) % 11, "edge_kb": (3 * k + 2) % 11,
    }
    flags = {"node_flags": k % 3 != 0, "chain_next": (k % 4 != 3) & (k < ns - 1)}
    g = {key: torch.as_tensor(np.ascontiguousarray(v), device="cuda", dtype=real) for key, v in x.items()}
    g |= {key: torch.as_tensor(np.ascontiguousarray(v, dtype=np.int64), device="cuda") for key, v in ints.items()}
    g |= {key: torch.as_tensor(np.ascontiguousarray(v, dtype=np.int8), device="cuda") for key, v in flags.items()}
    return g


def _family_cases(torch, seed: int, dtype: str, nt: int = 333, ns: int = 260) -> dict:
    """Return name -> callable(stream) for each GPU operator family. The outputs are tensors or tuples."""
    g = _family_inputs(torch, seed, dtype, nt, ns)
    wide = _family_inputs(torch, seed, "float64", nt, ns)
    t, n, v, rc2 = g["tgt"], g["nrm"], g["verts"], g["rc2"]
    axis = (1.0, 0.0, 0.0)
    groups = {key: g[key] for key in ("src_group", "target_group", "target_rc2")} | {"use_cross_group": True}
    wide_groups = groups | {"target_rc2": wide["target_rc2"]}
    line = {"ray_dir": g["ray"], "rc2": rc2}
    wide_line = {"ray_dir": wide["ray"], "rc2": wide["rc2"]}
    cols = {"col_index": g["col"], "n_cols": 40}
    proj = (t, n, g["seg_a"], g["gam"], axis)
    seg = (g["seg_a"], g["seg_b"])
    plane = (g["plane_t"], g["plane_a"], g["plane_b"])
    masks = {key: g[key] for key in _VJP_MASKS} | {"target_rc2": g["target_rc2"], "weight": g["gam"], "use_cross_group": True}
    chain = {key: g[key] for key in _VJP_CHAIN}
    parts = (g["seg_a"], g["seg_b"], g["end_a"], g["end_b"], g["ray"], rc2)
    geom, geom_b = ops.precompute_polygons_3d(wide["corners"]), ops.precompute_polygons_3d(wide["corners_b"])
    pt, far = wide["tgt"], {"far_field_ratio": 4.0}
    blocks = (g["jac"], g["rhs"], g["order"], g["parents"])

    def in_place(fn, *arrays):
        """Call *fn* on copies of the arrays that it changes, and return the copies."""
        work = [a.clone() for a in arrays]
        fn(*work)
        return tuple(work)

    def column_major(a):
        """Return a copy whose last two axes are in column-major order."""
        return a.transpose(-2, -1).clone(memory_format=torch.contiguous_format).transpose(-2, -1)

    def lu(s, trans, mixed):
        a, b = column_major(g["lu"][0]), column_major(g["lu_b"][0])
        solver = ops.DenseLU(dtype, mixed_precision=mixed)
        # DenseLU takes only Tenuon streams.
        backend = "rocm" if tenuon.rocm_compiled() else "cuda"
        own = None if s is None else tenuon.Stream.from_raw_handle(int(s.cuda_stream), backend)
        solver.factorize(a, stream=own)
        solver.solve(b, stream=own, trans=trans)
        return b

    def eliminate(s):
        a, b, bad, pivots, scale = ops.block3_schur_reduce(*blocks, stream=s)
        replay = ops.block3_schur_rhs_reduce(*blocks, b, bad, pivots, scale, stream=s)
        return a, b, bad, pivots, scale, replay, ops.block3_schur_recover(a, b, g["x1"], bad, stream=s)

    cases = {
        "segment_eval": lambda s: ops.biot_savart_segment_eval(t, *seg, g["gam"], g["rc"], stream=s),
        "segment_eval_cutoff": lambda s: ops.biot_savart_segment_eval(
            t, *seg, g["gam"], g["rc"], regularization="cutoff", stream=s),
        "segment_matrix": lambda s: ops.biot_savart_segment_matrix(t, n, *seg, g["rc"], stream=s),
        "segment_matrix_cutoff": lambda s: ops.biot_savart_segment_matrix(
            t, n, *seg, g["rc"], regularization="cutoff", stream=s),
        "ray_eval": lambda s: ops.biot_savart_ray_eval(t, g["seg_a"], g["ray"], g["gam"], g["rc"], stream=s),
        "ray_matrix": lambda s: ops.biot_savart_ray_matrix(t, n, g["seg_a"], g["ray"], g["rc"], stream=s),
        "polyline_eval": lambda s: ops.biot_savart_open_polyline_eval(
            t, v, strength=g["gam"], **line, **groups, stream=s),
        "polyline_eval_plain": lambda s: ops.biot_savart_open_polyline_eval(t, v, strength=g["gam"], **line, stream=s),
        "polyline_matrix": lambda s: ops.biot_savart_open_polyline_matrix(t, n, v, **line, stream=s),
        "polyline_matrix_columns": lambda s: ops.biot_savart_open_polyline_matrix(
            t, n, v, scale=g["gam"], **line, **cols, **groups, stream=s),
        "polyline_tensor": lambda s: ops.biot_savart_open_polyline_tensor(
            t, v, scale=g["gam"], **line, **groups, stream=s),
        "polyline_tensor_columns": lambda s: ops.biot_savart_open_polyline_tensor(
            t, v, scale=g["gam"], **line, **cols, **groups, stream=s),
        "projected": lambda s: ops.biot_savart_2d_proj(*proj, rc2, **groups, stream=s),
        "polyline_eval_batch": lambda s: ops.biot_savart_open_polyline_eval_batch(
            t, v, g["rays"], g["gams"], rc2=rc2, stream=s),
        "polyline_matrix_batch": lambda s: ops.biot_savart_open_polyline_matrix_batch(
            t, n, v, g["rays"], rc2=rc2, stream=s),
        "polyline_tensor_batch": lambda s: ops.biot_savart_open_polyline_tensor_batch(t, v, g["rays"], rc2=rc2, stream=s),
        "projected_batch": lambda s: ops.biot_savart_2d_proj_batch(t, n, g["seg_a"], g["gams"], g["rays"], rc2=rc2, stream=s),
        "loop_eval": lambda s: ops.biot_savart_closed_loop_eval(t, g["corners"], weight=g["gam"], rc2=rc2, stream=s),
        "loop_eval_side_nodes": lambda s: ops.biot_savart_closed_loop_eval(
            t, g["corners"], side_nodes=g["side_nodes"], side_counts=g["side_counts"], weight=g["gam"], rc2=rc2, stream=s),
        "loop_normal_eval": lambda s: ops.biot_savart_closed_loop_normal_eval(
            t, n, g["corners"], weight=g["gam"], rc2=rc2, stream=s),
        "loop_matrix": lambda s: ops.biot_savart_closed_loop_matrix(t, n, g["corners"], rc2=rc2, stream=s),
        "loop_tensor": lambda s: ops.biot_savart_closed_loop_tensor(t, g["corners"], rc2=rc2, stream=s),
        "path_difference_eval": lambda s: ops.biot_savart_polyline_diff_eval(
            t, v, g["path_index"], g["direction"], weight=g["gam"], rc2=rc2, **groups, stream=s),
        "path_difference_tensor": lambda s: ops.biot_savart_polyline_diff_tensor(
            t, v, g["path_index"], g["direction"], rc2=rc2, **groups, stream=s),
        "masked_eval": lambda s: ops.biot_savart_open_polyline_masked_forward(t, *parts, **masks, stream=s),
        "masked_matrix": lambda s: ops.biot_savart_open_polyline_masked_forward(
            t, *parts, target_vec=n, matrix_mode=True, **masks, **chain, **cols, stream=s),
        "gradients": lambda s: ops.biot_savart_open_polyline_vjp(
            t, n, *parts, **masks, col_index=g["col"], adj_matrix=g["adj_matrix"], stream=s),
        "gradients_chained": lambda s: ops.biot_savart_open_polyline_vjp(
            t, n, *parts, **masks, **chain, col_index=g["col"], adj_matrix=g["adj_matrix"], stream=s),
        "projected_gradients": lambda s: ops.biot_savart_2d_proj_vjp(*proj, g["adj_2d"], rc2=rc2, **groups, stream=s),
        "line_singularity": lambda s: ops.laplace_line_singularity_eval(
            t + 2.5, g["seg_a"], g["gam"], g["dip"], stream=s),
        "plane_stream_linear": lambda s: ops.laplace_2d_segment_stream_linear(*plane, stream=s),
        "plane_stream_const": lambda s: ops.laplace_2d_segment_stream_const(*plane, stream=s),
        "plane_velocity_linear": lambda s: ops.laplace_2d_segment_velocity_linear(*plane, stream=s),
        "plane_velocity_const": lambda s: ops.laplace_2d_segment_velocity_const(*plane, stream=s),
        "plane_velocity_eval": lambda s: ops.laplace_2d_segment_velocity_eval(*plane, g["st1"], g["st2"], stream=s),
        "polygon_matrices": lambda s: ops.laplace_polygon_matrices(pt, geom, out_dtype=dtype, **far, stream=s),
        "polygon_pair_system": lambda s: ops.laplace_polygon_pair_system(
            pt, geom, geom_b, -1.0, wide["gam"], out_dtype=dtype, **far, stream=s),
        "polygon_double_sets": lambda s: ops.laplace_polygon_double_sets(
            pt, [geom, geom_b], out_dtype=dtype, **far, stream=s),
        "polygon_velocity_single": lambda s: ops.laplace_polygon_velocity_single(
            pt, geom, out_dtype=dtype, **far, stream=s),
        "polygon_velocity_double": lambda s: ops.laplace_polygon_velocity_double(
            pt, geom, out_dtype=dtype, **far, stream=s),
        "matrix_copy": lambda s: ops.matrix_copy_layout(g["a"], stream=s),
        "matrix_add": lambda s: ops.matrix_add_layout(g["a"], g["b"], stream=s),
        "axpby": lambda s: in_place(lambda y: ops.axpby(2.5, g["a"], -0.75, y, stream=s), g["b"]),
        "axpbypcz": lambda s: ops.axpbypcz(1.1, g["a"][0], -0.7, g["b"][0], 0.3, g["a"][1], 2.0, stream=s),
        "fused_update": lambda s: in_place(
            lambda y: ops.fused_update_vec3(y, 0.5, g["v1"], -0.25, g["v2"], (0.1, 0.2, 0.3), stream=s), t),
        "block_elimination": eliminate,
        "chain_update": lambda s: in_place(lambda j: ops.sparse_dense_chain_update(
            j, g["ju"], g["x1"], g["x1"] + 1.0, g["mat_m"], stream=s), g["jac"]),
        "residual_check": lambda s: ops.linear_residual_check(g["jac"], g["rhs"], g["rhs"] / 6.0, stream=s),
        "lu": lambda s: lu(s, False, False),
        "lu_transposed": lambda s: lu(s, True, False),
        "lu_batch": lambda s: ops.dense_lu_batch_solve(column_major(g["lu"]), column_major(g["lu_b"]), stream=s),
    }
    if dtype == "float32":
        wide_proj = (wide["tgt"], wide["nrm"], wide["seg_a"], wide["gam"], axis)
        f32, f64 = {"out_dtype": "float32"}, {"accumulate": "float64"}
        cases |= {
            "segment_eval_acc64": lambda s: ops.biot_savart_segment_eval(t, *seg, g["gam"], g["rc"], **f64, stream=s),
            "polyline_eval_acc64": lambda s: ops.biot_savart_open_polyline_eval(
                t, v, strength=g["gam"], **line, **groups, **f64, stream=s),
            "projected_acc64": lambda s: ops.biot_savart_2d_proj(*proj, rc2, **groups, **f64, stream=s),
            "polyline_eval_mixed": lambda s: ops.biot_savart_open_polyline_eval(
                pt, wide["verts"], strength=wide["gam"], **wide_line, **wide_groups, **f32, stream=s),
            "polyline_matrix_mixed": lambda s: ops.biot_savart_open_polyline_matrix(
                pt, wide["nrm"], wide["verts"], **wide_line, **cols, **wide_groups, **f32, stream=s),
            "polyline_tensor_mixed": lambda s: ops.biot_savart_open_polyline_tensor(
                pt, wide["verts"], **wide_line, **wide_groups, **f32, stream=s),
            "projected_mixed": lambda s: ops.biot_savart_2d_proj(
                *wide_proj, wide["rc2"], **wide_groups, **f32, stream=s),
        }
    else:
        cases |= {
            "lu_mixed_precision": lambda s: lu(s, False, True),
            "polygon_eval": lambda s: ops.laplace_polygon_eval(pt, geom, g["gam"], g["st1"], **far, stream=s),
            "polygon_single_product": lambda s: ops.laplace_polygon_single_matvec(
                pt, geom, g["dip"], **far, stream=s),
            "polygon_double_product": lambda s: ops.laplace_polygon_double_matvec(
                pt, geom, g["dip"], **far, stream=s),
            "polygon_pair_product": lambda s: ops.laplace_polygon_pair_matvec(
                pt, geom, geom_b, -1.0, g["dip"], **far, stream=s),
        }
    return cases


def _bits(torch, out) -> list:
    """Return the raw bits of all outputs as integer tensors."""
    outs = [o for o in (out if isinstance(out, (tuple, list)) else (out,)) if o is not None]
    kinds = {8: torch.int64, 4: torch.int32, 1: torch.uint8}
    return [o.reshape(-1).contiguous().view(kinds[o.element_size()]).clone() for o in outs]


def _differences(torch, got: list, ref: list):
    """Return the number of different values as a GPU tensor. This function does not wait for the GPU."""
    assert len(got) == len(ref)
    return sum(torch.count_nonzero(a != b) for a, b in zip(got, ref, strict=True))


def _not_zero(torch, counts: list) -> list:
    """Return the names of the counts that are not zero. counts holds pairs of a name and a GPU tensor.

    The tests wait for the GPU here and not after each call. One wait can take 30 ms on Windows.
    """
    values = torch.stack([c for _, c in counts]).tolist()
    return sorted({name for (name, _), value in zip(counts, values, strict=True) if value})


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_gpu_families_are_bitwise_deterministic(dtype):
    """50 calls of each operator family give the same bits, and the values are finite."""
    torch = _torch_gpu()
    not_finite, changed = [], []
    for name, fn in _family_cases(torch, 41, dtype).items():
        first = fn(None)
        for o in first if isinstance(first, (tuple, list)) else (first,):
            if o is not None and o.is_floating_point():
                not_finite.append((name, torch.count_nonzero(~torch.isfinite(o))))
        ref = _bits(torch, first)
        changed.append((name, sum(_differences(torch, _bits(torch, fn(None)), ref) for _ in range(N_REPEAT))))
    assert not _not_zero(torch, not_finite)
    assert not _not_zero(torch, changed)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_gpu_families_on_two_streams_match_serial(dtype):
    """Interleaved calls on two streams give the bits of the serial calls."""
    torch = _torch_gpu()
    sets = [_family_cases(torch, seed, dtype) for seed in (51, 52)]
    serial = [{name: _bits(torch, fn(None)) for name, fn in cases.items()} for cases in sets]
    torch.cuda.synchronize()
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    changed = []
    for _ in range(3):
        outs = [{}, {}]
        for name in sets[0]:
            for k, s in enumerate(streams):
                with torch.cuda.stream(s):
                    outs[k][name] = _bits(torch, sets[k][name](s))
        torch.cuda.synchronize()
        # The comparisons run on the default stream. They must finish before the next round,
        # because PyTorch then gives the memory of *outs* to new tensors of the two streams.
        changed += _not_zero(torch, [(name, _differences(torch, outs[k][name], serial[k][name]))
                                     for k in range(2) for name in sets[0]])
    assert not changed


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_gpu_families_in_threads_that_end(dtype):
    """Each thread uses its own cached stream, which ends with the thread.

    The memory pool keeps the blocks of these streams. Later threads and the main thread
    must get correct memory from the pool.
    """
    torch = _torch_gpu()
    cases = _family_cases(torch, 61, dtype)
    serial = {name: _bits(torch, fn(None)) for name, fn in cases.items()}
    torch.cuda.synchronize()
    counts, errors = [], []

    def work(offset: int) -> None:
        try:
            names = list(cases)
            for name in names[offset:] + names[:offset]:
                counts.append((name, _differences(torch, _bits(torch, cases[name](None)), serial[name])))
        except Exception as error:  # the main thread reports it
            errors.append(repr(error))

    for round_ in range(3):
        threads = [threading.Thread(target=work, args=(7 * k + round_,)) for k in range(3)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        work(0)
    assert not errors
    assert len(counts) == 12 * len(cases)
    assert not _not_zero(torch, counts)
