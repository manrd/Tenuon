# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""GPU determinism and multi-stream stress tests (CUDA or ROCm through PyTorch).

* Every deterministic GPU operator gives bitwise identical results in 50 repeated calls.
* The same operators, launched on two PyTorch streams in an interleaved order, give
  bitwise identical results to serial calls on the default stream.
* Inputs produced on a non-default PyTorch stream are consumed in the correct order
  when the same stream is given to the operator.
"""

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
