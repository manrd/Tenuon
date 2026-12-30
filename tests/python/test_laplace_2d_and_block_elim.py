# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests for 2D segment Laplace potentials and 3-DOF block-DAG Schur elimination."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

import tenuon
from tenuon import ops


def _make_segments(n_s: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    th = np.linspace(0.0, 2.0 * np.pi, n_s + 1)
    x = 0.5 * (1.0 + np.cos(th))
    y = 0.25 + 0.12 * np.sin(th) + 0.01 * rng.standard_normal(n_s + 1)
    seg_start = np.column_stack([x[:-1], y[:-1]])
    seg_end = np.column_stack([x[1:], y[1:]])
    return np.ascontiguousarray(seg_start), np.ascontiguousarray(seg_end)


def _make_block_dag_case(batch: int, n: int, seed: int = 13):
    rng = np.random.default_rng(seed)
    n3 = 3 * n
    jac = np.zeros((batch, n3, n3), dtype=np.float64)
    rhs = rng.standard_normal((batch, n3))
    order = np.zeros((batch, n), dtype=np.int64)
    parents = np.full((batch, n, 2), -1, dtype=np.int64)
    for k in range(batch):
        split = n // 3
        wall = (2 * n) // 3
        seq = []
        for i in range(n):
            g = split - i if i <= split else i
            seq.append(g)
            if g == wall:
                parents[k, g] = (0, wall - 1)
            elif g > wall:
                parents[k, g] = (g - 1, -1)
            elif g <= split:
                parents[k, g] = (g + 1 if g < split else -1, g + 2 if g + 2 <= split else -1)
            else:
                parents[k, g] = (g - 1 if g - 1 > split else -1, g - 2 if g - 2 > split else -1)
        order[k] = seq
        # Fill dense retained columns and sparse local parent couplings.
        for g in range(n):
            for r in range(3):
                row = 3 * g + r
                jac[k, row, 3 * g] = rng.standard_normal()
                jac[k, row, 3 * g + 2] = rng.standard_normal()
                jac[k, row, 1::3] = rng.standard_normal(n) * 0.1
                for u in parents[k, g]:
                    if u >= 0:
                        jac[k, row, 3 * u] = rng.standard_normal() * 0.5
                        jac[k, row, 3 * u + 2] = rng.standard_normal() * 0.5
            jac[k, 3 * g, 3 * g] += 4.0
            jac[k, 3 * g + 1, 3 * g + 1] += 4.0
            jac[k, 3 * g + 2, 3 * g + 2] += 4.0
    return jac, rhs, order, parents


def test_laplace_2d_stream_continuity_and_curl():
    seg_start = np.array([[0.0, 0.3]], dtype=np.float64)
    seg_end = np.array([[1.0, 0.3]], dtype=np.float64)
    # Near/far transition at r = 2 * L around midpoint (0.5, 0.3).
    eps = 1.0e-7
    probe = np.array([[0.5, 2.3 - eps], [0.5, 2.3 + eps]], dtype=np.float64)
    psi1, psi2 = ops.laplace_2d_segment_stream_linear(probe, seg_start, seg_end)
    assert np.allclose(psi1[0], psi1[1], rtol=1e-6, atol=1e-7)
    assert np.allclose(psi2[0], psi2[1], rtol=1e-6, atol=1e-7)

    # Check velocity equals (d psi / dy, -d psi / dx) by central finite difference.
    p0 = np.array([[0.7, 0.9]], dtype=np.float64)
    h = 1.0e-6
    pts = np.array(
        [[0.7 + h, 0.9], [0.7 - h, 0.9], [0.7, 0.9 + h], [0.7, 0.9 - h]],
        dtype=np.float64,
    )
    p1, p2 = ops.laplace_2d_segment_stream_linear(pts, seg_start, seg_end)
    g1, g2 = ops.laplace_2d_segment_velocity_linear(p0, seg_start, seg_end)
    fd_u1 = (p1[2, 0] - p1[3, 0]) / (2.0 * h)
    fd_v1 = -(p1[0, 0] - p1[1, 0]) / (2.0 * h)
    fd_u2 = (p2[2, 0] - p2[3, 0]) / (2.0 * h)
    fd_v2 = -(p2[0, 0] - p2[1, 0]) / (2.0 * h)
    assert np.allclose([g1[0, 0, 0], g1[0, 1, 0]], [fd_u1, fd_v1], atol=1e-9)
    assert np.allclose([g2[0, 0, 0], g2[0, 1, 0]], [fd_u2, fd_v2], atol=1e-9)

    # Constant source stream curl equals constant source velocity.
    sc = ops.laplace_2d_segment_stream_const(pts, seg_start, seg_end, branch="neg_normal")
    gc = ops.laplace_2d_segment_velocity_const(p0, seg_start, seg_end)
    fd_uc = (sc[2, 0] - sc[3, 0]) / (2.0 * h)
    fd_vc = -(sc[0, 0] - sc[1, 0]) / (2.0 * h)
    assert np.allclose([gc[0, 0, 0], gc[0, 1, 0]], [fd_uc, fd_vc], atol=1e-9)


def test_laplace_2d_mirror_symmetry_and_fused_eval():
    seg_start, seg_end = _make_segments(17)
    # Points on y = 0 with antisymmetric linear mirror (v_y == 0) and symmetric const mirror (v_y == 0).
    ground = np.column_stack([np.linspace(-0.2, 1.4, 9), np.zeros(9)])
    g1, g2 = ops.laplace_2d_segment_velocity_linear(ground, seg_start, seg_end, mirror_y_sign=-1.0)
    gc = ops.laplace_2d_segment_velocity_const(ground, seg_start, seg_end, mirror_y_sign=1.0)
    assert np.max(np.abs(g1[:, 1, :])) < 1e-13
    assert np.max(np.abs(g2[:, 1, :])) < 1e-13
    assert np.max(np.abs(gc[:, 1, :])) < 1e-13

    # Fused velocity eval matches tensor contraction.
    rng = np.random.default_rng(19)
    targets = np.column_stack([rng.uniform(-0.5, 1.5, 15), rng.uniform(0.6, 1.8, 15)])
    s1 = rng.standard_normal(17)
    s2 = rng.standard_normal(17)
    sc = rng.standard_normal(17)
    g1t, g2t = ops.laplace_2d_segment_velocity_linear(targets, seg_start, seg_end, mirror_y_sign=-1.0)
    gct = ops.laplace_2d_segment_velocity_const(targets, seg_start, seg_end, mirror_y_sign=1.0)
    ref = np.einsum("tds,s->td", g1t, s1) + np.einsum("tds,s->td", g2t, s2) + np.einsum("tds,s->td", gct, sc)
    vel = ops.laplace_2d_segment_velocity_eval(
        targets, seg_start, seg_end, s1, s2, const_strength=sc,
        mirror_y_linear_sign=-1.0, mirror_y_const_sign=1.0,
    )
    assert np.allclose(vel, ref, rtol=1e-12, atol=1e-13)
    # Regression check: optional const_strength=None must succeed.
    ref_lin = np.einsum("tds,s->td", g1t, s1) + np.einsum("tds,s->td", g2t, s2)
    vel_lin = ops.laplace_2d_segment_velocity_eval(
        targets, seg_start, seg_end, s1, s2, const_strength=None, mirror_y_linear_sign=-1.0
    )
    assert np.allclose(vel_lin, ref_lin, rtol=1e-12, atol=1e-13)


def test_laplace_2d_branches_and_float32():
    seg_start, seg_end = _make_segments(11)
    targets = np.array([[0.3, 0.9], [0.8, 1.2], [-0.2, 0.4]], dtype=np.float64)
    for br in ("neg_normal", "pos_tangent", "global_neg_y"):
        out = ops.laplace_2d_segment_stream_const(targets, seg_start, seg_end, branch=br, include_theta=True)
        assert out.shape == (3, 11)
        assert np.all(np.isfinite(out))

    p1_32, p2_32 = ops.laplace_2d_segment_stream_linear(
        targets.astype(np.float32), seg_start.astype(np.float32), seg_end.astype(np.float32)
    )
    assert p1_32.dtype == np.float32
    assert p2_32.dtype == np.float32
    assert np.all(np.isfinite(p1_32))


def test_block3_schur_solve_replay_singular_and_residual():
    jac, rhs, order, parents = _make_block_dag_case(batch=4, n=18)
    a, b, bad, pivots, scale = ops.block3_schur_reduce(jac, rhs, order, parents)
    assert not np.any(bad)

    # Solve reduced system and recover full vector.
    x1 = np.linalg.solve(a[2], b[2][..., None])[..., 0]
    full = ops.block3_schur_recover(a, b, x1, bad)
    ref = np.linalg.solve(jac, rhs[..., None])[..., 0]
    assert np.allclose(full, ref, rtol=1e-12, atol=1e-12)

    ok = ops.linear_residual_check(jac, rhs, full)
    assert np.all(ok)
    bad_step = full.copy()
    bad_step[2, 5] += 1.0e-6
    ok_bad = ops.linear_residual_check(jac, rhs, bad_step)
    assert ok_bad.tolist() == [True, True, False, True]

    # RHS-only replay agrees bit-for-bit with a fresh reduction.
    rng = np.random.default_rng(99)
    rhs2 = rng.standard_normal(rhs.shape)
    b2 = ops.block3_schur_rhs_reduce(jac, rhs2, order, parents, b, bad, pivots, scale)
    _, b2_fresh, _, _, _ = ops.block3_schur_reduce(jac, rhs2, order, parents)
    if not np.array_equal(b2, b2_fresh):
        diff = np.abs(b2 - b2_fresh)
        flat_idx = int(np.argmax(diff))
        idx = np.unravel_index(flat_idx, b2.shape)
        diffs = int(np.sum(b2 != b2_fresh))
        raise AssertionError(
            f"RHS replay mismatch: max_abs={diff[idx]!r}, idx={idx}, "
            f"b2={b2[idx]!r}, b2_fresh={b2_fresh[idx]!r}, "
            f"diffs={diffs}, avx2={tenuon.cpu_has_avx2()}"
        )

    # Singular pivot marks bad[k] cleanly without NaNs.
    jac_sing = jac.copy()
    g0 = int(order[1, 0])
    for r in range(3):
        jac_sing[1, 3 * g0 + r, 3 * g0] = 0.0
    a_s, b_s, bad_s, _, _ = ops.block3_schur_reduce(jac_sing, rhs, order, parents)
    assert bad_s.tolist() == [False, True, False, False]
    assert np.allclose(a_s[2, 1], np.eye(18))
    assert np.allclose(b_s[2, 1], 0.0)
    full_s = ops.block3_schur_recover(a_s, b_s, x1, bad_s)
    assert np.all(full_s[1] == 0.0)


def test_sparse_dense_chain_update_matches_dense():
    rng = np.random.default_rng(123)
    batch, n = 3, 19
    n3 = 3 * n
    jac = rng.standard_normal((batch, n3, n3))
    ju = rng.standard_normal((batch, n3, n))
    # Zero out most entries of ju and J[:, :, 1::3] to exercise sparse skipping.
    ju *= (rng.random(ju.shape) < 0.25)
    dd_dx = rng.standard_normal((batch, n))
    dd_du = rng.standard_normal((batch, n))
    mat_m = rng.standard_normal((batch, n, n))

    jd = jac[:, :, 1::3].copy()
    ref = jac.copy()
    ref[:, :, 1::3] = jd * dd_dx[:, None, :] + (ju + jd * dd_du[:, None, :]) @ mat_m

    out = jac.copy()
    ops.sparse_dense_chain_update(out, ju, dd_dx, dd_du, mat_m)
    assert np.allclose(out, ref, rtol=1e-13, atol=1e-13)


def test_laplace_2d_and_block_elim_avx2_matches_scalar_subprocess():
    seg_start, seg_end = _make_segments(19, seed=5)
    rng = np.random.default_rng(11)
    targets = np.column_stack([rng.uniform(-0.5, 1.5, 17), rng.uniform(0.7, 1.9, 17)])
    s1 = rng.standard_normal(19)
    s2 = rng.standard_normal(19)
    sc = rng.standard_normal(19)
    jac, rhs, order, parents = _make_block_dag_case(batch=2, n=13, seed=21)
    ju = rng.standard_normal((2, 39, 13))
    dd_dx = rng.standard_normal((2, 13))
    dd_du = rng.standard_normal((2, 13))
    mat_m = rng.standard_normal((2, 13, 13))

    def _run_all():
        p1, p2 = ops.laplace_2d_segment_stream_linear(targets, seg_start, seg_end, mirror_y_sign=-1.0)
        pc = ops.laplace_2d_segment_stream_const(
            targets, seg_start, seg_end, branch="neg_normal", include_theta=True, mirror_y_sign=1.0
        )
        g1, g2 = ops.laplace_2d_segment_velocity_linear(targets, seg_start, seg_end, mirror_y_sign=-1.0)
        gc = ops.laplace_2d_segment_velocity_const(targets, seg_start, seg_end, mirror_y_sign=1.0)
        ve = ops.laplace_2d_segment_velocity_eval(
            targets, seg_start, seg_end, s1, s2, const_strength=sc,
            mirror_y_linear_sign=-1.0, mirror_y_const_sign=1.0,
        )
        a, b, bad, _piv, _scl = ops.block3_schur_reduce(jac, rhs, order, parents)
        x1 = np.linalg.solve(a[2], b[2][..., None])[..., 0]
        rec = ops.block3_schur_recover(a, b, x1, bad)
        ok = ops.linear_residual_check(jac, rhs, rec)
        jm = jac.copy()
        ops.sparse_dense_chain_update(jm, ju, dd_dx, dd_du, mat_m)
        return p1, p2, pc, g1, g2, gc, ve, a, b, rec, ok, jm

    res_avx = _run_all()
    from tenuon import _tenuon

    if not _tenuon.cpu_has_avx2():
        pytest.skip("AVX2+FMA3 disabled in current environment")

    script = r"""
import sys
import numpy as np
from tenuon import _tenuon, ops

assert not _tenuon.cpu_has_avx2()
with np.load(sys.argv[1]) as inp:
    seg_start = inp["seg_start"]
    seg_end = inp["seg_end"]
    targets = inp["targets"]
    s1 = inp["s1"]
    s2 = inp["s2"]
    sc = inp["sc"]
    jac = inp["jac"]
    rhs = inp["rhs"]
    order = inp["order"]
    parents = inp["parents"]
    ju = inp["ju"]
    dd_dx = inp["dd_dx"]
    dd_du = inp["dd_du"]
    mat_m = inp["mat_m"]

p1, p2 = ops.laplace_2d_segment_stream_linear(targets, seg_start, seg_end, mirror_y_sign=-1.0)
pc = ops.laplace_2d_segment_stream_const(targets, seg_start, seg_end, branch="neg_normal", include_theta=True, mirror_y_sign=1.0)
g1, g2 = ops.laplace_2d_segment_velocity_linear(targets, seg_start, seg_end, mirror_y_sign=-1.0)
gc = ops.laplace_2d_segment_velocity_const(targets, seg_start, seg_end, mirror_y_sign=1.0)
ve = ops.laplace_2d_segment_velocity_eval(targets, seg_start, seg_end, s1, s2, const_strength=sc, mirror_y_linear_sign=-1.0, mirror_y_const_sign=1.0)
a, b, bad, _piv, _scl = ops.block3_schur_reduce(jac, rhs, order, parents)
x1 = np.linalg.solve(a[2], b[2][..., None])[..., 0]
rec = ops.block3_schur_recover(a, b, x1, bad)
ok = ops.linear_residual_check(jac, rhs, rec)
jm = jac.copy()
ops.sparse_dense_chain_update(jm, ju, dd_dx, dd_du, mat_m)
np.savez(
    sys.argv[2],
    p1=p1, p2=p2, pc=pc, g1=g1, g2=g2, gc=gc, ve=ve, a=a, b=b, rec=rec, ok=ok, jm=jm,
)
"""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        in_path = os.path.join(td, "in.npz")
        out_path = os.path.join(td, "scalar.npz")
        np.savez(
            in_path,
            seg_start=seg_start,
            seg_end=seg_end,
            targets=targets,
            s1=s1,
            s2=s2,
            sc=sc,
            jac=jac,
            rhs=rhs,
            order=order,
            parents=parents,
            ju=ju,
            dd_dx=dd_dx,
            dd_du=dd_du,
            mat_m=mat_m,
        )
        env = dict(os.environ)
        env["TENUON_DISABLE_AVX2"] = "1"
        subprocess.run([sys.executable, "-c", script, in_path, out_path], check=True, env=env)
        with np.load(out_path) as data:
            keys = ("p1", "p2", "pc", "g1", "g2", "gc", "ve", "a", "b", "rec", "ok", "jm")
            for key, avx_arr in zip(keys, res_avx):
                if key == "ok":
                    assert np.array_equal(avx_arr, data[key])
                else:
                    assert np.allclose(avx_arr, data[key], rtol=1e-12, atol=1e-12), f"mismatch in {key}"


def test_laplace_2d_velocity_linear_clean_eta_tol():
    etas = np.array([5.0e-18, 0.0, -0.0, -5.0e-18, -1.0e-14], dtype=np.float64)
    targets = np.column_stack([np.full(etas.shape, 0.5, dtype=np.float64), etas])

    # Exercise both n_s=1 (scalar tail) and n_s=8 (AVX2 and AVX-512 SIMD lanes).
    seg_cases = []
    seg_cases.append((
        np.array([[0.0, 0.0]], dtype=np.float64),
        np.array([[1.0, 0.0]], dtype=np.float64),
    ))
    start8 = np.zeros((8, 2), dtype=np.float64)
    end8 = np.zeros((8, 2), dtype=np.float64)
    end8[:, 0] = 1.0
    start8[1:, 1] = np.linspace(1.0, 4.0, 7)
    end8[1:, 1] = start8[1:, 1]
    seg_cases.append((start8, end8))

    for seg_start, seg_end in seg_cases:
        g1, g2 = ops.laplace_2d_segment_velocity_linear(targets, seg_start, seg_end)
        np.testing.assert_allclose(g1[:, 0, 0], 0.25, rtol=0.0, atol=1.0e-14)
        np.testing.assert_allclose(g2[:, 0, 0], 0.25, rtol=0.0, atol=1.0e-14)
        assert np.all(g1[:, 0, 0] == g1[1, 0, 0])
        assert np.all(g2[:, 0, 0] == g2[1, 0, 0])

        # Disabling snapping keeps the negative side of the branch cut at -1e-14.
        g1_raw, g2_raw = ops.laplace_2d_segment_velocity_linear(
            targets, seg_start, seg_end, clean_eta_tol=0.0
        )
        np.testing.assert_allclose(g1_raw[4, 0, 0], -0.25, rtol=0.0, atol=1.0e-14)
        np.testing.assert_allclose(g2_raw[4, 0, 0], -0.25, rtol=0.0, atol=1.0e-14)
        # Signed zero still snaps to +0.0 because abs(-0.0) <= 0.0.
        np.testing.assert_allclose(g1_raw[2, 0, 0], 0.25, rtol=0.0, atol=1.0e-14)
        np.testing.assert_allclose(g2_raw[2, 0, 0], 0.25, rtol=0.0, atol=1.0e-14)

    # Verify scalar fallback agrees when AVX2 is disabled.
    import tempfile

    scalar_script = r"""
import sys
import numpy as np
from tenuon import _tenuon, ops

assert not _tenuon.cpu_has_avx2()
etas = np.array([5.0e-18, 0.0, -0.0, -5.0e-18, -1.0e-14], dtype=np.float64)
targets = np.column_stack([np.full(etas.shape, 0.5, dtype=np.float64), etas])
start8 = np.zeros((8, 2), dtype=np.float64)
end8 = np.zeros((8, 2), dtype=np.float64)
end8[:, 0] = 1.0
start8[1:, 1] = np.linspace(1.0, 4.0, 7)
end8[1:, 1] = start8[1:, 1]
g1, g2 = ops.laplace_2d_segment_velocity_linear(targets, start8, end8)
g1_raw, g2_raw = ops.laplace_2d_segment_velocity_linear(targets, start8, end8, clean_eta_tol=0.0)
np.savez(sys.argv[1], g1=g1[:, 0, 0], g2=g2[:, 0, 0], g1_raw=g1_raw[:, 0, 0], g2_raw=g2_raw[:, 0, 0])
"""
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "scalar_eta.npz")
        env = dict(os.environ)
        env["TENUON_DISABLE_AVX2"] = "1"
        subprocess.run([sys.executable, "-c", scalar_script, out_path], check=True, env=env)
        with np.load(out_path) as data:
            np.testing.assert_allclose(data["g1"], 0.25, rtol=0.0, atol=1.0e-14)
            np.testing.assert_allclose(data["g2"], 0.25, rtol=0.0, atol=1.0e-14)
            assert np.all(data["g1"] == data["g1"][1])
            assert np.all(data["g2"] == data["g2"][1])
            np.testing.assert_allclose(data["g1_raw"][4], -0.25, rtol=0.0, atol=1.0e-14)
            np.testing.assert_allclose(data["g2_raw"][4], -0.25, rtol=0.0, atol=1.0e-14)

    # Check CUDA parity when compiled and a CUDA device is available.
    if "cuda" in tenuon.available_backends():
        torch = pytest.importorskip("torch")
        if torch.cuda.is_available():
            t_gpu = torch.from_numpy(targets).cuda()
            s_gpu = torch.from_numpy(seg_cases[0][0]).cuda()
            e_gpu = torch.from_numpy(seg_cases[0][1]).cuda()
            g1_cu, g2_cu = ops.laplace_2d_segment_velocity_linear(t_gpu, s_gpu, e_gpu)
            g1_cu_np = g1_cu.cpu().numpy()[:, 0, 0]
            g2_cu_np = g2_cu.cpu().numpy()[:, 0, 0]
            np.testing.assert_allclose(g1_cu_np, 0.25, rtol=0.0, atol=1.0e-14)
            np.testing.assert_allclose(g2_cu_np, 0.25, rtol=0.0, atol=1.0e-14)
            assert np.all(g1_cu_np == g1_cu_np[1])
            assert np.all(g2_cu_np == g2_cu_np[1])
            g1_cu_raw, g2_cu_raw = ops.laplace_2d_segment_velocity_linear(
                t_gpu, s_gpu, e_gpu, clean_eta_tol=0.0
            )
            np.testing.assert_allclose(g1_cu_raw.cpu().numpy()[4, 0, 0], -0.25, rtol=0.0, atol=1.0e-14)
            np.testing.assert_allclose(g2_cu_raw.cpu().numpy()[4, 0, 0], -0.25, rtol=0.0, atol=1.0e-14)


def test_laplace_2d_velocity_linear_mirror_clean_eta_tol():
    """Reflected image segment snaps eta_m consistently across CPU, scalar, and CUDA."""
    # Place the source segment at y = 1.0 so its reflected image lies on y = -1.0.
    # Evaluate targets right around y = -1.0 (eta_m = -1e-14, 0.0, +1e-14).
    eta_offsets = np.array([-1.0e-14, 0.0, 1.0e-14], dtype=np.float64)
    targets = np.column_stack([np.full(eta_offsets.shape, 0.5, dtype=np.float64), -1.0 + eta_offsets])

    start8 = np.zeros((8, 2), dtype=np.float64)
    end8 = np.zeros((8, 2), dtype=np.float64)
    start8[:, 1] = np.linspace(1.0, 4.0, 8)
    end8[:, 0] = 1.0
    end8[:, 1] = start8[:, 1]
    s1 = np.zeros(8, dtype=np.float64)
    s2 = np.zeros(8, dtype=np.float64)
    s1[0] = 1.0
    s2[0] = -0.5

    def _check(g1, g2, vel, sign):
        # Subtract the smooth direct contribution to isolate the reflected image jump.
        direct_1, direct_2 = ops.laplace_2d_segment_velocity_linear(
            targets, start8[0:1], end8[0:1], mirror_y_sign=0.0
        )
        direct_vel = ops.laplace_2d_segment_velocity_eval(
            targets, start8[0:1], end8[0:1], s1[0:1], s2[0:1], mirror_y_linear_sign=0.0
        )
        img_g1 = g1[:, 0, 0] - direct_1[:, 0, 0]
        img_g2 = g2[:, 0, 0] - direct_2[:, 0, 0]
        img_vel = vel[:, 0] - direct_vel[:, 0]
        np.testing.assert_allclose(img_g1, sign * 0.25, rtol=0.0, atol=1.0e-14)
        np.testing.assert_allclose(img_g2, sign * 0.25, rtol=0.0, atol=1.0e-14)
        np.testing.assert_allclose(img_vel, sign * 0.25 * (s1[0] + s2[0]), rtol=0.0, atol=1.0e-14)
        # All three offsets must stay on the same side of the branch cut (no 0.5 jump).
        assert np.ptp(img_g1) < 1.0e-14
        assert np.ptp(img_g2) < 1.0e-14
        assert np.ptp(img_vel) < 1.0e-14

    for sign in (-1.0, 1.0):
        g1, g2 = ops.laplace_2d_segment_velocity_linear(targets, start8, end8, mirror_y_sign=sign)
        vel = ops.laplace_2d_segment_velocity_eval(
            targets, start8, end8, s1, s2, mirror_y_linear_sign=sign
        )
        _check(g1, g2, vel, sign)

        # Scalar tail path (n_s = 1).
        g1_1, g2_1 = ops.laplace_2d_segment_velocity_linear(
            targets, start8[0:1], end8[0:1], mirror_y_sign=sign
        )
        vel_1 = ops.laplace_2d_segment_velocity_eval(
            targets, start8[0:1], end8[0:1], s1[0:1], s2[0:1], mirror_y_linear_sign=sign
        )
        _check(g1_1, g2_1, vel_1, sign)
        np.testing.assert_allclose(g1[:, 0, 0], g1_1[:, 0, 0], rtol=0.0, atol=1.0e-15)

        # Raw unsnapped mode preserves the opposite branch sign at eta_m = -1e-14.
        g1_raw, _ = ops.laplace_2d_segment_velocity_linear(
            targets, start8, end8, mirror_y_sign=sign, clean_eta_tol=0.0
        )
        assert g1_raw[0, 0, 0] != g1_raw[2, 0, 0]

    # Verify scalar CPU fallback (TENUON_DISABLE_AVX2=1).
    import tempfile

    scalar_script = r"""
import sys
import numpy as np
from tenuon import _tenuon, ops

assert not _tenuon.cpu_has_avx2()
eta_offsets = np.array([-1.0e-14, 0.0, 1.0e-14], dtype=np.float64)
targets = np.column_stack([np.full(eta_offsets.shape, 0.5, dtype=np.float64), -1.0 + eta_offsets])
start8 = np.zeros((8, 2), dtype=np.float64)
end8 = np.zeros((8, 2), dtype=np.float64)
start8[:, 1] = np.linspace(1.0, 4.0, 8)
end8[:, 0] = 1.0
end8[:, 1] = start8[:, 1]
s1 = np.zeros(8, dtype=np.float64)
s2 = np.zeros(8, dtype=np.float64)
s1[0] = 1.0
s2[0] = -0.5
out = {}
for name, sign in (("neg", -1.0), ("pos", 1.0)):
    g1, g2 = ops.laplace_2d_segment_velocity_linear(targets, start8, end8, mirror_y_sign=sign)
    vel = ops.laplace_2d_segment_velocity_eval(targets, start8, end8, s1, s2, mirror_y_linear_sign=sign)
    out[f"{name}_g1"] = g1[:, 0, 0]
    out[f"{name}_g2"] = g2[:, 0, 0]
    out[f"{name}_vel"] = vel[:, 0]
np.savez(sys.argv[1], **out)
"""
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "scalar_mirror_eta.npz")
        env = dict(os.environ)
        env["TENUON_DISABLE_AVX2"] = "1"
        subprocess.run([sys.executable, "-c", scalar_script, out_path], check=True, env=env)
        with np.load(out_path) as data:
            for name, sign in (("neg", -1.0), ("pos", 1.0)):
                _check(
                    data[f"{name}_g1"][:, None, None],
                    data[f"{name}_g2"][:, None, None],
                    data[f"{name}_vel"][:, None],
                    sign,
                )

    # Verify CUDA parity when available.
    if "cuda" in tenuon.available_backends():
        torch = pytest.importorskip("torch")
        if torch.cuda.is_available():
            t_gpu = torch.from_numpy(targets).cuda()
            s_gpu = torch.from_numpy(start8).cuda()
            e_gpu = torch.from_numpy(end8).cuda()
            s1_gpu = torch.from_numpy(s1).cuda()
            s2_gpu = torch.from_numpy(s2).cuda()
            for sign in (-1.0, 1.0):
                g1_c, g2_c = ops.laplace_2d_segment_velocity_linear(
                    t_gpu, s_gpu, e_gpu, mirror_y_sign=sign
                )
                vel_c = ops.laplace_2d_segment_velocity_eval(
                    t_gpu, s_gpu, e_gpu, s1_gpu, s2_gpu, mirror_y_linear_sign=sign
                )
                _check(g1_c.cpu().numpy(), g2_c.cpu().numpy(), vel_c.cpu().numpy(), sign)


def test_laplace_2d_stream_const_global_neg_y_start_point():
    """Horizontal segment start points give identical GlobalNegY values across scalar, AVX2, and CUDA."""
    import tempfile

    seg_start = np.array(
        [[0.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [1.0, 1.0],
         [0.5, 0.5], [1.0, 2.0], [0.0, 3.0], [1.0, 3.0]],
        dtype=np.float64,
    )
    seg_end = np.array(
        [[1.0, 0.0], [-2.0, 0.0], [1.0, 1.0], [0.0, 1.0],
         [1.5, 0.5], [0.0, 2.0], [1.0, 3.0], [0.0, 3.0]],
        dtype=np.float64,
    )
    # Positive-x horizontal segments have theta = 0 -> expected 0.5; negative-x have theta = pi -> 1.0.
    expected = np.array([0.5, 1.0, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0], dtype=np.float64)

    for py_sign in (1.0, -1.0):
        targets = seg_start.copy()
        targets[:, 1] = np.where(targets[:, 1] == 0.0, np.copysign(0.0, py_sign), targets[:, 1])
        out_avx2 = ops.laplace_2d_segment_stream_const(
            targets, seg_start, seg_end, branch="global_neg_y", include_theta=True
        )
        np.testing.assert_allclose(np.diag(out_avx2), expected, rtol=0.0, atol=1.0e-14)

    script = r"""
import sys
import numpy as np
from tenuon import _tenuon, ops
assert not _tenuon.cpu_has_avx2()
ss = np.load(sys.argv[1])["ss"]
se = np.load(sys.argv[1])["se"]
out = ops.laplace_2d_segment_stream_const(ss, ss, se, branch="global_neg_y", include_theta=True)
t_neg = ss.copy()
t_neg[:, 1] = np.where(t_neg[:, 1] == 0.0, -0.0, t_neg[:, 1])
out_neg = ops.laplace_2d_segment_stream_const(t_neg, ss, se, branch="global_neg_y", include_theta=True)
np.savez(sys.argv[2], pos=np.diag(out), neg=np.diag(out_neg))
"""
    with tempfile.TemporaryDirectory() as td:
        in_path = os.path.join(td, "in.npz")
        out_path = os.path.join(td, "out.npz")
        np.savez(in_path, ss=seg_start, se=seg_end)
        env = dict(os.environ)
        env["TENUON_DISABLE_AVX2"] = "1"
        subprocess.run([sys.executable, "-c", script, in_path, out_path], check=True, env=env)
        with np.load(out_path) as data:
            np.testing.assert_allclose(data["pos"], expected, rtol=0.0, atol=1.0e-14)
            np.testing.assert_allclose(data["neg"], expected, rtol=0.0, atol=1.0e-14)

    if "cuda" in tenuon.available_backends():
        torch = pytest.importorskip("torch")
        if torch.cuda.is_available():
            s_g = torch.from_numpy(seg_start).cuda()
            e_g = torch.from_numpy(seg_end).cuda()
            for py_sign in (1.0, -1.0):
                t = seg_start.copy()
                t[:, 1] = np.where(t[:, 1] == 0.0, np.copysign(0.0, py_sign), t[:, 1])
                out_g = ops.laplace_2d_segment_stream_const(
                    torch.from_numpy(t).cuda(), s_g, e_g, branch="global_neg_y", include_theta=True
                ).cpu().numpy()
                np.testing.assert_allclose(np.diag(out_g), expected, rtol=0.0, atol=1.0e-14)
