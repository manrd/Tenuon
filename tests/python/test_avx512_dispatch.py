# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Runtime AVX-512F/DQ dispatch and cross-ISA parity tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

import tenuon


def _eval_all_ops_script() -> str:
    return r"""
import json
import numpy as np
from tenuon import ops

rng = np.random.default_rng(2026)

def pack_results(nt, ns):
    # Biot-Savart 2D projection (with and without cross-group).
    targets = rng.uniform(-1.5, 1.5, size=(nt, 3))
    normals = rng.normal(size=(nt, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    sources = rng.uniform(-1.5, 1.5, size=(ns, 3))
    strength = rng.uniform(-1.0, 1.0, size=(ns,))
    axis = (0.0, 1.0, 0.0)
    rc2 = rng.uniform(0.01, 0.1, size=(ns,))
    src_group = np.arange(ns, dtype=np.int32) % 3
    tgt_group = np.arange(nt, dtype=np.int32) % 3
    tgt_rc2 = rng.uniform(0.005, 0.05, size=(nt,))

    bs2d = ops.biot_savart_2d_proj(targets, normals, sources, strength, axis, rc2)
    bs2d_cg = ops.biot_savart_2d_proj(
        targets, normals, sources, strength, axis, rc2,
        src_group=src_group, target_group=tgt_group, target_rc2=tgt_rc2,
        use_cross_group=True,
    )

    # Open polyline (2-vertex ray-segment fast path and 3-vertex general path).
    v2 = rng.uniform(-1.5, 1.5, size=(ns, 2, 3))
    v3 = rng.uniform(-1.5, 1.5, size=(ns, 3, 3))
    ray_dir = rng.normal(size=(ns, 3))
    ray_dir /= np.linalg.norm(ray_dir, axis=1, keepdims=True)
    scale = rng.uniform(-2.0, 2.0, size=(ns,))

    poly_eval = ops.biot_savart_open_polyline_eval(
        targets, v3, ray_dir=ray_dir, strength=scale, rc2=rc2,
        src_group=src_group, target_group=tgt_group, target_rc2=tgt_rc2,
        use_cross_group=True,
    )
    poly_mat_2v = ops.biot_savart_open_polyline_matrix(
        targets, normals, v2, ray_dir=ray_dir, scale=scale, rc2=rc2,
    )
    poly_mat_3v = ops.biot_savart_open_polyline_matrix(
        targets, normals, v3, ray_dir=ray_dir, scale=scale, rc2=rc2,
        src_group=src_group, target_group=tgt_group, target_rc2=tgt_rc2,
        use_cross_group=True,
    )
    poly_ten_2v = ops.biot_savart_open_polyline_tensor(
        targets, v2, ray_dir=ray_dir, scale=scale, rc2=rc2,
    )
    poly_ten_3v = ops.biot_savart_open_polyline_tensor(
        targets, v3, ray_dir=ray_dir, scale=scale, rc2=rc2,
        src_group=src_group, target_group=tgt_group, target_rc2=tgt_rc2,
        use_cross_group=True,
    )

    # 2D segment Laplace (all 5 kernels, with mirror).
    n_s2 = 21
    th = np.linspace(0.0, 2.0 * np.pi, n_s2 + 1)
    xs = 0.5 * (1.0 + np.cos(th))
    ys = 0.4 + 0.15 * np.sin(th)
    seg_start = np.ascontiguousarray(np.column_stack([xs[:-1], ys[:-1]]))
    seg_end = np.ascontiguousarray(np.column_stack([xs[1:], ys[1:]]))
    t2d = np.column_stack([rng.uniform(-0.8, 1.8, nt), rng.uniform(0.7, 2.5, nt)])
    s1 = rng.standard_normal(n_s2)
    s2 = rng.standard_normal(n_s2)
    sc = rng.standard_normal(n_s2)

    sl1, sl2 = ops.laplace_2d_segment_stream_linear(t2d, seg_start, seg_end, mirror_y_sign=-1.0)
    sc_out = ops.laplace_2d_segment_stream_const(
        t2d, seg_start, seg_end, branch="neg_normal", mirror_y_sign=1.0
    )
    vl1, vl2 = ops.laplace_2d_segment_velocity_linear(t2d, seg_start, seg_end, mirror_y_sign=-1.0)
    vc = ops.laplace_2d_segment_velocity_const(t2d, seg_start, seg_end, mirror_y_sign=1.0)
    ve = ops.laplace_2d_segment_velocity_eval(
        t2d, seg_start, seg_end, s1, s2, const_strength=sc,
        mirror_y_linear_sign=-1.0, mirror_y_const_sign=1.0,
    )

    # 3D planar Laplace polygon matrices and pair system (near and far targets).
    n_p = 19
    centers = rng.uniform(-1.0, 1.0, size=(n_p, 3))
    corners_a = np.empty((n_p, 4, 3), dtype=np.float64)
    corners_b = np.empty((n_p, 4, 3), dtype=np.float64)
    for k in range(n_p):
        c = centers[k]
        w = 0.25 + 0.05 * (k % 3)
        corners_a[k] = [c, c + [w, 0, 0], c + [w, w, 0.02], c + [0, w, 0.02]]
        cb = c + [0.0, 0.0, -0.5]
        corners_b[k] = [cb, cb + [w, 0, 0], cb + [w, w, 0.01], cb + [0, w, 0.01]]
    geom_a = ops.precompute_polygons_3d(corners_a)
    geom_b = ops.precompute_polygons_3d(corners_b)
    p_targets = rng.uniform(-2.5, 2.5, size=(nt, 3))
    p_targets[0] = corners_a[0].mean(axis=0)  # On-plane target
    p_targets[1] = [10.0, 10.0, 10.0]         # Far-field target
    density = rng.standard_normal((n_p, 3))

    pd_mat, ps_mat = ops.laplace_polygon_matrices(p_targets, geom_a, far_field_ratio=4.0)
    pair_d, pair_rhs = ops.laplace_polygon_pair_system(
        p_targets, geom_a, geom_b, pair_scale=-0.5, density=density, far_field_ratio=4.0
    )

    # 3D line-singularity monopole + dipole evaluation.
    ls_targets = rng.uniform(-2.0, 2.0, size=(nt, 3))
    ls_targets[:, 2] += 2.5
    ls_sources = rng.uniform(-1.5, 1.5, size=(ns, 3))
    ls_mono = rng.normal(size=(ns,))
    ls_dipole = rng.normal(size=(ns, 3))
    line_sing = ops.laplace_line_singularity_eval(ls_targets, ls_sources, ls_mono, ls_dipole)

    return {
        "bs2d": bs2d.tolist(),
        "bs2d_cg": bs2d_cg.tolist(),
        "poly_eval": poly_eval.tolist(),
        "poly_mat_2v": poly_mat_2v.tolist(),
        "poly_mat_3v": poly_mat_3v.tolist(),
        "poly_ten_2v": poly_ten_2v.tolist(),
        "poly_ten_3v": poly_ten_3v.tolist(),
        "sl1": sl1.tolist(),
        "sl2": sl2.tolist(),
        "sc_out": sc_out.tolist(),
        "vl1": vl1.tolist(),
        "vl2": vl2.tolist(),
        "vc": vc.tolist(),
        "ve": ve.tolist(),
        "pd_mat": pd_mat.tolist(),
        "ps_mat": ps_mat.tolist(),
        "pair_d": pair_d.tolist(),
        "pair_rhs": pair_rhs.tolist(),
        "line_sing": line_sing.tolist(),
    }

out = {f"nt_{nt}": pack_results(nt, 17) for nt in (13, 29)}
print(json.dumps(out))
"""


def _run_py(code: str, env_overrides: dict[str, str | None]) -> str:
    env = os.environ.copy()
    for key, val in env_overrides.items():
        if val is None:
            env.pop(key, None)
        else:
            env[key] = val
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.stdout.strip()


def test_cpu_has_avx512_type_and_env_overrides():
    assert isinstance(tenuon.cpu_has_avx512(), bool)

    disable_512 = _run_py(
        "import tenuon; print(tenuon.cpu_has_avx512())",
        {"TENUON_DISABLE_AVX512": "1", "TENUON_DISABLE_AVX2": None},
    )
    assert disable_512 == "False"

    disable_2 = _run_py(
        "import tenuon; print(f'{tenuon.cpu_has_avx2()},{tenuon.cpu_has_avx512()}')",
        {"TENUON_DISABLE_AVX2": "1", "TENUON_DISABLE_AVX512": None},
    )
    assert disable_2 == "False,False"


def test_avx512_parity_against_avx2_and_scalar():
    if not tenuon.cpu_has_avx512():
        pytest.skip("Host CPU does not expose AVX-512F/DQ or dispatch is disabled.")

    script = _eval_all_ops_script()
    ref_512 = json.loads(
        _run_py(script, {"TENUON_DISABLE_AVX512": None, "TENUON_DISABLE_AVX2": None})
    )
    ref_avx2 = json.loads(
        _run_py(script, {"TENUON_DISABLE_AVX512": "1", "TENUON_DISABLE_AVX2": None})
    )
    ref_scalar = json.loads(
        _run_py(script, {"TENUON_DISABLE_AVX2": "1", "TENUON_DISABLE_AVX512": None})
    )

    for nt_key in ("nt_13", "nt_29"):
        for op_name in ref_512[nt_key]:
            a = np.asarray(ref_512[nt_key][op_name], dtype=np.float64)
            b_avx2 = np.asarray(ref_avx2[nt_key][op_name], dtype=np.float64)
            b_scalar = np.asarray(ref_scalar[nt_key][op_name], dtype=np.float64)
            assert np.allclose(a, b_avx2, rtol=1e-12, atol=1e-12), f"{nt_key}.{op_name} vs AVX2"
            assert np.allclose(a, b_scalar, rtol=1e-12, atol=1e-12), f"{nt_key}.{op_name} vs scalar"
