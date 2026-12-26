# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests for build metadata, capabilities, thread controls, and determinism."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

import tenuon
from tenuon import ops

PUBLIC_INTO_NAMES = (
    "biot_savart_2d_proj_into",
    "block3_schur_rhs_reduce_into",
    "laplace_2d_segment_velocity_eval_into",
    "laplace_line_singularity_eval_into",
)


def _assert_bitwise_equal(a: np.ndarray, b: np.ndarray) -> None:
    assert a.dtype == b.dtype
    assert a.shape == b.shape
    assert np.all(np.isfinite(a))
    assert np.all(np.isfinite(b))
    assert np.array_equal(a, b)


def _make_polygons(rng: np.random.Generator, count: int) -> np.ndarray:
    corners = np.zeros((count, 4, 3), dtype=np.float64)
    for i in range(count):
        cx = 0.35 * (i % 5) - 0.7
        cy = 0.35 * (i // 5) - 0.5
        cz = 0.05 * rng.normal()
        dx = 0.12 + 0.03 * rng.random()
        dy = 0.11 + 0.03 * rng.random()
        tilt = 0.02 * rng.normal()
        corners[i, 0] = [cx - dx, cy - dy, cz]
        corners[i, 1] = [cx + dx, cy - dy, cz + tilt]
        corners[i, 2] = [cx + dx, cy + dy, cz]
        corners[i, 3] = [cx - dx, cy + dy, cz - tilt]
    return np.ascontiguousarray(corners, dtype=np.float64)


def test_build_info_and_capabilities():
    info_a = tenuon.build_info()
    info_b = tenuon.build_info()
    assert info_a == info_b

    expected_info_keys = {
        "version",
        "build_id",
        "git_commit",
        "backends",
        "cuda_architectures",
        "rocm_architectures",
        "build_type",
        "fast_math",
    }
    assert expected_info_keys.issubset(info_a.keys())
    assert info_a["version"] == "0.8.0.dev0"
    assert tenuon.__version__ == "0.8.0.dev0"
    assert isinstance(info_a["build_id"], str) and len(info_a["build_id"]) > 0
    assert isinstance(info_a["git_commit"], str) and len(info_a["git_commit"]) > 0
    assert isinstance(info_a["backends"], list)
    assert info_a["backends"] == sorted(info_a["backends"])
    assert "cpu" in info_a["backends"]
    assert isinstance(info_a["cuda_architectures"], str)
    assert isinstance(info_a["rocm_architectures"], str)
    assert isinstance(info_a["build_type"], str)
    assert isinstance(info_a["fast_math"], bool)

    caps = tenuon.capabilities()
    expected_caps_keys = {
        "version",
        "build_id",
        "git_commit",
        "backends",
        "cuda_compiled",
        "cusolver_compiled",
        "rocm_compiled",
        "rocsolver_compiled",
        "cuda_architectures",
        "rocm_architectures",
        "fast_math",
        "build_type",
        "cpu_isa",
        "operators",
        "into_operators",
    }
    assert expected_caps_keys.issubset(caps.keys())
    assert caps["version"] == "0.8.0.dev0"
    assert caps["build_id"] == info_a["build_id"]
    assert isinstance(caps["cuda_compiled"], bool)
    assert isinstance(caps["cusolver_compiled"], bool)
    assert isinstance(caps["rocm_compiled"], bool)
    assert isinstance(caps["rocsolver_compiled"], bool)
    assert isinstance(caps["cpu_isa"], dict)
    assert set(caps["cpu_isa"].keys()) == {"avx2", "avx512"}
    assert all(isinstance(v, bool) for v in caps["cpu_isa"].values())
    assert caps["operators"] == sorted(caps["operators"])
    assert caps["into_operators"] == sorted(caps["into_operators"])
    for name in PUBLIC_INTO_NAMES:
        assert name in ops.__all__
        assert name in caps["into_operators"]
        assert name in caps["operators"]


def test_public_into_signatures():
    expected_params = {
        "biot_savart_2d_proj_into": [
            "targets",
            "normals",
            "sources",
            "strength",
            "axis",
            "rc2_arr",
            "rc2_scalar",
            "src_group",
            "target_group",
            "target_rc2",
            "use_cross_group",
            "out",
            "stream",
            "num_threads",
        ],
        "laplace_2d_segment_velocity_eval_into": [
            "targets",
            "seg_start",
            "seg_end",
            "strength_1",
            "strength_2",
            "const_strength",
            "mirror_y_linear_sign",
            "mirror_y_const_sign",
            "clean_eta_tol",
            "out",
            "stream",
            "num_threads",
        ],
        "block3_schur_rhs_reduce_into": [
            "jac",
            "rhs",
            "order",
            "parents",
            "b0",
            "bad",
            "pivots",
            "scale",
            "b",
            "stream",
            "num_threads",
        ],
        "laplace_line_singularity_eval_into": [
            "targets",
            "sources",
            "monopole",
            "dipole",
            "out",
            "stream",
            "num_threads",
        ],
    }
    for fn_name, names in expected_params.items():
        fn = getattr(ops, fn_name)
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        assert [p.name for p in params] == names
        for p in params:
            assert p.kind not in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            )
        assert sig.parameters["stream"].default is None
        assert sig.parameters["num_threads"].default == 0

    assert inspect.signature(ops.biot_savart_2d_proj_into).parameters["rc2_scalar"].default == 0.0
    assert inspect.signature(ops.biot_savart_2d_proj_into).parameters["use_cross_group"].default is False
    assert inspect.signature(ops.laplace_2d_segment_velocity_eval_into).parameters["clean_eta_tol"].default == 1.0e-12


def test_thread_and_force_parallel_context_managers():
    orig_threads = tenuon.get_num_threads()
    orig_override = tenuon._get_num_threads_override()
    orig_force = tenuon.get_force_parallel()

    with tenuon.num_threads(2):
        assert tenuon.get_num_threads() == 2
        with tenuon.num_threads(3):
            assert tenuon.get_num_threads() == 3
        assert tenuon.get_num_threads() == 2
    assert tenuon._get_num_threads_override() == orig_override
    assert tenuon.get_num_threads() == orig_threads

    with pytest.raises(RuntimeError, match="boom"):
        with tenuon.num_threads(2):
            assert tenuon.get_num_threads() == 2
            raise RuntimeError("boom")
    assert tenuon._get_num_threads_override() == orig_override
    assert tenuon.get_num_threads() == orig_threads

    with tenuon.force_parallel(True):
        assert tenuon.get_force_parallel() is True
        with tenuon.force_parallel(False):
            assert tenuon.get_force_parallel() is False
        assert tenuon.get_force_parallel() is True
    assert tenuon.get_force_parallel() is orig_force

    with pytest.raises(RuntimeError, match="boom"):
        with tenuon.force_parallel(not orig_force):
            assert tenuon.get_force_parallel() is (not orig_force)
            raise RuntimeError("boom")
    assert tenuon.get_force_parallel() is orig_force


def test_forward_operator_thread_determinism_small_force_parallel():
    rng = np.random.default_rng(20260401)

    nt = 13
    ns = 11
    targets3 = np.ascontiguousarray(rng.normal(size=(nt, 3)), dtype=np.float64)
    normals3 = np.ascontiguousarray(rng.normal(size=(nt, 3)), dtype=np.float64)
    normals3 /= np.linalg.norm(normals3, axis=1, keepdims=True)
    sources3 = np.ascontiguousarray(rng.normal(size=(ns, 3)) + np.array([2.5, 0.0, 0.0]), dtype=np.float64)
    strength = np.ascontiguousarray(rng.normal(size=(ns,)), dtype=np.float64)
    vertices = np.ascontiguousarray(
        rng.normal(size=(ns, 4, 3)) * 0.2 + np.linspace(0.0, 1.0, 4)[None, :, None] + np.array([2.0, 0.0, 0.0]),
        dtype=np.float64,
    )
    ray_dir = np.ascontiguousarray(np.tile(np.array([1.0, 0.0, 0.0]), (ns, 1)), dtype=np.float64)

    # Biot-Savart open polyline eval / matrix / tensor
    with tenuon.force_parallel(True):
        eval_1 = ops.biot_savart_open_polyline_eval(targets3, vertices, ray_dir=ray_dir, strength=strength, rc2=0.05, num_threads=1)
        eval_4 = ops.biot_savart_open_polyline_eval(targets3, vertices, ray_dir=ray_dir, strength=strength, rc2=0.05, num_threads=4)
        _assert_bitwise_equal(eval_1, eval_4)

        mat_1 = ops.biot_savart_open_polyline_matrix(targets3, normals3, vertices, ray_dir=ray_dir, rc2=0.05, num_threads=1)
        mat_4 = ops.biot_savart_open_polyline_matrix(targets3, normals3, vertices, ray_dir=ray_dir, rc2=0.05, num_threads=4)
        _assert_bitwise_equal(mat_1, mat_4)

        ten_1 = ops.biot_savart_open_polyline_tensor(targets3, vertices, ray_dir=ray_dir, rc2=0.05, num_threads=1)
        ten_4 = ops.biot_savart_open_polyline_tensor(targets3, vertices, ray_dir=ray_dir, rc2=0.05, num_threads=4)
        _assert_bitwise_equal(ten_1, ten_4)

        # Biot-Savart 2D proj (wrapper + public *_into)
        p1 = np.empty(nt, dtype=np.float64)
        p4 = np.empty(nt, dtype=np.float64)
        ops.biot_savart_2d_proj_into(targets3, normals3, sources3, strength, (0.0, 1.0, 0.0), rc2_scalar=0.04, out=p1, num_threads=1)
        ops.biot_savart_2d_proj_into(targets3, normals3, sources3, strength, (0.0, 1.0, 0.0), rc2_scalar=0.04, out=p4, num_threads=4)
        _assert_bitwise_equal(p1, p4)

        # Biot-Savart closed loop eval / matrix / tensor
        corners = _make_polygons(rng, ns)
        cl_targets = targets3 + np.array([0.0, 0.0, 0.7])
        cl_eval_1 = ops.biot_savart_closed_loop_eval(cl_targets, corners, weight=strength, rc2=0.02, num_threads=1)
        cl_eval_4 = ops.biot_savart_closed_loop_eval(cl_targets, corners, weight=strength, rc2=0.02, num_threads=4)
        _assert_bitwise_equal(cl_eval_1, cl_eval_4)

        cl_mat_1 = ops.biot_savart_closed_loop_matrix(cl_targets, normals3, corners, rc2=0.02, num_threads=1)
        cl_mat_4 = ops.biot_savart_closed_loop_matrix(cl_targets, normals3, corners, rc2=0.02, num_threads=4)
        _assert_bitwise_equal(cl_mat_1, cl_mat_4)

        cl_ten_1 = ops.biot_savart_closed_loop_tensor(cl_targets, corners, rc2=0.02, num_threads=1)
        cl_ten_4 = ops.biot_savart_closed_loop_tensor(cl_targets, corners, rc2=0.02, num_threads=4)
        _assert_bitwise_equal(cl_ten_1, cl_ten_4)

        # Planar polygon matrices / pair_system / velocity_single / velocity_double
        geom = ops.precompute_polygons_3d(corners)
        d1, s1 = ops.laplace_polygon_matrices(cl_targets, geom, num_threads=1)
        d4, s4 = ops.laplace_polygon_matrices(cl_targets, geom, num_threads=4)
        _assert_bitwise_equal(d1, d4)
        _assert_bitwise_equal(s1, s4)

        pd1, pr1 = ops.laplace_polygon_pair_system(cl_targets, geom, geom, 0.5, strength, num_threads=1)
        pd4, pr4 = ops.laplace_polygon_pair_system(cl_targets, geom, geom, 0.5, strength, num_threads=4)
        _assert_bitwise_equal(pd1, pd4)
        _assert_bitwise_equal(pr1, pr4)

        vs1 = ops.laplace_polygon_velocity_single(cl_targets, geom, num_threads=1)
        vs4 = ops.laplace_polygon_velocity_single(cl_targets, geom, num_threads=4)
        _assert_bitwise_equal(vs1, vs4)

        vd1 = ops.laplace_polygon_velocity_double(cl_targets, geom, reg_radius=0.01, num_threads=1)
        vd4 = ops.laplace_polygon_velocity_double(cl_targets, geom, reg_radius=0.01, num_threads=4)
        _assert_bitwise_equal(vd1, vd4)

        # 2D segment stream / velocity (including public *_into)
        t2 = np.ascontiguousarray(rng.normal(size=(nt, 2)) + np.array([0.5, 0.8]), dtype=np.float64)
        xs = np.linspace(0.0, 1.0, ns + 1)
        seg_start = np.ascontiguousarray(np.column_stack([xs[:-1], 0.05 * np.sin(xs[:-1])]), dtype=np.float64)
        seg_end = np.ascontiguousarray(np.column_stack([xs[1:], 0.05 * np.sin(xs[1:])]), dtype=np.float64)
        g1 = np.ascontiguousarray(rng.normal(size=(ns,)), dtype=np.float64)
        g2 = np.ascontiguousarray(rng.normal(size=(ns,)), dtype=np.float64)
        gc = np.ascontiguousarray(rng.normal(size=(ns,)), dtype=np.float64)

        sl1 = ops.laplace_2d_segment_stream_linear(t2, seg_start, seg_end, num_threads=1)
        sl4 = ops.laplace_2d_segment_stream_linear(t2, seg_start, seg_end, num_threads=4)
        _assert_bitwise_equal(sl1[0], sl4[0])
        _assert_bitwise_equal(sl1[1], sl4[1])

        sc1 = ops.laplace_2d_segment_stream_const(t2, seg_start, seg_end, num_threads=1)
        sc4 = ops.laplace_2d_segment_stream_const(t2, seg_start, seg_end, num_threads=4)
        _assert_bitwise_equal(sc1, sc4)

        vl1 = ops.laplace_2d_segment_velocity_linear(t2, seg_start, seg_end, num_threads=1)
        vl4 = ops.laplace_2d_segment_velocity_linear(t2, seg_start, seg_end, num_threads=4)
        _assert_bitwise_equal(vl1[0], vl4[0])
        _assert_bitwise_equal(vl1[1], vl4[1])

        vc1 = ops.laplace_2d_segment_velocity_const(t2, seg_start, seg_end, num_threads=1)
        vc4 = ops.laplace_2d_segment_velocity_const(t2, seg_start, seg_end, num_threads=4)
        _assert_bitwise_equal(vc1, vc4)

        ve1 = np.empty((nt, 2), dtype=np.float64)
        ve4 = np.empty((nt, 2), dtype=np.float64)
        ops.laplace_2d_segment_velocity_eval_into(t2, seg_start, seg_end, g1, g2, gc, out=ve1, num_threads=1)
        ops.laplace_2d_segment_velocity_eval_into(t2, seg_start, seg_end, g1, g2, gc, out=ve4, num_threads=4)
        _assert_bitwise_equal(ve1, ve4)

        # Line singularity eval (public *_into)
        dipole = np.ascontiguousarray(rng.normal(size=(ns, 3)), dtype=np.float64)
        ls1 = np.empty((nt, 3), dtype=np.float64)
        ls4 = np.empty((nt, 3), dtype=np.float64)
        ops.laplace_line_singularity_eval_into(targets3, sources3, strength, dipole, ls1, num_threads=1)
        ops.laplace_line_singularity_eval_into(targets3, sources3, strength, dipole, ls4, num_threads=4)
        _assert_bitwise_equal(ls1, ls4)


def test_polygon3d_geom_immutability():
    rng = np.random.default_rng(7)
    corners = _make_polygons(rng, 4)
    targets = np.ascontiguousarray([[0.1, -0.2, 0.8], [0.4, 0.3, 1.1]], dtype=np.float64)
    geom = ops.precompute_polygons_3d(corners)
    d_before, s_before = ops.laplace_polygon_matrices(targets, geom)

    corners[:] = 0.0
    d_after, s_after = ops.laplace_polygon_matrices(targets, geom)
    _assert_bitwise_equal(d_before, d_after)
    _assert_bitwise_equal(s_before, s_after)
