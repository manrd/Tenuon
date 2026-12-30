// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "tenuon/core/config.hpp"
#include "gpu_test_backend.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/ops/biot_savart.cuh"
#include "tenuon/ops/dispatch.hpp"
#include "tenuon/ops/laplace_polygon.cuh"
#include "tenuon/ops/laplace_polygon_avx2.hpp"
#include "tenuon/ops/matrix_layout.cuh"
#include "tenuon/ops/matrix_layout_avx2.hpp"

#define TENUON_TEST_CHECK(cond)                                                 \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__      \
                      << ": " << #cond << "\n";                                 \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

namespace {

using V3 = tenuon::core::Vec3<double>;

/// Build a closed triangulated unit sphere via subdivided icosahedron (outward normals).
std::vector<double> build_unit_sphere_triangles(int subdivisions) {
    const double phi = 0.5 * (1.0 + std::sqrt(5.0));
    std::vector<V3> verts = {
        {-1, phi, 0}, {1, phi, 0}, {-1, -phi, 0}, {1, -phi, 0},
        {0, -1, phi}, {0, 1, phi}, {0, -1, -phi}, {0, 1, -phi},
        {phi, 0, -1}, {phi, 0, 1}, {-phi, 0, -1}, {-phi, 0, 1},
    };
    for (auto& v : verts) {
        v = v / tenuon::core::norm(v);
    }

    struct Tri { int a, b, c; };
    std::vector<Tri> tris = {
        {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11},
        {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
        {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9},
        {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1},
    };

    for (int s = 0; s < subdivisions; ++s) {
        std::vector<Tri> next;
        next.reserve(tris.size() * 4U);
        for (const auto& t : tris) {
            const V3 va = verts[t.a];
            const V3 vb = verts[t.b];
            const V3 vc = verts[t.c];
            const V3 ab = (va + vb) / tenuon::core::norm(va + vb);
            const V3 bc = (vb + vc) / tenuon::core::norm(vb + vc);
            const V3 ca = (vc + va) / tenuon::core::norm(vc + va);
            const int iab = static_cast<int>(verts.size());
            verts.push_back(ab);
            const int ibc = static_cast<int>(verts.size());
            verts.push_back(bc);
            const int ica = static_cast<int>(verts.size());
            verts.push_back(ca);
            next.push_back({t.a, iab, ica});
            next.push_back({t.b, ibc, iab});
            next.push_back({t.c, ica, ibc});
            next.push_back({iab, ibc, ica});
        }
        tris = std::move(next);
    }

    std::vector<double> corners;
    corners.reserve(tris.size() * 12U);
    for (const auto& t : tris) {
        V3 p0 = verts[t.a];
        V3 p1 = verts[t.b];
        V3 p2 = verts[t.c];
        // Ensure outward normal (p2 - p0) x (p2 - p1) -> actually (p1 - p0) x (p2 - p0) points outward.
        const V3 n = tenuon::core::cross(p1 - p0, p2 - p0);
        const V3 c = (p0 + p1 + p2) * (1.0 / 3.0);
        if (tenuon::core::dot(n, c) < 0.0) {
            std::swap(p1, p2);
        }
        const V3 pts[4] = {p0, p1, p2, p2};
        for (int k = 0; k < 4; ++k) {
            corners.push_back(pts[k].x);
            corners.push_back(pts[k].y);
            corners.push_back(pts[k].z);
        }
    }
    return corners;
}

void test_stokes_theorem_equivalence() {
    using namespace tenuon::core;
    using namespace tenuon::ops;

    // Test axis-aligned quad, tilted quad, and tilted triangle.
    const double poly_corners[3][12] = {
        // Axis-aligned unit square in xy plane (edges aligned with x and y axes!)
        {0.0, 0.0, 0.0,  1.0, 0.0, 0.0,  1.0, 1.0, 0.0,  0.0, 1.0, 0.0},
        // Arbitrarily tilted quad
        {-0.3, 0.2, 0.5,  0.9, 0.4, 0.1,  1.1, 1.3, 0.8,  -0.1, 1.1, 1.2},
        // Arbitrarily tilted triangle (p3 == p2)
        {0.2, -0.5, 0.1,  1.4, -0.2, 0.6,  0.5, 0.9, -0.3,  0.5, 0.9, -0.3},
    };

    const V3 targets[] = {
        {0.4, 0.6, 0.35},
        {-0.5, 0.3, -0.4},
        {0.5, 0.5, 0.02},
        {2.1, -1.2, 0.7},
    };

    const double inf_ratio = std::numeric_limits<double>::infinity();
    for (int p = 0; p < 3; ++p) {
        Polygon3DElement<double> elem{};
        precompute_polygons_3d_from_corners_cpu<double>(poly_corners[p], 1, &elem);

        for (const auto& xp : targets) {
            double phi_d = 0.0;
            double phi_s = 0.0;
            V3 grad_d{};
            V3 grad_s{};
            eval_laplace_polygon_all<double>(
                xp, elem, 0.0, PlaneLimit::MinusNormal, inf_ratio, FarFieldMode::Quadrupole,
                phi_d, phi_s, grad_d, grad_s);

            // Compute closed Biot-Savart segment loop independently.
            V3 loop = V3::zero();
            const double rc2 = elem.segment_tol * elem.segment_tol;
            for (int k = 0; k < 4; ++k) {
                if ((elem.edge_mask & static_cast<std::uint8_t>(1U << k)) == 0U) {
                    continue;
                }
                const int kn = (k + 1) & 3;
                const SegmentSource<double> seg{
                    {elem.corners_proj[k].x, elem.corners_proj[k].y, elem.corners_proj[k].z, Math<double>::inv_4pi()},
                    {elem.corners_proj[kn].x, elem.corners_proj[kn].y, elem.corners_proj[kn].z, rc2},
                };
                loop += eval_biot_savart_segment<double, Regularization::Cutoff>(xp, seg);
            }
            const double err = norm(grad_d - loop) / std::max(norm(loop), 1e-12);
            TENUON_TEST_CHECK(err < 1e-13);

            // Also verify grad_s and grad_d against central finite differences of phi_s and phi_d!
            const double h = 1.0e-6;
            for (int axis = 0; axis < 3; ++axis) {
                V3 xp_plus = xp;
                V3 xp_minus = xp;
                if (axis == 0) { xp_plus.x += h; xp_minus.x -= h; }
                if (axis == 1) { xp_plus.y += h; xp_minus.y -= h; }
                if (axis == 2) { xp_plus.z += h; xp_minus.z -= h; }

                double pd_p = 0.0, ps_p = 0.0, pd_m = 0.0, ps_m = 0.0;
                eval_laplace_polygon_potentials<double>(
                    xp_plus, elem, PlaneLimit::MinusNormal, inf_ratio, FarFieldMode::Quadrupole, pd_p, ps_p);
                eval_laplace_polygon_potentials<double>(
                    xp_minus, elem, PlaneLimit::MinusNormal, inf_ratio, FarFieldMode::Quadrupole, pd_m, ps_m);

                const double fd_s = (ps_p - ps_m) / (2.0 * h);
                const double fd_d = (pd_p - pd_m) / (2.0 * h);
                const double gs_c = (axis == 0) ? grad_s.x : ((axis == 1) ? grad_s.y : grad_s.z);
                const double gd_c = (axis == 0) ? grad_d.x : ((axis == 1) ? grad_d.y : grad_d.z);
                TENUON_TEST_CHECK(std::abs(gs_c - fd_s) < 1e-7 * (1.0 + std::abs(fd_s)));
                TENUON_TEST_CHECK(std::abs(gd_c - fd_d) < 1e-7 * (1.0 + std::abs(fd_d)));
            }
        }
    }
}

void test_on_plane_jump_limits() {
    using namespace tenuon::core;
    using namespace tenuon::ops;

    const double sq[12] = {0.0, 0.0, 0.0,  1.0, 0.0, 0.0,  1.0, 1.0, 0.0,  0.0, 1.0, 0.0};
    Polygon3DElement<double> elem{};
    precompute_polygons_3d_from_corners_cpu<double>(sq, 1, &elem);

    const double inf_ratio = std::numeric_limits<double>::infinity();
    const V3 center{0.5, 0.5, 0.0};
    const V3 edge_mid{0.5, 0.0, 0.0};
    const V3 corner{0.0, 0.0, 0.0};
    const V3 outside{2.0, 0.5, 0.0};

    double pd = 0.0, ps = 0.0;
    V3 gd{}, gs{};

    eval_laplace_polygon_all<double>(center, elem, 0.0, PlaneLimit::MinusNormal, inf_ratio, FarFieldMode::Quadrupole, pd, ps, gd, gs);
    TENUON_TEST_CHECK(std::abs(pd - 0.5) < 1e-14);
    TENUON_TEST_CHECK(std::abs(gs.z - (-0.5)) < 1e-14);

    eval_laplace_polygon_all<double>(center, elem, 0.0, PlaneLimit::PlusNormal, inf_ratio, FarFieldMode::Quadrupole, pd, ps, gd, gs);
    TENUON_TEST_CHECK(std::abs(pd - (-0.5)) < 1e-14);
    TENUON_TEST_CHECK(std::abs(gs.z - 0.5) < 1e-14);

    eval_laplace_polygon_all<double>(center, elem, 0.0, PlaneLimit::PrincipalValue, inf_ratio, FarFieldMode::Quadrupole, pd, ps, gd, gs);
    TENUON_TEST_CHECK(std::abs(pd) < 1e-14);
    TENUON_TEST_CHECK(std::abs(gs.z) < 1e-14);

    eval_laplace_polygon_potentials<double>(edge_mid, elem, PlaneLimit::MinusNormal, inf_ratio, FarFieldMode::Quadrupole, pd, ps);
    TENUON_TEST_CHECK(std::abs(pd - 0.25) < 1e-14);

    eval_laplace_polygon_potentials<double>(corner, elem, PlaneLimit::MinusNormal, inf_ratio, FarFieldMode::Quadrupole, pd, ps);
    TENUON_TEST_CHECK(std::abs(pd - 0.125) < 1e-14);  // 90 deg = pi/2 -> (pi/2)/(4*pi) = 1/8

    eval_laplace_polygon_potentials<double>(outside, elem, PlaneLimit::MinusNormal, inf_ratio, FarFieldMode::Quadrupole, pd, ps);
    TENUON_TEST_CHECK(std::abs(pd) < 1e-14);
}

void test_far_field_monotonic_convergence() {
    using namespace tenuon::core;
    using namespace tenuon::ops;

    // Asymmetric trapezoid so quadrupole and monopole errors are both nonzero and cleanly measurable.
    const double trap[12] = {0.0, 0.0, 0.0,  1.2, 0.0, 0.0,  0.9, 0.8, 0.0,  0.1, 0.7, 0.0};
    Polygon3DElement<double> elem{};
    precompute_polygons_3d_from_corners_cpu<double>(trap, 1, &elem);

    const double inf_ratio = std::numeric_limits<double>::infinity();
    const double ratios[] = {5.0, 8.0, 12.0, 20.0};
    const V3 dir = V3{0.6, 0.5, 0.6244997998398398};  // unit vector

    double prev_err_s = 1.0;
    double prev_err_d = 1.0;
    for (int idx = 0; idx < 4; ++idx) {
        const double kff = ratios[idx];
        const V3 xp = elem.far_center + dir * (kff * elem.diameter * 1.01);

        double pd_ex = 0.0, ps_ex = 0.0, pd_ff = 0.0, ps_ff = 0.0;
        eval_laplace_polygon_potentials<double>(xp, elem, PlaneLimit::MinusNormal, inf_ratio, FarFieldMode::Quadrupole, pd_ex, ps_ex);
        eval_laplace_polygon_potentials<double>(xp, elem, PlaneLimit::MinusNormal, kff, FarFieldMode::Quadrupole, pd_ff, ps_ff);

        const double err_s = std::abs(ps_ff - ps_ex) / std::abs(ps_ex);
        const double err_d = std::abs(pd_ff - pd_ex) / std::abs(pd_ex);
        if (idx == 0) {
            TENUON_TEST_CHECK(err_s < 1e-3);
            TENUON_TEST_CHECK(err_d < 1e-3);
        } else {
            TENUON_TEST_CHECK(err_s < prev_err_s);
            TENUON_TEST_CHECK(err_d < prev_err_d);
        }
        prev_err_s = err_s;
        prev_err_d = err_d;
    }
}

void test_closed_sphere_greens_identity() {
    using namespace tenuon::core;
    using namespace tenuon::ops;

    const auto corners = build_unit_sphere_triangles(2);  // 320 triangles
    const Index n_polys = static_cast<Index>(corners.size() / 12U);
    std::vector<Polygon3DElement<double>> elems(static_cast<std::size_t>(n_polys));
    precompute_polygons_3d_from_corners_cpu<double>(corners.data(), n_polys, elems.data());

    // Sum of double-layer potentials over a closed surface (with outward normals):
    //   interior point -> sum(Phi_D) = +1.0 (solid angle = -4*pi)
    //   exterior point -> sum(Phi_D) =  0.0 (solid angle = 0)
    const double targets[6] = {
        0.15, -0.2, 0.1,   // interior
        2.5,  -1.3, 0.9,   // exterior
    };
    std::vector<double> ones(static_cast<std::size_t>(n_polys), 1.0);
    std::vector<double> out_phi(2U, 0.0);

    Stream cpu_st(Backend::Cpu);
    laplace_polygon_eval(
        {targets, 2},
        {elems.data(), nullptr, ones.data(), n_polys},
        0.0,
        PlaneLimit::MinusNormal,
        std::numeric_limits<double>::infinity(),
        FarFieldMode::Quadrupole,
        {out_phi.data(), nullptr, 2},
        Backend::Cpu,
        cpu_st);

    TENUON_TEST_CHECK(std::abs(out_phi[0] - 1.0) < 1e-12);
    TENUON_TEST_CHECK(std::abs(out_phi[1]) < 1e-12);

    // Also test fused matrix assembly vs matrix-free single matvec.
    std::vector<double> mat_d(static_cast<std::size_t>(2 * n_polys), 0.0);
    std::vector<double> mat_s(static_cast<std::size_t>(2 * n_polys), 0.0);
    laplace_polygon_matrices<double>(
        {targets, 2},
        {elems.data(), n_polys},
        PlaneLimit::MinusNormal,
        5.0,
        FarFieldMode::Quadrupole,
        MatrixView<double>::make(mat_d.data(), 2, n_polys, Layout::RowMajor),
        MatrixView<double>::make(mat_s.data(), 2, n_polys, Layout::RowMajor),
        Backend::Cpu,
        cpu_st);

    std::vector<double> sigma(static_cast<std::size_t>(n_polys) * 3U);
    for (std::size_t i = 0; i < sigma.size(); ++i) {
        sigma[i] = std::sin(0.1 * static_cast<double>(i));
    }
    std::vector<double> rhs_mf(2U * 3U, 0.0);
    laplace_polygon_single_matvec_cpu(
        {targets, 2}, {elems.data(), n_polys}, sigma.data(), 3,
        PlaneLimit::MinusNormal, 5.0, FarFieldMode::Quadrupole, rhs_mf.data());

    for (Index i = 0; i < 2; ++i) {
        for (Index c = 0; c < 3; ++c) {
            double ref = 0.0;
            for (Index j = 0; j < n_polys; ++j) {
                ref += mat_s[static_cast<std::size_t>(i) * n_polys + j] *
                       sigma[static_cast<std::size_t>(j) * 3U + c];
            }
            TENUON_TEST_CHECK(std::abs(rhs_mf[static_cast<std::size_t>(i) * 3U + c] - ref) < 1e-13);
        }
    }

    // FP64 assembly cast directly to FP32 matrix outputs.
    std::vector<float> mat_d32(static_cast<std::size_t>(2 * n_polys), 0.0f);
    std::vector<float> mat_s32(static_cast<std::size_t>(2 * n_polys), 0.0f);
    laplace_polygon_matrices<float>(
        {targets, 2},
        {elems.data(), n_polys},
        PlaneLimit::MinusNormal,
        5.0,
        FarFieldMode::Quadrupole,
        MatrixView<float>::make(mat_d32.data(), 2, n_polys, Layout::RowMajor),
        MatrixView<float>::make(mat_s32.data(), 2, n_polys, Layout::RowMajor),
        Backend::Cpu,
        cpu_st);
    for (std::size_t k = 0; k < mat_d.size(); ++k) {
        TENUON_TEST_CHECK(std::abs(static_cast<double>(mat_d32[k]) - mat_d[k]) < 1e-6 * (1.0 + std::abs(mat_d[k])));
        TENUON_TEST_CHECK(std::abs(static_cast<double>(mat_s32[k]) - mat_s[k]) < 1e-6 * (1.0 + std::abs(mat_s[k])));
    }

    // Full GPU vs CPU parity for matrices, eval, and tiled single_matvec.
    if (tenuon::test::has_gpu()) {
        Stream gpu_st(tenuon::test::gpu_backend());
        DeviceBuffer<double> d_corners(corners.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_targets(6U, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Polygon3DElement<double>> d_elems(static_cast<std::size_t>(n_polys), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_ones(static_cast<std::size_t>(n_polys), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_phi(2U, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_mat_d(mat_d.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_mat_s(mat_s.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_sigma(sigma.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_rhs(rhs_mf.size(), gpu_st, tenuon::test::gpu_backend());

        d_corners.copy_from_host(corners.data(), corners.size(), gpu_st);
        d_targets.copy_from_host(targets, 6U, gpu_st);
        d_ones.copy_from_host(ones.data(), ones.size(), gpu_st);
        d_sigma.copy_from_host(sigma.data(), sigma.size(), gpu_st);

#if TENUON_GPU_ENABLED
        precompute_polygons_3d_from_corners_cuda<double>(d_corners.data(), n_polys, d_elems.data(), gpu_st);
        laplace_polygon_eval(
            {d_targets.data(), 2},
            {d_elems.data(), nullptr, d_ones.data(), n_polys},
            0.0,
            PlaneLimit::MinusNormal,
            std::numeric_limits<double>::infinity(),
            FarFieldMode::Quadrupole,
            {d_phi.data(), nullptr, 2},
            tenuon::test::gpu_backend(),
            gpu_st);
        laplace_polygon_matrices<double>(
            {d_targets.data(), 2},
            {d_elems.data(), n_polys},
            PlaneLimit::MinusNormal,
            5.0,
            FarFieldMode::Quadrupole,
            MatrixView<double>::make(d_mat_d.data(), 2, n_polys, Layout::RowMajor),
            MatrixView<double>::make(d_mat_s.data(), 2, n_polys, Layout::RowMajor),
            tenuon::test::gpu_backend(),
            gpu_st);
        laplace_polygon_single_matvec_cuda(
            {d_targets.data(), 2},
            {d_elems.data(), n_polys},
            d_sigma.data(),
            3,
            PlaneLimit::MinusNormal,
            5.0,
            FarFieldMode::Quadrupole,
            d_rhs.data(),
            gpu_st);
#endif

        std::vector<double> g_phi(2U), g_mat_d(mat_d.size()), g_mat_s(mat_s.size()), g_rhs(rhs_mf.size());
        d_phi.copy_to_host(g_phi.data(), 2U, gpu_st);
        d_mat_d.copy_to_host(g_mat_d.data(), g_mat_d.size(), gpu_st);
        d_mat_s.copy_to_host(g_mat_s.data(), g_mat_s.size(), gpu_st);
        d_rhs.copy_to_host(g_rhs.data(), g_rhs.size(), gpu_st);
        gpu_st.synchronize();

        TENUON_TEST_CHECK(std::abs(g_phi[0] - out_phi[0]) < 1e-12);
        TENUON_TEST_CHECK(std::abs(g_phi[1] - out_phi[1]) < 1e-12);
        for (std::size_t k = 0; k < mat_d.size(); ++k) {
            TENUON_TEST_CHECK(std::abs(g_mat_d[k] - mat_d[k]) < 1e-12);
            TENUON_TEST_CHECK(std::abs(g_mat_s[k] - mat_s[k]) < 1e-12);
        }
        for (std::size_t k = 0; k < rhs_mf.size(); ++k) {
            TENUON_TEST_CHECK(std::abs(g_rhs[k] - rhs_mf[k]) < 1e-12);
        }
    }
}

void test_pair_system_operator() {
    using namespace tenuon::core;
    using namespace tenuon::ops;

    const auto corners_a = build_unit_sphere_triangles(1);  // 80 triangles
    const Index n_polys = static_cast<Index>(corners_a.size() / 12U);
    // Build a mirrored/shifted set B.
    std::vector<double> corners_b = corners_a;
    for (std::size_t k = 0; k < corners_b.size(); k += 3U) {
        corners_b[k] += 2.5;
        corners_b[k + 1U] = -corners_b[k + 1U];
        corners_b[k + 2U] += 0.3;
    }

    std::vector<Polygon3DElement<double>> elems_a(static_cast<std::size_t>(n_polys));
    std::vector<Polygon3DElement<double>> elems_b(static_cast<std::size_t>(n_polys));
    precompute_polygons_3d_from_corners_cpu<double>(corners_a.data(), n_polys, elems_a.data());
    precompute_polygons_3d_from_corners_cpu<double>(corners_b.data(), n_polys, elems_b.data());

    const Index n_targets = 41;  // Non-multiple of tile size 32 and 16.
    std::vector<double> targets(static_cast<std::size_t>(n_targets) * 3U);
    for (Index i = 0; i < n_targets; ++i) {
        targets[static_cast<std::size_t>(i) * 3U + 0U] = -1.5 + 0.12 * static_cast<double>(i);
        targets[static_cast<std::size_t>(i) * 3U + 1U] = std::sin(0.3 * static_cast<double>(i));
        targets[static_cast<std::size_t>(i) * 3U + 2U] = std::cos(0.2 * static_cast<double>(i));
    }

    const Index n_cols = 8;  // Exercises both register chunk (<= 6) and tail chunk (> 6).
    std::vector<double> sigma(static_cast<std::size_t>(n_polys) * static_cast<std::size_t>(n_cols));
    for (std::size_t i = 0; i < sigma.size(); ++i) {
        sigma[i] = std::sin(0.17 * static_cast<double>(i)) - 0.25 * std::cos(0.05 * static_cast<double>(i));
    }

    Stream cpu_st(Backend::Cpu);
    const std::size_t mat_sz = static_cast<std::size_t>(n_targets) * static_cast<std::size_t>(n_polys);
    const std::size_t rhs_sz = static_cast<std::size_t>(n_targets) * static_cast<std::size_t>(n_cols);
    std::vector<double> d_a(mat_sz), s_a(mat_sz), d_b(mat_sz), s_b(mat_sz);
    laplace_polygon_matrices<double>(
        {targets.data(), n_targets}, {elems_a.data(), n_polys},
        PlaneLimit::MinusNormal, 5.0, FarFieldMode::Quadrupole,
        MatrixView<double>::make(d_a.data(), n_targets, n_polys, Layout::RowMajor),
        MatrixView<double>::make(s_a.data(), n_targets, n_polys, Layout::RowMajor),
        Backend::Cpu, cpu_st);
    laplace_polygon_matrices<double>(
        {targets.data(), n_targets}, {elems_b.data(), n_polys},
        PlaneLimit::MinusNormal, 5.0, FarFieldMode::Quadrupole,
        MatrixView<double>::make(d_b.data(), n_targets, n_polys, Layout::RowMajor),
        MatrixView<double>::make(s_b.data(), n_targets, n_polys, Layout::RowMajor),
        Backend::Cpu, cpu_st);

    const double scales[] = {1.0, -1.0};
    for (int has_b_i = 0; has_b_i < 2; ++has_b_i) {
        const bool has_b = (has_b_i == 1);
        const Polygon3DView<double> pb_view = has_b ? Polygon3DView<double>{elems_b.data(), n_polys} : Polygon3DView<double>{};
        const int n_scales = has_b ? 2 : 1;
        for (int si = 0; si < n_scales; ++si) {
            const double pair_scale = scales[si];
            std::vector<double> out_d(mat_sz, 0.0);
            std::vector<double> out_rhs(rhs_sz, 0.0);
            laplace_polygon_pair_system_cpu<double>(
                {targets.data(), n_targets}, {elems_a.data(), n_polys}, pb_view,
                pair_scale, sigma.data(), n_cols,
                PlaneLimit::MinusNormal, 5.0, FarFieldMode::Quadrupole,
                MatrixView<double>::make(out_d.data(), n_targets, n_polys, Layout::RowMajor),
                out_rhs.data());

            for (Index i = 0; i < n_targets; ++i) {
                for (Index j = 0; j < n_polys; ++j) {
                    const std::size_t idx = static_cast<std::size_t>(i) * n_polys + j;
                    const double ref_d = d_a[idx] + (has_b ? pair_scale * d_b[idx] : 0.0);
                    TENUON_TEST_CHECK(std::abs(out_d[idx] - ref_d) < 1e-13 * (1.0 + std::abs(ref_d)));
                }
                for (Index c = 0; c < n_cols; ++c) {
                    double ref_r = 0.0;
                    for (Index j = 0; j < n_polys; ++j) {
                        const std::size_t idx = static_cast<std::size_t>(i) * n_polys + j;
                        const double s_val = s_a[idx] + (has_b ? pair_scale * s_b[idx] : 0.0);
                        ref_r += s_val * sigma[static_cast<std::size_t>(j) * n_cols + c];
                    }
                    const std::size_t ridx = static_cast<std::size_t>(i) * n_cols + c;
                    TENUON_TEST_CHECK(std::abs(out_rhs[ridx] - ref_r) < 1e-12 * (1.0 + std::abs(ref_r)));
                }
            }

            // Double-only and ColMajor FP32 checks.
            std::vector<float> out_d_col32(mat_sz, 0.0f);
            laplace_polygon_pair_system_cpu<float>(
                {targets.data(), n_targets}, {elems_a.data(), n_polys}, pb_view,
                pair_scale, nullptr, 0,
                PlaneLimit::MinusNormal, 5.0, FarFieldMode::Quadrupole,
                MatrixView<float>::make(out_d_col32.data(), n_targets, n_polys, Layout::ColMajor),
                nullptr, 1);
            for (Index i = 0; i < n_targets; ++i) {
                for (Index j = 0; j < n_polys; ++j) {
                    const std::size_t r_idx = static_cast<std::size_t>(i) * n_polys + j;
                    const std::size_t c_idx = static_cast<std::size_t>(j) * n_targets + i;
                    TENUON_TEST_CHECK(
                        std::abs(static_cast<double>(out_d_col32[c_idx]) - out_d[r_idx]) <
                        1e-6 * (1.0 + std::abs(out_d[r_idx])));
                }
            }

            // RHS-only check.
            std::vector<double> out_rhs_only(rhs_sz, 0.0);
            laplace_polygon_pair_system_cpu<double>(
                {targets.data(), n_targets}, {elems_a.data(), n_polys}, pb_view,
                pair_scale, sigma.data(), n_cols,
                PlaneLimit::MinusNormal, 5.0, FarFieldMode::Quadrupole,
                MatrixView<double>{},
                out_rhs_only.data());
            for (std::size_t k = 0; k < rhs_sz; ++k) {
                TENUON_TEST_CHECK(std::abs(out_rhs_only[k] - out_rhs[k]) < 1e-13 * (1.0 + std::abs(out_rhs[k])));
            }
        }
    }

    if (tenuon::test::has_gpu()) {
        Stream gpu_st(tenuon::test::gpu_backend());
        DeviceBuffer<double> d_ca(corners_a.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_cb(corners_b.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_t(targets.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Polygon3DElement<double>> d_ea(static_cast<std::size_t>(n_polys), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Polygon3DElement<double>> d_eb(static_cast<std::size_t>(n_polys), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_sig(sigma.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_out_d(mat_sz, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<float> d_out_d32(mat_sz, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_out_r(rhs_sz, gpu_st, tenuon::test::gpu_backend());

        d_ca.copy_from_host(corners_a.data(), corners_a.size(), gpu_st);
        d_cb.copy_from_host(corners_b.data(), corners_b.size(), gpu_st);
        d_t.copy_from_host(targets.data(), targets.size(), gpu_st);
        d_sig.copy_from_host(sigma.data(), sigma.size(), gpu_st);

#if TENUON_GPU_ENABLED
        precompute_polygons_3d_from_corners_cuda<double>(d_ca.data(), n_polys, d_ea.data(), gpu_st);
        precompute_polygons_3d_from_corners_cuda<double>(d_cb.data(), n_polys, d_eb.data(), gpu_st);
        for (int has_b_i = 0; has_b_i < 2; ++has_b_i) {
            const bool has_b = (has_b_i == 1);
            const Polygon3DView<double> pb_view = has_b ? Polygon3DView<double>{d_eb.data(), n_polys} : Polygon3DView<double>{};
            const double pair_scale = -1.0;

            std::vector<double> ref_d(mat_sz), ref_r(rhs_sz);
            const Polygon3DView<double> h_pb = has_b ? Polygon3DView<double>{elems_b.data(), n_polys} : Polygon3DView<double>{};
            laplace_polygon_pair_system_cpu<double>(
                {targets.data(), n_targets}, {elems_a.data(), n_polys}, h_pb,
                pair_scale, sigma.data(), n_cols,
                PlaneLimit::MinusNormal, 5.0, FarFieldMode::Quadrupole,
                MatrixView<double>::make(ref_d.data(), n_targets, n_polys, Layout::RowMajor),
                ref_r.data());

            laplace_polygon_pair_system_cuda<double>(
                {d_t.data(), n_targets}, {d_ea.data(), n_polys}, pb_view,
                pair_scale, d_sig.data(), n_cols,
                PlaneLimit::MinusNormal, 5.0, FarFieldMode::Quadrupole,
                MatrixView<double>::make(d_out_d.data(), n_targets, n_polys, Layout::RowMajor),
                d_out_r.data(), gpu_st);
            laplace_polygon_pair_system_cuda<float>(
                {d_t.data(), n_targets}, {d_ea.data(), n_polys}, pb_view,
                pair_scale, nullptr, 0,
                PlaneLimit::MinusNormal, 5.0, FarFieldMode::Quadrupole,
                MatrixView<float>::make(d_out_d32.data(), n_targets, n_polys, Layout::ColMajor),
                nullptr, gpu_st);
            laplace_polygon_pair_system_cuda<double>(
                {d_t.data(), n_targets}, {d_ea.data(), n_polys}, pb_view,
                pair_scale, d_sig.data(), n_cols,
                PlaneLimit::MinusNormal, 5.0, FarFieldMode::Quadrupole,
                MatrixView<double>{},
                d_out_r.data(), gpu_st);

            std::vector<double> g_d(mat_sz), g_r(rhs_sz);
            std::vector<float> g_d32(mat_sz);
            d_out_d.copy_to_host(g_d.data(), mat_sz, gpu_st);
            d_out_d32.copy_to_host(g_d32.data(), mat_sz, gpu_st);
            d_out_r.copy_to_host(g_r.data(), rhs_sz, gpu_st);
            gpu_st.synchronize();

            for (Index i = 0; i < n_targets; ++i) {
                for (Index j = 0; j < n_polys; ++j) {
                    const std::size_t r_idx = static_cast<std::size_t>(i) * n_polys + j;
                    const std::size_t c_idx = static_cast<std::size_t>(j) * n_targets + i;
                    TENUON_TEST_CHECK(std::abs(g_d[r_idx] - ref_d[r_idx]) < 1e-12 * (1.0 + std::abs(ref_d[r_idx])));
                    TENUON_TEST_CHECK(
                        std::abs(static_cast<double>(g_d32[c_idx]) - ref_d[r_idx]) <
                        1e-6 * (1.0 + std::abs(ref_d[r_idx])));
                }
            }
            for (std::size_t k = 0; k < rhs_sz; ++k) {
                TENUON_TEST_CHECK(std::abs(g_r[k] - ref_r[k]) < 1e-12 * (1.0 + std::abs(ref_r[k])));
            }
        }
#endif
    }
}

void test_laplace_avx2_matches_scalar() {
    using namespace tenuon::core;
    using namespace tenuon::ops;

    if (!cpu_avx2_enabled()) {
        std::cout << "test_laplace_avx2_matches_scalar: skipped (AVX2+FMA3 disabled)\n";
        return;
    }

    const Index n_polys = 45;
    const Index n_targets = 67;  // Exercises 4-lane SIMD body + scalar tail + mixed far/near lanes.
    const Index n_cols = 6;
    std::vector<double> corners_a(static_cast<std::size_t>(n_polys) * 12U);
    std::vector<double> corners_b(static_cast<std::size_t>(n_polys) * 12U);
    for (Index j = 0; j < n_polys; ++j) {
        const double x0 = static_cast<double>(j % 9) * 0.6;
        const double y0 = static_cast<double>(j / 9) * 0.7;
        const double z0 = 0.05 * static_cast<double>(j % 5);
        const std::size_t base = static_cast<std::size_t>(j) * 12U;
        const double q[12] = {
            x0, y0, z0,
            x0 + 0.45, y0 + 0.05, z0,
            x0 + 0.4, y0 + 0.42, z0 + 0.03,
            x0 - 0.02, y0 + 0.38, z0 + 0.03,
        };
        for (int k = 0; k < 12; ++k) {
            corners_a[base + k] = q[k];
            corners_b[base + k] = (k % 3 == 2) ? (-q[k] - 1.5) : q[k];
        }
    }
    std::vector<Polygon3DElement<double>> elems_a(static_cast<std::size_t>(n_polys));
    std::vector<Polygon3DElement<double>> elems_b(static_cast<std::size_t>(n_polys));
    precompute_polygons_3d_from_corners_cpu<double>(corners_a.data(), n_polys, elems_a.data());
    precompute_polygons_3d_from_corners_cpu<double>(corners_b.data(), n_polys, elems_b.data());

    std::vector<double> targets(static_cast<std::size_t>(n_targets) * 3U);
    for (Index i = 0; i < n_targets; ++i) {
        targets[static_cast<std::size_t>(i) * 3U + 0U] = 0.25 + static_cast<double>(i % 11) * 0.55;
        targets[static_cast<std::size_t>(i) * 3U + 1U] = -0.3 + static_cast<double>(i / 11) * 0.75;
        targets[static_cast<std::size_t>(i) * 3U + 2U] = 0.15 * static_cast<double>((i % 7) - 2);
    }
    std::vector<double> sigma(static_cast<std::size_t>(n_polys) * static_cast<std::size_t>(n_cols));
    for (std::size_t k = 0; k < sigma.size(); ++k) {
        sigma[k] = 0.1 * static_cast<double>(static_cast<int>(k % 13) - 6);
    }

    const std::size_t mat_sz = static_cast<std::size_t>(n_targets) * static_cast<std::size_t>(n_polys);
    const std::size_t rhs_sz = static_cast<std::size_t>(n_targets) * static_cast<std::size_t>(n_cols);
    const Stream cpu_st(Backend::Cpu);

    for (FarFieldMode mode : {FarFieldMode::Quadrupole, FarFieldMode::Monopole}) {
        std::vector<double> ref_d(mat_sz), ref_s(mat_sz), avx_d(mat_sz), avx_s(mat_sz);
        laplace_polygon_matrices<double>(
            {targets.data(), n_targets}, {elems_a.data(), n_polys},
            PlaneLimit::MinusNormal, 3.0, mode,
            MatrixView<double>::make(ref_d.data(), n_targets, n_polys, Layout::RowMajor),
            MatrixView<double>::make(ref_s.data(), n_targets, n_polys, Layout::RowMajor),
            Backend::Cpu, cpu_st);
        tenuon::ops::detail::laplace_polygon_matrices_cpu_avx2<double>(
            {targets.data(), n_targets}, {elems_a.data(), n_polys},
            PlaneLimit::MinusNormal, 3.0, mode,
            MatrixView<double>::make(avx_d.data(), n_targets, n_polys, Layout::RowMajor),
            MatrixView<double>::make(avx_s.data(), n_targets, n_polys, Layout::RowMajor));
        for (std::size_t k = 0; k < mat_sz; ++k) {
            TENUON_TEST_CHECK(std::abs(avx_d[k] - ref_d[k]) <= 1e-13 * (1.0 + std::abs(ref_d[k])));
            TENUON_TEST_CHECK(std::abs(avx_s[k] - ref_s[k]) <= 1e-13 * (1.0 + std::abs(ref_s[k])));
        }

        std::vector<double> ref_mv(rhs_sz), avx_mv(rhs_sz);
        laplace_polygon_single_matvec_cpu(
            {targets.data(), n_targets}, {elems_a.data(), n_polys},
            sigma.data(), n_cols, PlaneLimit::MinusNormal, 3.0, mode, ref_mv.data());
        tenuon::ops::detail::laplace_polygon_single_matvec_cpu_avx2(
            {targets.data(), n_targets}, {elems_a.data(), n_polys},
            sigma.data(), n_cols, PlaneLimit::MinusNormal, 3.0, mode, avx_mv.data());
        for (std::size_t k = 0; k < rhs_sz; ++k) {
            TENUON_TEST_CHECK(std::abs(avx_mv[k] - ref_mv[k]) <= 1e-13 * (1.0 + std::abs(ref_mv[k])));
        }

        std::vector<double> ref_pd(mat_sz), ref_pr(rhs_sz), avx_pd(mat_sz), avx_pr(rhs_sz);
        laplace_polygon_pair_system_cpu<double>(
            {targets.data(), n_targets}, {elems_a.data(), n_polys}, {elems_b.data(), n_polys},
            -1.0, sigma.data(), n_cols, PlaneLimit::MinusNormal, 3.0, mode,
            MatrixView<double>::make(ref_pd.data(), n_targets, n_polys, Layout::RowMajor),
            ref_pr.data());
        tenuon::ops::detail::laplace_polygon_pair_system_cpu_avx2<double>(
            {targets.data(), n_targets}, {elems_a.data(), n_polys}, {elems_b.data(), n_polys},
            -1.0, sigma.data(), n_cols, PlaneLimit::MinusNormal, 3.0, mode,
            MatrixView<double>::make(avx_pd.data(), n_targets, n_polys, Layout::RowMajor),
            avx_pr.data());
        for (std::size_t k = 0; k < mat_sz; ++k) {
            TENUON_TEST_CHECK(std::abs(avx_pd[k] - ref_pd[k]) <= 1e-13 * (1.0 + std::abs(ref_pd[k])));
        }
        for (std::size_t k = 0; k < rhs_sz; ++k) {
            TENUON_TEST_CHECK(std::abs(avx_pr[k] - ref_pr[k]) <= 1e-13 * (1.0 + std::abs(ref_pr[k])));
        }
    }
}

void test_double_sets_and_velocities() {
    using namespace tenuon::core;
    using namespace tenuon::ops;

    // Build 4 sets of mixed quads and degenerate-4th-corner triangles.
    const Index n_polys = 24;
    std::vector<double> corners[4];
    std::vector<Polygon3DElement<double>> elems[4];
    Polygon3DView<double> views[4];
    for (int s = 0; s < 4; ++s) {
        corners[s].resize(static_cast<std::size_t>(n_polys) * 12U);
        for (Index j = 0; j < n_polys; ++j) {
            const double x0 = static_cast<double>(j % 6) * 0.55;
            const double y0 = static_cast<double>(j / 6) * 0.65;
            const double z0 = 0.04 * static_cast<double>(j % 5);
            double q[12];
            if (j % 4 == 3) {
                // Degenerate 4th corner triangle.
                q[0] = x0; q[1] = y0; q[2] = z0;
                q[3] = x0 + 0.42; q[4] = y0 + 0.03; q[5] = z0;
                q[6] = x0 + 0.18; q[7] = y0 + 0.41; q[8] = z0 + 0.05;
                q[9] = q[6]; q[10] = q[7]; q[11] = q[8];
            } else {
                q[0] = x0; q[1] = y0; q[2] = z0;
                q[3] = x0 + 0.42; q[4] = y0 + 0.04; q[5] = z0;
                q[6] = x0 + 0.39; q[7] = y0 + 0.38; q[8] = z0 + 0.03;
                q[9] = x0 - 0.03; q[10] = y0 + 0.35; q[11] = z0 + 0.02;
            }
            const std::size_t base = static_cast<std::size_t>(j) * 12U;
            for (int k = 0; k < 4; ++k) {
                double px = q[k * 3 + 0];
                double py = q[k * 3 + 1];
                double pz = q[k * 3 + 2];
                // Mirror/reflect across y=0 and z=-1.2 to form 4 distinct sets.
                const int rev = (s == 1 || s == 2) ? (3 - k) : k;
                if (s == 1 || s == 3) {
                    py = -py - 0.5;
                }
                if (s == 2 || s == 3) {
                    pz = -pz - 1.2;
                }
                corners[s][base + rev * 3 + 0] = px;
                corners[s][base + rev * 3 + 1] = py;
                corners[s][base + rev * 3 + 2] = pz;
            }
        }
        elems[s].resize(static_cast<std::size_t>(n_polys));
        precompute_polygons_3d_from_corners_cpu<double>(corners[s].data(), n_polys, elems[s].data());
        views[s] = {elems[s].data(), n_polys};
    }

    // Targets covering off-panel, on-plane, near-edge, and far-field regimes.
    const Index n_targets = 37;
    std::vector<double> targets(static_cast<std::size_t>(n_targets) * 3U);
    for (Index i = 0; i < n_targets; ++i) {
        targets[static_cast<std::size_t>(i) * 3U + 0U] = -0.3 + 0.27 * static_cast<double>(i % 13);
        targets[static_cast<std::size_t>(i) * 3U + 1U] = -0.4 + 0.31 * static_cast<double>(i / 13);
        targets[static_cast<std::size_t>(i) * 3U + 2U] = 0.08 * static_cast<double>((i % 9) - 4);
    }
    // Inject explicit centroid, edge-midpoint, and near-edge targets.
    targets[0] = elems[0][0].far_center.x;
    targets[1] = elems[0][0].far_center.y;
    targets[2] = elems[0][0].far_center.z;
    targets[3] = 0.5 * (corners[0][0] + corners[0][3]);
    targets[4] = 0.5 * (corners[0][1] + corners[0][4]);
    targets[5] = 0.5 * (corners[0][2] + corners[0][5]) + 1e-4;

    const std::size_t mat_sz = static_cast<std::size_t>(n_targets) * static_cast<std::size_t>(n_polys);
    const std::size_t vel_sz = mat_sz * 3U;
    const Stream cpu_st(Backend::Cpu);

    std::vector<std::vector<double>> ref_d(4, std::vector<double>(mat_sz));
    std::vector<double> dummy_s(mat_sz);
    for (int s = 0; s < 4; ++s) {
        laplace_polygon_matrices<double>(
            {targets.data(), n_targets}, views[s],
            PlaneLimit::MinusNormal, 3.0, FarFieldMode::Quadrupole,
            MatrixView<double>::make(ref_d[s].data(), n_targets, n_polys, Layout::RowMajor),
            MatrixView<double>::make(dummy_s.data(), n_targets, n_polys, Layout::RowMajor),
            Backend::Cpu, cpu_st);
    }

    const double w4[4] = {1.0, -0.5, 0.75, -1.25};
    for (int n_sets : {1, 2, 4}) {
        std::vector<double> out_row(mat_sz, 0.0);
        std::vector<float> out_col32(mat_sz, 0.0f);
        laplace_polygon_double_sets_cpu<double>(
            {targets.data(), n_targets}, views, w4, n_sets,
            PlaneLimit::MinusNormal, 3.0, FarFieldMode::Quadrupole,
            MatrixView<double>::make(out_row.data(), n_targets, n_polys, Layout::RowMajor), 1);
        laplace_polygon_double_sets_cpu<float>(
            {targets.data(), n_targets}, views, nullptr, n_sets,
            PlaneLimit::MinusNormal, 3.0, FarFieldMode::Quadrupole,
            MatrixView<float>::make(out_col32.data(), n_targets, n_polys, Layout::ColMajor), 0);

        for (Index i = 0; i < n_targets; ++i) {
            for (Index j = 0; j < n_polys; ++j) {
                double expected_w = 0.0;
                double expected_1 = 0.0;
                const std::size_t r_idx = static_cast<std::size_t>(i) * n_polys + j;
                const std::size_t c_idx = static_cast<std::size_t>(j) * n_targets + i;
                for (int s = 0; s < n_sets; ++s) {
                    expected_w += w4[s] * ref_d[s][r_idx];
                    expected_1 += ref_d[s][r_idx];
                }
                TENUON_TEST_CHECK(std::abs(out_row[r_idx] - expected_w) <= 1e-13 * (1.0 + std::abs(expected_w)));
                TENUON_TEST_CHECK(
                    std::abs(static_cast<double>(out_col32[c_idx]) - expected_1) <=
                    1e-6 * (1.0 + std::abs(expected_1)));
            }
        }

        if (cpu_avx2_enabled()) {
            std::vector<double> avx_row(mat_sz, 0.0);
            tenuon::ops::detail::laplace_polygon_double_sets_cpu_avx2<double>(
                {targets.data(), n_targets}, views, w4, n_sets,
                PlaneLimit::MinusNormal, 3.0, FarFieldMode::Quadrupole,
                MatrixView<double>::make(avx_row.data(), n_targets, n_polys, Layout::RowMajor), 0);
            for (std::size_t k = 0; k < mat_sz; ++k) {
                TENUON_TEST_CHECK(std::abs(avx_row[k] - out_row[k]) <= 1e-13 * (1.0 + std::abs(out_row[k])));
            }
        }
    }

    // Velocity tensors: verify CPU vs eval_laplace_polygon_all and AVX2 vs scalar.
    std::vector<double> vs_cpu(vel_sz), vd_cpu(vel_sz);
    std::vector<float> vs_f32(vel_sz), vd_f32(vel_sz);
    laplace_polygon_velocity_single_cpu<double>(
        {targets.data(), n_targets}, views[0],
        PlaneLimit::MinusNormal, 3.0, FarFieldMode::Quadrupole, vs_cpu.data(), 1);
    laplace_polygon_velocity_double_cpu<double>(
        {targets.data(), n_targets}, views[0],
        0.0, 3.0, FarFieldMode::Quadrupole, vd_cpu.data(), 1);
    laplace_polygon_velocity_single_cpu<float>(
        {targets.data(), n_targets}, views[0],
        PlaneLimit::MinusNormal, 3.0, FarFieldMode::Quadrupole, vs_f32.data(), 0);
    laplace_polygon_velocity_double_cpu<float>(
        {targets.data(), n_targets}, views[0],
        0.0, 3.0, FarFieldMode::Quadrupole, vd_f32.data(), 0);

    for (Index i = 0; i < n_targets; ++i) {
        const V3 xp{
            targets[static_cast<std::size_t>(i) * 3U + 0U],
            targets[static_cast<std::size_t>(i) * 3U + 1U],
            targets[static_cast<std::size_t>(i) * 3U + 2U],
        };
        for (Index j = 0; j < n_polys; ++j) {
            double pd = 0.0, ps = 0.0;
            V3 gd{}, gs{};
            eval_laplace_polygon_all<double>(
                xp, elems[0][j], 0.0, PlaneLimit::MinusNormal, 3.0, FarFieldMode::Quadrupole,
                pd, ps, gd, gs);
            const std::size_t base = (static_cast<std::size_t>(i) * n_polys + j) * 3U;
            TENUON_TEST_CHECK(std::abs(vs_cpu[base + 0] - gs.x) <= 1e-13 * (1.0 + std::abs(gs.x)));
            TENUON_TEST_CHECK(std::abs(vs_cpu[base + 1] - gs.y) <= 1e-13 * (1.0 + std::abs(gs.y)));
            TENUON_TEST_CHECK(std::abs(vs_cpu[base + 2] - gs.z) <= 1e-13 * (1.0 + std::abs(gs.z)));
            TENUON_TEST_CHECK(std::abs(vd_cpu[base + 0] - gd.x) <= 1e-13 * (1.0 + std::abs(gd.x)));
            TENUON_TEST_CHECK(std::abs(vd_cpu[base + 1] - gd.y) <= 1e-13 * (1.0 + std::abs(gd.y)));
            TENUON_TEST_CHECK(std::abs(vd_cpu[base + 2] - gd.z) <= 1e-13 * (1.0 + std::abs(gd.z)));
            TENUON_TEST_CHECK(std::abs(static_cast<double>(vs_f32[base + 0]) - gs.x) <= 1e-6 * (1.0 + std::abs(gs.x)));
            TENUON_TEST_CHECK(std::abs(static_cast<double>(vd_f32[base + 0]) - gd.x) <= 1e-6 * (1.0 + std::abs(gd.x)));
        }
    }

    // Finite-difference check on an off-panel far-field and near-field point.
    const V3 fd_pts[2] = {
        elems[0][1].far_center + elems[0][1].normal * 0.25,
        elems[0][1].far_center + V3{2.5, -1.8, 3.1},
    };
    const double h = 1.0e-6;
    for (int pi = 0; pi < 2; ++pi) {
        const V3 xp = fd_pts[pi];
        const V3 gs = eval_laplace_polygon_single_grad<double>(
            xp, elems[0][1], PlaneLimit::MinusNormal, 3.0, FarFieldMode::Quadrupole);
        const V3 gd = eval_laplace_polygon_double_grad<double>(
            xp, elems[0][1], 0.0, 3.0, FarFieldMode::Quadrupole);
        for (int axis = 0; axis < 3; ++axis) {
            V3 xp_p = xp, xp_m = xp;
            if (axis == 0) { xp_p.x += h; xp_m.x -= h; }
            if (axis == 1) { xp_p.y += h; xp_m.y -= h; }
            if (axis == 2) { xp_p.z += h; xp_m.z -= h; }
            double pd_p = 0.0, ps_p = 0.0, pd_m = 0.0, ps_m = 0.0;
            eval_laplace_polygon_potentials<double>(
                xp_p, elems[0][1], PlaneLimit::MinusNormal, 3.0, FarFieldMode::Quadrupole, pd_p, ps_p);
            eval_laplace_polygon_potentials<double>(
                xp_m, elems[0][1], PlaneLimit::MinusNormal, 3.0, FarFieldMode::Quadrupole, pd_m, ps_m);
            const double fd_s = (ps_p - ps_m) / (2.0 * h);
            const double fd_d = (pd_p - pd_m) / (2.0 * h);
            const double gs_c = (axis == 0) ? gs.x : ((axis == 1) ? gs.y : gs.z);
            const double gd_c = (axis == 0) ? gd.x : ((axis == 1) ? gd.y : gd.z);
            TENUON_TEST_CHECK(std::abs(gs_c - fd_s) < 1e-7 * (1.0 + std::abs(fd_s)));
            TENUON_TEST_CHECK(std::abs(gd_c - fd_d) < 1e-7 * (1.0 + std::abs(fd_d)));
        }
    }

    if (cpu_avx2_enabled()) {
        std::vector<double> vs_avx(vel_sz), vd_avx(vel_sz);
        tenuon::ops::detail::laplace_polygon_velocity_single_cpu_avx2<double>(
            {targets.data(), n_targets}, views[0],
            PlaneLimit::MinusNormal, 3.0, FarFieldMode::Quadrupole, vs_avx.data(), 0);
        tenuon::ops::detail::laplace_polygon_velocity_double_cpu_avx2<double>(
            {targets.data(), n_targets}, views[0],
            0.0, 3.0, FarFieldMode::Quadrupole, vd_avx.data(), 0);
        for (std::size_t k = 0; k < vel_sz; k += 3U) {
            const double ds_x = vs_avx[k + 0U] - vs_cpu[k + 0U];
            const double ds_y = vs_avx[k + 1U] - vs_cpu[k + 1U];
            const double ds_z = vs_avx[k + 2U] - vs_cpu[k + 2U];
            const double ns_diff = std::sqrt(ds_x * ds_x + ds_y * ds_y + ds_z * ds_z);
            const double ns_ref = std::sqrt(
                vs_cpu[k + 0U] * vs_cpu[k + 0U] +
                vs_cpu[k + 1U] * vs_cpu[k + 1U] +
                vs_cpu[k + 2U] * vs_cpu[k + 2U]);
            TENUON_TEST_CHECK(ns_diff <= 1e-13 * (1.0 + ns_ref));

            const double dd_x = vd_avx[k + 0U] - vd_cpu[k + 0U];
            const double dd_y = vd_avx[k + 1U] - vd_cpu[k + 1U];
            const double dd_z = vd_avx[k + 2U] - vd_cpu[k + 2U];
            const double nd_diff = std::sqrt(dd_x * dd_x + dd_y * dd_y + dd_z * dd_z);
            const double nd_ref = std::sqrt(
                vd_cpu[k + 0U] * vd_cpu[k + 0U] +
                vd_cpu[k + 1U] * vd_cpu[k + 1U] +
                vd_cpu[k + 2U] * vd_cpu[k + 2U]);
            TENUON_TEST_CHECK(nd_diff <= 1e-13 * (1.0 + nd_ref));
        }
    }

    if (tenuon::test::has_gpu()) {
        Stream gpu_st(tenuon::test::gpu_backend());
        DeviceBuffer<double> d_t(targets.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_c0(corners[0].size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_c1(corners[1].size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Polygon3DElement<double>> d_e0(static_cast<std::size_t>(n_polys), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Polygon3DElement<double>> d_e1(static_cast<std::size_t>(n_polys), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_ds(mat_sz, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_vs(vel_sz, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_vd(vel_sz, gpu_st, tenuon::test::gpu_backend());
        d_t.copy_from_host(targets.data(), targets.size(), gpu_st);
        d_c0.copy_from_host(corners[0].data(), corners[0].size(), gpu_st);
        d_c1.copy_from_host(corners[1].data(), corners[1].size(), gpu_st);
#if TENUON_GPU_ENABLED
        precompute_polygons_3d_from_corners_cuda<double>(d_c0.data(), n_polys, d_e0.data(), gpu_st);
        precompute_polygons_3d_from_corners_cuda<double>(d_c1.data(), n_polys, d_e1.data(), gpu_st);
        const Polygon3DView<double> d_views[2] = {{d_e0.data(), n_polys}, {d_e1.data(), n_polys}};
        laplace_polygon_double_sets_cuda<double>(
            {d_t.data(), n_targets}, d_views, w4, 2,
            PlaneLimit::MinusNormal, 3.0, FarFieldMode::Quadrupole,
            MatrixView<double>::make(d_ds.data(), n_targets, n_polys, Layout::RowMajor), gpu_st);
        laplace_polygon_velocity_single_cuda<double>(
            {d_t.data(), n_targets}, d_views[0],
            PlaneLimit::MinusNormal, 3.0, FarFieldMode::Quadrupole, d_vs.data(), gpu_st);
        laplace_polygon_velocity_double_cuda<double>(
            {d_t.data(), n_targets}, d_views[0],
            0.0, 3.0, FarFieldMode::Quadrupole, d_vd.data(), gpu_st);
#endif
        std::vector<double> g_ds(mat_sz), g_vs(vel_sz), g_vd(vel_sz);
        d_ds.copy_to_host(g_ds.data(), mat_sz, gpu_st);
        d_vs.copy_to_host(g_vs.data(), vel_sz, gpu_st);
        d_vd.copy_to_host(g_vd.data(), vel_sz, gpu_st);
        gpu_st.synchronize();
        for (std::size_t k = 0; k < mat_sz; ++k) {
            const Index i = static_cast<Index>(k / n_polys);
            const Index j = static_cast<Index>(k % n_polys);
            const double exp_d = w4[0] * ref_d[0][static_cast<std::size_t>(i) * n_polys + j] +
                                 w4[1] * ref_d[1][static_cast<std::size_t>(i) * n_polys + j];
            TENUON_TEST_CHECK(std::abs(g_ds[k] - exp_d) <= 1e-12 * (1.0 + std::abs(exp_d)));
        }
        for (std::size_t k = 0; k < vel_sz; ++k) {
            TENUON_TEST_CHECK(std::abs(g_vs[k] - vs_cpu[k]) <= 1e-12 * (1.0 + std::abs(vs_cpu[k])));
            TENUON_TEST_CHECK(std::abs(g_vd[k] - vd_cpu[k]) <= 1e-12 * (1.0 + std::abs(vd_cpu[k])));
        }
    }
}

void test_matrix_layout_ops() {
    using namespace tenuon::core;
    using namespace tenuon::ops;

    // Non-square sizes crossing 32x32 tile boundaries and 4x4 AVX2 boundaries.
    const Index rows = 71;
    const Index cols = 139;
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);

    std::vector<double> a_rm(total), b_rm(total), a_cm(total), b_cm(total);
    std::vector<float> af_rm(total), bf_rm(total), af_cm(total), bf_cm(total);
    for (Index r = 0; r < rows; ++r) {
        for (Index c = 0; c < cols; ++c) {
            const double va = std::sin(0.13 * static_cast<double>(r) + 0.07 * static_cast<double>(c));
            const double vb = std::cos(0.09 * static_cast<double>(r) - 0.11 * static_cast<double>(c));
            const std::size_t ri = static_cast<std::size_t>(r) * cols + c;
            const std::size_t ci = static_cast<std::size_t>(c) * rows + r;
            a_rm[ri] = va;
            b_rm[ri] = vb;
            a_cm[ci] = va;
            b_cm[ci] = vb;
            af_rm[ri] = static_cast<float>(va);
            bf_rm[ri] = static_cast<float>(vb);
            af_cm[ci] = static_cast<float>(va);
            bf_cm[ci] = static_cast<float>(vb);
        }
    }

    const Layout layouts[2] = {Layout::RowMajor, Layout::ColMajor};
    for (Layout src_l : layouts) {
        for (Layout dst_l : layouts) {
            const double* src_a = (src_l == Layout::RowMajor) ? a_rm.data() : a_cm.data();
            const double* exp_a = (dst_l == Layout::RowMajor) ? a_rm.data() : a_cm.data();
            std::vector<double> out_d(total, 0.0);
            matrix_copy_layout_cpu<double>(
                MatrixView<const double>::make(src_a, rows, cols, src_l),
                MatrixView<double>::make(out_d.data(), rows, cols, dst_l), 0);
            TENUON_TEST_CHECK(std::memcmp(out_d.data(), exp_a, total * sizeof(double)) == 0);

            if (cpu_avx2_enabled()) {
                std::vector<double> out_avx(total, 0.0);
                tenuon::ops::detail::matrix_copy_layout_cpu_avx2(
                    MatrixView<const double>::make(src_a, rows, cols, src_l),
                    MatrixView<double>::make(out_avx.data(), rows, cols, dst_l), 0);
                TENUON_TEST_CHECK(std::memcmp(out_avx.data(), exp_a, total * sizeof(double)) == 0);
            }

            const float* src_af = (src_l == Layout::RowMajor) ? af_rm.data() : af_cm.data();
            const float* exp_af = (dst_l == Layout::RowMajor) ? af_rm.data() : af_cm.data();
            std::vector<float> out_f(total, 0.0f);
            matrix_copy_layout_cpu<float>(
                MatrixView<const float>::make(src_af, rows, cols, src_l),
                MatrixView<float>::make(out_f.data(), rows, cols, dst_l), 0);
            TENUON_TEST_CHECK(std::memcmp(out_f.data(), exp_af, total * sizeof(float)) == 0);

            for (Layout b_l : layouts) {
                const double* src_b = (b_l == Layout::RowMajor) ? b_rm.data() : b_cm.data();
                std::vector<double> out_add(total, 0.0);
                matrix_add_layout_cpu<double>(
                    MatrixView<const double>::make(src_a, rows, cols, src_l),
                    MatrixView<const double>::make(src_b, rows, cols, b_l),
                    MatrixView<double>::make(out_add.data(), rows, cols, dst_l), 0);
                if (cpu_avx2_enabled()) {
                    std::vector<double> out_add_avx(total, 0.0);
                    tenuon::ops::detail::matrix_add_layout_cpu_avx2(
                        MatrixView<const double>::make(src_a, rows, cols, src_l),
                        MatrixView<const double>::make(src_b, rows, cols, b_l),
                        MatrixView<double>::make(out_add_avx.data(), rows, cols, dst_l), 0);
                    TENUON_TEST_CHECK(std::memcmp(out_add_avx.data(), out_add.data(), total * sizeof(double)) == 0);
                }
                for (Index r = 0; r < rows; ++r) {
                    for (Index c = 0; c < cols; ++c) {
                        const std::size_t ri = static_cast<std::size_t>(r) * cols + c;
                        const std::size_t di = (dst_l == Layout::RowMajor)
                                                   ? ri
                                                   : (static_cast<std::size_t>(c) * rows + r);
                        const double exact = a_rm[ri] + b_rm[ri];
                        TENUON_TEST_CHECK(std::memcmp(&out_add[di], &exact, sizeof(double)) == 0);
                    }
                }
            }
        }
    }

    if (tenuon::test::has_gpu()) {
        Stream gpu_st(tenuon::test::gpu_backend());
        DeviceBuffer<double> d_a_rm(total, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_b_cm(total, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_out_cm(total, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_add_cm(total, gpu_st, tenuon::test::gpu_backend());
        d_a_rm.copy_from_host(a_rm.data(), total, gpu_st);
        d_b_cm.copy_from_host(b_cm.data(), total, gpu_st);
#if TENUON_GPU_ENABLED
        matrix_copy_layout_cuda<double>(
            MatrixView<const double>::make(d_a_rm.data(), rows, cols, Layout::RowMajor),
            MatrixView<double>::make(d_out_cm.data(), rows, cols, Layout::ColMajor), gpu_st);
        matrix_add_layout_cuda<double>(
            MatrixView<const double>::make(d_a_rm.data(), rows, cols, Layout::RowMajor),
            MatrixView<const double>::make(d_b_cm.data(), rows, cols, Layout::ColMajor),
            MatrixView<double>::make(d_add_cm.data(), rows, cols, Layout::ColMajor), gpu_st);
#endif
        std::vector<double> g_out(total), g_add(total);
        d_out_cm.copy_to_host(g_out.data(), total, gpu_st);
        d_add_cm.copy_to_host(g_add.data(), total, gpu_st);
        gpu_st.synchronize();
        TENUON_TEST_CHECK(std::memcmp(g_out.data(), a_cm.data(), total * sizeof(double)) == 0);
        for (std::size_t k = 0; k < total; ++k) {
            const double exact = a_cm[k] + b_cm[k];
            TENUON_TEST_CHECK(std::memcmp(&g_add[k], &exact, sizeof(double)) == 0);
        }
    }
}

void test_matrix_layout_padded_overlap_and_tall_grid() {
    using namespace tenuon::core;
    using namespace tenuon::ops;

    const Index rows = 37;
    const Index cols = 43;
    const Index pad_a = 5;
    const Index pad_b = 9;
    const Index pad_o = 3;
    const double kSentinel = -9999.25;

    auto make_padded = [&](Layout l, Index pad, int seed) {
        const Index inner = (l == Layout::RowMajor) ? cols : rows;
        const Index outer = (l == Layout::RowMajor) ? rows : cols;
        const Index ld = inner + pad;
        std::vector<double> buf(static_cast<std::size_t>(outer) * static_cast<std::size_t>(ld), kSentinel);
        for (Index r = 0; r < rows; ++r) {
            for (Index c = 0; c < cols; ++c) {
                const double val = std::sin(0.11 * static_cast<double>(r + seed) + 0.07 * static_cast<double>(c));
                const std::size_t off = (l == Layout::RowMajor)
                    ? (static_cast<std::size_t>(r) * static_cast<std::size_t>(ld) + static_cast<std::size_t>(c))
                    : (static_cast<std::size_t>(c) * static_cast<std::size_t>(ld) + static_cast<std::size_t>(r));
                buf[off] = val;
            }
        }
        return std::pair<std::vector<double>, Index>(std::move(buf), ld);
    };

    auto check_padded = [&](const std::vector<double>& buf, Index ld, Layout l, auto expected_fn) {
        const Index inner = (l == Layout::RowMajor) ? cols : rows;
        const Index outer = (l == Layout::RowMajor) ? rows : cols;
        for (Index o = 0; o < outer; ++o) {
            for (Index i = 0; i < ld; ++i) {
                const std::size_t off = static_cast<std::size_t>(o) * static_cast<std::size_t>(ld) + static_cast<std::size_t>(i);
                if (i >= inner) {
                    TENUON_TEST_CHECK(std::memcmp(&buf[off], &kSentinel, sizeof(double)) == 0);
                } else {
                    const Index r = (l == Layout::RowMajor) ? o : i;
                    const Index c = (l == Layout::RowMajor) ? i : o;
                    const double exp_v = expected_fn(r, c);
                    TENUON_TEST_CHECK(std::memcmp(&buf[off], &exp_v, sizeof(double)) == 0);
                }
            }
        }
    };

    const Layout layouts[2] = {Layout::RowMajor, Layout::ColMajor};
    for (Layout la : layouts) {
        auto [a_buf, a_ld] = make_padded(la, pad_a, 1);
        const MatrixView<const double> va{a_buf.data(), rows, cols, a_ld, la};
        auto val_a = [&](Index r, Index c) {
            return std::sin(0.11 * static_cast<double>(r + 1) + 0.07 * static_cast<double>(c));
        };
        auto val_b = [&](Index r, Index c) {
            return std::sin(0.11 * static_cast<double>(r + 17) + 0.07 * static_cast<double>(c));
        };
        for (Layout lo : layouts) {
            const Index out_inner = (lo == Layout::RowMajor) ? cols : rows;
            const Index out_outer = (lo == Layout::RowMajor) ? rows : cols;
            const Index out_ld = out_inner + pad_o;
            std::vector<double> out_buf(static_cast<std::size_t>(out_outer) * static_cast<std::size_t>(out_ld), kSentinel);
            MatrixView<double> vo{out_buf.data(), rows, cols, out_ld, lo};
            matrix_copy_layout_cpu<double>(va, vo, 0);
            check_padded(out_buf, out_ld, lo, val_a);

            if (cpu_avx2_enabled()) {
                std::fill(out_buf.begin(), out_buf.end(), kSentinel);
                tenuon::ops::detail::matrix_copy_layout_cpu_avx2(va, vo, 0);
                check_padded(out_buf, out_ld, lo, val_a);
            }

            for (Layout lb : layouts) {
                auto [b_buf, b_ld] = make_padded(lb, pad_b, 17);
                const MatrixView<const double> vb{b_buf.data(), rows, cols, b_ld, lb};
                std::fill(out_buf.begin(), out_buf.end(), kSentinel);
                matrix_add_layout_cpu<double>(va, vb, vo, 0);
                check_padded(out_buf, out_ld, lo, [&](Index r, Index c) { return val_a(r, c) + val_b(r, c); });

                if (cpu_avx2_enabled()) {
                    std::fill(out_buf.begin(), out_buf.end(), kSentinel);
                    tenuon::ops::detail::matrix_add_layout_cpu_avx2(va, vb, vo, 0);
                    check_padded(out_buf, out_ld, lo, [&](Index r, Index c) { return val_a(r, c) + val_b(r, c); });
                }
            }
        }
    }

    // Identical same-layout in-place copy is a safe no-op; add with out == a works safely.
    const Index n = 16;
    std::vector<double> sq_a(static_cast<std::size_t>(n * n));
    std::vector<double> sq_b(static_cast<std::size_t>(n * n));
    for (std::size_t i = 0; i < sq_a.size(); ++i) {
        sq_a[i] = static_cast<double>(i) * 0.5;
        sq_b[i] = static_cast<double>(i) * -0.25 + 1.0;
    }
    const std::vector<double> sq_a_orig = sq_a;
    matrix_copy_layout_cpu<double>(
        MatrixView<const double>::make(sq_a.data(), n, n, Layout::RowMajor),
        MatrixView<double>::make(sq_a.data(), n, n, Layout::RowMajor), 0);
    TENUON_TEST_CHECK(std::memcmp(sq_a.data(), sq_a_orig.data(), sq_a.size() * sizeof(double)) == 0);

    matrix_add_layout_cpu<double>(
        MatrixView<const double>::make(sq_a.data(), n, n, Layout::RowMajor),
        MatrixView<const double>::make(sq_b.data(), n, n, Layout::RowMajor),
        MatrixView<double>::make(sq_a.data(), n, n, Layout::RowMajor), 0);
    for (std::size_t i = 0; i < sq_a.size(); ++i) {
        const double exact = sq_a_orig[i] + sq_b[i];
        TENUON_TEST_CHECK(std::memcmp(&sq_a[i], &exact, sizeof(double)) == 0);
    }

    // Overlapping cross-layout and shifted padded views must throw std::invalid_argument.
    auto expect_invalid = [](auto&& fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TENUON_TEST_CHECK(threw);
    };
    expect_invalid([&]() {
        matrix_copy_layout_cpu<double>(
            MatrixView<const double>::make(sq_a.data(), n, n, Layout::RowMajor),
            MatrixView<double>::make(sq_a.data(), n, n, Layout::ColMajor), 0);
    });
    expect_invalid([&]() {
        matrix_add_layout_cpu<double>(
            MatrixView<const double>::make(sq_a.data(), n, n, Layout::RowMajor),
            MatrixView<const double>::make(sq_b.data(), n, n, Layout::RowMajor),
            MatrixView<double>::make(sq_a.data(), n, n, Layout::ColMajor), 0);
    });
    expect_invalid([&]() {
        matrix_copy_layout_cpu<double>(
            MatrixView<const double>{sq_a.data(), 4, 4, 6, Layout::RowMajor},
            MatrixView<double>{sq_a.data() + 1, 4, 4, 6, Layout::RowMajor}, 0);
    });
    expect_invalid([&]() {
        matrix_add_layout_cpu<double>(
            MatrixView<const double>{sq_a.data(), 4, 4, 6, Layout::RowMajor},
            MatrixView<const double>{sq_b.data(), 4, 4, 6, Layout::RowMajor},
            MatrixView<double>{sq_a.data() + 1, 4, 4, 6, Layout::RowMajor}, 0);
    });
    if (cpu_avx2_enabled()) {
        expect_invalid([&]() {
            tenuon::ops::detail::matrix_copy_layout_cpu_avx2(
                MatrixView<const double>::make(sq_a.data(), n, n, Layout::RowMajor),
                MatrixView<double>::make(sq_a.data(), n, n, Layout::ColMajor), 0);
        });
        expect_invalid([&]() {
            tenuon::ops::detail::matrix_add_layout_cpu_avx2(
                MatrixView<const double>::make(sq_a.data(), n, n, Layout::RowMajor),
                MatrixView<const double>::make(sq_b.data(), n, n, Layout::RowMajor),
                MatrixView<double>::make(sq_a.data(), n, n, Layout::ColMajor), 0);
        });
    }

    if (tenuon::test::has_gpu()) {
#if TENUON_GPU_ENABLED
        Stream gpu_st(tenuon::test::gpu_backend());
        // Test padded same-layout and cross-layout copy/add on GPU.
        auto [h_a_pad, ld_a_pad] = make_padded(Layout::RowMajor, pad_a, 1);
        auto [h_b_pad, ld_b_pad] = make_padded(Layout::RowMajor, pad_b, 17);
        const Index out_rm_ld = cols + pad_o;
        const Index out_cm_ld = rows + pad_o;
        std::vector<double> h_out_rm(static_cast<std::size_t>(rows) * static_cast<std::size_t>(out_rm_ld), kSentinel);
        std::vector<double> h_out_cm(static_cast<std::size_t>(cols) * static_cast<std::size_t>(out_cm_ld), kSentinel);
        DeviceBuffer<double> d_a_pad(h_a_pad.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_b_pad(h_b_pad.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_out_rm(h_out_rm.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<double> d_out_cm(h_out_cm.size(), gpu_st, tenuon::test::gpu_backend());
        d_a_pad.copy_from_host(h_a_pad.data(), h_a_pad.size(), gpu_st);
        d_b_pad.copy_from_host(h_b_pad.data(), h_b_pad.size(), gpu_st);
        d_out_rm.copy_from_host(h_out_rm.data(), h_out_rm.size(), gpu_st);
        d_out_cm.copy_from_host(h_out_cm.data(), h_out_cm.size(), gpu_st);

        const MatrixView<const double> da_v{d_a_pad.data(), rows, cols, ld_a_pad, Layout::RowMajor};
        const MatrixView<const double> db_v{d_b_pad.data(), rows, cols, ld_b_pad, Layout::RowMajor};
        const MatrixView<double> do_rm{d_out_rm.data(), rows, cols, out_rm_ld, Layout::RowMajor};
        const MatrixView<double> do_cm{d_out_cm.data(), rows, cols, out_cm_ld, Layout::ColMajor};

        matrix_copy_layout_cuda<double>(da_v, do_rm, gpu_st);
        matrix_copy_layout_cuda<double>(da_v, do_cm, gpu_st);
        d_out_rm.copy_to_host(h_out_rm.data(), h_out_rm.size(), gpu_st);
        d_out_cm.copy_to_host(h_out_cm.data(), h_out_cm.size(), gpu_st);
        gpu_st.synchronize();
        auto val_a = [&](Index r, Index c) {
            return std::sin(0.11 * static_cast<double>(r + 1) + 0.07 * static_cast<double>(c));
        };
        auto val_b = [&](Index r, Index c) {
            return std::sin(0.11 * static_cast<double>(r + 17) + 0.07 * static_cast<double>(c));
        };
        check_padded(h_out_rm, out_rm_ld, Layout::RowMajor, val_a);
        check_padded(h_out_cm, out_cm_ld, Layout::ColMajor, val_a);

        std::fill(h_out_rm.begin(), h_out_rm.end(), kSentinel);
        std::fill(h_out_cm.begin(), h_out_cm.end(), kSentinel);
        d_out_rm.copy_from_host(h_out_rm.data(), h_out_rm.size(), gpu_st);
        d_out_cm.copy_from_host(h_out_cm.data(), h_out_cm.size(), gpu_st);
        matrix_add_layout_cuda<double>(da_v, db_v, do_rm, gpu_st);
        matrix_add_layout_cuda<double>(da_v, db_v, do_cm, gpu_st);
        d_out_rm.copy_to_host(h_out_rm.data(), h_out_rm.size(), gpu_st);
        d_out_cm.copy_to_host(h_out_cm.data(), h_out_cm.size(), gpu_st);
        gpu_st.synchronize();
        check_padded(h_out_rm, out_rm_ld, Layout::RowMajor, [&](Index r, Index c) { return val_a(r, c) + val_b(r, c); });
        check_padded(h_out_cm, out_cm_ld, Layout::ColMajor, [&](Index r, Index c) { return val_a(r, c) + val_b(r, c); });

        // Overlap rejection on GPU.
        expect_invalid([&]() {
            matrix_copy_layout_cuda<double>(
                MatrixView<const double>::make(d_out_rm.data(), n, n, Layout::RowMajor),
                MatrixView<double>::make(d_out_rm.data(), n, n, Layout::ColMajor), gpu_st);
        });
        expect_invalid([&]() {
            matrix_add_layout_cuda<double>(
                MatrixView<const double>::make(d_out_rm.data(), n, n, Layout::RowMajor),
                MatrixView<const double>::make(d_b_pad.data(), n, n, Layout::RowMajor),
                MatrixView<double>::make(d_out_rm.data(), n, n, Layout::ColMajor), gpu_st);
        });

        // Tall narrow matrix exceeding grid.y limit (65535 tiles of 32 rows).
        const Index tall_rows = 65536 * 32 + 32;
        const Index tall_cols = 2;
        const std::size_t tall_total = static_cast<std::size_t>(tall_rows) * static_cast<std::size_t>(tall_cols);
        std::vector<float> h_tall_rm(tall_total);
        std::vector<float> h_tall_cm_b(tall_total);
        for (Index r = 0; r < tall_rows; ++r) {
            const float f0 = static_cast<float>(r & 1023) * 0.25f + 1.0f;
            const float f1 = static_cast<float>((r + 7) & 1023) * -0.5f + 3.0f;
            h_tall_rm[static_cast<std::size_t>(r) * 2U + 0U] = f0;
            h_tall_rm[static_cast<std::size_t>(r) * 2U + 1U] = f1;
            h_tall_cm_b[static_cast<std::size_t>(r)] = 2.0f;
            h_tall_cm_b[static_cast<std::size_t>(tall_rows) + static_cast<std::size_t>(r)] = -1.5f;
        }
        DeviceBuffer<float> d_tall_rm(tall_total, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<float> d_tall_cm(tall_total, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<float> d_tall_b(tall_total, gpu_st, tenuon::test::gpu_backend());
        d_tall_rm.copy_from_host(h_tall_rm.data(), tall_total, gpu_st);
        d_tall_b.copy_from_host(h_tall_cm_b.data(), tall_total, gpu_st);

        matrix_copy_layout_cuda<float>(
            MatrixView<const float>::make(d_tall_rm.data(), tall_rows, tall_cols, Layout::RowMajor),
            MatrixView<float>::make(d_tall_cm.data(), tall_rows, tall_cols, Layout::ColMajor),
            gpu_st);
        std::vector<float> h_tall_out(tall_total, 0.0f);
        d_tall_cm.copy_to_host(h_tall_out.data(), tall_total, gpu_st);
        gpu_st.synchronize();
        for (Index r : {0, 1, 65535 * 32 - 1, 65535 * 32, tall_rows - 1}) {
            TENUON_TEST_CHECK(h_tall_out[static_cast<std::size_t>(r)] == h_tall_rm[static_cast<std::size_t>(r) * 2U]);
            TENUON_TEST_CHECK(h_tall_out[static_cast<std::size_t>(tall_rows) + static_cast<std::size_t>(r)] ==
                              h_tall_rm[static_cast<std::size_t>(r) * 2U + 1U]);
        }

        matrix_add_layout_cuda<float>(
            MatrixView<const float>::make(d_tall_rm.data(), tall_rows, tall_cols, Layout::RowMajor),
            MatrixView<const float>::make(d_tall_b.data(), tall_rows, tall_cols, Layout::ColMajor),
            MatrixView<float>::make(d_tall_cm.data(), tall_rows, tall_cols, Layout::ColMajor),
            gpu_st);
        d_tall_cm.copy_to_host(h_tall_out.data(), tall_total, gpu_st);
        gpu_st.synchronize();
        for (Index r : {0, 1, 65535 * 32 - 1, 65535 * 32, tall_rows - 1}) {
            TENUON_TEST_CHECK(h_tall_out[static_cast<std::size_t>(r)] ==
                              h_tall_rm[static_cast<std::size_t>(r) * 2U] + 2.0f);
            TENUON_TEST_CHECK(h_tall_out[static_cast<std::size_t>(tall_rows) + static_cast<std::size_t>(r)] ==
                              h_tall_rm[static_cast<std::size_t>(r) * 2U + 1U] - 1.5f);
        }
#endif
    }
}

}  // namespace

int main() {
    test_stokes_theorem_equivalence();
    test_on_plane_jump_limits();
    test_far_field_monotonic_convergence();
    test_closed_sphere_greens_identity();
    test_pair_system_operator();
    test_laplace_avx2_matches_scalar();
    test_double_sets_and_velocities();
    test_matrix_layout_ops();
    test_matrix_layout_padded_overlap_and_tall_grid();
    std::cout << "test_laplace_polygon: passed\n";
    return 0;
}
