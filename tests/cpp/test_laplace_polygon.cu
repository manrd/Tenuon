// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

#include "tenuon/core/config.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/ops/biot_savart.cuh"
#include "tenuon/ops/dispatch.hpp"
#include "tenuon/ops/laplace_polygon.cuh"
#include "tenuon/ops/laplace_polygon_avx2.hpp"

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

    // Full CUDA vs CPU parity for matrices, eval, and tiled single_matvec.
    if (has_cuda_backend()) {
        Stream gpu_st(Backend::Cuda);
        DeviceBuffer<double> d_corners(corners.size(), gpu_st, Backend::Cuda);
        DeviceBuffer<double> d_targets(6U, gpu_st, Backend::Cuda);
        DeviceBuffer<Polygon3DElement<double>> d_elems(static_cast<std::size_t>(n_polys), gpu_st, Backend::Cuda);
        DeviceBuffer<double> d_ones(static_cast<std::size_t>(n_polys), gpu_st, Backend::Cuda);
        DeviceBuffer<double> d_phi(2U, gpu_st, Backend::Cuda);
        DeviceBuffer<double> d_mat_d(mat_d.size(), gpu_st, Backend::Cuda);
        DeviceBuffer<double> d_mat_s(mat_s.size(), gpu_st, Backend::Cuda);
        DeviceBuffer<double> d_sigma(sigma.size(), gpu_st, Backend::Cuda);
        DeviceBuffer<double> d_rhs(rhs_mf.size(), gpu_st, Backend::Cuda);

        d_corners.copy_from_host(corners.data(), corners.size(), gpu_st);
        d_targets.copy_from_host(targets, 6U, gpu_st);
        d_ones.copy_from_host(ones.data(), ones.size(), gpu_st);
        d_sigma.copy_from_host(sigma.data(), sigma.size(), gpu_st);

#if TENUON_CUDA_ENABLED
        precompute_polygons_3d_from_corners_cuda<double>(d_corners.data(), n_polys, d_elems.data(), gpu_st);
        laplace_polygon_eval(
            {d_targets.data(), 2},
            {d_elems.data(), nullptr, d_ones.data(), n_polys},
            0.0,
            PlaneLimit::MinusNormal,
            std::numeric_limits<double>::infinity(),
            FarFieldMode::Quadrupole,
            {d_phi.data(), nullptr, 2},
            Backend::Cuda,
            gpu_st);
        laplace_polygon_matrices<double>(
            {d_targets.data(), 2},
            {d_elems.data(), n_polys},
            PlaneLimit::MinusNormal,
            5.0,
            FarFieldMode::Quadrupole,
            MatrixView<double>::make(d_mat_d.data(), 2, n_polys, Layout::RowMajor),
            MatrixView<double>::make(d_mat_s.data(), 2, n_polys, Layout::RowMajor),
            Backend::Cuda,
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

    if (has_cuda_backend()) {
        Stream gpu_st(Backend::Cuda);
        DeviceBuffer<double> d_ca(corners_a.size(), gpu_st, Backend::Cuda);
        DeviceBuffer<double> d_cb(corners_b.size(), gpu_st, Backend::Cuda);
        DeviceBuffer<double> d_t(targets.size(), gpu_st, Backend::Cuda);
        DeviceBuffer<Polygon3DElement<double>> d_ea(static_cast<std::size_t>(n_polys), gpu_st, Backend::Cuda);
        DeviceBuffer<Polygon3DElement<double>> d_eb(static_cast<std::size_t>(n_polys), gpu_st, Backend::Cuda);
        DeviceBuffer<double> d_sig(sigma.size(), gpu_st, Backend::Cuda);
        DeviceBuffer<double> d_out_d(mat_sz, gpu_st, Backend::Cuda);
        DeviceBuffer<float> d_out_d32(mat_sz, gpu_st, Backend::Cuda);
        DeviceBuffer<double> d_out_r(rhs_sz, gpu_st, Backend::Cuda);

        d_ca.copy_from_host(corners_a.data(), corners_a.size(), gpu_st);
        d_cb.copy_from_host(corners_b.data(), corners_b.size(), gpu_st);
        d_t.copy_from_host(targets.data(), targets.size(), gpu_st);
        d_sig.copy_from_host(sigma.data(), sigma.size(), gpu_st);

#if TENUON_CUDA_ENABLED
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

}  // namespace

int main() {
    test_stokes_theorem_equivalence();
    test_on_plane_jump_limits();
    test_far_field_monotonic_convergence();
    test_closed_sphere_greens_identity();
    test_pair_system_operator();
    test_laplace_avx2_matches_scalar();
    std::cout << "test_laplace_polygon: passed\n";
    return 0;
}
