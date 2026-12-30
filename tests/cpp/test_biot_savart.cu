// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "tenuon/core/config.hpp"
#include "gpu_test_backend.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/ops/biot_savart.cuh"
#include "tenuon/ops/biot_savart_avx2.hpp"
#include "tenuon/ops/biot_savart_loop.cuh"
#include "tenuon/ops/biot_savart_loop_avx2.hpp"
#include "tenuon/ops/biot_savart_vjp.cuh"
#include "tenuon/ops/biot_savart_vjp_avx2.hpp"
#include "tenuon/ops/biot_savart_vjp_forms.hpp"
#include "tenuon/ops/dispatch.hpp"

#define TENUON_TEST_CHECK(cond)                                                 \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__      \
                      << ": " << #cond << "\n";                                 \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

namespace {

template <typename Real>
void test_midpoint_and_ray_limits() {
    using namespace tenuon::core;
    using namespace tenuon::ops;

    // Very long segment along +x: midpoint limit must match 2D regularized line integral
    // u_z = (Gamma / (2*pi)) * h / (h^2 + rc^2).
    const double gamma = 2.75;
    const double rc = 0.2;
    const double h = 0.35;
    const double half_L = 1.0e5;

    const SegmentSource<double> seg{
        {-half_L, 0.0, 0.0, gamma * Math<double>::inv_4pi()},
        {half_L, 0.0, 0.0, rc * rc},
    };
    const Vec3<double> p{0.0, h, 0.0};
    const double expected_uz = (gamma / (2.0 * Math<double>::pi())) * h / (h * h + rc * rc);

    const auto u_scully = eval_biot_savart_segment<double, Regularization::FiniteScully>(p, seg);
    TENUON_TEST_CHECK(std::abs(u_scully.x) < 1e-14);
    TENUON_TEST_CHECK(std::abs(u_scully.y) < 1e-14);
    TENUON_TEST_CHECK(std::abs(u_scully.z - expected_uz) / expected_uz < 1e-9);

    const auto u_alg = eval_biot_savart_segment<double, Regularization::Algebraic>(p, seg);
    TENUON_TEST_CHECK(std::abs(u_alg.z - expected_uz) / expected_uz < 1e-9);

    // Long segment [0, L] along +x must match semi-infinite ray from 0 along +x
    // at points both in front (x > 0) and behind (x < 0) the origin.
    const double L = 1.0e5;
    const SegmentSource<double> long_seg{
        {0.0, 0.0, 0.0, gamma * Math<double>::inv_4pi()},
        {L, 0.0, 0.0, rc * rc},
    };
    const RaySource<double> ray{
        {0.0, 0.0, 0.0, gamma * Math<double>::inv_4pi()},
        {1.0, 0.0, 0.0, rc * rc},
    };

    const Vec3<double> test_pts[] = {
        {1.2, 0.4, -0.3},
        {-0.8, 0.5, 0.2},
        {0.0, 0.25, 0.0},
    };
    for (const auto& pt : test_pts) {
        const auto us = eval_biot_savart_segment<double, Regularization::FiniteScully>(pt, long_seg);
        const auto ur = eval_biot_savart_ray<double, Regularization::FiniteScully>(pt, ray);
        const double err = norm(us - ur) / std::max(norm(ur), 1e-12);
        TENUON_TEST_CHECK(err < 1e-8);
    }

    // Verify algebraic ray matches algebraic long segment in the unregularized limit (rc = 0)
    // and far along the ray (a >> h, rc) where both match the 2D regularized line integral.
    const SegmentSource<double> long_seg_exact{
        {0.0, 0.0, 0.0, gamma * Math<double>::inv_4pi()},
        {L, 0.0, 0.0, 0.0},
    };
    const RaySource<double> ray_exact{
        {0.0, 0.0, 0.0, gamma * Math<double>::inv_4pi()},
        {1.0, 0.0, 0.0, 0.0},
    };
    const Vec3<double> front_pt{1.5, 0.6, 0.0};
    const auto us_a0 = eval_biot_savart_segment<double, Regularization::Algebraic>(front_pt, long_seg_exact);
    const auto ur_a0 = eval_biot_savart_ray<double, Regularization::Algebraic>(front_pt, ray_exact);
    TENUON_TEST_CHECK(norm(us_a0 - ur_a0) / norm(ur_a0) < 1e-8);

    const Vec3<double> far_along{100.0, h, 0.0};
    const auto us_af = eval_biot_savart_segment<double, Regularization::Algebraic>(far_along, long_seg);
    const auto ur_af = eval_biot_savart_ray<double, Regularization::Algebraic>(far_along, ray);
    TENUON_TEST_CHECK(norm(us_af - ur_af) / norm(ur_af) < 1e-5);
    TENUON_TEST_CHECK(std::abs(ur_af.z - expected_uz) / expected_uz < 1e-4);

    // Verify exactness of unregularized Biot-Savart against analytical formula for unit segment.
    const SegmentSource<Real> unit_seg{
        {Real(0), Real(0), Real(0), Math<Real>::inv_4pi()},
        {Real(1), Real(0), Real(0), Real(0)},
    };
    const Vec3<Real> pm{Real(0.5), Real(1.0), Real(0)};
    const auto um = eval_biot_savart_segment<Real, Regularization::FiniteScully>(pm, unit_seg);
    const double exact_z = (1.0 / (4.0 * Math<double>::pi())) * (1.0 / std::sqrt(1.25));
    const double tol = std::is_same_v<Real, float> ? 1e-5 : 1e-14;
    TENUON_TEST_CHECK(std::abs(static_cast<double>(um.z) - exact_z) < tol);

    // Far-field short segment (dt > 0, nearly equal unit vectors r1/n1 and r2/n2).
    const SegmentSource<double> short_seg{
        {-1.0e-3, 0.0, 0.0, Math<double>::inv_4pi()},
        {1.0e-3, 0.0, 0.0, 0.0},
    };
    const Vec3<double> far_pt{0.0, 1.0e3, 0.0};
    const auto u_far = eval_biot_savart_segment<double, Regularization::FiniteScully>(far_pt, short_seg);
    // Exact dipole limit: (Gamma / 4*pi) * L / h^2 = (1/(4*pi)) * 2e-3 / 1e6 = 2e-9 / (4*pi)
    const double exact_far = Math<double>::inv_4pi() * (2.0e-3 / (1.0e6 * std::sqrt(1.0 + 1.0e-12)));
    TENUON_TEST_CHECK(std::abs(u_far.z - exact_far) / exact_far < 1e-12);

    // Ray Cutoff returns zero inside tol and exact law outside.
    const RaySource<double> cut_ray{
        {0.0, 0.0, 0.0, Math<double>::inv_4pi()},
        {1.0, 0.0, 0.0, 0.05 * 0.05},
    };
    const auto u_in = eval_biot_savart_ray<double, Regularization::Cutoff>({2.0, 0.02, 0.0}, cut_ray);
    TENUON_TEST_CHECK(norm(u_in) == 0.0);
    const auto u_origin = eval_biot_savart_ray<double, Regularization::Cutoff>({-0.02, 0.01, 0.0}, cut_ray);
    TENUON_TEST_CHECK(norm(u_origin) == 0.0);
    const auto u_out_cut = eval_biot_savart_ray<double, Regularization::Cutoff>({1.5, 0.5, 0.0}, cut_ray);
    const RaySource<double> zero_ray{
        {0.0, 0.0, 0.0, Math<double>::inv_4pi()},
        {1.0, 0.0, 0.0, 0.0},
    };
    const auto u_out_exact = eval_biot_savart_ray<double, Regularization::FiniteScully>({1.5, 0.5, 0.0}, zero_ray);
    TENUON_TEST_CHECK(norm(u_out_cut - u_out_exact) / norm(u_out_exact) < 1e-14);
}

template <typename Real>
void test_reduce_and_matrix_parity() {
    using namespace tenuon::core;
    using namespace tenuon::ops;

    constexpr Index kNt = 96;
    constexpr Index kNs = 128;

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(-2.0, 2.0);
    std::uniform_real_distribution<double> rc_dist(0.02, 0.15);

    std::vector<Real> h_targets(kNt * 3);
    std::vector<Real> h_normals(kNt * 3);
    std::vector<Real> h_a(kNs * 3);
    std::vector<Real> h_b(kNs * 3);
    std::vector<Real> h_gamma(kNs);
    std::vector<Real> h_rc(kNs);

    for (Index i = 0; i < kNt; ++i) {
        h_targets[3 * i + 0] = static_cast<Real>(dist(rng));
        h_targets[3 * i + 1] = static_cast<Real>(dist(rng));
        h_targets[3 * i + 2] = static_cast<Real>(dist(rng));
        const double nx = dist(rng);
        const double ny = dist(rng);
        const double nz = dist(rng);
        const double inv = 1.0 / std::sqrt(nx * nx + ny * ny + nz * nz + 1e-12);
        h_normals[3 * i + 0] = static_cast<Real>(nx * inv);
        h_normals[3 * i + 1] = static_cast<Real>(ny * inv);
        h_normals[3 * i + 2] = static_cast<Real>(nz * inv);
    }
    for (Index j = 0; j < kNs; ++j) {
        h_a[3 * j + 0] = static_cast<Real>(dist(rng));
        h_a[3 * j + 1] = static_cast<Real>(dist(rng));
        h_a[3 * j + 2] = static_cast<Real>(dist(rng));
        h_b[3 * j + 0] = h_a[3 * j + 0] + static_cast<Real>(0.3 + 0.2 * dist(rng));
        h_b[3 * j + 1] = h_a[3 * j + 1] + static_cast<Real>(0.3 + 0.2 * dist(rng));
        h_b[3 * j + 2] = h_a[3 * j + 2] + static_cast<Real>(0.3 + 0.2 * dist(rng));
        h_gamma[j] = static_cast<Real>(dist(rng));
        h_rc[j] = static_cast<Real>(rc_dist(rng));
    }

    Stream cpu_st(Backend::Cpu);
    std::vector<Real> out_cpu(kNt * 3, Real(0));
    biot_savart_segment_eval<Real>(
        {h_targets.data(), kNt},
        {h_a.data(), h_b.data(), h_gamma.data(), h_rc.data(), Real(0), kNs},
        {out_cpu.data(), kNt},
        Regularization::FiniteScully,
        Backend::Cpu,
        cpu_st);

    // Check matrix assembly in both RowMajor and ColMajor matches dot(eval, normal).
    std::vector<Real> mat_row(static_cast<std::size_t>(kNt) * kNs, Real(0));
    std::vector<Real> mat_col(static_cast<std::size_t>(kNt) * kNs, Real(0));
    biot_savart_segment_matrix<Real>(
        {h_targets.data(), h_normals.data(), kNt},
        {h_a.data(), h_b.data(), nullptr, h_rc.data(), Real(0), kNs},
        MatrixView<Real>::make(mat_row.data(), kNt, kNs, Layout::RowMajor),
        Regularization::FiniteScully,
        Backend::Cpu,
        cpu_st);
    biot_savart_segment_matrix<Real>(
        {h_targets.data(), h_normals.data(), kNt},
        {h_a.data(), h_b.data(), nullptr, h_rc.data(), Real(0), kNs},
        MatrixView<Real>::make(mat_col.data(), kNt, kNs, Layout::ColMajor),
        Regularization::FiniteScully,
        Backend::Cpu,
        cpu_st);

    const auto row_v = MatrixView<Real>::make(mat_row.data(), kNt, kNs, Layout::RowMajor);
    const auto col_v = MatrixView<Real>::make(mat_col.data(), kNt, kNs, Layout::ColMajor);
    double num_sq = 0.0;
    double den_sq = 0.0;
    for (Index i = 0; i < kNt; ++i) {
        double mat_dot = 0.0;
        for (Index j = 0; j < kNs; ++j) {
            TENUON_TEST_CHECK(std::abs(row_v.at(i, j) - col_v.at(i, j)) == Real(0));
            mat_dot += static_cast<double>(row_v.at(i, j)) * static_cast<double>(h_gamma[j]);
        }
        const double eval_dot =
            static_cast<double>(out_cpu[3 * i + 0]) * static_cast<double>(h_normals[3 * i + 0]) +
            static_cast<double>(out_cpu[3 * i + 1]) * static_cast<double>(h_normals[3 * i + 1]) +
            static_cast<double>(out_cpu[3 * i + 2]) * static_cast<double>(h_normals[3 * i + 2]);
        const double diff = mat_dot - eval_dot;
        num_sq += diff * diff;
        den_sq += eval_dot * eval_dot;
    }
    const double rel_l2 = std::sqrt(num_sq / std::max(den_sq, 1e-30));
    const double tol = std::is_same_v<Real, float> ? 1e-5 : 1e-12;
    TENUON_TEST_CHECK(rel_l2 < tol);

    if (tenuon::test::has_gpu()) {
        Stream gpu_st(tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_targets(kNt * 3, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_a(kNs * 3, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_b(kNs * 3, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_gamma(kNs, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_rc(kNs, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_out(kNt * 3, gpu_st, tenuon::test::gpu_backend());

        d_targets.copy_from_host(h_targets.data(), h_targets.size(), gpu_st);
        d_a.copy_from_host(h_a.data(), h_a.size(), gpu_st);
        d_b.copy_from_host(h_b.data(), h_b.size(), gpu_st);
        d_gamma.copy_from_host(h_gamma.data(), h_gamma.size(), gpu_st);
        d_rc.copy_from_host(h_rc.data(), h_rc.size(), gpu_st);

        biot_savart_segment_eval<Real>(
            {d_targets.data(), kNt},
            {d_a.data(), d_b.data(), d_gamma.data(), d_rc.data(), Real(0), kNs},
            {d_out.data(), kNt},
            Regularization::FiniteScully,
            tenuon::test::gpu_backend(),
            gpu_st);

        std::vector<Real> out_gpu(kNt * 3, Real(0));
        d_out.copy_to_host(out_gpu.data(), out_gpu.size(), gpu_st);
        gpu_st.synchronize();

        double g_num = 0.0;
        double g_den = 0.0;
        for (std::size_t idx = 0; idx < out_cpu.size(); ++idx) {
            const double diff = static_cast<double>(out_gpu[idx]) - static_cast<double>(out_cpu[idx]);
            g_num += diff * diff;
            g_den += static_cast<double>(out_cpu[idx]) * static_cast<double>(out_cpu[idx]);
        }
        const double gpu_rel = std::sqrt(g_num / std::max(g_den, 1e-30));
        TENUON_TEST_CHECK(gpu_rel < tol);
    }
}

template <typename Real>
void test_2d_proj_and_open_polyline() {
    using namespace tenuon::core;
    using namespace tenuon::ops;

    constexpr Index kNt = 37;  // Non-multiple of 32 and 4.
    constexpr Index kNs = 29;
    std::mt19937 rng(909);
    std::uniform_real_distribution<double> dist(-2.5, 2.5);
    std::uniform_real_distribution<double> rc_dist(0.001, 0.05);

    std::vector<Real> targets(kNt * 3), normals(kNt * 3);
    std::vector<Real> sources2d(kNs * 3), strength(kNs), rc2_src(kNs), target_rc2(kNt);
    std::vector<std::int32_t> src_group(kNs), target_group(kNt), col_index(kNs);
    const Index n_cols = 11;

    for (Index i = 0; i < kNt; ++i) {
        targets[3 * i + 0] = static_cast<Real>(dist(rng));
        targets[3 * i + 1] = static_cast<Real>(dist(rng));
        targets[3 * i + 2] = static_cast<Real>(dist(rng));
        const double nx = dist(rng), ny = dist(rng), nz = dist(rng);
        const double inv = 1.0 / std::sqrt(nx * nx + ny * ny + nz * nz + 1e-12);
        normals[3 * i + 0] = static_cast<Real>(nx * inv);
        normals[3 * i + 1] = static_cast<Real>(ny * inv);
        normals[3 * i + 2] = static_cast<Real>(nz * inv);
        target_group[i] = static_cast<std::int32_t>(i % 3);
        target_rc2[i] = static_cast<Real>(rc_dist(rng));
    }
    for (Index j = 0; j < kNs; ++j) {
        sources2d[3 * j + 0] = static_cast<Real>(dist(rng));
        sources2d[3 * j + 1] = static_cast<Real>(dist(rng));
        sources2d[3 * j + 2] = static_cast<Real>(dist(rng));
        strength[j] = static_cast<Real>(dist(rng));
        rc2_src[j] = static_cast<Real>(rc_dist(rng));
        src_group[j] = static_cast<std::int32_t>(j % 3);
        col_index[j] = static_cast<std::int32_t>(j % n_cols);
    }

    const Vec3<Real> axis{Real(1), Real(0), Real(0)};
    const TargetCoreView<Real> tc_cross{target_group.data(), target_rc2.data(), true};
    const Line2DSourceView<Real> l2d{sources2d.data(), strength.data(), rc2_src.data(), Real(0), src_group.data(), kNs};

    std::vector<Real> out_2d(kNt, Real(0));
    biot_savart_2d_proj_cpu<Real>({targets.data(), normals.data(), kNt}, l2d, axis, tc_cross, out_2d.data(), 1);
    const double inv_2pi = 2.0 * Math<double>::inv_4pi();
    const double tol = std::is_same_v<Real, float> ? 1e-5 : 1e-13;
    for (Index i = 0; i < kNt; ++i) {
        double ref = 0.0;
        for (Index j = 0; j < kNs; ++j) {
            const double rx = static_cast<double>(targets[3 * i + 0]) - static_cast<double>(sources2d[3 * j + 0]);
            const double ry = static_cast<double>(targets[3 * i + 1]) - static_cast<double>(sources2d[3 * j + 1]);
            const double rz = static_cast<double>(targets[3 * i + 2]) - static_cast<double>(sources2d[3 * j + 2]);
            const double vy = -rz;
            const double vz = ry;
            const double c2 = static_cast<double>(rc2_src[j]) +
                ((target_group[i] != src_group[j]) ? static_cast<double>(target_rc2[i]) : 0.0);
            const double denom = rx * rx + ry * ry + rz * rz + c2;
            ref += (vy * static_cast<double>(normals[3 * i + 1]) + vz * static_cast<double>(normals[3 * i + 2])) *
                (inv_2pi * static_cast<double>(strength[j]) / denom);
        }
        TENUON_TEST_CHECK(std::abs(static_cast<double>(out_2d[i]) - ref) < tol * (1.0 + std::abs(ref)));
    }

    // Build 6-vertex polylines with zero-length end legs on alternating sources.
    constexpr Index kNv = 6;
    std::vector<Real> verts(static_cast<std::size_t>(kNs) * kNv * 3U);
    std::vector<Real> ray_dir(kNs * 3);
    for (Index j = 0; j < kNs; ++j) {
        const std::size_t base = static_cast<std::size_t>(j) * kNv * 3U;
        Vec3<Real> cur{static_cast<Real>(dist(rng)), static_cast<Real>(dist(rng)), static_cast<Real>(dist(rng))};
        for (Index m = 0; m < kNv; ++m) {
            if (m == 1 && (j % 2 == 0)) {
                // Zero-length duplicate edge to verify graceful skip.
            } else if (m > 0) {
                cur.x += static_cast<Real>(0.25 + 0.1 * dist(rng));
                cur.y += static_cast<Real>(0.15 * dist(rng));
                cur.z += static_cast<Real>(0.1 * dist(rng));
            }
            verts[base + 3 * m + 0] = cur.x;
            verts[base + 3 * m + 1] = cur.y;
            verts[base + 3 * m + 2] = cur.z;
        }
        const double dx = 1.0, dy = 0.05 * dist(rng), dz = 0.05 * dist(rng);
        const double inv = 1.0 / std::sqrt(dx * dx + dy * dy + dz * dz);
        ray_dir[3 * j + 0] = static_cast<Real>(dx * inv);
        ray_dir[3 * j + 1] = static_cast<Real>(dy * inv);
        ray_dir[3 * j + 2] = static_cast<Real>(dz * inv);
    }

    const OpenPolylineView<Real> poly_eval{
        verts.data(), kNv, ray_dir.data(), strength.data(), rc2_src.data(), Real(0),
        src_group.data(), nullptr, kNs};
    std::vector<Real> vel_poly(kNt * 3, Real(0));
    biot_savart_open_polyline_eval_cpu<Real>(
        {targets.data(), kNt}, poly_eval, tc_cross, {vel_poly.data(), kNt},
        true, true, Regularization::FiniteScully, AccumulateMode::Auto, 1);

    // Compare against explicit segment + ray summation.
    for (Index i = 0; i < kNt; ++i) {
        const Vec3<Real> xp{targets[3 * i + 0], targets[3 * i + 1], targets[3 * i + 2]};
        Vec3<double> ref = Vec3<double>::zero();
        for (Index j = 0; j < kNs; ++j) {
            const Real rc2_eff = rc2_src[j] + ((target_group[i] != src_group[j]) ? target_rc2[i] : Real(0));
            const std::size_t base = static_cast<std::size_t>(j) * kNv * 3U;
            const Real w = strength[j] * Math<Real>::inv_4pi();
            const RaySource<Real> r_start{
                {verts[base], verts[base + 1], verts[base + 2], w},
                {ray_dir[3 * j], ray_dir[3 * j + 1], ray_dir[3 * j + 2], rc2_eff}};
            const std::size_t last = base + static_cast<std::size_t>(kNv - 1) * 3U;
            const RaySource<Real> r_end{
                {verts[last], verts[last + 1], verts[last + 2], w},
                {ray_dir[3 * j], ray_dir[3 * j + 1], ray_dir[3 * j + 2], rc2_eff}};
            auto add_v = [&](const Vec3<Real>& v) {
                ref.x += static_cast<double>(v.x);
                ref.y += static_cast<double>(v.y);
                ref.z += static_cast<double>(v.z);
            };
            const auto vs = eval_biot_savart_ray<Real, Regularization::FiniteScully>(xp, r_start);
            add_v({-vs.x, -vs.y, -vs.z});
            for (Index m = 0; m < kNv - 1; ++m) {
                const std::size_t o0 = base + static_cast<std::size_t>(m) * 3U;
                const std::size_t o1 = o0 + 3U;
                const SegmentSource<Real> seg{
                    {verts[o0], verts[o0 + 1], verts[o0 + 2], w},
                    {verts[o1], verts[o1 + 1], verts[o1 + 2], rc2_eff}};
                add_v(eval_biot_savart_segment<Real, Regularization::FiniteScully>(xp, seg));
            }
            add_v(eval_biot_savart_ray<Real, Regularization::FiniteScully>(xp, r_end));
        }
        TENUON_TEST_CHECK(std::abs(static_cast<double>(vel_poly[3 * i + 0]) - ref.x) < tol * (1.0 + std::abs(ref.x)));
        TENUON_TEST_CHECK(std::abs(static_cast<double>(vel_poly[3 * i + 1]) - ref.y) < tol * (1.0 + std::abs(ref.y)));
        TENUON_TEST_CHECK(std::abs(static_cast<double>(vel_poly[3 * i + 2]) - ref.z) < tol * (1.0 + std::abs(ref.z)));
    }

    // Matrix with column scatter + scale + ColMajor vs tensor contraction.
    std::vector<Real> tens(static_cast<std::size_t>(kNt) * kNs * 3U, Real(0));
    const OpenPolylineView<Real> poly_tens{
        verts.data(), kNv, ray_dir.data(), strength.data(), rc2_src.data(), Real(0),
        src_group.data(), nullptr, kNs};
    biot_savart_open_polyline_tensor_cpu<Real>(
        {targets.data(), kNt}, poly_tens, tc_cross, tens.data(),
        true, true, Regularization::FiniteScully, 1);

    std::vector<Real> mat_col(static_cast<std::size_t>(kNt) * n_cols, Real(0));
    const OpenPolylineView<Real> poly_mat{
        verts.data(), kNv, ray_dir.data(), strength.data(), rc2_src.data(), Real(0),
        src_group.data(), col_index.data(), kNs};
    biot_savart_open_polyline_matrix_cpu<Real>(
        {targets.data(), normals.data(), kNt}, poly_mat, tc_cross,
        MatrixView<Real>::make(mat_col.data(), kNt, n_cols, Layout::ColMajor),
        true, true, Regularization::FiniteScully, 1);

    const auto mv = MatrixView<Real>::make(mat_col.data(), kNt, n_cols, Layout::ColMajor);
    for (Index i = 0; i < kNt; ++i) {
        std::vector<double> ref_row(static_cast<std::size_t>(n_cols), 0.0);
        for (Index j = 0; j < kNs; ++j) {
            const std::size_t toff = (static_cast<std::size_t>(i) * kNs + j) * 3U;
            const double vn =
                static_cast<double>(tens[toff + 0]) * static_cast<double>(normals[3 * i + 0]) +
                static_cast<double>(tens[toff + 1]) * static_cast<double>(normals[3 * i + 1]) +
                static_cast<double>(tens[toff + 2]) * static_cast<double>(normals[3 * i + 2]);
            ref_row[static_cast<std::size_t>(col_index[j])] += vn;
        }
        for (Index c = 0; c < n_cols; ++c) {
            TENUON_TEST_CHECK(
                std::abs(static_cast<double>(mv.at(i, c)) - ref_row[static_cast<std::size_t>(c)]) <
                tol * (1.0 + std::abs(ref_row[static_cast<std::size_t>(c)])));
        }
    }

    // Explicit AVX2 vs scalar parity for double precision.
    if constexpr (std::is_same_v<Real, double>) {
        if (cpu_avx2_enabled()) {
            std::vector<double> avx_2d(kNt, 0.0);
            std::vector<double> avx_eval(kNt * 3, 0.0);
            std::vector<double> avx_mat(static_cast<std::size_t>(kNt) * n_cols, 0.0);
            std::vector<double> avx_tens(static_cast<std::size_t>(kNt) * kNs * 3U, 0.0);

            tenuon::ops::detail::biot_savart_2d_proj_cpu_avx2(
                {targets.data(), normals.data(), kNt}, l2d, axis, tc_cross, avx_2d.data(), 1);
            tenuon::ops::detail::biot_savart_open_polyline_eval_cpu_avx2(
                {targets.data(), kNt}, poly_eval, tc_cross, {avx_eval.data(), kNt}, true, true, 1);
            tenuon::ops::detail::biot_savart_open_polyline_matrix_cpu_avx2(
                {targets.data(), normals.data(), kNt}, poly_mat, tc_cross,
                MatrixView<double>::make(avx_mat.data(), kNt, n_cols, Layout::ColMajor), true, true, 1);
            tenuon::ops::detail::biot_savart_open_polyline_tensor_cpu_avx2(
                {targets.data(), kNt}, poly_tens, tc_cross, avx_tens.data(), true, true, 1);

            for (Index i = 0; i < kNt; ++i) {
                TENUON_TEST_CHECK(std::abs(avx_2d[i] - out_2d[i]) < 1e-13 * (1.0 + std::abs(out_2d[i])));
            }
            for (std::size_t k = 0; k < avx_eval.size(); ++k) {
                TENUON_TEST_CHECK(std::abs(avx_eval[k] - vel_poly[k]) < 1e-13 * (1.0 + std::abs(vel_poly[k])));
            }
            for (std::size_t k = 0; k < avx_mat.size(); ++k) {
                TENUON_TEST_CHECK(std::abs(avx_mat[k] - mat_col[k]) < 1e-13 * (1.0 + std::abs(mat_col[k])));
            }
            for (std::size_t k = 0; k < avx_tens.size(); ++k) {
                TENUON_TEST_CHECK(std::abs(avx_tens[k] - tens[k]) < 1e-13 * (1.0 + std::abs(tens[k])));
            }

            // The 2D sum also without source groups, and with an axis that is not a coordinate axis.
            // The dispatch function runs the AVX-512 form on CPUs that have it.
            const OrientedTargetView<double> oriented{targets.data(), normals.data(), kNt};
            std::vector<double> ref_2d(kNt, 0.0), launched_2d(kNt, 0.0);
            for (const Vec3<double>& u : {Vec3<double>{1.0, 0.0, 0.0}, Vec3<double>{0.36, -0.48, 0.8}}) {
                for (const bool groups : {true, false}) {
                    const TargetCoreView<double> core = groups
                        ? TargetCoreView<double>{target_group.data(), target_rc2.data(), true}
                        : TargetCoreView<double>{};
                    biot_savart_2d_proj_cpu<double>(oriented, l2d, u, core, ref_2d.data(), 1);
                    tenuon::ops::detail::biot_savart_2d_proj_cpu_avx2(oriented, l2d, u, core, avx_2d.data(), 1);
                    launch_biot_savart_2d_proj_cpu<double>(oriented, l2d, u, core, launched_2d.data(), 1);
                    for (Index i = 0; i < kNt; ++i) {
                        const double limit = 1e-13 * (1.0 + std::abs(ref_2d[i]));
                        TENUON_TEST_CHECK(std::abs(avx_2d[i] - ref_2d[i]) < limit);
                        TENUON_TEST_CHECK(std::abs(launched_2d[i] - ref_2d[i]) < limit);
                    }
                }
            }
        }
    }

    if (tenuon::test::has_gpu()) {
        Stream gpu_st(tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_t(targets.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_n(normals.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_s2d(sources2d.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_g(strength.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_rc2(rc2_src.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_trc2(target_rc2.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<std::int32_t> d_sg(src_group.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<std::int32_t> d_tg(target_group.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<std::int32_t> d_col(col_index.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_verts(verts.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_rdir(ray_dir.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_out2d(kNt, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_oute(kNt * 3, gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_outm(mat_col.size(), gpu_st, tenuon::test::gpu_backend());
        DeviceBuffer<Real> d_outt(tens.size(), gpu_st, tenuon::test::gpu_backend());

        d_t.copy_from_host(targets.data(), targets.size(), gpu_st);
        d_n.copy_from_host(normals.data(), normals.size(), gpu_st);
        d_s2d.copy_from_host(sources2d.data(), sources2d.size(), gpu_st);
        d_g.copy_from_host(strength.data(), strength.size(), gpu_st);
        d_rc2.copy_from_host(rc2_src.data(), rc2_src.size(), gpu_st);
        d_trc2.copy_from_host(target_rc2.data(), target_rc2.size(), gpu_st);
        d_sg.copy_from_host(src_group.data(), src_group.size(), gpu_st);
        d_tg.copy_from_host(target_group.data(), target_group.size(), gpu_st);
        d_col.copy_from_host(col_index.data(), col_index.size(), gpu_st);
        d_verts.copy_from_host(verts.data(), verts.size(), gpu_st);
        d_rdir.copy_from_host(ray_dir.data(), ray_dir.size(), gpu_st);

#if TENUON_GPU_ENABLED
        const TargetCoreView<Real> d_tc{d_tg.data(), d_trc2.data(), true};
        biot_savart_2d_proj_cuda<Real>(
            {d_t.data(), d_n.data(), kNt},
            {d_s2d.data(), d_g.data(), d_rc2.data(), Real(0), d_sg.data(), kNs},
            axis, d_tc, d_out2d.data(), gpu_st);
        biot_savart_open_polyline_eval_cuda<Real>(
            {d_t.data(), kNt},
            {d_verts.data(), kNv, d_rdir.data(), d_g.data(), d_rc2.data(), Real(0), d_sg.data(), nullptr, kNs},
            d_tc, {d_oute.data(), kNt}, true, true, Regularization::FiniteScully, gpu_st);
        biot_savart_open_polyline_matrix_cuda<Real>(
            {d_t.data(), d_n.data(), kNt},
            {d_verts.data(), kNv, d_rdir.data(), d_g.data(), d_rc2.data(), Real(0), d_sg.data(), d_col.data(), kNs},
            d_tc, MatrixView<Real>::make(d_outm.data(), kNt, n_cols, Layout::ColMajor),
            true, true, Regularization::FiniteScully, gpu_st);
        biot_savart_open_polyline_tensor_cuda<Real>(
            {d_t.data(), kNt},
            {d_verts.data(), kNv, d_rdir.data(), d_g.data(), d_rc2.data(), Real(0), d_sg.data(), nullptr, kNs},
            d_tc, d_outt.data(), true, true, Regularization::FiniteScully, gpu_st);
#endif
        std::vector<Real> g2d(kNt), ge(kNt * 3), gm(mat_col.size()), gt(tens.size());
        d_out2d.copy_to_host(g2d.data(), g2d.size(), gpu_st);
        d_oute.copy_to_host(ge.data(), ge.size(), gpu_st);
        d_outm.copy_to_host(gm.data(), gm.size(), gpu_st);
        d_outt.copy_to_host(gt.data(), gt.size(), gpu_st);
        gpu_st.synchronize();

        for (Index i = 0; i < kNt; ++i) {
            TENUON_TEST_CHECK(std::abs(static_cast<double>(g2d[i] - out_2d[i])) < tol * (1.0 + std::abs(static_cast<double>(out_2d[i]))));
        }
        for (std::size_t k = 0; k < ge.size(); ++k) {
            TENUON_TEST_CHECK(std::abs(static_cast<double>(ge[k] - vel_poly[k])) < tol * (1.0 + std::abs(static_cast<double>(vel_poly[k]))));
        }
        for (std::size_t k = 0; k < gm.size(); ++k) {
            TENUON_TEST_CHECK(std::abs(static_cast<double>(gm[k] - mat_col[k])) < tol * (1.0 + std::abs(static_cast<double>(mat_col[k]))));
        }
        for (std::size_t k = 0; k < gt.size(); ++k) {
            TENUON_TEST_CHECK(std::abs(static_cast<double>(gt[k] - tens[k])) < tol * (1.0 + std::abs(static_cast<double>(tens[k]))));
        }
    }
}

template <typename Real>
void test_closed_loop_and_polyline_diff() {
    using namespace tenuon::core;
    using namespace tenuon::ops;

    std::mt19937 rng(202604);
    std::uniform_real_distribution<double> dist(-1.5, 1.5);
    std::uniform_real_distribution<double> rc_dist(1e-4, 1e-2);
    const double tol = std::is_same_v<Real, float> ? 2e-4 : 1e-12;

    const Index kNt = 29;
    const Index kNs = 19;
    const Index kMaxSide = 2;

    std::vector<Real> targets(static_cast<std::size_t>(kNt) * 3U);
    std::vector<Real> normals(static_cast<std::size_t>(kNt) * 3U);
    for (Index i = 0; i < kNt; ++i) {
        targets[3 * i + 0] = static_cast<Real>(dist(rng));
        targets[3 * i + 1] = static_cast<Real>(dist(rng));
        targets[3 * i + 2] = static_cast<Real>(dist(rng) + 0.5);
        const double nx = dist(rng), ny = dist(rng), nz = dist(rng) + 0.2;
        const double inv = 1.0 / std::sqrt(nx * nx + ny * ny + nz * nz);
        normals[3 * i + 0] = static_cast<Real>(nx * inv);
        normals[3 * i + 1] = static_cast<Real>(ny * inv);
        normals[3 * i + 2] = static_cast<Real>(nz * inv);
    }

    std::vector<Real> corners(static_cast<std::size_t>(kNs) * 12U);
    std::vector<Real> side_nodes(static_cast<std::size_t>(kNs) * 2U * kMaxSide * 3U, Real(0));
    std::vector<std::int64_t> side_counts(static_cast<std::size_t>(kNs) * 2U, 0);
    std::vector<Real> weight(static_cast<std::size_t>(kNs));
    std::vector<Real> rc2_1d(static_cast<std::size_t>(kNs));
    std::vector<Real> rc2_2d(static_cast<std::size_t>(kNt) * static_cast<std::size_t>(kNs));

    for (Index j = 0; j < kNs; ++j) {
        const double cx = dist(rng), cy = dist(rng), cz = dist(rng);
        const double c[4][3] = {
            {cx, cy, cz},
            {cx + 0.4, cy + 0.05, cz},
            {cx + 0.35, cy + 0.45, cz + 0.04},
            {cx - 0.02, cy + 0.4, cz + 0.03},
        };
        for (int m = 0; m < 4; ++m) {
            for (int a = 0; a < 3; ++a) {
                corners[static_cast<std::size_t>(j) * 12U + m * 3 + a] = static_cast<Real>(c[m][a]);
            }
        }
        if (j % 3 == 1) {
            side_counts[static_cast<std::size_t>(j) * 2U + 0U] = 2;
            side_counts[static_cast<std::size_t>(j) * 2U + 1U] = 1;
            const std::size_t rbase = (static_cast<std::size_t>(j) * 2U) * kMaxSide * 3U;
            const std::size_t lbase = (static_cast<std::size_t>(j) * 2U + 1U) * kMaxSide * 3U;
            side_nodes[rbase + 0] = static_cast<Real>(cx + 0.42);
            side_nodes[rbase + 1] = static_cast<Real>(cy + 0.18);
            side_nodes[rbase + 2] = static_cast<Real>(cz + 0.08);
            side_nodes[rbase + 3] = static_cast<Real>(cx + 0.40);
            side_nodes[rbase + 4] = static_cast<Real>(cy + 0.32);
            side_nodes[rbase + 5] = static_cast<Real>(cz + 0.02);
            side_nodes[lbase + 0] = static_cast<Real>(cx - 0.07);
            side_nodes[lbase + 1] = static_cast<Real>(cy + 0.22);
            side_nodes[lbase + 2] = static_cast<Real>(cz - 0.05);
        }
        weight[j] = static_cast<Real>(dist(rng));
        rc2_1d[j] = static_cast<Real>(rc_dist(rng));
        for (Index i = 0; i < kNt; ++i) {
            rc2_2d[static_cast<std::size_t>(i) * kNs + j] = static_cast<Real>(rc_dist(rng));
        }
    }

    const ClosedLoopView<Real> lv_2d{
        corners.data(), side_nodes.data(), side_counts.data(), kMaxSide,
        weight.data(), rc2_2d.data(), Real(0), true, kNs};
    std::vector<Real> ev(static_cast<std::size_t>(kNt) * 3U, Real(0));
    std::vector<Real> mat(static_cast<std::size_t>(kNt) * kNs, Real(0));
    std::vector<Real> tens(static_cast<std::size_t>(kNt) * kNs * 3U, Real(0));
    biot_savart_closed_loop_eval_cpu<Real>({targets.data(), kNt}, lv_2d, {ev.data(), kNt}, 1);
    biot_savart_closed_loop_matrix_cpu<Real>(
        {targets.data(), normals.data(), kNt}, lv_2d,
        MatrixView<Real>::make(mat.data(), kNt, kNs, Layout::RowMajor), 1);
    biot_savart_closed_loop_tensor_cpu<Real>({targets.data(), kNt}, lv_2d, tens.data(), 1);

    for (Index i = 0; i < kNt; ++i) {
        double ax = 0.0, ay = 0.0, az = 0.0;
        for (Index j = 0; j < kNs; ++j) {
            const std::size_t o = (static_cast<std::size_t>(i) * kNs + j) * 3U;
            ax += static_cast<double>(tens[o + 0]) * static_cast<double>(weight[j]);
            ay += static_cast<double>(tens[o + 1]) * static_cast<double>(weight[j]);
            az += static_cast<double>(tens[o + 2]) * static_cast<double>(weight[j]);
            const double vn =
                static_cast<double>(tens[o + 0]) * static_cast<double>(normals[3 * i + 0]) +
                static_cast<double>(tens[o + 1]) * static_cast<double>(normals[3 * i + 1]) +
                static_cast<double>(tens[o + 2]) * static_cast<double>(normals[3 * i + 2]);
            TENUON_TEST_CHECK(std::abs(static_cast<double>(mat[static_cast<std::size_t>(i) * kNs + j]) - vn) < tol * (1.0 + std::abs(vn)));
        }
        TENUON_TEST_CHECK(std::abs(static_cast<double>(ev[3 * i + 0]) - ax) < tol * (1.0 + std::abs(ax)));
        TENUON_TEST_CHECK(std::abs(static_cast<double>(ev[3 * i + 1]) - ay) < tol * (1.0 + std::abs(ay)));
        TENUON_TEST_CHECK(std::abs(static_cast<double>(ev[3 * i + 2]) - az) < tol * (1.0 + std::abs(az)));
    }

    if constexpr (std::is_same_v<Real, double>) {
        if (cpu_avx2_enabled()) {
            std::vector<double> ev_a(ev.size()), mat_a(mat.size()), tens_a(tens.size());
            tenuon::ops::detail::biot_savart_closed_loop_eval_cpu_avx2(
                {targets.data(), kNt}, lv_2d, {ev_a.data(), kNt}, 0);
            tenuon::ops::detail::biot_savart_closed_loop_matrix_cpu_avx2(
                {targets.data(), normals.data(), kNt}, lv_2d,
                MatrixView<double>::make(mat_a.data(), kNt, kNs, Layout::RowMajor), 0);
            tenuon::ops::detail::biot_savart_closed_loop_tensor_cpu_avx2(
                {targets.data(), kNt}, lv_2d, tens_a.data(), 0);
            for (std::size_t k = 0; k < ev.size(); ++k) {
                TENUON_TEST_CHECK(std::abs(ev_a[k] - ev[k]) <= 1e-12 * (1.0 + std::abs(ev[k])));
            }
            for (std::size_t k = 0; k < mat.size(); ++k) {
                TENUON_TEST_CHECK(std::abs(mat_a[k] - mat[k]) <= 1e-12 * (1.0 + std::abs(mat[k])));
            }
            for (std::size_t k = 0; k < tens.size(); ++k) {
                TENUON_TEST_CHECK(std::abs(tens_a[k] - tens[k]) <= 1e-12 * (1.0 + std::abs(tens[k])));
            }
        }
    }

    // Closed-loop matrix and tensor ignore non-unit weights in ClosedLoopView (CPU and GPU).
    {
        const ClosedLoopView<Real> lv_plain_weighted{
            corners.data(), nullptr, nullptr, 0,
            weight.data(), rc2_1d.data(), Real(0), false, kNs};
        const ClosedLoopView<Real> lv_plain_unit{
            corners.data(), nullptr, nullptr, 0,
            nullptr, rc2_1d.data(), Real(0), false, kNs};
        std::vector<Real> mat_w(static_cast<std::size_t>(kNt) * kNs, Real(0));
        std::vector<Real> mat_1(static_cast<std::size_t>(kNt) * kNs, Real(0));
        std::vector<Real> tens_w(static_cast<std::size_t>(kNt) * kNs * 3U, Real(0));
        std::vector<Real> tens_1(static_cast<std::size_t>(kNt) * kNs * 3U, Real(0));
        biot_savart_closed_loop_matrix_cpu<Real>(
            {targets.data(), normals.data(), kNt}, lv_plain_weighted,
            MatrixView<Real>::make(mat_w.data(), kNt, kNs, Layout::RowMajor), 1);
        biot_savart_closed_loop_matrix_cpu<Real>(
            {targets.data(), normals.data(), kNt}, lv_plain_unit,
            MatrixView<Real>::make(mat_1.data(), kNt, kNs, Layout::RowMajor), 1);
        biot_savart_closed_loop_tensor_cpu<Real>({targets.data(), kNt}, lv_plain_weighted, tens_w.data(), 1);
        biot_savart_closed_loop_tensor_cpu<Real>({targets.data(), kNt}, lv_plain_unit, tens_1.data(), 1);
        for (std::size_t k = 0; k < mat_w.size(); ++k) {
            TENUON_TEST_CHECK(mat_w[k] == mat_1[k]);
        }
        for (std::size_t k = 0; k < tens_w.size(); ++k) {
            TENUON_TEST_CHECK(tens_w[k] == tens_1[k]);
        }
#if TENUON_GPU_ENABLED
        if (tenuon::test::has_gpu()) {
            const auto gpu = tenuon::test::gpu_backend();
            tenuon::core::Stream st(gpu);
            tenuon::core::DeviceBuffer<Real> d_tgt(targets.size(), st, gpu);
            tenuon::core::DeviceBuffer<Real> d_nrm(normals.size(), st, gpu);
            tenuon::core::DeviceBuffer<Real> d_cor(corners.size(), st, gpu);
            tenuon::core::DeviceBuffer<Real> d_w(weight.size(), st, gpu);
            tenuon::core::DeviceBuffer<Real> d_rc2(rc2_1d.size(), st, gpu);
            tenuon::core::DeviceBuffer<Real> d_mat_w(mat_w.size(), st, gpu);
            tenuon::core::DeviceBuffer<Real> d_mat_1(mat_1.size(), st, gpu);
            tenuon::core::DeviceBuffer<Real> d_tens_w(tens_w.size(), st, gpu);
            tenuon::core::DeviceBuffer<Real> d_tens_1(tens_1.size(), st, gpu);
            d_tgt.copy_from_host(targets.data(), targets.size(), st);
            d_nrm.copy_from_host(normals.data(), normals.size(), st);
            d_cor.copy_from_host(corners.data(), corners.size(), st);
            d_w.copy_from_host(weight.data(), weight.size(), st);
            d_rc2.copy_from_host(rc2_1d.data(), rc2_1d.size(), st);
            const ClosedLoopView<Real> dlv_w{
                d_cor.data(), nullptr, nullptr, 0, d_w.data(), d_rc2.data(), Real(0), false, kNs};
            const ClosedLoopView<Real> dlv_1{
                d_cor.data(), nullptr, nullptr, 0, nullptr, d_rc2.data(), Real(0), false, kNs};
            launch_biot_savart_closed_loop_matrix_cuda<Real>(
                {d_tgt.data(), d_nrm.data(), kNt}, dlv_w,
                MatrixView<Real>::make(d_mat_w.data(), kNt, kNs, Layout::RowMajor), st);
            launch_biot_savart_closed_loop_matrix_cuda<Real>(
                {d_tgt.data(), d_nrm.data(), kNt}, dlv_1,
                MatrixView<Real>::make(d_mat_1.data(), kNt, kNs, Layout::RowMajor), st);
            launch_biot_savart_closed_loop_tensor_cuda<Real>(
                {d_tgt.data(), kNt}, dlv_w, d_tens_w.data(), st);
            launch_biot_savart_closed_loop_tensor_cuda<Real>(
                {d_tgt.data(), kNt}, dlv_1, d_tens_1.data(), st);
            std::vector<Real> g_mat_w(mat_w.size()), g_mat_1(mat_1.size());
            std::vector<Real> g_tens_w(tens_w.size()), g_tens_1(tens_1.size());
            d_mat_w.copy_to_host(g_mat_w.data(), g_mat_w.size(), st);
            d_mat_1.copy_to_host(g_mat_1.data(), g_mat_1.size(), st);
            d_tens_w.copy_to_host(g_tens_w.data(), g_tens_w.size(), st);
            d_tens_1.copy_to_host(g_tens_1.data(), g_tens_1.size(), st);
            st.synchronize();
            for (std::size_t k = 0; k < g_mat_w.size(); ++k) {
                TENUON_TEST_CHECK(g_mat_w[k] == g_mat_1[k]);
                TENUON_TEST_CHECK(std::abs(static_cast<double>(g_mat_w[k] - mat_1[k])) <=
                                  tol * (1.0 + std::abs(static_cast<double>(mat_1[k]))));
            }
            for (std::size_t k = 0; k < g_tens_w.size(); ++k) {
                TENUON_TEST_CHECK(g_tens_w[k] == g_tens_1[k]);
                TENUON_TEST_CHECK(std::abs(static_cast<double>(g_tens_w[k] - tens_1[k])) <=
                                  tol * (1.0 + std::abs(static_cast<double>(tens_1[k]))));
            }
        }
#endif
    }

    // Verify polyline_diff matches open_polyline (same segments + rays, opposite start ray).
    const Index kNp = 5;
    const Index kNodes = 4;
    const Index kNe = 7;
    std::vector<Real> paths(static_cast<std::size_t>(kNp) * kNodes * 3U);
    for (Index p = 0; p < kNp; ++p) {
        Vec3<Real> cur{Real(0.2 * p), Real(dist(rng)), Real(0.1 * p)};
        for (Index k = 0; k < kNodes; ++k) {
            const std::size_t o = (static_cast<std::size_t>(p) * kNodes + k) * 3U;
            paths[o + 0] = cur.x + static_cast<Real>(0.35 * k);
            paths[o + 1] = cur.y + static_cast<Real>(0.06 * std::sin(static_cast<double>(k + p)));
            paths[o + 2] = cur.z + static_cast<Real>(0.04 * k * k);
        }
    }
    std::vector<std::int64_t> path_idx(kNe);
    std::vector<std::int32_t> src_g(kNe), tgt_g(kNt);
    std::vector<Real> e_weight(kNe), e_rc2(kNe), t_rc2(kNt);
    std::vector<Real> expanded_verts(static_cast<std::size_t>(kNe) * kNodes * 3U);
    std::vector<Real> dir_arr(static_cast<std::size_t>(kNe) * 3U);
    const Vec3<Real> dir{Real(1), Real(0), Real(0)};
    for (Index j = 0; j < kNe; ++j) {
        path_idx[j] = static_cast<std::int64_t>(j % kNp);
        src_g[j] = j % 2;
        e_weight[j] = static_cast<Real>(dist(rng));
        e_rc2[j] = static_cast<Real>(rc_dist(rng));
        std::copy(
            paths.begin() + static_cast<std::ptrdiff_t>(path_idx[j] * kNodes * 3),
            paths.begin() + static_cast<std::ptrdiff_t>((path_idx[j] + 1) * kNodes * 3),
            expanded_verts.begin() + static_cast<std::ptrdiff_t>(j * kNodes * 3));
        dir_arr[3 * j + 0] = dir.x;
        dir_arr[3 * j + 1] = dir.y;
        dir_arr[3 * j + 2] = dir.z;
    }
    for (Index i = 0; i < kNt; ++i) {
        tgt_g[i] = i % 2;
        t_rc2[i] = static_cast<Real>(rc_dist(rng));
    }

    const PolylineDiffView<Real> pdv{
        paths.data(), kNp, kNodes, nullptr, path_idx.data(), dir,
        e_weight.data(), e_rc2.data(), Real(0), src_g.data(), nullptr, kNe};
    const TargetCoreView<Real> tcv{tgt_g.data(), t_rc2.data(), true, nullptr};
    std::vector<Real> pd_ev(static_cast<std::size_t>(kNt) * 3U, Real(0));
    std::vector<Real> op_ev(static_cast<std::size_t>(kNt) * 3U, Real(0));
    std::vector<Real> pd_tens(static_cast<std::size_t>(kNt) * kNe * 3U, Real(0));
    biot_savart_polyline_diff_eval_cpu<Real>({targets.data(), kNt}, pdv, tcv, {pd_ev.data(), kNt}, 0);
    biot_savart_polyline_diff_tensor_cpu<Real>({targets.data(), kNt}, pdv, tcv, pd_tens.data(), 0);
    const OpenPolylineView<Real> opv{
        expanded_verts.data(), kNodes, dir_arr.data(), e_weight.data(), e_rc2.data(),
        Real(0), src_g.data(), nullptr, kNe};
    biot_savart_open_polyline_eval_cpu<Real>(
        {targets.data(), kNt}, opv, tcv, {op_ev.data(), kNt},
        true, true, Regularization::FiniteScully, AccumulateMode::Auto, 1);

    for (std::size_t k = 0; k < pd_ev.size(); ++k) {
        TENUON_TEST_CHECK(std::abs(static_cast<double>(pd_ev[k] - op_ev[k])) < tol * (1.0 + std::abs(static_cast<double>(op_ev[k]))));
    }
    for (Index i = 0; i < kNt; ++i) {
        double ax = 0.0, ay = 0.0, az = 0.0;
        for (Index j = 0; j < kNe; ++j) {
            const std::size_t o = (static_cast<std::size_t>(i) * kNe + j) * 3U;
            ax += static_cast<double>(pd_tens[o + 0]) * static_cast<double>(e_weight[j]);
            ay += static_cast<double>(pd_tens[o + 1]) * static_cast<double>(e_weight[j]);
            az += static_cast<double>(pd_tens[o + 2]) * static_cast<double>(e_weight[j]);
        }
        TENUON_TEST_CHECK(std::abs(static_cast<double>(pd_ev[3 * i + 0]) - ax) < tol * (1.0 + std::abs(ax)));
        TENUON_TEST_CHECK(std::abs(static_cast<double>(pd_ev[3 * i + 1]) - ay) < tol * (1.0 + std::abs(ay)));
        TENUON_TEST_CHECK(std::abs(static_cast<double>(pd_ev[3 * i + 2]) - az) < tol * (1.0 + std::abs(az)));
    }

    // Periodic rc2_cols check (ns=19 is prime, so test with a subset ns_p=18 divisible by 6).
    const Index kNsP = 18;
    const Index kRcCols = 6;
    std::vector<Real> rc2_p(static_cast<std::size_t>(kNt) * kRcCols);
    std::vector<Real> rc2_p_full(static_cast<std::size_t>(kNt) * kNsP);
    for (Index i = 0; i < kNt; ++i) {
        for (Index j = 0; j < kNsP; ++j) {
            const Real val = static_cast<Real>(rc_dist(rng));
            if (j < kRcCols) {
                rc2_p[static_cast<std::size_t>(i) * kRcCols + j] = val;
            }
            rc2_p_full[static_cast<std::size_t>(i) * kNsP + j] =
                rc2_p[static_cast<std::size_t>(i) * kRcCols + (j % kRcCols)];
        }
    }
    const ClosedLoopView<Real> lv_per{
        corners.data(), nullptr, nullptr, 0, weight.data(), rc2_p.data(), Real(0), true, kNsP, kRcCols};
    const ClosedLoopView<Real> lv_full{
        corners.data(), nullptr, nullptr, 0, weight.data(), rc2_p_full.data(), Real(0), true, kNsP, 0};
    std::vector<Real> ev_per(static_cast<std::size_t>(kNt) * 3U, Real(0));
    std::vector<Real> ev_full(static_cast<std::size_t>(kNt) * 3U, Real(0));
    biot_savart_closed_loop_eval_cpu<Real>({targets.data(), kNt}, lv_per, {ev_per.data(), kNt}, 0);
    biot_savart_closed_loop_eval_cpu<Real>({targets.data(), kNt}, lv_full, {ev_full.data(), kNt}, 1);
    for (std::size_t k = 0; k < ev_per.size(); ++k) {
        TENUON_TEST_CHECK(std::abs(static_cast<double>(ev_per[k] - ev_full[k])) <= tol * (1.0 + std::abs(static_cast<double>(ev_full[k]))));
    }

    if constexpr (std::is_same_v<Real, double>) {
        if (cpu_avx2_enabled()) {
            std::vector<double> pd_ev_a(pd_ev.size()), pd_tens_a(pd_tens.size()), ev_per_a(ev_per.size());
            tenuon::ops::detail::biot_savart_polyline_diff_eval_cpu_avx2(
                {targets.data(), kNt}, pdv, tcv, {pd_ev_a.data(), kNt}, 0);
            tenuon::ops::detail::biot_savart_polyline_diff_tensor_cpu_avx2(
                {targets.data(), kNt}, pdv, tcv, pd_tens_a.data(), 0);
            tenuon::ops::detail::biot_savart_closed_loop_eval_cpu_avx2(
                {targets.data(), kNt}, lv_per, {ev_per_a.data(), kNt}, 0);
            for (std::size_t k = 0; k < pd_ev.size(); ++k) {
                TENUON_TEST_CHECK(std::abs(pd_ev_a[k] - pd_ev[k]) <= 1e-12 * (1.0 + std::abs(pd_ev[k])));
            }
            for (std::size_t k = 0; k < pd_tens.size(); ++k) {
                TENUON_TEST_CHECK(std::abs(pd_tens_a[k] - pd_tens[k]) <= 1e-12 * (1.0 + std::abs(pd_tens[k])));
            }
            for (std::size_t k = 0; k < ev_per.size(); ++k) {
                TENUON_TEST_CHECK(std::abs(ev_per_a[k] - ev_per[k]) <= 1e-12 * (1.0 + std::abs(ev_per[k])));
            }
        }
    }
}

template <typename Real>
void test_vjp_determinism_and_fd() {
    using namespace tenuon::core;
    using namespace tenuon::ops;

    std::mt19937_64 rng(90210);
    std::uniform_real_distribution<double> pos_dist(-2.0, 2.0);
    std::uniform_real_distribution<double> dir_dist(-1.0, 1.0);
    std::uniform_real_distribution<double> rc_dist(5e-3, 5e-2);
    std::normal_distribution<double> w_dist(0.0, 1.0);

    const Index kNt = 71;  // > 64 so nb = 3 > 1 exercises multi-block determinism
    const Index kNs = 19;
    const Index kNc = 7;

    std::vector<Real> targets(static_cast<std::size_t>(kNt) * 3U);
    std::vector<Real> tvec(static_cast<std::size_t>(kNt) * 3U);
    std::vector<Real> target_rc2(kNt);
    std::vector<std::int64_t> tg_grp(kNt), tg_id(kNt), tg_edge(kNt);
    for (Index i = 0; i < kNt; ++i) {
        const std::size_t o = static_cast<std::size_t>(i) * 3U;
        targets[o + 0] = static_cast<Real>(pos_dist(rng));
        targets[o + 1] = static_cast<Real>(pos_dist(rng));
        targets[o + 2] = static_cast<Real>(pos_dist(rng));
        tvec[o + 0] = static_cast<Real>(dir_dist(rng));
        tvec[o + 1] = static_cast<Real>(dir_dist(rng));
        tvec[o + 2] = static_cast<Real>(dir_dist(rng));
        target_rc2[i] = static_cast<Real>(rc_dist(rng));
        tg_grp[i] = i % 2;
        tg_id[i] = i % 5;
        tg_edge[i] = i % 11;
    }

    std::vector<Real> seg_a(static_cast<std::size_t>(kNs) * 3U);
    std::vector<Real> seg_b(static_cast<std::size_t>(kNs) * 3U);
    std::vector<Real> end_a(static_cast<std::size_t>(kNs) * 3U);
    std::vector<Real> end_b(static_cast<std::size_t>(kNs) * 3U);
    std::vector<Real> ray_dir(static_cast<std::size_t>(kNs) * 3U);
    std::vector<Real> node_a(static_cast<std::size_t>(kNs) * 3U);
    std::vector<Real> node_b(static_cast<std::size_t>(kNs) * 3U);
    std::vector<Real> chain_end_a(static_cast<std::size_t>(kNs) * 3U);
    std::vector<Real> chain_end_b(static_cast<std::size_t>(kNs) * 3U);
    std::vector<Real> src_rc2(kNs), weight(kNs);
    std::vector<std::int64_t> src_grp(kNs), src_id(kNs), edge_a(kNs), edge_b(kNs);
    std::vector<std::int64_t> edge_ka(kNs), edge_kb(kNs), col_idx(kNs);
    std::vector<std::int8_t> node_flags(kNs), chain_next(kNs);

    for (Index j = 0; j < kNs; ++j) {
        const std::size_t o = static_cast<std::size_t>(j) * 3U;
        for (std::size_t c = 0; c < 3U; ++c) {
            seg_a[o + c] = static_cast<Real>(pos_dist(rng));
            seg_b[o + c] = static_cast<Real>(pos_dist(rng));
            node_a[o + c] = static_cast<Real>(pos_dist(rng));
            node_b[o + c] = static_cast<Real>(pos_dist(rng));
            end_a[o + c] = static_cast<Real>(pos_dist(rng));
            end_b[o + c] = static_cast<Real>(pos_dist(rng));
            chain_end_a[o + c] = static_cast<Real>(pos_dist(rng));
            chain_end_b[o + c] = static_cast<Real>(pos_dist(rng));
        }
        double dx = dir_dist(rng), dy = dir_dist(rng), dz = dir_dist(rng);
        const double dn = std::sqrt(dx * dx + dy * dy + dz * dz) + 1e-12;
        ray_dir[o + 0] = static_cast<Real>(dx / dn);
        ray_dir[o + 1] = static_cast<Real>(dy / dn);
        ray_dir[o + 2] = static_cast<Real>(dz / dn);
        src_rc2[j] = static_cast<Real>(rc_dist(rng));
        weight[j] = static_cast<Real>(w_dist(rng));
        src_grp[j] = j % 2;
        src_id[j] = j % 5;
        edge_a[j] = (j * 2) % 11;
        edge_b[j] = (j * 2 + 1) % 11;
        edge_ka[j] = (j * 3) % 11;
        edge_kb[j] = (j * 3 + 2) % 11;
        col_idx[j] = j % kNc;
        node_flags[j] = static_cast<std::int8_t>((j % 3 != 0) ? 1 : 0);
        chain_next[j] = static_cast<std::int8_t>((j + 1 < kNs && j % 4 == 1) ? 1 : 0);
    }

    std::vector<Real> adj_mat(static_cast<std::size_t>(kNt) * kNc);
    for (auto& v : adj_mat) {
        v = static_cast<Real>(w_dist(rng));
    }

    struct PolyGradBuf {
        std::vector<Real> g_targets, g_vec, g_target_rc2;
        std::vector<Real> g_seg_a, g_seg_b, g_end_a, g_end_b, g_ray_dir, g_src_rc2, g_weight;
        std::vector<Real> g_node_a, g_node_b, g_chain_end_a, g_chain_end_b;

        PolyGradBuf(Index nt, Index ns)
            : g_targets(static_cast<std::size_t>(nt) * 3U),
              g_vec(static_cast<std::size_t>(nt) * 3U),
              g_target_rc2(nt),
              g_seg_a(static_cast<std::size_t>(ns) * 3U),
              g_seg_b(static_cast<std::size_t>(ns) * 3U),
              g_end_a(static_cast<std::size_t>(ns) * 3U),
              g_end_b(static_cast<std::size_t>(ns) * 3U),
              g_ray_dir(static_cast<std::size_t>(ns) * 3U),
              g_src_rc2(ns),
              g_weight(ns),
              g_node_a(static_cast<std::size_t>(ns) * 3U),
              g_node_b(static_cast<std::size_t>(ns) * 3U),
              g_chain_end_a(static_cast<std::size_t>(ns) * 3U),
              g_chain_end_b(static_cast<std::size_t>(ns) * 3U) {}

        PolylineVjpOut<Real> view(bool with_nodes, bool with_chain) {
            return {
                g_targets.data(), g_vec.data(), g_target_rc2.data(),
                g_seg_a.data(), g_seg_b.data(), g_end_a.data(), g_end_b.data(),
                g_ray_dir.data(), g_src_rc2.data(), g_weight.data(),
                with_nodes ? g_node_a.data() : nullptr,
                with_nodes ? g_node_b.data() : nullptr,
                with_chain ? g_chain_end_a.data() : nullptr,
                with_chain ? g_chain_end_b.data() : nullptr,
            };
        }

        bool bitwise_equal(const PolyGradBuf& o) const {
            auto eq = [](const std::vector<Real>& a, const std::vector<Real>& b) {
                return a.size() == b.size() &&
                       std::memcmp(a.data(), b.data(), a.size() * sizeof(Real)) == 0;
            };
            return eq(g_targets, o.g_targets) && eq(g_vec, o.g_vec) &&
                   eq(g_target_rc2, o.g_target_rc2) && eq(g_seg_a, o.g_seg_a) &&
                   eq(g_seg_b, o.g_seg_b) && eq(g_end_a, o.g_end_a) &&
                   eq(g_end_b, o.g_end_b) && eq(g_ray_dir, o.g_ray_dir) &&
                   eq(g_src_rc2, o.g_src_rc2) && eq(g_weight, o.g_weight) &&
                   eq(g_node_a, o.g_node_a) && eq(g_node_b, o.g_node_b) &&
                   eq(g_chain_end_a, o.g_chain_end_a) && eq(g_chain_end_b, o.g_chain_end_b);
        }
    };

    auto make_tv = [&]() {
        MaskedTargetView<Real> tv{};
        tv.pos = targets.data();
        tv.vec = tvec.data();
        tv.target_rc2 = target_rc2.data();
        tv.target_group_i64 = tg_grp.data();
        tv.target_id_i64 = tg_id.data();
        tv.target_edge_i64 = tg_edge.data();
        tv.use_cross_group = true;
        tv.size = kNt;
        return tv;
    };
    auto make_sv = [&](bool with_nodes, bool with_chain) {
        MaskedPolylineView<Real> sv{};
        sv.seg_a = seg_a.data();
        sv.seg_b = seg_b.data();
        sv.end_a = end_a.data();
        sv.end_b = end_b.data();
        sv.ray_dir = ray_dir.data();
        sv.src_rc2 = src_rc2.data();
        sv.weight = weight.data();
        sv.src_group_i64 = src_grp.data();
        sv.src_id_i64 = src_id.data();
        sv.edge_a_i64 = edge_a.data();
        sv.edge_b_i64 = edge_b.data();
        sv.col_index_i64 = col_idx.data();
        if (with_nodes) {
            sv.node_a = node_a.data();
            sv.node_b = node_b.data();
            sv.node_flags = node_flags.data();
            sv.edge_ka_i64 = edge_ka.data();
            sv.edge_kb_i64 = edge_kb.data();
        }
        if (with_chain) {
            sv.chain_end_a = chain_end_a.data();
            sv.chain_end_b = chain_end_b.data();
            sv.chain_next = chain_next.data();
        }
        sv.size = kNs;
        return sv;
    };

    // Bitwise thread-count invariance for chained and unchained VJP.
    for (int mode = 0; mode < 3; ++mode) {
        const bool wn = (mode >= 1);
        const bool wc = (mode == 2);
        const auto tv = make_tv();
        const auto sv = make_sv(wn, wc);
        PolyGradBuf b1(kNt, kNs), b2(kNt, kNs), b4(kNt, kNs);
        biot_savart_open_polyline_vjp_cpu<Real>(tv, sv, adj_mat.data(), kNc, true, b1.view(wn, wc), 1);
        biot_savart_open_polyline_vjp_cpu<Real>(tv, sv, adj_mat.data(), kNc, true, b2.view(wn, wc), 2);
        biot_savart_open_polyline_vjp_cpu<Real>(tv, sv, adj_mat.data(), kNc, true, b4.view(wn, wc), 4);
        TENUON_TEST_CHECK(b1.bitwise_equal(b2));
        TENUON_TEST_CHECK(b1.bitwise_equal(b4));
    }

    // 2D projected VJP bitwise thread-count invariance.
    std::vector<Real> p2d_src(static_cast<std::size_t>(kNs) * 3U);
    std::vector<Real> p2d_str(kNs);
    std::vector<Real> p2d_adj(kNt);
    for (auto& v : p2d_src) v = static_cast<Real>(pos_dist(rng));
    for (auto& v : p2d_str) v = static_cast<Real>(w_dist(rng));
    for (auto& v : p2d_adj) v = static_cast<Real>(w_dist(rng));
    const Vec3<Real> axis{Real(0), Real(1), Real(0)};
    const OrientedTargetView<Real> otv{targets.data(), tvec.data(), kNt};
    const Line2DSourceView<Real> lsv{
        p2d_src.data(), p2d_str.data(), src_rc2.data(), Real(0), nullptr, kNs, src_grp.data()};
    const TargetCoreView<Real> tcv{nullptr, target_rc2.data(), true, tg_grp.data()};

    auto run_2d_vjp = [&](int nt_threads) {
        struct Out {
            std::vector<Real> gt, gn, gtr, gs, gw, gsr, ga;
        } o{
            std::vector<Real>(static_cast<std::size_t>(kNt) * 3U),
            std::vector<Real>(static_cast<std::size_t>(kNt) * 3U),
            std::vector<Real>(kNt),
            std::vector<Real>(static_cast<std::size_t>(kNs) * 3U),
            std::vector<Real>(kNs),
            std::vector<Real>(kNs),
            std::vector<Real>(3U),
        };
        Proj2DVjpOut<Real> v{
            o.gt.data(), o.gn.data(), o.gtr.data(),
            o.gs.data(), o.gw.data(), o.gsr.data(), o.ga.data()};
        biot_savart_2d_proj_vjp_cpu<Real>(otv, lsv, axis, tcv, p2d_adj.data(), v, nt_threads);
        return o;
    };
    const auto d1 = run_2d_vjp(1);
    const auto d2 = run_2d_vjp(2);
    const auto d4 = run_2d_vjp(4);
    auto eq_vec = [](const std::vector<Real>& a, const std::vector<Real>& b) {
        return std::memcmp(a.data(), b.data(), a.size() * sizeof(Real)) == 0;
    };
    TENUON_TEST_CHECK(eq_vec(d1.gt, d2.gt) && eq_vec(d1.gt, d4.gt));
    TENUON_TEST_CHECK(eq_vec(d1.gs, d2.gs) && eq_vec(d1.gs, d4.gs));
    TENUON_TEST_CHECK(eq_vec(d1.gw, d2.gw) && eq_vec(d1.gw, d4.gw));
    TENUON_TEST_CHECK(eq_vec(d1.gsr, d2.gsr) && eq_vec(d1.gsr, d4.gsr));
    TENUON_TEST_CHECK(eq_vec(d1.ga, d2.ga) && eq_vec(d1.ga, d4.ga));

    // Double-precision central FD verification & AVX2 parity.
    if constexpr (std::is_same_v<Real, double>) {
        const double h = 1e-6;
        for (int mode = 0; mode < 3; ++mode) {
            const bool wn = (mode >= 1);
            const bool wc = (mode == 2);
            const auto tv = make_tv();
            const auto sv = make_sv(wn, wc);
            PolyGradBuf g(kNt, kNs);
            biot_savart_open_polyline_vjp_cpu<double>(
                tv, sv, adj_mat.data(), kNc, true, g.view(wn, wc), 1);

            auto loss = [&]() {
                std::vector<double> mat(static_cast<std::size_t>(kNt) * kNc, 0.0);
                biot_savart_open_polyline_masked_forward_cpu<double>(
                    make_tv(), make_sv(wn, wc), kNc, true, mat.data(), nullptr, 1);
                double s = 0.0;
                for (std::size_t k = 0; k < mat.size(); ++k) {
                    s += mat[k] * adj_mat[k];
                }
                return s;
            };
            auto check_fd = [&](std::vector<double>& param, const std::vector<double>& grad,
                                std::size_t idx) {
                const double orig = param[idx];
                param[idx] = orig + h;
                const double lp = loss();
                param[idx] = orig - h;
                const double lm = loss();
                param[idx] = orig;
                const double fd = (lp - lm) / (2.0 * h);
                const double tol = 1e-6 * (1.0 + std::abs(fd));
                TENUON_TEST_CHECK(std::abs(grad[idx] - fd) <= tol);
            };
            check_fd(targets, g.g_targets, 10);
            check_fd(tvec, g.g_vec, 11);
            check_fd(target_rc2, g.g_target_rc2, 5);
            check_fd(seg_a, g.g_seg_a, 7);
            check_fd(seg_b, g.g_seg_b, 8);
            check_fd(end_a, g.g_end_a, 9);
            check_fd(end_b, g.g_end_b, 10);
            check_fd(ray_dir, g.g_ray_dir, 12);
            check_fd(src_rc2, g.g_src_rc2, 4);
            check_fd(weight, g.g_weight, 4);
            if (wn) {
                check_fd(node_a, g.g_node_a, 4);  // j=1 has node_flags[1]=1
                check_fd(node_b, g.g_node_b, 5);
            }
            if (wc) {
                check_fd(chain_end_a, g.g_chain_end_a, 4);  // j=1 has chain_next[1]=1
                check_fd(chain_end_b, g.g_chain_end_b, 5);
            }
        }

        // 2D projected VJP FD check.
        {
            auto loss2d = [&](const Vec3<double>& ax) {
                std::vector<double> out(kNt, 0.0);
                const Line2DSourceView<double> s2{
                    p2d_src.data(), p2d_str.data(), src_rc2.data(), 0.0, nullptr, kNs, src_grp.data()};
                const TargetCoreView<double> tc2{nullptr, target_rc2.data(), true, tg_grp.data()};
                biot_savart_2d_proj_cpu<double>(
                    {targets.data(), tvec.data(), kNt}, s2, ax, tc2, out.data(), 1);
                double s = 0.0;
                for (Index i = 0; i < kNt; ++i) s += out[i] * p2d_adj[i];
                return s;
            };
            auto chk = [&](std::vector<double>& param, const std::vector<double>& grad, std::size_t idx) {
                const double orig = param[idx];
                param[idx] = orig + h;
                const double lp = loss2d(axis);
                param[idx] = orig - h;
                const double lm = loss2d(axis);
                param[idx] = orig;
                const double fd = (lp - lm) / (2.0 * h);
                TENUON_TEST_CHECK(std::abs(grad[idx] - fd) <= 1e-6 * (1.0 + std::abs(fd)));
            };
            chk(targets, d1.gt, 6);
            chk(tvec, d1.gn, 7);
            chk(target_rc2, d1.gtr, 3);
            chk(p2d_src, d1.gs, 9);
            chk(p2d_str, d1.gw, 3);
            chk(src_rc2, d1.gsr, 3);
            const double fd_ax = (loss2d({axis.x + h, axis.y, axis.z}) -
                                  loss2d({axis.x - h, axis.y, axis.z})) / (2.0 * h);
            TENUON_TEST_CHECK(std::abs(d1.ga[0] - fd_ax) <= 1e-6 * (1.0 + std::abs(fd_ax)));
        }

        if (cpu_avx2_enabled()) {
            for (int mode = 0; mode < 3; ++mode) {
                const bool wn = (mode >= 1);
                const bool wc = (mode == 2);
                const auto tv = make_tv();
                const auto sv = make_sv(wn, wc);
                std::vector<double> m_scl(static_cast<std::size_t>(kNt) * kNc, 0.0);
                std::vector<double> m_avx(static_cast<std::size_t>(kNt) * kNc, 0.0);
                std::vector<double> e_scl(static_cast<std::size_t>(kNt) * 3U, 0.0);
                std::vector<double> e_avx(static_cast<std::size_t>(kNt) * 3U, 0.0);
                biot_savart_open_polyline_masked_forward_cpu<double>(tv, sv, kNc, true, m_scl.data(), nullptr, 1);
                tenuon::ops::detail::biot_savart_open_polyline_masked_forward_cpu_avx2(tv, sv, kNc, true, m_avx.data(), nullptr, 1);
                biot_savart_open_polyline_masked_forward_cpu<double>(tv, sv, kNc, false, nullptr, e_scl.data(), 1);
                tenuon::ops::detail::biot_savart_open_polyline_masked_forward_cpu_avx2(tv, sv, kNc, false, nullptr, e_avx.data(), 1);
                for (std::size_t k = 0; k < m_scl.size(); ++k) {
                    TENUON_TEST_CHECK(std::abs(m_avx[k] - m_scl[k]) <= 1e-12 * (1.0 + std::abs(m_scl[k])));
                }
                for (std::size_t k = 0; k < e_scl.size(); ++k) {
                    TENUON_TEST_CHECK(std::abs(e_avx[k] - e_scl[k]) <= 1e-12 * (1.0 + std::abs(e_scl[k])));
                }
                PolyGradBuf gs(kNt, kNs), ga(kNt, kNs);
                biot_savart_open_polyline_vjp_cpu<double>(tv, sv, adj_mat.data(), kNc, true, gs.view(wn, wc), 1);
                tenuon::ops::detail::biot_savart_open_polyline_vjp_cpu_avx2(tv, sv, adj_mat.data(), kNc, true, ga.view(wn, wc), 1);
                auto close = [](const std::vector<double>& a, const std::vector<double>& b) {
                    for (std::size_t k = 0; k < a.size(); ++k) {
                        TENUON_TEST_CHECK(std::abs(a[k] - b[k]) <= 1e-12 * (1.0 + std::abs(b[k])));
                    }
                };
                close(ga.g_targets, gs.g_targets);
                close(ga.g_vec, gs.g_vec);
                close(ga.g_target_rc2, gs.g_target_rc2);
                close(ga.g_seg_a, gs.g_seg_a);
                close(ga.g_seg_b, gs.g_seg_b);
                close(ga.g_end_a, gs.g_end_a);
                close(ga.g_end_b, gs.g_end_b);
                close(ga.g_ray_dir, gs.g_ray_dir);
                close(ga.g_src_rc2, gs.g_src_rc2);
                close(ga.g_weight, gs.g_weight);
                if (wn) {
                    close(ga.g_node_a, gs.g_node_a);
                    close(ga.g_node_b, gs.g_node_b);
                }
                if (wc) {
                    close(ga.g_chain_end_a, gs.g_chain_end_a);
                    close(ga.g_chain_end_b, gs.g_chain_end_b);
                }
            }
            struct OutD { std::vector<double> gt, gn, gtr, gs, gw, gsr, ga; };
            OutD da{
                std::vector<double>(static_cast<std::size_t>(kNt) * 3U),
                std::vector<double>(static_cast<std::size_t>(kNt) * 3U),
                std::vector<double>(kNt),
                std::vector<double>(static_cast<std::size_t>(kNs) * 3U),
                std::vector<double>(kNs),
                std::vector<double>(kNs),
                std::vector<double>(3U),
            };
            Proj2DVjpOut<double> va{
                da.gt.data(), da.gn.data(), da.gtr.data(),
                da.gs.data(), da.gw.data(), da.gsr.data(), da.ga.data()};
            tenuon::ops::detail::biot_savart_2d_proj_vjp_cpu_avx2(
                otv, lsv, axis, tcv, p2d_adj.data(), va, 1);
            auto close = [](const std::vector<double>& a, const std::vector<double>& b) {
                for (std::size_t k = 0; k < a.size(); ++k) {
                    TENUON_TEST_CHECK(std::abs(a[k] - b[k]) <= 1e-12 * (1.0 + std::abs(b[k])));
                }
            };
            close(da.gt, d1.gt);
            close(da.gn, d1.gn);
            close(da.gtr, d1.gtr);
            close(da.gs, d1.gs);
            close(da.gw, d1.gw);
            close(da.gsr, d1.gsr);
            close(da.ga, d1.ga);
        }
    }
}

/// The compact forms of a path leg and of a ray against the reference forms.
template <typename Real>
void test_vjp_compact_forms() {
    using namespace tenuon::core;
    using namespace tenuon::ops;
    namespace forms = tenuon::ops::detail;
    using V3 = Vec3<Real>;
    constexpr bool kDouble = sizeof(Real) == sizeof(double);
    const Real floor = kDouble ? Real(1e-300) : Real(1e-30);
    const Real tol = kDouble ? Real(1e-12) : Real(2e-4);
    const Real scale = Math<Real>::inv_4pi();
    const auto length = [](const V3& v) { return std::sqrt(dot(v, v)); };
    const auto node = [](const V3& r) { return forms::make_path_node(r, forms::fused_dot(r, r)); };
    std::mt19937 rng(77);
    std::uniform_real_distribution<Real> pos(Real(-2), Real(2));
    std::normal_distribution<Real> normal;
    const auto point = [&] { return V3{pos(rng), pos(rng), pos(rng)}; };
    const auto vector = [&] { return V3{normal(rng), normal(rng), normal(rng)}; };
    int obtuse = 0, outside = 0;
    for (int k = 0; k < 20000; ++k) {
        const V3 p = point(), a = point(), u = vector();
        // Long legs, short legs, and pairs without a core radius.
        const V3 b = (k % 2 == 0) ? point() : a + vector() * Real(0.3);
        const Real rc2 = (k % 5 == 0) ? Real(0) : Real(0.02);
        const auto na = node(p - a);
        const auto nb = node(p - b);
        const V3 leg = b - a;
        const Real t = dot(p - a, p - b);
        obtuse += (t < Real(0)) ? 1 : 0;
        outside += (na.d < t || nb.d < t) ? 1 : 0;

        V3 rp = V3::zero(), ra = V3::zero(), rb = V3::zero();
        Real rc = Real(0);
        const V3 rv = eval_seg_scully_vjp(p, a, b, rc2, floor, u, rp, ra, rb, rc);
        auto ga = forms::NodeAdjoint<Real>::zero();
        auto gb = forms::NodeAdjoint<Real>::zero();
        auto sums = forms::PairSums<Real>::zero();
        Real along = Real(0);
        V3 gr0 = V3::zero();
        forms::add_segment_vjp(na, nb, leg, forms::fused_dot(leg, leg), {rc2, rc2 + rc2}, true, u * scale, ga, gb,
                               sums, along, gr0);
        const V3 da = ga.value(na), db = gb.value(nb);
        const Real size = std::max(std::max(length(rp), length(ra)), length(rb));
        TENUON_TEST_CHECK(length(sums.v * scale - rv) <= tol * length(rv));
        TENUON_TEST_CHECK(length(da + db - rp) <= tol * size);
        TENUON_TEST_CHECK(length(V3::zero() - da - leg * along - gr0 - ra) <= tol * size);
        TENUON_TEST_CHECK(length(leg * along + gr0 - db - rb) <= tol * size);
        TENUON_TEST_CHECK(std::abs(sums.core - rc) <= Real(100) * tol * std::abs(rc));

        // A leg that is not active adds nothing.
        auto off = forms::PairSums<Real>::zero();
        auto g0 = forms::NodeAdjoint<Real>::zero();
        auto g1 = forms::NodeAdjoint<Real>::zero();
        Real none = Real(0);
        V3 gr0_off = V3::zero();
        forms::add_segment_vjp(na, nb, leg, forms::fused_dot(leg, leg), {rc2, rc2 + rc2}, false, u, g0, g1, off, none,
                               gr0_off);
        TENUON_TEST_CHECK(length(off.v) == Real(0) && length(g0.value(na)) == Real(0));
        TENUON_TEST_CHECK(length(g1.value(nb)) == Real(0) && off.core == Real(0) && none == Real(0) &&
                          length(gr0_off) == Real(0));

        // Ray with both signs.
        const V3 q = vector();
        const V3 dir = q * (Real(1) / length(q));
        V3 sp = V3::zero(), sa = V3::zero(), sd = V3::zero();
        Real sc = Real(0);
        const V3 sv = eval_ray_scully_vjp(p, a, dir, rc2, floor, u, sp, sa, sd, sc);
        const Real ray_size = std::max(length(sp), length(sd));
        for (const Real sign : {Real(1), Real(-1)}) {
            auto gr = forms::NodeAdjoint<Real>::zero();
            auto ray = forms::PairSums<Real>::zero();
            V3 gd = V3::zero();
            if (sign > Real(0)) {
                forms::add_ray_vjp<false>(na, dir, {rc2, rc2 + rc2}, true, u * scale, gr, gd, ray);
            } else {
                forms::add_ray_vjp<true>(na, dir, {rc2, rc2 + rc2}, true, u * scale, gr, gd, ray);
            }
            TENUON_TEST_CHECK(length(ray.v * (sign * scale) - sv) <= tol * length(sv));
            TENUON_TEST_CHECK(length(gr.value(na) * sign - sp) <= tol * ray_size);
            TENUON_TEST_CHECK(length(gd * sign - sd) <= tol * ray_size);
            TENUON_TEST_CHECK(std::abs(ray.core * sign - sc) <= Real(100) * tol * std::abs(sc));
        }
    }
    TENUON_TEST_CHECK(obtuse > 500 && outside > 5000);

    // Range of the compact forms.
    const Real big = std::ldexp(Real(1), kDouble ? 200 : 30);
    const Real inf = std::numeric_limits<Real>::infinity();
    for (const Real v : {Real(1), Real(0.02), Real(1) / big, big * Real(0.5)}) {
        TENUON_TEST_CHECK(forms::vjp_in_range(v) == 1U);
    }
    for (const Real v : {Real(0), Real(-1), big, Real(0.25) / big, inf, -inf, std::numeric_limits<Real>::quiet_NaN(),
                         std::numeric_limits<Real>::denorm_min()}) {
        TENUON_TEST_CHECK(forms::vjp_in_range(v) == 0U);
    }

    // Collinear target inside a segment with rc2 == 0 (z <= vjp_floor<Real>()) gives exact zero.
    {
        const V3 a{Real(0), Real(0), Real(0)};
        const V3 b{Real(1), Real(0), Real(0)};
        const V3 p{Real(0.5), Real(0), Real(0)};
        const V3 u{Real(0.3), Real(-0.7), Real(0.5)};
        const V3 leg = b - a;
        const auto na = forms::make_path_node(p - a, forms::fused_dot(p - a, p - a));
        const auto nb = forms::make_path_node(p - b, forms::fused_dot(p - b, p - b));
        auto ga = forms::NodeAdjoint<Real>::zero();
        auto gb = forms::NodeAdjoint<Real>::zero();
        auto sums = forms::PairSums<Real>::zero();
        Real along = Real(0);
        V3 gr0 = V3::zero();
        forms::add_segment_vjp(na, nb, leg, forms::fused_dot(leg, leg), {Real(0), Real(0)}, true, u * scale, ga, gb,
                               sums, along, gr0);
        TENUON_TEST_CHECK(length(sums.v) == Real(0));
        TENUON_TEST_CHECK(length(ga.value(na)) == Real(0));
        TENUON_TEST_CHECK(length(gb.value(nb)) == Real(0));
        TENUON_TEST_CHECK(sums.core == Real(0) && along == Real(0) && length(gr0) == Real(0));

        // Collinear target on a forward ray with rc2 == 0 gives exact zero.
        const V3 dir{Real(1), Real(0), Real(0)};
        auto gr = forms::NodeAdjoint<Real>::zero();
        auto ray = forms::PairSums<Real>::zero();
        V3 gd = V3::zero();
        forms::add_ray_vjp<false>(na, dir, {Real(0), Real(0)}, true, u * scale, gr, gd, ray);
        TENUON_TEST_CHECK(length(ray.v) == Real(0));
        TENUON_TEST_CHECK(length(gr.value(na)) == Real(0));
        TENUON_TEST_CHECK(length(gd) == Real(0) && ray.core == Real(0));

        // Check FP64 reciprocal range guard (2^-900, 2^900) used by compact VJP forms.
        if constexpr (kDouble) {
            TENUON_TEST_CHECK(forms::vjp_rcp_in_range(1.0e-270));
            TENUON_TEST_CHECK(!forms::vjp_rcp_in_range(1.0e-280));
            TENUON_TEST_CHECK(!forms::vjp_rcp_in_range(1.0e-300));
            TENUON_TEST_CHECK(!forms::vjp_rcp_in_range(0.0));
            TENUON_TEST_CHECK(!forms::vjp_rcp_in_range(std::ldexp(1.0, 900)));
            TENUON_TEST_CHECK(forms::vjp_rcp_in_range(std::ldexp(1.0, 899)));
            // Near-collinear FP64 segment with 1e-300 < z < 2^-900 uses safe division (not reciprocal_f64).
            const V3 p_tiny{0.5, 1.0e-145, 0.0};
            const auto na_t = forms::make_path_node(p_tiny - a, forms::fused_dot(p_tiny - a, p_tiny - a));
            const auto nb_t = forms::make_path_node(p_tiny - b, forms::fused_dot(p_tiny - b, p_tiny - b));
            const V3 u_t{0.3, -0.7, 0.0};
            auto ga_t = forms::NodeAdjoint<Real>::zero();
            auto gb_t = forms::NodeAdjoint<Real>::zero();
            auto sums_t = forms::PairSums<Real>::zero();
            Real along_t = 0.0;
            V3 gr0_t = V3::zero();
            forms::add_segment_vjp(na_t, nb_t, leg, forms::fused_dot(leg, leg), {0.0, 0.0}, true, u_t * scale, ga_t,
                                   gb_t, sums_t, along_t, gr0_t);
            V3 rp_t = V3::zero(), ra_t = V3::zero(), rb_t = V3::zero();
            Real rc_t = 0.0;
            const V3 rv_t = eval_seg_scully_vjp(p_tiny, a, b, 0.0, floor, u_t, rp_t, ra_t, rb_t, rc_t);
            TENUON_TEST_CHECK(std::isfinite(sums_t.v.x) && std::isfinite(sums_t.v.y) && std::isfinite(sums_t.v.z));
            TENUON_TEST_CHECK(length(sums_t.v * scale - rv_t) <= tol * length(rv_t));
            TENUON_TEST_CHECK(std::isfinite(ga_t.value(na_t).y) && std::isfinite(gb_t.value(nb_t).y));
        }
    }
}

}  // namespace

int main() {
    test_midpoint_and_ray_limits<float>();
    test_midpoint_and_ray_limits<double>();
    test_reduce_and_matrix_parity<float>();
    test_reduce_and_matrix_parity<double>();
    test_2d_proj_and_open_polyline<float>();
    test_2d_proj_and_open_polyline<double>();
    test_closed_loop_and_polyline_diff<float>();
    test_closed_loop_and_polyline_diff<double>();
    test_vjp_determinism_and_fd<float>();
    test_vjp_determinism_and_fd<double>();
    test_vjp_compact_forms<float>();
    test_vjp_compact_forms<double>();
    std::cout << "test_biot_savart: passed\n";
    return 0;
}
