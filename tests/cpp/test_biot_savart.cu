// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#include "tenuon/core/config.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/ops/biot_savart.cuh"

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

    if (has_cuda_backend()) {
        Stream gpu_st(Backend::Cuda);
        DeviceBuffer<Real> d_targets(kNt * 3, gpu_st, Backend::Cuda);
        DeviceBuffer<Real> d_a(kNs * 3, gpu_st, Backend::Cuda);
        DeviceBuffer<Real> d_b(kNs * 3, gpu_st, Backend::Cuda);
        DeviceBuffer<Real> d_gamma(kNs, gpu_st, Backend::Cuda);
        DeviceBuffer<Real> d_rc(kNs, gpu_st, Backend::Cuda);
        DeviceBuffer<Real> d_out(kNt * 3, gpu_st, Backend::Cuda);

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
            Backend::Cuda,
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

}  // namespace

int main() {
    test_midpoint_and_ray_limits<float>();
    test_midpoint_and_ray_limits<double>();
    test_reduce_and_matrix_parity<float>();
    test_reduce_and_matrix_parity<double>();
    std::cout << "test_biot_savart: passed\n";
    return 0;
}
