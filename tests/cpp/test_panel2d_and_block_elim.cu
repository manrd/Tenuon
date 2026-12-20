// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/ops/dispatch.hpp"
#include "tenuon/ops/laplace_singularity_avx2.hpp"

#define TENUON_TEST_CHECK(cond)                                                 \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__      \
                      << ": " << #cond << "\n";                                 \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

namespace {

void test_laplace_2d_cpu() {
    const std::vector<double> targets = {
        0.5, 0.25,
        0.5, 2.0,
        -0.3, 0.7,
        3.5, 1.2,
    };
    const std::vector<double> seg_start = {0.0, 0.5, 1.0, 0.6};
    const std::vector<double> seg_end = {1.0, 0.6, 2.0, 0.2};
    const tenuon::core::Index nt = 4;
    const tenuon::core::Index ns = 2;

    std::vector<double> psi1(nt * ns, 0.0);
    std::vector<double> psi2(nt * ns, 0.0);
    tenuon::ops::launch_laplace_2d_segment_stream_linear_cpu<double>(
        targets.data(), nt, seg_start.data(), seg_end.data(), ns, 0.0, 1.0e-12, psi1.data(), psi2.data(), 0);
    for (double v : psi1) {
        TENUON_TEST_CHECK(std::isfinite(v));
    }
    for (double v : psi2) {
        TENUON_TEST_CHECK(std::isfinite(v));
    }

    // Check continuity of linear stream integral across r = 2 * L.
    const std::vector<double> seg_s0 = {0.0, 0.0};
    const std::vector<double> seg_e0 = {1.0, 0.0};
    const double eps = 1.0e-7;
    const std::vector<double> probe = {0.5, 2.0 - eps, 0.5, 2.0 + eps};
    std::vector<double> c1(2, 0.0), c2(2, 0.0);
    tenuon::ops::launch_laplace_2d_segment_stream_linear_cpu<double>(
        probe.data(), 2, seg_s0.data(), seg_e0.data(), 1, 0.0, 1.0e-12, c1.data(), c2.data(), 1);
    TENUON_TEST_CHECK(std::abs(c1[1] - c1[0]) < 1.0e-6);
    TENUON_TEST_CHECK(std::abs(c2[1] - c2[0]) < 1.0e-6);

    // Check matrix-free velocity eval matches tensor contraction.
    std::vector<double> g1(nt * 2 * ns, 0.0), g2(nt * 2 * ns, 0.0), gc(nt * 2 * ns, 0.0);
    tenuon::ops::launch_laplace_2d_segment_velocity_linear_cpu<double>(
        targets.data(), nt, seg_start.data(), seg_end.data(), ns, -1.0, g1.data(), g2.data(), 0);
    tenuon::ops::launch_laplace_2d_segment_velocity_const_cpu<double>(
        targets.data(), nt, seg_start.data(), seg_end.data(), ns, 1.0, 1.0e-12, gc.data(), 0);
    const std::vector<double> s1 = {0.3, -0.2};
    const std::vector<double> s2 = {-0.1, 0.4};
    const std::vector<double> sc = {0.15, -0.05};
    std::vector<double> vel(nt * 2, 0.0);
    tenuon::ops::launch_laplace_2d_segment_velocity_eval_cpu<double>(
        targets.data(), nt, seg_start.data(), seg_end.data(), ns,
        s1.data(), s2.data(), sc.data(), -1.0, 1.0, 1.0e-12, vel.data(), 0);
    for (tenuon::core::Index i = 0; i < nt; ++i) {
        for (tenuon::core::Index d = 0; d < 2; ++d) {
            double ref = 0.0;
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                ref += s1[j] * g1[(2 * i + d) * ns + j]
                       + s2[j] * g2[(2 * i + d) * ns + j]
                       + sc[j] * gc[(2 * i + d) * ns + j];
            }
            TENUON_TEST_CHECK(std::abs(vel[2 * i + d] - ref) < 1.0e-13);
        }
    }

    // Check const stream branches return finite values.
    std::vector<double> sc_out(nt * ns, 0.0);
    tenuon::ops::launch_laplace_2d_segment_stream_const_cpu<double>(
        targets.data(), nt, seg_start.data(), seg_end.data(), ns,
        tenuon::ops::StreamBranch2D::PosTangent, true, 1.0, 1.0e-12, sc_out.data(), 0);
    for (double v : sc_out) {
        TENUON_TEST_CHECK(std::isfinite(v));
    }
}

void test_block_elim_cpu() {
    const tenuon::core::Index batch = 1;
    const tenuon::core::Index n = 3;
    const tenuon::core::Index n3 = 3 * n;
    std::vector<double> jac(n3 * n3, 0.0);
    std::vector<double> rhs(n3, 0.0);
    // Diagonally dominant structured system with chain coupling (0 -> 1 -> 2).
    for (tenuon::core::Index i = 0; i < n3; ++i) {
        jac[i * n3 + i] = 4.0 + 0.1 * static_cast<double>(i);
        rhs[i] = 1.0 + 0.25 * static_cast<double>(i);
    }
    jac[1 * n3 + 0] = 0.3;
    jac[3 * n3 + 0] = -0.2;
    jac[6 * n3 + 3] = 0.15;
    jac[8 * n3 + 2] = -0.1;
    const std::vector<std::int64_t> order = {0, 1, 2};
    const std::vector<std::int64_t> parents = {-1, -1, 0, -1, 1, -1};

    std::vector<double> a(3 * n * n, 0.0), b(3 * n, 0.0), scale(n * 6, 0.0);
    std::vector<std::int64_t> pivots(n * 2, 0);
    bool bad[1] = {false};

    tenuon::ops::launch_block3_schur_reduce_cpu<double>(
        jac.data(), rhs.data(), order.data(), parents.data(),
        batch, n, a.data(), b.data(), bad, pivots.data(), scale.data(), 1);
    TENUON_TEST_CHECK(!bad[0]);

    // RHS-only replay must match b identically.
    std::vector<double> b_replay(3 * n, 0.0);
    tenuon::ops::launch_block3_schur_rhs_reduce_cpu<double>(
        jac.data(), rhs.data(), order.data(), parents.data(),
        b.data(), bad, pivots.data(), scale.data(), batch, n, b_replay.data(), 1);
    for (std::size_t i = 0; i < b.size(); ++i) {
        TENUON_TEST_CHECK(std::abs(b_replay[i] - b[i]) < 1.0e-14);
    }

    // Residual check on zero step should fail.
    std::vector<double> zero_step(n3, 0.0);
    bool ok[1] = {true};
    tenuon::ops::launch_linear_residual_check_cpu<double>(
        jac.data(), rhs.data(), zero_step.data(), batch, n3, ok, 1);
    TENUON_TEST_CHECK(!ok[0]);
}

void test_laplace_line_singularity_cpu() {
    constexpr double kInv4Pi = 0.07957747154594766788444188168626;

    // Analytical check: single monopole at origin and single dipole at origin.
    const std::vector<double> src0 = {0.0, 0.0, 0.0};
    const std::vector<double> mono1 = {2.0};
    const std::vector<double> dip0 = {0.0, 0.0, 0.0};
    const std::vector<double> tgt_x = {2.0, 0.0, 0.0};
    std::vector<double> out(3, 0.0);

    // Pure monopole at (2, 0, 0): u = (1/(4*pi)) * (2 / 8) * (2, 0, 0) = (0.5/(4*pi), 0, 0).
    tenuon::ops::launch_laplace_line_singularity_eval_cpu<double>(
        tgt_x.data(), 1, src0.data(), mono1.data(), dip0.data(), 1, out.data(), 1);
    TENUON_TEST_CHECK(std::abs(out[0] - 0.5 * kInv4Pi) < 1.0e-15);
    TENUON_TEST_CHECK(std::abs(out[1]) < 1.0e-15);
    TENUON_TEST_CHECK(std::abs(out[2]) < 1.0e-15);

    // Pure dipole d = (0, 0, 3) at (0, 0, 2): r = (0, 0, 2), r^2 = 4, r^3 = 8.
    // radial = -3 * 6 / 4 = -4.5, radial * r + d = (0, 0, -6), u_z = -6 / (8 * 4 * pi).
    const std::vector<double> mono0 = {0.0};
    const std::vector<double> dip_z = {0.0, 0.0, 3.0};
    const std::vector<double> tgt_z = {0.0, 0.0, 2.0};
    tenuon::ops::launch_laplace_line_singularity_eval_cpu<double>(
        tgt_z.data(), 1, src0.data(), mono0.data(), dip_z.data(), 1, out.data(), 1);
    TENUON_TEST_CHECK(std::abs(out[0]) < 1.0e-15);
    TENUON_TEST_CHECK(std::abs(out[1]) < 1.0e-15);
    TENUON_TEST_CHECK(std::abs(out[2] - (-0.75 * kInv4Pi)) < 1.0e-15);

    // Multi-point parity: AVX2 vs scalar reference on non-multiple-of-4 count.
    const tenuon::core::Index nt = 13;
    const tenuon::core::Index ns = 9;
    std::vector<double> targets(static_cast<std::size_t>(nt) * 3U);
    std::vector<double> sources(static_cast<std::size_t>(ns) * 3U);
    std::vector<double> mono(static_cast<std::size_t>(ns));
    std::vector<double> dipole(static_cast<std::size_t>(ns) * 3U);
    for (tenuon::core::Index i = 0; i < nt; ++i) {
        const auto di = static_cast<double>(i);
        targets[static_cast<std::size_t>(i) * 3U + 0U] = -1.2 + 0.31 * di;
        targets[static_cast<std::size_t>(i) * 3U + 1U] = 0.7 + 0.19 * di;
        targets[static_cast<std::size_t>(i) * 3U + 2U] = 0.5 - 0.13 * di;
    }
    for (tenuon::core::Index j = 0; j < ns; ++j) {
        const auto dj = static_cast<double>(j);
        sources[static_cast<std::size_t>(j) * 3U + 0U] = -0.8 + 0.23 * dj;
        sources[static_cast<std::size_t>(j) * 3U + 1U] = -0.4 + 0.11 * dj;
        sources[static_cast<std::size_t>(j) * 3U + 2U] = -0.2 + 0.07 * dj;
        mono[static_cast<std::size_t>(j)] = 0.5 - 0.17 * dj;
        dipole[static_cast<std::size_t>(j) * 3U + 0U] = 0.2 + 0.09 * dj;
        dipole[static_cast<std::size_t>(j) * 3U + 1U] = -0.3 + 0.14 * dj;
        dipole[static_cast<std::size_t>(j) * 3U + 2U] = 0.6 - 0.05 * dj;
    }

    std::vector<double> ref(static_cast<std::size_t>(nt) * 3U, 0.0);
    for (tenuon::core::Index i = 0; i < nt; ++i) {
        const std::size_t ti = static_cast<std::size_t>(i) * 3U;
        double ux = 0.0;
        double uy = 0.0;
        double uz = 0.0;
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const std::size_t si = static_cast<std::size_t>(j) * 3U;
            const double rx = targets[ti + 0U] - sources[si + 0U];
            const double ry = targets[ti + 1U] - sources[si + 1U];
            const double rz = targets[ti + 2U] - sources[si + 2U];
            const double r2 = rx * rx + ry * ry + rz * rz;
            const double r3 = r2 * std::sqrt(r2);
            const double dot_rd =
                rx * dipole[si + 0U] + ry * dipole[si + 1U] + rz * dipole[si + 2U];
            const double radial = mono[static_cast<std::size_t>(j)] - 3.0 * dot_rd / r2;
            ux += (radial * rx + dipole[si + 0U]) / r3;
            uy += (radial * ry + dipole[si + 1U]) / r3;
            uz += (radial * rz + dipole[si + 2U]) / r3;
        }
        ref[ti + 0U] = ux * kInv4Pi;
        ref[ti + 1U] = uy * kInv4Pi;
        ref[ti + 2U] = uz * kInv4Pi;
    }

    std::vector<double> got_dispatch(static_cast<std::size_t>(nt) * 3U, 0.0);
    std::vector<double> got_avx2(static_cast<std::size_t>(nt) * 3U, 0.0);
    tenuon::ops::launch_laplace_line_singularity_eval_cpu<double>(
        targets.data(), nt, sources.data(), mono.data(), dipole.data(), ns, got_dispatch.data(), 0);
    tenuon::ops::detail::laplace_line_singularity_eval_cpu_avx2(
        targets.data(), nt, sources.data(), mono.data(), dipole.data(), ns, got_avx2.data(), 2);
    for (std::size_t k = 0; k < ref.size(); ++k) {
        const double scale = 1.0 + std::abs(ref[k]);
        TENUON_TEST_CHECK(std::abs(got_dispatch[k] - ref[k]) <= 1.0e-13 * scale);
        TENUON_TEST_CHECK(std::abs(got_avx2[k] - ref[k]) <= 1.0e-13 * scale);
    }

    // Coincident point must throw std::invalid_argument on CPU (both dispatch and AVX2).
    bool threw_dispatch = false;
    try {
        tenuon::ops::launch_laplace_line_singularity_eval_cpu<double>(
            src0.data(), 1, src0.data(), mono1.data(), dip_z.data(), 1, out.data(), 0);
    } catch (const std::invalid_argument&) {
        threw_dispatch = true;
    }
    TENUON_TEST_CHECK(threw_dispatch);

    bool threw_avx2 = false;
    try {
        std::vector<double> bad_targets = targets;
        bad_targets[0] = sources[0];
        bad_targets[1] = sources[1];
        bad_targets[2] = sources[2];
        tenuon::ops::detail::laplace_line_singularity_eval_cpu_avx2(
            bad_targets.data(), nt, sources.data(), mono.data(), dipole.data(), ns,
            got_avx2.data(), 2);
    } catch (const std::invalid_argument&) {
        threw_avx2 = true;
    }
    TENUON_TEST_CHECK(threw_avx2);
}

#if TENUON_ENABLE_CUDA && defined(__CUDACC__)
void test_cuda_smoke() {
    if (!tenuon::core::has_cuda_backend()) {
        return;
    }
    tenuon::core::Stream st(tenuon::core::Backend::Cuda);
    const std::vector<double> h_t = {0.5, 0.4, 1.5, 0.8};
    const std::vector<double> h_s = {0.0, 0.1, 1.0, 0.2};
    const std::vector<double> h_e = {1.0, 0.2, 2.0, 0.1};
    tenuon::core::DeviceBuffer<double> d_t(h_t.size(), st, tenuon::core::Backend::Cuda);
    tenuon::core::DeviceBuffer<double> d_s(h_s.size(), st, tenuon::core::Backend::Cuda);
    tenuon::core::DeviceBuffer<double> d_e(h_e.size(), st, tenuon::core::Backend::Cuda);
    tenuon::core::DeviceBuffer<double> d_o1(4U, st, tenuon::core::Backend::Cuda);
    tenuon::core::DeviceBuffer<double> d_o2(4U, st, tenuon::core::Backend::Cuda);
    d_t.copy_from_host(h_t.data(), h_t.size(), st);
    d_s.copy_from_host(h_s.data(), h_s.size(), st);
    d_e.copy_from_host(h_e.data(), h_e.size(), st);
    tenuon::ops::launch_laplace_2d_segment_stream_linear_cuda<double>(
        d_t.data(), 2, d_s.data(), d_e.data(), 2, 0.0, 1.0e-12, d_o1.data(), d_o2.data(), st);
    st.synchronize();
    std::vector<double> h_o1(4, 0.0), h_o2(4, 0.0), ref1(4, 0.0), ref2(4, 0.0);
    d_o1.copy_to_host(h_o1.data(), h_o1.size(), st);
    d_o2.copy_to_host(h_o2.data(), h_o2.size(), st);
    st.synchronize();
    tenuon::ops::launch_laplace_2d_segment_stream_linear_cpu<double>(
        h_t.data(), 2, h_s.data(), h_e.data(), 2, 0.0, 1.0e-12, ref1.data(), ref2.data(), 1);
    for (int i = 0; i < 4; ++i) {
        TENUON_TEST_CHECK(std::abs(h_o1[i] - ref1[i]) < 1.0e-12);
        TENUON_TEST_CHECK(std::abs(h_o2[i] - ref2[i]) < 1.0e-12);
    }

    // Laplace line singularity CUDA smoke + coincident NaN guard (double and float).
    const std::vector<double> h_lt = {2.0, 0.0, 0.0, 0.0, 0.0, 2.0};
    const std::vector<double> h_ls = {0.0, 0.0, 0.0};
    const std::vector<double> h_lm = {1.5};
    const std::vector<double> h_ld = {0.0, 0.0, 3.0};
    tenuon::core::DeviceBuffer<double> d_lt(h_lt.size(), st, tenuon::core::Backend::Cuda);
    tenuon::core::DeviceBuffer<double> d_ls(h_ls.size(), st, tenuon::core::Backend::Cuda);
    tenuon::core::DeviceBuffer<double> d_lm(h_lm.size(), st, tenuon::core::Backend::Cuda);
    tenuon::core::DeviceBuffer<double> d_ld(h_ld.size(), st, tenuon::core::Backend::Cuda);
    tenuon::core::DeviceBuffer<double> d_lo(h_lt.size(), st, tenuon::core::Backend::Cuda);
    d_lt.copy_from_host(h_lt.data(), h_lt.size(), st);
    d_ls.copy_from_host(h_ls.data(), h_ls.size(), st);
    d_lm.copy_from_host(h_lm.data(), h_lm.size(), st);
    d_ld.copy_from_host(h_ld.data(), h_ld.size(), st);
    tenuon::ops::launch_laplace_line_singularity_eval_cuda<double>(
        d_lt.data(), 2, d_ls.data(), d_lm.data(), d_ld.data(), 1, d_lo.data(), st);
    st.synchronize();
    std::vector<double> h_lo(h_lt.size(), 0.0), ref_lo(h_lt.size(), 0.0);
    d_lo.copy_to_host(h_lo.data(), h_lo.size(), st);
    st.synchronize();
    tenuon::ops::launch_laplace_line_singularity_eval_cpu<double>(
        h_lt.data(), 2, h_ls.data(), h_lm.data(), h_ld.data(), 1, ref_lo.data(), 1);
    for (std::size_t i = 0; i < h_lo.size(); ++i) {
        TENUON_TEST_CHECK(std::abs(h_lo[i] - ref_lo[i]) < 1.0e-13);
    }

    const std::vector<float> h_ltf = {2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> h_lsf = {0.0f, 0.0f, 0.0f};
    const std::vector<float> h_lmf = {1.5f};
    const std::vector<float> h_ldf = {0.0f, 0.0f, 3.0f};
    tenuon::core::DeviceBuffer<float> d_ltf(h_ltf.size(), st, tenuon::core::Backend::Cuda);
    tenuon::core::DeviceBuffer<float> d_lsf(h_lsf.size(), st, tenuon::core::Backend::Cuda);
    tenuon::core::DeviceBuffer<float> d_lmf(h_lmf.size(), st, tenuon::core::Backend::Cuda);
    tenuon::core::DeviceBuffer<float> d_ldf(h_ldf.size(), st, tenuon::core::Backend::Cuda);
    tenuon::core::DeviceBuffer<float> d_lof(h_ltf.size(), st, tenuon::core::Backend::Cuda);
    d_ltf.copy_from_host(h_ltf.data(), h_ltf.size(), st);
    d_lsf.copy_from_host(h_lsf.data(), h_lsf.size(), st);
    d_lmf.copy_from_host(h_lmf.data(), h_lmf.size(), st);
    d_ldf.copy_from_host(h_ldf.data(), h_ldf.size(), st);
    tenuon::ops::launch_laplace_line_singularity_eval_cuda<float>(
        d_ltf.data(), 2, d_lsf.data(), d_lmf.data(), d_ldf.data(), 1, d_lof.data(), st);
    st.synchronize();
    std::vector<float> h_lof(h_ltf.size(), 0.0f);
    d_lof.copy_to_host(h_lof.data(), h_lof.size(), st);
    st.synchronize();
    TENUON_TEST_CHECK(std::isfinite(h_lof[0]));
    TENUON_TEST_CHECK(std::isnan(h_lof[3]));
    TENUON_TEST_CHECK(std::isnan(h_lof[4]));
    TENUON_TEST_CHECK(std::isnan(h_lof[5]));
}
#endif

}  // namespace

int main() {
    test_laplace_2d_cpu();
    test_block_elim_cpu();
    test_laplace_line_singularity_cpu();
#if TENUON_ENABLE_CUDA && defined(__CUDACC__)
    test_cuda_smoke();
#endif
    std::cout << "test_panel2d_and_block_elim: passed\n";
    return 0;
}
