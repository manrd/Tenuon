// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/stream.hpp"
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
}
#endif

}  // namespace

int main() {
    test_laplace_2d_cpu();
    test_block_elim_cpu();
#if TENUON_ENABLE_CUDA && defined(__CUDACC__)
    test_cuda_smoke();
#endif
    std::cout << "test_panel2d_and_block_elim: passed\n";
    return 0;
}
