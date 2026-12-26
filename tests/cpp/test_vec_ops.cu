// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "tenuon/core/config.hpp"
#include "gpu_test_backend.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/interact/vec_ops.cuh"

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
void test_vec_ops_on_backend(tenuon::core::Backend backend) {
    using namespace tenuon::core;
    using namespace tenuon::interact;

    constexpr std::size_t kCap = 2048U;
    constexpr std::size_t kN = 1024U;
    const double tol = std::is_same_v<Real, float> ? 1e-5 : 1e-13;

    Stream st(backend);
    DeviceBuffer<Real> bx(backend);
    DeviceBuffer<Real> by(backend);
    DeviceBuffer<Real> bz(backend);
    DeviceBuffer<Real> bw(backend);
    bx.reserve(kCap, st);
    by.reserve(kCap, st);
    bz.reserve(kCap, st);
    bw.reserve(kCap, st);

    std::vector<Real> hx(kN);
    std::vector<Real> hy(kN);
    std::vector<Real> hz(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        hx[i] = static_cast<Real>(0.1 * static_cast<double>(i) - 5.0);
        hy[i] = static_cast<Real>(-0.25 * static_cast<double>(i) + 3.0);
        hz[i] = static_cast<Real>(0.05 * static_cast<double>(i) + 1.0);
    }

    bx.copy_from_host(hx.data(), kN, st);
    by.copy_from_host(hy.data(), kN, st);
    bz.copy_from_host(hz.data(), kN, st);
    bw.resize(kN, st);

    axpby<Real>(Real(2.5), bx.cview(), Real(-1.5), by.view(), backend, st);
    axpbypcz<Real>(
        Real(1.2), bx.cview(),
        Real(-0.8), by.cview(),
        Real(0.4), bz.cview(),
        Real(3.5), bw.view(),
        backend, st);

    std::vector<Real> hy_out(kN, Real(0));
    std::vector<Real> hw_out(kN, Real(0));
    by.copy_to_host(hy_out.data(), kN, st);
    bw.copy_to_host(hw_out.data(), kN, st);
    st.synchronize();

    for (std::size_t i = 0; i < kN; ++i) {
        const double exp_y = 2.5 * static_cast<double>(hx[i]) - 1.5 * static_cast<double>(hy[i]);
        TENUON_TEST_CHECK(std::abs(static_cast<double>(hy_out[i]) - exp_y) <= tol * (1.0 + std::abs(exp_y)));
        const double exp_w =
            1.2 * static_cast<double>(hx[i]) - 0.8 * exp_y + 0.4 * static_cast<double>(hz[i]) + 3.5;
        TENUON_TEST_CHECK(std::abs(static_cast<double>(hw_out[i]) - exp_w) <= tol * (1.0 + std::abs(exp_w)));
    }

    // Aliased axpby(alpha, y, beta, y) -> y <- (alpha + beta) * y.
    axpby<Real>(Real(1.5), by.cview(), Real(0.5), by.view(), backend, st);
    std::vector<Real> hy_alias(kN, Real(0));
    by.copy_to_host(hy_alias.data(), kN, st);
    st.synchronize();
    for (std::size_t i = 0; i < kN; ++i) {
        const double exp_a = 2.0 * static_cast<double>(hy_out[i]);
        TENUON_TEST_CHECK(std::abs(static_cast<double>(hy_alias[i]) - exp_a) <= tol * (1.0 + std::abs(exp_a)));
    }

    // Zero reallocation across 100 consecutive resize + fused_update_vec3 steps.
    constexpr std::size_t kVecCap = 600U;
    DeviceBuffer<Real> pos(backend);
    DeviceBuffer<Real> v1(backend);
    DeviceBuffer<Real> v2(backend);
    pos.reserve(kVecCap * 3U, st);
    v1.reserve(kVecCap * 3U, st);
    v2.reserve(kVecCap * 3U, st);

    const Real* const base_pos = pos.data();
    std::vector<Real> h_pos(kVecCap * 3U, Real(0));
    std::vector<Real> h_v1(kVecCap * 3U, Real(1));
    std::vector<Real> h_v2(kVecCap * 3U, Real(2));
    pos.copy_from_host(h_pos.data(), kVecCap * 3U, st);
    v1.copy_from_host(h_v1.data(), kVecCap * 3U, st);
    v2.copy_from_host(h_v2.data(), kVecCap * 3U, st);

    for (std::size_t step = 1U; step <= 100U; ++step) {
        const std::size_t n_pts = (step * 5U) % kVecCap + 1U;
        pos.resize(n_pts * 3U, st);
        v1.resize(n_pts * 3U, st);
        v2.resize(n_pts * 3U, st);
        TENUON_TEST_CHECK(pos.data() == base_pos);

        fused_update_vec3<Real>(
            Vec3AoS<Real>{pos.data(), static_cast<Index>(n_pts)},
            Real(0.5),
            ConstVec3AoS<Real>{v1.data(), static_cast<Index>(n_pts)},
            Real(-0.25),
            ConstVec3AoS<Real>{v2.data(), static_cast<Index>(n_pts)},
            Vec3<Real>{Real(0.1), Real(0.2), Real(0.3)},
            backend,
            st);
    }
    st.synchronize();

    // Index 0 was updated all 100 steps: delta per step = 0.5*1 - 0.25*2 + {0.1, 0.2, 0.3} = {0.1, 0.2, 0.3}.
    std::vector<Real> first_pt(3U, Real(0));
    pos.copy_to_host(first_pt.data(), 3U, st);
    st.synchronize();
    TENUON_TEST_CHECK(std::abs(static_cast<double>(first_pt[0]) - 10.0) < 1e-3);
    TENUON_TEST_CHECK(std::abs(static_cast<double>(first_pt[1]) - 20.0) < 1e-3);
    TENUON_TEST_CHECK(std::abs(static_cast<double>(first_pt[2]) - 30.0) < 1e-3);
}

}  // namespace

int main() {
    test_vec_ops_on_backend<float>(tenuon::core::Backend::Cpu);
    test_vec_ops_on_backend<double>(tenuon::core::Backend::Cpu);

    if (tenuon::test::has_gpu()) {
        test_vec_ops_on_backend<float>(tenuon::test::gpu_backend());
        test_vec_ops_on_backend<double>(tenuon::test::gpu_backend());
        std::cout << "test_vec_ops: CPU + " << tenuon::test::gpu_label() << " passed\n";
    } else {
        std::cout << "test_vec_ops: CPU passed (GPU unavailable)\n";
    }
    return 0;
}
