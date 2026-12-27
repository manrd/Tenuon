// Author: Manuel Alejandro Rodriguez Diaz, PhD
// Regression test for the ODR violation of backend-dispatching header templates.
// test_dispatch_odr_host.cpp instantiates tenuon::interact::axpby<double> in a
// host-only translation unit and links first. This device translation unit calls
// the same template on the GPU backend. The GPU call must launch the kernel and must
// not reach the host-only branch that throws "CUDA is disabled".
//
// On ROCm, the same rule applies to the operators that have their own fixed-point kernels. Both
// units define the operator templates. The GPU call must launch the fixed-point kernels, so its
// result must be equal, bit by bit, to the result of a direct launch.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "gpu_test_backend.hpp"
#include "tenuon/core/config.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/interact/vec_ops.cuh"
#if TENUON_ROCM_ENABLED
#include "dispatch_odr_operators.hpp"

std::vector<double> tenuon_test_odr_host_operators();
#endif

double tenuon_test_odr_host_axpby();

#define TENUON_TEST_CHECK(cond)                                                 \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__      \
                      << ": " << #cond << "\n";                                 \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

#if TENUON_ROCM_DEVICE_COMPILATION
void test_operators_with_own_kernels(const tenuon::core::Stream& st, tenuon::core::Backend gpu) {
    namespace fixed = tenuon::ops::fixed;
    if (!tenuon::core::current_device_is_rdna()) {
        return;
    }
    const std::vector<double> host_in = odr_operand_values();
    tenuon::core::DeviceBuffer<double> in(host_in.size(), st, gpu);
    tenuon::core::DeviceBuffer<double> called(OdrResults::kValues, st, gpu);
    tenuon::core::DeviceBuffer<double> direct(OdrResults::kValues, st, gpu);
    in.copy_from_host(host_in.data(), host_in.size(), st);
    call_odr_operators(in.data(), called.data(), gpu, st);

    const OdrOperands operand(in.data());
    const OdrResults result(direct.data());
    const tenuon::core::ConstVec3AoS<double> targets{operand.targets.targets, kOdrTargets};
    fixed::velocity_sum_fixed_rocm<fixed::SegmentForm>(
        fixed::VelocityOutput{{}, targets, result.segment_sum}, operand.segments, st);
    fixed::velocity_sum_fixed_rocm<fixed::RayForm>(
        fixed::VelocityOutput{{}, targets, result.ray_sum}, operand.rays, st);
    fixed::velocity_matrix_fixed_rocm<fixed::SourceColumns<fixed::SegmentForm>>(
        fixed::MatrixOutput{{}, operand.targets, result.segment_matrix}, operand.segments, st);
    fixed::velocity_matrix_fixed_rocm<fixed::SourceColumns<fixed::RayForm>>(
        fixed::MatrixOutput{{}, operand.targets, result.ray_matrix}, operand.rays, st);

    std::vector<double> a(OdrResults::kValues);
    std::vector<double> b(OdrResults::kValues);
    called.copy_to_host(a.data(), a.size(), st);
    direct.copy_to_host(b.data(), b.size(), st);
    st.synchronize();
    const std::vector<double> cpu = tenuon_test_odr_host_operators();
    for (std::size_t i = 0; i < a.size(); ++i) {
        TENUON_TEST_CHECK(a[i] == b[i]);
        TENUON_TEST_CHECK(std::abs(a[i] - cpu[i]) < 1e-11);
    }
}
#endif

int main() {
    // Host translation unit result: 2 * (1 + 2 + 3) + (4 + 5 + 6) = 27.
    TENUON_TEST_CHECK(std::abs(tenuon_test_odr_host_axpby() - 27.0) < 1e-15);

    if (!tenuon::test::has_gpu()) {
        std::cout << "test_dispatch_odr: CPU passed (GPU unavailable)\n";
        return 0;
    }
    using namespace tenuon::core;
    const Backend gpu = tenuon::test::gpu_backend();
    Stream st(gpu);
    const std::vector<double> hx = {1.0, 2.0, 3.0, 4.0};
    const std::vector<double> hy = {0.5, 0.25, -1.0, 2.0};
    DeviceBuffer<double> dx(hx.size(), st, gpu);
    DeviceBuffer<double> dy(hy.size(), st, gpu);
    dx.copy_from_host(hx.data(), hx.size(), st);
    dy.copy_from_host(hy.data(), hy.size(), st);
    // Call the out-of-line instance through a volatile pointer, so that inlining
    // cannot hide which instance the linker kept.
    using AxpbyFn = void (*)(
        double, Span<const double>, double, Span<double>, Backend, const Stream&, int);
    AxpbyFn volatile fn = &tenuon::interact::axpby<double>;
    try {
        fn(3.0, dx.cview(), -2.0, dy.view(), gpu, st, 0);
    } catch (const std::exception& e) {
        std::cerr << "GPU axpby threw: " << e.what() << "\n";
        return 1;
    }
    std::vector<double> out(hy.size(), 0.0);
    dy.copy_to_host(out.data(), out.size(), st);
    st.synchronize();
    for (std::size_t i = 0; i < out.size(); ++i) {
        TENUON_TEST_CHECK(std::abs(out[i] - (3.0 * hx[i] - 2.0 * hy[i])) < 1e-14);
    }
#if TENUON_ROCM_DEVICE_COMPILATION
    test_operators_with_own_kernels(st, gpu);
#endif
    std::cout << "test_dispatch_odr: CPU + " << tenuon::test::gpu_label() << " passed\n";
    return 0;
}
