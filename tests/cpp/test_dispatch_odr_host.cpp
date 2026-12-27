// Author: Manuel Alejandro Rodriguez Diaz, PhD
// Host-only translation unit for test_dispatch_odr.
// This file is C++ (not CUDA or HIP), so TENUON_GPU_DEVICE_COMPILATION is 0 here,
// and the GPU branch of tenuon::interact::axpby throws. The test links this object
// before the device translation unit. If both units define the same symbol, the linker
// keeps this host instance for both translation units, and the GPU call throws.

#include <vector>

#include "tenuon/core/config.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/interact/vec_ops.cuh"
#if TENUON_ROCM_ENABLED
#include "dispatch_odr_operators.hpp"
#endif

using AxpbyFn = void (*)(
    double, tenuon::core::Span<const double>, double, tenuon::core::Span<double>,
    tenuon::core::Backend, const tenuon::core::Stream&, int);

double tenuon_test_odr_host_axpby() {
    std::vector<double> x = {1.0, 2.0, 3.0};
    std::vector<double> y = {4.0, 5.0, 6.0};
    tenuon::core::Stream cpu(tenuon::core::Backend::Cpu);
    // Call through a volatile pointer, so this object holds an out-of-line instance.
    AxpbyFn volatile fn = &tenuon::interact::axpby<double>;
    fn(
        2.0, tenuon::core::Span<const double>{x.data(), 3}, 1.0,
        tenuon::core::Span<double>{y.data(), 3}, tenuon::core::Backend::Cpu, cpu, 1);
    return y[0] + y[1] + y[2];
}

#if TENUON_ROCM_ENABLED
// Host instances of the operators that have their own kernels on ROCm, and their CPU results.
std::vector<double> tenuon_test_odr_host_operators() {
    const std::vector<double> in = odr_operand_values();
    std::vector<double> out(OdrResults::kValues);
    const tenuon::core::Stream cpu(tenuon::core::Backend::Cpu);
    call_odr_operators(in.data(), out.data(), tenuon::core::Backend::Cpu, cpu);
    return out;
}
#endif
