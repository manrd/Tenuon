// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Access to a large kernel argument structure without holding it in registers.
//
// A kernel with large view arguments reads all pointers and sizes at its start, and the
// AMDGPU compiler then keeps them in scalar registers for the whole kernel. With more
// than about 40 pointers, the scalar registers do not suffice and the kernel spills.
// The arguments stay in constant memory while the kernel runs, so a loop can read the
// fields again in each iteration. This helps when one iteration costs much more than a
// few scalar loads.

#include "tenuon/core/config.hpp"

namespace tenuon::core {

#if TENUON_GPU_DEVICE_COMPILATION
/// Return the argument structure of the running kernel. The kernel must have by_value as
/// its only parameter. HIP: the reference points to the kernel argument memory, where
/// the first explicit argument has offset zero. CUDA: the reference is by_value itself.
template <typename Args>
__device__ TENUON_FORCEINLINE const Args& kernel_argument_block(const Args& by_value) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)by_value;
    using ConstantArgs = const __attribute__((address_space(4))) Args;
    return *(const Args*)(ConstantArgs*)__builtin_amdgcn_kernarg_segment_ptr();
#else
    return by_value;
#endif
}
#endif

/// Return arg with a hint to read its fields from memory again. arg must be (a member of)
/// the result of kernel_argument_block in HIP device code. The host and CUDA return arg.
template <typename T>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE const T& reload_kernel_argument(const T& arg) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    // The empty assembler statement hides the origin of the pointer, so the compiler
    // cannot replace the loads by values that it read before this point.
    using ConstantT = const __attribute__((address_space(4))) T;
    ConstantT* ptr = (ConstantT*)&arg;
    __asm__ volatile("" : "+s"(ptr));
    return *(const T*)ptr;
#else
    return arg;
#endif
}

/// reload_kernel_argument for the AMD devices with 64 threads in each wave. Each mask needs two
/// scalar registers there, so fewer registers remain for the arguments. The other devices return arg.
template <typename T>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE const T& reload_on_wide_waves(const T& arg) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && !(defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
    return reload_kernel_argument(arg);
#else
    return arg;
#endif
}

}  // namespace tenuon::core
