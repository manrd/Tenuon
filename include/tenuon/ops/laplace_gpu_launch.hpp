// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Size of the target groups of the Laplace kernels on ROCm.

#include <cstdint>

#include "tenuon/core/config.hpp"
#include "tenuon/core/stream.hpp"

namespace tenuon::ops::detail {

/// Number of targets for each thread: 16 waves for every SIMD unit first, then larger
/// groups, so that the setup of a source element costs less.
[[nodiscard]] inline int panel_target_group(std::int64_t pairs, int max_group) {
    const std::int64_t threads =
        static_cast<std::int64_t>(tenuon::core::current_device_sm_count()) * 4 * 32 * 16;
    const std::int64_t g = pairs / threads;
    return static_cast<int>(g < 1 ? 1 : (g > max_group ? max_group : g));
}

/// Number of targets for each block of a kernel in which every block visits all source
/// elements. `waves` is the number of waves in a block. The blocks give four waves to every
/// SIMD unit.
[[nodiscard]] inline int panel_block_targets(tenuon::core::Index n_targets, int max_group, int waves = 4) {
    const tenuon::core::Index blocks = tenuon::core::current_device_sm_count() * (16 / waves);
    const tenuon::core::Index g = (n_targets + blocks - 1) / blocks;
    return static_cast<int>(g > max_group ? max_group : g);
}

/// Move a value that all threads share to a vector register. This has an effect only on the devices
/// with 64 threads in each wave. There each mask needs two scalar registers, and the scalar registers
/// are not sufficient for all shared values.
template <typename T>
__device__ __forceinline__ void use_vector_register([[maybe_unused]] T& x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && !(defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
    asm("" : "+v"(x));
#endif
}

template <typename... T>
__device__ __forceinline__ void use_vector_registers(T&... x) noexcept {
    (use_vector_register(x), ...);
}

}  // namespace tenuon::ops::detail
