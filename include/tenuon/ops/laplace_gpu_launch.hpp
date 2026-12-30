// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Size of the target groups of the Laplace kernels on ROCm.

#include <cstdint>

#include "tenuon/core/config.hpp"
#include "tenuon/core/stream.hpp"

namespace tenuon::ops::detail {

#if TENUON_GPU_DEVICE_COMPILATION
using tenuon::core::use_vector_register;
using tenuon::core::use_vector_registers;
#endif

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

/// Cap a y-dimension launch count to the CUDA/ROCm grid.y hardware limit (65535).
[[nodiscard]] inline unsigned int cap_grid_y(std::int64_t blocks) noexcept {
    constexpr std::int64_t kMaxGridY = 65535;
    return static_cast<unsigned int>((blocks < kMaxGridY) ? blocks : kMaxGridY);
}

}  // namespace tenuon::ops::detail
