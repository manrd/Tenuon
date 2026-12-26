// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Adaptive CPU parallel dispatch and SIMD-aligned target tile selection helpers.
// Dispatches through tenuon::core::CpuPool (micro-spin then OS wait) to avoid
// OpenMP runtime spin contention with external BLAS libraries.

#include <algorithm>
#include <cstdint>

#include "tenuon/core/config.hpp"
#include "tenuon/core/cpu_pool.hpp"

namespace tenuon::ops::detail {

/// Return the active CPU worker team size (honors OMP_NUM_THREADS when set).
inline int query_omp_max_threads() noexcept {
    return tenuon::core::default_cpu_threads();
}

/// Return thread count used only for tile-size calculation.
inline int effective_tile_threads(int num_threads) noexcept {
    return (num_threads > 0) ? num_threads : query_omp_max_threads();
}

/// Decide whether a loop should run in parallel.
inline bool should_run_parallel(
    int num_threads,
    std::int64_t total_pairs,
    std::int64_t min_serial_pairs) noexcept {
    if (num_threads == 1) {
        return false;
    }
    if (tenuon::core::get_force_parallel() && effective_tile_threads(num_threads) > 1) {
        return true;
    }
    if (num_threads > 1) {
        return true;
    }
    return (query_omp_max_threads() > 1) && (total_pairs >= min_serial_pairs);
}

/// Execute tile indices [0, n_tiles) either serially or through tenuon::core::CpuPool.
template <typename Func>
inline void run_parallel_tiles(
    tenuon::core::Index n_tiles,
    bool run_par,
    int num_threads,
    Func&& fn,
    tenuon::core::CpuSchedule schedule = tenuon::core::CpuSchedule::Static) {
    if (!run_par || n_tiles <= 1) {
        for (tenuon::core::Index t = 0; t < n_tiles; ++t) {
            fn(t);
        }
        return;
    }
    tenuon::core::parallel_for(n_tiles, num_threads, std::forward<Func>(fn), schedule);
}

/// Choose a 4-lane SIMD-aligned target tile size balancing cache reuse and thread occupancy.
inline tenuon::core::Index choose_simd_target_tile(
    tenuon::core::Index nt,
    int eff_threads,
    int tiles_per_thread,
    tenuon::core::Index min_tile = 4,
    tenuon::core::Index max_tile = 32) noexcept {
    const std::int64_t n_blocks = static_cast<std::int64_t>(std::max(1, eff_threads)) *
                                  static_cast<std::int64_t>(std::max(1, tiles_per_thread));
    const tenuon::core::Index raw = static_cast<tenuon::core::Index>(
        (static_cast<std::int64_t>(nt) + n_blocks - 1) / n_blocks);
    const tenuon::core::Index aligned = ((raw + 3) / 4) * 4;
    return std::clamp(aligned, min_tile, max_tile);
}

}  // namespace tenuon::ops::detail
