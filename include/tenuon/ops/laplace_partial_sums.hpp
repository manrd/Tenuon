// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Partial sums of the Laplace evaluation kernels on ROCm.
//
// For large numbers of pairs, the sources are divided into parts. Each block evaluates one part
// for a group of targets. All threads of the block have the same source at the same time. So the
// data of the source are in scalar registers, and one load serves the wave. Many small blocks
// balance the work between the compute units.
//
// The last thread that is ready for a target adds the partial sums of all parts in a fixed order.
// So the result is repeatable, and no other kernel is necessary for the sum.

#include <cstddef>
#include <cstdint>

#include "tenuon/core/config.hpp"
#include "tenuon/core/stream.hpp"

namespace tenuon::ops::detail {

/// Number of threads, and of targets, of a block that evaluates one part of the sources.
inline constexpr int kPartBlock = 64;

/// Partial sums with N values for each target and each part of the sources.
template <typename Real, int N>
struct PartialSums {
    Real* values;
    std::int64_t n_t;
    int parts;

    /// Number of finished parts for each target. All counters must be zero at the start.
    [[nodiscard]] TENUON_HD int* finished() const noexcept {
        return reinterpret_cast<int*>(values + N * (parts * n_t));
    }

    [[nodiscard]] std::size_t bytes() const noexcept {
        return static_cast<std::size_t>(n_t) *
               (static_cast<std::size_t>(parts) * static_cast<std::size_t>(N) * sizeof(Real) + sizeof(int));
    }

    /// Store the sum v of one part for target t. The return value is true for the last part of the
    /// target. Then v is the sum of all parts.
    [[nodiscard]] __device__ __forceinline__ bool combine(
        std::int64_t part, std::int64_t t, Real (&v)[N]) const noexcept {
        if (parts == 1) {
            return true;
        }
        Real* const mine = values + N * (part * n_t + t);
        TENUON_UNROLL
        for (int c = 0; c < N; ++c) {
            mine[c] = v[c];
        }
        const int before = __hip_atomic_fetch_add(finished() + t, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (before + 1 != parts) {
            return false;
        }
        TENUON_UNROLL
        for (int c = 0; c < N; ++c) {
            v[c] = Real(0);
        }
        for (int k = 0; k < parts; ++k) {
            const Real* const p = values + N * (k * n_t + t);
            TENUON_UNROLL
            for (int c = 0; c < N; ++c) {
                v[c] += p[c];
            }
        }
        return true;
    }
};

/// Set n counters to zero.
template <typename T>
__global__ void __launch_bounds__(kPartBlock) laplace_clear_counters_kernel(T* counters, std::int64_t n) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * kPartBlock + threadIdx.x;
    if (i < n) {
        counters[i] = T(0);
    }
}

/// Number of sources in a part, a multiple of 4. There are about 120 waves of 32 threads for each
/// SIMD unit, so that all units finish at about the same time. A part has at least `min_size`
/// sources, and the part count never exceeds 65535 so it fits in grid.y.
[[nodiscard]] inline std::int64_t source_part_size(
    tenuon::core::Index n_t, std::int64_t n_sources, std::int64_t min_size = 128) {
    constexpr std::int64_t kMaxParts = 65535;
    const std::int64_t units = static_cast<std::int64_t>(tenuon::core::current_device_sm_count()) * 4;
    const std::int64_t waves = (kPartBlock / 32) * ((static_cast<std::int64_t>(n_t) + kPartBlock - 1) / kPartBlock);
    const std::int64_t size = n_sources * waves / (120 * units);
    const std::int64_t min_for_cap = (n_sources + kMaxParts - 1) / kMaxParts;
    std::int64_t part = (size < min_size) ? min_size : size;
    if (part < min_for_cap) {
        part = min_for_cap;
    }
    return (part + 3) / 4 * 4;
}

/// Number of blocks for n entries.
[[nodiscard]] inline unsigned int part_blocks(std::int64_t n) {
    return static_cast<unsigned int>((n + kPartBlock - 1) / kPartBlock);
}

}  // namespace tenuon::ops::detail
