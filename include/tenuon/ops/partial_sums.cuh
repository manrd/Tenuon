// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Partial sums of GPU kernels that split one side of a pair sum over many blocks.
//
// A small problem fills the device only when several blocks share the pairs of a target. Each
// block then writes a partial sum, and a second kernel adds them with one lane for each output
// value. The order of the additions is fixed, so the results are repeatable.

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "tenuon/core/config.hpp"
#include "tenuon/core/views.hpp"

#if TENUON_ROCM_DEVICE_COMPILATION

namespace tenuon::ops::detail {

/// Sum of n numbers with a fixed distance in memory, in ascending order. The loads of eight
/// numbers overlap.
template <typename Real>
__device__ TENUON_FORCEINLINE Real strided_sum(const Real* first, std::size_t distance, tenuon::core::Index n) noexcept {
    constexpr int kAhead = 8;
    Real total = Real(0);
    #pragma unroll 1
    for (tenuon::core::Index b = 0; b < n; b += kAhead) {
        Real v[kAhead];
        TENUON_UNROLL
        for (int k = 0; k < kAhead; ++k) {
            v[k] = first[static_cast<std::size_t>(b + k < n ? b + k : n - 1) * distance];
        }
        TENUON_UNROLL
        for (int k = 0; k < kAhead; ++k) {
            total += (b + k < n) ? v[k] : Real(0);
        }
    }
    return total;
}

/// out[e] = sum over t < n_parts of parts[t][e], for the n_values numbers of a part.
template <typename Real>
__global__ void add_parts_kernel(const Real* parts, std::size_t n_values, tenuon::core::Index n_parts, Real* out) {
    const std::size_t e = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e < n_values) {
        out[e] = strided_sum(parts + e, n_values, n_parts);
    }
}

/// Equal slices of the rows of a pair sum, and the expected time (see balanced_slices).
struct RowSlices {
    std::int64_t size;
    std::int64_t count;
    double time = 0.0;
};

/// Slices that end first when n_units compute units share the n_tiles * count equal blocks.
/// setup is the time of an empty block, finish the time of one more partial sum, and join the
/// time of the second kernel that more than one slice needs. The unit of the times is the time
/// of one row. The number of blocks stays below eight for each unit, so the memory for the
/// partial sums does not grow with the number of pairs.
[[nodiscard]] inline RowSlices balanced_slices(
    std::int64_t rows, std::int64_t n_tiles, std::int64_t n_units, double setup, double finish, double join = 0.0) noexcept {
    const std::int64_t most = std::clamp<std::int64_t>(8 * n_units / n_tiles, 1, std::min<std::int64_t>(rows, 65535));
    RowSlices best{rows, 1, 0.0};
    for (std::int64_t n = 1; n <= most; ++n) {
        const std::int64_t size = (rows + n - 1) / n;
        const std::int64_t count = (rows + size - 1) / size;
        const std::int64_t rounds = (n_tiles * count + n_units - 1) / n_units;
        const double time = static_cast<double>(rounds) * (static_cast<double>(size) + setup) +
                            static_cast<double>(count) * finish + (count > 1 ? join : 0.0);
        if (n == 1 || time < best.time) {
            best = {size, count, time};
        }
    }
    return best;
}

}  // namespace tenuon::ops::detail

#endif  // TENUON_ROCM_DEVICE_COMPILATION
