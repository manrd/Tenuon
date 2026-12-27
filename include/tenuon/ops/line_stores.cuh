// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Order of the stores for large float32 matrices and tensors, for GPUs with waves of 32 lanes.
//
// The memory limits the time of a large output with little arithmetic. The GPU writes a line of 256
// bytes much faster when both halves of the line arrive directly one after the other. A store of 32
// lanes has 128 bytes for a matrix. So a unit of work of such an output has 64 columns: the entries
// of the first 32 columns stay in registers until the entries of the other 32 columns are ready. The
// columns of a unit start at a line, and all rows of a unit have the same position of the lines.
//
// Measured write rates on a Radeon RX 7700 XT, with the loops of the matrix kernel and rows of 8000,
// 4000 and 4001 numbers: 231, 230 and 156 GB/s with 32 columns, and 370, 327 and 316 GB/s with 64
// columns. The memory has a rate of 432 GB/s.

#include <cstdint>
#include <numeric>

#include "tenuon/ops/biot_savart_fixed_matrix.cuh"

#if TENUON_ROCM_DEVICE_COMPILATION

namespace tenuon::ops::compact {

/// Columns and float32 values of a unit of work.
inline constexpr Index kLineColumns = 64;

/// Number of entries between the last line that starts at an entry, at or before the entry p, and
/// the entry p. An entry has one or three float32 values.
template <int VALUES>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Index entries_after_line(const float* p) noexcept {
    static_assert(VALUES == 1 || VALUES == 3);
    const auto position = static_cast<U32>(reinterpret_cast<std::uintptr_t>(p) / sizeof(float));
    // 3 * 43 = 1 modulo 64.
    return static_cast<Index>((position * (VALUES == 1 ? 1U : 43U)) % 64U);
}

/// Order of the rows in the units of work. The rows of a unit have the distance `distance`. For each
/// of the first `distance` rows there are `groups` units.
struct RowOrder {
    std::int64_t distance;
    std::int64_t groups;

    /// First row of the unit `unit` with `most` rows. It can be after the last row of the output.
    [[nodiscard]] TENUON_HD static TENUON_FORCEINLINE Index first_row(
        Index unit, Index distance, Index groups, Index most) noexcept {
        return unit / groups + unit % groups * most * distance;
    }
};

/// Order for rows with `step` float32 values and units of `most` rows. The rows of a unit have the
/// same position of the lines. The units then have a few rows more than the output. With more than
/// 10 % of such rows, the rows of a unit are next to each other.
[[nodiscard]] inline RowOrder row_order(std::int64_t step, std::int64_t rows, std::int64_t most) {
    const std::int64_t distance = 64 / std::gcd<std::int64_t>(step, 64);
    const std::int64_t groups = ((rows + distance - 1) / distance + most - 1) / most;
    if (10 * distance * groups * most > 11 * rows) {
        return {1, (rows + most - 1) / most};
    }
    return {distance, groups};
}

/// True when the memory can limit the time of an output with this number of float32 values. A smaller
/// output stays in the last-level cache. The GPUs with waves of 32 lanes have about 512 KiB of this
/// cache for a SIMD unit, and the limit is one half of it.
[[nodiscard]] inline bool memory_is_limit(std::int64_t values) {
    return values * static_cast<std::int64_t>(sizeof(float)) >= 256 * 1024 * fixed::simd_count();
}

}  // namespace tenuon::ops::compact

#endif  // TENUON_ROCM_DEVICE_COMPILATION
