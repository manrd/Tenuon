// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Transposed copy and addition of large float32 matrices for AMD RDNA GPUs.
//
// A block of four waves moves one tile of 64 x 64 entries through shared memory. The waves read
// the tile along the lines of the source and write it along the lines of the result. Each line of
// a tile has 256 bytes. The GPU memory is faster with accesses of 256 bytes that start at a
// multiple of 256 bytes than with the lines of 128 bytes of a tile of 32 x 32 entries. The gain is
// a factor of 1.2 to 1.3 on an RX 7700 XT. A float64 matrix has lines of 256 bytes already with
// 32 x 32 entries, so it does not need this kernel.
//
// The rows of the shared array have one more entry than the tile. The 32 lanes that use a column
// then use different memory banks.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "tenuon/core/gpu_compat.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/ops/fixed_lanes.cuh"

#if TENUON_ROCM_DEVICE_COMPILATION

namespace tenuon::ops::detail {

/// Second operand of a tile kernel: none (copy), or an addend with the other layout than the
/// result, or an addend with the layout of the result. The last one does not go through shared
/// memory. The waves read it when they write the result.
enum class TileAddend { None, Across, Along };

/// Arguments of a tile kernel. A line of a matrix is a row of a row-major matrix or a column of a
/// column-major matrix. The matrix `across` has the other layout than the result.
template <typename Real>
struct LayoutTileArgs {
    const Real* across;
    const Real* addend;
    Real* out;
    tenuon::core::Index ld_across;
    tenuon::core::Index ld_addend;
    tenuon::core::Index ld_out;
    tenuon::core::Index lines;   // lines of the result
    tenuon::core::Index length;  // entries of a line of the result
};

/// Call f(l) for the first `count` lines of a wave. The compiler can start the memory accesses of
/// eight lines together.
template <typename Function>
__device__ TENUON_FORCEINLINE void for_wave_lines(int count, const Function& f) noexcept {
    #pragma unroll 8
    for (int l = 0; l < count; ++l) {
        f(l);
    }
}

template <typename Real, TileAddend ADDEND>
__global__ void __launch_bounds__(128) matrix_tile_kernel(LayoutTileArgs<Real> args) {
    using tenuon::core::Index;
    constexpr int kEdge = 64;
    constexpr int kRun = 32;
    constexpr int kWaveLines = kEdge * kRun / 128;
    __shared__ Real tile[kEdge][kEdge + 1];
    const int lane = static_cast<int>(threadIdx.x % kRun);
    const int first = fixed::first_lane(static_cast<int>(threadIdx.x / kRun)) * kWaveLines;
    const auto line_of = [](auto* p, Index line, Index ld, Index begin) {
        return p + static_cast<std::size_t>(line) * static_cast<std::size_t>(ld) + begin;
    };
    const auto lines_before = [](Index end, Index begin) {
        return end - begin < kWaveLines ? static_cast<int>(end - begin) : kWaveLines;
    };
    // Each lane moves two entries of a line. A lane after the end of the matrix repeats the last
    // entry, so it reads and writes the same values as the lane of this entry.
    const auto entry = [lane](Index count, int run) {
        const int e = run * kRun + lane;
        return e < count ? e : static_cast<int>(count - 1);
    };

    const std::int64_t n_tiles_x = (static_cast<std::int64_t>(args.lines) + kEdge - 1) / kEdge;
    const std::int64_t n_tiles_y = (static_cast<std::int64_t>(args.length) + kEdge - 1) / kEdge;
    for (std::int64_t ty = static_cast<std::int64_t>(blockIdx.y);
         ty < n_tiles_y;
         ty += static_cast<std::int64_t>(gridDim.y)) {
        const Index v0 = static_cast<Index>(ty * kEdge);  // first entry of these lines
        for (std::int64_t tx = static_cast<std::int64_t>(blockIdx.x);
             tx < n_tiles_x;
             tx += static_cast<std::int64_t>(gridDim.x)) {
            const Index u0 = static_cast<Index>(tx * kEdge);  // first line of the result
            const int u[2] = {entry(args.lines - u0, 0), entry(args.lines - u0, 1)};
            for_wave_lines(lines_before(args.length, v0 + first), [&](int l) {
                const Real* line = line_of(args.across, v0 + first + l, args.ld_across, u0);
                Real x0 = line[u[0]];
                Real x1 = line[u[1]];
                if constexpr (ADDEND == TileAddend::Across) {
                    const Real* addend = line_of(args.addend, v0 + first + l, args.ld_addend, u0);
                    x0 += addend[u[0]];
                    x1 += addend[u[1]];
                }
                tile[first + l][u[0]] = x0;
                tile[first + l][u[1]] = x1;
            });
            __syncthreads();
            const int v[2] = {entry(args.length - v0, 0), entry(args.length - v0, 1)};
            for_wave_lines(lines_before(args.lines, u0 + first), [&](int l) {
                Real x0 = tile[v[0]][first + l];
                Real x1 = tile[v[1]][first + l];
                if constexpr (ADDEND == TileAddend::Along) {
                    const Real* addend = line_of(args.addend, u0 + first + l, args.ld_addend, v0);
                    x0 += addend[v[0]];
                    x1 += addend[v[1]];
                }
                Real* line = line_of(args.out, u0 + first + l, args.ld_out, v0);
                line[v[0]] = x0;
                line[v[1]] = x1;
            });
            __syncthreads();
        }
    }
}

/// Launch out = a, or out = a + b if `b` has a pointer, when the large tiles are faster than tiles
/// of 32 x 32 entries. Return false if they are not, and launch nothing. `a` or `b` must have the
/// other layout than `out`.
///
/// The limits are from measurements on an RX 7700 XT. Below 2^19 entries the launch takes most of
/// the time, and a smaller kernel is as fast. When all matrices together are larger than the cache
/// of 48 MiB, their lines must start at a multiple of 256 bytes. If they do not, each line of a
/// tile is in two memory channels, and tiles of 32 x 32 entries are up to 13 % faster.
template <typename Real>
bool launch_large_tiles(
    const tenuon::core::MatrixView<const Real>& a, const tenuon::core::MatrixView<const Real>& b,
    const tenuon::core::MatrixView<Real>& out, const tenuon::core::Stream& stream) {
    if constexpr (std::is_same_v<Real, float>) {
        constexpr std::size_t kSmallest = std::size_t{1} << 19;
        constexpr std::size_t kCached = (std::size_t{48} << 20) / sizeof(Real);
        const std::size_t entries = static_cast<std::size_t>(out.rows) * static_cast<std::size_t>(out.cols);
        const bool add = b.ptr != nullptr;
        const bool aligned = a.ld % 64 == 0 && out.ld % 64 == 0 && (!add || b.ld % 64 == 0);
        const bool cached = entries * (add ? 3 : 2) <= kCached;
        if (entries < kSmallest || !(cached || aligned) || !tenuon::core::current_device_is_rdna()) {
            return false;
        }
        const bool swap = a.layout == out.layout;
        const auto& across = swap ? b : a;
        const auto& addend = swap ? a : b;
        const bool by_rows = out.layout == tenuon::core::Layout::RowMajor;
        const LayoutTileArgs<Real> args{across.ptr, addend.ptr, out.ptr, across.ld, addend.ld, out.ld,
                                        by_rows ? out.rows : out.cols, by_rows ? out.cols : out.rows};
        constexpr std::int64_t kMaxGridX = 2147483647LL;
        constexpr std::int64_t kMaxGridY = 65535LL;
        const std::int64_t n_tiles_x = (static_cast<std::int64_t>(args.lines) + 63) / 64;
        const std::int64_t n_tiles_y = (static_cast<std::int64_t>(args.length) + 63) / 64;
        const dim3 grid(
            static_cast<unsigned int>((n_tiles_x < kMaxGridX) ? n_tiles_x : kMaxGridX),
            static_cast<unsigned int>((n_tiles_y < kMaxGridY) ? n_tiles_y : kMaxGridY),
            1);
        const auto queue = stream.native_handle();
        if (!add) {
            matrix_tile_kernel<Real, TileAddend::None><<<grid, 128, 0, queue>>>(args);
        } else if (addend.layout == out.layout) {
            matrix_tile_kernel<Real, TileAddend::Along><<<grid, 128, 0, queue>>>(args);
        } else {
            matrix_tile_kernel<Real, TileAddend::Across><<<grid, 128, 0, queue>>>(args);
        }
        TENUON_GPU_CHECK(cudaGetLastError());
        return true;
    } else {
        return false;
    }
}

}  // namespace tenuon::ops::detail

#endif  // TENUON_ROCM_DEVICE_COMPILATION
