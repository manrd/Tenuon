// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Domain-neutral cache-tiled matrix layout copy and addition operators.
// Supports all RowMajor/ColMajor combinations for float and double on CPU and CUDA.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "tenuon/core/config.hpp"
#include "tenuon/core/cpu_pool.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/ops/matrix_layout_rocm.cuh"

namespace tenuon::ops {

namespace detail {

template <typename Real>
inline void validate_matrix_layout_shape(
    const tenuon::core::MatrixView<Real>& dst,
    const char* dst_name,
    tenuon::core::Index rows,
    tenuon::core::Index cols) {
    if (rows < 0 || cols < 0) {
        throw std::invalid_argument("Matrix dimensions must be non-negative.");
    }
    if (dst.rows != rows || dst.cols != cols) {
        throw std::invalid_argument(std::string(dst_name) + " shape does not match input shape.");
    }
    if (rows > 0 && cols > 0) {
        if (dst.ptr == nullptr) {
            throw std::invalid_argument(std::string(dst_name) + " pointer must not be null.");
        }
        const tenuon::core::Index min_ld =
            (dst.layout == tenuon::core::Layout::RowMajor) ? cols : rows;
        if (dst.ld < min_ld) {
            throw std::invalid_argument(
                std::string(dst_name) + " leading dimension is smaller than matrix extent.");
        }
    }
}

template <typename Real>
inline void validate_const_matrix_layout_shape(
    const tenuon::core::MatrixView<const Real>& src,
    const char* src_name,
    tenuon::core::Index rows,
    tenuon::core::Index cols) {
    if (src.rows != rows || src.cols != cols) {
        throw std::invalid_argument(std::string(src_name) + " shape mismatch.");
    }
    if (rows > 0 && cols > 0) {
        if (src.ptr == nullptr) {
            throw std::invalid_argument(std::string(src_name) + " pointer must not be null.");
        }
        const tenuon::core::Index min_ld =
            (src.layout == tenuon::core::Layout::RowMajor) ? cols : rows;
        if (src.ld < min_ld) {
            throw std::invalid_argument(
                std::string(src_name) + " leading dimension is smaller than matrix extent.");
        }
    }
}

template <typename Real>
[[nodiscard]] inline bool is_compact_matrix(
    const tenuon::core::MatrixView<Real>& v) noexcept {
    const tenuon::core::Index inner =
        (v.layout == tenuon::core::Layout::RowMajor) ? v.cols : v.rows;
    return v.ld == inner;
}

template <typename A, typename B>
[[nodiscard]] inline bool is_identical_matrix_view(
    const tenuon::core::MatrixView<A>& a,
    const tenuon::core::MatrixView<B>& b) noexcept {
    return (static_cast<const void*>(a.ptr) == static_cast<const void*>(b.ptr)) &&
           (a.layout == b.layout) &&
           (a.ld == b.ld);
}

template <typename Real>
[[nodiscard]] inline bool matrix_byte_range(
    const tenuon::core::MatrixView<Real>& v,
    std::uintptr_t& begin,
    std::uintptr_t& end) {
    if (v.rows <= 0 || v.cols <= 0 || v.ptr == nullptr) {
        begin = 0;
        end = 0;
        return false;
    }
    const std::size_t outer = static_cast<std::size_t>(
        (v.layout == tenuon::core::Layout::RowMajor) ? v.rows : v.cols);
    const std::size_t inner = static_cast<std::size_t>(
        (v.layout == tenuon::core::Layout::RowMajor) ? v.cols : v.rows);
    const std::size_t ld = static_cast<std::size_t>(v.ld);
    if (ld != 0U && (outer - 1U) > (std::numeric_limits<std::size_t>::max() - inner) / ld) {
        throw std::overflow_error("Matrix byte span overflows size_t.");
    }
    const std::size_t span_elems = (outer - 1U) * ld + inner;
    const std::size_t span_bytes = tenuon::core::checked_byte_size(span_elems, sizeof(Real));
    begin = reinterpret_cast<std::uintptr_t>(v.ptr);
    if (span_bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
        throw std::overflow_error("Matrix address range overflows uintptr_t.");
    }
    end = begin + span_bytes;
    return true;
}

template <typename A, typename B>
[[nodiscard]] inline bool matrix_views_overlap(
    const tenuon::core::MatrixView<A>& a,
    const tenuon::core::MatrixView<B>& b) {
    std::uintptr_t a0 = 0;
    std::uintptr_t a1 = 0;
    std::uintptr_t b0 = 0;
    std::uintptr_t b1 = 0;
    if (!matrix_byte_range(a, a0, a1) || !matrix_byte_range(b, b0, b1)) {
        return false;
    }
    return (a0 < b1) && (b0 < a1);
}

template <typename Real>
inline void validate_matrix_copy_overlap(
    const tenuon::core::MatrixView<const Real>& src,
    const tenuon::core::MatrixView<Real>& dst) {
    if (!is_identical_matrix_view(src, dst) && matrix_views_overlap(src, dst)) {
        throw std::invalid_argument(
            "matrix_copy_layout does not support overlapping buffers with differing layout, "
            "leading dimension, or pointer offset.");
    }
}

template <typename Real>
inline void validate_matrix_add_overlap(
    const tenuon::core::MatrixView<const Real>& a,
    const tenuon::core::MatrixView<const Real>& b,
    const tenuon::core::MatrixView<Real>& dst) {
    if (!is_identical_matrix_view(a, dst) && matrix_views_overlap(a, dst)) {
        throw std::invalid_argument(
            "matrix_add_layout does not support overlapping 'a' and 'out' with differing layout, "
            "leading dimension, or pointer offset.");
    }
    if (!is_identical_matrix_view(b, dst) && matrix_views_overlap(b, dst)) {
        throw std::invalid_argument(
            "matrix_add_layout does not support overlapping 'b' and 'out' with differing layout, "
            "leading dimension, or pointer offset.");
    }
}

}  // namespace detail

/// Copy matrix `src` into `dst` preserving bit patterns across RowMajor/ColMajor layouts.
template <typename Real>
void matrix_copy_layout_cpu(
    tenuon::core::MatrixView<const Real> src,
    tenuon::core::MatrixView<Real> dst,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index rows = src.rows;
    const tenuon::core::Index cols = src.cols;
    detail::validate_matrix_layout_shape(dst, "out", rows, cols);
    if (rows <= 0 || cols <= 0) {
        return;
    }
    detail::validate_const_matrix_layout_shape(src, "src", rows, cols);
    if (detail::is_identical_matrix_view(src, dst)) {
        return;
    }
    detail::validate_matrix_copy_overlap(src, dst);

    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (src.layout == dst.layout) {
        constexpr std::size_t kChunkElems = 65536U;
        if (detail::is_compact_matrix(src) && detail::is_compact_matrix(dst)) {
            const tenuon::core::Index n_chunks =
                static_cast<tenuon::core::Index>((total + kChunkElems - 1U) / kChunkElems);
            if (num_threads == 1 || total < kChunkElems) {
                std::memcpy(dst.ptr, src.ptr, total * sizeof(Real));
                return;
            }
            tenuon::core::parallel_for(n_chunks, num_threads, [&](tenuon::core::Index chunk_idx) {
                const std::size_t begin = static_cast<std::size_t>(chunk_idx) * kChunkElems;
                const std::size_t count =
                    (begin + kChunkElems <= total) ? kChunkElems : (total - begin);
                std::memcpy(dst.ptr + begin, src.ptr + begin, count * sizeof(Real));
            });
            return;
        }
        const tenuon::core::Index outer =
            (src.layout == tenuon::core::Layout::RowMajor) ? rows : cols;
        const tenuon::core::Index inner =
            (src.layout == tenuon::core::Layout::RowMajor) ? cols : rows;
        const std::size_t inner_bytes = static_cast<std::size_t>(inner) * sizeof(Real);
        const std::size_t sld = static_cast<std::size_t>(src.ld);
        const std::size_t dld = static_cast<std::size_t>(dst.ld);
        if (num_threads == 1 || total < kChunkElems || outer <= 1) {
            for (tenuon::core::Index o = 0; o < outer; ++o) {
                std::memcpy(
                    dst.ptr + static_cast<std::size_t>(o) * dld,
                    src.ptr + static_cast<std::size_t>(o) * sld,
                    inner_bytes);
            }
            return;
        }
        tenuon::core::parallel_for(outer, num_threads, [&](tenuon::core::Index o) {
            std::memcpy(
                dst.ptr + static_cast<std::size_t>(o) * dld,
                src.ptr + static_cast<std::size_t>(o) * sld,
                inner_bytes);
        });
        return;
    }

    constexpr std::int64_t kTile = 32;
    const std::int64_t n_row_tiles = (static_cast<std::int64_t>(rows) + kTile - 1) / kTile;
    const std::int64_t n_col_tiles = (static_cast<std::int64_t>(cols) + kTile - 1) / kTile;
    const std::int64_t n_tiles = n_row_tiles * n_col_tiles;
    const bool run_par = (num_threads != 1) && (total >= 16384U) && (n_tiles > 1);

    auto run_tile = [&](std::int64_t tile_id) {
        const std::int64_t rt = tile_id / n_col_tiles;
        const std::int64_t ct = tile_id % n_col_tiles;
        const tenuon::core::Index r0 = static_cast<tenuon::core::Index>(rt * kTile);
        const tenuon::core::Index c0 = static_cast<tenuon::core::Index>(ct * kTile);
        const tenuon::core::Index r1 = (r0 + kTile < rows) ? static_cast<tenuon::core::Index>(r0 + kTile) : rows;
        const tenuon::core::Index c1 = (c0 + kTile < cols) ? static_cast<tenuon::core::Index>(c0 + kTile) : cols;
        if (dst.layout == tenuon::core::Layout::ColMajor) {
            for (tenuon::core::Index r = r0; r < r1; ++r) {
                for (tenuon::core::Index c = c0; c < c1; ++c) {
                    dst.ptr[dst.offset(r, c)] = src.ptr[src.offset(r, c)];
                }
            }
        } else {
            for (tenuon::core::Index c = c0; c < c1; ++c) {
                for (tenuon::core::Index r = r0; r < r1; ++r) {
                    dst.ptr[dst.offset(r, c)] = src.ptr[src.offset(r, c)];
                }
            }
        }
    };

    if (!run_par) {
        for (std::int64_t t = 0; t < n_tiles; ++t) {
            run_tile(t);
        }
    } else {
        const int base_nt = (num_threads > 0) ? num_threads : tenuon::core::default_cpu_threads();
        const std::int64_t n_chunks64 =
            (n_tiles < static_cast<std::int64_t>(base_nt) * 4)
                ? n_tiles
                : (static_cast<std::int64_t>(base_nt) * 4);
        const std::int64_t chunk_tiles = (n_tiles + n_chunks64 - 1) / n_chunks64;
        tenuon::core::parallel_for(
            static_cast<tenuon::core::Index>(n_chunks64),
            base_nt,
            [&](tenuon::core::Index chunk_idx) {
                const std::int64_t begin = static_cast<std::int64_t>(chunk_idx) * chunk_tiles;
                const std::int64_t end = (begin + chunk_tiles < n_tiles) ? (begin + chunk_tiles) : n_tiles;
                for (std::int64_t t = begin; t < end; ++t) {
                    run_tile(t);
                }
            });
    }
}

/// Add matrices `a + b` into `dst` with one IEEE-754 addition per element across layouts.
template <typename Real>
void matrix_add_layout_cpu(
    tenuon::core::MatrixView<const Real> a,
    tenuon::core::MatrixView<const Real> b,
    tenuon::core::MatrixView<Real> dst,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index rows = a.rows;
    const tenuon::core::Index cols = a.cols;
    detail::validate_matrix_layout_shape(dst, "out", rows, cols);
    detail::validate_const_matrix_layout_shape(b, "b", rows, cols);
    if (rows <= 0 || cols <= 0) {
        return;
    }
    detail::validate_const_matrix_layout_shape(a, "a", rows, cols);
    detail::validate_matrix_add_overlap(a, b, dst);

    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (a.layout == dst.layout && b.layout == dst.layout) {
        constexpr std::size_t kChunkElems = 32768U;
        const Real* a_ptr = a.ptr;
        const Real* b_ptr = b.ptr;
        Real* d_ptr = dst.ptr;
        if (detail::is_compact_matrix(a) &&
            detail::is_compact_matrix(b) &&
            detail::is_compact_matrix(dst)) {
            const tenuon::core::Index n_chunks =
                static_cast<tenuon::core::Index>((total + kChunkElems - 1U) / kChunkElems);
            if (num_threads == 1 || total < kChunkElems) {
                for (std::size_t idx = 0; idx < total; ++idx) {
                    d_ptr[idx] = a_ptr[idx] + b_ptr[idx];
                }
                return;
            }
            tenuon::core::parallel_for(n_chunks, num_threads, [&](tenuon::core::Index chunk_idx) {
                const std::size_t begin = static_cast<std::size_t>(chunk_idx) * kChunkElems;
                const std::size_t end =
                    (begin + kChunkElems <= total) ? (begin + kChunkElems) : total;
                for (std::size_t idx = begin; idx < end; ++idx) {
                    d_ptr[idx] = a_ptr[idx] + b_ptr[idx];
                }
            });
            return;
        }
        const tenuon::core::Index outer =
            (dst.layout == tenuon::core::Layout::RowMajor) ? rows : cols;
        const tenuon::core::Index inner =
            (dst.layout == tenuon::core::Layout::RowMajor) ? cols : rows;
        const std::size_t ald = static_cast<std::size_t>(a.ld);
        const std::size_t bld = static_cast<std::size_t>(b.ld);
        const std::size_t dld = static_cast<std::size_t>(dst.ld);
        auto run_line = [&](tenuon::core::Index o) {
            const Real* arow = a_ptr + static_cast<std::size_t>(o) * ald;
            const Real* brow = b_ptr + static_cast<std::size_t>(o) * bld;
            Real* drow = d_ptr + static_cast<std::size_t>(o) * dld;
            for (tenuon::core::Index i = 0; i < inner; ++i) {
                drow[i] = arow[i] + brow[i];
            }
        };
        if (num_threads == 1 || total < kChunkElems || outer <= 1) {
            for (tenuon::core::Index o = 0; o < outer; ++o) {
                run_line(o);
            }
            return;
        }
        tenuon::core::parallel_for(outer, num_threads, run_line);
        return;
    }

    constexpr std::int64_t kTile = 32;
    const std::int64_t n_row_tiles = (static_cast<std::int64_t>(rows) + kTile - 1) / kTile;
    const std::int64_t n_col_tiles = (static_cast<std::int64_t>(cols) + kTile - 1) / kTile;
    const std::int64_t n_tiles = n_row_tiles * n_col_tiles;
    const bool run_par = (num_threads != 1) && (total >= 16384U) && (n_tiles > 1);

    auto run_tile = [&](std::int64_t tile_id) {
        const std::int64_t rt = tile_id / n_col_tiles;
        const std::int64_t ct = tile_id % n_col_tiles;
        const tenuon::core::Index r0 = static_cast<tenuon::core::Index>(rt * kTile);
        const tenuon::core::Index c0 = static_cast<tenuon::core::Index>(ct * kTile);
        const tenuon::core::Index r1 = (r0 + kTile < rows) ? static_cast<tenuon::core::Index>(r0 + kTile) : rows;
        const tenuon::core::Index c1 = (c0 + kTile < cols) ? static_cast<tenuon::core::Index>(c0 + kTile) : cols;
        if (dst.layout == tenuon::core::Layout::ColMajor) {
            for (tenuon::core::Index c = c0; c < c1; ++c) {
                for (tenuon::core::Index r = r0; r < r1; ++r) {
                    dst.ptr[dst.offset(r, c)] = a.ptr[a.offset(r, c)] + b.ptr[b.offset(r, c)];
                }
            }
        } else {
            for (tenuon::core::Index r = r0; r < r1; ++r) {
                for (tenuon::core::Index c = c0; c < c1; ++c) {
                    dst.ptr[dst.offset(r, c)] = a.ptr[a.offset(r, c)] + b.ptr[b.offset(r, c)];
                }
            }
        }
    };

    if (!run_par) {
        for (std::int64_t t = 0; t < n_tiles; ++t) {
            run_tile(t);
        }
    } else {
        const int base_nt = (num_threads > 0) ? num_threads : tenuon::core::default_cpu_threads();
        const std::int64_t n_chunks64 =
            (n_tiles < static_cast<std::int64_t>(base_nt) * 4)
                ? n_tiles
                : (static_cast<std::int64_t>(base_nt) * 4);
        const std::int64_t chunk_tiles = (n_tiles + n_chunks64 - 1) / n_chunks64;
        tenuon::core::parallel_for(
            static_cast<tenuon::core::Index>(n_chunks64),
            base_nt,
            [&](tenuon::core::Index chunk_idx) {
                const std::int64_t begin = static_cast<std::int64_t>(chunk_idx) * chunk_tiles;
                const std::int64_t end = (begin + chunk_tiles < n_tiles) ? (begin + chunk_tiles) : n_tiles;
                for (std::int64_t t = begin; t < end; ++t) {
                    run_tile(t);
                }
            });
    }
}

#if TENUON_GPU_DEVICE_COMPILATION
namespace detail {

template <typename Real>
__global__ void matrix_copy_same_layout_kernel(
    const Real* TENUON_RESTRICT src,
    Real* TENUON_RESTRICT dst,
    std::size_t total) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        dst[idx] = src[idx];
    }
}

template <typename Real>
__global__ void matrix_copy_same_layout_strided_kernel(
    const Real* src,
    tenuon::core::Index src_ld,
    Real* dst,
    tenuon::core::Index dst_ld,
    tenuon::core::Index outer,
    tenuon::core::Index inner) {
    const std::int64_t sld = src_ld;
    const std::int64_t dld = dst_ld;
    const std::int64_t inner64 = inner;
    const std::int64_t x_stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t o = static_cast<std::int64_t>(blockIdx.y);
         o < static_cast<std::int64_t>(outer);
         o += static_cast<std::int64_t>(gridDim.y)) {
        const Real* srow = src + o * sld;
        Real* drow = dst + o * dld;
        for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < inner64;
             i += x_stride) {
            drow[i] = srow[i];
        }
    }
}

template <typename Real>
__global__ void matrix_add_same_layout_kernel(
    const Real* a,
    const Real* b,
    Real* dst,
    std::size_t total) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        dst[idx] = a[idx] + b[idx];
    }
}

template <typename Real>
__global__ void matrix_add_same_layout_strided_kernel(
    const Real* a,
    tenuon::core::Index a_ld,
    const Real* b,
    tenuon::core::Index b_ld,
    Real* dst,
    tenuon::core::Index dst_ld,
    tenuon::core::Index outer,
    tenuon::core::Index inner) {
    const std::int64_t ald = a_ld;
    const std::int64_t bld = b_ld;
    const std::int64_t dld = dst_ld;
    const std::int64_t inner64 = inner;
    const std::int64_t x_stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t o = static_cast<std::int64_t>(blockIdx.y);
         o < static_cast<std::int64_t>(outer);
         o += static_cast<std::int64_t>(gridDim.y)) {
        const Real* arow = a + o * ald;
        const Real* brow = b + o * bld;
        Real* drow = dst + o * dld;
        for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < inner64;
             i += x_stride) {
            drow[i] = arow[i] + brow[i];
        }
    }
}

template <typename Real, int TILE = 32>
__global__ void __launch_bounds__(TILE * TILE) matrix_copy_tiled_transpose_kernel(
    tenuon::core::MatrixView<const Real> src,
    tenuon::core::MatrixView<Real> dst) {
    __shared__ Real tile[TILE][TILE + 1];
    const std::int64_t n_tiles_x = (static_cast<std::int64_t>(src.cols) + TILE - 1) / TILE;
    const std::int64_t n_tiles_y = (static_cast<std::int64_t>(src.rows) + TILE - 1) / TILE;
    for (std::int64_t ty = static_cast<std::int64_t>(blockIdx.y);
         ty < n_tiles_y;
         ty += static_cast<std::int64_t>(gridDim.y)) {
        const tenuon::core::Index r0 = static_cast<tenuon::core::Index>(ty * TILE);
        for (std::int64_t tx = static_cast<std::int64_t>(blockIdx.x);
             tx < n_tiles_x;
             tx += static_cast<std::int64_t>(gridDim.x)) {
            const tenuon::core::Index c0 = static_cast<tenuon::core::Index>(tx * TILE);

            const tenuon::core::Index r_in = r0 + static_cast<tenuon::core::Index>(threadIdx.y);
            const tenuon::core::Index c_in = c0 + static_cast<tenuon::core::Index>(threadIdx.x);
            if (r_in < src.rows && c_in < src.cols) {
                tile[threadIdx.y][threadIdx.x] = src.ptr[src.offset(r_in, c_in)];
            }
            __syncthreads();

            const tenuon::core::Index r_out = r0 + static_cast<tenuon::core::Index>(threadIdx.x);
            const tenuon::core::Index c_out = c0 + static_cast<tenuon::core::Index>(threadIdx.y);
            if (r_out < dst.rows && c_out < dst.cols) {
                dst.ptr[dst.offset(r_out, c_out)] = tile[threadIdx.x][threadIdx.y];
            }
            __syncthreads();
        }
    }
}

template <typename Real, int TILE = 32>
__global__ void __launch_bounds__(TILE * TILE) matrix_add_tiled_kernel(
    tenuon::core::MatrixView<const Real> a,
    tenuon::core::MatrixView<const Real> b,
    tenuon::core::MatrixView<Real> dst) {
    __shared__ Real tile[TILE][TILE + 1];
    const std::int64_t n_tiles_x = (static_cast<std::int64_t>(a.cols) + TILE - 1) / TILE;
    const std::int64_t n_tiles_y = (static_cast<std::int64_t>(a.rows) + TILE - 1) / TILE;
    for (std::int64_t ty = static_cast<std::int64_t>(blockIdx.y);
         ty < n_tiles_y;
         ty += static_cast<std::int64_t>(gridDim.y)) {
        const tenuon::core::Index r0 = static_cast<tenuon::core::Index>(ty * TILE);
        for (std::int64_t tx = static_cast<std::int64_t>(blockIdx.x);
             tx < n_tiles_x;
             tx += static_cast<std::int64_t>(gridDim.x)) {
            const tenuon::core::Index c0 = static_cast<tenuon::core::Index>(tx * TILE);

            const tenuon::core::Index r_in = r0 + static_cast<tenuon::core::Index>(threadIdx.y);
            const tenuon::core::Index c_in = c0 + static_cast<tenuon::core::Index>(threadIdx.x);
            if (r_in < a.rows && c_in < a.cols) {
                tile[threadIdx.y][threadIdx.x] =
                    a.ptr[a.offset(r_in, c_in)] + b.ptr[b.offset(r_in, c_in)];
            }
            __syncthreads();

            const tenuon::core::Index r_out = r0 + static_cast<tenuon::core::Index>(threadIdx.x);
            const tenuon::core::Index c_out = c0 + static_cast<tenuon::core::Index>(threadIdx.y);
            if (r_out < dst.rows && c_out < dst.cols) {
                dst.ptr[dst.offset(r_out, c_out)] = tile[threadIdx.x][threadIdx.y];
            }
            __syncthreads();
        }
    }
}

}  // namespace detail

/// Copy matrix `src` into `dst` on CUDA using bank-conflict-free shared-memory tiles.
template <typename Real>
void matrix_copy_layout_cuda(
    tenuon::core::MatrixView<const Real> src,
    tenuon::core::MatrixView<Real> dst,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "matrix_copy_layout_cuda");
    detail::validate_matrix_layout_shape(dst, "out", src.rows, src.cols);
    if (src.rows <= 0 || src.cols <= 0) {
        return;
    }
    detail::validate_const_matrix_layout_shape(src, "src", src.rows, src.cols);
    if (detail::is_identical_matrix_view(src, dst)) {
        return;
    }
    detail::validate_matrix_copy_overlap(src, dst);

    constexpr std::int64_t kMaxGridX = 2147483647LL;
    constexpr std::int64_t kMaxGridY = 65535LL;
    if (src.layout == dst.layout) {
        constexpr int kBlock = 256;
        if (detail::is_compact_matrix(src) && detail::is_compact_matrix(dst)) {
            const std::size_t total =
                static_cast<std::size_t>(src.rows) * static_cast<std::size_t>(src.cols);
            const std::size_t raw_grid = (total + kBlock - 1U) / kBlock;
            const unsigned int grid = static_cast<unsigned int>(
                (raw_grid < static_cast<std::size_t>(kMaxGridX))
                    ? raw_grid
                    : static_cast<std::size_t>(kMaxGridX));
            detail::matrix_copy_same_layout_kernel<Real><<<grid, kBlock, 0, stream.native_handle()>>>(
                src.ptr, dst.ptr, total);
        } else {
            const tenuon::core::Index outer =
                (src.layout == tenuon::core::Layout::RowMajor) ? src.rows : src.cols;
            const tenuon::core::Index inner =
                (src.layout == tenuon::core::Layout::RowMajor) ? src.cols : src.rows;
            const std::int64_t raw_gx = (static_cast<std::int64_t>(inner) + kBlock - 1) / kBlock;
            const std::int64_t raw_gy = outer;
            const dim3 grid(
                static_cast<unsigned int>((raw_gx < kMaxGridX) ? raw_gx : kMaxGridX),
                static_cast<unsigned int>((raw_gy < kMaxGridY) ? raw_gy : kMaxGridY),
                1);
            detail::matrix_copy_same_layout_strided_kernel<Real>
                <<<grid, kBlock, 0, stream.native_handle()>>>(
                    src.ptr, src.ld, dst.ptr, dst.ld, outer, inner);
        }
    } else {
#if TENUON_ROCM_DEVICE_COMPILATION
        if (detail::launch_large_tiles<Real>(src, {}, dst, stream)) {
            return;
        }
#endif
        constexpr int kTile = 32;
        const std::int64_t n_tiles_x = (static_cast<std::int64_t>(src.cols) + kTile - 1) / kTile;
        const std::int64_t n_tiles_y = (static_cast<std::int64_t>(src.rows) + kTile - 1) / kTile;
        const dim3 block(kTile, kTile, 1);
        const dim3 grid(
            static_cast<unsigned int>((n_tiles_x < kMaxGridX) ? n_tiles_x : kMaxGridX),
            static_cast<unsigned int>((n_tiles_y < kMaxGridY) ? n_tiles_y : kMaxGridY),
            1);
        detail::matrix_copy_tiled_transpose_kernel<Real, kTile>
            <<<grid, block, 0, stream.native_handle()>>>(src, dst);
    }
    TENUON_GPU_CHECK(cudaGetLastError());
}

/// Add matrices `a + b` into `dst` on CUDA using bank-conflict-free shared-memory tiles.
template <typename Real>
void matrix_add_layout_cuda(
    tenuon::core::MatrixView<const Real> a,
    tenuon::core::MatrixView<const Real> b,
    tenuon::core::MatrixView<Real> dst,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "matrix_add_layout_cuda");
    detail::validate_matrix_layout_shape(dst, "out", a.rows, a.cols);
    detail::validate_const_matrix_layout_shape(b, "b", a.rows, a.cols);
    if (a.rows <= 0 || a.cols <= 0) {
        return;
    }
    detail::validate_const_matrix_layout_shape(a, "a", a.rows, a.cols);
    detail::validate_matrix_add_overlap(a, b, dst);

    constexpr std::int64_t kMaxGridX = 2147483647LL;
    constexpr std::int64_t kMaxGridY = 65535LL;
    if (a.layout == dst.layout && b.layout == dst.layout) {
        constexpr int kBlock = 256;
        if (detail::is_compact_matrix(a) &&
            detail::is_compact_matrix(b) &&
            detail::is_compact_matrix(dst)) {
            const std::size_t total =
                static_cast<std::size_t>(a.rows) * static_cast<std::size_t>(a.cols);
            const std::size_t raw_grid = (total + kBlock - 1U) / kBlock;
            const unsigned int grid = static_cast<unsigned int>(
                (raw_grid < static_cast<std::size_t>(kMaxGridX))
                    ? raw_grid
                    : static_cast<std::size_t>(kMaxGridX));
            detail::matrix_add_same_layout_kernel<Real><<<grid, kBlock, 0, stream.native_handle()>>>(
                a.ptr, b.ptr, dst.ptr, total);
        } else {
            const tenuon::core::Index outer =
                (dst.layout == tenuon::core::Layout::RowMajor) ? a.rows : a.cols;
            const tenuon::core::Index inner =
                (dst.layout == tenuon::core::Layout::RowMajor) ? a.cols : a.rows;
            const std::int64_t raw_gx = (static_cast<std::int64_t>(inner) + kBlock - 1) / kBlock;
            const std::int64_t raw_gy = outer;
            const dim3 grid(
                static_cast<unsigned int>((raw_gx < kMaxGridX) ? raw_gx : kMaxGridX),
                static_cast<unsigned int>((raw_gy < kMaxGridY) ? raw_gy : kMaxGridY),
                1);
            detail::matrix_add_same_layout_strided_kernel<Real>
                <<<grid, kBlock, 0, stream.native_handle()>>>(
                    a.ptr, a.ld, b.ptr, b.ld, dst.ptr, dst.ld, outer, inner);
        }
    } else {
#if TENUON_ROCM_DEVICE_COMPILATION
        if (detail::launch_large_tiles<Real>(a, b, dst, stream)) {
            return;
        }
#endif
        constexpr int kTile = 32;
        const std::int64_t n_tiles_x = (static_cast<std::int64_t>(a.cols) + kTile - 1) / kTile;
        const std::int64_t n_tiles_y = (static_cast<std::int64_t>(a.rows) + kTile - 1) / kTile;
        const dim3 block(kTile, kTile, 1);
        const dim3 grid(
            static_cast<unsigned int>((n_tiles_x < kMaxGridX) ? n_tiles_x : kMaxGridX),
            static_cast<unsigned int>((n_tiles_y < kMaxGridY) ? n_tiles_y : kMaxGridY),
            1);
        detail::matrix_add_tiled_kernel<Real, kTile>
            <<<grid, block, 0, stream.native_handle()>>>(a, b, dst);
    }
    TENUON_GPU_CHECK(cudaGetLastError());
}
#endif

}  // namespace tenuon::ops
