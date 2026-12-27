// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Domain-neutral cache-tiled matrix layout copy and addition operators.
// Supports all RowMajor/ColMajor combinations for float and double on CPU and CUDA.

#include <cstddef>
#include <cstring>
#include <stdexcept>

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
    if (rows > 0 && cols > 0 && dst.ptr == nullptr) {
        throw std::invalid_argument(std::string(dst_name) + " pointer must not be null.");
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
    if (rows > 0 && cols > 0 && src.ptr == nullptr) {
        throw std::invalid_argument(std::string(src_name) + " pointer must not be null.");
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
    if (src.ptr == nullptr) {
        throw std::invalid_argument("Input matrix pointer must not be null.");
    }

    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (src.layout == dst.layout) {
        constexpr std::size_t kChunkElems = 65536U;
        const tenuon::core::Index n_chunks =
            static_cast<tenuon::core::Index>((total + kChunkElems - 1U) / kChunkElems);
        if (num_threads == 1 || total < kChunkElems) {
            std::memcpy(dst.ptr, src.ptr, total * sizeof(Real));
            return;
        }
        tenuon::core::parallel_for(n_chunks, num_threads, [&](tenuon::core::Index chunk_idx) {
            const std::size_t begin = static_cast<std::size_t>(chunk_idx) * kChunkElems;
            const std::size_t count = (begin + kChunkElems <= total) ? kChunkElems : (total - begin);
            std::memcpy(dst.ptr + begin, src.ptr + begin, count * sizeof(Real));
        });
        return;
    }

    constexpr tenuon::core::Index kTile = 32;
    const tenuon::core::Index n_row_tiles = (rows + kTile - 1) / kTile;
    const tenuon::core::Index n_col_tiles = (cols + kTile - 1) / kTile;
    const tenuon::core::Index n_tiles = n_row_tiles * n_col_tiles;
    const bool run_par = (num_threads != 1) && (total >= 16384U) && (n_tiles > 1);

    auto run_tile = [&](tenuon::core::Index tile_id) {
        const tenuon::core::Index rt = tile_id / n_col_tiles;
        const tenuon::core::Index ct = tile_id % n_col_tiles;
        const tenuon::core::Index r0 = rt * kTile;
        const tenuon::core::Index c0 = ct * kTile;
        const tenuon::core::Index r1 = (r0 + kTile < rows) ? (r0 + kTile) : rows;
        const tenuon::core::Index c1 = (c0 + kTile < cols) ? (c0 + kTile) : cols;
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
        for (tenuon::core::Index t = 0; t < n_tiles; ++t) {
            run_tile(t);
        }
    } else {
        tenuon::core::parallel_for(n_tiles, num_threads, run_tile);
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
    if (a.ptr == nullptr) {
        throw std::invalid_argument("Input matrix 'a' pointer must not be null.");
    }

    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (a.layout == dst.layout && b.layout == dst.layout) {
        constexpr std::size_t kChunkElems = 32768U;
        const tenuon::core::Index n_chunks =
            static_cast<tenuon::core::Index>((total + kChunkElems - 1U) / kChunkElems);
        if (num_threads == 1 || total < kChunkElems) {
            for (std::size_t idx = 0; idx < total; ++idx) {
                dst.ptr[idx] = a.ptr[idx] + b.ptr[idx];
            }
            return;
        }
        tenuon::core::parallel_for(n_chunks, num_threads, [&](tenuon::core::Index chunk_idx) {
            const std::size_t begin = static_cast<std::size_t>(chunk_idx) * kChunkElems;
            const std::size_t end = (begin + kChunkElems <= total) ? (begin + kChunkElems) : total;
            for (std::size_t idx = begin; idx < end; ++idx) {
                dst.ptr[idx] = a.ptr[idx] + b.ptr[idx];
            }
        });
        return;
    }

    constexpr tenuon::core::Index kTile = 32;
    const tenuon::core::Index n_row_tiles = (rows + kTile - 1) / kTile;
    const tenuon::core::Index n_col_tiles = (cols + kTile - 1) / kTile;
    const tenuon::core::Index n_tiles = n_row_tiles * n_col_tiles;
    const bool run_par = (num_threads != 1) && (total >= 16384U) && (n_tiles > 1);

    auto run_tile = [&](tenuon::core::Index tile_id) {
        const tenuon::core::Index rt = tile_id / n_col_tiles;
        const tenuon::core::Index ct = tile_id % n_col_tiles;
        const tenuon::core::Index r0 = rt * kTile;
        const tenuon::core::Index c0 = ct * kTile;
        const tenuon::core::Index r1 = (r0 + kTile < rows) ? (r0 + kTile) : rows;
        const tenuon::core::Index c1 = (c0 + kTile < cols) ? (c0 + kTile) : cols;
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
        for (tenuon::core::Index t = 0; t < n_tiles; ++t) {
            run_tile(t);
        }
    } else {
        tenuon::core::parallel_for(n_tiles, num_threads, run_tile);
    }
}

#if TENUON_GPU_DEVICE_COMPILATION
namespace detail {

template <typename Real>
__global__ void matrix_copy_same_layout_kernel(
    const Real* TENUON_RESTRICT src,
    Real* TENUON_RESTRICT dst,
    std::size_t total) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        dst[idx] = src[idx];
    }
}

template <typename Real>
__global__ void matrix_add_same_layout_kernel(
    const Real* TENUON_RESTRICT a,
    const Real* TENUON_RESTRICT b,
    Real* TENUON_RESTRICT dst,
    std::size_t total) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        dst[idx] = a[idx] + b[idx];
    }
}

template <typename Real, int TILE = 32>
__global__ void __launch_bounds__(TILE * TILE) matrix_copy_tiled_transpose_kernel(
    tenuon::core::MatrixView<const Real> src,
    tenuon::core::MatrixView<Real> dst) {
    __shared__ Real tile[TILE][TILE + 1];
    const tenuon::core::Index r0 = static_cast<tenuon::core::Index>(blockIdx.y) * TILE;
    const tenuon::core::Index c0 = static_cast<tenuon::core::Index>(blockIdx.x) * TILE;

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
}

template <typename Real, int TILE = 32>
__global__ void __launch_bounds__(TILE * TILE) matrix_add_tiled_kernel(
    tenuon::core::MatrixView<const Real> a,
    tenuon::core::MatrixView<const Real> b,
    tenuon::core::MatrixView<Real> dst) {
    __shared__ Real tile[TILE][TILE + 1];
    const tenuon::core::Index r0 = static_cast<tenuon::core::Index>(blockIdx.y) * TILE;
    const tenuon::core::Index c0 = static_cast<tenuon::core::Index>(blockIdx.x) * TILE;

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
    if (src.ptr == nullptr) {
        throw std::invalid_argument("Input matrix pointer must not be null.");
    }
    if (src.layout == dst.layout) {
        const std::size_t total =
            static_cast<std::size_t>(src.rows) * static_cast<std::size_t>(src.cols);
        constexpr int kBlock = 256;
        const unsigned int grid = static_cast<unsigned int>((total + kBlock - 1U) / kBlock);
        detail::matrix_copy_same_layout_kernel<Real><<<grid, kBlock, 0, stream.native_handle()>>>(
            src.ptr, dst.ptr, total);
    } else {
#if TENUON_ROCM_DEVICE_COMPILATION
        if (detail::launch_large_tiles<Real>(src, {}, dst, stream)) {
            return;
        }
#endif
        constexpr int kTile = 32;
        const dim3 block(kTile, kTile, 1);
        const dim3 grid(
            static_cast<unsigned int>((src.cols + kTile - 1) / kTile),
            static_cast<unsigned int>((src.rows + kTile - 1) / kTile),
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
    if (a.ptr == nullptr) {
        throw std::invalid_argument("Input matrix 'a' pointer must not be null.");
    }
    if (a.layout == dst.layout && b.layout == dst.layout) {
        const std::size_t total =
            static_cast<std::size_t>(a.rows) * static_cast<std::size_t>(a.cols);
        constexpr int kBlock = 256;
        const unsigned int grid = static_cast<unsigned int>((total + kBlock - 1U) / kBlock);
        detail::matrix_add_same_layout_kernel<Real><<<grid, kBlock, 0, stream.native_handle()>>>(
            a.ptr, b.ptr, dst.ptr, total);
    } else {
#if TENUON_ROCM_DEVICE_COMPILATION
        if (detail::launch_large_tiles<Real>(a, b, dst, stream)) {
            return;
        }
#endif
        constexpr int kTile = 32;
        const dim3 block(kTile, kTile, 1);
        const dim3 grid(
            static_cast<unsigned int>((a.cols + kTile - 1) / kTile),
            static_cast<unsigned int>((a.rows + kTile - 1) / kTile),
            1);
        detail::matrix_add_tiled_kernel<Real, kTile>
            <<<grid, block, 0, stream.native_handle()>>>(a, b, dst);
    }
    TENUON_GPU_CHECK(cudaGetLastError());
}
#endif

}  // namespace tenuon::ops
