// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

#include <stdexcept>

#include "tenuon/core/config.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/interact/concepts.hpp"

namespace tenuon::interact {

namespace detail {

template <int BLOCK_SIZE, int TILE_SIZE, typename TargetView, typename SourceView,
          typename OutReal, typename Functor>
void tiled_assemble_cuda(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<OutReal> out,
    Functor functor,
    const tenuon::core::Stream& stream);

template <int BLOCK_SIZE, int TILE_SIZE, typename TargetView, typename SourceView,
          typename OutReal, typename Functor>
void tiled_assemble_dual_cuda(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<OutReal> out_a,
    tenuon::core::MatrixView<OutReal> out_b,
    Functor functor,
    const tenuon::core::Stream& stream);

}  // namespace detail

#if TENUON_GPU_DEVICE_COMPILATION
namespace detail {

/// ColMajor coalesced kernel: threadIdx.x maps to target row i, sources j are tiled in shared memory.
template <typename TargetView, typename SourceView, typename OutReal, typename Functor,
          int BLOCK_SIZE, int TILE_SIZE>
__global__ void tiled_assemble_colmajor_kernel(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<OutReal> out,
    Functor functor) {
    using SourceT = typename Functor::source_type;
    __shared__ SourceT sh_src[TILE_SIZE];

    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * BLOCK_SIZE + threadIdx.x);
    const bool valid_i = (i < nt);
    typename Functor::target_type t{};
    if (valid_i) {
        t = targets.load(i);
    }

    for (tenuon::core::Index tile = 0; tile < ns; tile += TILE_SIZE) {
        for (int load_idx = static_cast<int>(threadIdx.x); load_idx < TILE_SIZE; load_idx += BLOCK_SIZE) {
            const tenuon::core::Index sj = tile + static_cast<tenuon::core::Index>(load_idx);
            if (sj < ns) {
                sh_src[load_idx] = sources.load(sj);
            }
        }
        __syncthreads();

        const tenuon::core::Index tile_len =
            (tile + TILE_SIZE <= ns) ? TILE_SIZE : (ns - tile);
        if (valid_i) {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                const SourceT& s = sh_src[k];
                out.at(i, tile + k) = static_cast<OutReal>(functor.entry(t, s));
            }
        }
        __syncthreads();
    }
}

/// RowMajor coalesced kernel: threadIdx.x maps to source col j, targets i are tiled in shared memory.
template <typename TargetView, typename SourceView, typename OutReal, typename Functor,
          int BLOCK_SIZE, int TILE_SIZE>
__global__ void tiled_assemble_rowmajor_kernel(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<OutReal> out,
    Functor functor) {
    using TargetT = typename Functor::target_type;
    __shared__ TargetT sh_tgt[TILE_SIZE];

    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index j =
        static_cast<tenuon::core::Index>(blockIdx.x * BLOCK_SIZE + threadIdx.x);
    const bool valid_j = (j < ns);

    for (tenuon::core::Index tile = 0; tile < nt; tile += TILE_SIZE) {
        for (int load_idx = static_cast<int>(threadIdx.x); load_idx < TILE_SIZE; load_idx += BLOCK_SIZE) {
            const tenuon::core::Index ti = tile + static_cast<tenuon::core::Index>(load_idx);
            if (ti < nt) {
                sh_tgt[load_idx] = targets.load(ti);
            }
        }
        __syncthreads();

        const tenuon::core::Index tile_len =
            (tile + TILE_SIZE <= nt) ? TILE_SIZE : (nt - tile);
        if (valid_j) {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                const TargetT& t = sh_tgt[k];
                out.at(tile + k, j) = static_cast<OutReal>(functor.entry(t, sources.load(j)));
            }
        }
        __syncthreads();
    }
}

/// Fused dual-matrix ColMajor coalesced kernel (reads shared SourceT by const reference).
template <typename TargetView, typename SourceView, typename OutReal, typename Functor,
          int BLOCK_SIZE, int TILE_SIZE>
__global__ void tiled_assemble_dual_colmajor_kernel(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<OutReal> out_a,
    tenuon::core::MatrixView<OutReal> out_b,
    Functor functor) {
    using SourceT = typename Functor::source_type;
    __shared__ SourceT sh_src[TILE_SIZE];

    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * BLOCK_SIZE + threadIdx.x);
    const bool valid_i = (i < nt);
    typename Functor::target_type t{};
    if (valid_i) {
        t = targets.load(i);
    }

    for (tenuon::core::Index tile = 0; tile < ns; tile += TILE_SIZE) {
        for (int load_idx = static_cast<int>(threadIdx.x); load_idx < TILE_SIZE; load_idx += BLOCK_SIZE) {
            const tenuon::core::Index sj = tile + static_cast<tenuon::core::Index>(load_idx);
            if (sj < ns) {
                sh_src[load_idx] = sources.load(sj);
            }
        }
        __syncthreads();

        const tenuon::core::Index tile_len =
            (tile + TILE_SIZE <= ns) ? TILE_SIZE : (ns - tile);
        if (valid_i) {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                const SourceT& s = sh_src[k];
                OutReal val_a = OutReal(0);
                OutReal val_b = OutReal(0);
                functor.entries(t, s, val_a, val_b);
                const tenuon::core::Index col = tile + k;
                if (out_a.ptr != nullptr) {
                    out_a.at(i, col) = val_a;
                }
                if (out_b.ptr != nullptr) {
                    out_b.at(i, col) = val_b;
                }
            }
        }
        __syncthreads();
    }
}

/// Fused dual-matrix RowMajor coalesced kernel (reads source element by const pointer to avoid
/// copying large source structs into registers; tiles targets in shared memory).
template <typename TargetView, typename SourceView, typename OutReal, typename Functor,
          int BLOCK_SIZE, int TILE_SIZE>
__global__ void tiled_assemble_dual_rowmajor_kernel(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<OutReal> out_a,
    tenuon::core::MatrixView<OutReal> out_b,
    Functor functor) {
    using TargetT = typename Functor::target_type;
    __shared__ TargetT sh_tgt[TILE_SIZE];

    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index j =
        static_cast<tenuon::core::Index>(blockIdx.x * BLOCK_SIZE + threadIdx.x);
    const bool valid_j = (j < ns);

    for (tenuon::core::Index tile = 0; tile < nt; tile += TILE_SIZE) {
        for (int load_idx = static_cast<int>(threadIdx.x); load_idx < TILE_SIZE; load_idx += BLOCK_SIZE) {
            const tenuon::core::Index ti = tile + static_cast<tenuon::core::Index>(load_idx);
            if (ti < nt) {
                sh_tgt[load_idx] = targets.load(ti);
            }
        }
        __syncthreads();

        const tenuon::core::Index tile_len =
            (tile + TILE_SIZE <= nt) ? TILE_SIZE : (nt - tile);
        if (valid_j) {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                const TargetT& t = sh_tgt[k];
                OutReal val_a = OutReal(0);
                OutReal val_b = OutReal(0);
                functor.entries(t, sources.at_ref(j), val_a, val_b);
                const tenuon::core::Index row = tile + k;
                if (out_a.ptr != nullptr) {
                    out_a.at(row, j) = val_a;
                }
                if (out_b.ptr != nullptr) {
                    out_b.at(row, j) = val_b;
                }
            }
        }
        __syncthreads();
    }
}

/// Flat small-matrix kernel: one thread per entry, coalesced in the destination
/// layout. Used while the matrix is small, where the target grid alone cannot
/// fill the device and shared-memory source reuse does not pay.
template <typename TargetView, typename SourceView, typename OutReal, typename Functor,
          int BLOCK_SIZE>
__global__ void tiled_assemble_flat_kernel(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<OutReal> out,
    Functor functor) {
    const std::int64_t nt = targets.size;
    const std::int64_t ns = sources.size;
    const std::int64_t total = nt * ns;
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * BLOCK_SIZE + static_cast<std::int64_t>(threadIdx.x);
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * BLOCK_SIZE) {
        tenuon::core::Index i = 0;
        tenuon::core::Index j = 0;
        if (out.layout == tenuon::core::Layout::ColMajor) {
            i = static_cast<tenuon::core::Index>(idx % nt);
            j = static_cast<tenuon::core::Index>(idx / nt);
        } else {
            i = static_cast<tenuon::core::Index>(idx / ns);
            j = static_cast<tenuon::core::Index>(idx % ns);
        }
        out.at(i, j) = static_cast<OutReal>(functor.entry(targets.load(i), sources.load(j)));
    }
}

/// Flat dual-matrix kernel: one thread per entry pair, coalesced in the
/// destination layout. The source element is read by const reference from
/// global memory, so large source structs stay out of registers.
template <typename TargetView, typename SourceView, typename OutReal, typename Functor,
          int BLOCK_SIZE>
__global__ void __launch_bounds__(BLOCK_SIZE) tiled_assemble_dual_flat_kernel(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<OutReal> out_a,
    tenuon::core::MatrixView<OutReal> out_b,
    tenuon::core::Layout layout,
    Functor functor) {
    const std::int64_t nt = targets.size;
    const std::int64_t ns = sources.size;
    const std::int64_t total = nt * ns;
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * BLOCK_SIZE + static_cast<std::int64_t>(threadIdx.x);
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * BLOCK_SIZE) {
        tenuon::core::Index i = 0;
        tenuon::core::Index j = 0;
        if (layout == tenuon::core::Layout::ColMajor) {
            j = static_cast<tenuon::core::Index>(idx / nt);
            i = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(j) * nt);
        } else {
            i = static_cast<tenuon::core::Index>(idx / ns);
            j = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(i) * ns);
        }
        OutReal val_a = OutReal(0);
        OutReal val_b = OutReal(0);
        functor.entries(targets.load(i), sources.at_ref(j), val_a, val_b);
        if (out_a.ptr != nullptr) {
            out_a.at(i, j) = val_a;
        }
        if (out_b.ptr != nullptr) {
            out_b.at(i, j) = val_b;
        }
    }
}

/// The dual assembly uses the flat kernel while the tiled grid has fewer
/// blocks than this number times the multiprocessor count.
inline constexpr int kDualFlatBlocksPerSm = 1024;

/// Largest entry count that always uses the flat assembly kernel (256 by 256).
inline constexpr std::int64_t kFlatAssembleMaxEntries = 65536;

/// Larger matrices use the flat kernel while the tiled grid has fewer than
/// this number of blocks per multiprocessor.
inline constexpr int kFlatBlocksPerSm = 4;

template <int BLOCK_SIZE, int TILE_SIZE, typename TargetView, typename SourceView,
          typename OutReal, typename Functor>
void tiled_assemble_cuda(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<OutReal> out,
    Functor functor,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "tiled_assemble");
#if TENUON_ROCM_DEVICE_COMPILATION
    if (launch_own_kernel(functor, targets, sources, out, stream)) {
        return;
    }
#endif
    const std::int64_t total =
        static_cast<std::int64_t>(targets.size) * static_cast<std::int64_t>(sources.size);
    // The tiled kernels give one thread to one target (ColMajor) or one source
    // (RowMajor). The flat kernel is used for small matrices and while the
    // tiled grid would give the device fewer than kFlatBlocksPerSm blocks
    // per multiprocessor.
    const tenuon::core::Index lines =
        (out.layout == tenuon::core::Layout::ColMajor) ? targets.size : sources.size;
    const std::int64_t tiled_blocks =
        (static_cast<std::int64_t>(lines) + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int sm_count = tenuon::core::current_device_sm_count();
    if (total <= kFlatAssembleMaxEntries ||
        tiled_blocks < static_cast<std::int64_t>(kFlatBlocksPerSm) * sm_count) {
        const std::int64_t want = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const std::int64_t cap = static_cast<std::int64_t>(sm_count) * 32;
        const int grid = static_cast<int>(want < cap ? want : cap);
        tiled_assemble_flat_kernel<TargetView, SourceView, OutReal, Functor, BLOCK_SIZE>
            <<<grid, BLOCK_SIZE, 0, stream.native_handle()>>>(targets, sources, out, functor);
        TENUON_GPU_CHECK(cudaGetLastError());
        return;
    }
    if (out.layout == tenuon::core::Layout::ColMajor) {
        const int grid = static_cast<int>((targets.size + BLOCK_SIZE - 1) / BLOCK_SIZE);
        tiled_assemble_colmajor_kernel<
            TargetView, SourceView, OutReal, Functor, BLOCK_SIZE, TILE_SIZE>
            <<<grid, BLOCK_SIZE, 0, stream.native_handle()>>>(targets, sources, out, functor);
    } else {
        const int grid = static_cast<int>((sources.size + BLOCK_SIZE - 1) / BLOCK_SIZE);
        tiled_assemble_rowmajor_kernel<
            TargetView, SourceView, OutReal, Functor, BLOCK_SIZE, TILE_SIZE>
            <<<grid, BLOCK_SIZE, 0, stream.native_handle()>>>(targets, sources, out, functor);
    }
    TENUON_GPU_CHECK(cudaGetLastError());
}

template <int BLOCK_SIZE, int TILE_SIZE, typename TargetView, typename SourceView,
          typename OutReal, typename Functor>
void tiled_assemble_dual_cuda(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<OutReal> out_a,
    tenuon::core::MatrixView<OutReal> out_b,
    Functor functor,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "tiled_assemble_dual");
    const tenuon::core::Layout layout =
        (out_a.ptr != nullptr) ? out_a.layout : out_b.layout;
    // The tiled kernels give one thread to one target (ColMajor) or one source
    // (RowMajor). When that grid cannot give every multiprocessor several
    // blocks, the flat kernel with one thread per entry is used instead.
    const tenuon::core::Index lines =
        (layout == tenuon::core::Layout::ColMajor) ? targets.size : sources.size;
    const std::int64_t tiled_blocks = (static_cast<std::int64_t>(lines) + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int sm_count = tenuon::core::current_device_sm_count();
    if (tiled_blocks < static_cast<std::int64_t>(kDualFlatBlocksPerSm) * sm_count) {
        const std::int64_t total =
            static_cast<std::int64_t>(targets.size) * static_cast<std::int64_t>(sources.size);
        const std::int64_t want = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const std::int64_t cap = static_cast<std::int64_t>(sm_count) * 32;
        const int grid = static_cast<int>(want < cap ? want : cap);
        tiled_assemble_dual_flat_kernel<TargetView, SourceView, OutReal, Functor, BLOCK_SIZE>
            <<<grid, BLOCK_SIZE, 0, stream.native_handle()>>>(
                targets, sources, out_a, out_b, layout, functor);
        TENUON_GPU_CHECK(cudaGetLastError());
        return;
    }
    if (layout == tenuon::core::Layout::ColMajor) {
        const int grid = static_cast<int>((targets.size + BLOCK_SIZE - 1) / BLOCK_SIZE);
        tiled_assemble_dual_colmajor_kernel<
            TargetView, SourceView, OutReal, Functor, BLOCK_SIZE, TILE_SIZE>
            <<<grid, BLOCK_SIZE, 0, stream.native_handle()>>>(
                targets, sources, out_a, out_b, functor);
    } else {
        const int grid = static_cast<int>((sources.size + BLOCK_SIZE - 1) / BLOCK_SIZE);
        tiled_assemble_dual_rowmajor_kernel<
            TargetView, SourceView, OutReal, Functor, BLOCK_SIZE, TILE_SIZE>
            <<<grid, BLOCK_SIZE, 0, stream.native_handle()>>>(
                targets, sources, out_a, out_b, functor);
    }
    TENUON_GPU_CHECK(cudaGetLastError());
}

}  // namespace detail
#endif

/// Single-matrix OpenMP CPU assembly mirror (cache-line contiguous in both layouts).
template <bool GuidedOmp = false,
          typename TargetView, typename SourceView, typename OutReal, typename Functor>
    requires ReadableView<TargetView> && ReadableView<SourceView> &&
             PairwiseAssembleFunctor<Functor, OutReal>
void tiled_assemble_cpu(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<OutReal> out,
    Functor functor,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0 || ns <= 0) {
        return;
    }

    auto run_row = [&](tenuon::core::Index i) {
        const auto t = targets.load(i);
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            out.at(i, j) = static_cast<OutReal>(functor.entry(t, sources.load(j)));
        }
    };
    auto run_col = [&](tenuon::core::Index j) {
        const auto s = sources.load(j);
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            out.at(i, j) = static_cast<OutReal>(functor.entry(targets.load(i), s));
        }
    };

    if (out.layout == tenuon::core::Layout::RowMajor) {
        if (num_threads == 1) {
            for (tenuon::core::Index i = 0; i < nt; ++i) {
                run_row(i);
            }
        } else if (num_threads > 1) {
            if constexpr (GuidedOmp) {
                #pragma omp parallel for num_threads(num_threads) schedule(guided)
                for (tenuon::core::Index i = 0; i < nt; ++i) {
                    run_row(i);
                }
            } else {
                #pragma omp parallel for num_threads(num_threads) schedule(static)
                for (tenuon::core::Index i = 0; i < nt; ++i) {
                    run_row(i);
                }
            }
        } else if constexpr (GuidedOmp) {
            #pragma omp parallel for schedule(guided)
            for (tenuon::core::Index i = 0; i < nt; ++i) {
                run_row(i);
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (tenuon::core::Index i = 0; i < nt; ++i) {
                run_row(i);
            }
        }
    } else {
        if (num_threads == 1) {
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                run_col(j);
            }
        } else if (num_threads > 1) {
            if constexpr (GuidedOmp) {
                #pragma omp parallel for num_threads(num_threads) schedule(guided)
                for (tenuon::core::Index j = 0; j < ns; ++j) {
                    run_col(j);
                }
            } else {
                #pragma omp parallel for num_threads(num_threads) schedule(static)
                for (tenuon::core::Index j = 0; j < ns; ++j) {
                    run_col(j);
                }
            }
        } else if constexpr (GuidedOmp) {
            #pragma omp parallel for schedule(guided)
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                run_col(j);
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                run_col(j);
            }
        }
    }
}

/// Generic coalesced single-matrix assembly engine (CPU + CUDA).
template <int BLOCK_SIZE = 128, int TILE_SIZE = BLOCK_SIZE, bool GuidedOmp = false,
          typename TargetView, typename SourceView, typename OutReal, typename Functor>
    requires ReadableView<TargetView> && ReadableView<SourceView> &&
             PairwiseAssembleFunctor<Functor, OutReal>
void tiled_assemble(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<OutReal> out,
    Functor functor,
    tenuon::core::Backend backend,
    const tenuon::core::Stream& stream,
    int num_threads = 0) {
    static_assert(BLOCK_SIZE > 0 && (BLOCK_SIZE % 32 == 0),
                  "BLOCK_SIZE must be a positive multiple of warp size 32");
    static_assert(TILE_SIZE > 0, "TILE_SIZE must be positive");

    tenuon::core::require_concrete_backend(backend, "tiled_assemble");
    if (targets.size <= 0 || sources.size <= 0) {
        return;
    }

    if (backend == tenuon::core::Backend::Cpu) {
        tiled_assemble_cpu<GuidedOmp>(targets, sources, out, functor, num_threads);
        return;
    }

#if TENUON_GPU_ENABLED
    detail::tiled_assemble_cuda<BLOCK_SIZE, TILE_SIZE>(
        targets, sources, out, functor, stream);
#else
    (void)stream;
    throw std::runtime_error("tiled_assemble: CUDA backend requested, but CUDA is disabled");
#endif
}

/// Fused dual-matrix OpenMP CPU assembly mirror.
template <bool GuidedOmp = false,
          typename TargetView, typename SourceView, typename OutReal, typename Functor>
    requires ReadableView<TargetView> && ReadableView<SourceView> &&
             DualAssembleFunctor<Functor, OutReal>
void tiled_assemble_dual_cpu(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<OutReal> out_a,
    tenuon::core::MatrixView<OutReal> out_b,
    Functor functor,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0 || ns <= 0) {
        return;
    }

    const tenuon::core::Layout layout =
        (out_a.ptr != nullptr) ? out_a.layout : out_b.layout;

    auto run_row = [&](tenuon::core::Index i) {
        const auto t = targets.load(i);
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            OutReal val_a = OutReal(0);
            OutReal val_b = OutReal(0);
            functor.entries(t, sources.at_ref(j), val_a, val_b);
            if (out_a.ptr != nullptr) {
                out_a.at(i, j) = val_a;
            }
            if (out_b.ptr != nullptr) {
                out_b.at(i, j) = val_b;
            }
        }
    };
    auto run_col = [&](tenuon::core::Index j) {
        const auto& s = sources.at_ref(j);
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            OutReal val_a = OutReal(0);
            OutReal val_b = OutReal(0);
            functor.entries(targets.load(i), s, val_a, val_b);
            if (out_a.ptr != nullptr) {
                out_a.at(i, j) = val_a;
            }
            if (out_b.ptr != nullptr) {
                out_b.at(i, j) = val_b;
            }
        }
    };

    if (layout == tenuon::core::Layout::RowMajor) {
        if (num_threads == 1) {
            for (tenuon::core::Index i = 0; i < nt; ++i) {
                run_row(i);
            }
        } else if (num_threads > 1) {
            if constexpr (GuidedOmp) {
                #pragma omp parallel for num_threads(num_threads) schedule(guided)
                for (tenuon::core::Index i = 0; i < nt; ++i) {
                    run_row(i);
                }
            } else {
                #pragma omp parallel for num_threads(num_threads) schedule(static)
                for (tenuon::core::Index i = 0; i < nt; ++i) {
                    run_row(i);
                }
            }
        } else if constexpr (GuidedOmp) {
            #pragma omp parallel for schedule(guided)
            for (tenuon::core::Index i = 0; i < nt; ++i) {
                run_row(i);
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (tenuon::core::Index i = 0; i < nt; ++i) {
                run_row(i);
            }
        }
    } else {
        if (num_threads == 1) {
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                run_col(j);
            }
        } else if (num_threads > 1) {
            if constexpr (GuidedOmp) {
                #pragma omp parallel for num_threads(num_threads) schedule(guided)
                for (tenuon::core::Index j = 0; j < ns; ++j) {
                    run_col(j);
                }
            } else {
                #pragma omp parallel for num_threads(num_threads) schedule(static)
                for (tenuon::core::Index j = 0; j < ns; ++j) {
                    run_col(j);
                }
            }
        } else if constexpr (GuidedOmp) {
            #pragma omp parallel for schedule(guided)
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                run_col(j);
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                run_col(j);
            }
        }
    }
}

/// Fused dual-matrix coalesced assembly engine (CPU + CUDA).
template <int BLOCK_SIZE = 128, int TILE_SIZE = BLOCK_SIZE, bool GuidedOmp = false,
          typename TargetView, typename SourceView, typename OutReal, typename Functor>
    requires ReadableView<TargetView> && ReadableView<SourceView> &&
             DualAssembleFunctor<Functor, OutReal>
void tiled_assemble_dual(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<OutReal> out_a,
    tenuon::core::MatrixView<OutReal> out_b,
    Functor functor,
    tenuon::core::Backend backend,
    const tenuon::core::Stream& stream,
    int num_threads = 0) {
    static_assert(BLOCK_SIZE > 0 && (BLOCK_SIZE % 32 == 0),
                  "BLOCK_SIZE must be a positive multiple of warp size 32");
    static_assert(TILE_SIZE > 0, "TILE_SIZE must be positive");

    tenuon::core::require_concrete_backend(backend, "tiled_assemble_dual");
    if (targets.size <= 0 || sources.size <= 0) {
        return;
    }

    if (backend == tenuon::core::Backend::Cpu) {
        tiled_assemble_dual_cpu<GuidedOmp>(targets, sources, out_a, out_b, functor, num_threads);
        return;
    }

#if TENUON_GPU_ENABLED
    detail::tiled_assemble_dual_cuda<BLOCK_SIZE, TILE_SIZE>(
        targets, sources, out_a, out_b, functor, stream);
#else
    (void)stream;
    throw std::runtime_error("tiled_assemble_dual: CUDA backend requested, but CUDA is disabled");
#endif
}

}  // namespace tenuon::interact
