#pragma once

#include <stdexcept>

#include "tenuon/core/config.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/interact/concepts.hpp"

namespace tenuon::interact {

#if TENUON_CUDA_ENABLED
namespace detail {

/// ColMajor coalesced kernel: threadIdx.x maps to target row i, sources j are tiled in shared memory.
template <typename TargetView, typename SourceView, typename Real, typename Functor, int BLOCK_SIZE>
__global__ void tiled_assemble_colmajor_kernel(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<Real> out,
    Functor functor) {
    using SourceT = typename Functor::source_type;
    __shared__ SourceT sh_src[BLOCK_SIZE];

    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * BLOCK_SIZE + threadIdx.x);
    const bool valid_i = (i < nt);
    typename Functor::target_type t{};
    if (valid_i) {
        t = targets.load(i);
    }

    for (tenuon::core::Index tile = 0; tile < ns; tile += BLOCK_SIZE) {
        const tenuon::core::Index sj = tile + static_cast<tenuon::core::Index>(threadIdx.x);
        if (sj < ns) {
            sh_src[threadIdx.x] = sources.load(sj);
        }
        __syncthreads();

        const tenuon::core::Index tile_len =
            (tile + BLOCK_SIZE <= ns) ? BLOCK_SIZE : (ns - tile);
        if (valid_i) {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                out.at(i, tile + k) = static_cast<Real>(functor.entry(t, sh_src[k]));
            }
        }
        __syncthreads();
    }
}

/// RowMajor coalesced kernel: threadIdx.x maps to source col j, targets i are tiled in shared memory.
template <typename TargetView, typename SourceView, typename Real, typename Functor, int BLOCK_SIZE>
__global__ void tiled_assemble_rowmajor_kernel(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<Real> out,
    Functor functor) {
    using TargetT = typename Functor::target_type;
    __shared__ TargetT sh_tgt[BLOCK_SIZE];

    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index j =
        static_cast<tenuon::core::Index>(blockIdx.x * BLOCK_SIZE + threadIdx.x);
    const bool valid_j = (j < ns);
    typename Functor::source_type s{};
    if (valid_j) {
        s = sources.load(j);
    }

    for (tenuon::core::Index tile = 0; tile < nt; tile += BLOCK_SIZE) {
        const tenuon::core::Index ti = tile + static_cast<tenuon::core::Index>(threadIdx.x);
        if (ti < nt) {
            sh_tgt[threadIdx.x] = targets.load(ti);
        }
        __syncthreads();

        const tenuon::core::Index tile_len =
            (tile + BLOCK_SIZE <= nt) ? BLOCK_SIZE : (nt - tile);
        if (valid_j) {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                out.at(tile + k, j) = static_cast<Real>(functor.entry(sh_tgt[k], s));
            }
        }
        __syncthreads();
    }
}

/// Fused dual-matrix ColMajor coalesced kernel.
template <typename TargetView, typename SourceView, typename Real, typename Functor, int BLOCK_SIZE>
__global__ void tiled_assemble_dual_colmajor_kernel(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<Real> out_a,
    tenuon::core::MatrixView<Real> out_b,
    Functor functor) {
    using SourceT = typename Functor::source_type;
    __shared__ SourceT sh_src[BLOCK_SIZE];

    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * BLOCK_SIZE + threadIdx.x);
    const bool valid_i = (i < nt);
    typename Functor::target_type t{};
    if (valid_i) {
        t = targets.load(i);
    }

    for (tenuon::core::Index tile = 0; tile < ns; tile += BLOCK_SIZE) {
        const tenuon::core::Index sj = tile + static_cast<tenuon::core::Index>(threadIdx.x);
        if (sj < ns) {
            sh_src[threadIdx.x] = sources.load(sj);
        }
        __syncthreads();

        const tenuon::core::Index tile_len =
            (tile + BLOCK_SIZE <= ns) ? BLOCK_SIZE : (ns - tile);
        if (valid_i) {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                Real val_a = Real(0);
                Real val_b = Real(0);
                functor.entries(t, sh_src[k], val_a, val_b);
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

/// Fused dual-matrix RowMajor coalesced kernel.
template <typename TargetView, typename SourceView, typename Real, typename Functor, int BLOCK_SIZE>
__global__ void tiled_assemble_dual_rowmajor_kernel(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<Real> out_a,
    tenuon::core::MatrixView<Real> out_b,
    Functor functor) {
    using TargetT = typename Functor::target_type;
    __shared__ TargetT sh_tgt[BLOCK_SIZE];

    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index j =
        static_cast<tenuon::core::Index>(blockIdx.x * BLOCK_SIZE + threadIdx.x);
    const bool valid_j = (j < ns);
    typename Functor::source_type s{};
    if (valid_j) {
        s = sources.load(j);
    }

    for (tenuon::core::Index tile = 0; tile < nt; tile += BLOCK_SIZE) {
        const tenuon::core::Index ti = tile + static_cast<tenuon::core::Index>(threadIdx.x);
        if (ti < nt) {
            sh_tgt[threadIdx.x] = targets.load(ti);
        }
        __syncthreads();

        const tenuon::core::Index tile_len =
            (tile + BLOCK_SIZE <= nt) ? BLOCK_SIZE : (nt - tile);
        if (valid_j) {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                Real val_a = Real(0);
                Real val_b = Real(0);
                functor.entries(sh_tgt[k], s, val_a, val_b);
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

}  // namespace detail
#endif

/// Single-matrix OpenMP CPU assembly mirror (cache-line contiguous in both layouts).
template <typename TargetView, typename SourceView, typename Real, typename Functor>
    requires ReadableView<TargetView> && ReadableView<SourceView> &&
             PairwiseAssembleFunctor<Functor, Real>
void tiled_assemble_cpu(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<Real> out,
    Functor functor) {
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0 || ns <= 0) {
        return;
    }

    if (out.layout == tenuon::core::Layout::RowMajor) {
        #pragma omp parallel for schedule(static)
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            const auto t = targets.load(i);
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                out.at(i, j) = static_cast<Real>(functor.entry(t, sources.load(j)));
            }
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const auto s = sources.load(j);
            for (tenuon::core::Index i = 0; i < nt; ++i) {
                out.at(i, j) = static_cast<Real>(functor.entry(targets.load(i), s));
            }
        }
    }
}

/// Generic coalesced single-matrix assembly engine (CPU + CUDA).
template <int BLOCK_SIZE = 128,
          typename TargetView, typename SourceView, typename Real, typename Functor>
    requires ReadableView<TargetView> && ReadableView<SourceView> &&
             PairwiseAssembleFunctor<Functor, Real>
void tiled_assemble(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<Real> out,
    Functor functor,
    tenuon::core::Backend backend,
    const tenuon::core::Stream& stream) {
    static_assert(BLOCK_SIZE > 0 && (BLOCK_SIZE % 32 == 0),
                  "BLOCK_SIZE must be a positive multiple of warp size 32");

    if (targets.size <= 0 || sources.size <= 0) {
        return;
    }

    const tenuon::core::Backend resolved = tenuon::core::resolve_backend(backend);
    if (resolved == tenuon::core::Backend::Cpu) {
        tiled_assemble_cpu(targets, sources, out, functor);
        return;
    }

#if TENUON_CUDA_ENABLED
    if (out.layout == tenuon::core::Layout::ColMajor) {
        const int grid = static_cast<int>((targets.size + BLOCK_SIZE - 1) / BLOCK_SIZE);
        detail::tiled_assemble_colmajor_kernel<TargetView, SourceView, Real, Functor, BLOCK_SIZE>
            <<<grid, BLOCK_SIZE, 0, stream.native_handle()>>>(targets, sources, out, functor);
    } else {
        const int grid = static_cast<int>((sources.size + BLOCK_SIZE - 1) / BLOCK_SIZE);
        detail::tiled_assemble_rowmajor_kernel<TargetView, SourceView, Real, Functor, BLOCK_SIZE>
            <<<grid, BLOCK_SIZE, 0, stream.native_handle()>>>(targets, sources, out, functor);
    }
    TENUON_CUDA_CHECK(cudaGetLastError());
#else
    (void)stream;
    throw std::runtime_error("tiled_assemble: CUDA backend requested, but CUDA is disabled");
#endif
}

/// Fused dual-matrix OpenMP CPU assembly mirror.
template <typename TargetView, typename SourceView, typename Real, typename Functor>
    requires ReadableView<TargetView> && ReadableView<SourceView> &&
             DualAssembleFunctor<Functor, Real>
void tiled_assemble_dual_cpu(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<Real> out_a,
    tenuon::core::MatrixView<Real> out_b,
    Functor functor) {
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0 || ns <= 0) {
        return;
    }

    const tenuon::core::Layout layout =
        (out_a.ptr != nullptr) ? out_a.layout : out_b.layout;

    if (layout == tenuon::core::Layout::RowMajor) {
        #pragma omp parallel for schedule(static)
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            const auto t = targets.load(i);
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                Real val_a = Real(0);
                Real val_b = Real(0);
                functor.entries(t, sources.load(j), val_a, val_b);
                if (out_a.ptr != nullptr) {
                    out_a.at(i, j) = val_a;
                }
                if (out_b.ptr != nullptr) {
                    out_b.at(i, j) = val_b;
                }
            }
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const auto s = sources.load(j);
            for (tenuon::core::Index i = 0; i < nt; ++i) {
                Real val_a = Real(0);
                Real val_b = Real(0);
                functor.entries(targets.load(i), s, val_a, val_b);
                if (out_a.ptr != nullptr) {
                    out_a.at(i, j) = val_a;
                }
                if (out_b.ptr != nullptr) {
                    out_b.at(i, j) = val_b;
                }
            }
        }
    }
}

/// Fused dual-matrix coalesced assembly engine (CPU + CUDA).
template <int BLOCK_SIZE = 128,
          typename TargetView, typename SourceView, typename Real, typename Functor>
    requires ReadableView<TargetView> && ReadableView<SourceView> &&
             DualAssembleFunctor<Functor, Real>
void tiled_assemble_dual(
    TargetView targets,
    SourceView sources,
    tenuon::core::MatrixView<Real> out_a,
    tenuon::core::MatrixView<Real> out_b,
    Functor functor,
    tenuon::core::Backend backend,
    const tenuon::core::Stream& stream) {
    static_assert(BLOCK_SIZE > 0 && (BLOCK_SIZE % 32 == 0),
                  "BLOCK_SIZE must be a positive multiple of warp size 32");

    if (targets.size <= 0 || sources.size <= 0) {
        return;
    }

    const tenuon::core::Backend resolved = tenuon::core::resolve_backend(backend);
    if (resolved == tenuon::core::Backend::Cpu) {
        tiled_assemble_dual_cpu(targets, sources, out_a, out_b, functor);
        return;
    }

#if TENUON_CUDA_ENABLED
    const tenuon::core::Layout layout =
        (out_a.ptr != nullptr) ? out_a.layout : out_b.layout;
    if (layout == tenuon::core::Layout::ColMajor) {
        const int grid = static_cast<int>((targets.size + BLOCK_SIZE - 1) / BLOCK_SIZE);
        detail::tiled_assemble_dual_colmajor_kernel<TargetView, SourceView, Real, Functor, BLOCK_SIZE>
            <<<grid, BLOCK_SIZE, 0, stream.native_handle()>>>(targets, sources, out_a, out_b, functor);
    } else {
        const int grid = static_cast<int>((sources.size + BLOCK_SIZE - 1) / BLOCK_SIZE);
        detail::tiled_assemble_dual_rowmajor_kernel<TargetView, SourceView, Real, Functor, BLOCK_SIZE>
            <<<grid, BLOCK_SIZE, 0, stream.native_handle()>>>(targets, sources, out_a, out_b, functor);
    }
    TENUON_CUDA_CHECK(cudaGetLastError());
#else
    (void)stream;
    throw std::runtime_error("tiled_assemble_dual: CUDA backend requested, but CUDA is disabled");
#endif
}

}  // namespace tenuon::interact
