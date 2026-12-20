// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

#include <cstddef>
#include <stdexcept>

#include "tenuon/core/config.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/interact/concepts.hpp"

namespace tenuon::interact {

namespace detail {

template <int BLOCK_SIZE, int TARGETS_PER_THREAD, int TILE_SIZE,
          typename TargetView, typename SourceView, typename OutputView, typename Functor>
void tiled_reduce_cuda(
    TargetView targets,
    SourceView sources,
    OutputView out,
    Functor functor,
    const tenuon::core::Stream& stream);

}  // namespace detail

#if TENUON_GPU_DEVICE_COMPILATION
namespace detail {

template <typename TargetView, typename SourceView, typename OutputView,
          typename Functor, int BLOCK_SIZE, int TARGETS_PER_THREAD, int TILE_SIZE>
__global__ void tiled_reduce_kernel(
    TargetView targets,
    SourceView sources,
    OutputView out,
    Functor functor) {
    using TargetT = typename Functor::target_type;
    using SourceT = typename Functor::source_type;
    using AccT = typename Functor::acc_type;

    __shared__ SourceT sh_src[TILE_SIZE];

    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index base_i =
        static_cast<tenuon::core::Index>(blockIdx.x * (BLOCK_SIZE * TARGETS_PER_THREAD) + threadIdx.x);

    TargetT reg_t[TARGETS_PER_THREAD];
    AccT reg_acc[TARGETS_PER_THREAD];
    bool valid[TARGETS_PER_THREAD];

    TENUON_UNROLL
    for (int k = 0; k < TARGETS_PER_THREAD; ++k) {
        const tenuon::core::Index idx = base_i + k * BLOCK_SIZE;
        valid[k] = (idx < nt);
        if (valid[k]) {
            reg_t[k] = targets.load(idx);
        }
        reg_acc[k] = functor.zero();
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

        for (tenuon::core::Index j = 0; j < tile_len; ++j) {
            const SourceT& s = sh_src[j];
            TENUON_UNROLL
            for (int k = 0; k < TARGETS_PER_THREAD; ++k) {
                if (valid[k]) {
                    functor.accumulate(reg_acc[k], reg_t[k], s);
                }
            }
        }
        __syncthreads();
    }

    TENUON_UNROLL
    for (int k = 0; k < TARGETS_PER_THREAD; ++k) {
        if (valid[k]) {
            const tenuon::core::Index idx = base_i + k * BLOCK_SIZE;
            out.store(idx, functor.finalize(reg_t[k], reg_acc[k]));
        }
    }
}

template <int BLOCK_SIZE, int TARGETS_PER_THREAD, int TILE_SIZE,
          typename TargetView, typename SourceView, typename OutputView, typename Functor>
void tiled_reduce_cuda(
    TargetView targets,
    SourceView sources,
    OutputView out,
    Functor functor,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "tiled_reduce");
    const int targets_per_block = BLOCK_SIZE * TARGETS_PER_THREAD;
    const int grid = static_cast<int>((targets.size + targets_per_block - 1) / targets_per_block);
    tiled_reduce_kernel<
        TargetView, SourceView, OutputView, Functor, BLOCK_SIZE, TARGETS_PER_THREAD, TILE_SIZE>
        <<<grid, BLOCK_SIZE, 0, stream.native_handle()>>>(targets, sources, out, functor);
    TENUON_GPU_CHECK(cudaGetLastError());
}

}  // namespace detail
#endif

/// Multi-threaded OpenMP CPU pairwise reduction mirror.
template <bool GuidedOmp = false,
          typename TargetView, typename SourceView, typename OutputView, typename Functor>
    requires ReadableView<TargetView> && ReadableView<SourceView> &&
             PairwiseReduceFunctor<Functor> &&
             WritableView<OutputView, typename Functor::output_type>
void tiled_reduce_cpu(
    TargetView targets,
    SourceView sources,
    OutputView out,
    Functor functor,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0) {
        return;
    }

    auto run_row = [&](tenuon::core::Index i) {
        const auto t = targets.load(i);
        auto acc = functor.zero();
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            functor.accumulate(acc, t, sources.load(j));
        }
        out.store(i, functor.finalize(t, acc));
    };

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
}

/// Generic pairwise reduction engine with decoupled BLOCK_SIZE and shared-memory TILE_SIZE.
/// Requires a concrete Backend (Cpu or Cuda) matching the pointers held in the views.
template <int BLOCK_SIZE = 128, int TARGETS_PER_THREAD = 1, int TILE_SIZE = BLOCK_SIZE,
          bool GuidedOmp = false,
          typename TargetView, typename SourceView, typename OutputView, typename Functor>
    requires ReadableView<TargetView> && ReadableView<SourceView> &&
             PairwiseReduceFunctor<Functor> &&
             WritableView<OutputView, typename Functor::output_type>
void tiled_reduce(
    TargetView targets,
    SourceView sources,
    OutputView out,
    Functor functor,
    tenuon::core::Backend backend,
    const tenuon::core::Stream& stream,
    int num_threads = 0) {
    static_assert(BLOCK_SIZE > 0 && (BLOCK_SIZE % 32 == 0),
                  "BLOCK_SIZE must be a positive multiple of warp size 32");
    static_assert(TILE_SIZE > 0, "TILE_SIZE must be positive");
    static_assert(TARGETS_PER_THREAD == 1 || TARGETS_PER_THREAD == 2 || TARGETS_PER_THREAD == 4,
                  "TARGETS_PER_THREAD must be 1, 2, or 4");

    tenuon::core::require_concrete_backend(backend, "tiled_reduce");
    if (targets.size <= 0) {
        return;
    }

    if (backend == tenuon::core::Backend::Cpu) {
        tiled_reduce_cpu<GuidedOmp>(targets, sources, out, functor, num_threads);
        return;
    }

#if TENUON_GPU_ENABLED
    detail::tiled_reduce_cuda<BLOCK_SIZE, TARGETS_PER_THREAD, TILE_SIZE>(
        targets, sources, out, functor, stream);
#else
    (void)stream;
    throw std::runtime_error("tiled_reduce: CUDA backend requested, but CUDA is disabled");
#endif
}

}  // namespace tenuon::interact
