#pragma once

#include <cstddef>
#include <stdexcept>

#include "tenuon/core/config.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/interact/concepts.hpp"

namespace tenuon::interact {

#if TENUON_CUDA_ENABLED
namespace detail {

template <typename TargetView, typename SourceView, typename OutputView,
          typename Functor, int BLOCK_SIZE, int TARGETS_PER_THREAD>
__global__ void tiled_reduce_kernel(
    TargetView targets,
    SourceView sources,
    OutputView out,
    Functor functor) {
    using TargetT = typename Functor::target_type;
    using SourceT = typename Functor::source_type;
    using AccT = typename Functor::acc_type;

    __shared__ SourceT sh_src[BLOCK_SIZE];

    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index base_i =
        static_cast<tenuon::core::Index>(blockIdx.x * (BLOCK_SIZE * TARGETS_PER_THREAD) + threadIdx.x);

    TargetT reg_t[TARGETS_PER_THREAD];
    AccT reg_acc[TARGETS_PER_THREAD];
    bool valid[TARGETS_PER_THREAD];

    #pragma unroll
    for (int k = 0; k < TARGETS_PER_THREAD; ++k) {
        const tenuon::core::Index idx = base_i + k * BLOCK_SIZE;
        valid[k] = (idx < nt);
        if (valid[k]) {
            reg_t[k] = targets.load(idx);
        }
        reg_acc[k] = functor.zero();
    }

    for (tenuon::core::Index tile = 0; tile < ns; tile += BLOCK_SIZE) {
        const tenuon::core::Index sj = tile + static_cast<tenuon::core::Index>(threadIdx.x);
        if (sj < ns) {
            sh_src[threadIdx.x] = sources.load(sj);
        }
        __syncthreads();

        const tenuon::core::Index tile_len =
            (tile + BLOCK_SIZE <= ns) ? BLOCK_SIZE : (ns - tile);

        for (tenuon::core::Index j = 0; j < tile_len; ++j) {
            const SourceT s = sh_src[j];
            #pragma unroll
            for (int k = 0; k < TARGETS_PER_THREAD; ++k) {
                if (valid[k]) {
                    functor.accumulate(reg_acc[k], reg_t[k], s);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int k = 0; k < TARGETS_PER_THREAD; ++k) {
        if (valid[k]) {
            const tenuon::core::Index idx = base_i + k * BLOCK_SIZE;
            out.store(idx, functor.finalize(reg_t[k], reg_acc[k]));
        }
    }
}

}  // namespace detail
#endif

/// Multi-threaded OpenMP CPU pairwise reduction mirror.
template <typename TargetView, typename SourceView, typename OutputView, typename Functor>
    requires ReadableView<TargetView> && ReadableView<SourceView> &&
             PairwiseReduceFunctor<Functor> &&
             WritableView<OutputView, typename Functor::output_type>
void tiled_reduce_cpu(
    TargetView targets,
    SourceView sources,
    OutputView out,
    Functor functor) {
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0) {
        return;
    }

    #pragma omp parallel for schedule(static)
    for (tenuon::core::Index i = 0; i < nt; ++i) {
        const auto t = targets.load(i);
        auto acc = functor.zero();
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            functor.accumulate(acc, t, sources.load(j));
        }
        out.store(i, functor.finalize(t, acc));
    }
}

/// Generic pairwise reduction engine with compile-time tile and register-blocking parameters.
template <int BLOCK_SIZE = 128, int TARGETS_PER_THREAD = 1,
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
    const tenuon::core::Stream& stream) {
    static_assert(BLOCK_SIZE > 0 && (BLOCK_SIZE % 32 == 0),
                  "BLOCK_SIZE must be a positive multiple of warp size 32");
    static_assert(TARGETS_PER_THREAD == 1 || TARGETS_PER_THREAD == 2 || TARGETS_PER_THREAD == 4,
                  "TARGETS_PER_THREAD must be 1, 2, or 4");

    const tenuon::core::Backend resolved = tenuon::core::resolve_backend(backend);
    if (targets.size <= 0) {
        return;
    }

    if (resolved == tenuon::core::Backend::Cpu) {
        tiled_reduce_cpu(targets, sources, out, functor);
        return;
    }

#if TENUON_CUDA_ENABLED
    const int targets_per_block = BLOCK_SIZE * TARGETS_PER_THREAD;
    const int grid = static_cast<int>((targets.size + targets_per_block - 1) / targets_per_block);
    detail::tiled_reduce_kernel<TargetView, SourceView, OutputView, Functor, BLOCK_SIZE, TARGETS_PER_THREAD>
        <<<grid, BLOCK_SIZE, 0, stream.native_handle()>>>(targets, sources, out, functor);
    TENUON_CUDA_CHECK(cudaGetLastError());
#else
    (void)stream;
    throw std::runtime_error("tiled_reduce: CUDA backend requested, but CUDA is disabled");
#endif
}

}  // namespace tenuon::interact
