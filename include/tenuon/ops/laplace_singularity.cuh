// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Domain-neutral 3D line-singularity Laplace evaluation operator.
//
// Computes the vector field at target points induced by point monopole and
// dipole singularities distributed along a line:
//
//   u[i] = (1 / (4 * pi)) * sum_{j=0}^{N_s-1}
//          (1 / r^3) * ((monopole[j] - 3 * dot(r, dipole[j]) / r^2) * r + dipole[j])
//
// where r = targets[i] - sources[j] and r^2 = dot(r, r).
//
// References:
//   - J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed., Cambridge
//     University Press, 2001, chapter 3 (3D point source and doublet potentials).
//   - O. D. Kellogg, Foundations of Potential Theory, Springer, 1929.

#if !defined(__CUDACC__) && !defined(__HIPCC__)
#include <atomic>
#endif
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include "tenuon/core/config.hpp"
#include "tenuon/core/cpu_pool.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/ops/cpu_tile_utils.hpp"

namespace tenuon::ops {

namespace detail {

template <typename Real>
TENUON_HD TENUON_FORCEINLINE constexpr Real laplace_singularity_inv_4pi() noexcept {
    return Real(0.07957747154594766788444188168626);
}

#if TENUON_GPU_DEVICE_COMPILATION

template <typename Real, int kTile = 128>
__global__ void laplace_line_singularity_eval_kernel(
    const Real* __restrict__ targets,
    tenuon::core::Index n_t,
    const Real* __restrict__ sources,
    const Real* __restrict__ monopole,
    const Real* __restrict__ dipole,
    tenuon::core::Index n_s,
    Real* __restrict__ out) {
    using M = tenuon::core::Math<Real>;

    __shared__ Real s_x[kTile];
    __shared__ Real s_y[kTile];
    __shared__ Real s_z[kTile];
    __shared__ Real s_m[kTile];
    __shared__ Real s_dx[kTile];
    __shared__ Real s_dy[kTile];
    __shared__ Real s_dz[kTile];

    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x) * static_cast<tenuon::core::Index>(kTile) +
        static_cast<tenuon::core::Index>(threadIdx.x);
    const bool valid_target = (i < n_t);

    Real tx = Real(0);
    Real ty = Real(0);
    Real tz = Real(0);
    if (valid_target) {
        const std::size_t ti = static_cast<std::size_t>(i) * 3U;
        tx = targets[ti + 0U];
        ty = targets[ti + 1U];
        tz = targets[ti + 2U];
    }

    Real ux = Real(0);
    Real uy = Real(0);
    Real uz = Real(0);
    bool hit_zero = false;

    for (tenuon::core::Index base = 0; base < n_s; base += static_cast<tenuon::core::Index>(kTile)) {
        const tenuon::core::Index load_idx = base + static_cast<tenuon::core::Index>(threadIdx.x);
        if (load_idx < n_s) {
            const std::size_t si = static_cast<std::size_t>(load_idx) * 3U;
            s_x[threadIdx.x] = sources[si + 0U];
            s_y[threadIdx.x] = sources[si + 1U];
            s_z[threadIdx.x] = sources[si + 2U];
            s_m[threadIdx.x] = monopole[load_idx];
            s_dx[threadIdx.x] = dipole[si + 0U];
            s_dy[threadIdx.x] = dipole[si + 1U];
            s_dz[threadIdx.x] = dipole[si + 2U];
        }
        __syncthreads();

        if (valid_target) {
            const tenuon::core::Index rem = n_s - base;
            const int count = (rem < static_cast<tenuon::core::Index>(kTile))
                                  ? static_cast<int>(rem)
                                  : kTile;
            for (int k = 0; k < count; ++k) {
                const Real rx = tx - s_x[k];
                const Real ry = ty - s_y[k];
                const Real rz = tz - s_z[k];
                const Real r2 = rx * rx + ry * ry + rz * rz;
                if (r2 == Real(0)) {
                    hit_zero = true;
                } else {
                    const Real inv_r2 = Real(1) / r2;
                    const Real inv_r = Real(1) / M::sqrt(r2);
                    const Real inv_r3 = inv_r2 * inv_r;
                    const Real dx = s_dx[k];
                    const Real dy = s_dy[k];
                    const Real dz = s_dz[k];
                    const Real dot_rd = rx * dx + ry * dy + rz * dz;
                    const Real radial = s_m[k] - Real(3) * dot_rd * inv_r2;
                    ux += (radial * rx + dx) * inv_r3;
                    uy += (radial * ry + dy) * inv_r3;
                    uz += (radial * rz + dz) * inv_r3;
                }
            }
        }
        __syncthreads();
    }

    if (valid_target) {
        const std::size_t oi = static_cast<std::size_t>(i) * 3U;
        if (hit_zero) {
            const Real qnan = std::numeric_limits<Real>::quiet_NaN();
            out[oi + 0U] = qnan;
            out[oi + 1U] = qnan;
            out[oi + 2U] = qnan;
        } else {
            const Real inv_4pi = laplace_singularity_inv_4pi<Real>();
            out[oi + 0U] = ux * inv_4pi;
            out[oi + 1U] = uy * inv_4pi;
            out[oi + 2U] = uz * inv_4pi;
        }
    }
}

/// Source-split kernel: LANES threads share the sources of one target and
/// combine their partial sums in lane order (deterministic). Used while the
/// target count alone cannot fill the device.
template <typename Real, int BLOCK, int LANES>
__global__ void __launch_bounds__(BLOCK) laplace_line_singularity_split_kernel(
    const Real* __restrict__ targets,
    tenuon::core::Index n_t,
    const Real* __restrict__ sources,
    const Real* __restrict__ monopole,
    const Real* __restrict__ dipole,
    tenuon::core::Index n_s,
    Real* __restrict__ out) {
    using M = tenuon::core::Math<Real>;
    constexpr int kGroups = BLOCK / LANES;
    __shared__ Real sh[kGroups][LANES][3];
    __shared__ int sh_zero[kGroups];
    const int group = static_cast<int>(threadIdx.x) / LANES;
    const int lane = static_cast<int>(threadIdx.x) % LANES;
    const tenuon::core::Index i = static_cast<tenuon::core::Index>(blockIdx.x) * kGroups + group;
    const bool valid = (i < n_t);
    if (lane == 0) {
        sh_zero[group] = 0;
    }
    __syncthreads();
    Real ux = Real(0);
    Real uy = Real(0);
    Real uz = Real(0);
    if (valid) {
        const std::size_t ti = static_cast<std::size_t>(i) * 3U;
        const Real tx = targets[ti + 0U];
        const Real ty = targets[ti + 1U];
        const Real tz = targets[ti + 2U];
        bool hit_zero = false;
        for (tenuon::core::Index k = lane; k < n_s; k += LANES) {
            const std::size_t si = static_cast<std::size_t>(k) * 3U;
            const Real rx = tx - sources[si + 0U];
            const Real ry = ty - sources[si + 1U];
            const Real rz = tz - sources[si + 2U];
            const Real r2 = rx * rx + ry * ry + rz * rz;
            if (r2 == Real(0)) {
                hit_zero = true;
            } else {
                const Real inv_r = Real(1) / M::sqrt(r2);
                const Real inv_r2 = inv_r * inv_r;
                const Real inv_r3 = inv_r2 * inv_r;
                const Real dx = dipole[si + 0U];
                const Real dy = dipole[si + 1U];
                const Real dz = dipole[si + 2U];
                const Real dot_rd = rx * dx + ry * dy + rz * dz;
                const Real radial = monopole[k] - Real(3) * dot_rd * inv_r2;
                ux += (radial * rx + dx) * inv_r3;
                uy += (radial * ry + dy) * inv_r3;
                uz += (radial * rz + dz) * inv_r3;
            }
        }
        if (hit_zero) {
            sh_zero[group] = 1;
        }
    }
    sh[group][lane][0] = ux;
    sh[group][lane][1] = uy;
    sh[group][lane][2] = uz;
    __syncthreads();
    if (valid && lane < 3) {
        Real total = sh[group][0][lane];
        for (int q = 1; q < LANES; ++q) {
            total += sh[group][q][lane];
        }
        const std::size_t oi = static_cast<std::size_t>(i) * 3U + static_cast<std::size_t>(lane);
        out[oi] = (sh_zero[group] != 0) ? std::numeric_limits<Real>::quiet_NaN()
                                        : total * laplace_singularity_inv_4pi<Real>();
    }
}

#endif

}  // namespace detail

}  // namespace tenuon::ops

#if TENUON_ROCM_ENABLED && TENUON_GPU_DEVICE_COMPILATION
#include "tenuon/ops/laplace_singularity_rocm.cuh"
#endif

namespace tenuon::ops {

#if !defined(__CUDACC__) && !defined(__HIPCC__)

/// Scalar C++20/CpuPool evaluation of 3D line-singularity monopole and dipole sums.
/// Throws std::invalid_argument after the parallel loop if any pair has r^2 == 0.
template <typename Real>
inline void laplace_line_singularity_eval_cpu(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* sources,
    const Real* monopole,
    const Real* dipole,
    tenuon::core::Index n_s,
    Real* out,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    if (n_t <= 0) {
        return;
    }
    if (n_s <= 0) {
        const std::size_t total = static_cast<std::size_t>(n_t) * 3U;
        for (std::size_t idx = 0; idx < total; ++idx) {
            out[idx] = Real(0);
        }
        return;
    }

    constexpr std::int64_t kMinSerialPairs = 4096;
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(n_t) * static_cast<std::int64_t>(n_s);
    const bool run_par = detail::should_run_parallel(num_threads, total_pairs, kMinSerialPairs);
    const int eff_threads = detail::effective_tile_threads(num_threads);
    const tenuon::core::Index tile = detail::choose_simd_target_tile(n_t, eff_threads, 4, 4, 32);
    const tenuon::core::Index n_tiles = (n_t + tile - 1) / tile;
    const Real inv_4pi = detail::laplace_singularity_inv_4pi<Real>();

    std::atomic<int> singular{0};

    detail::run_parallel_tiles(n_tiles, run_par, num_threads, [&](tenuon::core::Index t_idx) {
        const tenuon::core::Index i_begin = t_idx * tile;
        const tenuon::core::Index i_end = (i_begin + tile < n_t) ? (i_begin + tile) : n_t;
        for (tenuon::core::Index i = i_begin; i < i_end; ++i) {
            const std::size_t ti = static_cast<std::size_t>(i) * 3U;
            const Real tx = targets[ti + 0U];
            const Real ty = targets[ti + 1U];
            const Real tz = targets[ti + 2U];

            Real ux = Real(0);
            Real uy = Real(0);
            Real uz = Real(0);
            for (tenuon::core::Index j = 0; j < n_s; ++j) {
                const std::size_t si = static_cast<std::size_t>(j) * 3U;
                const Real rx = tx - sources[si + 0U];
                const Real ry = ty - sources[si + 1U];
                const Real rz = tz - sources[si + 2U];
                const Real r2 = rx * rx + ry * ry + rz * rz;
                if (r2 == Real(0)) {
                    singular.store(1, std::memory_order_relaxed);
                    continue;
                }
                const Real inv_r2 = Real(1) / r2;
                const Real inv_r = Real(1) / std::sqrt(r2);
                const Real inv_r3 = inv_r2 * inv_r;
                const Real dx = dipole[si + 0U];
                const Real dy = dipole[si + 1U];
                const Real dz = dipole[si + 2U];
                const Real dot_rd = rx * dx + ry * dy + rz * dz;
                const Real radial = monopole[j] - Real(3) * dot_rd * inv_r2;
                ux += (radial * rx + dx) * inv_r3;
                uy += (radial * ry + dy) * inv_r3;
                uz += (radial * rz + dz) * inv_r3;
            }
            out[ti + 0U] = ux * inv_4pi;
            out[ti + 1U] = uy * inv_4pi;
            out[ti + 2U] = uz * inv_4pi;
        }
    });

    if (singular.load(std::memory_order_relaxed) != 0) {
        throw std::invalid_argument("Target point coincides with a singularity");
    }
}

#endif

#if TENUON_GPU_DEVICE_COMPILATION

/// Shared-memory-tiled CUDA evaluation of 3D line-singularity monopole and dipole sums.
/// Accumulates quiet NaN if any target-source pair has r^2 == 0 (no host sync).
template <typename Real>
inline void laplace_line_singularity_eval_cuda(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* sources,
    const Real* monopole,
    const Real* dipole,
    tenuon::core::Index n_s,
    Real* out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "laplace_line_singularity_eval_cuda");
    if (n_t <= 0) {
        return;
    }
#if TENUON_ROCM_ENABLED
    detail::launch_line_singularity(targets, n_t, sources, monopole, dipole, n_s, out, stream);
#else
    constexpr int kTile = 128;
    const std::int64_t sm_count = tenuon::core::current_device_sm_count();
    if (static_cast<std::int64_t>(n_t) < 256 * sm_count) {
        if (static_cast<std::int64_t>(n_t) < 8 * sm_count && n_s >= kTile) {
            detail::laplace_line_singularity_split_kernel<Real, kTile, kTile>
                <<<static_cast<unsigned int>(n_t), kTile, 0, stream.native_handle()>>>(
                    targets, n_t, sources, monopole, dipole, n_s, out);
        } else {
            detail::laplace_line_singularity_split_kernel<Real, kTile, 32>
                <<<static_cast<unsigned int>((n_t + 3) / 4), kTile, 0, stream.native_handle()>>>(
                    targets, n_t, sources, monopole, dipole, n_s, out);
        }
        TENUON_GPU_CHECK(cudaGetLastError());
        return;
    }
    const unsigned int grid =
        static_cast<unsigned int>((n_t + static_cast<tenuon::core::Index>(kTile) - 1) /
                                  static_cast<tenuon::core::Index>(kTile));
    detail::laplace_line_singularity_eval_kernel<Real, kTile>
        <<<grid, kTile, 0, stream.native_handle()>>>(
            targets, n_t, sources, monopole, dipole, n_s, out);
    TENUON_GPU_CHECK(cudaGetLastError());
#endif
}

#endif

}  // namespace tenuon::ops
