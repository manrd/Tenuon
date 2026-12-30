// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/laplace_singularity_avx2.hpp"

#include "tenuon/ops/cpu_tile_utils.hpp"
#include "tenuon/ops/laplace_singularity.cuh"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#ifndef TENUON_HAVE_AVX2_DISPATCH
#define TENUON_HAVE_AVX2_DISPATCH 0
#endif

#if TENUON_HAVE_AVX2_DISPATCH
#include <immintrin.h>
#endif

namespace tenuon::ops::detail {

#if TENUON_HAVE_AVX2_DISPATCH

void laplace_line_singularity_eval_cpu_avx2(
    const double* targets,
    tenuon::core::Index n_t,
    const double* sources,
    const double* monopole,
    const double* dipole,
    tenuon::core::Index n_s,
    double* out,
    int num_threads) {
    tenuon::core::validate_num_threads(num_threads);
    if (n_t <= 0) {
        return;
    }
    if (n_s <= 0) {
        const std::size_t total = static_cast<std::size_t>(n_t) * 3U;
        for (std::size_t idx = 0; idx < total; ++idx) {
            out[idx] = 0.0;
        }
        return;
    }

    constexpr std::int64_t kMinSerialPairs = 4096;
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(n_t) * static_cast<std::int64_t>(n_s);
    const bool run_par = should_run_parallel(num_threads, total_pairs, kMinSerialPairs);
    const int eff_threads = effective_tile_threads(num_threads);
    const tenuon::core::Index tile = choose_simd_target_tile(n_t, eff_threads, 4, 4, 32);
    const tenuon::core::Index n_tiles = (n_t + tile - 1) / tile;
    constexpr double kInv4Pi = laplace_singularity_inv_4pi<double>();

    std::atomic<int> singular{0};

    run_parallel_tiles(n_tiles, run_par, num_threads, [&](tenuon::core::Index t_idx) {
        const tenuon::core::Index i_begin = t_idx * tile;
        const tenuon::core::Index i_end = (i_begin + tile < n_t) ? (i_begin + tile) : n_t;

        const __m256d zero = _mm256_setzero_pd();
        const __m256d one = _mm256_set1_pd(1.0);
        const __m256d neg_three = _mm256_set1_pd(-3.0);

        tenuon::core::Index i = i_begin;
        for (; i + 4 <= i_end; i += 4) {
            const std::size_t t0 = static_cast<std::size_t>(i) * 3U;
            const __m256d tx = _mm256_set_pd(
                targets[t0 + 9U], targets[t0 + 6U], targets[t0 + 3U], targets[t0 + 0U]);
            const __m256d ty = _mm256_set_pd(
                targets[t0 + 10U], targets[t0 + 7U], targets[t0 + 4U], targets[t0 + 1U]);
            const __m256d tz = _mm256_set_pd(
                targets[t0 + 11U], targets[t0 + 8U], targets[t0 + 5U], targets[t0 + 2U]);

            __m256d ux = zero;
            __m256d uy = zero;
            __m256d uz = zero;

            for (tenuon::core::Index j = 0; j < n_s; ++j) {
                const std::size_t si = static_cast<std::size_t>(j) * 3U;
                const __m256d rx = _mm256_sub_pd(tx, _mm256_set1_pd(sources[si + 0U]));
                const __m256d ry = _mm256_sub_pd(ty, _mm256_set1_pd(sources[si + 1U]));
                const __m256d rz = _mm256_sub_pd(tz, _mm256_set1_pd(sources[si + 2U]));
                const __m256d r2 = _mm256_fmadd_pd(
                    rz, rz, _mm256_fmadd_pd(ry, ry, _mm256_mul_pd(rx, rx)));

                const __m256d m_zero = _mm256_cmp_pd(r2, zero, _CMP_EQ_OQ);
                if (_mm256_movemask_pd(m_zero) != 0) {
                    singular.store(1, std::memory_order_relaxed);
                }
                const __m256d r2_safe = _mm256_blendv_pd(r2, one, m_zero);
                const __m256d inv_r2 = _mm256_div_pd(one, r2_safe);
                const __m256d inv_r = _mm256_div_pd(one, _mm256_sqrt_pd(r2_safe));
                const __m256d inv_r3 = _mm256_mul_pd(inv_r2, inv_r);

                const __m256d dx = _mm256_set1_pd(dipole[si + 0U]);
                const __m256d dy = _mm256_set1_pd(dipole[si + 1U]);
                const __m256d dz = _mm256_set1_pd(dipole[si + 2U]);
                const __m256d dot_rd = _mm256_fmadd_pd(
                    rz, dz, _mm256_fmadd_pd(ry, dy, _mm256_mul_pd(rx, dx)));
                const __m256d radial = _mm256_fmadd_pd(
                    neg_three, _mm256_mul_pd(dot_rd, inv_r2), _mm256_set1_pd(monopole[j]));

                ux = _mm256_fmadd_pd(_mm256_fmadd_pd(radial, rx, dx), inv_r3, ux);
                uy = _mm256_fmadd_pd(_mm256_fmadd_pd(radial, ry, dy), inv_r3, uy);
                uz = _mm256_fmadd_pd(_mm256_fmadd_pd(radial, rz, dz), inv_r3, uz);
            }

            alignas(32) double bx[4];
            alignas(32) double by[4];
            alignas(32) double bz[4];
            _mm256_store_pd(bx, ux);
            _mm256_store_pd(by, uy);
            _mm256_store_pd(bz, uz);
            for (int lane = 0; lane < 4; ++lane) {
                const std::size_t oi = t0 + static_cast<std::size_t>(lane) * 3U;
                out[oi + 0U] = bx[lane] * kInv4Pi;
                out[oi + 1U] = by[lane] * kInv4Pi;
                out[oi + 2U] = bz[lane] * kInv4Pi;
            }
        }

        // Scalar tail for remaining < 4 targets.
        for (; i < i_end; ++i) {
            const std::size_t ti = static_cast<std::size_t>(i) * 3U;
            const double tx = targets[ti + 0U];
            const double ty = targets[ti + 1U];
            const double tz = targets[ti + 2U];

            double ux = 0.0;
            double uy = 0.0;
            double uz = 0.0;
            for (tenuon::core::Index j = 0; j < n_s; ++j) {
                const std::size_t si = static_cast<std::size_t>(j) * 3U;
                const double rx = tx - sources[si + 0U];
                const double ry = ty - sources[si + 1U];
                const double rz = tz - sources[si + 2U];
                const double r2 = rx * rx + ry * ry + rz * rz;
                if (r2 == 0.0) {
                    singular.store(1, std::memory_order_relaxed);
                    continue;
                }
                const double inv_r2 = 1.0 / r2;
                const double inv_r = 1.0 / std::sqrt(r2);
                const double inv_r3 = inv_r2 * inv_r;
                const double dx = dipole[si + 0U];
                const double dy = dipole[si + 1U];
                const double dz = dipole[si + 2U];
                const double dot_rd = rx * dx + ry * dy + rz * dz;
                const double radial = monopole[j] - 3.0 * dot_rd * inv_r2;
                ux += (radial * rx + dx) * inv_r3;
                uy += (radial * ry + dy) * inv_r3;
                uz += (radial * rz + dz) * inv_r3;
            }
            out[ti + 0U] = ux * kInv4Pi;
            out[ti + 1U] = uy * kInv4Pi;
            out[ti + 2U] = uz * kInv4Pi;
        }
    });

    if (singular.load(std::memory_order_relaxed) != 0) {
        throw std::invalid_argument("Target point coincides with a singularity");
    }
}

#else

void laplace_line_singularity_eval_cpu_avx2(
    const double* targets,
    tenuon::core::Index n_t,
    const double* sources,
    const double* monopole,
    const double* dipole,
    tenuon::core::Index n_s,
    double* out,
    int num_threads) {
    laplace_line_singularity_eval_cpu<double>(
        targets, n_t, sources, monopole, dipole, n_s, out, num_threads);
}

#endif

}  // namespace tenuon::ops::detail
