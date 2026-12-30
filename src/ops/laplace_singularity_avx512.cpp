// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/laplace_singularity_avx512.hpp"

#include "tenuon/ops/cpu_tile_utils.hpp"
#include "tenuon/ops/laplace_singularity.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#ifndef TENUON_HAVE_AVX512_DISPATCH
#define TENUON_HAVE_AVX512_DISPATCH 0
#endif

#if TENUON_HAVE_AVX512_DISPATCH
#include <immintrin.h>
#endif

namespace tenuon::ops::detail {

#if TENUON_HAVE_AVX512_DISPATCH

void laplace_line_singularity_eval_cpu_avx512(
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
    const tenuon::core::Index n_blocks =
        static_cast<tenuon::core::Index>(std::max(1, eff_threads) * 4);
    const tenuon::core::Index raw_tile = (n_t + n_blocks - 1) / n_blocks;
    const tenuon::core::Index tile = std::clamp(
        ((raw_tile + 7) / 8) * 8,
        static_cast<tenuon::core::Index>(8),
        static_cast<tenuon::core::Index>(32));
    const tenuon::core::Index n_tiles = (n_t + tile - 1) / tile;
    constexpr double kInv4Pi = laplace_singularity_inv_4pi<double>();

    std::atomic<int> singular{0};

    run_parallel_tiles(n_tiles, run_par, num_threads, [&](tenuon::core::Index t_idx) {
        const tenuon::core::Index i_begin = t_idx * tile;
        const tenuon::core::Index i_end = (i_begin + tile < n_t) ? (i_begin + tile) : n_t;

        const __m512d zero = _mm512_setzero_pd();
        const __m512d one = _mm512_set1_pd(1.0);
        const __m512d neg_three = _mm512_set1_pd(-3.0);

        tenuon::core::Index i = i_begin;
        for (; i + 8 <= i_end; i += 8) {
            const std::size_t t0 = static_cast<std::size_t>(i) * 3U;
            alignas(64) double ptx[8];
            alignas(64) double pty[8];
            alignas(64) double ptz[8];
            for (int lane = 0; lane < 8; ++lane) {
                const std::size_t ti = t0 + static_cast<std::size_t>(lane) * 3U;
                ptx[lane] = targets[ti + 0U];
                pty[lane] = targets[ti + 1U];
                ptz[lane] = targets[ti + 2U];
            }
            const __m512d tx = _mm512_load_pd(ptx);
            const __m512d ty = _mm512_load_pd(pty);
            const __m512d tz = _mm512_load_pd(ptz);

            __m512d ux = zero;
            __m512d uy = zero;
            __m512d uz = zero;

            for (tenuon::core::Index j = 0; j < n_s; ++j) {
                const std::size_t si = static_cast<std::size_t>(j) * 3U;
                const __m512d rx = _mm512_sub_pd(tx, _mm512_set1_pd(sources[si + 0U]));
                const __m512d ry = _mm512_sub_pd(ty, _mm512_set1_pd(sources[si + 1U]));
                const __m512d rz = _mm512_sub_pd(tz, _mm512_set1_pd(sources[si + 2U]));
                const __m512d r2 = _mm512_fmadd_pd(
                    rz, rz, _mm512_fmadd_pd(ry, ry, _mm512_mul_pd(rx, rx)));

                const __mmask8 m_zero = _mm512_cmp_pd_mask(r2, zero, _CMP_EQ_OQ);
                if (m_zero != 0U) {
                    singular.store(1, std::memory_order_relaxed);
                }
                const __m512d r2_safe = _mm512_mask_blend_pd(m_zero, r2, one);
                const __m512d inv_r2 = _mm512_div_pd(one, r2_safe);
                const __m512d inv_r = _mm512_div_pd(one, _mm512_sqrt_pd(r2_safe));
                const __m512d inv_r3 = _mm512_mul_pd(inv_r2, inv_r);

                const __m512d dx = _mm512_set1_pd(dipole[si + 0U]);
                const __m512d dy = _mm512_set1_pd(dipole[si + 1U]);
                const __m512d dz = _mm512_set1_pd(dipole[si + 2U]);
                const __m512d dot_rd = _mm512_fmadd_pd(
                    rz, dz, _mm512_fmadd_pd(ry, dy, _mm512_mul_pd(rx, dx)));
                const __m512d radial = _mm512_fmadd_pd(
                    neg_three, _mm512_mul_pd(dot_rd, inv_r2), _mm512_set1_pd(monopole[j]));

                ux = _mm512_fmadd_pd(_mm512_fmadd_pd(radial, rx, dx), inv_r3, ux);
                uy = _mm512_fmadd_pd(_mm512_fmadd_pd(radial, ry, dy), inv_r3, uy);
                uz = _mm512_fmadd_pd(_mm512_fmadd_pd(radial, rz, dz), inv_r3, uz);
            }

            alignas(64) double bx[8];
            alignas(64) double by[8];
            alignas(64) double bz[8];
            _mm512_store_pd(bx, ux);
            _mm512_store_pd(by, uy);
            _mm512_store_pd(bz, uz);
            for (int lane = 0; lane < 8; ++lane) {
                const std::size_t oi = t0 + static_cast<std::size_t>(lane) * 3U;
                out[oi + 0U] = bx[lane] * kInv4Pi;
                out[oi + 1U] = by[lane] * kInv4Pi;
                out[oi + 2U] = bz[lane] * kInv4Pi;
            }
        }

        // Masked 8-wide tail for remaining 1..7 targets.
        if (i < i_end) {
            const int rem = static_cast<int>(i_end - i);
            const __mmask8 tail_mask = static_cast<__mmask8>((1U << rem) - 1U);
            const std::size_t t0 = static_cast<std::size_t>(i) * 3U;
            alignas(64) double ptx[8] = {};
            alignas(64) double pty[8] = {};
            alignas(64) double ptz[8] = {};
            for (int lane = 0; lane < rem; ++lane) {
                const std::size_t ti = t0 + static_cast<std::size_t>(lane) * 3U;
                ptx[lane] = targets[ti + 0U];
                pty[lane] = targets[ti + 1U];
                ptz[lane] = targets[ti + 2U];
            }
            const __m512d tx = _mm512_load_pd(ptx);
            const __m512d ty = _mm512_load_pd(pty);
            const __m512d tz = _mm512_load_pd(ptz);

            __m512d ux = zero;
            __m512d uy = zero;
            __m512d uz = zero;

            for (tenuon::core::Index j = 0; j < n_s; ++j) {
                const std::size_t si = static_cast<std::size_t>(j) * 3U;
                const __m512d rx = _mm512_sub_pd(tx, _mm512_set1_pd(sources[si + 0U]));
                const __m512d ry = _mm512_sub_pd(ty, _mm512_set1_pd(sources[si + 1U]));
                const __m512d rz = _mm512_sub_pd(tz, _mm512_set1_pd(sources[si + 2U]));
                const __m512d r2 = _mm512_fmadd_pd(
                    rz, rz, _mm512_fmadd_pd(ry, ry, _mm512_mul_pd(rx, rx)));

                const __mmask8 m_zero_raw = _mm512_cmp_pd_mask(r2, zero, _CMP_EQ_OQ);
                if (static_cast<__mmask8>(m_zero_raw & tail_mask) != 0U) {
                    singular.store(1, std::memory_order_relaxed);
                }
                const __m512d r2_safe = _mm512_mask_blend_pd(m_zero_raw, r2, one);
                const __m512d inv_r2 = _mm512_div_pd(one, r2_safe);
                const __m512d inv_r = _mm512_div_pd(one, _mm512_sqrt_pd(r2_safe));
                const __m512d inv_r3 = _mm512_mul_pd(inv_r2, inv_r);

                const __m512d dx = _mm512_set1_pd(dipole[si + 0U]);
                const __m512d dy = _mm512_set1_pd(dipole[si + 1U]);
                const __m512d dz = _mm512_set1_pd(dipole[si + 2U]);
                const __m512d dot_rd = _mm512_fmadd_pd(
                    rz, dz, _mm512_fmadd_pd(ry, dy, _mm512_mul_pd(rx, dx)));
                const __m512d radial = _mm512_fmadd_pd(
                    neg_three, _mm512_mul_pd(dot_rd, inv_r2), _mm512_set1_pd(monopole[j]));

                ux = _mm512_fmadd_pd(_mm512_fmadd_pd(radial, rx, dx), inv_r3, ux);
                uy = _mm512_fmadd_pd(_mm512_fmadd_pd(radial, ry, dy), inv_r3, uy);
                uz = _mm512_fmadd_pd(_mm512_fmadd_pd(radial, rz, dz), inv_r3, uz);
            }

            alignas(64) double bx[8];
            alignas(64) double by[8];
            alignas(64) double bz[8];
            _mm512_store_pd(bx, ux);
            _mm512_store_pd(by, uy);
            _mm512_store_pd(bz, uz);
            for (int lane = 0; lane < rem; ++lane) {
                const std::size_t oi = t0 + static_cast<std::size_t>(lane) * 3U;
                out[oi + 0U] = bx[lane] * kInv4Pi;
                out[oi + 1U] = by[lane] * kInv4Pi;
                out[oi + 2U] = bz[lane] * kInv4Pi;
            }
        }
    });

    if (singular.load(std::memory_order_relaxed) != 0) {
        throw std::invalid_argument("Target point coincides with a singularity");
    }
}

#else

void laplace_line_singularity_eval_cpu_avx512(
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
