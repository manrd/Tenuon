// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Clean-room AVX2+FMA3 vectorized IEEE-754 double-precision math primitives:
//   - avx2_log_pd(x)
//   - avx2_log1p_pd(x)
//   - avx2_atan2_pd(y, x)
//
// Formulated from standard textbook range reduction, Cody-Waite hi/lo splits,
// and odd Taylor series evaluated with Estrin's scheme and IEEE-754-2008 FMA3.
// Non-normal, zero, negative (for log), Inf, and NaN lanes fall back to std::log
// / std::atan2 to preserve exact IEEE-754 special-value behavior.

#include <cmath>
#include <cstdint>

#if defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__))
#define TENUON_SIMD_MATH_AVX2_ACTIVE 1
#else
#define TENUON_SIMD_MATH_AVX2_ACTIVE 0
#endif

#include <immintrin.h>

namespace tenuon::ops::detail {

/// Compute natural logarithm of 4 IEEE-754 doubles (max error <= 2 ULP).
inline __m256d avx2_log_pd(__m256d x) noexcept {
    const __m256i xi = _mm256_castpd_si256(x);
    // Normal positive double: sign bit == 0 and biased exponent in [1, 2046].
    const __m256i exp_bits = _mm256_srli_epi64(xi, 52);
    const __m256i bad_lo = _mm256_cmpgt_epi64(_mm256_set1_epi64x(1), exp_bits);
    const __m256i bad_hi = _mm256_cmpgt_epi64(exp_bits, _mm256_set1_epi64x(2046));
    const __m256i bad = _mm256_or_si256(bad_lo, bad_hi);
    if (!_mm256_testz_si256(bad, bad)) {
        alignas(32) double in[4];
        alignas(32) double out[4];
        _mm256_store_pd(in, x);
        out[0] = std::log(in[0]);
        out[1] = std::log(in[1]);
        out[2] = std::log(in[2]);
        out[3] = std::log(in[3]);
        return _mm256_load_pd(out);
    }

    // Extract unbiased exponent k and mantissa m in [1, 2).
    const __m256i mant_mask = _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL);
    const __m256i one_bits = _mm256_set1_epi64x(0x3FF0000000000000LL);
    __m256d m = _mm256_castsi256_pd(_mm256_or_si256(_mm256_and_si256(xi, mant_mask), one_bits));
    const __m256i k_raw = _mm256_sub_epi64(exp_bits, _mm256_set1_epi64x(1023));

    // Shift m into [sqrt(0.5), sqrt(2)] so |s| = |(m-1)/(m+1)| <= 0.171573.
    const __m256d sqrt2 = _mm256_set1_pd(1.4142135623730950488016887);
    const __m256d ge_sqrt2 = _mm256_cmp_pd(m, sqrt2, _CMP_GT_OQ);
    const __m256d half = _mm256_set1_pd(0.5);
    m = _mm256_blendv_pd(m, _mm256_mul_pd(m, half), ge_sqrt2);
    const __m256i k_adj = _mm256_sub_epi64(k_raw, _mm256_castpd_si256(ge_sqrt2));

    // Convert 64-bit integer exponent (in [-1022, 1024]) to double via 32-bit lane shuffle.
    const __m256d k_d = _mm256_cvtepi32_pd(
        _mm_shuffle_epi32(_mm256_castsi256_si128(k_adj), _MM_SHUFFLE(2, 0, 2, 0)));
    // Wait: use portable 64->double extraction via cvtepi32 on both 128-bit halves.
    (void)k_d;
    const __m128i k_lo = _mm256_castsi256_si128(k_adj);
    const __m128i k_hi = _mm256_extracti128_si256(k_adj, 1);
    const __m128i k_i32 = _mm_castps_si128(
        _mm_shuffle_ps(_mm_castsi128_ps(k_lo), _mm_castsi128_ps(k_hi), _MM_SHUFFLE(2, 0, 2, 0)));
    const __m256d k = _mm256_cvtepi32_pd(k_i32);

    // Extra-precision s = (m - 1) / (m + 1) using FMA remainder for near-1 accuracy.
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d u = _mm256_sub_pd(m, one);
    const __m256d v = _mm256_add_pd(m, one);
    const __m256d s = _mm256_div_pd(u, v);
    const __m256d s_rem = _mm256_div_pd(_mm256_fnmadd_pd(s, v, u), v);
    const __m256d s2 = _mm256_mul_pd(s, s);
    const __m256d s4 = _mm256_mul_pd(s2, s2);
    const __m256d s8 = _mm256_mul_pd(s4, s4);

    // Odd Taylor series for ln((1+s)/(1-s)) / s - 2 = 2 * sum_{j=1}^{10} s^{2j} / (2j+1).
    const __m256d c1 = _mm256_set1_pd(2.0 / 3.0);
    const __m256d c2 = _mm256_set1_pd(2.0 / 5.0);
    const __m256d c3 = _mm256_set1_pd(2.0 / 7.0);
    const __m256d c4 = _mm256_set1_pd(2.0 / 9.0);
    const __m256d c5 = _mm256_set1_pd(2.0 / 11.0);
    const __m256d c6 = _mm256_set1_pd(2.0 / 13.0);
    const __m256d c7 = _mm256_set1_pd(2.0 / 15.0);
    const __m256d c8 = _mm256_set1_pd(2.0 / 17.0);
    const __m256d c9 = _mm256_set1_pd(2.0 / 19.0);
    const __m256d c10 = _mm256_set1_pd(2.0 / 21.0);

    const __m256d p12 = _mm256_fmadd_pd(c2, s2, c1);
    const __m256d p34 = _mm256_fmadd_pd(c4, s2, c3);
    const __m256d p56 = _mm256_fmadd_pd(c6, s2, c5);
    const __m256d p78 = _mm256_fmadd_pd(c8, s2, c7);
    const __m256d p9a = _mm256_fmadd_pd(c10, s2, c9);

    const __m256d p14 = _mm256_fmadd_pd(p34, s4, p12);
    const __m256d p58 = _mm256_fmadd_pd(p78, s4, p56);
    const __m256d p18 = _mm256_fmadd_pd(p58, s8, p14);
    const __m256d poly = _mm256_fmadd_pd(p9a, _mm256_mul_pd(s8, s8), p18);

    // Exact Cody-Waite split of ln(2): LN2_HI has trailing zero bits so k * LN2_HI is exact.
    const __m256d ln2_hi = _mm256_set1_pd(6.93147180369123816490e-01);
    const __m256d ln2_lo = _mm256_set1_pd(1.90821492927058770002e-10);
    const __m256d two = _mm256_set1_pd(2.0);
    const __m256d s3 = _mm256_mul_pd(s2, s);
    const __m256d lo_term = _mm256_fmadd_pd(
        k, ln2_lo,
        _mm256_fmadd_pd(two, s_rem, _mm256_mul_pd(s3, poly)));
    const __m256d hi_base = _mm256_fmadd_pd(k, ln2_hi, _mm256_mul_pd(two, s));
    return _mm256_add_pd(hi_base, lo_term);
}

/// Compute log(1 + x) of 4 IEEE-754 doubles (max error <= 2 ULP, <= 1 ULP for |x| <= 0.25).
inline __m256d avx2_log1p_pd(__m256d x) noexcept {
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d ax = _mm256_andnot_pd(sign_mask, x);
    const __m256d thresh = _mm256_set1_pd(0.25);
    const __m256d small = _mm256_cmp_pd(ax, thresh, _CMP_LE_OQ);
    const int small_mask = _mm256_movemask_pd(small);

    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d two = _mm256_set1_pd(2.0);
    __m256d r_big = _mm256_setzero_pd();
    if (small_mask != 0xF) {
        r_big = avx2_log_pd(_mm256_add_pd(one, x));
        if (small_mask == 0) {
            return r_big;
        }
    }

    // For |x| <= 0.25, let s = x / (2 + x), |s| <= 1/7, ln(1+x) = 2*s + s^3 * poly(s^2).
    const __m256d v_hi = _mm256_add_pd(two, x);
    const __m256d v_lo = _mm256_sub_pd(x, _mm256_sub_pd(v_hi, two));
    const __m256d s = _mm256_div_pd(x, v_hi);
    const __m256d err = _mm256_fnmadd_pd(s, v_lo, _mm256_fnmadd_pd(s, v_hi, x));
    const __m256d s_rem = _mm256_div_pd(err, v_hi);

    const __m256d s2 = _mm256_mul_pd(s, s);
    const __m256d s4 = _mm256_mul_pd(s2, s2);
    const __m256d s8 = _mm256_mul_pd(s4, s4);

    const __m256d c1 = _mm256_set1_pd(2.0 / 3.0);
    const __m256d c2 = _mm256_set1_pd(2.0 / 5.0);
    const __m256d c3 = _mm256_set1_pd(2.0 / 7.0);
    const __m256d c4 = _mm256_set1_pd(2.0 / 9.0);
    const __m256d c5 = _mm256_set1_pd(2.0 / 11.0);
    const __m256d c6 = _mm256_set1_pd(2.0 / 13.0);
    const __m256d c7 = _mm256_set1_pd(2.0 / 15.0);
    const __m256d c8 = _mm256_set1_pd(2.0 / 17.0);
    const __m256d c9 = _mm256_set1_pd(2.0 / 19.0);
    const __m256d c10 = _mm256_set1_pd(2.0 / 21.0);

    const __m256d p12 = _mm256_fmadd_pd(c2, s2, c1);
    const __m256d p34 = _mm256_fmadd_pd(c4, s2, c3);
    const __m256d p56 = _mm256_fmadd_pd(c6, s2, c5);
    const __m256d p78 = _mm256_fmadd_pd(c8, s2, c7);
    const __m256d p9a = _mm256_fmadd_pd(c10, s2, c9);

    const __m256d p14 = _mm256_fmadd_pd(p34, s4, p12);
    const __m256d p58 = _mm256_fmadd_pd(p78, s4, p56);
    const __m256d p18 = _mm256_fmadd_pd(p58, s8, p14);
    const __m256d poly = _mm256_fmadd_pd(p9a, _mm256_mul_pd(s8, s8), p18);

    const __m256d s3 = _mm256_mul_pd(s2, s);
    const __m256d lo_term = _mm256_fmadd_pd(two, s_rem, _mm256_mul_pd(s3, poly));
    __m256d r_small = _mm256_add_pd(_mm256_mul_pd(two, s), lo_term);
    // Preserve exact identity for |x| < 2^-54 (including subnormals and -0.0).
    const __m256d tiny_mask = _mm256_cmp_pd(ax, _mm256_set1_pd(5.0e-17), _CMP_LT_OQ);
    r_small = _mm256_blendv_pd(r_small, x, tiny_mask);
    if (small_mask == 0xF) {
        return r_small;
    }
    return _mm256_blendv_pd(r_big, r_small, small);
}

/// Compute atan2(y, x) of 4 IEEE-754 double pairs (max error <= 2 ULP).
inline __m256d avx2_atan2_pd(__m256d y, __m256d x) noexcept {
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d ax = _mm256_andnot_pd(sign_mask, x);
    const __m256d ay = _mm256_andnot_pd(sign_mask, y);
    const __m256d max_xy = _mm256_max_pd(ax, ay);
    const __m256d min_xy = _mm256_min_pd(ax, ay);

    // Guard against NaN, Inf, zero/subnormal, and extreme ratio underflow/overflow.
    const __m256d lo_lim = _mm256_set1_pd(1.0e-250);
    const __m256d hi_lim = _mm256_set1_pd(1.0e250);
    const __m256d ok = _mm256_and_pd(
        _mm256_and_pd(
            _mm256_cmp_pd(max_xy, lo_lim, _CMP_GT_OQ),
            _mm256_cmp_pd(max_xy, hi_lim, _CMP_LT_OQ)),
        _mm256_and_pd(
            _mm256_cmp_pd(ax, hi_lim, _CMP_LT_OQ),
            _mm256_cmp_pd(ay, hi_lim, _CMP_LT_OQ)));
    if (_mm256_movemask_pd(ok) != 0xF) {
        alignas(32) double yin[4];
        alignas(32) double xin[4];
        alignas(32) double out[4];
        _mm256_store_pd(yin, y);
        _mm256_store_pd(xin, x);
        out[0] = std::atan2(yin[0], xin[0]);
        out[1] = std::atan2(yin[1], xin[1]);
        out[2] = std::atan2(yin[2], xin[2]);
        out[3] = std::atan2(yin[3], xin[3]);
        return _mm256_load_pd(out);
    }

    const __m256d swap_mask = _mm256_cmp_pd(ay, ax, _CMP_GT_OQ);
    const __m256d u = _mm256_div_pd(min_xy, max_xy);

    // Two-breakpoint reduction onto |t| <= tan(pi/16) ~ 0.19891237.
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d zero = _mm256_setzero_pd();
    const __m256d bp1 = _mm256_set1_pd(0.19891236737965800691);     // tan(pi/16)
    const __m256d bp2 = _mm256_set1_pd(0.66817863791929891999);     // tan(3*pi/16)
    const __m256d tan_pi8_hi = _mm256_set1_pd(0.41421356237309504880); // sqrt(2) - 1
    const __m256d tan_pi8_lo = _mm256_set1_pd(-1.6869619184329446e-18);
    const __m256d pi8_hi = _mm256_set1_pd(0.39269908169872413950);  // pi/8
    const __m256d pi8_lo = _mm256_set1_pd(1.5308084989341915e-17);
    const __m256d pi4_hi = _mm256_set1_pd(0.78539816339744827900);  // pi/4
    const __m256d pi4_lo = _mm256_set1_pd(3.0616169978683830e-17);

    const __m256d m1 = _mm256_cmp_pd(u, bp1, _CMP_GT_OQ);
    const __m256d m2 = _mm256_cmp_pd(u, bp2, _CMP_GT_OQ);

    const __m256d num1 = _mm256_sub_pd(u, tan_pi8_hi);
    const __m256d num1_lo = _mm256_sub_pd(_mm256_setzero_pd(), tan_pi8_lo);
    const __m256d den1 = _mm256_fmadd_pd(u, tan_pi8_hi, one);
    const __m256d num2 = _mm256_sub_pd(u, one);
    const __m256d den2 = _mm256_add_pd(u, one);

    const __m256d num = _mm256_blendv_pd(_mm256_blendv_pd(u, num1, m1), num2, m2);
    const __m256d num_lo = _mm256_blendv_pd(_mm256_blendv_pd(zero, num1_lo, m1), zero, m2);
    const __m256d den = _mm256_blendv_pd(_mm256_blendv_pd(one, den1, m1), den2, m2);
    const __m256d t = _mm256_div_pd(num, den);
    const __m256d t_rem = _mm256_div_pd(_mm256_add_pd(_mm256_fnmadd_pd(t, den, num), num_lo), den);
    const __m256d base_hi = _mm256_blendv_pd(_mm256_blendv_pd(zero, pi8_hi, m1), pi4_hi, m2);
    const __m256d base_lo = _mm256_blendv_pd(_mm256_blendv_pd(zero, pi8_lo, m1), pi4_lo, m2);

    const __m256d t2 = _mm256_mul_pd(t, t);
    const __m256d t4 = _mm256_mul_pd(t2, t2);
    const __m256d t8 = _mm256_mul_pd(t4, t4);

    // Odd alternating Taylor series for atan(t) = t + t^3 * sum_{j=0}^{10} (-1)^{j+1} t^{2j} / (2j+3).
    const __m256d a0 = _mm256_set1_pd(-1.0 / 3.0);
    const __m256d a1 = _mm256_set1_pd(1.0 / 5.0);
    const __m256d a2 = _mm256_set1_pd(-1.0 / 7.0);
    const __m256d a3 = _mm256_set1_pd(1.0 / 9.0);
    const __m256d a4 = _mm256_set1_pd(-1.0 / 11.0);
    const __m256d a5 = _mm256_set1_pd(1.0 / 13.0);
    const __m256d a6 = _mm256_set1_pd(-1.0 / 15.0);
    const __m256d a7 = _mm256_set1_pd(1.0 / 17.0);
    const __m256d a8 = _mm256_set1_pd(-1.0 / 19.0);
    const __m256d a9 = _mm256_set1_pd(1.0 / 21.0);
    const __m256d a10 = _mm256_set1_pd(-1.0 / 23.0);

    const __m256d q01 = _mm256_fmadd_pd(a1, t2, a0);
    const __m256d q23 = _mm256_fmadd_pd(a3, t2, a2);
    const __m256d q45 = _mm256_fmadd_pd(a5, t2, a4);
    const __m256d q67 = _mm256_fmadd_pd(a7, t2, a6);
    const __m256d q89a = _mm256_fmadd_pd(_mm256_fmadd_pd(a10, t2, a9), t2, a8);

    const __m256d q03 = _mm256_fmadd_pd(q23, t4, q01);
    const __m256d q47 = _mm256_fmadd_pd(q67, t4, q45);
    const __m256d q07 = _mm256_fmadd_pd(q47, t8, q03);
    const __m256d qpoly = _mm256_fmadd_pd(q89a, _mm256_mul_pd(t8, t8), q07);

    const __m256d t3 = _mm256_mul_pd(t2, t);
    const __m256d p_lo = _mm256_add_pd(base_lo, _mm256_fmadd_pd(t3, qpoly, t_rem));
    const __m256d atan_u = _mm256_add_pd(base_hi, _mm256_add_pd(t, p_lo));

    // Undo octant swap: if |y| > |x|, angle = pi/2 - atan_u.
    const __m256d pi2_hi = _mm256_set1_pd(1.57079632679489655800);  // pi/2
    const __m256d pi2_lo = _mm256_set1_pd(6.1232339957367660e-17);
    const __m256d r_swap = _mm256_add_pd(_mm256_sub_pd(pi2_hi, atan_u), pi2_lo);
    __m256d r = _mm256_blendv_pd(atan_u, r_swap, swap_mask);

    // Undo x < 0: angle = pi - r.
    const __m256d pi_hi = _mm256_set1_pd(3.14159265358979311600);  // pi
    const __m256d pi_lo = _mm256_set1_pd(1.2246467991473532e-16);
    const __m256d x_neg = _mm256_cmp_pd(x, zero, _CMP_LT_OQ);
    const __m256d r_neg = _mm256_add_pd(_mm256_sub_pd(pi_hi, r), pi_lo);
    r = _mm256_blendv_pd(r, r_neg, x_neg);

    // Restore sign of y.
    const __m256d sign_y = _mm256_and_pd(y, sign_mask);
    return _mm256_xor_pd(r, sign_y);
}

}  // namespace tenuon::ops::detail
