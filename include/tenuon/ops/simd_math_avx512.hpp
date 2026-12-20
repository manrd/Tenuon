// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Clean-room AVX-512F/DQ + FMA3 vectorized IEEE-754 double-precision math primitives:
//   - avx512_log_pd(x)
//   - avx512_log1p_pd(x)
//   - avx512_atan2_pd(y, x)
//
// Formulated from standard textbook range reduction, Cody-Waite hi/lo splits,
// and odd Taylor series evaluated with Estrin's scheme and IEEE-754-2008 FMA3.
// Non-normal, zero, negative (for log), Inf, and NaN lanes fall back to std::log
// / std::atan2 to preserve exact IEEE-754 special-value behavior.

#include <cmath>
#include <cstdint>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#define TENUON_SIMD_MATH_AVX512_ACTIVE 1
#else
#define TENUON_SIMD_MATH_AVX512_ACTIVE 0
#endif

#include <immintrin.h>

namespace tenuon::ops::detail {

#if TENUON_SIMD_MATH_AVX512_ACTIVE

/// Compute natural logarithm of 8 IEEE-754 doubles (max error <= 2 ULP).
inline __m512d avx512_log_pd(__m512d x) noexcept {
    const __m512i xi = _mm512_castpd_si512(x);
    // Normal positive double: sign bit == 0 and biased exponent in [1, 2046].
    const __m512i exp_bits = _mm512_srli_epi64(xi, 52);
    const __mmask8 bad_lo = _mm512_cmpgt_epi64_mask(_mm512_set1_epi64(1), exp_bits);
    const __mmask8 bad_hi = _mm512_cmpgt_epi64_mask(exp_bits, _mm512_set1_epi64(2046));
    if ((bad_lo | bad_hi) != 0) {
        alignas(64) double in[8];
        alignas(64) double out[8];
        _mm512_store_pd(in, x);
        for (int i = 0; i < 8; ++i) {
            out[i] = std::log(in[i]);
        }
        return _mm512_load_pd(out);
    }

    // Extract unbiased exponent k and mantissa m in [1, 2).
    const __m512i mant_mask = _mm512_set1_epi64(0x000FFFFFFFFFFFFFLL);
    const __m512i one_bits = _mm512_set1_epi64(0x3FF0000000000000LL);
    __m512d m = _mm512_castsi512_pd(_mm512_or_si512(_mm512_and_si512(xi, mant_mask), one_bits));
    const __m512i k_raw = _mm512_sub_epi64(exp_bits, _mm512_set1_epi64(1023));

    // Shift m into [sqrt(0.5), sqrt(2)] so |s| = |(m-1)/(m+1)| <= 0.171573.
    const __m512d sqrt2 = _mm512_set1_pd(1.4142135623730950488016887);
    const __mmask8 ge_sqrt2 = _mm512_cmp_pd_mask(m, sqrt2, _CMP_GT_OQ);
    const __m512d half = _mm512_set1_pd(0.5);
    m = _mm512_mask_mul_pd(m, ge_sqrt2, m, half);
    const __m512i k_adj = _mm512_mask_add_epi64(k_raw, ge_sqrt2, k_raw, _mm512_set1_epi64(1));
    const __m512d k = _mm512_cvtepi64_pd(k_adj);

    // Extra-precision s = (m - 1) / (m + 1) using FMA remainder for near-1 accuracy.
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d u = _mm512_sub_pd(m, one);
    const __m512d v = _mm512_add_pd(m, one);
    const __m512d s = _mm512_div_pd(u, v);
    const __m512d s_rem = _mm512_div_pd(_mm512_fnmadd_pd(s, v, u), v);
    const __m512d s2 = _mm512_mul_pd(s, s);
    const __m512d s4 = _mm512_mul_pd(s2, s2);
    const __m512d s8 = _mm512_mul_pd(s4, s4);

    // Odd Taylor series for ln((1+s)/(1-s)) / s - 2 = 2 * sum_{j=1}^{10} s^{2j} / (2j+1).
    const __m512d c1 = _mm512_set1_pd(2.0 / 3.0);
    const __m512d c2 = _mm512_set1_pd(2.0 / 5.0);
    const __m512d c3 = _mm512_set1_pd(2.0 / 7.0);
    const __m512d c4 = _mm512_set1_pd(2.0 / 9.0);
    const __m512d c5 = _mm512_set1_pd(2.0 / 11.0);
    const __m512d c6 = _mm512_set1_pd(2.0 / 13.0);
    const __m512d c7 = _mm512_set1_pd(2.0 / 15.0);
    const __m512d c8 = _mm512_set1_pd(2.0 / 17.0);
    const __m512d c9 = _mm512_set1_pd(2.0 / 19.0);
    const __m512d c10 = _mm512_set1_pd(2.0 / 21.0);

    const __m512d p12 = _mm512_fmadd_pd(c2, s2, c1);
    const __m512d p34 = _mm512_fmadd_pd(c4, s2, c3);
    const __m512d p56 = _mm512_fmadd_pd(c6, s2, c5);
    const __m512d p78 = _mm512_fmadd_pd(c8, s2, c7);
    const __m512d p9a = _mm512_fmadd_pd(c10, s2, c9);

    const __m512d p14 = _mm512_fmadd_pd(p34, s4, p12);
    const __m512d p58 = _mm512_fmadd_pd(p78, s4, p56);
    const __m512d p18 = _mm512_fmadd_pd(p58, s8, p14);
    const __m512d poly = _mm512_fmadd_pd(p9a, _mm512_mul_pd(s8, s8), p18);

    // Exact Cody-Waite split of ln(2): LN2_HI has trailing zero bits so k * LN2_HI is exact.
    const __m512d ln2_hi = _mm512_set1_pd(6.93147180369123816490e-01);
    const __m512d ln2_lo = _mm512_set1_pd(1.90821492927058770002e-10);
    const __m512d two = _mm512_set1_pd(2.0);
    const __m512d s3 = _mm512_mul_pd(s2, s);
    const __m512d lo_term = _mm512_fmadd_pd(
        k, ln2_lo,
        _mm512_fmadd_pd(two, s_rem, _mm512_mul_pd(s3, poly)));
    const __m512d hi_base = _mm512_fmadd_pd(k, ln2_hi, _mm512_mul_pd(two, s));
    return _mm512_add_pd(hi_base, lo_term);
}

/// Compute log(1 + x) of 8 IEEE-754 doubles (max error <= 2 ULP, <= 1 ULP for |x| <= 0.25).
inline __m512d avx512_log1p_pd(__m512d x) noexcept {
    const __m512d sign_mask = _mm512_set1_pd(-0.0);
    const __m512d ax = _mm512_andnot_pd(sign_mask, x);
    const __m512d thresh = _mm512_set1_pd(0.25);
    const __mmask8 small = _mm512_cmp_pd_mask(ax, thresh, _CMP_LE_OQ);

    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d two = _mm512_set1_pd(2.0);
    __m512d r_big = _mm512_setzero_pd();
    if (small != 0xFFU) {
        r_big = avx512_log_pd(_mm512_add_pd(one, x));
        if (small == 0U) {
            return r_big;
        }
    }

    // For |x| <= 0.25, let s = x / (2 + x), |s| <= 1/7, ln(1+x) = 2*s + s^3 * poly(s^2).
    const __m512d v_hi = _mm512_add_pd(two, x);
    const __m512d v_lo = _mm512_sub_pd(x, _mm512_sub_pd(v_hi, two));
    const __m512d s = _mm512_div_pd(x, v_hi);
    const __m512d err = _mm512_fnmadd_pd(s, v_lo, _mm512_fnmadd_pd(s, v_hi, x));
    const __m512d s_rem = _mm512_div_pd(err, v_hi);

    const __m512d s2 = _mm512_mul_pd(s, s);
    const __m512d s4 = _mm512_mul_pd(s2, s2);
    const __m512d s8 = _mm512_mul_pd(s4, s4);

    const __m512d c1 = _mm512_set1_pd(2.0 / 3.0);
    const __m512d c2 = _mm512_set1_pd(2.0 / 5.0);
    const __m512d c3 = _mm512_set1_pd(2.0 / 7.0);
    const __m512d c4 = _mm512_set1_pd(2.0 / 9.0);
    const __m512d c5 = _mm512_set1_pd(2.0 / 11.0);
    const __m512d c6 = _mm512_set1_pd(2.0 / 13.0);
    const __m512d c7 = _mm512_set1_pd(2.0 / 15.0);
    const __m512d c8 = _mm512_set1_pd(2.0 / 17.0);
    const __m512d c9 = _mm512_set1_pd(2.0 / 19.0);
    const __m512d c10 = _mm512_set1_pd(2.0 / 21.0);

    const __m512d p12 = _mm512_fmadd_pd(c2, s2, c1);
    const __m512d p34 = _mm512_fmadd_pd(c4, s2, c3);
    const __m512d p56 = _mm512_fmadd_pd(c6, s2, c5);
    const __m512d p78 = _mm512_fmadd_pd(c8, s2, c7);
    const __m512d p9a = _mm512_fmadd_pd(c10, s2, c9);

    const __m512d p14 = _mm512_fmadd_pd(p34, s4, p12);
    const __m512d p58 = _mm512_fmadd_pd(p78, s4, p56);
    const __m512d p18 = _mm512_fmadd_pd(p58, s8, p14);
    const __m512d poly = _mm512_fmadd_pd(p9a, _mm512_mul_pd(s8, s8), p18);

    const __m512d s3 = _mm512_mul_pd(s2, s);
    const __m512d lo_term = _mm512_fmadd_pd(two, s_rem, _mm512_mul_pd(s3, poly));
    __m512d r_small = _mm512_add_pd(_mm512_mul_pd(two, s), lo_term);
    // Preserve exact identity for |x| < 2^-54 (including subnormals and -0.0).
    const __mmask8 tiny_mask = _mm512_cmp_pd_mask(ax, _mm512_set1_pd(5.0e-17), _CMP_LT_OQ);
    r_small = _mm512_mask_blend_pd(tiny_mask, r_small, x);
    if (small == 0xFFU) {
        return r_small;
    }
    return _mm512_mask_blend_pd(small, r_big, r_small);
}

/// Compute atan2(y, x) of 8 IEEE-754 double pairs (max error <= 2 ULP).
inline __m512d avx512_atan2_pd(__m512d y, __m512d x) noexcept {
    const __m512d sign_mask = _mm512_set1_pd(-0.0);
    const __m512d ax = _mm512_andnot_pd(sign_mask, x);
    const __m512d ay = _mm512_andnot_pd(sign_mask, y);
    const __m512d max_xy = _mm512_max_pd(ax, ay);
    const __m512d min_xy = _mm512_min_pd(ax, ay);

    // Guard against NaN, Inf, zero/subnormal, and extreme ratio underflow/overflow.
    const __m512d lo_lim = _mm512_set1_pd(1.0e-250);
    const __m512d hi_lim = _mm512_set1_pd(1.0e250);
    const __mmask8 ok =
        _mm512_cmp_pd_mask(max_xy, lo_lim, _CMP_GT_OQ) &
        _mm512_cmp_pd_mask(max_xy, hi_lim, _CMP_LT_OQ) &
        _mm512_cmp_pd_mask(ax, hi_lim, _CMP_LT_OQ) &
        _mm512_cmp_pd_mask(ay, hi_lim, _CMP_LT_OQ);
    if (ok != 0xFFU) {
        alignas(64) double yin[8];
        alignas(64) double xin[8];
        alignas(64) double out[8];
        _mm512_store_pd(yin, y);
        _mm512_store_pd(xin, x);
        for (int i = 0; i < 8; ++i) {
            out[i] = std::atan2(yin[i], xin[i]);
        }
        return _mm512_load_pd(out);
    }

    const __mmask8 swap_mask = _mm512_cmp_pd_mask(ay, ax, _CMP_GT_OQ);
    const __m512d u = _mm512_div_pd(min_xy, max_xy);

    // Two-breakpoint reduction onto |t| <= tan(pi/16) ~ 0.19891237.
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d zero = _mm512_setzero_pd();
    const __m512d bp1 = _mm512_set1_pd(0.19891236737965800691);     // tan(pi/16)
    const __m512d bp2 = _mm512_set1_pd(0.66817863791929891999);     // tan(3*pi/16)
    const __m512d tan_pi8_hi = _mm512_set1_pd(0.41421356237309504880); // sqrt(2) - 1
    const __m512d tan_pi8_lo = _mm512_set1_pd(-1.6869619184329446e-18);
    const __m512d pi8_hi = _mm512_set1_pd(0.39269908169872413950);  // pi/8
    const __m512d pi8_lo = _mm512_set1_pd(1.5308084989341915e-17);
    const __m512d pi4_hi = _mm512_set1_pd(0.78539816339744827900);  // pi/4
    const __m512d pi4_lo = _mm512_set1_pd(3.0616169978683830e-17);

    const __mmask8 m1 = _mm512_cmp_pd_mask(u, bp1, _CMP_GT_OQ);
    const __mmask8 m2 = _mm512_cmp_pd_mask(u, bp2, _CMP_GT_OQ);

    const __m512d num1 = _mm512_sub_pd(u, tan_pi8_hi);
    const __m512d num1_lo = _mm512_sub_pd(zero, tan_pi8_lo);
    const __m512d den1 = _mm512_fmadd_pd(u, tan_pi8_hi, one);
    const __m512d num2 = _mm512_sub_pd(u, one);
    const __m512d den2 = _mm512_add_pd(u, one);

    const __m512d num = _mm512_mask_blend_pd(m2, _mm512_mask_blend_pd(m1, u, num1), num2);
    const __m512d num_lo = _mm512_mask_blend_pd(m2, _mm512_mask_blend_pd(m1, zero, num1_lo), zero);
    const __m512d den = _mm512_mask_blend_pd(m2, _mm512_mask_blend_pd(m1, one, den1), den2);
    const __m512d t = _mm512_div_pd(num, den);
    const __m512d t_rem = _mm512_div_pd(_mm512_add_pd(_mm512_fnmadd_pd(t, den, num), num_lo), den);
    const __m512d base_hi = _mm512_mask_blend_pd(m2, _mm512_mask_blend_pd(m1, zero, pi8_hi), pi4_hi);
    const __m512d base_lo = _mm512_mask_blend_pd(m2, _mm512_mask_blend_pd(m1, zero, pi8_lo), pi4_lo);

    const __m512d t2 = _mm512_mul_pd(t, t);
    const __m512d t4 = _mm512_mul_pd(t2, t2);
    const __m512d t8 = _mm512_mul_pd(t4, t4);

    // Odd alternating Taylor series for atan(t) = t + t^3 * sum_{j=0}^{10} (-1)^{j+1} t^{2j} / (2j+3).
    const __m512d a0 = _mm512_set1_pd(-1.0 / 3.0);
    const __m512d a1 = _mm512_set1_pd(1.0 / 5.0);
    const __m512d a2 = _mm512_set1_pd(-1.0 / 7.0);
    const __m512d a3 = _mm512_set1_pd(1.0 / 9.0);
    const __m512d a4 = _mm512_set1_pd(-1.0 / 11.0);
    const __m512d a5 = _mm512_set1_pd(1.0 / 13.0);
    const __m512d a6 = _mm512_set1_pd(-1.0 / 15.0);
    const __m512d a7 = _mm512_set1_pd(1.0 / 17.0);
    const __m512d a8 = _mm512_set1_pd(-1.0 / 19.0);
    const __m512d a9 = _mm512_set1_pd(1.0 / 21.0);
    const __m512d a10 = _mm512_set1_pd(-1.0 / 23.0);

    const __m512d q01 = _mm512_fmadd_pd(a1, t2, a0);
    const __m512d q23 = _mm512_fmadd_pd(a3, t2, a2);
    const __m512d q45 = _mm512_fmadd_pd(a5, t2, a4);
    const __m512d q67 = _mm512_fmadd_pd(a7, t2, a6);
    const __m512d q89a = _mm512_fmadd_pd(_mm512_fmadd_pd(a10, t2, a9), t2, a8);

    const __m512d q03 = _mm512_fmadd_pd(q23, t4, q01);
    const __m512d q47 = _mm512_fmadd_pd(q67, t4, q45);
    const __m512d q07 = _mm512_fmadd_pd(q47, t8, q03);
    const __m512d qpoly = _mm512_fmadd_pd(q89a, _mm512_mul_pd(t8, t8), q07);

    const __m512d t3 = _mm512_mul_pd(t2, t);
    const __m512d p_lo = _mm512_add_pd(base_lo, _mm512_fmadd_pd(t3, qpoly, t_rem));
    const __m512d atan_u = _mm512_add_pd(base_hi, _mm512_add_pd(t, p_lo));

    // Undo octant swap: if |y| > |x|, angle = pi/2 - atan_u.
    const __m512d pi2_hi = _mm512_set1_pd(1.57079632679489655800);  // pi/2
    const __m512d pi2_lo = _mm512_set1_pd(6.1232339957367660e-17);
    const __m512d r_swap = _mm512_add_pd(_mm512_sub_pd(pi2_hi, atan_u), pi2_lo);
    __m512d r = _mm512_mask_blend_pd(swap_mask, atan_u, r_swap);

    // Undo x < 0: angle = pi - r.
    const __m512d pi_hi = _mm512_set1_pd(3.14159265358979311600);  // pi
    const __m512d pi_lo = _mm512_set1_pd(1.2246467991473532e-16);
    const __mmask8 x_neg = _mm512_cmp_pd_mask(x, zero, _CMP_LT_OQ);
    const __m512d r_neg = _mm512_add_pd(_mm512_sub_pd(pi_hi, r), pi_lo);
    r = _mm512_mask_blend_pd(x_neg, r, r_neg);

    // Restore sign of y.
    const __m512d sign_y = _mm512_and_pd(y, sign_mask);
    return _mm512_xor_pd(r, sign_y);
}

#endif  // TENUON_SIMD_MATH_AVX512_ACTIVE

}  // namespace tenuon::ops::detail
