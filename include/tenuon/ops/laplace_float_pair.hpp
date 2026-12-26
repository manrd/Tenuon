// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Arithmetic with unevaluated sums of two float32 numbers for the Laplace kernels on GPUs.
//
// Far-field series have small correction terms that need more precision than float32, but
// less than float64. A pair hi + lo has a relative precision of about 2^-45. On many GPUs a
// complex product of pairs takes less time than two float64 instructions.
// All functions need strict IEEE arithmetic (no contraction, no reassociation).
//   - T. J. Dekker, "A floating-point technique for extending the available precision",
//     Numer. Math. 18 (1971), pp. 224-242.
//   - D. E. Knuth, "The Art of Computer Programming", vol. 2, 3rd ed., Addison-Wesley, 1997,
//     section 4.2.2 (exact error of a sum).

#include <cmath>
#include <cstdint>

#include "tenuon/core/config.hpp"
#include "tenuon/ops/laplace_gpu_math.hpp"

namespace tenuon::ops::detail {

/// Value hi + lo, where |lo| is at most one unit in the last place of hi.
struct FloatPair {
    float hi;
    float lo;
};

/// Complex number with two pairs.
struct ComplexPair {
    FloatPair re;
    FloatPair im;
};

/// a + b as a pair for |a| >= |b|. |lo| is at most half a unit in the last place of hi.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FloatPair pair_quick_sum(float a, float b) noexcept {
    const float s = a + b;
    return {s, b - (s - a)};
}

/// Pair of a constant.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FloatPair pair_const(double x) noexcept {
    const float hi = static_cast<float>(x);
    return {hi, static_cast<float>(x - static_cast<double>(hi))};
}

/// 2 a.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FloatPair pair_twice(const FloatPair& a) noexcept {
    return {a.hi + a.hi, a.lo + a.lo};
}

/// Pair of a float64 number with a magnitude below 2^127. The result has both parts with the
/// sign of x. Integer and float32 instructions split the significand: the upper part has 24
/// bits, and the lower part has the other 29 bits. A magnitude below 2^-126 gives a value of
/// the order of 2^-126.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FloatPair pair_from_f64(double x) noexcept {
    const std::uint32_t low = static_cast<std::uint32_t>(bits_of_f64(x)) & 0x1FFFFFFFU;
    const float hi = f32_from_f64(x);
    // Power of two of hi, with its sign.
    const float scale = __builtin_bit_cast(float, __builtin_bit_cast(std::uint32_t, hi) & 0xFF800000U);
    return {hi, (static_cast<float>(low) * 0x1p-52F) * scale};
}

/// Float64 value of a result of the functions below, with a magnitude of zero or between
/// 2^-100 and 2^127.
///
/// The function moves hi towards zero by one unit when lo has the other sign. Then lo is not
/// negative with respect to hi, and its bits follow the bits of hi in the significand.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double f64_from_pair(const FloatPair& a) noexcept {
    const std::uint32_t h = __builtin_bit_cast(std::uint32_t, a.hi);
    const std::uint32_t sign = h & 0x80000000U;
    const std::uint32_t m0 = h ^ sign;
    const float lo = __builtin_bit_cast(float, __builtin_bit_cast(std::uint32_t, a.lo) ^ sign);
    const std::uint32_t m = m0 - ((lo < 0.0F) ? 1U : 0U);
    const float rest = lo + (__builtin_bit_cast(float, m0) - __builtin_bit_cast(float, m));
    // Units of 2^-52 with respect to the power of two of the new hi: rest 2^(52 - E).
    const float unit = __builtin_bit_cast(float, 0x7F000000U - (m & 0x7F800000U));
    // The rounding of `rest` can give a full unit of hi, which is one more than the 29 bits.
    const std::uint32_t units = static_cast<std::uint32_t>((rest * unit) * 0x1p52F);
    const std::uint32_t tail = (units < 0x1FFFFFFFU) ? units : 0x1FFFFFFFU;
    const std::uint32_t top = ((m >> 3) + 0x38000000U) | sign;
    // Zero (and a value below the range) gives zero.
    const std::uint32_t keep = 0U - static_cast<std::uint32_t>(m0 > 0x00800000U);
    return f64_of_bits((static_cast<std::uint64_t>(top & keep) << 32) | (((m << 29) | tail) & keep));
}

/// Sum of two pairs.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FloatPair pair_add(const FloatPair& a, const FloatPair& b) noexcept {
    const float s = a.hi + b.hi;
    const float t = s - a.hi;
    const float e = (a.hi - (s - t)) + (b.hi - t);
    return pair_quick_sum(s, e + (a.lo + b.lo));
}

/// Difference of two pairs.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FloatPair pair_sub(const FloatPair& a, const FloatPair& b) noexcept {
    return pair_add(a, FloatPair{-b.hi, -b.lo});
}

/// Sum of a pair and a float32 number that is not larger than the pair.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FloatPair pair_add_small(const FloatPair& a, float b) noexcept {
    const float s = a.hi + b;
    return pair_quick_sum(s, (b - (s - a.hi)) + a.lo);
}

/// Product of two pairs without the last normalization: |lo| can be a few units in the last
/// place of hi. Products and sums accept such pairs.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FloatPair pair_mul_raw(const FloatPair& a, const FloatPair& b) noexcept {
    const float p = a.hi * b.hi;
    return {p, ::fmaf(a.hi, b.lo, ::fmaf(a.lo, b.hi, ::fmaf(a.hi, b.hi, -p)))};
}

/// Product of two pairs.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FloatPair pair_mul(const FloatPair& a, const FloatPair& b) noexcept {
    const FloatPair p = pair_mul_raw(a, b);
    return pair_quick_sum(p.hi, p.lo);
}

/// a b + c d without the last normalization.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FloatPair pair_dot_raw(
    const FloatPair& a, const FloatPair& b, const FloatPair& c, const FloatPair& d) noexcept {
    const float p = a.hi * b.hi;
    const float q = c.hi * d.hi;
    const float s = p + q;
    const float t = s - p;
    const float e = (p - (s - t)) + (q - t);
    const float ep = ::fmaf(a.hi, b.lo, ::fmaf(a.lo, b.hi, ::fmaf(a.hi, b.hi, -p)));
    const float eq = ::fmaf(c.hi, d.lo, ::fmaf(c.lo, d.hi, ::fmaf(c.hi, d.hi, -q)));
    return {s, e + (ep + eq)};
}

/// a b + c d.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FloatPair pair_dot(
    const FloatPair& a, const FloatPair& b, const FloatPair& c, const FloatPair& d) noexcept {
    const FloatPair s = pair_dot_raw(a, b, c, d);
    return pair_quick_sum(s.hi, s.lo);
}

/// Add b to the sum a. The rounding errors of the upper part go to the lower part. After many
/// terms, pair_quick_sum normalizes the sum.
TENUON_HD TENUON_FORCEINLINE void pair_accumulate(FloatPair& a, const FloatPair& b) noexcept {
    const float s = a.hi + b.hi;
    const float t = s - a.hi;
    a.lo += ((a.hi - (s - t)) + (b.hi - t)) + b.lo;
    a.hi = s;
}

/// 1 / a for a > 0.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FloatPair pair_reciprocal(const FloatPair& a) noexcept {
    const float r = reciprocal_seed_f32(a.hi);
    const float e = ::fmaf(-a.lo, r, ::fmaf(-a.hi, r, 1.0F));
    return pair_quick_sum(r, r * e);
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FloatPair pair_neg(const FloatPair& a) noexcept {
    return {-a.hi, -a.lo};
}

/// Product of two complex pairs.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE ComplexPair complex_mul(
    const ComplexPair& a, const ComplexPair& b) noexcept {
    return {pair_dot(a.re, b.re, pair_neg(a.im), b.im), pair_dot(a.re, b.im, a.im, b.re)};
}

/// Square of a complex pair.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE ComplexPair complex_square(const ComplexPair& a) noexcept {
    const FloatPair twice{a.re.hi + a.re.hi, a.re.lo + a.re.lo};
    return {pair_dot(a.re, a.re, pair_neg(a.im), a.im), pair_mul(twice, a.im)};
}

/// Complex number in float32.
struct Complex32 {
    float re;
    float im;
};

/// c + a b in float32.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Complex32 complex_mul_add(
    const Complex32& a, const Complex32& b, const Complex32& c) noexcept {
    return {::fmaf(a.re, b.re, ::fmaf(-a.im, b.im, c.re)), ::fmaf(a.re, b.im, ::fmaf(a.im, b.re, c.im))};
}

/// Leading parts of a complex pair.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Complex32 complex_hi(const ComplexPair& a) noexcept {
    return {a.re.hi, a.im.hi};
}

/// Sum of a complex pair and smaller float32 values.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE ComplexPair complex_add_small(
    const ComplexPair& a, const Complex32& b) noexcept {
    return {pair_add_small(a.re, b.re), pair_add_small(a.im, b.im)};
}

/// Sum of two complex pairs.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE ComplexPair complex_add(
    const ComplexPair& a, const ComplexPair& b) noexcept {
    return {pair_add(a.re, b.re), pair_add(a.im, b.im)};
}

}  // namespace tenuon::ops::detail
