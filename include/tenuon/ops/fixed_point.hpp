// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Block fixed-point arithmetic for float64 pair kernels on GPUs with a slow float64 unit.
//
// The GPUs of the AMD RDNA families run one float64 instruction in the time of 16 to 32
// float32 instructions. A 32 x 32 + 64 bit integer multiply-add takes the time of about
// four. The functions here give the accuracy of float64, and they do the work with 64-bit
// integers. Float32 numbers give only start values: each root and each quotient then uses
// its exact integer remainder.
//
// Number formats:
//   - A vector has one common exponent (block floating point). Its largest component has a
//     magnitude in [2^60, 2^61). The truncation error is below 2^-60 of that component.
//   - A component x is split into two signed digits, x = h 2^32 + l with |l| <= 2^31.
//     A product of two components is h h' 2^64 + (h l' + l h') 2^32 + l l'. The functions
//     return the product divided by 2^64 and drop the last term, which is below 1/4.
//   - A positive scalar has a 64-bit integer value and a separate exponent.
//
// Error bounds (relative, u = 2^-53 is the rounding unit of float64):
//   - Sum of three products (dot, norm_sq): below 2 units of a value of at least 2^56 for
//     the norm, so below u / 4.
//   - root and quotient: below 2 u for every operand in their range. The root mean square
//     is about u / 8.
//
// A second set of forms (SplitVector, RatioDigits, ScalarSum) is for sums of many terms with
// one factor each. It forms the middle products in float32, because a float32 multiply-add
// takes a quarter of the time of an integer one. These products are 2^-29 of the result, so
// their rounding errors are near u:
//   - dot and norm_sq: root mean square u / 2, below 6 u.
//   - negative_ratio: root mean square 0.7 u, below 10 u.
//   - ScalarSum: a term adds an error below one unit, which is at most u times the largest
//     weight. An addition in float64 has the same limit.
// The errors of the terms have random signs, so the relative error of a sum of n terms
// decreases with sqrt(n). The tests measure all these errors.
//
// The functions also compile for the host, so host tests can measure their accuracy.
//
// References:
//   - J. H. Wilkinson, "Rounding Errors in Algebraic Processes", HMSO, 1963 (block
//     floating point and accumulated inner products).
//   - D. E. Knuth, "The Art of Computer Programming", vol. 2, 3rd ed., Addison-Wesley,
//     1997, section 4.3.1 (multiple-precision products) and 4.1 (signed digits).
//   - R. P. Brent and P. Zimmermann, "Modern Computer Arithmetic", Cambridge University
//     Press, 2010, chapters 1 and 3 (division and square root with a remainder).

#if !defined(__CUDACC__)

#include <bit>
#include <cmath>
#include <cstdint>

#include "tenuon/core/config.hpp"

namespace tenuon::ops::fixed {

using I32 = std::int32_t;
using U32 = std::uint32_t;
using I64 = std::int64_t;
using U64 = std::uint64_t;

// ---------------------------------------------------------------------------
// Instructions
// ---------------------------------------------------------------------------

/// Keep a 64-bit value as one term. Without this step the optimizer reorders a chain of
/// multiply-adds, and each chain then needs one more 64-bit addition.
template <typename T>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE T keep_term(T a) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__("" : "+v"(a));
#endif
    return a;
}

/// a b + c modulo 2^64. One GPU instruction. The exact remainders overflow on purpose, so the
/// addition has unsigned operands.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I64 mad(I32 a, I32 b, I64 c) noexcept {
    return keep_term(static_cast<I64>(static_cast<U64>(c) + static_cast<U64>(static_cast<I64>(a) * static_cast<I64>(b))));
}

/// a b + c with a 64-bit sum. One GPU instruction.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE U64 mad(U32 a, U32 b, U64 c) noexcept {
    return keep_term(c + static_cast<U64>(a) * static_cast<U64>(b));
}

/// a + b modulo 2^32. For operands outside their range the sum can overflow. The kernels drop
/// these results.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I32 wrapped_sum(I32 a, I32 b) noexcept {
    return static_cast<I32>(static_cast<U32>(a) + static_cast<U32>(b));
}

/// Constant factor of a multiply-add. The optimizer does not see the value, so it does not
/// replace the multiply-add by a shift and an addition.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE U32 plain_factor(U32 a) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__("" : "+s"(a));
#endif
    return a;
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE U32 high(U64 a) noexcept {
    return static_cast<U32>(a >> 32);
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE U32 low(U64 a) noexcept {
    return static_cast<U32>(a);
}

/// High word of a signed value as a signed 64-bit integer.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I64 signed_high(I64 a) noexcept {
    return static_cast<I64>(static_cast<I32>(high(static_cast<U64>(a))));
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I32 min_i(I32 a, I32 b) noexcept {
    return a < b ? a : b;
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I32 max_i(I32 a, I32 b) noexcept {
    return a > b ? a : b;
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE U32 min_u(U32 a, U32 b) noexcept {
    return a < b ? a : b;
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE U32 max_u(U32 a, U32 b) noexcept {
    return a > b ? a : b;
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE U64 double_bits(double x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(U64, x);
#else
    return std::bit_cast<U64>(x);
#endif
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double double_from_bits(U64 b) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(double, b);
#else
    return std::bit_cast<double>(b);
#endif
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I32 float_bits(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(I32, x);
#else
    return std::bit_cast<I32>(x);
#endif
}

/// Number of leading zeros of a > 0.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I32 leading_zeros(U32 a) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_clz(a);
#else
    return std::countl_zero(a);
#endif
}

/// Number of leading bits that are equal to the sign bit. 2^32 - 1 for the values 0 and -1.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE U32 sign_run(U32 a) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    U32 r = 0;
#if defined(__GFX11__) || defined(__GFX12__)
    __asm__("v_cls_i32 %0, %1" : "=v"(r) : "v"(a));
#else
    __asm__("v_ffbh_i32 %0, %1" : "=v"(r) : "v"(a));
#endif
    return r;
#else
    const U32 b = a ^ (0U - (a >> 31));
    return b == 0U ? 0xffffffffU : static_cast<U32>(std::countl_zero(b));
#endif
}

/// Number of leading bits of a 64-bit value that are equal to the sign bit, at most 32 when
/// the high word is a copy of the sign.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE U32 sign_run64(I64 a) noexcept {
    return min_u(sign_run(high(static_cast<U64>(a))), 32U);
}

/// Low word of the 64-bit value (h : l) shifted right by s, 0 <= s < 32.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE U32 funnel(U32 h, U32 l, U32 s) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_alignbit(h, l, s);
#else
    return static_cast<U32>(((static_cast<U64>(h) << 32) | l) >> s);
#endif
}

/// Estimate of 1 / a with an error of at most one unit in the last place.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float reciprocal_estimate(float a) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_rcpf(a);
#else
    return 1.0f / a;
#endif
}

/// Estimate of 1 / sqrt(a) with an error of at most one unit in the last place.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float rsqrt_estimate(float a) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_rsqf(a);
#else
    return static_cast<float>(1.0 / std::sqrt(static_cast<double>(a)));
#endif
}

/// (h : l) 2^-32 - a in units of 2^(s - 32), where a is the float32 number nearest to h < 2^31.
/// MSVC replaces the conversions int, float32, int by the first integer, although the
/// conversion to float32 rounds. The host thus uses a library function for the last one.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float rest_of_word(U32 h, U32 l, float a, U32 s) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const I32 whole = static_cast<I32>(a);
#else
    const I32 whole = static_cast<I32>(std::lrintf(a));
#endif
    return static_cast<float>(static_cast<I32>(funnel(h - static_cast<U32>(whole), l, s)));
}

/// Exponent e with |a| in [2^(e-1), 2^e).
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I32 float_exponent(float a) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_frexp_expf(a);
#else
    int e = 0;
    static_cast<void>(std::frexp(a, &e));
    return e;
#endif
}

/// Shift with a count that can be above 63. The count is not negative.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I64 shift_right(I64 a, I32 n) noexcept {
    return a >> (min_i(n, 63) & 63);
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE U64 shift_right(U64 a, I32 n) noexcept {
    return a >> (min_i(n, 63) & 63);
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I64 shift_left(I64 a, I32 n) noexcept {
    return static_cast<I64>(static_cast<U64>(a) << (n & 63));
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I64 select(bool c, I64 a, I64 b) noexcept {
    return c ? a : b;
}

/// Nearest integer of |a| < 2^22 without a float to integer conversion. The constant
/// 1.5 2^23 moves the integer part into the last bits of the float32 number.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I32 nearest_small(float a) noexcept {
    return wrapped_sum(float_bits(a + 0x1.8p23f), -0x4b400000);
}

/// Nearest integer of a float32 number with |a| < 2^31.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I32 nearest(float a) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    I32 r = 0;
    __asm__("v_cvt_nearest_i32_f32 %0, %1" : "=v"(r) : "v"(a));
    return r;
#elif defined(__HIP_DEVICE_COMPILE__)
    I32 r = 0;
    __asm__("v_cvt_rpi_i32_f32 %0, %1" : "=v"(r) : "v"(a));
    return r;
#else
    return static_cast<I32>(std::floor(static_cast<double>(a) + 0.5));
#endif
}

// ---------------------------------------------------------------------------
// Vectors
// ---------------------------------------------------------------------------

/// Exponent of a vector whose components are all zero or subnormal.
inline constexpr I32 kZeroExponent = -1083;
/// Smallest exponent of a vector with an infinite component or a NaN component.
inline constexpr I32 kNotFiniteExponent = 2047 - 1083;

struct Triple {
    I64 x, y, z;
};

/// Signed digits of three components, x = xh 2^32 + xl with |xl| <= 2^31.
struct Digits {
    I32 xh, yh, zh, xl, yl, zl;
};

/// Three components with one exponent: component = digits 2^e.
struct Vector {
    Digits d;
    I32 e;
};

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I32 digit_high(I64 a) noexcept {
    const U64 u = static_cast<U64>(a);
    return static_cast<I32>(high(u) + (low(u) >> 31));
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I32 digit_low(I64 a) noexcept {
    return static_cast<I32>(low(static_cast<U64>(a)));
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Digits digits(const Triple& a) noexcept {
    return {digit_high(a.x), digit_high(a.y), digit_high(a.z),
            digit_low(a.x), digit_low(a.y), digit_low(a.z)};
}

/// Exponent field of a float64 number.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I32 exponent_field(double x) noexcept {
    return static_cast<I32>((high(double_bits(x)) >> 20) & 0x7ffU);
}

/// x 2^(1083 - top) truncated to an integer. The exponent field of x is ex <= top, so the
/// magnitude of the result is below 2^61.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I64 to_fixed(double x, I32 ex, I32 top) noexcept {
    if (ex == 0) {
        return I64{0};
    }
    const U64 b = double_bits(x);
    const U32 h = (high(b) & 0xfffffU) | 0x100000U;
    const U64 m = (static_cast<U64>(funnel(h, low(b), 22)) << 32) | (low(b) << 10);
    const I64 v = static_cast<I64>(m >> (min_i(2 + top - ex, 63) & 63));
    const I64 s = static_cast<I64>(static_cast<I32>(high(b)) >> 31);
    return (v ^ s) - s;
}

/// Shift limit for the difference of two coordinates in a common unit (to_units). A smaller
/// difference has too few digits.
inline constexpr U32 kNearShiftLimit = 8;

/// x / 2^(top - 1082) truncated to an integer. A number with an exponent field much smaller
/// than top becomes zero. For numbers with exponent fields up to top, the difference of two
/// results is below 2^61, and a coordinate above 2^-7 of the largest one is exact.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I64 to_units(double x, I32 ex, I32 top) noexcept {
    if (ex == 0) {
        return I64{0};
    }
    const U64 b = double_bits(x);
    const U32 h = (high(b) & 0xfffffU) | 0x100000U;
    const U64 m = (static_cast<U64>(funnel(h, low(b), 24)) << 32) | (low(b) << 8);
    const I64 v = static_cast<I64>(m >> (min_i(top + 1 - ex, 63) & 63));
    const I64 s = static_cast<I64>(static_cast<I32>(high(b)) >> 31);
    return (v ^ s) - s;
}

/// Exponent field of a float64 number, or 2047 and more for an infinite, NaN or negative number.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I32 positive_field(double x) noexcept {
    return static_cast<I32>(high(double_bits(x)) >> 20);
}

/// Vector from three float64 numbers. The exponent is kZeroExponent when all of them are
/// zero, and at least kNotFiniteExponent when one of them is infinite or NaN.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vector make_vector(double x, double y, double z) noexcept {
    const I32 ex = exponent_field(x);
    const I32 ey = exponent_field(y);
    const I32 ez = exponent_field(z);
    const I32 top = max_i(max_i(ex, ey), ez);
    return {digits({to_fixed(x, ex, top), to_fixed(y, ey, top), to_fixed(z, ez, top)}), top - 1083};
}

/// Left shift that moves the largest component into [2^60, 2^61). The result is a large
/// unsigned number when no component has a magnitude of at least 2^32.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE U32 normal_shift(const Triple& a) noexcept {
    const U32 x = sign_run(high(static_cast<U64>(a.x)));
    const U32 y = sign_run(high(static_cast<U64>(a.y)));
    const U32 z = sign_run(high(static_cast<U64>(a.z)));
    return min_u(min_u(x, y), z) - 3U;
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Triple shift_left(const Triple& a, I32 n) noexcept {
    return {shift_left(a.x, n), shift_left(a.y, n), shift_left(a.z, n)};
}

/// a . b / 2^64
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I64 dot(const Digits& a, const Digits& b) noexcept {
    const I64 m = mad(a.xh, b.xl, mad(a.xl, b.xh, mad(a.yh, b.yl,
                  mad(a.yl, b.yh, mad(a.zh, b.zl, mad(a.zl, b.zh, I64{0}))))));
    return mad(a.xh, b.xh, mad(a.yh, b.yh, mad(a.zh, b.zh, signed_high(m))));
}

/// a . a / 2^64
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I64 norm_sq(const Digits& a) noexcept {
    const I64 m = mad(a.xh, a.xl, mad(a.yh, a.yl, mad(a.zh, a.zl, I64{0})));
    return mad(a.xh, a.xh, mad(a.yh, a.yh, mad(a.zh, a.zh, m >> 31)));
}

/// (a b + c d) / 2^64 from the digits of a, b, c and d.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I64 sum_of_products(
    I32 ah, I32 al, I32 bh, I32 bl, I32 ch, I32 cl, I32 dh, I32 dl) noexcept {
    const I64 m = mad(ah, bl, mad(al, bh, mad(ch, dl, mad(cl, dh, I64{0}))));
    return mad(ah, bh, mad(ch, dh, signed_high(m)));
}

/// -a for a low digit. The digit -2^31 has no negative; the change of one unit is far
/// below the truncation error of the products.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I32 negative_low(I32 a) noexcept {
    return -max_i(a, -0x7fffffff);
}

/// a x b / 2^64
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Triple cross(const Digits& a, const Digits& b) noexcept {
    const I32 nxl = negative_low(a.xl);
    const I32 nyl = negative_low(a.yl);
    const I32 nzl = negative_low(a.zl);
    return {sum_of_products(a.yh, a.yl, b.zh, b.zl, -a.zh, nzl, b.yh, b.yl),
            sum_of_products(a.zh, a.zl, b.xh, b.xl, -a.xh, nxl, b.zh, b.zl),
            sum_of_products(a.xh, a.xl, b.yh, b.yl, -a.yh, nyl, b.xh, b.xl)};
}

// ---------------------------------------------------------------------------
// Positive scalars
// ---------------------------------------------------------------------------

/// a b / 2^64 for a, b < 2^63. The error is below 2 units.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE U64 mul_high(U64 a, U64 b) noexcept {
    const U64 m = mad(high(a), low(b), mad(low(a), high(b), U64{0}));
    return mad(high(a), high(b), static_cast<U64>(high(m)));
}

/// Positive scalar m 2^e with m in [2^58, 2^59), or m = 0 with a very small exponent.
struct Scalar {
    U64 m;
    I32 e;
};

/// Scalar from a float64 number v >= 0. A subnormal number becomes zero.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Scalar make_scalar(double v) noexcept {
    const U64 b = double_bits(v);
    const I32 ex = static_cast<I32>((high(b) >> 20) & 0x7ffU);
    const U64 m = ((b & 0xfffffffffffffULL) | 0x10000000000000ULL) << 6;
    return {ex == 0 ? U64{0} : m, ex == 0 ? -(1 << 20) : ex - 1081};
}

/// 2^32 sqrt(d) as an integer for 2^56 <= d < 2^60. The result is in [2^60, 2^62).
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE U64 root(I64 d) noexcept {
    const U32 h = high(static_cast<U64>(d));
    const U32 l = low(static_cast<U64>(d));
    // d 2^-32 = a + b 2^-27, where a is the float32 number nearest to the high word. The
    // pair (g, r y / 2) approximates the root to about 2^-45, so n below is the nearest
    // integer of 2 sqrt(d).
    const float a = static_cast<float>(static_cast<I32>(h));
    const float b = rest_of_word(h, l, a, 5);
    const float y = rsqrt_estimate(a);
    const float g = a * y;
    const float r = ::fmaf(b, 0x1p-27f, ::fmaf(-g, g, a));
    const float s = y * 0x1p16f;
    const I32 n = wrapped_sum(static_cast<I32>(g * 0x1p17f), nearest_small(r * s));
    // The remainder p = 4 d - n^2 has a magnitude of at most n < 2^31, so the low words
    // give it without an error. The rest of the root is p / (2 n).
    const I32 p = static_cast<I32>((l << 2) - static_cast<U32>(n) * static_cast<U32>(n));
    const I32 f = static_cast<I32>(static_cast<float>(p) * s * 0.125f);
    return mad(static_cast<U32>(n), plain_factor(0x80000000U), static_cast<U64>(static_cast<I64>(f)));
}

/// Quotient u / v = k 2^(-31 - j) with k in about [2^60, 2^61).
struct Quotient {
    I64 k;
    I32 j;
};

/// Quotient of two integers, 2^50 <= u < 2^62 and 2^56 <= v < 2^62.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Quotient quotient(U64 u, U64 v) noexcept {
    // v 2^-32 = a + b 2^-25, where a is the float32 number nearest to the high word, and
    // u 2^-32 = c + d 2^-25. The pair quotient has an error of about 2^-44, so q below is
    // the nearest 30-bit integer.
    const U32 vh = high(v);
    const U32 vl = low(v);
    const float a = static_cast<float>(static_cast<I32>(vh));
    const float b = rest_of_word(vh, vl, a, 7);
    const float c = static_cast<float>(static_cast<I32>(high(u) & 0xffffff80U));
    const float d = static_cast<float>(funnel(high(u), low(u), 7));
    const float x = reciprocal_estimate(a);
    const float g = c * x;
    const float r = ::fmaf(::fmaf(-g, b, d), 0x1p-25f, ::fmaf(-g, a, c));
    const I32 j = 30 - float_exponent(g);
    const U32 q = static_cast<U32>(wrapped_sum(static_cast<I32>(::ldexpf(g, j)), nearest_small(::ldexpf(r * x, j))));
    // Remainder u 2^j - q v modulo 2^64. Its magnitude is at most v / 2 plus a small part,
    // so the signed 64-bit value is exact.
    const U32 nq = 0U - q;
    const U64 t = mad(nq, vl, u << (j & 63));
    const I32 rh = static_cast<I32>(high(t) + nq * vh - vl);
    const I32 f = static_cast<I32>(static_cast<float>(rh) * x * 0x1p31f);
    return {static_cast<I64>(mad(q, plain_factor(0x80000000U), static_cast<U64>(static_cast<I64>(f)))), j};
}

/// Digits of a quotient, value = q 2^-28 + f 2^-56 with |q| < 2^30 and |f| < 2^29.
struct RatioDigits {
    I32 q, f;
};

/// -u / v for |u / v| < 3.9 and 2^56 <= v < 2^62. The absolute error is below 2^-49.8, and its
/// root mean square is about 2^-53.6.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE RatioDigits negative_ratio(I64 u, U64 v) noexcept {
    // v 2^-32 = a + b 2^-25, where a is the float32 number nearest to the high word, and
    // u 2^-32 = c + d 2^-25. The pair quotient has an error of about 2^-40.
    const U32 vh = high(v);
    const U32 vl = low(v);
    const U32 uh = high(static_cast<U64>(u));
    const U32 ul = low(static_cast<U64>(u));
    const float a = static_cast<float>(static_cast<I32>(vh));
    const float b = rest_of_word(vh, vl, a, 7);
    const float c = static_cast<float>(static_cast<I32>(uh & 0xffffff80U));
    const float d = static_cast<float>(funnel(uh, ul, 7));
    const float x = reciprocal_estimate(a);
    const float g = -c * x;
    const float r = ::fmaf(::fmaf(g, b, d), 0x1p-25f, ::fmaf(g, a, c));
    const float w = x * 0x1p28f;
    const I32 q = wrapped_sum(nearest(g * 0x1p28f), wrapped_sum(float_bits(::fmaf(-r, w, 0x1.8p23f)), -0x4b400000));
    // q is an integer next to -2^28 u / v. The remainder 2^28 u + q v is below 1.1 v, so its
    // value modulo 2^64 is exact.
    const I64 t = mad(q, digit_low(static_cast<I64>(v)), static_cast<I64>(static_cast<U64>(u) << 28));
    const U32 rh = high(static_cast<U64>(t)) + static_cast<U32>(q) * static_cast<U32>(digit_high(static_cast<I64>(v)));
    return {q, static_cast<I32>(-static_cast<float>(static_cast<I32>(rh)) * w)};
}

// ---------------------------------------------------------------------------
// Products with float32 middle terms
// ---------------------------------------------------------------------------

/// Signed digits of three components and their float32 values. The low digits have a factor
/// that the function split gives them.
struct SplitVector {
    I32 xh, yh, zh;
    float xf, yf, zf, xl, yl, zl;
};

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE SplitVector split(const Triple& a) noexcept {
    const I32 xh = digit_high(a.x);
    const I32 yh = digit_high(a.y);
    const I32 zh = digit_high(a.z);
    return {xh, yh, zh, static_cast<float>(xh), static_cast<float>(yh), static_cast<float>(zh),
            static_cast<float>(digit_low(a.x)), static_cast<float>(digit_low(a.y)),
            static_cast<float>(digit_low(a.z))};
}

/// Digits for the second operand of dot. The factor 2^-32 of the middle products is in the
/// float32 values.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE SplitVector split_scaled(const Digits& a) noexcept {
    return {a.xh, a.yh, a.zh, static_cast<float>(a.xh) * 0x1p-32f, static_cast<float>(a.yh) * 0x1p-32f,
            static_cast<float>(a.zh) * 0x1p-32f, static_cast<float>(a.xl) * 0x1p-32f,
            static_cast<float>(a.yl) * 0x1p-32f, static_cast<float>(a.zl) * 0x1p-32f};
}

/// a . a / 2^64. The middle products have an error of about 2^-25 of their value, which is
/// 2^-54 of the result (root mean square).
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I64 norm_sq(const SplitVector& a) noexcept {
    const float m = ::fmaf(a.xf, a.xl, ::fmaf(a.yf, a.yl, a.zf * a.zl)) * 0x1p-31f;
    return mad(a.xh, a.xh, mad(a.yh, a.yh, mad(a.zh, a.zh, static_cast<I64>(static_cast<I32>(m)))));
}

/// a . b / 2^64 with b from split_scaled.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I64 dot(const SplitVector& a, const SplitVector& b) noexcept {
    const float m = ::fmaf(a.xf, b.xl, ::fmaf(a.xl, b.xf, ::fmaf(a.yf, b.yl,
                    ::fmaf(a.yl, b.yf, ::fmaf(a.zf, b.zl, a.zl * b.zf)))));
    return mad(a.xh, b.xh, mad(a.yh, b.yh, mad(a.zh, b.zh, static_cast<I64>(static_cast<I32>(m)))));
}

/// Sum of scalar terms w k with a running exponent. The products of the high digits and the
/// middle products have separate sums, so a term needs no 64-bit addition. The value of the
/// sum is (hi + mid 2^-28) 2^e. A term adds at most 2^56 to hi and 2^58.2 to mid: call carry()
/// after at most 24 terms, and empty the sum after at most 120 terms.
struct ScalarSum {
    I64 hi, mid;
    I32 e;

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE ScalarSum zero() noexcept {
        return {0, 0, -(1 << 22)};
    }

    /// Add w (q 2^-28 + f 2^-56) 2^ew with |w| < 2^55. The unit of the sum follows the largest
    /// ew, so a weight must have a magnitude of at least 2^54, or it is zero with a small ew.
    TENUON_HD TENUON_FORCEINLINE void add(I64 w, I32 ew, const RatioDigits& k) noexcept {
        // n + 1 is the shift of w. The last bit of the shifted weight rounds it.
        I32 n = e - ew - 1;
        if (n < 0) [[unlikely]] {
            const I32 up = 1 - n;
            hi = shift_right(hi, up);
            mid = shift_right(mid, up);
            e += up;
            n = 1;
        }
        const U64 s = static_cast<U64>(shift_right(w, n));
        const I32 wh = static_cast<I32>(funnel(high(s), low(s), 29));
        const I32 wl = static_cast<I32>(((low(s) & 0x1fffffffU) + 1U) >> 1);
        hi = mad(wh, k.q, hi);
        mid = mad(wl, k.q, mad(wh, k.f, mid));
    }

    TENUON_HD TENUON_FORCEINLINE void carry() noexcept {
        hi += mid >> 28;
        mid = static_cast<I64>(low(static_cast<U64>(mid)) & 0xfffffffU);
    }
};

// ---------------------------------------------------------------------------
// Sums of vectors
// ---------------------------------------------------------------------------

/// Sum of vectors c k with a running exponent. A term has at most 55 bits, so 128 terms
/// fit between two calls of settle().
struct Sum {
    I64 x, y, z;
    I32 e;

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE Sum zero() noexcept {
        return {0, 0, 0, -(1 << 22)};
    }

    /// Add c k 2^(ep - 64) with |c| < 2^61 and 0 <= k < 1.01 2^61. The flag skip drops the term.
    TENUON_HD TENUON_FORCEINLINE void add(const Digits& c, I64 k, I32 ep, bool skip) noexcept {
        I32 n = skip ? 63 : e - ep;
        if (n < 3) [[unlikely]] {
            // The term is larger than every earlier term: use a larger unit.
            const I32 up = 5 - n;
            x = shift_right(x, up);
            y = shift_right(y, up);
            z = shift_right(z, up);
            e += up;
            n = 5;
        }
        const I64 s = shift_right(k, n);
        const I32 kh = digit_high(s);
        const I32 kl = digit_low(s);
        constexpr I64 kHalf = I64{1} << 31;
        x = mad(c.xh, kh, x + signed_high(mad(c.xh, kl, mad(c.xl, kh, kHalf))));
        y = mad(c.yh, kh, y + signed_high(mad(c.yh, kl, mad(c.yl, kh, kHalf))));
        z = mad(c.zh, kh, z + signed_high(mad(c.zh, kl, mad(c.zl, kh, kHalf))));
    }

    /// Make room for the next 128 terms.
    TENUON_HD TENUON_FORCEINLINE void settle() noexcept {
        const U32 r = min_u(min_u(sign_run(high(static_cast<U64>(x))), sign_run(high(static_cast<U64>(y)))),
                            sign_run(high(static_cast<U64>(z))));
        if (r < 3U) {
            x >>= 3;
            y >>= 3;
            z >>= 3;
            e += 3;
        }
    }
};

/// Factor for to_double: a float64 number s = +-m 2^e with m in [2^62, 2^63).
struct Factor {
    U64 m;
    I32 e;
    U32 sign;
};

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Factor make_factor(double s) noexcept {
    const U64 b = double_bits(s);
    const I32 ex = static_cast<I32>((high(b) >> 20) & 0x7ffU);
    const U64 m = ((b & 0xfffffffffffffULL) | 0x10000000000000ULL) << 10;
    return {ex == 0 ? U64{0} : m, ex - 1085, high(b) & 0x80000000U};
}

/// The float64 number nearest to v 2^e s. The relative error is below 2^-52.9.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double to_double(I64 v, I32 e, const Factor& s) noexcept {
    const I64 sign = static_cast<I64>(static_cast<I32>(high(static_cast<U64>(v))) >> 31);
    const U64 a = static_cast<U64>((v ^ sign) - sign);
#if defined(__HIP_DEVICE_COMPILE__)
    const I32 z = __builtin_clzll(a | 1U) - 1;
#else
    const I32 z = std::countl_zero(a | 1U) - 1;
#endif
    // p is in [2^60, 2^62): one more shift gives 53 bits and the rounding bit.
    const U64 p = mul_high(a << (z & 63), s.m);
    const I32 top = static_cast<I32>(high(p) >> 29);
    const U64 q = ((p >> ((7 + top) & 63)) + 1U) >> 1;
    const I32 ex = 1023 + 52 + 72 + top + e - z + s.e;
    if (static_cast<U32>(ex - 1) > 2044U) [[unlikely]] {
        // The result is subnormal, or it overflows.
        const double d = ::ldexp(static_cast<double>(q), ex - 1075);
        return (sign < 0) != (s.sign != 0U) ? -d : d;
    }
    const U32 h = high(q) + (static_cast<U32>(ex - 1) << 20);
    const U32 g = (h | (static_cast<U32>(sign) & 0x80000000U)) ^ s.sign;
    return double_from_bits(p == 0U ? U64{0} : (static_cast<U64>(g) << 32) | low(q));
}

/// The float64 number next to the value of a sum times 2^e s.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double to_double(const ScalarSum& a, I32 e, const Factor& s) noexcept {
    // Move the sum so that its magnitude is in [2^58, 2^62) or its last bit is the last bit
    // of the middle sum.
    const I64 h = a.hi + (a.mid >> 28);
    const U32 l = low(static_cast<U64>(a.mid)) & 0xfffffffU;
    const I32 up = min_i(static_cast<I32>(min_u(sign_run64(h), 31U)) - 3, 28);
    const I32 n = max_i(up, 0);
    return to_double(shift_left(h, n) + static_cast<I64>(static_cast<U64>(l) << n >> 28), a.e + e - n, s);
}

}  // namespace tenuon::ops::fixed

#endif  // !defined(__CUDACC__)
