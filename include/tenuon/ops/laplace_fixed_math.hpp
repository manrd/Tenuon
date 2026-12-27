// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// 64-bit fixed-point functions for the Laplace kernels on GPUs with slow float64 units.
//
// Many GPUs execute one float64 instruction in the time of 16 to 32 float32 instructions. A
// product of two 64-bit integers needs three or four 32-bit multiply-add instructions, which
// is about half of this time, and an addition needs two instructions. So fixed-point numbers
// are faster when the range of the values is known. Their resolution is 2^-58 to 2^-62, which
// is finer than the resolution of float64 numbers near 1.
//
// The functions take start values from float32 instructions and correct them with exact
// integer residuals.
//   - J.-M. Muller, "Elementary Functions: Algorithms and Implementation", 3rd ed.,
//     Birkhauser, 2016 (table methods, Newton iterations with a residual).
//   - D. E. Knuth, The Art of Computer Programming, vol. 2, 3rd ed., Addison-Wesley, 1997,
//     section 4.3 (multiple-precision products).

#include <bit>
#include <cmath>
#include <cstdint>

#include "tenuon/core/config.hpp"
#include "tenuon/ops/laplace_fixed_tables.hpp"
#include "tenuon/ops/laplace_gpu_math.hpp"

namespace tenuon::ops::detail {

/// High word of a 64-bit number.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::uint32_t high_word(std::uint64_t a) noexcept {
    return static_cast<std::uint32_t>(a >> 32);
}

/// Low word of a 64-bit number.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::uint32_t low_word(std::uint64_t a) noexcept {
    return static_cast<std::uint32_t>(a);
}

/// Exact product of two 32-bit numbers.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::uint64_t wide_product(
    std::uint32_t a, std::uint32_t b) noexcept {
    return static_cast<std::uint64_t>(a) * b;
}

/// Exact product of two signed 32-bit numbers.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t wide_product_signed(
    std::int32_t a, std::int32_t b) noexcept {
    return static_cast<std::int64_t>(a) * b;
}

/// Number of leading zeros. Zero gives 31.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE int leading_zeros(std::uint32_t a) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_clz(a | 1U);
#else
    return std::countl_zero(a | 1U);
#endif
}

/// Number of leading zeros. Zero gives 63.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE int leading_zeros(std::uint64_t a) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_clzll(a | 1U);
#else
    return std::countl_zero(a | 1U);
#endif
}

/// a b 2^-32 rounded down.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::uint64_t scale_fixed(
    std::uint64_t a, std::uint32_t b) noexcept {
    return wide_product(high_word(a), b) + high_word(wide_product(low_word(a), b));
}

/// a b 2^-64 for a, b < 2^63. The result is at most two units too small.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::uint64_t mul_high_fixed(
    std::uint64_t a, std::uint64_t b) noexcept {
    const std::uint64_t cross =
        wide_product(high_word(a), low_word(b)) + wide_product(low_word(a), high_word(b));
    return wide_product(high_word(a), high_word(b)) + high_word(cross);
}

/// Signed number h 2^32 + 4 l with 0 <= l < 2^30. The parts are factors of signed products.
/// The two lowest bits are lost.
struct FixedParts {
    std::int32_t h;
    std::int32_t l;
};

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FixedParts split_fixed(std::int64_t a) noexcept {
    const std::uint64_t u = static_cast<std::uint64_t>(a);
    return {static_cast<std::int32_t>(high_word(u)), static_cast<std::int32_t>(low_word(u) >> 2)};
}

/// Parts of a number between 0 and 2^63. The compiler sees that both parts are not negative.
/// So it selects a signed 32-bit multiply-add also when the number is a constant of a loop.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FixedParts split_positive(std::int64_t a) noexcept {
    const std::uint64_t u = static_cast<std::uint64_t>(a);
    return {static_cast<std::int32_t>(high_word(u) & 0x7FFFFFFFU), static_cast<std::int32_t>(low_word(u) >> 2)};
}

/// Sum of products 2^-64. It is at most two units for each product too small.
///
/// The sum of the magnitudes of all high parts must be below 2^33. Then `cross` cannot
/// overflow. Two products always fulfil this.
struct FixedSum {
    std::int64_t high = 0;
    std::int64_t cross = 0;  // In units of 2^-30.

    TENUON_HD TENUON_FORCEINLINE void add(const FixedParts& a, const FixedParts& b) noexcept {
        high += wide_product_signed(a.h, b.h);
        cross += wide_product_signed(a.h, b.l);
        cross += wide_product_signed(a.l, b.h);
    }

    TENUON_HD TENUON_FORCEINLINE void subtract(const FixedParts& a, const FixedParts& b) noexcept {
        high -= wide_product_signed(a.h, b.h);
        cross -= wide_product_signed(a.h, b.l);
        cross -= wide_product_signed(a.l, b.h);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t value() const noexcept {
        return high + (cross >> 30);
    }
};

/// Sum of squares 2^-64.
struct FixedSquares {
    std::int64_t high = 0;
    std::int64_t cross = 0;  // In units of 2^-29.

    TENUON_HD TENUON_FORCEINLINE void add(const FixedParts& a) noexcept {
        high += wide_product_signed(a.h, a.h);
        cross += wide_product_signed(a.h, a.l);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::uint64_t value() const noexcept {
        return static_cast<std::uint64_t>(high + (cross >> 29));
    }
};

/// x 2^s rounded towards zero, for |x 2^s| < 2^63. The argument `top` is 1085 - s.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t fixed_from_f64(double x, std::uint32_t top) noexcept {
    const std::uint64_t b = bits_of_f64(x);
    const std::uint32_t h = high_word(b);
    const std::uint32_t right = top - ((h >> 20) & 0x7FFU);
    const std::uint64_t m = ((b & 0x000FFFFFFFFFFFFFULL) | 0x0010000000000000ULL) << 10;
    const std::int64_t u = static_cast<std::int64_t>(m >> (right < 63U ? right : 63U));
    const std::int64_t sign = static_cast<std::int64_t>(static_cast<std::int32_t>(h) >> 31);
    return (u ^ sign) - sign;
}

/// x 2^e for x > 0 as a rounded double. Zero gives a number below 2^e.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double f64_from_fixed(std::uint64_t x, int e) noexcept {
    const int lz = leading_zeros(x);
    const std::uint64_t m = x << lz;
    // The leading bit of the mantissa adds one to the exponent.
    const std::uint32_t exponent = static_cast<std::uint32_t>(1085 + e - lz) << 20;
    return f64_of_bits((m >> 11) + ((m >> 10) & 1U) + (static_cast<std::uint64_t>(exponent) << 32));
}

/// Signed version of f64_from_fixed.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double f64_from_signed_fixed(std::int64_t x, int e) noexcept {
    const std::int64_t sign = x >> 63;
    const double a = f64_from_fixed(static_cast<std::uint64_t>((x ^ sign) - sign), e);
    return f64_of_bits(bits_of_f64(a) | (static_cast<std::uint64_t>(sign) & 0x8000000000000000ULL));
}

/// Square root in units of 2^-61 of a number x in units of 2^-58, 2^32 <= x < 2^60.
///
/// Let m = 4^k x be between 1 and 4 and g a float32 number below sqrt(m) by one to three units
/// 2^-23. Then sqrt(m) = g + d / (g + sqrt(m)) with the residual d = m - g^2. The residual is
/// below 2^43 units of 2^-62, so the lower part of m and g^2 gives it exactly. The reciprocal of
/// g + sqrt(m) is y / 2 (1 + t), where y is the float32 estimate of 1 / sqrt(m) and
/// t = 1 - y g - d y^2 / 4 is a small float32 number.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::uint64_t sqrt_fixed(std::uint64_t x) noexcept {
    const std::uint32_t shift = static_cast<std::uint32_t>(leading_zeros(high_word(x))) & 30U;
    const std::uint64_t m = x << shift;
    const float m32 = static_cast<float>(high_word(m)) * 0x1p-30F;
    const float y = ::fminf(rsqrt_seed_f32(m32), 1.0F);
    const float g0 = m32 * y;
    const float g1 = ::fmaf(::fmaf(-g0, g0, m32) * 0.5F, y, g0);
    const std::uint32_t g = bits_of_f32(g1) - 0x3F000002U;  // Units of 2^-23.
    const std::uint32_t g24 = g & 0xFFFFFFU;
    const std::uint64_t residual = m - (static_cast<std::uint64_t>(g24 * g24) << 16);
    const std::uint32_t d = static_cast<std::uint32_t>(residual >> 11);  // Units of 2^-51.
    const float rest = static_cast<float>(static_cast<std::uint32_t>(residual) & 0x7FFU);
    // First term d y / 2, and the sum of the two small terms in units of 2^-63.
    const std::uint32_t y24 = bits_of_f32(y) - 0x3E800000U;  // y 2^24
    const float t0 = ::fmaf(-y * 0x1p-23F, static_cast<float>(g), 1.0F);
    const float c = static_cast<float>(d) * y * 0x1p11F;
    const float t = ::fmaf(c * -0x1p-64F, y, t0);
    const float small = ::fmaf(c, t, rest * y);
    const std::uint64_t s = (static_cast<std::uint64_t>(g << 8) << 32) + (wide_product(d, y24) >> 13) +
                            static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int32_t>(small)));
    return s >> (shift >> 1);
}

/// atanh(n / d) (kSign = 1) or atan(n / d) (kSign = -1) in units of 2^-62, for |n / d| < 1 / 256
/// and d >= 2^32.
///
/// The integer r is an estimate of the reciprocal of d that is always too small, so
/// d r = 1 - e with a residual e between 2^-23 and 2^-20. With q = n r and z = q^2 the series is
///   q [1 + e + e^2 + kSign z (1/3 + e) + z^2 / 5 + kSign z^3 / 7].
/// The bracket minus 1 is a 32-bit number in units of 2^-48.
///
/// The number n can have `fine` additional bits, which the result then also has. This changes only
/// the factor of z.
template <int kSign>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t odd_series_fixed(
    std::int64_t n, std::uint64_t d, std::uint32_t fine = 0U) noexcept {
    constexpr float kS = static_cast<float>(kSign);
    const int lz = leading_zeros(high_word(d));
    d <<= lz;
    n = static_cast<std::int64_t>(static_cast<std::uint64_t>(n) << lz);
    const float r32 = reciprocal_seed_f32(static_cast<float>(high_word(d))) * 0x1p62F;
    const std::uint32_t r = static_cast<std::uint32_t>(r32) - 512U;  // 2^94 / d
    const std::uint32_t e = static_cast<std::uint32_t>((0x4000000000000000ULL - scale_fixed(d, r)) >> 14);
    const std::uint64_t un = static_cast<std::uint64_t>(n);
    const std::int64_t q = wide_product_signed(static_cast<std::int32_t>(high_word(un)), static_cast<std::int32_t>(r)) +
                           static_cast<std::int64_t>(high_word(wide_product(low_word(un), r)));
    const std::int32_t q32 = static_cast<std::int32_t>(q >> 23);
    const std::uint32_t z =
        static_cast<std::uint32_t>(static_cast<std::uint64_t>(wide_product_signed(q32, q32)) >> 30) >>
        (fine < 15U ? 2U * fine : 31U);
    const float e32 = static_cast<float>(e);
    const float z32 = static_cast<float>(z);
    const float zs = z32 * 0x1p-48F;
    const float small = ::fmaf(z32, zs * ::fmaf(zs, kS / 7.0F, 0.2F), e32 * ::fmaf(e32, 0x1p-48F, kS * zs));
    const std::int32_t third = static_cast<std::int32_t>(high_word(wide_product(z, 0x55555556U)));
    const std::int32_t sum =
        static_cast<std::int32_t>(e) + (kSign > 0 ? third : -third) + static_cast<std::int32_t>(small);
    return q + (wide_product_signed(q32, sum) >> 25);
}

/// ln((s + d) / (s - d)) / 2 = atanh(d / s) in units of 2^-61, for 0 <= d < s < 2^63 - d.
/// `ok` becomes false when the ratio is above 1024.
///
/// A table gives a number t near the reciprocal of the ratio, and the rest is
/// atanh((t (s + d) - (s - d)) / (t (s + d) + (s - d))).
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t half_log_ratio_fixed(
    std::uint64_t s, std::uint64_t d, bool& ok) noexcept {
    const std::uint64_t a = s + d;
    const std::uint64_t b = s - d;
    const float ratio = ::fmaf(
        static_cast<float>(high_word(a)), reciprocal_seed_f32(static_cast<float>(high_word(b))), 0x1p-20F);
    const std::uint32_t k = (bits_of_f32(ratio) - 0x3F800000U) >> 17;
    const bool inside = k < kRatioNodes;
    ok = ok & inside;
    const RatioNode& node = kRatioTable[inside ? k : 0U];
    const std::uint64_t base = (static_cast<std::uint64_t>(node.high) << 32) | node.low;
    const std::uint64_t at = scale_fixed(a, node.t);
    return static_cast<std::int64_t>(base) + (odd_series_fixed<1>(static_cast<std::int64_t>(at - b), at + b) >> 1);
}

/// Angle of the vector (x, y 2^-fine) with y >= 0. The larger component is between 2^40 and 2^62.
///
/// The result has the unit 2^-(61 + extra) with extra <= fine. For an angle below 1/512 the
/// function uses as many of the additional bits of y as the series permits, so the result keeps its
/// relative precision. Else `extra` is zero.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::uint64_t angle_fixed(
    std::uint64_t y, std::uint32_t fine, std::int64_t x, std::uint32_t& extra) noexcept {
    constexpr std::uint64_t kHalfPi = 0x3243F6A8885A308DULL;
    const std::int64_t sign = x >> 63;
    const std::uint64_t ax = static_cast<std::uint64_t>((x ^ sign) - sign);
    const bool neg = sign != 0;
    // y 2^-drop is below |x| / 256.
    const int drop = leading_zeros(high_word(ax)) + 9 - leading_zeros(high_word(y));
    const bool small = !neg & (drop < static_cast<int>(fine));
    const std::uint32_t right = small ? static_cast<std::uint32_t>(drop > 0 ? drop : 0) : fine;
    extra = fine - right;
    const std::uint64_t ay = y >> (right & 63U);
    const bool swap = ay > ax;
    const std::uint64_t a = swap ? ax : ay;
    const std::uint64_t b = swap ? ay : ax;
    const float jf = ::fmaf(static_cast<float>(high_word(a)) * 256.0F,
                            reciprocal_seed_f32(static_cast<float>(high_word(b))), 0.5F);
    const std::uint32_t j0 = static_cast<std::uint32_t>(jf);
    const std::uint32_t j = small ? 0U : (j0 < 255U ? j0 : 255U);
    const std::uint32_t c = j << 24;
    const std::int64_t num = static_cast<std::int64_t>(a - scale_fixed(b, c));
    const std::uint64_t den = b + scale_fixed(a, c);
    const std::int64_t t =
        static_cast<std::int64_t>(kFixedAtanTable[j]) + (odd_series_fixed<-1>(num, den, extra) >> 1);
    const std::uint64_t base = swap ? kHalfPi : (neg ? 2U * kHalfPi : 0U);
    const std::int64_t minus = (swap != neg) ? -1 : 0;
    return base + static_cast<std::uint64_t>((t ^ minus) - minus);
}

}  // namespace tenuon::ops::detail
