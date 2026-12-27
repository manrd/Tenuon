// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Float64 functions with float32 start values for the Laplace kernels on GPUs.
//
// Many GPUs execute one float64 instruction in the time of 16 to 32 float32 or integer
// instructions. The functions here find the table index, the start value of a reciprocal
// and the small terms of a series in float32. They use float64 instructions only for the
// terms that need float64 precision. Integer instructions convert between the formats.
// The results have an error of a few units in the last place of float64.
//   - P. T. P. Tang, "Table-lookup algorithms for elementary functions and their error
//     analysis", Proc. 10th IEEE Symposium on Computer Arithmetic, 1991, pp. 232-236.
//   - J.-M. Muller, "Elementary Functions: Algorithms and Implementation", 3rd ed.,
//     Birkhauser, 2016 (Newton iterations with a residual, range reduction).

#include <cmath>
#include <cstdint>

#include "tenuon/core/config.hpp"
#include "tenuon/ops/laplace_gpu_tables.hpp"

namespace tenuon::ops::detail {

/// Bit pattern of a double.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::uint64_t bits_of_f64(double x) noexcept {
    return __builtin_bit_cast(std::uint64_t, x);
}

/// Double with the given bit pattern.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double f64_of_bits(std::uint64_t b) noexcept {
    return __builtin_bit_cast(double, b);
}

/// Bit pattern of a float.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::uint32_t bits_of_f32(float x) noexcept {
    return __builtin_bit_cast(std::uint32_t, x);
}

/// Float with the given bit pattern.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float f32_of_bits(std::uint32_t b) noexcept {
    return __builtin_bit_cast(float, b);
}

/// High word of a double.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::uint32_t high_bits_f64(double x) noexcept {
    return static_cast<std::uint32_t>(bits_of_f64(x) >> 32);
}

/// Float32 value of a positive double between 2^-126 and 2^128, rounded towards zero.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float f32_from_pos_f64(double x) noexcept {
    const std::uint32_t t = static_cast<std::uint32_t>(bits_of_f64(x) >> 29) - 0xC0000000U;
    return f32_of_bits(t);
}

/// Float32 value of a double with a magnitude between 2^-126 and 2^128, rounded towards
/// zero. Smaller magnitudes (also zero) give a value of the order of 2^-126.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float f32_from_f64(double x) noexcept {
    const std::uint64_t b = bits_of_f64(x);
    const std::uint32_t h = static_cast<std::uint32_t>(b >> 32);
    const std::uint32_t a = h & 0x7FFFFFFFU;
    const std::uint32_t c = (a > 0x38100000U) ? a : 0x38100000U;
    const std::uint32_t t =
        static_cast<std::uint32_t>(((static_cast<std::uint64_t>(c) << 32) | (b & 0xFFFFFFFFU)) >> 29) -
        0xC0000000U;
    return f32_of_bits((t & 0x7FFFFFFFU) | (h & 0x80000000U));
}

/// Double value of a positive normal float.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double f64_from_pos_f32(float x) noexcept {
    const std::uint32_t b = bits_of_f32(x);
    return f64_of_bits((static_cast<std::uint64_t>((b >> 3) + 0x38000000U) << 32) |
                       static_cast<std::uint64_t>(b << 29));
}

/// x 2^n for a normal result, with `shift` = n 2^20. Zero, infinity and NaN do not change.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double shift_exponent_f64(double x, std::uint32_t shift) noexcept {
    const std::uint64_t b = bits_of_f64(x);
    const std::uint32_t h = static_cast<std::uint32_t>(b >> 32);
    const std::uint32_t add = (((h + 0x00100000U) & 0x7FE00000U) != 0U) ? shift : 0U;
    return f64_of_bits((static_cast<std::uint64_t>(h + add) << 32) | static_cast<std::uint32_t>(b));
}

/// Float32 estimate of 1 / x with an error of about one unit in the last place.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float reciprocal_seed_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_rcpf(x);
#else
    return 1.0F / x;
#endif
}

/// Float32 estimate of 1 / sqrt(x) with an error of about one unit in the last place.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float rsqrt_seed_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_rsqf(x);
#else
    return 1.0F / ::sqrtf(x);
#endif
}

/// Float32 logarithm to the base 2 of a normal positive number, for table indices.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float log2_seed_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_logf(x);
#else
    return ::log2f(x);
#endif
}

/// Correction of a float32 root: (1 - e)^(-1/2) for m = 1 + e with -2^-20 < e < 0.
///
/// The series 1 + e / 2 + 3 e^2 / 8 has an error below 2^-61. Its value is in the binade of
/// 1/2 like m, so the bits come from m: a shift gives e / 2, and an integer addition to the
/// low word adds the second power in units of 2^-53. The high word is always the same,
/// because |e| 2^52 is between 2^28 and 2^32.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double root_factor_f64(double m) noexcept {
    const std::uint32_t half = static_cast<std::uint32_t>(bits_of_f64(m) >> 1);
    const float a = static_cast<float>(0U - half);  // -e 2^52
    const float w = ::fmaf(a * (0.375F * 0x1p-51F), a, 0.75F);
    return f64_of_bits(0x3FEFFFFF00000000ULL | (half + static_cast<std::uint32_t>(w)));
}

/// Start value of 1 / sqrt(x) in float32, slightly above the exact value.
///
/// The hardware estimate has an error of one unit in the last place, and the conversion of x
/// to float32 increases it by less than half a unit. With two units more, the residual
/// e = 1 - x y^2 is always negative and above -2^-20.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float rsqrt_start_f32(float x) noexcept {
    return f32_of_bits(bits_of_f32(rsqrt_seed_f32(x)) + 2U);
}

/// Square root of x, 2^-100 < x < 2^100, and its float32 value.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double sqrt_seeded_f64(double x, float& r32) noexcept {
    const float x32 = f32_from_pos_f64(x);
    const float y32 = rsqrt_start_f32(x32);
    const double y = f64_from_pos_f32(y32);
    const double g = x * y;
    r32 = x32 * y32;
    return g * root_factor_f64(::fma(-g, y, 2.0));
}

/// Reciprocal square root of x, 2^-100 < x < 2^100.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double rsqrt_seeded_f64(double x) noexcept {
    const double y = f64_from_pos_f32(rsqrt_start_f32(f32_from_pos_f64(x)));
    return y * root_factor_f64(::fma(-(x * y), y, 2.0));
}

/// s / x for 2^-100 < x < 2^100.
///
/// The start value r of 1 / x is two units above the hardware estimate, so 2 - x r = 1 + e has a
/// residual e between -2^-21 and -2^-24. An integer addition to its low word adds e^2, which
/// gives 1 / (1 - e) with an error below 2^-62.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double scaled_reciprocal_f64(double x, double s) noexcept {
    const float r32 = reciprocal_seed_f32(f32_from_pos_f64(x));
    const double r = f64_from_pos_f32(f32_of_bits(bits_of_f32(r32) + 2U));
    const std::uint32_t low = static_cast<std::uint32_t>(bits_of_f64(::fma(-x, r, 2.0)));
    const float a = static_cast<float>(0U - low);  // -e 2^53
    const std::uint32_t sum = low + static_cast<std::uint32_t>(::fmaf(a * 0x1p-53F, a, 0.5F));
    return (s * r) * f64_of_bits(0x3FEFFFFF00000000ULL | sum);
}

/// 3 / x and x^(-3/2) for 2^-100 < x < 2^100.
///
/// Let y be the float32 start value of 1 / sqrt(x) and p = y^2, which is exact. The residual
/// e = 1 - x p is negative and above 2^-20, and m = 2 - x p = 1 + e has units of 2^-53. Then
///   3 / x = p (3 + 3 e + 3 e^2)  and  x^(-3/2) = p y (1 + 3 e / 2 + 15 e^2 / 8)
/// with errors below 2^-59. Integer instructions make both factors from the bits of m. The
/// results have relative errors below 2.5 and 4 units of 2^-53.
TENUON_HD TENUON_FORCEINLINE void inverse_powers_f64(double x, double& three_inv, double& inv32) noexcept {
    const double y = f64_from_pos_f32(rsqrt_start_f32(f32_from_pos_f64(x)));
    const double p = y * y;
    const double m = ::fma(-x, p, 2.0);
    const std::uint32_t a = 0U - static_cast<std::uint32_t>(bits_of_f64(m) >> 1);  // -e 2^52
    const float af = static_cast<float>(a);
    const float e2 = (af * 0x1p-52F) * af;  // e^2 2^52
    // 3 |e| 2^52, and the second powers in units of 2^-51 and 2^-53. The constants round the
    // results and remove the mean error of the shifts.
    const std::uint64_t e3 = static_cast<std::uint64_t>(a) * 3U;
    const std::uint32_t c1 = static_cast<std::uint32_t>(::fmaf(e2, 1.5F, 0.625F));
    const std::uint32_t c2 = static_cast<std::uint32_t>(::fmaf(e2, 3.75F, 1.25F));
    three_inv = p * f64_of_bits(0x4008000000000000ULL - ((e3 >> 1) - c1));
    inv32 = (p * y) * f64_of_bits(0x3FF0000000000000ULL - (e3 - c2));
}

/// ln(x) / 2 for 2^-1000 < x < 2^1000, with an absolute error below 2^-49.
///
/// With x = 2^k m and c just above 1 / (1 + j / 256) for the leading 8 bits j of the fraction,
/// ln(x) = k ln 2 - ln c + ln(1 + r), where r = m c - 1 is between 0 and 2^-8. The series is
/// ln(1 + r) / 2 = r / 2 - r^2 (1/4 + s), s = -r / 6 + r^2 / 8 - r^3 / 10. Float32 instructions
/// give s, and an integer subtraction adds it to the bits of 1/4.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double half_log_f64(double x) noexcept {
    constexpr double kHalfLn2 = 0.34657359027997265470861606072909;
    const std::uint64_t b = bits_of_f64(x);
    const std::uint32_t h = static_cast<std::uint32_t>(b >> 32);
    const std::uint32_t j = (h >> 12) & 255U;
    const float k = static_cast<float>(static_cast<std::int32_t>(h >> 20) - 1023);
    const std::uint32_t kb = bits_of_f32(k);
    // Float64 value of k. Zero becomes 2^-127, which does not change the result.
    const double kd = f64_of_bits(
        static_cast<std::uint64_t>((((kb & 0x7FFFFFFFU) >> 3) + 0x38000000U) | (kb & 0x80000000U)) << 32);
    const double m = f64_of_bits((b & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL);
    const double r = ::fma(m, f64_from_pos_f32(kLogReciprocal[j]), -1.0);
    const float r32 = f32_from_f64(r);
    const float s = r32 * ::fmaf(r32, ::fmaf(r32, 0.1F, -0.125F), 1.0F / 6.0F);
    const std::uint64_t units = static_cast<std::uint64_t>(static_cast<std::uint32_t>(s * 0x1p41F)) << 14;
    const double g = f64_of_bits(0x3FD0000000000000ULL - units);
    return ::fma(-(r * r), g, ::fma(0.5, r, ::fma(kd, kHalfLn2, kHalfLogTable[j])));
}

/// base + atanh(n / d) (kSign = 1) or base + atan(n / d) (kSign = -1) for |n / d| < 1/127 and
/// 2^-100 < d < 2^100.
///
/// The start value r of the reciprocal is two units above the hardware estimate, so
/// m = 2 - d r = 1 + e has a residual e between -2^-21 and -2^-24. With q = n r and z = q^2
/// the series of the exact quotient q / (1 - e) is
///   q [1 + e + kSign z / 3 + w],  w = e^2 + kSign z e + z^2 (1/5 + e) + kSign z^3 / 7.
/// The sum w is below 2^-30 and needs 24 bits only. Float32 instructions give it in units of
/// 2^-53, and an integer addition to the low word of m adds it. The high word of m is always
/// the same, because |e| 2^53 is between 2^29 and 2^32.
template <int kSign>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double odd_series_f64(double n, double d, double base) noexcept {
    constexpr float kS = static_cast<float>(kSign);
    const float r32 = reciprocal_seed_f32(f32_from_pos_f64(d));
    const double r = f64_from_pos_f32(f32_of_bits(bits_of_f32(r32) + 2U));
    const std::uint32_t low = static_cast<std::uint32_t>(bits_of_f64(::fma(-d, r, 2.0)));
    const double q = n * r;
    const double z = q * q;
    const float a = static_cast<float>(0U - low);  // -e 2^53
    const float z32 = f32_from_f64(z);
    const float p = ::fmaf(z32, kS / 7.0F, ::fmaf(a, -0x1p-53F, 0.2F));
    const float w = ::fmaf(a, ::fmaf(a, 0x1p-53F, -kS * z32), (z32 * 0x1p53F) * (z32 * p));
    const std::uint32_t sum = low + static_cast<std::uint32_t>(static_cast<std::int32_t>(w));
    return ::fma(q, ::fma(z, kSign / 3.0, f64_of_bits(0x3FEFFFFF00000000ULL | sum)), base);
}

/// atanh(d / s) for 0 <= d < s. d32 and s32 are the float32 values of d and s.
///
/// With c = tanh(j / 64) the addition theorem gives
/// atanh(d / s) = j / 64 + atanh((d - c s) / (s - c d)). The float32 logarithm selects j,
/// so the argument of the series is at most 1/127. `ok` becomes false when d / s is above
/// tanh(4) = 0.9993 (or not a number).
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double atanh_ratio_f64(
    double d, float d32, double s, float s32, bool& ok) noexcept {
    const float h = log2_seed_f32(s32 + d32) - log2_seed_f32(s32 - d32);
    const float jf = ::rintf(h * 22.18070977791825F);  // 32 ln 2
    ok = ok & (jf < 255.5F);
    const double c = kTanhTable[static_cast<int>(jf) & 255];
    // The conversion of j = 0 gives 2^-127, which does not change a result.
    return odd_series_f64<1>(::fma(-c, s, d), ::fma(-c, d, s), f64_from_pos_f32(jf * 0.015625F));
}

/// Angle of the vector (x, y) with y >= 0 (also the sign bit), in [0, pi]. The larger magnitude
/// must be between 2^-60 and 2^60, the smaller one can be zero. With `reflex` the result is
/// 2 pi minus the angle.
///
/// With a <= b the ordered magnitudes and c = j / 64 the nearest table node of a / b,
/// atan(a / b) = atan(c) + atan((a - c b) / (b + c a)). The argument of the series is at
/// most 1/127. The table contains the angle of the node in each octant. The sign of the
/// series changes with every one of the three reflections.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double angle_f64(double y, double x, bool reflex) noexcept {
    const double ax = ::fabs(x);
    const std::uint32_t swap = (y > ax) ? 1U : 0U;
    const std::uint32_t neg = high_bits_f64(x) >> 31;
    const std::uint32_t turn = reflex ? 1U : 0U;
    const double a = (swap != 0U) ? ax : y;
    const double b = (swap != 0U) ? y : ax;
    const float jf = ::rintf(f32_from_f64(a) * reciprocal_seed_f32(f32_from_pos_f64(b)) * 64.0F);
    const std::uint32_t j = static_cast<std::uint32_t>(static_cast<std::int32_t>(jf)) & 127U;
    const double c = f64_from_pos_f32(jf * 0.015625F);
    const double num = ::fma(-c, b, a);
    const std::uint64_t flip = static_cast<std::uint64_t>((swap ^ neg ^ turn) << 31) << 32;
    const double base = kAngleTable[(swap + 2U * neg + 4U * turn) * 65U + (j < 64U ? j : 64U)];
    return odd_series_f64<-1>(f64_of_bits(bits_of_f64(num) ^ flip), ::fma(c, a, b), base);
}

}  // namespace tenuon::ops::detail
