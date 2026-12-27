// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Float64 elementary functions for the hot loops of GPU kernels.
//
// The device math library aims at an error below one unit in the last place for every
// argument, and its float64 logarithm needs about 70 float64 instructions. The kernels
// need a few units in the last place for positive, finite arguments. The functions here
// use the same textbook methods as simd_math_avx512.hpp: argument reduction with the
// exponent bits, a quotient with a remainder term, and an odd series in the quotient.
//   - W. J. Cody and W. Waite, "Software Manual for the Elementary Functions",
//     Prentice-Hall, 1980 (argument reduction and the split of ln 2).
//   - J.-M. Muller, "Elementary Functions: Algorithms and Implementation", 3rd ed.,
//     Birkhauser, 2016 (series of the inverse hyperbolic tangent).
//
// The functions also compile for the host, so host tests can measure their accuracy.

#include <cmath>
#include <cstdint>
#include <cstring>

#include "tenuon/core/config.hpp"

namespace tenuon::ops::detail {

/// Quotient u / v as hi + lo for |u| <= v and 2^-900 < v < 2^900. hi is close to the
/// rounded quotient, and lo is the correction from the exact remainder u - hi * v.
TENUON_HD TENUON_FORCEINLINE void quotient_hi_lo_f64(double u, double v, double& hi, double& lo) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    // The hardware reciprocal estimate has a relative error of about 2^-24. One Newton
    // step squares it, and the remainder term corrects the quotient to full precision.
    // In the range of v, no intermediate value leaves the normal range.
    const double r0 = __builtin_amdgcn_rcp(v);
    const double r = ::fma(r0, ::fma(-v, r0, 1.0), r0);
    hi = u * r;
    lo = ::fma(-hi, v, u) * r;
#else
    hi = u / v;
    lo = ::fma(-hi, v, u) / v;
#endif
}

/// Reciprocal 1 / v for 2^-900 < v < 2^900. The error is below one unit in the last place.
/// The product u * reciprocal_f64(v) has an error of at most two units and needs about half
/// of the float64 instructions of the IEEE-754 division of the compiler, which handles
/// every operand.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double reciprocal_f64(double v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    // The hardware estimate r0 has a relative error of about 2^-24. With the exact residual
    // e = 1 - v r0, 1 / v = r0 (1 + e + e^2 + ...), and the first omitted term is below 2^-72.
    const double r0 = __builtin_amdgcn_rcp(v);
    const double e = ::fma(-v, r0, 1.0);
    return ::fma(r0, ::fma(e, e, e), r0);
#else
    return 1.0 / v;
#endif
}

/// Square root for 2^-1000 < x < 2^900. The error is at most one unit in the last place.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double sqrt_pos_f64(double x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    // The hardware estimate y of 1 / sqrt(x) has a relative error of about 2^-24. With
    // g = x y and e = 1 - g y, sqrt(x) = g (1 + e / 2 + 3 e^2 / 8 + ...), and the first
    // omitted term is below 2^-70.
    const double y = __builtin_amdgcn_rsq(x);
    const double g = x * y;
    const double e = ::fma(-g, y, 1.0);
    return ::fma(g * e, ::fma(0.375, e, 0.5), g);
#else
    return ::sqrt(x);
#endif
}

/// Reciprocal square root for 2^-1000 < x < 2^900. The error is at most two units in the
/// last place.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double rsqrt_pos_f64(double x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const double y = __builtin_amdgcn_rsq(x);
    const double e = ::fma(-(x * y), y, 1.0);
    return ::fma(y * e, ::fma(0.375, e, 0.5), y);
#elif defined(__CUDA_ARCH__)
    return ::rsqrt(x);
#else
    return 1.0 / ::sqrt(x);
#endif
}

/// Natural logarithm of n / d for a normal n > 0 and a finite d > 0 (d can be
/// subnormal). The quotient n / d is not formed: with n' and d' scaled to a ratio
/// between 2/3 and 3/2, ln(n'/d') = 2 atanh((n' - d') / (n' + d')). The difference
/// n' - d' is exact (Sterbenz lemma), so the result keeps its relative accuracy when
/// n / d is close to one. The error is at most a few units in the last place.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double log_ratio_f64(double n, double d) noexcept {
    int ed = 0;
#if defined(__HIP_DEVICE_COMPILE__)
    double md = __builtin_amdgcn_frexp_mant(d);
    ed = __builtin_amdgcn_frexp_exp(d);
#else
    double md = ::frexp(d, &ed);
#endif
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    const int hn = __double2hiint(n);
    const int hd = __double2hiint(md);
#else
    std::int64_t bits = 0;
    std::memcpy(&bits, &n, sizeof(bits));
    const int hn = static_cast<int>(bits >> 32);
    std::int64_t bits_d = 0;
    std::memcpy(&bits_d, &md, sizeof(bits_d));
    const int hd = static_cast<int>(bits_d >> 32);
#endif
    // The high word of a positive double is a piecewise linear log2 in steps of 2^-20.
    // The rounded difference e of the two high words gives |log2(n' / d')| <= 0.587.
    const int e = (hn - hd + (1 << 19)) >> 20;
    const int hn_scaled = hn - e * (1 << 20);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    const double mn = __hiloint2double(hn_scaled, __double2loint(n));
#else
    bits = (static_cast<std::int64_t>(hn_scaled) << 32) | (bits & 0xFFFFFFFFLL);
    double mn = 0.0;
    std::memcpy(&mn, &bits, sizeof(mn));
#endif
    const double k = static_cast<double>(e - ed);

    double s = 0.0;
    double s_lo = 0.0;
    quotient_hi_lo_f64(mn - md, mn + md, s, s_lo);
    // 2 atanh(s) = 2 s + s^3 p(s^2), |s| <= 0.201: the first omitted term is below 2^-56.
    const double z = s * s;
    double p = 2.0 / 23.0;
    p = ::fma(p, z, 2.0 / 21.0);
    p = ::fma(p, z, 2.0 / 19.0);
    p = ::fma(p, z, 2.0 / 17.0);
    p = ::fma(p, z, 2.0 / 15.0);
    p = ::fma(p, z, 2.0 / 13.0);
    p = ::fma(p, z, 2.0 / 11.0);
    p = ::fma(p, z, 2.0 / 9.0);
    p = ::fma(p, z, 2.0 / 7.0);
    p = ::fma(p, z, 2.0 / 5.0);
    p = ::fma(p, z, 2.0 / 3.0);
    // ln 2 = ln2_hi + ln2_lo, where k * ln2_hi is exact.
    const double ln2_hi = 6.93147180369123816490e-01;
    const double ln2_lo = 1.90821492927058770002e-10;
    const double lo = ::fma(k, ln2_lo, ::fma(z * s, p, s_lo + s_lo));
    return ::fma(k, ln2_hi, s + s) + lo;
}

/// High word of a double.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE int high_word_f64(double x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __double2hiint(x);
#else
    std::int64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return static_cast<int>(bits >> 32);
#endif
}

/// atan2(y, x) for finite arguments with 2^-900 < max(|x|, |y|) < 2^900. Signed zeros
/// follow the IEEE-754 rules of atan2. The error is at most a few units in the last place.
///
/// With a <= b the ordered magnitudes, atan(a / b) = m pi / 8 + atan((a - c b) / (b + c a))
/// for c = tan(m pi / 8), m = 0, 1 or 2. The high words select m, so the argument of the
/// series is at most 0.23. The octant and the sign of x give one multiple q of pi / 8.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double atan2_f64(double y, double x) noexcept {
    const double ax = ::fabs(x);
    const double ay = ::fabs(y);
    const int hx = high_word_f64(ax);
    const int hy = high_word_f64(ay);
    const bool swap = hy > hx;
    const double a = swap ? ax : ay;
    const double b = swap ? ay : ax;
    // Difference of the high words: log2(a / b) in steps of 2^-20, error below 0.087.
    // The limits are log2(tan(pi / 16)) and log2(tan(3 pi / 16)).
    const int h = swap ? (hx - hy) : (hy - hx);
    const int m = (h > -2442985) ? ((h > -609958) ? 2 : 1) : 0;
    const double c = (m == 0) ? 0.0 : ((m == 1) ? 0.41421356237309504880 : 1.0);
    const bool x_neg = high_word_f64(x) < 0;
    const int q0 = swap ? (4 - m) : m;
    const int q = x_neg ? (8 - q0) : q0;
    const double num = ::fma(-c, b, a);
    const double den = ::fma(c, a, b);
    double t = 0.0;
    double t_lo = 0.0;
    quotient_hi_lo_f64((swap != x_neg) ? -num : num, den, t, t_lo);
    // atan(t) = t + t^3 p(t^2): the first omitted term is below 2^-56 for |t| <= 0.23.
    const double z = t * t;
    double p = 1.0 / 25.0;
    p = ::fma(p, z, -1.0 / 23.0);
    p = ::fma(p, z, 1.0 / 21.0);
    p = ::fma(p, z, -1.0 / 19.0);
    p = ::fma(p, z, 1.0 / 17.0);
    p = ::fma(p, z, -1.0 / 15.0);
    p = ::fma(p, z, 1.0 / 13.0);
    p = ::fma(p, z, -1.0 / 11.0);
    p = ::fma(p, z, 1.0 / 9.0);
    p = ::fma(p, z, -1.0 / 7.0);
    p = ::fma(p, z, 1.0 / 5.0);
    p = ::fma(p, z, -1.0 / 3.0);
    // pi / 8 = pio8_hi + pio8_lo.
    const double pio8_hi = 0.39269908169872413950;
    const double pio8_lo = 1.5308084989341915e-17;
    const double qd = static_cast<double>(q);
    const double lo = ::fma(qd, pio8_lo, ::fma(z * t, p, t_lo));
    const double angle = ::fma(qd, pio8_hi, t) + lo;
    return ::copysign(angle, y);
}

}  // namespace tenuon::ops::detail
