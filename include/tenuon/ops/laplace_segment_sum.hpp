// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Velocity of 2D segments with given densities, for the evaluation kernel on GPUs.
//
// The notation is that of laplace_segment_forms.hpp. A segment has the densities s1 and s2 of the
// two linear shape functions and the density sc of the constant shape function. With the unit
// tangent t and u = |h| / (p - m) the far field is
//   conj(v) = u (m0 + m1 u + m2 u^2 + ...),
//   m(2n) = m0 t^(2n) / (2n + 1),  m(2n + 1) = e t^(2n + 1) / (2n + 3),
//   m0 = [2 sc + i (s1 + s2)] / (2 pi),  e = i (s2 - s1) / (2 pi).
// The leading term is in float64. The other terms are below 1/384 of it, so pairs of float32
// numbers have sufficient precision, and they have their own sum. In the series, u is in units
// of a power of two instead of |h|. So the scaling of the moments has no rounding error, and no
// value leaves the range of float32.
//
// A SegmentSource holds all data of a segment. Many targets use it. The data for the far field
// are in a separate part, because most of the pairs need only this part.
//
// References:
//   - J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed., Cambridge University Press,
//     2001, chapters 10 and 11.
//   - L. Greengard and V. Rokhlin, "A fast algorithm for particle simulations", J. Comput.
//     Phys. 73 (1987), pp. 325-348 (complex multipole series).

#include <cmath>
#include <cstdint>
#include <limits>

#include "tenuon/core/config.hpp"
#include "tenuon/ops/laplace_float_pair.hpp"
#include "tenuon/ops/laplace_gpu_math.hpp"
#include "tenuon/ops/laplace_segment_forms.hpp"
#include "tenuon/ops/laplace_segment_forms_f32.hpp"

#if defined(_MSC_VER)
    // The structures have padding at the end because of their alignment.
    #pragma warning(push)
    #pragma warning(disable : 4324)
#endif

namespace tenuon::ops::detail {

/// Fields of the series.
enum class SegmentField : int { Middle, Far };

/// Ratio of the squared distances from which the far and the middle field start (float64).
/// Beyond 512 segment lengths, only the first correction needs pairs.
inline constexpr float kSegmentFarRatio2 = 64.0F;

/// The same for float32: 32 segment lengths, with four terms of the series.
inline constexpr float kSegmentFarRatio2F32 = (32.0F / kSegmentFarF32) * (32.0F / kSegmentFarF32);

/// Data of one segment for the selection of the field and for the far field, in float64.
struct alignas(16) SegmentFarSource {
    double mx, my;       // Midpoint.
    double kx, ky;       // |h| m0
    ComplexPair m1, m2;  // Scaled moments.
    Complex32 m3, m4, m5, m6;
    float mxf, myf;
    float limit2;     // Squared radius of the near field. NaN: the forms do not apply.
    float scale;      // Power of two just below |h|.
    float ixf, iyf;   // h / |h|^2
    float line_base;  // See segment_far_on_line.
    float line_step;
};

/// Data of one segment for the near field in float64.
struct alignas(16) SegmentNearSource {
    double ax, ay;              // Start point.
    double ix, iy;              // h / |h|^2
    double c0r, c0i, c1r, c1i;  // conj(v) = F (c0 + c1 zeta) - 2 c1
    float snap;
    bool may_snap;
};

/// All data of one segment in float64.
struct SegmentSource : SegmentFarSource, SegmentNearSource {};

/// Velocity sum of one target in float64.
struct SegmentSum {
    double x, y;       // Leading terms and near field.
    FloatPair cx, cy;  // Corrections of the far field.
};

/// Position of the target from the midpoint in float32.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Complex32 segment_offset(
    const SegmentFarSource& s, float px, float py) noexcept {
    return {px - s.mxf, py - s.myf};
}

/// Test if a target can be on the line of the segment. z is the position from the midpoint.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool source_on_line(
    const SegmentFarSource& s, const Complex32& z) noexcept {
    return segment_far_on_line(s, z);
}

/// Derive the data of the segment from (ax, ay) to (bx, by). See make_segment_frame for the
/// tolerance. `has_const` is false when sc is zero for all segments.
TENUON_HD TENUON_FORCEINLINE void make_segment_source(
    double ax, double ay, double bx, double by, double s1, double s2, double sc, bool has_const,
    double snap_tol, bool may_snap, SegmentSource& s) noexcept {
    constexpr std::uint32_t kHalf = 0xFFF00000U;  // Decrement of the exponent.
    constexpr double kInv2Pi = 0.15915494309189533576888376337251;
    const double hx = shift_exponent_f64(bx - ax, kHalf);
    const double hy = shift_exponent_f64(by - ay, kHalf);
    s.ax = ax;
    s.ay = ay;
    s.mx = ax + hx;
    s.my = ay + hy;
    const double sum2 = ::fma(hx, hx, hy * hy);
    const std::uint32_t e = high_bits_f64(sum2) >> 20;
    bool valid = (e > 1023U - 80U) & (e < 1023U + 80U);
    const double h2 = valid ? sum2 : 1.0;
    float hf;
    const double half = sqrt_seeded_f64(h2, hf);
    const double inv = scaled_reciprocal_f64(h2, 1.0);
    s.ix = hx * inv;
    s.iy = hy * inv;
    valid = valid & set_segment_limits(s, hf, snap_tol, may_snap);
    // The pairs need densities in the range of float32. When all are zero, all terms are zero.
    const std::uint32_t d1 = high_bits_f64(s1) & 0x7FFFFFFFU;
    const std::uint32_t d2 = high_bits_f64(s2) & 0x7FFFFFFFU;
    const std::uint32_t d3 = high_bits_f64(sc) & 0x7FFFFFFFU;
    const std::uint32_t d12 = (d1 > d2) ? d1 : d2;
    const std::uint32_t top = (d12 > d3) ? d12 : d3;
    valid = valid & (((top > 0x3C300000U) & (top < 0x43B00000U)) | (top == 0U));  // 2^-60, 2^60
    s.limit2 = valid ? s.limit2 : std::numeric_limits<float>::quiet_NaN();

    const double length = kInv2Pi * half;
    const double dh = (s2 - s1) * length;
    s.ky = (s1 + s2) * length;
    s.kx = 0.0;
    const double ky2 = shift_exponent_f64(s.ky, kHalf);
    const double dh2 = shift_exponent_f64(dh, kHalf);
    s.c0r = s.iy * ky2;
    s.c0i = s.ix * ky2;
    if (has_const) {
        s.kx = (sc + sc) * length;
        const double kx2 = sc * length;
        s.c0r = ::fma(s.ix, kx2, s.c0r);
        s.c0i = ::fma(-s.iy, kx2, s.c0i);
    }
    s.c1r = s.iy * dh2;
    s.c1i = s.ix * dh2;

    // Moments for u = scale / (p - m). With T = h / scale: m1 = i dh T / (3 scale),
    // m2 = |h| m0 T^2 / (3 scale), m(k + 2) = m(k) T^2 (k + 2) / (k + 4) for odd k, and the factor
    // (k + 1) / (k + 3) for even k.
    s.scale = f32_of_bits(bits_of_f32(hf) & 0x7F800000U);
    const float unit = 1.0F / s.scale;
    const auto scaled = [unit](double x) {
        const FloatPair a = pair_from_f64(x);
        return FloatPair{a.hi * unit, a.lo * unit};
    };
    const FloatPair third = pair_const(1.0 / 3.0);
    const ComplexPair t{scaled(hx), scaled(hy)};
    const ComplexPair t2 = complex_square(t);
    const FloatPair d = pair_mul(scaled(dh), third);
    s.m1 = {pair_neg(pair_mul(d, t.im)), pair_mul(d, t.re)};
    const FloatPair k = pair_mul(scaled(s.ky), third);
    s.m2 = {pair_neg(pair_mul(k, t2.im)), pair_mul(k, t2.re)};
    if (has_const) {
        const FloatPair kc = pair_mul(scaled(s.kx), third);
        s.m2 = {pair_add(s.m2.re, pair_mul(kc, t2.re)), pair_add(s.m2.im, pair_mul(kc, t2.im))};
    }
    const Complex32 zero{0.0F, 0.0F};
    const Complex32 q = complex_hi(t2);
    const Complex32 q3{0.6F * q.re, 0.6F * q.im};
    const Complex32 q5{(5.0F / 7.0F) * q.re, (5.0F / 7.0F) * q.im};
    s.m3 = complex_mul_add(q3, complex_hi(s.m1), zero);
    s.m4 = complex_mul_add(q3, complex_hi(s.m2), zero);
    s.m5 = complex_mul_add(q5, s.m3, zero);
    s.m6 = complex_mul_add(q5, s.m4, zero);
}

/// Add the near field of a segment. The return value is false for a pair that needs the
/// reference functions. Then the sum does not change.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool add_segment_near(
    const SegmentNearSource& s, double px, double py, SegmentSum& sum) noexcept {
    constexpr std::uint32_t kTwice = 0x00100000U;
    SegmentLog l;
    const bool ok = eval_segment_log(s, px, py, l);
    const double yr = ::fma(s.c1r, l.x, ::fma(-s.c1i, l.y, s.c0r));
    const double yi = ::fma(s.c1r, l.y, ::fma(s.c1i, l.x, s.c0i));
    const double gx = ::fma(l.j, yr, ::fma(l.i, yi, -shift_exponent_f64(s.c1r, kTwice)));
    const double gy = ::fma(l.i, yr, ::fma(-l.j, yi, shift_exponent_f64(s.c1i, kTwice)));
    sum.x += ok ? gx : 0.0;
    sum.y += ok ? gy : 0.0;
    return ok;
}

/// Add the middle field (more than kSegmentFar segment lengths) or the far field of a segment.
template <SegmentField kField>
TENUON_HD TENUON_FORCEINLINE void add_segment_far(
    const SegmentFarSource& s, double px, double py, bool has_const, SegmentSum& sum) noexcept {
    const double zx = px - s.mx;
    const double zy = py - s.my;
    const double r2 = ::fma(zx, zx, zy * zy);
    // See scaled_reciprocal_f64 for 1 / r2 = r (1 + e + e^2).
    const float start = reciprocal_seed_f32(f32_from_pos_f64(r2));
    const float r32 = f32_of_bits(bits_of_f32(start) + 2U);
    const double r = f64_from_pos_f32(r32);
    const std::uint32_t low = static_cast<std::uint32_t>(bits_of_f64(::fma(-r2, r, 2.0)));
    const float a = static_cast<float>(0U - low);  // -e 2^53
    const double f = f64_of_bits(
        0x3FEFFFFF00000000ULL | (low + static_cast<std::uint32_t>(::fmaf(a * 0x1p-53F, a, 0.5F))));
    if (has_const) {
        const double inv = r * f;
        const double kr = s.kx * inv;
        const double ki = s.ky * inv;
        sum.x = ::fma(zx, kr, ::fma(zy, ki, sum.x));
        sum.y = ::fma(zy, kr, ::fma(-zx, ki, sum.y));
    } else {
        const double ki = (s.ky * r) * f;
        sum.x = ::fma(zy, ki, sum.x);
        sum.y = ::fma(-zx, ki, sum.y);
    }

    // u = scale / (p - m) = ur - i ui, u^2 = qr - i qi, and the corrections u^2 (m1 + m2 u + ...).
    const float rs = r32 * s.scale;
    const FloatPair rp{rs, rs * (a * -0x1p-53F)};
    const FloatPair ur = pair_mul_raw(pair_from_f64(zx), rp);
    const FloatPair ui = pair_mul_raw(pair_from_f64(zy), rp);
    const FloatPair qr = pair_dot_raw(ur, ur, pair_neg(ui), ui);
    const FloatPair qi = pair_twice(pair_mul_raw(ur, ui));
    const Complex32 u{ur.hi, -ui.hi};
    const Complex32 zero{0.0F, 0.0F};
    ComplexPair w;
    if constexpr (kField == SegmentField::Middle) {
        const Complex32 a3 =
            complex_mul_add(u, complex_mul_add(u, complex_mul_add(u, s.m6, s.m5), s.m4), s.m3);
        const ComplexPair a2 = complex_add_small(s.m2, complex_mul_add(u, a3, zero));
        w = {pair_dot_raw(ur, a2.re, ui, a2.im), pair_dot_raw(ur, a2.im, pair_neg(ui), a2.re)};
        w = {pair_add(s.m1.re, w.re), pair_add(s.m1.im, w.im)};
    } else {
        const Complex32 a2 = complex_mul_add(u, complex_mul_add(u, s.m4, s.m3), complex_hi(s.m2));
        w = complex_add_small(s.m1, complex_mul_add(u, a2, zero));
    }
    pair_accumulate(sum.cx, pair_dot_raw(qr, w.re, qi, w.im));
    pair_accumulate(sum.cy, pair_dot_raw(qi, w.re, pair_neg(qr), w.im));
}

/// Normalize the sums of the corrections. Call the function after at most 64 segments.
TENUON_HD TENUON_FORCEINLINE void normalize_segment_sum(SegmentSum& sum) noexcept {
    sum.cx = pair_quick_sum(sum.cx.hi, sum.cx.lo);
    sum.cy = pair_quick_sum(sum.cy.hi, sum.cy.lo);
}

/// Add the velocity of one segment.
TENUON_HD TENUON_FORCEINLINE void add_segment_velocity(const double (&v)[2], SegmentSum& sum) noexcept {
    sum.x += v[0];
    sum.y += v[1];
}

/// Velocity of a normalized sum.
TENUON_HD TENUON_FORCEINLINE void finish_segment_sum(const SegmentSum& sum, double (&v)[2]) noexcept {
    v[0] = sum.x + f64_from_pair(sum.cx);
    v[1] = sum.y + f64_from_pair(sum.cy);
}

/// Data of one segment for the far field in float32: 64 bytes.
struct alignas(16) SegmentFarSourceF32 {
    static constexpr int kTerms = 4;
    float ax, ay;        // Start point.
    float hx, hy;        // Half segment.
    Complex32 m[kTerms];
    float half;
    float far_limit2;    // Squared radius beyond which the terms m are sufficient, or NaN.
    float line_base;     // Limits for |y| |h|^2, see source_on_line.
    float line_step;
};

/// The other data of one segment in float32.
struct alignas(16) SegmentNearSourceF32 {
    static constexpr int kTerms = 7;
    Complex32 more[kTerms];
    float limit2;        // Squared radius of the near field. NaN: the forms do not apply.
    float inv2;          // 1 / |h|^2
    float bx, by;        // End point.
    float ixf, iyf;      // h / |h|^2
    float c0r, c0i, c1r, c1i;
    float snap;
};

/// All data of one segment in float32.
struct SegmentSourceF32 : SegmentFarSourceF32, SegmentNearSourceF32 {};

/// Velocity sum of one target in float32: the total, and the sum of the present tile.
struct SegmentSumF32 {
    float x, y;
    float tx, ty;
};

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Complex32 segment_offset(
    const SegmentFarSourceF32& s, float px, float py) noexcept {
    return {(px - s.ax) - s.hx, (py - s.ay) - s.hy};
}

/// Test if a target can be on the line of the segment. z is the position from the midpoint.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool source_on_line(
    const SegmentFarSourceF32& s, const Complex32& z) noexcept {
    const float y = ::fmaf(z.im, s.hx, -(z.re * s.hy));
    return ::fabsf(y) <= ::fmaf(s.line_step, ::fabsf(z.re) + ::fabsf(z.im), s.line_base);
}

/// Derive the data of the segment from (ax, ay) to (bx, by).
TENUON_HD TENUON_FORCEINLINE void make_segment_source(
    float ax, float ay, float bx, float by, float s1, float s2, float sc, bool /*has_const*/,
    float snap_tol, bool may_snap, SegmentSourceF32& s) noexcept {
    constexpr float kInv4Pi = 0.0795774715459476678844F;
    SegmentFrameF32 f;
    const bool valid = make_segment_frame(ax, ay, bx, by, snap_tol, may_snap, f);
    s.ax = f.ax;
    s.ay = f.ay;
    s.bx = f.bx;
    s.by = f.by;
    s.hx = f.hx;
    s.hy = f.hy;
    s.ixf = f.ixf;
    s.iyf = f.iyf;
    s.inv2 = f.inv2;
    s.snap = f.snap;
    const float h2 = f.half * f.half;
    s.line_base = (f.line_base < 0.0F) ? f.line_base : f.line_base * h2;
    s.line_step = f.line_step * h2;
    s.half = f.half;
    s.limit2 = valid ? f.limit2 : std::numeric_limits<float>::quiet_NaN();
    s.far_limit2 = kSegmentFarRatio2F32 * s.limit2;
    const float d = kInv4Pi * (s2 - s1);
    const float ks = kInv4Pi * (s1 + s2);
    const float kc = (2.0F * kInv4Pi) * sc;
    s.c0r = ::fmaf(f.ty, ks, f.tx * kc);
    s.c0i = ::fmaf(f.tx, ks, -(f.ty * kc));
    s.c1r = f.ty * d;
    s.c1i = f.tx * d;
    const Complex32 zero{0.0F, 0.0F};
    const Complex32 t2 = complex_mul_add(Complex32{f.tx, f.ty}, Complex32{f.tx, f.ty}, zero);
    Complex32 even{2.0F * kc, 2.0F * ks};
    Complex32 odd{-2.0F * s.c1r, 2.0F * s.c1i};
    constexpr int kFar = SegmentFarSourceF32::kTerms;
    constexpr int kAll = kFar + SegmentNearSourceF32::kTerms;
    s.m[0] = even;
    TENUON_UNROLL
    for (int k = 1; k < kAll; k += 2) {
        const float a = 1.0F / static_cast<float>(k + 2);
        even = complex_mul_add(even, t2, zero);
        const Complex32 first{a * odd.re, a * odd.im};
        const Complex32 second{a * even.re, a * even.im};
        ((k < kFar) ? s.m[k] : s.more[k - kFar]) = first;
        ((k + 1 < kFar) ? s.m[k + 1] : s.more[k + 1 - kFar]) = second;
        odd = complex_mul_add(odd, t2, zero);
    }
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool add_segment_near(
    const SegmentSourceF32& s, float px, float py, SegmentSumF32& sum) noexcept {
    SegmentLogF32 l;
    const bool ok = eval_segment_log(s, px, py, l);
    const float yr = ::fmaf(s.c1r, l.x, ::fmaf(-s.c1i, l.y, s.c0r));
    const float yi = ::fmaf(s.c1r, l.y, ::fmaf(s.c1i, l.x, s.c0i));
    const float gx = ::fmaf(l.j, yr, ::fmaf(l.i, yi, -2.0F * s.c1r));
    const float gy = ::fmaf(l.i, yr, ::fmaf(-l.j, yi, 2.0F * s.c1i));
    sum.tx += ok ? gx : 0.0F;
    sum.ty += ok ? gy : 0.0F;
    return ok;
}

/// Add u (a u + m[2]) u + ... for the given last term `a` of the series. z is the position from
/// the midpoint and r2 its squared length. When `use` is false, the function adds zero.
TENUON_HD TENUON_FORCEINLINE void add_segment_series(
    const SegmentFarSourceF32& s, const SegmentNearSourceF32* more, const Complex32& z, float r2, bool use,
    SegmentSumF32& sum) noexcept {
    const float inv = s.half * reciprocal_seed_f32(r2);
    const float r = use ? inv : 0.0F;
    const Complex32 u{z.re * r, -(z.im * r)};
    Complex32 a = s.m[SegmentFarSourceF32::kTerms - 1];
    if (more != nullptr) {
        constexpr int kMore = SegmentNearSourceF32::kTerms;
        Complex32 b = more->more[kMore - 1];
        TENUON_UNROLL
        for (int k = kMore - 2; k >= 0; --k) {
            b = complex_mul_add(b, u, more->more[k]);
        }
        a = complex_mul_add(b, u, a);
    }
    TENUON_UNROLL
    for (int k = SegmentFarSourceF32::kTerms - 2; k >= 0; --k) {
        a = complex_mul_add(a, u, s.m[k]);
    }
    sum.tx = ::fmaf(u.re, a.re, ::fmaf(-u.im, a.im, sum.tx));
    sum.ty = ::fmaf(-u.re, a.im, ::fmaf(-u.im, a.re, sum.ty));
}

/// Add the far field of a segment (more than 32 segment lengths).
TENUON_HD TENUON_FORCEINLINE void add_segment_far(
    const SegmentFarSourceF32& s, const Complex32& z, float r2, bool use, SegmentSumF32& sum) noexcept {
    add_segment_series(s, nullptr, z, r2, use, sum);
}

/// Add the middle field of a segment (more than kSegmentFarF32 segment lengths).
TENUON_HD TENUON_FORCEINLINE void add_segment_middle(
    const SegmentSourceF32& s, float px, float py, SegmentSumF32& sum) noexcept {
    const Complex32 z = segment_offset(s, px, py);
    add_segment_series(s, &s, z, ::fmaf(z.re, z.re, z.im * z.im), true, sum);
}

TENUON_HD TENUON_FORCEINLINE void add_segment_velocity(const float (&v)[2], SegmentSumF32& sum) noexcept {
    sum.tx += v[0];
    sum.ty += v[1];
}

TENUON_HD TENUON_FORCEINLINE void normalize_segment_sum(SegmentSumF32& sum) noexcept {
    sum.x += sum.tx;
    sum.y += sum.ty;
    sum.tx = 0.0F;
    sum.ty = 0.0F;
}

TENUON_HD TENUON_FORCEINLINE void finish_segment_sum(const SegmentSumF32& sum, float (&v)[2]) noexcept {
    v[0] = sum.x;
    v[1] = sum.y;
}

}  // namespace tenuon::ops::detail

#if defined(_MSC_VER)
    #pragma warning(pop)
#endif
