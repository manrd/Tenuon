// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Compact float64 forms of the 2D segment potentials for GPUs with slow float64 units.
//
// The functions give the same values as the reference functions in laplace_2d.cuh. Let m be
// the midpoint of the segment, h = (b - a) / 2 as a complex number, and
// zeta = x + i y = (p - m) / h. All integrals depend on zeta only:
//   F = log((zeta + 1) / (zeta - 1)) = J - i I,
//   J = atanh(2 x / (|zeta|^2 + 1)),  I = angle of (|zeta|^2 - 1, 2 y).
// So a near pair needs one inverse hyperbolic tangent and one arc tangent, and J and I keep
// their relative precision for all distances. The velocity of the two linear shape functions
// is a rotation of F / 2 and of zeta F / 2 - 1.
//
// Beyond kSegmentFar segment lengths the series in w = 1 / zeta has a few terms only. The
// leading term is in float64. The corrections are below 1/384 of it, so pairs of float32
// numbers are sufficient (laplace_float_pair.hpp).
//
// Pairs for which these forms lose accuracy are detected (the return value is false): the end
// points of a segment, and targets for which the rounding of the coordinates decides if the
// target is on the line of the segment. The caller then uses the reference functions.
//
// References:
//   - J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed., Cambridge University Press,
//     2001, chapters 10 and 11.
//   - M. Abramowitz and I. A. Stegun, Handbook of Mathematical Functions, Dover, 1964,
//     sections 4.1 and 4.6 (series of log(1 + x) and atanh(x)).

#include <cmath>
#include <cstdint>

#include "tenuon/core/config.hpp"
#include "tenuon/ops/gpu_math.hpp"
#include "tenuon/ops/laplace_float_pair.hpp"
#include "tenuon/ops/laplace_gpu_math.hpp"

namespace tenuon::ops::detail {

/// Distance from the midpoint, in segment lengths, beyond which the series is used.
inline constexpr float kSegmentFar = 64.0F;

/// Geometry of one segment.
struct SegmentFrame {
    double ax, ay;  // Start point.
    double mx, my;  // Midpoint.
    double ix, iy;  // h / |h|^2.
    double tx, ty;  // Unit tangent.
    double half;    // |h|.
    float mxf, myf;
    float ixf, iyf;
    float limit2;     // Squared far-field radius.
    float noise;      // Rounding error of y from the coordinates of the segment.
    float snap;       // Tolerance of |y| for a target on the line.
    float line_base;  // See segment_far_on_line.
    float line_step;
    bool may_snap;
};

/// Local coordinates and integrals of a near pair.
struct SegmentLog {
    double x, y;
    double yy;    // y^2 + 1
    double n;     // |zeta|^2 + 1
    double j, i;  // F = j - i I
};

/// Derive the geometry. A target with a normal distance below `snap_tol` segment lengths is on
/// the line of the segment when `may_snap` is true. When it is false, the forms do not apply
/// to such a target.
/// The return value is false for a segment without length or with an extreme size.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool make_segment_frame(
    double ax, double ay, double bx, double by, double snap_tol, bool may_snap, SegmentFrame& f) noexcept {
    constexpr std::uint32_t kHalf = 0xFFF00000U;  // Decrement of the exponent.
    const double hx = shift_exponent_f64(bx - ax, kHalf);
    const double hy = shift_exponent_f64(by - ay, kHalf);
    f.ax = ax;
    f.ay = ay;
    f.mx = ax + hx;
    f.my = ay + hy;
    const double h2 = ::fma(hx, hx, hy * hy);
    const std::uint32_t e = high_bits_f64(h2) >> 20;
    const bool valid = (e > 1023U - 80U) & (e < 1023U + 80U);
    const double s2 = valid ? h2 : 1.0;
    const double inv = rsqrt_seeded_f64(s2);
    f.half = s2 * inv;
    f.tx = hx * inv;
    f.ty = hy * inv;
    f.ix = f.tx * inv;
    f.iy = f.ty * inv;
    f.mxf = f32_from_f64(f.mx);
    f.myf = f32_from_f64(f.my);
    const float hf = f32_from_pos_f64(f.half);
    f.limit2 = (2.0F * kSegmentFar * hf) * (2.0F * kSegmentFar * hf);
    const float size = ::fabsf(f.mxf) + ::fabsf(f.myf);
    // The rounding of the midpoint gives a few units of 2^-53.
    f.noise = (4.0F * 0x1p-51F) * size / hf;
    f.snap = 2.0F * f32_from_f64(snap_tol);
    f.may_snap = may_snap;
    f.ixf = f32_from_f64(f.ix);
    f.iyf = f32_from_f64(f.iy);
    // Without the tolerance, the relative error of the far field is below snap_tol / 64.
    f.line_step = 0x1p-20F * (::fabsf(f.ixf) + ::fabsf(f.iyf));
    f.line_base = (f.snap > 2.0e-11F) ? ::fmaf(f.line_step, size, f.snap) : -1.0e38F;
    // The float32 selection of the field needs a segment that is not tiny.
    return valid & (hf > size * 0x1p-24F);
}

/// Position of the target from the midpoint in float32.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Complex32 segment_offset(
    const SegmentFrame& f, float px, float py) noexcept {
    return {px - f.mxf, py - f.myf};
}

/// Test if a target in the far field can be on the line of the segment, for tolerances with an
/// effect on the far field. z is the position from the midpoint.
template <class Frame>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool segment_far_on_line(
    const Frame& f, const Complex32& z) noexcept {
    const float y = ::fmaf(z.im, f.ixf, -(z.re * f.iyf));
    return ::fabsf(y) <= ::fmaf(f.line_step, ::fabsf(z.re) + ::fabsf(z.im), f.line_base);
}

/// Decide if the target is on the line of the segment: y becomes +0 below the tolerance.
/// `noise` is a bound of the rounding error of y. The return value is false when the rounding
/// can change the decision.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool snap_to_line(
    const SegmentFrame& f, float noise, double& y) noexcept {
    const float ay = ::fabsf(f32_from_f64(y));
    // The conversion of y to float32 has a relative error of 2^-23.
    const bool on_line = f.may_snap & (ay < (f.snap - noise) * (1.0F - 0x1p-21F));
    const bool clear = ay > (f.snap + noise) * (1.0F + 0x1p-21F) + 0x1p-125F;
    y = on_line ? 0.0 : y;
    return on_line | clear;
}

/// Local coordinates and the integrals J and I. The return value is false near the end points
/// and for an undecided position. The coordinates start at the first end point, because the
/// difference of two close points has no rounding error.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool eval_segment_log(
    const SegmentFrame& f, double px, double py, SegmentLog& s) noexcept {
    const double zx = px - f.ax;
    const double zy = py - f.ay;
    s.x = ::fma(zx, f.ix, ::fma(zy, f.iy, -1.0));
    s.y = ::fma(zy, f.ix, -(zx * f.iy));
    bool ok = snap_to_line(f, (2.0F * kSegmentFar) * (4.0F * 0x1p-51F), s.y);
    s.yy = ::fma(s.y, s.y, 1.0);
    s.n = ::fma(s.x, s.x, s.yy);
    const std::uint64_t sx = bits_of_f64(s.x) & 0x8000000000000000ULL;
    const std::uint64_t sy = bits_of_f64(s.y) & 0x8000000000000000ULL;
    // Twice the magnitudes. Zero becomes 2^-1022, which does not change a result.
    const double x2 = f64_of_bits((bits_of_f64(s.x) ^ sx) + 0x0010000000000000ULL);
    const double y2 = f64_of_bits((bits_of_f64(s.y) ^ sy) + 0x0010000000000000ULL);
    const float x2f = f32_from_f64(x2);
    const float nf = f32_from_pos_f64(s.n);
    // Near an end point, |zeta|^2 + 1 - 2 |x| loses precision.
    ok = ok & (x2f < 0.99F * nf);
    const double j = atanh_ratio_f64(x2, x2f, s.n, nf, ok);
    const double i = angle_f64(y2, s.n - 2.0, false);
    s.j = f64_of_bits(bits_of_f64(j) ^ sx);
    s.i = f64_of_bits(bits_of_f64(i) ^ sy);
    return ok;
}

/// Position of the target for the far field.
struct SegmentFar {
    double r2;      // |p - m|^2
    double zx, zy;  // p - m
    double r;       // scale / |p - m|^2
};

/// Position and reciprocal squared distance for the far field, times `scale`.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE SegmentFar make_segment_far(
    const SegmentFrame& f, double px, double py, double scale) noexcept {
    SegmentFar s{};
    s.zx = px - f.mx;
    s.zy = py - f.my;
    s.r2 = ::fma(s.zx, s.zx, s.zy * s.zy);
    s.r = scaled_reciprocal_f64(s.r2, scale);
    return s;
}

/// Even part of the series: S = q (1/3 + q / 5 + q^2 / 7) with q = w^2 and |w| < 1/128. The first
/// omitted term is below 2^-59.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE ComplexPair segment_series_even(const ComplexPair& q) noexcept {
    const Complex32 qf = complex_hi(q);
    const Complex32 p = complex_mul_add(qf, Complex32{1.0F / 7.0F, 0.0F}, Complex32{0.2F, 0.0F});
    const Complex32 q2 = complex_mul_add(qf, qf, Complex32{0.0F, 0.0F});
    const FloatPair third = pair_const(1.0 / 3.0);
    return complex_add_small(ComplexPair{pair_mul(q.re, third), pair_mul(q.im, third)},
                             complex_mul_add(q2, p, Complex32{0.0F, 0.0F}));
}

/// Velocity of the two linear shape functions with unit density: (g1x, g1y, g2x, g2y).
struct SegmentVelocityLinear {
    static constexpr int kValues = 4;
    double kx, ky;    // (tx, ty) / (4 pi)
    double scale;     // |h| / (2 pi)
    ComplexPair to_w;  // w = to_w times the leading term.
    ComplexPair rot;   // i conj(t) / (2 pi)

    TENUON_HD TENUON_FORCEINLINE void setup(const SegmentFrame& f) noexcept {
        constexpr double kInv4Pi = 0.07957747154594766788444188168626;
        constexpr double kTwoPi = 6.28318530717958647692528676655901;
        kx = kInv4Pi * f.tx;
        ky = kInv4Pi * f.ty;
        scale = (2.0 * kInv4Pi) * f.half;
        to_w = {pair_from_f64(kTwoPi * f.ty), pair_from_f64(-kTwoPi * f.tx)};
        rot = {pair_twice(pair_from_f64(ky)), pair_twice(pair_from_f64(kx))};
    }

    /// conj(g) = i conj(t) / (2 pi) (F / 2 -+ (zeta F / 2 - 1)).
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool near(
        const SegmentFrame& f, double px, double py, double (&g)[4]) const noexcept {
        SegmentLog s;
        const bool ok = eval_segment_log(f, px, py, s);
        const double er = ::fma(ky, s.j, kx * s.i);
        const double ei = ::fma(kx, s.j, -(ky * s.i));
        const double zr = ::fma(s.x, er, ::fma(-s.y, ei, -2.0 * ky));
        const double zi = ::fma(s.x, ei, ::fma(s.y, er, -2.0 * kx));
        g[0] = er - zr;
        g[1] = zi - ei;
        g[2] = er + zr;
        g[3] = -(ei + zi);
        return ok;
    }

    /// With u = i |h| / (2 pi (p - m)): conj(g) = u + u S -+ rot S.
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool far(
        const SegmentFrame& f, double px, double py, double (&g)[4]) const noexcept {
        const SegmentFar s = make_segment_far(f, px, py, scale);
        const FloatPair r = pair_from_f64(s.r);
        const ComplexPair u{pair_mul(pair_from_f64(s.zy), r), pair_mul(pair_from_f64(s.zx), r)};
        const ComplexPair even = segment_series_even(complex_square(complex_mul(u, to_w)));
        const ComplexPair a = complex_mul(u, even);
        const ComplexPair b = complex_mul(rot, even);
        g[0] = ::fma(s.zy, s.r, f64_from_pair(pair_sub(a.re, b.re)));
        g[1] = -::fma(s.zx, s.r, f64_from_pair(pair_sub(a.im, b.im)));
        g[2] = ::fma(s.zy, s.r, f64_from_pair(pair_add(a.re, b.re)));
        g[3] = -::fma(s.zx, s.r, f64_from_pair(pair_add(a.im, b.im)));
        return true;
    }
};

/// Velocity of a constant unit density: (gx, gy).
struct SegmentVelocityConst {
    static constexpr int kValues = 2;
    double kx, ky;     // (tx, ty) / (2 pi)
    double scale;      // |h| / pi
    ComplexPair to_w;  // w = to_w times the leading term.

    TENUON_HD TENUON_FORCEINLINE void setup(const SegmentFrame& f) noexcept {
        constexpr double kInv2Pi = 0.15915494309189533576888376337251;
        constexpr double kPi = 3.14159265358979323846264338327950;
        kx = kInv2Pi * f.tx;
        ky = kInv2Pi * f.ty;
        scale = (2.0 * kInv2Pi) * f.half;
        to_w = {pair_from_f64(kPi * f.tx), pair_from_f64(kPi * f.ty)};
    }

    /// conj(g) = conj(t) F / (2 pi).
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool near(
        const SegmentFrame& f, double px, double py, double (&g)[2]) const noexcept {
        SegmentLog s;
        const bool ok = eval_segment_log(f, px, py, s);
        g[0] = ::fma(kx, s.j, -(ky * s.i));
        g[1] = ::fma(kx, s.i, ky * s.j);
        return ok;
    }

    /// With u = |h| / (pi (p - m)): conj(g) = u + u S.
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool far(
        const SegmentFrame& f, double px, double py, double (&g)[2]) const noexcept {
        const SegmentFar s = make_segment_far(f, px, py, scale);
        const FloatPair r = pair_from_f64(s.r);
        const ComplexPair u{pair_mul(pair_from_f64(s.zx), r), pair_neg(pair_mul(pair_from_f64(s.zy), r))};
        const ComplexPair a = complex_mul(u, segment_series_even(complex_square(complex_mul(u, to_w))));
        g[0] = ::fma(s.zx, s.r, f64_from_pair(a.re));
        g[1] = ::fma(s.zy, s.r, -f64_from_pair(a.im));
        return true;
    }
};

/// Stream function of the two linear shape functions with unit density: (psi1, psi2).
struct SegmentStreamLinear {
    static constexpr int kValues = 2;
    double scale;    // |h| / (4 pi)
    double offset;   // 2 scale (ln |h| - 1)
    FloatPair hx, hy;

    TENUON_HD TENUON_FORCEINLINE void setup(const SegmentFrame& f) noexcept {
        constexpr double kInv4Pi = 0.07957747154594766788444188168626;
        scale = kInv4Pi * f.half;
        offset = (2.0 * scale) * (half_log_f64(f.half * f.half) - 1.0);
        hx = pair_from_f64(f.half * f.tx);
        hy = pair_from_f64(f.half * f.ty);
    }

    /// The real parts of the integrals of log(zeta - s) ds and s log(zeta - s) ds are
    ///   ln |zeta^2 - 1| + Re(zeta F) - 2  and  Re((zeta^2 - 1) F) / 2 - x.
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool near(
        const SegmentFrame& f, double px, double py, double (&g)[2]) const noexcept {
        SegmentLog s;
        const bool ok = eval_segment_log(f, px, py, s);
        const double zr = ::fma(s.x, s.x, -s.yy);
        const double xy = s.x * s.y;
        const double b = half_log_f64(::fma(zr, zr, 4.0 * xy * xy));
        const double t0 = ::fma(s.x, s.j, ::fma(s.y, s.i, b));
        const double t1 = ::fma(0.5 * zr, s.j, ::fma(xy, s.i, -s.x));
        const double a = ::fma(scale, t0, offset);
        g[0] = ::fma(-scale, t1, a);
        g[1] = ::fma(scale, t1, a);
        return ok;
    }

    /// psi = |h| / (2 pi) [ln |p - m| - Re T +- Re(w U)] with the series
    /// T = q / 6 + q^2 / 20 + q^3 / 42 and U = 1/3 + q / 15 + q^2 / 35.
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool far(
        const SegmentFrame& f, double px, double py, double (&g)[2]) const noexcept {
        const double zx = px - f.mx;
        const double zy = py - f.my;
        const double r2 = ::fma(zx, zx, zy * zy);
        const FloatPair r = pair_reciprocal(pair_from_f64(r2));
        const FloatPair ax = pair_from_f64(zx);
        const FloatPair ay = pair_from_f64(zy);
        const ComplexPair w{pair_mul(pair_dot(hx, ax, hy, ay), r), pair_mul(pair_dot(hy, ax, pair_neg(hx), ay), r)};
        const FloatPair qr = pair_dot(w.re, w.re, pair_neg(w.im), w.im);
        const Complex32 qf{qr.hi, 2.0F * w.re.hi * w.im.hi};
        const Complex32 q2 = complex_mul_add(qf, qf, Complex32{0.0F, 0.0F});
        const float t_rest = ::fmaf(q2.re, 0.05F, (qf.re * q2.re - qf.im * q2.im) * (1.0F / 42.0F));
        const float ur = ::fmaf(qf.re, 1.0F / 15.0F, q2.re * (1.0F / 35.0F));
        const float ui = ::fmaf(qf.im, 1.0F / 15.0F, q2.im * (1.0F / 35.0F));
        const FloatPair t = pair_add_small(pair_mul(qr, pair_const(1.0 / 6.0)), t_rest);
        const FloatPair u = pair_add_small(pair_mul(w.re, pair_const(1.0 / 3.0)),
                                           ::fmaf(w.re.hi, ur, -(w.im.hi * ui)));
        const double k = 2.0 * scale;
        const double a = k * half_log_f64(r2);
        g[0] = ::fma(k, f64_from_pair(pair_sub(u, t)), a);
        g[1] = ::fma(-k, f64_from_pair(pair_add(u, t)), a);
        return true;
    }
};

/// Stream function of a constant unit density, which is the integral of the angle of p - s.
struct SegmentStreamConst {
    static constexpr int kValues = 1;
    double scale;    // |h| / (2 pi)
    double offset;   // Angle of the segment times its length / (2 pi), or zero.
    double half;
    double start_y;
    int branch;      // 0: cut along -y (local), 1: cut along +x (local), 2: cut along -y (global).
    bool down;       // The angle of the segment is negative.

    /// The segment goes from (ax, ay) to (bx, by).
    TENUON_HD TENUON_FORCEINLINE void setup(
        const SegmentFrame& f, double ax, double ay, double bx, double by, int cut, bool add_angle) noexcept {
        constexpr double kInv2Pi = 0.15915494309189533576888376337251;
        scale = kInv2Pi * f.half;
        half = f.half;
        start_y = ay;
        branch = cut;
        const double dy = by - ay;
        down = (high_bits_f64(dy) >> 31) != 0U;
        offset = 0.0;
        if (add_angle | (cut == 2)) {
            const double angle = angle_f64(::fabs(dy), bx - ax, false);
            offset = (2.0 * scale) * (down ? -angle : angle);
        }
    }

    /// Jump of the value below the line of the segment (y < 0), or the number of turns
    /// between the local angle and the global angle, times the segment length.
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE double jump(double x, double y, double py) const noexcept {
        if (branch == 2) {
            const bool below = py < start_y;
            const double turn = ((!below) & down & (y < 0.0)) ? 2.0 : ((below & !down & (y > 0.0)) ? -2.0 : 0.0);
            return turn * half;
        }
        if (!(y < 0.0)) {
            return 0.0;
        }
        const double c = (branch == 1) ? -1.0 : ((x < -1.0) ? -1.0 : ((x > 1.0) ? 1.0 : x));
        return ::fma(-half, c, half);
    }

    /// For y > 0 the value is |h| / (2 pi) [angle of (zeta^2 - 1) + y J - x I], where the first
    /// angle is between 0 and 2 pi. It is an odd function of y.
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool near(
        const SegmentFrame& f, double px, double py, double (&g)[1]) const noexcept {
        SegmentLog s;
        const bool ok = eval_segment_log(f, px, py, s);
        const double ay = ::fabs(s.y);
        const double xy = s.x * ay;
        const std::uint64_t sx = bits_of_f64(xy) & 0x8000000000000000ULL;
        const double xy2 = f64_of_bits((bits_of_f64(xy) ^ sx) + 0x0010000000000000ULL);
        const double sum = angle_f64(xy2, ::fma(s.x, s.x, -s.yy), sx != 0U);
        const double v = ::fma(ay, s.j, ::fma(-s.x, ::fabs(s.i), sum));
        g[0] = ::fma((s.y < 0.0) ? -scale : scale, v, offset + jump(s.x, s.y, py));
        return ok;
    }

    /// The value is |h| / pi [angle of zeta - Im T] with T = q / 6 + q^2 / 20 + q^3 / 42.
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool far(
        const SegmentFrame& f, double px, double py, double (&g)[1]) const noexcept {
        const double zx = px - f.mx;
        const double zy = py - f.my;
        const double x = ::fma(zx, f.ix, zy * f.iy);
        double y = ::fma(zy, f.ix, -(zx * f.iy));
        const float size = ::fabsf(f32_from_f64(x)) + ::fabsf(f32_from_f64(y));
        const bool ok = snap_to_line(f, ::fmaf(size, 4.0F * 0x1p-51F, f.noise), y);
        const double ay = ::fabs(y);
        const FloatPair cx = pair_from_f64(x);
        const FloatPair cy = pair_from_f64(ay);
        const FloatPair r = pair_reciprocal(pair_dot(cx, cx, cy, cy));
        const FloatPair wr = pair_mul(cx, r);
        const FloatPair wi = pair_mul(cy, r);
        const FloatPair p = pair_mul(wr, wi);  // -Im(q) / 2
        const Complex32 qf{::fmaf(wr.hi, wr.hi, -(wi.hi * wi.hi)), -2.0F * p.hi};
        const float q2i = 2.0F * qf.re * qf.im;
        const float q3i = ::fmaf(qf.re, q2i, qf.im * ::fmaf(qf.re, qf.re, -(qf.im * qf.im)));
        const FloatPair t = pair_add_small(
            pair_mul(p, pair_const(-1.0 / 3.0)), ::fmaf(q2i, 0.05F, q3i * (1.0F / 42.0F)));
        const double k = (y < 0.0) ? -2.0 * scale : 2.0 * scale;
        g[0] = ::fma(k, angle_f64(ay, x, false) - f64_from_pair(t), offset + jump(x, y, py));
        return ok;
    }
};

/// Velocity of a segment with given densities: s1 and s2 of the two linear shape functions
/// and sc of the constant shape function.
struct SegmentVelocitySum {
    double c0r, c0i, c1r, c1i;  // Near field: conj(v) = F (c0 + c1 zeta) - 2 c1.
    double m0r, m0i;            // Far field: moments of the multipole series.
    ComplexPair m1, m2;
    Complex32 m3, m4, m5, m6;
    double half;

    TENUON_HD TENUON_FORCEINLINE void setup(const SegmentFrame& f, double s1, double s2, double sc) noexcept {
        constexpr double kInv4Pi = 0.07957747154594766788444188168626;
        const double d = kInv4Pi * (s2 - s1);
        const double ks = kInv4Pi * (s1 + s2);
        const double kc = (2.0 * kInv4Pi) * sc;
        c0r = ::fma(f.ty, ks, f.tx * kc);
        c0i = ::fma(f.tx, ks, -(f.ty * kc));
        c1r = f.ty * d;
        c1i = f.tx * d;
        half = f.half;
        // With u = |h| / (p - m) and the tangent t: conj(v) = u (m0 + m1 u + m2 u^2 + ...),
        // m(2n) = c t^(2n) / (2n + 1), m(2n + 1) = e t^(2n + 1) / (2n + 3), c = i (s - 2 i sc) / (2 pi)
        // and e = i (s2 - s1) / (2 pi).
        m0r = kc + kc;
        m0i = ks + ks;
        const FloatPair third = pair_const(1.0 / 3.0);
        const ComplexPair t{pair_from_f64(f.tx), pair_from_f64(f.ty)};
        const ComplexPair t2 = complex_square(t);
        const ComplexPair e1{pair_twice(pair_from_f64(-c1r)), pair_twice(pair_from_f64(c1i))};
        const ComplexPair e2 = complex_mul(ComplexPair{pair_from_f64(m0r), pair_from_f64(m0i)}, t2);
        m1 = {pair_mul(e1.re, third), pair_mul(e1.im, third)};
        m2 = {pair_mul(e2.re, third), pair_mul(e2.im, third)};
        const Complex32 q = complex_hi(t2);
        const Complex32 zero{0.0F, 0.0F};
        const Complex32 e3 = complex_mul_add(q, complex_hi(e1), zero);
        const Complex32 e4 = complex_mul_add(q, complex_hi(e2), zero);
        const Complex32 e5 = complex_mul_add(q, e3, zero);
        const Complex32 e6 = complex_mul_add(q, e4, zero);
        m3 = {0.2F * e3.re, 0.2F * e3.im};
        m4 = {0.2F * e4.re, 0.2F * e4.im};
        m5 = {(1.0F / 7.0F) * e5.re, (1.0F / 7.0F) * e5.im};
        m6 = {(1.0F / 7.0F) * e6.re, (1.0F / 7.0F) * e6.im};
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool near(
        const SegmentFrame& f, double px, double py, double (&g)[2]) const noexcept {
        SegmentLog s;
        const bool ok = eval_segment_log(f, px, py, s);
        const double yr = ::fma(c1r, s.x, ::fma(-c1i, s.y, c0r));
        const double yi = ::fma(c1r, s.y, ::fma(c1i, s.x, c0i));
        g[0] = ::fma(s.j, yr, ::fma(s.i, yi, -2.0 * c1r));
        g[1] = ::fma(s.i, yr, ::fma(-s.j, yi, 2.0 * c1i));
        return ok;
    }

    /// Add the velocity to `sum`.
    TENUON_HD TENUON_FORCEINLINE void far(
        const SegmentFrame& f, double px, double py, double (&sum)[2]) const noexcept {
        const SegmentFar s = make_segment_far(f, px, py, half);
        const double ur = s.zx * s.r;
        const double ui = -(s.zy * s.r);
        const ComplexPair u{pair_from_f64(ur), pair_from_f64(ui)};
        const Complex32 uf = complex_hi(u);
        const Complex32 a3 = complex_mul_add(uf, complex_mul_add(uf, complex_mul_add(uf, m6, m5), m4), m3);
        const ComplexPair a2 = complex_add_small(m2, complex_mul_add(uf, a3, Complex32{0.0F, 0.0F}));
        const ComplexPair a0 = complex_mul(u, complex_add(m1, complex_mul(u, a2)));
        const double ar = m0r + f64_from_pair(a0.re);
        const double ai = m0i + f64_from_pair(a0.im);
        sum[0] = ::fma(ur, ar, ::fma(-ui, ai, sum[0]));
        sum[1] = ::fma(-ur, ai, ::fma(-ui, ar, sum[1]));
    }
};

}  // namespace tenuon::ops::detail
