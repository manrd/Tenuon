// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Compact float32 forms of the 2D segment potentials for GPUs.
//
// The notation is that of laplace_segment_forms.hpp: zeta = (p - m) / h with the midpoint m and
// the half segment h, and F = log((zeta + 1) / (zeta - 1)) = J - i I. The near field uses the
// closed forms. All its terms come from the differences between the target and the two end
// points, which have no rounding error for close points. The closed forms lose a factor
// |zeta| of precision, so beyond kSegmentFarF32 segment lengths the series in 1 / zeta is used.
// The number of terms gives a truncation error below the unit roundoff of float32.
//
// References:
//   - J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed., Cambridge University Press,
//     2001, chapters 10 and 11.
//   - M. Abramowitz and I. A. Stegun, Handbook of Mathematical Functions, Dover, 1964,
//     sections 4.1 and 4.6 (series of log(1 + x) and atanh(x)).

#include <cmath>

#include "tenuon/core/config.hpp"
#include "tenuon/ops/laplace_float_pair.hpp"
#include "tenuon/ops/laplace_gpu_math.hpp"

namespace tenuon::ops::detail {

/// Distance from the midpoint, in segment lengths, beyond which the series is used.
inline constexpr float kSegmentFarF32 = 2.5F;

/// Geometry of one segment.
struct SegmentFrameF32 {
    float ax, ay;    // Start point.
    float bx, by;    // End point.
    float hx, hy;    // Half segment.
    float ixf, iyf;  // h / |h|^2.
    float tx, ty;    // Unit tangent.
    float half;      // |h|.
    float inv2;      // 1 / |h|^2
    float limit2;    // Squared far-field radius.
    float noise;     // Rounding error of y from the coordinates of the segment.
    float snap;      // Tolerance of |y| for a target on the line.
    float line_base;  // See segment_far_on_line.
    float line_step;
    bool may_snap;
};

/// Local coordinates and integrals of a near pair.
struct SegmentLogF32 {
    float x, y;
    float a, b;    // |zeta + 1|^2 and |zeta - 1|^2
    float j, i;    // F = j - i I
    bool decided;  // The sign of y is certain.
};

/// Derive the geometry (see make_segment_frame).
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool make_segment_frame(
    float ax, float ay, float bx, float by, float snap_tol, bool may_snap, SegmentFrameF32& f) noexcept {
    f.ax = ax;
    f.ay = ay;
    f.bx = bx;
    f.by = by;
    f.hx = 0.5F * (bx - ax);
    f.hy = 0.5F * (by - ay);
    const float h2 = ::fmaf(f.hx, f.hx, f.hy * f.hy);
    const bool valid = (h2 > 1.0e-24F) & (h2 < 1.0e24F);
    f.half = ::sqrtf(h2);
    const float inv = 1.0F / f.half;
    f.inv2 = inv * inv;
    f.tx = f.hx * inv;
    f.ty = f.hy * inv;
    f.ixf = f.tx * inv;
    f.iyf = f.ty * inv;
    f.limit2 = (4.0F * kSegmentFarF32 * kSegmentFarF32) * h2;
    f.noise = (4.0F * 0x1p-22F) * (::fabsf(ax) + ::fabsf(ay)) * inv;
    f.snap = 2.0F * snap_tol;
    f.may_snap = may_snap;
    // Without the tolerance, the relative error of the far field is below snap_tol / 2.
    f.line_step = 0x1p-20F * inv;
    f.line_base = (snap_tol > 1.0e-7F) ? f.snap + f.noise : -1.0e38F;
    return valid;
}

/// Position of the target from the midpoint. The start point comes first, because the
/// difference of two close points is exact.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Complex32 segment_offset(
    const SegmentFrameF32& f, float px, float py) noexcept {
    return {(px - f.ax) - f.hx, (py - f.ay) - f.hy};
}

/// Decide if the target is on the line of the segment (see laplace_segment_forms.hpp).
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool snap_to_line(
    const SegmentFrameF32& f, float noise, float& y) noexcept {
    const float ay = ::fabsf(y);
    const bool on_line = f.may_snap & (ay < f.snap - noise);
    const bool clear = ay > f.snap + noise;
    y = on_line ? 0.0F : y;
    return on_line | clear;
}

/// Local coordinates and the integrals J and I. The return value is false at the end points
/// and for a target on the segment or within the tolerance, which are rare.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool eval_segment_log(
    const SegmentFrameF32& f, float px, float py, SegmentLogF32& s) noexcept {
    const float dax = px - f.ax;
    const float day = py - f.ay;
    const float dbx = px - f.bx;
    const float dby = py - f.by;
    s.a = ::fmaf(dax, dax, day * day) * f.inv2;
    s.b = ::fmaf(dbx, dbx, dby * dby) * f.inv2;
    // The coordinates start at the closer end point.
    const bool first = s.a < s.b;
    const float dx = first ? dax : dbx;
    const float dy = first ? day : dby;
    const float e = ::fmaf(dx, f.ixf, dy * f.iyf);
    s.x = first ? e - 1.0F : e + 1.0F;
    s.y = ::fmaf(dy, f.ixf, -(dx * f.iyf));
    s.decided = ::fabsf(s.y) > f.snap + (2.0F * kSegmentFarF32) * (4.0F * 0x1p-22F);
    // J = ln(a / b) / 2 with a - b = 4 x.
    const float least = first ? s.a : s.b;
    s.j = ::copysignf(0.5F * ::log1pf(4.0F * ::fabsf(s.x) / least), s.x);
    s.i = ::atan2f(2.0F * s.y, ::fmaf(dax, dbx, day * dby) * f.inv2);
    // F is continuous at the line outside of the segment. There the tolerance has no effect
    // unless it is large.
    return (s.decided | ((::fabsf(s.x) > 1.0F) & (f.snap < 1.0e-7F))) & (least > 1.0e-10F);
}

/// w = 1 / zeta and q = w^2 of a far pair, and the leading term scale / (p - m).
struct SegmentFarF32 {
    Complex32 u;
    Complex32 w;
    Complex32 q;
    float r2;
};

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE SegmentFarF32 make_segment_far(
    const SegmentFrameF32& f, float px, float py, float scale) noexcept {
    SegmentFarF32 s{};
    const Complex32 z = segment_offset(f, px, py);
    s.r2 = ::fmaf(z.re, z.re, z.im * z.im);
    const float r = reciprocal_seed_f32(s.r2);
    s.u = {scale * (z.re * r), -scale * (z.im * r)};
    s.w = {::fmaf(f.hx, z.re, f.hy * z.im) * r, ::fmaf(f.hy, z.re, -(f.hx * z.im)) * r};
    s.q = {::fmaf(s.w.re, s.w.re, -(s.w.im * s.w.im)), 2.0F * s.w.re * s.w.im};
    return s;
}

/// Polynomial with real coefficients c[0] + c[1] q + ... + c[N - 1] q^(N - 1).
template <int N>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Complex32 complex_polynomial(
    const Complex32& q, const float (&c)[N]) noexcept {
    Complex32 p{::fmaf(q.re, c[N - 1], c[N - 2]), q.im * c[N - 1]};
    TENUON_UNROLL
    for (int k = N - 3; k >= 0; --k) {
        p = complex_mul_add(p, q, Complex32{c[k], 0.0F});
    }
    return p;
}

/// Even part of the series: S = q (1/3 + q / 5 + q^2 / 7 + ...).
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Complex32 segment_series_even(const Complex32& q) noexcept {
    const float c[5] = {1.0F / 3.0F, 1.0F / 5.0F, 1.0F / 7.0F, 1.0F / 9.0F, 1.0F / 11.0F};
    return complex_mul_add(q, complex_polynomial(q, c), Complex32{0.0F, 0.0F});
}

/// Velocity of the two linear shape functions with unit density: (g1x, g1y, g2x, g2y).
struct SegmentVelocityLinearF32 {
    float kx, ky;  // (tx, ty) / (4 pi)

    TENUON_HD TENUON_FORCEINLINE void setup(const SegmentFrameF32& f) noexcept {
        constexpr float kInv4Pi = 0.0795774715459476678844F;
        kx = kInv4Pi * f.tx;
        ky = kInv4Pi * f.ty;
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool near(
        const SegmentFrameF32& f, float px, float py, float (&g)[4]) const noexcept {
        SegmentLogF32 s;
        const bool ok = eval_segment_log(f, px, py, s);
        const float er = ::fmaf(ky, s.j, kx * s.i);
        const float ei = ::fmaf(kx, s.j, -(ky * s.i));
        const float zr = ::fmaf(s.x, er, ::fmaf(-s.y, ei, -2.0F * ky));
        const float zi = ::fmaf(s.x, ei, ::fmaf(s.y, er, -2.0F * kx));
        g[0] = er - zr;
        g[1] = zi - ei;
        g[2] = er + zr;
        g[3] = -(ei + zi);
        return ok;
    }

    /// conj(g) = u + u S -+ rot S with u = i |h| / (2 pi (p - m)) and rot = i conj(t) / (2 pi).
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool far(
        const SegmentFrameF32& f, float px, float py, float (&g)[4]) const noexcept {
        constexpr float kInv2Pi = 0.1591549430918953357689F;
        const SegmentFarF32 s = make_segment_far(f, px, py, kInv2Pi * f.half);
        const Complex32 u{-s.u.im, s.u.re};
        const Complex32 even = segment_series_even(s.q);
        const Complex32 a = complex_mul_add(u, even, u);
        const Complex32 b = complex_mul_add(Complex32{2.0F * ky, 2.0F * kx}, even, Complex32{0.0F, 0.0F});
        g[0] = a.re - b.re;
        g[1] = b.im - a.im;
        g[2] = a.re + b.re;
        g[3] = -(a.im + b.im);
        return true;
    }
};

/// Velocity of a constant unit density: (gx, gy).
struct SegmentVelocityConstF32 {
    float kx, ky;  // (tx, ty) / (2 pi)

    TENUON_HD TENUON_FORCEINLINE void setup(const SegmentFrameF32& f) noexcept {
        constexpr float kInv2Pi = 0.1591549430918953357689F;
        kx = kInv2Pi * f.tx;
        ky = kInv2Pi * f.ty;
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool near(
        const SegmentFrameF32& f, float px, float py, float (&g)[2]) const noexcept {
        SegmentLogF32 s;
        const bool ok = eval_segment_log(f, px, py, s);
        g[0] = ::fmaf(kx, s.j, -(ky * s.i));
        g[1] = ::fmaf(kx, s.i, ky * s.j);
        return ok;
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool far(
        const SegmentFrameF32& f, float px, float py, float (&g)[2]) const noexcept {
        constexpr float kInvPi = 0.3183098861837906715378F;
        const SegmentFarF32 s = make_segment_far(f, px, py, kInvPi * f.half);
        const Complex32 a = complex_mul_add(s.u, segment_series_even(s.q), s.u);
        g[0] = a.re;
        g[1] = -a.im;
        return true;
    }
};

/// Stream function of the two linear shape functions with unit density: (psi1, psi2).
struct SegmentStreamLinearF32 {
    float scale;   // |h| / (4 pi)
    float offset;  // 2 scale (ln |h| - 1)

    TENUON_HD TENUON_FORCEINLINE void setup(const SegmentFrameF32& f) noexcept {
        constexpr float kInv4Pi = 0.0795774715459476678844F;
        scale = kInv4Pi * f.half;
        offset = (2.0F * scale) * (::logf(f.half) - 1.0F);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool near(
        const SegmentFrameF32& f, float px, float py, float (&g)[2]) const noexcept {
        SegmentLogF32 s;
        const bool ok = eval_segment_log(f, px, py, s);
        const float zr = ::fmaf(s.x, s.x, ::fmaf(-s.y, s.y, -1.0F));
        const float t0 = ::fmaf(s.x, s.j, ::fmaf(s.y, s.i, 0.5F * ::logf(s.a * s.b)));
        const float t1 = ::fmaf(0.5F * zr, s.j, ::fmaf(s.x * s.y, s.i, -s.x));
        const float a = ::fmaf(scale, t0, offset);
        g[0] = ::fmaf(-scale, t1, a);
        g[1] = ::fmaf(scale, t1, a);
        return ok;
    }

    /// psi = |h| / (2 pi) [ln |p - m| - Re T +- Re(w U)] with T = q / 6 + q^2 / 20 + ... and
    /// U = 1/3 + q / 15 + q^2 / 35 + ...
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool far(
        const SegmentFrameF32& f, float px, float py, float (&g)[2]) const noexcept {
        const float ct[5] = {0.0F, 1.0F / 6.0F, 1.0F / 20.0F, 1.0F / 42.0F, 1.0F / 72.0F};
        const float cu[5] = {1.0F / 3.0F, 1.0F / 15.0F, 1.0F / 35.0F, 1.0F / 63.0F, 1.0F / 99.0F};
        const SegmentFarF32 s = make_segment_far(f, px, py, 1.0F);
        const Complex32 t = complex_polynomial(s.q, ct);
        const Complex32 u = complex_polynomial(s.q, cu);
        const float wu = ::fmaf(s.w.re, u.re, -(s.w.im * u.im));
        const float a = scale * ::fmaf(-2.0F, t.re, ::logf(s.r2));
        g[0] = ::fmaf(2.0F * scale, wu, a);
        g[1] = ::fmaf(-2.0F * scale, wu, a);
        return true;
    }
};

/// Stream function of a constant unit density, which is the integral of the angle of p - s.
struct SegmentStreamConstF32 {
    float scale;    // |h| / (2 pi)
    float offset;   // Angle of the segment times its length / (2 pi), or zero.
    float half;
    float start_y;
    int branch;     // 0: cut along -y (local), 1: cut along +x (local), 2: cut along -y (global).
    bool down;      // The angle of the segment is negative.

    TENUON_HD TENUON_FORCEINLINE void setup(
        const SegmentFrameF32& f, float ax, float ay, float bx, float by, int cut, bool add_angle) noexcept {
        constexpr float kInv2Pi = 0.1591549430918953357689F;
        scale = kInv2Pi * f.half;
        half = f.half;
        start_y = ay;
        branch = cut;
        const float angle = ::atan2f(by - ay, bx - ax);
        down = ::copysignf(1.0F, angle) < 0.0F;
        offset = (add_angle | (cut == 2)) ? (2.0F * scale) * angle : 0.0F;
    }

    /// See SegmentStreamConst::jump.
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE float jump(float x, float y, float py) const noexcept {
        if (branch == 2) {
            const bool below = py < start_y;
            const float turn =
                ((!below) & down & (y < 0.0F)) ? 2.0F : ((below & !down & (y > 0.0F)) ? -2.0F : 0.0F);
            return turn * half;
        }
        if (!(y < 0.0F)) {
            return 0.0F;
        }
        const float c = (branch == 1) ? -1.0F : ((x < -1.0F) ? -1.0F : ((x > 1.0F) ? 1.0F : x));
        return ::fmaf(-half, c, half);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool near(
        const SegmentFrameF32& f, float px, float py, float (&g)[1]) const noexcept {
        SegmentLogF32 s;
        const bool ok = eval_segment_log(f, px, py, s);
        const float ay = ::fabsf(s.y);
        const float xy = s.x * ay;
        const float zr = ::fmaf(s.x, s.x, ::fmaf(-s.y, s.y, -1.0F));
        const float angle = ::atan2f(2.0F * ::fabsf(xy), zr);
        const float sum = (::copysignf(1.0F, xy) < 0.0F) ? ::fmaf(2.0F, 3.14159265358979323846F, -angle) : angle;
        const float v = ::fmaf(ay, s.j, ::fmaf(-s.x, ::fabsf(s.i), sum));
        g[0] = ::fmaf((s.y < 0.0F) ? -scale : scale, v, offset + jump(s.x, s.y, py));
        // The value has a jump on the whole line of the segment.
        return ok & s.decided;
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool far(
        const SegmentFrameF32& f, float px, float py, float (&g)[1]) const noexcept {
        const float ct[5] = {0.0F, 1.0F / 6.0F, 1.0F / 20.0F, 1.0F / 42.0F, 1.0F / 72.0F};
        const Complex32 z = segment_offset(f, px, py);
        const float x = ::fmaf(z.re, f.ixf, z.im * f.iyf);
        float y = ::fmaf(z.im, f.ixf, -(z.re * f.iyf));
        const bool ok = snap_to_line(f, ::fmaf(::fabsf(x) + ::fabsf(y), 4.0F * 0x1p-22F, f.noise), y);
        const float ay = ::fabsf(y);
        const float r = reciprocal_seed_f32(::fmaf(x, x, y * y));
        const Complex32 w{x * r, -(ay * r)};
        const Complex32 q{::fmaf(w.re, w.re, -(w.im * w.im)), 2.0F * w.re * w.im};
        const float v = ::atan2f(ay, x) - complex_polynomial(q, ct).im;
        g[0] = ::fmaf((y < 0.0F) ? -2.0F * scale : 2.0F * scale, v, offset + jump(x, y, py));
        return ok;
    }
};

/// Velocity of a segment with given densities (see SegmentVelocitySum).
struct SegmentVelocitySumF32 {
    static constexpr int kTerms = 11;
    float c0r, c0i, c1r, c1i;
    Complex32 m[kTerms];
    float half;

    TENUON_HD TENUON_FORCEINLINE void setup(const SegmentFrameF32& f, float s1, float s2, float sc) noexcept {
        constexpr float kInv4Pi = 0.0795774715459476678844F;
        const float d = kInv4Pi * (s2 - s1);
        const float ks = kInv4Pi * (s1 + s2);
        const float kc = (2.0F * kInv4Pi) * sc;
        c0r = ::fmaf(f.ty, ks, f.tx * kc);
        c0i = ::fmaf(f.tx, ks, -(f.ty * kc));
        c1r = f.ty * d;
        c1i = f.tx * d;
        half = f.half;
        const Complex32 zero{0.0F, 0.0F};
        const Complex32 t2 = complex_mul_add(Complex32{f.tx, f.ty}, Complex32{f.tx, f.ty}, zero);
        Complex32 even{2.0F * kc, 2.0F * ks};
        Complex32 odd{-2.0F * c1r, 2.0F * c1i};
        m[0] = even;
        TENUON_UNROLL
        for (int k = 1; k < kTerms; k += 2) {
            const float a = 1.0F / static_cast<float>(k + 2);
            even = complex_mul_add(even, t2, zero);
            m[k] = {a * odd.re, a * odd.im};
            m[k + 1] = {a * even.re, a * even.im};
            odd = complex_mul_add(odd, t2, zero);
        }
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool near(
        const SegmentFrameF32& f, float px, float py, float (&g)[2]) const noexcept {
        SegmentLogF32 s;
        const bool ok = eval_segment_log(f, px, py, s);
        const float yr = ::fmaf(c1r, s.x, ::fmaf(-c1i, s.y, c0r));
        const float yi = ::fmaf(c1r, s.y, ::fmaf(c1i, s.x, c0i));
        g[0] = ::fmaf(s.j, yr, ::fmaf(s.i, yi, -2.0F * c1r));
        g[1] = ::fmaf(s.i, yr, ::fmaf(-s.j, yi, 2.0F * c1i));
        return ok;
    }

    /// Add the velocity to `sum`.
    TENUON_HD TENUON_FORCEINLINE void far(
        const SegmentFrameF32& f, float px, float py, float (&sum)[2]) const noexcept {
        const Complex32 z = segment_offset(f, px, py);
        const float r = half * reciprocal_seed_f32(::fmaf(z.re, z.re, z.im * z.im));
        const Complex32 u{z.re * r, -(z.im * r)};
        Complex32 a = m[kTerms - 1];
        TENUON_UNROLL
        for (int k = kTerms - 2; k >= 0; --k) {
            a = complex_mul_add(a, u, m[k]);
        }
        sum[0] = ::fmaf(u.re, a.re, ::fmaf(-u.im, a.im, sum[0]));
        sum[1] = ::fmaf(-u.re, a.im, ::fmaf(-u.im, a.re, sum[1]));
    }
};

}  // namespace tenuon::ops::detail
