// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Near field of the planar polygon potentials in 64-bit fixed-point arithmetic, for GPUs with
// slow float64 units.
//
// The formulas are those of laplace_polygon_panel.hpp with two changes that remove products:
//   - The second axis of the local frame points in the opposite direction, so all terms of the
//     sums are additions.
//   - The real part of the solid angle of a triangle (Van Oosterom and Strackee, 1983) uses
//     the edge lengths instead of the dot products of the corner vectors:
//       2 D = (ra + rb) (rb + rc) (rc + ra) - ab^2 rc - bc^2 ra - ca^2 rb.
// Lengths are in units of 2 pi 2^S, where 2^S is a power of two near the diameter. All corner
// distances of a near target must be below 2 in these units. So the far-field ratio has a
// limit, and S contains a margin `spread` for large ratios.
//
// A fixed-point number has a constant absolute error. Targets for which this is not
// sufficient are detected (`ok` = false): the plane of the polygon, the corners and the edges.
// The caller then uses the float64 functions.

#include <cmath>
#include <cstdint>

#include "tenuon/core/config.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/ops/laplace_fixed_math.hpp"
#include "tenuon/ops/laplace_polygon_panel.hpp"

namespace tenuon::ops::detail {

/// Polygon data for the near field in fixed-point numbers. The comments give the units.
struct FixedPanel {
    tenuon::core::Vec3<double> corner;  // Corner 0 in global coordinates.
    FixedParts e1[3], e2[3], e3[3];     // Frame / (2 pi) + 1/4, 2^-64.
    std::int64_t d0, x2, y2, x3, y3;    // Corners 1 = (d0, 0), 2 and 3, 2^-60.
    std::uint64_t d1, d2, d3;           // Edge lengths, 2^-60.
    FixedParts s1, c1, s2, c2, s3, c3;  // Sine and cosine of the edges 1 to 3, plus 1, 2^-61.
    std::uint64_t q01, q12, q02, q23, q30;  // Squared distances of the corners, 2^-(66 + 2 n).
    std::uint64_t a1, a2;               // Twice the areas of the triangles, the larger one near 2^61.
    std::uint64_t z_min;                // Smallest distance from the plane, 2^-60.
    std::uint32_t reach;                // Upper limit of the diameter, 2^-28.
    std::uint32_t top;                  // Exponent for the conversion of the target.
    std::uint32_t shift;                // 10 + 2 n with the margin n of the scale.
    std::uint32_t area_shift;           // The unit of a1 and a2 is 2^-(68 + 2 n + area_shift).
    int scale;                          // S.
};

/// Margin of the scale for a far-field ratio, or -1 when the fixed-point functions do not apply.
[[nodiscard]] inline int fixed_panel_spread(double far_field_ratio) noexcept {
    for (int n = 0; n <= 4; ++n) {
        if (far_field_ratio + 1.0 <= 6.1 * static_cast<double>(1 << n)) {
            return n;
        }
    }
    return -1;
}

/// Derive the near-field data. The return value is false when the fixed-point functions do not
/// apply to this polygon.
///
/// The factors of signed products have an offset that makes them positive: 1/4 for the frame
/// and 1 for the sine and cosine values. The evaluation subtracts the offset.
template <class Element>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool make_fixed_panel(
    const Element& elem, int spread, FixedPanel& p) noexcept {
    constexpr double kInv2Pi = 0.15915494309189533576888376337251;
    const std::uint32_t eb = (high_bits_f64(elem.diameter) >> 20) & 0x7FFU;
    const std::uint32_t es = eb + static_cast<std::uint32_t>(spread);
    p.scale = static_cast<int>(es) - 1023;
    p.top = es + 4U;
    p.shift = 10U + 2U * static_cast<std::uint32_t>(spread);
    p.corner = elem.corners_proj[0];
    const auto axis = [](const tenuon::core::Vec3<double>& v, double f, FixedParts (&out)[3]) {
        constexpr std::int64_t kQuarter = std::int64_t{1} << 62;
        out[0] = split_positive(fixed_from_f64(v.x * f, 1021U) + kQuarter);
        out[1] = split_positive(fixed_from_f64(v.y * f, 1021U) + kQuarter);
        out[2] = split_positive(fixed_from_f64(v.z * f, 1021U) + kQuarter);
    };
    axis(elem.e1, kInv2Pi, p.e1);
    axis(elem.e2, -kInv2Pi, p.e2);
    axis(elem.normal, kInv2Pi, p.e3);
    const auto length = [&](double v) { return fixed_from_f64(v * kInv2Pi, es + 2U); };
    const auto unit = [](double v, bool active) {
        return split_positive((active ? fixed_from_f64(v, 1024U) : 0) + (std::int64_t{1} << 61));
    };
    const std::uint32_t mask = elem.edge_mask;
    const bool m1 = (mask & 2U) != 0U;
    const bool m2 = (mask & 4U) != 0U;
    const bool m3 = (mask & 8U) != 0U;
    p.d0 = length(elem.edge_len[0]);
    p.x2 = length(elem.x_loc[2] - elem.x_loc[0]);
    p.y2 = length(elem.y_loc[0] - elem.y_loc[2]);
    p.x3 = length(elem.x_loc[3] - elem.x_loc[0]);
    p.y3 = length(elem.y_loc[0] - elem.y_loc[3]);
    p.d1 = m1 ? static_cast<std::uint64_t>(length(elem.edge_len[1])) : 0U;
    p.d2 = m2 ? static_cast<std::uint64_t>(length(elem.edge_len[2])) : 0U;
    p.d3 = m3 ? static_cast<std::uint64_t>(length(elem.edge_len[3])) : 0U;
    p.s1 = unit(elem.edge_sin[1], m1);
    p.c1 = unit(elem.edge_cos[1], m1);
    p.s2 = unit(elem.edge_sin[2], m2);
    p.c2 = unit(elem.edge_cos[2], m2);
    p.s3 = unit(elem.edge_sin[3], m3);
    p.c3 = unit(elem.edge_cos[3], m3);

    // Squared lengths and areas from the same coordinates as the corner distances of the
    // targets. The shifts keep the leading bits.
    const auto part = [&](std::int64_t v) {
        return split_fixed(static_cast<std::int64_t>(static_cast<std::uint64_t>(v) << (4 + spread)));
    };
    const auto square = [&](std::int64_t dx, std::int64_t dy) {
        FixedSquares q;
        q.add(part(dx));
        q.add(part(dy));
        return q.value() << 2;
    };
    p.q01 = square(p.d0, 0);
    p.q12 = square(p.x2 - p.d0, p.y2);
    p.q02 = square(p.x2, p.y2);
    p.q23 = square(p.x3 - p.x2, p.y3 - p.y2);
    p.q30 = square(p.x3, p.y3);
    FixedSum a1;
    a1.subtract(part(p.d0), part(p.y2));
    FixedSum a2;
    a2.add(part(p.y2), part(p.x3));
    a2.subtract(part(p.x2), part(p.y3));
    const std::int64_t t1 = a1.value();
    const std::int64_t t2 = (m2 && m3) ? a2.value() : 0;
    const std::uint32_t up = static_cast<std::uint32_t>(
        leading_zeros(high_word(static_cast<std::uint64_t>(t1)) | high_word(static_cast<std::uint64_t>(t2))) - 2) & 63U;
    p.a1 = static_cast<std::uint64_t>(t1) << up;
    p.a2 = static_cast<std::uint64_t>(t2) << up;
    p.area_shift = up - 4U;
    p.z_min = static_cast<std::uint64_t>(length(4.0 * elem.plane_tol));
    p.reach = high_word(static_cast<std::uint64_t>(length(elem.diameter))) + 2U;
    // Very thin polygons need the relative precision of float64 numbers.
    return ((mask & 1U) != 0U) & (eb > 900U) & (eb < 1150U) & (t1 >= 0) & (t2 >= 0) &
           (t1 + t2 > (std::int64_t{1} << 54));
}

/// Coordinate of the target on an axis in units of 2^-60. The parts of r have the units
/// 2^(S - 58), and `offset` is the sum of the components of r.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t project_fixed(
    const FixedParts (&r)[3], const FixedParts (&e)[3], std::uint64_t offset) noexcept {
    FixedSum s;
    s.add(r[0], e[0]);
    s.add(r[1], e[1]);
    s.add(r[2], e[2]);
    return static_cast<std::int64_t>(
        (static_cast<std::uint64_t>(s.high) << 2) + static_cast<std::uint64_t>(s.cross >> 28) - offset);
}

/// Distance of the target (x, y) from the line of an edge in the units of x and y. The factors s
/// and c contain the offset 1.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t edge_distance_fixed(
    std::int64_t x, const FixedParts& s, std::int64_t y, const FixedParts& c) noexcept {
    FixedSum d;
    d.add(split_fixed(x), s);
    d.add(split_fixed(y), c);
    return static_cast<std::int64_t>((static_cast<std::uint64_t>(d.high) << 3) +
                                     static_cast<std::uint64_t>(d.cross >> 27)) - (x + y);
}

/// Upper bits of the magnitude of a signed number.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::uint32_t magnitude_bits(std::int64_t a) noexcept {
    const std::uint32_t h = high_word(static_cast<std::uint64_t>(a));
    return h ^ (0U - (h >> 31));
}

/// a 2^n for a signed number.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t shift_left(std::int64_t a, std::uint32_t n) noexcept {
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) << (n & 63U));
}

/// Evaluate the near field of a polygon with unit density. The return value is false when
/// the target needs the float64 functions.
template <int kWhat>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool eval_fixed_panel(
    const FixedPanel& p, const tenuon::core::Vec3<double>& xp, PanelValues& out) noexcept {
    static_assert((kWhat & ~(kPanelDouble | kPanelSingle)) == 0);
    const std::int64_t rx = fixed_from_f64(xp.x - p.corner.x, p.top);
    const std::int64_t ry = fixed_from_f64(xp.y - p.corner.y, p.top);
    const std::int64_t rz = fixed_from_f64(xp.z - p.corner.z, p.top);
    const std::uint64_t offset = static_cast<std::uint64_t>(rx + ry + rz);
    const FixedParts r[3] = {split_fixed(rx), split_fixed(ry), split_fixed(rz)};
    const std::int64_t xt = project_fixed(r, p.e1, offset);
    const std::int64_t yt = project_fixed(r, p.e2, offset);
    const std::int64_t zt = project_fixed(r, p.e3, offset);
    const std::int64_t sz = zt >> 63;
    const std::uint64_t zt_abs = static_cast<std::uint64_t>((zt ^ sz) - sz);
    bool ok = zt_abs > p.z_min;

    // Shift all lengths by k bits, so that the largest coordinate has its first bit at position
    // 60. The unit is 2^-(60 + k) from here. Else a target close to the polygon would lose
    // relative precision in the squares.
    const int free_bits =
        leading_zeros((magnitude_bits(xt) + p.reach) | (magnitude_bits(yt) + p.reach) | high_word(zt_abs)) - 3;
    const std::uint32_t k = static_cast<std::uint32_t>(free_bits > 0 ? free_bits : 0);
    const std::int64_t d0 = shift_left(p.d0, k);
    const std::int64_t x = shift_left(xt, k);
    const std::int64_t y = shift_left(yt, k);
    const std::uint64_t az = zt_abs << (k & 63U);
    const std::int64_t x1 = x - d0;
    const std::int64_t x2 = shift_left(xt - p.x2, k);
    const std::int64_t y2 = shift_left(yt - p.y2, k);
    const std::int64_t x3 = shift_left(xt - p.x3, k);
    const std::int64_t y3 = shift_left(yt - p.y3, k);

    // Corner distances. Corners 0 and 1 have the same second coordinate.
    const FixedParts y0 = split_fixed(y);
    const FixedParts zp = split_fixed(static_cast<std::int64_t>(az));
    FixedSquares w2{1, std::int64_t{1} << 28};  // Half of the largest rounding error.
    w2.add(zp);
    FixedSquares w3 = w2;
    FixedSquares w0 = w2;
    w0.add(y0);
    FixedSquares w1 = w0;
    w0.add(split_fixed(x));
    w1.add(split_fixed(x1));
    w2.add(split_fixed(x2));
    w2.add(split_fixed(y2));
    w3.add(split_fixed(x3));
    w3.add(split_fixed(y3));
    const std::uint64_t g0 = w0.value();
    const std::uint64_t g1 = w1.value();
    const std::uint64_t g2 = w2.value();
    const std::uint64_t g3 = w3.value();
    const auto smaller = [](std::uint32_t a, std::uint32_t b) { return a < b ? a : b; };
    ok = ok & (smaller(smaller(high_word(g0), high_word(g1)), smaller(high_word(g2), high_word(g3))) >= 4096U);
    const std::uint64_t r0 = sqrt_fixed(g0);
    const std::uint64_t r1 = sqrt_fixed(g1);
    const std::uint64_t r2 = sqrt_fixed(g2);
    const std::uint64_t r3 = sqrt_fixed(g3);

    // Solid angle. A second shift by m bits moves the first bit of the largest distance to
    // position 61. This distance is at least half of the diameter, so `right` is not negative.
    // The products with the constants have `right` more bits than the products of the distances.
    const std::uint32_t m = static_cast<std::uint32_t>(
        leading_zeros(high_word(r0) | high_word(r1) | high_word(r2) | high_word(r3)) - 2) & 63U;
    const std::uint32_t right = (p.shift - 2U * (k + m)) & 63U;
    const std::uint64_t t0 = r0 << m;
    const std::uint64_t t1 = r1 << m;
    const std::uint64_t t2 = r2 << m;
    const std::uint64_t t3 = r3 << m;
    const std::uint64_t s02 = t0 + t2;
    const std::uint64_t v1 = mul_high_fixed(p.q01, t2) + mul_high_fixed(p.q12, t0) + mul_high_fixed(p.q02, t1);
    const std::uint64_t v2 = mul_high_fixed(p.q02, t3) + mul_high_fixed(p.q23, t0) + mul_high_fixed(p.q30, t2);
    const std::int64_t d1 = static_cast<std::int64_t>(
        mul_high_fixed(mul_high_fixed(t0 + t1, t1 + t2), s02) - (v1 >> right));
    const std::int64_t d2 = static_cast<std::int64_t>(
        mul_high_fixed(mul_high_fixed(t2 + t3, t3 + t0), s02) - (v2 >> right));
    // The imaginary parts use all bits of z. They have `right_z` more bits than d1 and d2.
    const std::uint32_t lz = static_cast<std::uint32_t>(leading_zeros(high_word(az)));
    const std::uint64_t zs = az << ((lz - 1U) & 63U);
    const std::uint32_t right_z = (right + p.area_shift + lz - m) & 63U;
    const std::uint64_t u1 = mul_high_fixed(zs, p.a1);
    const std::uint64_t u2 = mul_high_fixed(zs, p.a2);
    const std::uint64_t c1 = u1 >> right_z;
    const std::uint64_t c2 = u2 >> right_z;
    // The rounding errors of d1 and d2 are proportional to the products of the distances.
    // Each of the two complex numbers (d, c) must be large enough.
    const std::uint32_t h1 = magnitude_bits(d1) | high_word(c1);
    const std::uint32_t h2 = magnitude_bits(d2) | high_word(c2);
    ok = ok & (smaller(h1, h2) >= (1U << 20));
    const std::uint32_t n = static_cast<std::uint32_t>(leading_zeros(h1 | h2) - 2) & 63U;
    const FixedParts f1 = split_fixed(shift_left(d1, n));
    const FixedParts f2 = split_fixed(shift_left(d2, n));
    FixedSum re;
    re.add(f1, f2);
    re.subtract(split_fixed(static_cast<std::int64_t>(c1 << n)), split_fixed(static_cast<std::int64_t>(c2 << n)));
    // The larger of u1 and u2 is not below 2^59, so n is not above right_z + 2.
    FixedSum im;
    im.add(f1, split_fixed(static_cast<std::int64_t>(u2)));
    im.add(f2, split_fixed(static_cast<std::int64_t>(u1)));
    const std::int64_t iv = static_cast<std::int64_t>(static_cast<std::uint64_t>(im.high) << 2) + (im.cross >> 28);
    ok = ok & (iv >= 0);
    std::uint32_t extra = 0U;
    const std::uint64_t angle = angle_fixed(static_cast<std::uint64_t>(iv), right_z + 2U - n, re.value(), extra);
    const std::uint64_t theta = angle >> (extra & 63U);

    if constexpr ((kWhat & kPanelSingle) != 0) {
        const std::int64_t n0 = half_log_ratio_fixed(r0 + r1, static_cast<std::uint64_t>(d0), ok);
        const std::int64_t n1 = half_log_ratio_fixed(r1 + r2, p.d1 << (k & 63U), ok);
        const std::int64_t n2 = half_log_ratio_fixed(r2 + r3, p.d2 << (k & 63U), ok);
        const std::int64_t n3 = half_log_ratio_fixed(r3 + r0, p.d3 << (k & 63U), ok);
        const FixedParts l1 = split_fixed(n1);
        const FixedParts l2 = split_fixed(n2);
        const FixedParts l3 = split_fixed(n3);
        FixedSum a;
        a.add(zp, split_fixed(static_cast<std::int64_t>(theta)));
        a.add(y0, split_fixed(n0));
        FixedSum b;
        b.add(split_fixed(edge_distance_fixed(x1, p.s1, y, p.c1)), l1);
        b.add(split_fixed(edge_distance_fixed(x2, p.s2, y2, p.c2)), l2);
        b.add(split_fixed(edge_distance_fixed(x3, p.s3, y3, p.c3)), l3);
        out.phi_s = f64_from_signed_fixed(a.value() + b.value(), p.scale - 57 - static_cast<int>(k));
    }
    if constexpr ((kWhat & kPanelDouble) != 0) {
        constexpr std::uint64_t kInv2Pi65 = 0x517CC1B727220A95ULL;  // 2^65 / (2 pi)
        const double a = f64_from_fixed(mul_high_fixed(angle, kInv2Pi65), -62 - static_cast<int>(extra));
        out.phi_d = f64_of_bits(bits_of_f64(a) | (~static_cast<std::uint64_t>(sz) & 0x8000000000000000ULL));
    }
    return ok;
}

}  // namespace tenuon::ops::detail
