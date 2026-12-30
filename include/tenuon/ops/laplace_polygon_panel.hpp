// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Compact forms of the planar polygon potentials for GPUs with slow float64 units.
//
// The functions give the same values as the reference functions in laplace_polygon.cuh, in
// a frame with corner 0 as the origin and edge 0 on the first axis:
//   - Solid angle: the two triangles of a quadrilateral have the complex numbers
//     D_k + i a_k z of Van Oosterom and Strackee (1983). The angle of their product is the
//     sum of the two angles, so one arc tangent is sufficient.
//   - Edge logarithm: ln((ra + rb + d) / (ra + rb - d)) = 2 atanh(d / (ra + rb)).
//   - Gradient of the double layer: the Biot-Savart integral of the closed edge loop, with
//     the cross products in the local frame.
//   - Far field: the quadratic form of the second moments of area is a sum of two squares
//     (Cholesky factors), and all powers of 1 / r come from one reciprocal square root.
// Lengths of the near field are in units of 2 pi 2^E, where 2^E is a power of two near the
// diameter. So float32 start values and thresholds cannot overflow, and the factor
// 1 / (2 pi) of the single layer becomes an addition of E to the exponent.
//
// Targets for which these forms lose accuracy are detected (`ok` = false): the plane of the
// polygon, the lines of the edges and the diagonal. The caller then uses the reference
// functions.
//
// References:
//   - A. Van Oosterom and J. Strackee, "The solid angle of a plane triangle", IEEE Trans.
//     Biomed. Eng. 30 (1983), pp. 125-126.
//   - J. N. Newman, "Distributions of sources and normal dipoles over a quadrilateral
//     panel", J. Eng. Math. 20 (1986), pp. 113-126.
//   - J. D. Jackson, Classical Electrodynamics, 3rd ed., Wiley, 1999, section 4.1.

#include <cmath>
#include <cstdint>

#include "tenuon/core/config.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/ops/gpu_math.hpp"
#include "tenuon/ops/laplace_gpu_math.hpp"

namespace tenuon::ops::detail {

/// Requested quantities of the panel functions (bit mask).
inline constexpr int kPanelDouble = 1;      // Double-layer potential.
inline constexpr int kPanelSingle = 2;      // Single-layer potential.
inline constexpr int kPanelSingleGrad = 4;  // Gradient of the single-layer potential.
inline constexpr int kPanelDoubleGrad = 8;  // Gradient of the double-layer potential.

/// Values of one target and polygon pair. Only the requested members are set.
struct PanelValues {
    double phi_d;
    double phi_s;
    tenuon::core::Vec3<double> grad_s;
    tenuon::core::Vec3<double> grad_d;
};

/// Polygon data for the near field. The length scale `sc` is 1 / (2 pi 2^E), where 2^E is the
/// largest power of two that is not above the diameter.
struct NearPanel {
    tenuon::core::Vec3<double> corner;  // Corner 0 in global coordinates.
    tenuon::core::Vec3<double> e1;      // Frame, scaled with sc.
    tenuon::core::Vec3<double> e2;
    tenuon::core::Vec3<double> e3;
    double d0, x2, y2, x3, y3;          // Corners 1 = (d0, 0), 2 and 3, scaled with sc.
    double d1, d2, d3;                  // Edge lengths, scaled with sc.
    double s1, c1, s2, c2, s3, c3;      // Sine and cosine of the edges 1 to 3.
    double a1, a2;                      // Twice the signed areas of the two triangles.
    double a12;                         // Product of a1 and a2.
    std::uint32_t shift;                // E 2^20 for shift_exponent_f64.
    float z_min;                        // Smallest |z| for the compact forms.
    float a1f, a2f;
    bool convex;                        // The two triangles have the same orientation.
};

/// Polygon data for the far field, scaled with 1 / (4 pi).
struct FarPanel {
    tenuon::core::Vec3<double> center;
    tenuon::core::Vec3<double> u;  // 1.5 r Q r / (4 pi) = (u r)^2 + (v r)^2.
    tenuon::core::Vec3<double> v;
    tenuon::core::Vec3<double> n;
    double area;
    double h;                      // Half of the trace of Q / (4 pi).
};

/// Limits for the selection between the near field and the far field in float32.
struct PanelRange {
    float cx, cy, cz;  // Center for the far field.
    float limit2;      // Squared far-field radius.
    float slope;       // Error bound of the squared distance per unit of coordinate size.
    float center_max;
};

/// Derive the near-field data. The return value is false when the compact forms do not
/// apply to this polygon (degenerate first edge, no area, or an extreme size).
template <class Element>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool make_near_panel(
    const Element& elem, NearPanel& p) noexcept {
    constexpr double kInv2Pi = 0.15915494309189533576888376337251;
    const std::uint32_t eb = (high_bits_f64(elem.diameter) >> 20) & 0x7FFU;
    const double sc = kInv2Pi * f64_of_bits(static_cast<std::uint64_t>((2046U - eb) & 0x7FFU) << 52);
    p.shift = (eb - 1023U) << 20;
    p.corner = elem.corners_proj[0];
    p.e1 = elem.e1 * sc;
    p.e2 = elem.e2 * sc;
    p.e3 = elem.normal * sc;
    const std::uint32_t mask = elem.edge_mask;
    p.d0 = elem.edge_len[0] * sc;
    p.x2 = (elem.x_loc[2] - elem.x_loc[0]) * sc;
    p.y2 = (elem.y_loc[2] - elem.y_loc[0]) * sc;
    p.x3 = (elem.x_loc[3] - elem.x_loc[0]) * sc;
    p.y3 = (elem.y_loc[3] - elem.y_loc[0]) * sc;
    p.d1 = ((mask & 2U) != 0U) ? elem.edge_len[1] * sc : 0.0;
    p.d2 = ((mask & 4U) != 0U) ? elem.edge_len[2] * sc : 0.0;
    p.d3 = ((mask & 8U) != 0U) ? elem.edge_len[3] * sc : 0.0;
    p.s1 = elem.edge_sin[1];
    p.c1 = elem.edge_cos[1];
    p.s2 = elem.edge_sin[2];
    p.c2 = elem.edge_cos[2];
    p.s3 = elem.edge_sin[3];
    p.c3 = elem.edge_cos[3];
    p.a1 = p.d0 * p.y2;
    const bool second = (mask & 12U) == 12U;
    p.a2 = second ? ::fma(p.x2, p.y3, -(p.y2 * p.x3)) : 0.0;
    p.a12 = p.a1 * p.a2;
    p.a1f = static_cast<float>(p.a1);
    p.a2f = static_cast<float>(p.a2);
    p.convex = (p.a1f > 0.0F) & (p.a2f >= 0.0F);
    p.z_min = 4.0F * static_cast<float>(elem.plane_tol * sc);
    return ((mask & 1U) != 0U) & (eb > 963U) & (eb < 1083U) &
           (::fabsf(p.a1f) + ::fabsf(p.a2f) > 2.5e-14F);
}

/// Derive the far-field data. The return value is false when the second moments of area are
/// not a sum of squares (a polygon that intersects itself).
template <class Element>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool make_far_panel(
    const Element& elem, bool quadrupole, FarPanel& p) noexcept {
    constexpr double kInv4Pi = 0.07957747154594766788444188168626;
    p.center = elem.far_center;
    p.n = elem.normal;
    p.area = kInv4Pi * elem.area;
    p.h = quadrupole ? (0.5 * kInv4Pi) * (elem.q_xx + elem.q_yy) : 0.0;
    const double k = quadrupole ? 1.5 * kInv4Pi : 0.0;
    const bool positive = elem.q_xx > 0.0;
    const double m = positive ? elem.q_xy * reciprocal_f64(elem.q_xx) : 0.0;
    const double w = ::fma(-m, elem.q_xy, elem.q_yy);
    const double ku = k * elem.q_xx;
    const double kv = k * w;
    const double su = (ku > 0.0) ? sqrt_pos_f64(ku) : 0.0;
    const double sv = (kv > 0.0) ? sqrt_pos_f64(kv) : 0.0;
    p.u = (elem.e1 + elem.e2 * m) * su;
    p.v = elem.e2 * sv;
    return positive & (w >= -1.0e-13 * elem.q_xx);
}

/// Derive the float32 limits for the selection of the field.
template <class Element>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE PanelRange make_panel_range(
    const Element& elem, double far_field_ratio) noexcept {
    PanelRange r{};
    r.cx = static_cast<float>(elem.far_center.x);
    r.cy = static_cast<float>(elem.far_center.y);
    r.cz = static_cast<float>(elem.far_center.z);
    r.center_max = ::fmaxf(::fmaxf(::fabsf(r.cx), ::fabsf(r.cy)), ::fabsf(r.cz));
    // Beyond 2^17 diameters the reference function evaluates a near-field pair.
    const double limit = ::fmin(far_field_ratio, 131072.0) * elem.diameter;
    const float lf = static_cast<float>(limit);
    r.limit2 = lf * lf;
    // Each difference of two rounded coordinates has an error below 2^-23 (|x| + |c|).
    r.slope = lf * (4.0F * 0x1p-23F);
    return r;
}

/// Field of a pair: 0 = near, 1 = far, 2 = not decided in float32.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE int select_panel_field(
    const PanelRange& r, float x, float y, float z) noexcept {
    const float dx = x - r.cx;
    const float dy = y - r.cy;
    const float dz = z - r.cz;
    const float d2 = ::fmaf(dx, dx, ::fmaf(dy, dy, dz * dz));
    const float size = ::fmaxf(::fmaxf(::fabsf(x), ::fabsf(y)), ::fabsf(z)) + r.center_max;
    const float bound = ::fmaf(r.slope, size, r.limit2 * 0x1p-20F);
    const float diff = d2 - r.limit2;
    const bool far_ok = (d2 > 0x1p-100F) & (d2 < 0x1p100F);
    return (diff > bound) ? (far_ok ? 1 : 2) : ((diff < -bound) ? 0 : 2);
}

/// Exact float64 selection of the reference functions: true for the far field.
template <class Element>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool is_far_panel(
    const Element& elem, const tenuon::core::Vec3<double>& xp, double far_field_ratio) noexcept {
    const tenuon::core::Vec3<double> r = xp - elem.far_center;
    const double r2 = tenuon::core::dot(r, r);
    const double t = far_field_ratio * elem.diameter;
    return tenuon::core::Math<double>::isfinite(far_field_ratio) && (r2 > t * t);
}

/// Factor of an edge in the Biot-Savart integral times the edge length:
/// d (ra + rb) / (ra rb (ra rb + Ra . Rb)). Close to an edge, ra rb + Ra . Rb loses precision.
/// Then `ok` becomes false: the limit is 1 / 64 of ra rb.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE double edge_loop_factor(
    double ra, float raf, double rb, float rbf, double dot_ab, double d, bool& ok) noexcept {
    const double rr = ra * rb;
    const double s = rr + dot_ab;
    const double den = rr * s;
    const float rrf = raf * rbf;
    const float sf = f32_from_f64(s);
    ok = ok & (sf > rrf * 0x1p-6F);
    const double r = f64_from_pos_f32(reciprocal_seed_f32(rrf * sf));
    const double e = ::fma(-den, r, 1.0);
    return (ra + rb) * d * ::fma(r, ::fma(e, e, e), r);
}

/// Evaluate the near field of a polygon with unit density. The return value is false when
/// the target needs the reference function.
///
/// The gradient of the double layer is the Biot-Savart integral of the closed edge loop
/// without regularization. For the edge from corner a to corner b with R = target - corner,
/// this is (Ra x Rb) (ra + rb) / (ra rb (ra rb + Ra . Rb)) / (4 pi).
template <int kWhat>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool eval_near_panel(
    const NearPanel& p, const tenuon::core::Vec3<double>& xp, PanelValues& out) noexcept {
    using V3 = tenuon::core::Vec3<double>;
    constexpr double kInv2Pi = 0.15915494309189533576888376337251;
    constexpr double kInv4Pi = 0.07957747154594766788444188168626;
    constexpr bool kLoop = (kWhat & kPanelDoubleGrad) != 0;
    constexpr bool kAngle = (kWhat & (kPanelDouble | kPanelSingle | kPanelSingleGrad)) != 0;
    constexpr bool kLogs = (kWhat & (kPanelSingle | kPanelSingleGrad)) != 0;

    const double rx = xp.x - p.corner.x;
    const double ry = xp.y - p.corner.y;
    const double rz = xp.z - p.corner.z;
    const double x = ::fma(rx, p.e1.x, ::fma(ry, p.e1.y, rz * p.e1.z));
    const double y = ::fma(rx, p.e2.x, ::fma(ry, p.e2.y, rz * p.e2.z));
    const double z = ::fma(rx, p.e3.x, ::fma(ry, p.e3.y, rz * p.e3.z));
    const double z2 = z * z;
    const float zf = f32_from_f64(z);
    bool ok = !kAngle | (::fabsf(zf) > p.z_min);

    // Corner distances. Corners 0 and 1 have the same second coordinate.
    const double w0 = ::fma(y, y, z2);
    const double x1 = x - p.d0;
    const double x2 = x - p.x2;
    const double y2 = y - p.y2;
    const double x3 = x - p.x3;
    const double y3 = y - p.y3;
    float r0f = 0.0F;
    float r1f = 0.0F;
    float r2f = 0.0F;
    float r3f = 0.0F;
    const double r0 = sqrt_seeded_f64(::fma(x, x, w0), r0f);
    const double r1 = sqrt_seeded_f64(::fma(x1, x1, w0), r1f);
    const double r2 = sqrt_seeded_f64(::fma(x2, x2, ::fma(y2, y2, z2)), r2f);
    const double r3 = sqrt_seeded_f64(::fma(x3, x3, ::fma(y3, y3, z2)), r3f);

    double theta = 0.0;
    const double t01 = ::fma(x, x1, w0);
    const double g2 = ::fma(y, y2, z2);
    const double t12 = ::fma(x1, x2, g2);
    const double t23 = ::fma(x2, x3, ::fma(y2, y3, z2));
    const double t30 = ::fma(x, x3, ::fma(y, y3, z2));
    if constexpr (kAngle) {
        const double q02 = ::fma(r0, r2, ::fma(x, x2, g2));
        const double den1 = ::fma(r1, q02, ::fma(t01, r2, t12 * r0));
        const double den2 = ::fma(r3, q02, ::fma(t23, r0, t30 * r2));
        // Each triangle needs |D| or |a z| well above the rounding error of the terms of D.
        const float r02 = r0f * r2f * 0x1p-7F;
        const float m1 = ::fmaxf(::fabsf(f32_from_f64(den1)), ::fabsf(p.a1f * zf));
        const float m2 = ::fmaxf(::fabsf(f32_from_f64(den2)), ::fabsf(p.a2f * zf));
        ok = ok & (m1 > r02 * r1f) & (m2 > r02 * r3f);
        const double im = z * ::fma(p.a1, den2, p.a2 * den1);
        const double re = ::fma(den1, den2, -(p.a12 * z2));
        // Two angles of one sign: the sum can be above pi, then the product has an angle of
        // the other sign. Two angles of different sign: the sum is between -pi and pi.
        const std::uint32_t sz = high_bits_f64(z) & 0x80000000U;
        const std::uint32_t si = high_bits_f64(im) & 0x80000000U;
        const bool reflex = p.convex & (si != sz);
        const double angle = angle_f64(::fabs(im), re, reflex);
        const std::uint32_t sign = p.convex ? sz : si;
        theta = f64_of_bits(bits_of_f64(angle) ^ (static_cast<std::uint64_t>(sign) << 32));
    }

    // Distance of the target from the line of each edge, in the plane, positive outside.
    // Edge 0 has the distance -y.
    const double p1 = ::fma(x1, p.s1, -(y * p.c1));
    const double p2 = ::fma(x2, p.s2, -(y2 * p.c2));
    const double p3 = ::fma(x3, p.s3, -(y3 * p.c3));
    if constexpr (kLogs) {
        const double l0 = atanh_ratio_f64(p.d0, static_cast<float>(p.d0), r0 + r1, r0f + r1f, ok);
        const double l1 = atanh_ratio_f64(p.d1, static_cast<float>(p.d1), r1 + r2, r1f + r2f, ok);
        const double l2 = atanh_ratio_f64(p.d2, static_cast<float>(p.d2), r2 + r3, r2f + r3f, ok);
        const double l3 = atanh_ratio_f64(p.d3, static_cast<float>(p.d3), r3 + r0, r3f + r0f, ok);
        if constexpr ((kWhat & kPanelSingle) != 0) {
            const double sum = ::fma(z, theta, ::fma(p1, l1, ::fma(p2, l2, ::fma(p3, l3, -(y * l0)))));
            out.phi_s = shift_exponent_f64(sum, p.shift);
        }
        if constexpr ((kWhat & kPanelSingleGrad) != 0) {
            const double gx = ::fma(p.s1, l1, ::fma(p.s2, l2, p.s3 * l3));
            const double gy = -::fma(p.c1, l1, ::fma(p.c2, l2, ::fma(p.c3, l3, l0)));
            out.grad_s = V3{
                shift_exponent_f64(::fma(p.e1.x, gx, ::fma(p.e2.x, gy, p.e3.x * theta)), p.shift),
                shift_exponent_f64(::fma(p.e1.y, gx, ::fma(p.e2.y, gy, p.e3.y * theta)), p.shift),
                shift_exponent_f64(::fma(p.e1.z, gx, ::fma(p.e2.z, gy, p.e3.z * theta)), p.shift)};
        }
    }
    if constexpr (kLoop) {
        ok = ok & (::fminf(::fminf(r0f, r1f), ::fminf(r2f, r3f)) > 1.6e-7F);
        const double f0 = edge_loop_factor(r0, r0f, r1, r1f, t01, p.d0, ok);
        const double f1 = edge_loop_factor(r1, r1f, r2, r2f, t12, p.d1, ok);
        const double f2 = edge_loop_factor(r2, r2f, r3, r3f, t23, p.d2, ok);
        const double f3 = edge_loop_factor(r3, r3f, r0, r0f, t30, p.d3, ok);
        const double zk = kInv4Pi * z;
        const double gx = zk * ::fma(p.s1, f1, ::fma(p.s2, f2, p.s3 * f3));
        const double gy = -zk * ::fma(p.c1, f1, ::fma(p.c2, f2, ::fma(p.c3, f3, f0)));
        const double gz = -kInv4Pi * ::fma(p1, f1, ::fma(p2, f2, ::fma(p3, f3, -(y * f0))));
        out.grad_d = V3{
            ::fma(p.e1.x, gx, ::fma(p.e2.x, gy, p.e3.x * gz)),
            ::fma(p.e1.y, gx, ::fma(p.e2.y, gy, p.e3.y * gz)),
            ::fma(p.e1.z, gx, ::fma(p.e2.z, gy, p.e3.z * gz))};
    }
    if constexpr ((kWhat & kPanelDouble) != 0) {
        out.phi_d = -kInv2Pi * theta;
    }
    return ok;
}

/// Evaluate the far field of a polygon with unit density.
template <int kWhat>
TENUON_HD TENUON_FORCEINLINE void eval_far_panel(
    const FarPanel& p, const tenuon::core::Vec3<double>& xp, PanelValues& out) noexcept {
    using V3 = tenuon::core::Vec3<double>;
    const double rx = xp.x - p.center.x;
    const double ry = xp.y - p.center.y;
    const double rz = xp.z - p.center.z;
    const double r2 = ::fma(rx, rx, ::fma(ry, ry, rz * rz));
    const double ri = rsqrt_seeded_f64(r2);
    const double t = ri * ri;
    const double xu = ::fma(rx, p.u.x, ::fma(ry, p.u.y, rz * p.u.z));
    const double xv = ::fma(rx, p.v.x, ::fma(ry, p.v.y, rz * p.v.z));
    const double a = ::fma(xu, xu, xv * xv) * t;  // 1.5 r Q r / (4 pi r^2)
    if constexpr ((kWhat & kPanelSingle) != 0) {
        out.phi_s = -ri * ::fma(t, a - p.h, p.area);
    }
    if constexpr ((kWhat & (kPanelDouble | kPanelSingleGrad | kPanelDoubleGrad)) != 0) {
        // c1 = area - t (3 h - 5 a) belongs to the terms with 1 / r^3.
        const double c1 = ::fma(t, ::fma(5.0, a, -3.0 * p.h), p.area);
        const double r3 = ri * t;
        if constexpr ((kWhat & kPanelSingleGrad) != 0) {
            const double g = r3 * c1;
            const double m = -2.0 * r3 * t;
            const double mu = m * xu;
            const double mv = m * xv;
            out.grad_s = V3{
                ::fma(rx, g, ::fma(p.u.x, mu, p.v.x * mv)),
                ::fma(ry, g, ::fma(p.u.y, mu, p.v.y * mv)),
                ::fma(rz, g, ::fma(p.u.z, mu, p.v.z * mv))};
        }
        if constexpr ((kWhat & (kPanelDouble | kPanelDoubleGrad)) != 0) {
            const double zn = ::fma(rx, p.n.x, ::fma(ry, p.n.y, rz * p.n.z));
            if constexpr ((kWhat & kPanelDouble) != 0) {
                out.phi_d = -(zn * r3) * c1;
            }
            if constexpr ((kWhat & kPanelDoubleGrad) != 0) {
                const double z5 = zn * r3 * t;
                const double cn = -r3 * c1;
                const double cr = z5 * ::fma(t, ::fma(35.0, a, -15.0 * p.h), 3.0 * p.area);
                const double m = -10.0 * z5 * t;
                const double mu = m * xu;
                const double mv = m * xv;
                out.grad_d = V3{
                    ::fma(p.n.x, cn, ::fma(rx, cr, ::fma(p.u.x, mu, p.v.x * mv))),
                    ::fma(p.n.y, cn, ::fma(ry, cr, ::fma(p.u.y, mu, p.v.y * mv))),
                    ::fma(p.n.z, cn, ::fma(rz, cr, ::fma(p.u.z, mu, p.v.z * mv)))};
            }
        }
    }
}

}  // namespace tenuon::ops::detail
