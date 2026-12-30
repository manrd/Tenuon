// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Domain-neutral 2D straight-segment Laplace layer-potential operators.
//
// Evaluates exact closed-form stream-function and velocity Green's integrals
// over 2D line segments with linear or constant density, using local-frame
// antiderivatives in the near field, regrouped forms beyond two segment
// lengths from the segment midpoint, and cancellation-free multipole series
// in powers of (len / (2 z))^2 beyond four segment lengths.
//
// References:
//   - J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed., Cambridge
//     University Press, 2001, chapters 10 and 11.
//   - M. Drela, XFOIL: An analysis and design system for low Reynolds number
//     airfoils, Lecture Notes in Engineering 54, Springer, 1989, pp. 1-12.
//   - M. Abramowitz and I. A. Stegun, Handbook of Mathematical Functions,
//     Dover, 1964, sections 4.1 and 4.6 (series of log(1 + x) and atanh(x)).

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "tenuon/core/config.hpp"
#include "tenuon/core/cpu_pool.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/ops/cpu_tile_utils.hpp"

namespace tenuon::ops {

/// Branch-cut convention for the constant-density 2D logarithmic stream integral.
enum class StreamBranch2D : std::uint8_t {
    NegNormal = 0,   // Cut along local -eta direction; angle in (-pi/2, 3*pi/2].
    PosTangent = 1,  // Cut along local +xi direction; angle in [0, 2*pi).
    GlobalNegY = 2,  // Cut along global -y direction; angle in (0, pi) for y > 0.
};

/// Precomputed 2D segment geometry element (POD, CPU/GPU friendly).
template <typename Real>
struct Segment2DGeom {
    Real sx;
    Real sy;
    Real length;
    Real inv_length;
    Real tx;
    Real ty;
    Real theta;
};

namespace detail {

template <typename Real>
TENUON_HD TENUON_FORCEINLINE constexpr Real laplace2d_tiny() noexcept {
    if constexpr (std::is_same_v<Real, double>) {
        return 1.0e-300;
    } else {
        return std::numeric_limits<float>::min();
    }
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE constexpr Real laplace2d_inv_2pi() noexcept {
    return Real(0.15915494309189533576888376337251);
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE constexpr Real laplace2d_inv_4pi() noexcept {
    return Real(0.07957747154594766788444188168626);
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE constexpr Real laplace2d_two_pi() noexcept {
    return Real(6.28318530717958647692528676655901);
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE Real laplace2d_hypot(Real dx, Real dy) noexcept {
    return std::hypot(dx, dy);
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE Real laplace2d_log(Real x) noexcept {
    return std::log(x);
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE Real laplace2d_log1p(Real x) noexcept {
    return std::log1p(x);
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE Real laplace2d_atan(Real x) noexcept {
    return std::atan(x);
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE Real laplace2d_atan2(Real y, Real x) noexcept {
    return std::atan2(y, x);
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE Real laplace2d_round(Real x) noexcept {
    return std::round(x);
}

// Far-field series (|z| > 4 len, with z the target position relative to the
// segment midpoint in the local frame). Let h = len / 2, w = h / z and
// q = w * w. Then |q| <= 1/64 and, from the Taylor series of log(1 - s / z):
//   F = int_{-h}^{h} dsigma / (z - sigma)   = 2 w (1 + S),
//   int_{-h}^{h} sigma dsigma / (z - sigma) = len S,
//   int_{-h}^{h} log(z - sigma) dsigma      = len (log z - T),
//   int_{-h}^{h} sigma log(z - sigma) dsigma = -h len w U,
// with S = sum_{k>=1} q^k / (2k + 1), T = sum_{k>=1} q^k / (2k (2k + 1)) and
// U = sum_{k>=0} q^k / ((2k + 1) (2k + 3)). These forms have no cancellation.
// The closed forms subtract O(len) terms to get a much smaller result, and lose
// a factor |z| / len (stream function) or (|z| / len)^2 (velocity) of precision.
// The term count gives a truncation error below the unit roundoff of Real.

/// Squared far-field radius in units of the segment length.
template <typename Real>
TENUON_HD TENUON_FORCEINLINE constexpr Real laplace2d_far_radius2() noexcept {
    return Real(16);
}

/// Number of series terms for the far-field forms.
template <typename Real>
TENUON_HD TENUON_FORCEINLINE constexpr int laplace2d_far_terms() noexcept {
    return std::is_same_v<Real, double> ? 9 : 4;
}

/// Coefficient k of S / q: 1 / (2k + 3).
template <typename Real>
TENUON_HD TENUON_FORCEINLINE constexpr Real laplace2d_far_coef_s(int k) noexcept {
    return Real(1) / Real(2 * k + 3);
}

/// Coefficient k of T / q: 1 / ((2k + 2) (2k + 3)).
template <typename Real>
TENUON_HD TENUON_FORCEINLINE constexpr Real laplace2d_far_coef_t(int k) noexcept {
    return Real(1) / Real((2 * k + 2) * (2 * k + 3));
}

/// Coefficient k of U: 1 / ((2k + 1) (2k + 3)).
template <typename Real>
TENUON_HD TENUON_FORCEINLINE constexpr Real laplace2d_far_coef_u(int k) noexcept {
    return Real(1) / Real((2 * k + 1) * (2 * k + 3));
}

/// Computes w = h / z and q = w * w for z = xc + i eta, with rmid2 = |z|^2.
template <typename Real>
TENUON_HD TENUON_FORCEINLINE void laplace2d_far_wq(
    Real xc, Real eta, Real rmid2, Real len, Real& wr, Real& wi, Real& qr, Real& qi) noexcept {
    const Real s = Real(0.5) * len / rmid2;
    wr = s * xc;
    wi = -s * eta;
    qr = tenuon::core::Math<Real>::mul_add(wr, wr, -(wi * wi));
    qi = Real(2) * wr * wi;
}

/// One complex Horner step b = coef + b * q of the far-field series (coef is real).
template <typename Real>
TENUON_HD TENUON_FORCEINLINE void laplace2d_horner_step(
    Real& br, Real& bi, Real qr, Real qi, Real coef) noexcept {
    using M = tenuon::core::Math<Real>;
    const Real re = M::mul_add(br, qr, M::mul_add(-bi, qi, coef));
    bi = M::mul_add(br, qi, bi * qr);
    br = re;
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE Segment2DGeom<Real> make_segment_2d_geom(
    Real sx, Real sy, Real ex, Real ey) noexcept {
    const Real dx = ex - sx;
    const Real dy = ey - sy;
    const Real len = laplace2d_hypot(dx, dy);
    const Real inv_len = Real(1) / len;
    return Segment2DGeom<Real>{sx, sy, len, inv_len, dx * inv_len, dy * inv_len, laplace2d_atan2(dy, dx)};
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE Real clean_eta_2d(Real eta, Real len, Real clean_eta_tol) noexcept {
    if (std::abs(eta) <= clean_eta_tol * len) {
        return Real(0);
    }
    return eta;
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE Real stream_f0(Real t, Real eta) noexcept {
    const Real tiny = laplace2d_tiny<Real>();
    const Real d2 = t * t + eta * eta;
    const Real safe = (d2 > tiny) ? d2 : tiny;
    const Real ang = (std::abs(eta) < tiny) ? Real(0) : (Real(2) * eta * laplace2d_atan(t / eta));
    return t * laplace2d_log(safe) - Real(2) * t + ang;
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE Real stream_f1(Real t, Real eta) noexcept {
    const Real tiny = laplace2d_tiny<Real>();
    const Real d2 = t * t + eta * eta;
    const Real safe = (d2 > tiny) ? d2 : tiny;
    return Real(0.5) * d2 * (laplace2d_log(safe) - Real(1));
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE void eval_stream_linear_local(
    Real xi, Real eta, Real len, Real inv_len, Real& psi1, Real& psi2) noexcept {
    const Real k = laplace2d_inv_4pi<Real>();
    const Real xc = xi - Real(0.5) * len;
    const Real rmid2 = xc * xc + eta * eta;
    if (rmid2 > laplace2d_far_radius2<Real>() * len * len) {
        constexpr int nt = laplace2d_far_terms<Real>();
        Real wr = Real(0);
        Real wi = Real(0);
        Real qr = Real(0);
        Real qi = Real(0);
        laplace2d_far_wq(xc, eta, rmid2, len, wr, wi, qr, qi);
        Real cr = laplace2d_far_coef_t<Real>(nt - 1);
        Real ci = Real(0);
        TENUON_UNROLL
        for (int j = nt - 2; j >= 0; --j) {
            laplace2d_horner_step(cr, ci, qr, qi, laplace2d_far_coef_t<Real>(j));
        }
        Real ur = laplace2d_far_coef_u<Real>(nt);
        Real ui = Real(0);
        TENUON_UNROLL
        for (int j = nt - 1; j >= 0; --j) {
            laplace2d_horner_step(ur, ui, qr, qi, laplace2d_far_coef_u<Real>(j));
        }
        const Real t_re = cr * qr - ci * qi;
        const Real p0 = len * (laplace2d_log(rmid2) - Real(2) * t_re);
        const Real p1_over_l = -len * (wr * ur - wi * ui);
        psi1 = k * (Real(0.5) * p0 - p1_over_l);
        psi2 = k * (Real(0.5) * p0 + p1_over_l);
    } else if (rmid2 > Real(4) * len * len) {
        const Real tiny = laplace2d_tiny<Real>();
        const Real b = xi - len;
        Real rb2 = b * b + eta * eta;
        if (rb2 <= tiny) {
            rb2 = tiny;
        }
        const Real arg = (Real(2) * xc * len) / rb2;
        const Real lam = laplace2d_log1p((arg > Real(-1)) ? arg : Real(0));
        const Real i0 = laplace2d_atan2(eta * len, eta * eta + xi * b);
        Real ra2 = xi * xi + eta * eta;
        if (ra2 <= tiny) {
            ra2 = tiny;
        }
        const Real p0 = Real(0.5) * len * (laplace2d_log(ra2) + laplace2d_log(rb2))
                        + xc * lam - Real(2) * len + Real(2) * eta * i0;
        const Real p1 = Real(0.5) * lam * (xc * xc - Real(0.25) * len * len - eta * eta)
                        - xc * len + Real(2) * xc * eta * i0;
        const Real p1_over_l = p1 * inv_len;
        psi1 = k * (Real(0.5) * p0 - p1_over_l);
        psi2 = k * (Real(0.5) * p0 + p1_over_l);
    } else {
        const Real i0 = stream_f0(xi, eta) - stream_f0(xi - len, eta);
        const Real df1 = stream_f1(xi, eta) - stream_f1(xi - len, eta);
        const Real t_rel = xi * inv_len;
        const Real df1_over_l = df1 * inv_len;
        psi1 = k * ((Real(1) - t_rel) * i0 + df1_over_l);
        psi2 = k * (t_rel * i0 - df1_over_l);
    }
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE Real eval_stream_const_standard(Real xi, Real eta, Real len) noexcept {
    const Real tiny = laplace2d_tiny<Real>();
    const Real t2 = xi - len;
    const Real pa = laplace2d_atan2(eta, xi);
    const Real pb = laplace2d_atan2(eta, t2);
    const Real xc = xi - Real(0.5) * len;
    if (xc * xc + eta * eta > Real(4) * len * len) {
        Real rb2 = t2 * t2 + eta * eta;
        if (rb2 <= tiny) {
            rb2 = tiny;
        }
        const Real arg = (Real(2) * xc * len) / rb2;
        const Real lam = laplace2d_log1p((arg > Real(-1)) ? arg : Real(0));
        const Real i0 = laplace2d_atan2(eta * len, eta * eta + xi * t2);
        return Real(0.5) * len * (pa + pb) - xc * i0 + Real(0.5) * eta * lam;
    }
    Real r1 = xi * xi + eta * eta;
    Real r2 = t2 * t2 + eta * eta;
    if (r1 <= tiny) {
        r1 = tiny;
    }
    if (r2 <= tiny) {
        r2 = tiny;
    }
    return xi * pa + Real(0.5) * eta * laplace2d_log(r1)
           - (t2 * pb + Real(0.5) * eta * laplace2d_log(r2));
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE Real eval_stream_const_branch(
    Real px,
    Real py,
    Real sx,
    Real sy,
    Real len,
    Real tx,
    Real ty,
    Real theta,
    StreamBranch2D branch,
    bool include_theta,
    Real clean_eta_tol) noexcept {
    const Real rx = px - sx;
    const Real ry = py - sy;
    const Real xi = rx * tx + ry * ty;
    const Real eta_raw = -rx * ty + ry * tx;
    const Real inv_2pi = laplace2d_inv_2pi<Real>();

    if (branch == StreamBranch2D::GlobalNegY) {
        const bool at_start = (rx == Real(0)) && (ry == Real(0));
        const Real xi_s = at_start ? Real(0) : xi;
        const Real eta_s = at_start ? Real(0) : eta_raw;
        const Real val = eval_stream_const_standard(xi_s, eta_s, len);
        const Real k = at_start
            ? Real(0)
            : laplace2d_round(
                  (laplace2d_atan2(ry, rx) - laplace2d_atan2(eta_raw, xi) - theta) * inv_2pi);
        return (val + (theta + laplace2d_two_pi<Real>() * k) * len) * inv_2pi;
    }

    const Real eta = clean_eta_2d(eta_raw, len, clean_eta_tol);
    const Real val = eval_stream_const_standard(xi, eta, len);
    Real corr = Real(0);
    if (eta < Real(0)) {
        if (branch == StreamBranch2D::NegNormal) {
            Real x_cl = xi;
            if (x_cl < Real(0)) {
                x_cl = Real(0);
            } else if (x_cl > len) {
                x_cl = len;
            }
            corr = len - x_cl;
        } else {
            corr = len;
        }
    }
    const Real th_term = include_theta ? (theta * len * inv_2pi) : Real(0);
    return val * inv_2pi + corr + th_term;
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE void eval_vel_linear_global(
    Real xi,
    Real eta,
    Real len,
    Real inv_len,
    Real tx,
    Real ty,
    Real& g1x,
    Real& g1y,
    Real& g2x,
    Real& g2y) noexcept {
    if constexpr (std::is_same_v<Real, float>) {
        // Far from the panel the closed form below subtracts the panel length
        // from terms of the same size (j1 = xi * j0 + eta * i0 - len), and
        // float32 loses about log10(r / len) digits. There, the four integrals
        // over s in [0, len] with weights (1 - s/len) and (s/len) of eta / D
        // and (xi - s) / D, D = (xi - s)^2 + eta^2, have no cancellation and a
        // smooth integrand, so a 4-point Gauss-Legendre rule gives them to about
        // 1e-7 relative when the midpoint distance exceeds 2.5 panel lengths
        // (P. J. Davis and P. Rabinowitz, "Methods of Numerical Integration",
        // 2nd ed., Academic Press, 1984, section 2.7).
        const float mid = xi - 0.5f * len;
        if (mid * mid + eta * eta > 6.25f * len * len) {
            constexpr float kNode[4] = {-0.8611363115940526f, -0.3399810435848563f,
                                        0.3399810435848563f, 0.8611363115940526f};
            constexpr float kWeight[4] = {0.3478548451374538f, 0.6521451548625461f,
                                          0.6521451548625461f, 0.3478548451374538f};
            float a1 = 0.0f;
            float a2 = 0.0f;
            float b1 = 0.0f;
            float b2 = 0.0f;
            TENUON_UNROLL
            for (int q = 0; q < 4; ++q) {
                const float frac = 0.5f * (1.0f + kNode[q]);  // s / len
                const float s = frac * len;
                const float dx = xi - s;
                const float w = 0.5f * kWeight[q] / (dx * dx + eta * eta);
                a1 += w * (1.0f - frac) * eta;
                a2 += w * frac * eta;
                b1 += w * (1.0f - frac) * dx;
                b2 += w * frac * dx;
            }
            const float k = laplace2d_inv_2pi<float>() * len;
            const float u1 = k * a1;
            const float u2 = k * a2;
            const float v1 = -k * b1;
            const float v2 = -k * b2;
            g1x = u1 * tx - v1 * ty;
            g1y = u1 * ty + v1 * tx;
            g2x = u2 * tx - v2 * ty;
            g2y = u2 * ty + v2 * tx;
            (void)inv_len;
            return;
        }
    } else {
        // In float64 the closed form loses a factor (r / len)^2 of precision. The
        // series has no cancellation. With F and S as in the notes above:
        // i0 = -Im F, j0 = Re F, i1 / len = i0 / 2 - Im S, j1 / len = j0 / 2 + Re S.
        using M = tenuon::core::Math<Real>;
        const Real xc = xi - Real(0.5) * len;
        const Real rmid2 = M::mul_add(xc, xc, eta * eta);
        if (rmid2 > laplace2d_far_radius2<Real>() * len * len) {
            constexpr int nt = laplace2d_far_terms<Real>();
            Real wr = Real(0);
            Real wi = Real(0);
            Real qr = Real(0);
            Real qi = Real(0);
            laplace2d_far_wq(xc, eta, rmid2, len, wr, wi, qr, qi);
            Real br = laplace2d_far_coef_s<Real>(nt - 1);
            Real bi = Real(0);
            TENUON_UNROLL
            for (int j = nt - 2; j >= 0; --j) {
                laplace2d_horner_step(br, bi, qr, qi, laplace2d_far_coef_s<Real>(j));
            }
            const Real sr = M::mul_add(br, qr, -(bi * qi));
            const Real si = M::mul_add(br, qi, bi * qr);
            const Real one_sr = Real(1) + sr;
            const Real i0h = -M::mul_add(wr, si, wi * one_sr);
            const Real j0h = M::mul_add(wr, one_sr, -(wi * si));
            const Real k = laplace2d_inv_2pi<Real>();
            const Real u1 = k * (i0h + si);
            const Real u2 = k * (i0h - si);
            const Real v1 = -k * (j0h - sr);
            const Real v2 = -k * (j0h + sr);
            g1x = u1 * tx - v1 * ty;
            g1y = u1 * ty + v1 * tx;
            g2x = u2 * tx - v2 * ty;
            g2y = u2 * ty + v2 * tx;
            return;
        }
    }
    const Real t2 = xi - len;
    const Real r1 = xi * xi + eta * eta;
    const Real r2 = t2 * t2 + eta * eta;
    const Real i0 = laplace2d_atan2(eta, t2) - laplace2d_atan2(eta, xi);
    const Real j0 = Real(0.5) * laplace2d_log(r1 / r2);
    const Real i1 = xi * i0 - eta * j0;
    const Real j1 = xi * j0 - len + eta * i0;
    const Real k = laplace2d_inv_2pi<Real>();
    const Real i1_l = i1 * inv_len;
    const Real j1_l = j1 * inv_len;
    const Real u1 = k * (i0 - i1_l);
    const Real u2 = k * i1_l;
    const Real v1 = -k * (j0 - j1_l);
    const Real v2 = -k * j1_l;
    g1x = u1 * tx - v1 * ty;
    g1y = u1 * ty + v1 * tx;
    g2x = u2 * tx - v2 * ty;
    g2y = u2 * ty + v2 * tx;
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE void eval_vel_const_global(
    Real xi,
    Real eta_raw,
    Real len,
    Real tx,
    Real ty,
    Real clean_eta_tol,
    Real& gx,
    Real& gy) noexcept {
    const Real eta = clean_eta_2d(eta_raw, len, clean_eta_tol);
    using M = tenuon::core::Math<Real>;
    const Real xc = xi - Real(0.5) * len;
    const Real rmid2 = M::mul_add(xc, xc, eta * eta);
    if (rmid2 > laplace2d_far_radius2<Real>() * len * len) {
        constexpr int nt = laplace2d_far_terms<Real>();
        Real wr = Real(0);
        Real wi = Real(0);
        Real qr = Real(0);
        Real qi = Real(0);
        laplace2d_far_wq(xc, eta, rmid2, len, wr, wi, qr, qi);
        Real br = laplace2d_far_coef_s<Real>(nt - 1);
        Real bi = Real(0);
        TENUON_UNROLL
        for (int j = nt - 2; j >= 0; --j) {
            laplace2d_horner_step(br, bi, qr, qi, laplace2d_far_coef_s<Real>(j));
        }
        const Real sr = M::mul_add(br, qr, -(bi * qi));
        const Real si = M::mul_add(br, qi, bi * qr);
        const Real one_sr = Real(1) + sr;
        const Real i0h = -M::mul_add(wr, si, wi * one_sr);
        const Real j0h = M::mul_add(wr, one_sr, -(wi * si));
        const Real inv_pi = Real(2) * laplace2d_inv_2pi<Real>();
        const Real u = j0h * inv_pi;
        const Real v = i0h * inv_pi;
        gx = u * tx - v * ty;
        gy = u * ty + v * tx;
        return;
    }
    const Real t2 = xi - len;
    const Real r1 = xi * xi + eta * eta;
    const Real r2 = t2 * t2 + eta * eta;
    const Real u = laplace2d_log(r1 / r2) * laplace2d_inv_4pi<Real>();
    const Real v = (laplace2d_atan2(eta, t2) - laplace2d_atan2(eta, xi)) * laplace2d_inv_2pi<Real>();
    gx = u * tx - v * ty;
    gy = u * ty + v * tx;
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE void eval_stream_linear_pair(
    Real px,
    Real py,
    Segment2DGeom<Real> seg,
    Real mirror_y_sign,
    Real clean_eta_tol,
    Real& psi1,
    Real& psi2) noexcept {
    const Real rx = px - seg.sx;
    const Real ry = py - seg.sy;
    const Real xi = rx * seg.tx + ry * seg.ty;
    const Real eta = clean_eta_2d(-rx * seg.ty + ry * seg.tx, seg.length, clean_eta_tol);
    eval_stream_linear_local(xi, eta, seg.length, seg.inv_length, psi1, psi2);
    if (mirror_y_sign != Real(0)) {
        const Real ry_m = py + seg.sy;
        const Real xi_m = rx * seg.tx - ry_m * seg.ty;
        const Real eta_m = rx * seg.ty + ry_m * seg.tx;
        Real mp1 = Real(0);
        Real mp2 = Real(0);
        eval_stream_linear_local(xi_m, eta_m, seg.length, seg.inv_length, mp1, mp2);
        psi1 += mirror_y_sign * mp1;
        psi2 += mirror_y_sign * mp2;
    }
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE Real eval_stream_const_pair(
    Real px,
    Real py,
    Segment2DGeom<Real> seg,
    StreamBranch2D branch,
    bool include_theta,
    Real mirror_y_sign,
    Real clean_eta_tol) noexcept {
    Real val = eval_stream_const_branch(
        px, py, seg.sx, seg.sy, seg.length, seg.tx, seg.ty, seg.theta,
        branch, include_theta, clean_eta_tol);
    if (mirror_y_sign != Real(0)) {
        const Real mval = eval_stream_const_branch(
            px, py, seg.sx, -seg.sy, seg.length, seg.tx, -seg.ty, -seg.theta,
            StreamBranch2D::GlobalNegY, true, clean_eta_tol);
        val += mirror_y_sign * mval;
    }
    return val;
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE void eval_vel_linear_pair(
    Real px,
    Real py,
    Segment2DGeom<Real> seg,
    Real mirror_y_sign,
    Real& g1x,
    Real& g1y,
    Real& g2x,
    Real& g2y,
    Real clean_eta_tol = Real(1.0e-12)) noexcept {
    const Real rx = px - seg.sx;
    const Real ry = py - seg.sy;
    const Real xi = rx * seg.tx + ry * seg.ty;
    const Real eta = clean_eta_2d(-rx * seg.ty + ry * seg.tx, seg.length, clean_eta_tol);
    eval_vel_linear_global(xi, eta, seg.length, seg.inv_length, seg.tx, seg.ty, g1x, g1y, g2x, g2y);
    if (mirror_y_sign != Real(0)) {
        const Real ry_m = py + seg.sy;
        const Real xi_m = rx * seg.tx - ry_m * seg.ty;
        const Real eta_m = clean_eta_2d(rx * seg.ty + ry_m * seg.tx, seg.length, clean_eta_tol);
        Real h1x = Real(0);
        Real h1y = Real(0);
        Real h2x = Real(0);
        Real h2y = Real(0);
        eval_vel_linear_global(
            xi_m, eta_m, seg.length, seg.inv_length, seg.tx, -seg.ty, h1x, h1y, h2x, h2y);
        g1x += mirror_y_sign * h1x;
        g1y += mirror_y_sign * h1y;
        g2x += mirror_y_sign * h2x;
        g2y += mirror_y_sign * h2y;
    }
}

template <typename Real>
TENUON_HD TENUON_FORCEINLINE void eval_vel_const_pair(
    Real px,
    Real py,
    Segment2DGeom<Real> seg,
    Real mirror_y_sign,
    Real clean_eta_tol,
    Real& gx,
    Real& gy) noexcept {
    const Real rx = px - seg.sx;
    const Real ry = py - seg.sy;
    const Real xi = rx * seg.tx + ry * seg.ty;
    const Real eta = -rx * seg.ty + ry * seg.tx;
    eval_vel_const_global(xi, eta, seg.length, seg.tx, seg.ty, clean_eta_tol, gx, gy);
    if (mirror_y_sign != Real(0)) {
        const Real ry_m = py + seg.sy;
        const Real xi_m = rx * seg.tx - ry_m * seg.ty;
        const Real eta_m = rx * seg.ty + ry_m * seg.tx;
        Real hx = Real(0);
        Real hy = Real(0);
        eval_vel_const_global(xi_m, eta_m, seg.length, seg.tx, -seg.ty, clean_eta_tol, hx, hy);
        gx += mirror_y_sign * hx;
        gy += mirror_y_sign * hy;
    }
}

template <typename Real>
inline std::vector<Segment2DGeom<Real>> precompute_segments_2d_cpu(
    const Real* seg_start, const Real* seg_end, tenuon::core::Index n_s) {
    std::vector<Segment2DGeom<Real>> geoms(static_cast<std::size_t>(n_s));
    for (tenuon::core::Index j = 0; j < n_s; ++j) {
        geoms[static_cast<std::size_t>(j)] = make_segment_2d_geom<Real>(
            seg_start[2 * j], seg_start[2 * j + 1], seg_end[2 * j], seg_end[2 * j + 1]);
    }
    return geoms;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// CPU scalar implementations
// ---------------------------------------------------------------------------
template <typename Real>
inline void laplace_2d_segment_stream_linear_cpu(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    Real mirror_y_sign,
    Real clean_eta_tol,
    Real* out_1,
    Real* out_2,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    if (n_t == 0 || n_s == 0) {
        return;
    }
    const auto geoms = detail::precompute_segments_2d_cpu(seg_start, seg_end, n_s);
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(n_t) * static_cast<std::int64_t>(n_s);
    const int nt = (!tenuon::core::get_force_parallel() && total_pairs < 4096) ? 1 : num_threads;
    const auto ns = static_cast<std::size_t>(n_s);
    tenuon::core::parallel_for(
        n_t,
        nt,
        [&](tenuon::core::Index i) {
            const auto ii = static_cast<std::size_t>(i);
            const Real px = targets[2U * ii];
            const Real py = targets[2U * ii + 1U];
            Real* row1 = out_1 + ii * ns;
            Real* row2 = out_2 + ii * ns;
            for (tenuon::core::Index j = 0; j < n_s; ++j) {
                detail::eval_stream_linear_pair(
                    px, py, geoms[static_cast<std::size_t>(j)],
                    mirror_y_sign, clean_eta_tol, row1[j], row2[j]);
            }
        },
        tenuon::core::CpuSchedule::Static);
}

template <typename Real>
inline void laplace_2d_segment_stream_const_cpu(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    StreamBranch2D branch,
    bool include_theta,
    Real mirror_y_sign,
    Real clean_eta_tol,
    Real* out,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    if (n_t == 0 || n_s == 0) {
        return;
    }
    const auto geoms = detail::precompute_segments_2d_cpu(seg_start, seg_end, n_s);
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(n_t) * static_cast<std::int64_t>(n_s);
    const int nt = (!tenuon::core::get_force_parallel() && total_pairs < 4096) ? 1 : num_threads;
    const auto ns = static_cast<std::size_t>(n_s);
    tenuon::core::parallel_for(
        n_t,
        nt,
        [&](tenuon::core::Index i) {
            const auto ii = static_cast<std::size_t>(i);
            const Real px = targets[2U * ii];
            const Real py = targets[2U * ii + 1U];
            Real* row = out + ii * ns;
            for (tenuon::core::Index j = 0; j < n_s; ++j) {
                row[j] = detail::eval_stream_const_pair(
                    px, py, geoms[static_cast<std::size_t>(j)],
                    branch, include_theta, mirror_y_sign, clean_eta_tol);
            }
        },
        tenuon::core::CpuSchedule::Static);
}

template <typename Real>
inline void laplace_2d_segment_velocity_linear_cpu(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    Real mirror_y_sign,
    Real* out_1,
    Real* out_2,
    int num_threads = 0,
    Real clean_eta_tol = Real(1.0e-12)) {
    tenuon::core::validate_num_threads(num_threads);
    if (n_t == 0 || n_s == 0) {
        return;
    }
    const auto geoms = detail::precompute_segments_2d_cpu(seg_start, seg_end, n_s);
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(n_t) * static_cast<std::int64_t>(n_s);
    const int nt = (!tenuon::core::get_force_parallel() && total_pairs < 4096) ? 1 : num_threads;
    const auto ns = static_cast<std::size_t>(n_s);
    tenuon::core::parallel_for(
        n_t,
        nt,
        [&](tenuon::core::Index i) {
            const auto ii = static_cast<std::size_t>(i);
            const Real px = targets[2U * ii];
            const Real py = targets[2U * ii + 1U];
            Real* g1x_row = out_1 + (2U * ii) * ns;
            Real* g1y_row = out_1 + (2U * ii + 1U) * ns;
            Real* g2x_row = out_2 + (2U * ii) * ns;
            Real* g2y_row = out_2 + (2U * ii + 1U) * ns;
            for (tenuon::core::Index j = 0; j < n_s; ++j) {
                detail::eval_vel_linear_pair(
                    px, py, geoms[static_cast<std::size_t>(j)], mirror_y_sign,
                    g1x_row[j], g1y_row[j], g2x_row[j], g2y_row[j], clean_eta_tol);
            }
        },
        tenuon::core::CpuSchedule::Static);
}

template <typename Real>
inline void laplace_2d_segment_velocity_const_cpu(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    Real mirror_y_sign,
    Real clean_eta_tol,
    Real* out,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    if (n_t == 0 || n_s == 0) {
        return;
    }
    const auto geoms = detail::precompute_segments_2d_cpu(seg_start, seg_end, n_s);
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(n_t) * static_cast<std::int64_t>(n_s);
    const int nt = (!tenuon::core::get_force_parallel() && total_pairs < 4096) ? 1 : num_threads;
    const auto ns = static_cast<std::size_t>(n_s);
    tenuon::core::parallel_for(
        n_t,
        nt,
        [&](tenuon::core::Index i) {
            const auto ii = static_cast<std::size_t>(i);
            const Real px = targets[2U * ii];
            const Real py = targets[2U * ii + 1U];
            Real* gx_row = out + (2U * ii) * ns;
            Real* gy_row = out + (2U * ii + 1U) * ns;
            for (tenuon::core::Index j = 0; j < n_s; ++j) {
                detail::eval_vel_const_pair(
                    px, py, geoms[static_cast<std::size_t>(j)], mirror_y_sign,
                    clean_eta_tol, gx_row[j], gy_row[j]);
            }
        },
        tenuon::core::CpuSchedule::Static);
}

template <typename Real>
inline void laplace_2d_segment_velocity_eval_cpu(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    const Real* strength_1,
    const Real* strength_2,
    const Real* const_strength,
    Real mirror_y_linear_sign,
    Real mirror_y_const_sign,
    Real clean_eta_tol,
    Real* out,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    if (n_t == 0) {
        return;
    }
    if (n_s == 0) {
        const std::size_t total_out = static_cast<std::size_t>(n_t) * 2U;
        for (std::size_t i = 0; i < total_out; ++i) {
            out[i] = Real(0);
        }
        return;
    }
    const auto geoms = detail::precompute_segments_2d_cpu(seg_start, seg_end, n_s);
    const bool has_lin = (strength_1 != nullptr && strength_2 != nullptr);
    const bool has_cst = (const_strength != nullptr);
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(n_t) * static_cast<std::int64_t>(n_s);
    const int nt = (!tenuon::core::get_force_parallel() && total_pairs < 4096) ? 1 : num_threads;
    tenuon::core::parallel_for(
        n_t,
        nt,
        [&](tenuon::core::Index i) {
            const Real px = targets[2 * i];
            const Real py = targets[2 * i + 1];
            Real ux = Real(0);
            Real uy = Real(0);
            if (has_lin) {
                for (tenuon::core::Index j = 0; j < n_s; ++j) {
                    Real g1x = Real(0);
                    Real g1y = Real(0);
                    Real g2x = Real(0);
                    Real g2y = Real(0);
                    detail::eval_vel_linear_pair(
                        px, py, geoms[static_cast<std::size_t>(j)], mirror_y_linear_sign,
                        g1x, g1y, g2x, g2y, clean_eta_tol);
                    const Real s1 = strength_1[j];
                    const Real s2 = strength_2[j];
                    ux += s1 * g1x + s2 * g2x;
                    uy += s1 * g1y + s2 * g2y;
                }
            }
            if (has_cst) {
                for (tenuon::core::Index j = 0; j < n_s; ++j) {
                    const Real sc = const_strength[j];
                    if (sc == Real(0)) {
                        continue;
                    }
                    Real gx = Real(0);
                    Real gy = Real(0);
                    detail::eval_vel_const_pair(
                        px, py, geoms[static_cast<std::size_t>(j)], mirror_y_const_sign,
                        clean_eta_tol, gx, gy);
                    ux += sc * gx;
                    uy += sc * gy;
                }
            }
            out[2 * i] = ux;
            out[2 * i + 1] = uy;
        },
        tenuon::core::CpuSchedule::Static);
}

// ---------------------------------------------------------------------------
// CUDA kernels and launchers (0-spill scalar register discipline)
// ---------------------------------------------------------------------------
#if TENUON_GPU_DEVICE_COMPILATION

namespace detail {

template <typename Real>
__global__ void laplace_2d_stream_linear_kernel(
    const Real* __restrict__ targets,
    tenuon::core::Index n_t,
    const Real* __restrict__ seg_start,
    const Real* __restrict__ seg_end,
    tenuon::core::Index n_s,
    Real mirror_y_sign,
    Real clean_eta_tol,
    Real* __restrict__ out_1,
    Real* __restrict__ out_2) {
    const auto j = static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= n_s) {
        return;
    }
    const Segment2DGeom<Real> seg = make_segment_2d_geom<Real>(
        seg_start[2 * j], seg_start[2 * j + 1], seg_end[2 * j], seg_end[2 * j + 1]);
    const auto i_stride =
        static_cast<tenuon::core::Index>(gridDim.y) * static_cast<tenuon::core::Index>(blockDim.y);
    for (tenuon::core::Index i =
             static_cast<tenuon::core::Index>(blockIdx.y) * static_cast<tenuon::core::Index>(blockDim.y) +
             static_cast<tenuon::core::Index>(threadIdx.y);
         i < n_t;
         i += i_stride) {
        Real psi1 = Real(0);
        Real psi2 = Real(0);
        eval_stream_linear_pair(
            targets[2 * i], targets[2 * i + 1], seg, mirror_y_sign, clean_eta_tol, psi1, psi2);
        const std::int64_t idx = static_cast<std::int64_t>(i) * n_s + j;
        out_1[idx] = psi1;
        out_2[idx] = psi2;
    }
}

template <typename Real>
__global__ void laplace_2d_stream_const_kernel(
    const Real* __restrict__ targets,
    tenuon::core::Index n_t,
    const Real* __restrict__ seg_start,
    const Real* __restrict__ seg_end,
    tenuon::core::Index n_s,
    StreamBranch2D branch,
    bool include_theta,
    Real mirror_y_sign,
    Real clean_eta_tol,
    Real* __restrict__ out) {
    const auto j = static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= n_s) {
        return;
    }
    const Segment2DGeom<Real> seg = make_segment_2d_geom<Real>(
        seg_start[2 * j], seg_start[2 * j + 1], seg_end[2 * j], seg_end[2 * j + 1]);
    const auto i_stride =
        static_cast<tenuon::core::Index>(gridDim.y) * static_cast<tenuon::core::Index>(blockDim.y);
    for (tenuon::core::Index i =
             static_cast<tenuon::core::Index>(blockIdx.y) * static_cast<tenuon::core::Index>(blockDim.y) +
             static_cast<tenuon::core::Index>(threadIdx.y);
         i < n_t;
         i += i_stride) {
        out[static_cast<std::int64_t>(i) * n_s + j] = eval_stream_const_pair(
            targets[2 * i], targets[2 * i + 1], seg, branch, include_theta, mirror_y_sign, clean_eta_tol);
    }
}

template <typename Real>
__global__ void laplace_2d_vel_linear_kernel(
    const Real* __restrict__ targets,
    tenuon::core::Index n_t,
    const Real* __restrict__ seg_start,
    const Real* __restrict__ seg_end,
    tenuon::core::Index n_s,
    Real mirror_y_sign,
    Real clean_eta_tol,
    Real* __restrict__ out_1,
    Real* __restrict__ out_2) {
    const auto j = static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= n_s) {
        return;
    }
    const Segment2DGeom<Real> seg = make_segment_2d_geom<Real>(
        seg_start[2 * j], seg_start[2 * j + 1], seg_end[2 * j], seg_end[2 * j + 1]);
    const auto i_stride =
        static_cast<tenuon::core::Index>(gridDim.y) * static_cast<tenuon::core::Index>(blockDim.y);
    for (tenuon::core::Index i =
             static_cast<tenuon::core::Index>(blockIdx.y) * static_cast<tenuon::core::Index>(blockDim.y) +
             static_cast<tenuon::core::Index>(threadIdx.y);
         i < n_t;
         i += i_stride) {
        Real g1x = Real(0);
        Real g1y = Real(0);
        Real g2x = Real(0);
        Real g2y = Real(0);
        eval_vel_linear_pair(
            targets[2 * i], targets[2 * i + 1], seg, mirror_y_sign, g1x, g1y, g2x, g2y, clean_eta_tol);
        const std::int64_t row_x = 2 * static_cast<std::int64_t>(i) * n_s + j;
        const std::int64_t row_y = row_x + n_s;
        out_1[row_x] = g1x;
        out_1[row_y] = g1y;
        out_2[row_x] = g2x;
        out_2[row_y] = g2y;
    }
}

template <typename Real>
__global__ void laplace_2d_vel_const_kernel(
    const Real* __restrict__ targets,
    tenuon::core::Index n_t,
    const Real* __restrict__ seg_start,
    const Real* __restrict__ seg_end,
    tenuon::core::Index n_s,
    Real mirror_y_sign,
    Real clean_eta_tol,
    Real* __restrict__ out) {
    const auto j = static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= n_s) {
        return;
    }
    const Segment2DGeom<Real> seg = make_segment_2d_geom<Real>(
        seg_start[2 * j], seg_start[2 * j + 1], seg_end[2 * j], seg_end[2 * j + 1]);
    const auto i_stride =
        static_cast<tenuon::core::Index>(gridDim.y) * static_cast<tenuon::core::Index>(blockDim.y);
    for (tenuon::core::Index i =
             static_cast<tenuon::core::Index>(blockIdx.y) * static_cast<tenuon::core::Index>(blockDim.y) +
             static_cast<tenuon::core::Index>(threadIdx.y);
         i < n_t;
         i += i_stride) {
        Real gx = Real(0);
        Real gy = Real(0);
        eval_vel_const_pair(
            targets[2 * i], targets[2 * i + 1], seg, mirror_y_sign, clean_eta_tol, gx, gy);
        const std::int64_t row_x = 2 * static_cast<std::int64_t>(i) * n_s + j;
        out[row_x] = gx;
        out[row_x + n_s] = gy;
    }
}

template <typename Real>
__global__ void laplace_2d_vel_eval_kernel(
    const Real* __restrict__ targets,
    tenuon::core::Index n_t,
    const Real* __restrict__ seg_start,
    const Real* __restrict__ seg_end,
    tenuon::core::Index n_s,
    const Real* __restrict__ strength_1,
    const Real* __restrict__ strength_2,
    const Real* __restrict__ const_strength,
    Real mirror_y_linear_sign,
    Real mirror_y_const_sign,
    Real clean_eta_tol,
    Real* __restrict__ out) {
    const auto i = static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_t) {
        return;
    }
    const Real px = targets[2 * i];
    const Real py = targets[2 * i + 1];
    const bool has_lin = (strength_1 != nullptr && strength_2 != nullptr);
    const bool has_cst = (const_strength != nullptr);
    Real ux = Real(0);
    Real uy = Real(0);
    for (tenuon::core::Index j = 0; j < n_s; ++j) {
        const Segment2DGeom<Real> seg = make_segment_2d_geom<Real>(
            seg_start[2 * j], seg_start[2 * j + 1], seg_end[2 * j], seg_end[2 * j + 1]);
        if (has_lin) {
            Real g1x = Real(0);
            Real g1y = Real(0);
            Real g2x = Real(0);
            Real g2y = Real(0);
            eval_vel_linear_pair(px, py, seg, mirror_y_linear_sign, g1x, g1y, g2x, g2y, clean_eta_tol);
            const Real s1 = strength_1[j];
            const Real s2 = strength_2[j];
            ux += s1 * g1x + s2 * g2x;
            uy += s1 * g1y + s2 * g2y;
        }
        if (has_cst) {
            const Real sc = const_strength[j];
            if (sc != Real(0)) {
                Real gx = Real(0);
                Real gy = Real(0);
                eval_vel_const_pair(px, py, seg, mirror_y_const_sign, clean_eta_tol, gx, gy);
                ux += sc * gx;
                uy += sc * gy;
            }
        }
    }
    out[2 * i] = ux;
    out[2 * i + 1] = uy;
}

}  // namespace detail

#if TENUON_ROCM_ENABLED
}  // namespace tenuon::ops

#include "tenuon/ops/laplace_2d_rocm.cuh"

namespace tenuon::ops {
#endif

template <typename Real>
inline void laplace_2d_segment_stream_linear_cuda(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    Real mirror_y_sign,
    Real clean_eta_tol,
    Real* out_1,
    Real* out_2,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "laplace_2d_segment_stream_linear_cuda");
    if (n_t == 0 || n_s == 0) {
        return;
    }
#if TENUON_ROCM_ENABLED
    detail::launch_segment_matrix<detail::SegmentStreamLinearOp<Real>>(
        targets, n_t, {seg_start, seg_end, n_s},
        {mirror_y_sign, Real(0), clean_eta_tol, StreamBranch2D::NegNormal, false}, out_1, out_2, stream);
#else
    const dim3 block(16, 16);
    const std::int64_t grid_y_want = (static_cast<std::int64_t>(n_t) + block.y - 1) / block.y;
    const dim3 grid(
        static_cast<unsigned int>((n_s + block.x - 1) / block.x),
        static_cast<unsigned int>((grid_y_want < 65535) ? grid_y_want : 65535));
    detail::laplace_2d_stream_linear_kernel<Real>
        <<<grid, block, 0, stream.native_handle()>>>(
            targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, clean_eta_tol, out_1, out_2);
    TENUON_GPU_CHECK(cudaGetLastError());
#endif
}

template <typename Real>
inline void laplace_2d_segment_stream_const_cuda(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    StreamBranch2D branch,
    bool include_theta,
    Real mirror_y_sign,
    Real clean_eta_tol,
    Real* out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "laplace_2d_segment_stream_const_cuda");
    if (n_t == 0 || n_s == 0) {
        return;
    }
#if TENUON_ROCM_ENABLED
    detail::launch_segment_matrix<detail::SegmentStreamConstOp<Real>>(
        targets, n_t, {seg_start, seg_end, n_s},
        {mirror_y_sign, Real(0), clean_eta_tol, branch, include_theta}, out, nullptr, stream);
#else
    const dim3 block(16, 16);
    const std::int64_t grid_y_want = (static_cast<std::int64_t>(n_t) + block.y - 1) / block.y;
    const dim3 grid(
        static_cast<unsigned int>((n_s + block.x - 1) / block.x),
        static_cast<unsigned int>((grid_y_want < 65535) ? grid_y_want : 65535));
    detail::laplace_2d_stream_const_kernel<Real>
        <<<grid, block, 0, stream.native_handle()>>>(
            targets, n_t, seg_start, seg_end, n_s, branch, include_theta,
            mirror_y_sign, clean_eta_tol, out);
    TENUON_GPU_CHECK(cudaGetLastError());
#endif
}

template <typename Real>
inline void laplace_2d_segment_velocity_linear_cuda(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    Real mirror_y_sign,
    Real* out_1,
    Real* out_2,
    const tenuon::core::Stream& stream,
    Real clean_eta_tol = Real(1.0e-12)) {
    tenuon::core::require_gpu_stream(stream, "laplace_2d_segment_velocity_linear_cuda");
    if (n_t == 0 || n_s == 0) {
        return;
    }
#if TENUON_ROCM_ENABLED
    detail::launch_segment_matrix<detail::SegmentVelocityLinearOp<Real>>(
        targets, n_t, {seg_start, seg_end, n_s},
        {mirror_y_sign, Real(0), clean_eta_tol, StreamBranch2D::NegNormal, false}, out_1, out_2, stream);
#else
    const dim3 block(16, 16);
    const std::int64_t grid_y_want = (static_cast<std::int64_t>(n_t) + block.y - 1) / block.y;
    const dim3 grid(
        static_cast<unsigned int>((n_s + block.x - 1) / block.x),
        static_cast<unsigned int>((grid_y_want < 65535) ? grid_y_want : 65535));
    detail::laplace_2d_vel_linear_kernel<Real>
        <<<grid, block, 0, stream.native_handle()>>>(
            targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, clean_eta_tol, out_1, out_2);
    TENUON_GPU_CHECK(cudaGetLastError());
#endif
}

template <typename Real>
inline void laplace_2d_segment_velocity_const_cuda(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    Real mirror_y_sign,
    Real clean_eta_tol,
    Real* out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "laplace_2d_segment_velocity_const_cuda");
    if (n_t == 0 || n_s == 0) {
        return;
    }
#if TENUON_ROCM_ENABLED
    detail::launch_segment_matrix<detail::SegmentVelocityConstOp<Real>>(
        targets, n_t, {seg_start, seg_end, n_s},
        {mirror_y_sign, Real(0), clean_eta_tol, StreamBranch2D::NegNormal, false}, out, nullptr, stream);
#else
    const dim3 block(16, 16);
    const std::int64_t grid_y_want = (static_cast<std::int64_t>(n_t) + block.y - 1) / block.y;
    const dim3 grid(
        static_cast<unsigned int>((n_s + block.x - 1) / block.x),
        static_cast<unsigned int>((grid_y_want < 65535) ? grid_y_want : 65535));
    detail::laplace_2d_vel_const_kernel<Real>
        <<<grid, block, 0, stream.native_handle()>>>(
            targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, clean_eta_tol, out);
    TENUON_GPU_CHECK(cudaGetLastError());
#endif
}

template <typename Real>
inline void laplace_2d_segment_velocity_eval_cuda(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    const Real* strength_1,
    const Real* strength_2,
    const Real* const_strength,
    Real mirror_y_linear_sign,
    Real mirror_y_const_sign,
    Real clean_eta_tol,
    Real* out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "laplace_2d_segment_velocity_eval_cuda");
    if (n_t == 0) {
        return;
    }
#if TENUON_ROCM_ENABLED
    detail::launch_segment_velocity_sum<Real>(
        targets, n_t, {seg_start, seg_end, n_s}, {strength_1, strength_2, const_strength},
        {mirror_y_linear_sign, mirror_y_const_sign, clean_eta_tol, StreamBranch2D::NegNormal, false}, out,
        stream);
#else
    constexpr int kBlock = 128;
    const unsigned int grid = static_cast<unsigned int>((n_t + kBlock - 1) / kBlock);
    detail::laplace_2d_vel_eval_kernel<Real>
        <<<grid, kBlock, 0, stream.native_handle()>>>(
            targets, n_t, seg_start, seg_end, n_s,
            strength_1, strength_2, const_strength,
            mirror_y_linear_sign, mirror_y_const_sign, clean_eta_tol, out);
    TENUON_GPU_CHECK(cudaGetLastError());
#endif
}

#endif

}  // namespace tenuon::ops
