// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Compact reverse-mode forms of the FiniteScully line integrals for GPU kernels.
//
// The forms give the same values and gradients as eval_seg_scully_vjp and
// eval_ray_scully_vjp in biot_savart_vjp.cuh. They need about a quarter of the
// floating-point instructions, because the legs of a path share the data of their nodes
// and because each leg needs only two divisions.
//
// Segment between the nodes a and b. With r_a = x_p - x_a, r_b = x_p - x_b, r_0 = x_b - x_a,
// n = |r|, t = r_a . r_b, c = r_0 x r_s (where r_s is the shorter of r_a and r_b),
// L^2 = |r_0|^2, J = 1 / n_a + 1 / n_b and e = n_a n_b + |t|, the velocity is k c / (4 pi) with
//   - t >= 0:  k = J X / (e Z),
//   - t < 0:   k = J e / Z.
// For a target between the end planes, X = |c|^2 and Z = |c|^2 + r_c^2 L^2. For a target
// before x_a or after x_b, X = D^2 and Z = D^2 + r_c^2, where D is the distance to that node.
//
// Ray from the node a along the unit vector d. With c = d x r, s = d . r and e = n + |s|:
//   - s < 0:   k = X / (n e Z),  X = n^2,  Z = n^2 + r_c^2,
//   - s >= 0:  k = e / (n Z),    Z = |c|^2 + r_c^2.
//
// Reverse mode. For the adjoint vector u, the scalar is phi = k u . c. The derivatives of
// 1 / n_a, e, X and Z with respect to r_a and r_b are multiples of r_a, r_b and of cross
// products with c, so the gradient of a leg is
//   g_a = -(r_a / n_a) (psi / n_a^2 +- chi n_b) - chi r_b + r_b x (k u + f c),
//   g_b = -(r_b / n_b) (psi / n_b^2 +- chi n_a) - chi r_a + (k u + f c) x r_a,
// with psi = phi / J, chi = phi / e, and f from the derivative of X / Z (+ for t >= 0).
// The node sums its scalar factors over its legs before the product with r_a.
//
// References:
//   - M. P. Scully, ASRL TR 178-1, MIT, 1975 (finite-filament core regularization).
//   - A. Griewank and A. Walther, "Evaluating Derivatives: Principles and Techniques of
//     Algorithmic Differentiation", 2nd ed., SIAM, 2008 (reverse mode).

#include <cmath>
#include <cstdint>
#include <cstring>

#include "tenuon/core/config.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/ops/gpu_math.hpp"

namespace tenuon::ops::detail {

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real vjp_forms_floor() noexcept {
    if constexpr (sizeof(Real) == 4) {
        return static_cast<Real>(1.0e-30);
    } else {
        return static_cast<Real>(1.0e-300);
    }
}

/// True when v is inside the normal range (2^-900, 2^900) required by reciprocal_f64.
/// Always true for float32 because float32 uses standard division.
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool vjp_rcp_in_range(Real v) noexcept {
    if constexpr (sizeof(Real) == sizeof(double)) {
        const std::uint32_t h = static_cast<std::uint32_t>(high_word_f64(static_cast<double>(v)));
        return (h - ((1023U - 899U) << 20)) < (1799U << 20);
    } else {
        return true;
    }
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real vjp_reciprocal(Real v) noexcept {
    if constexpr (sizeof(Real) == sizeof(double)) {
        return reciprocal_f64(v);
    } else {
        return Real(1) / v;
    }
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real vjp_reciprocal_root(Real v) noexcept {
    if constexpr (sizeof(Real) == sizeof(double)) {
        return rsqrt_pos_f64(v);
    } else {
        return tenuon::core::Math<Real>::rsqrt(v);
    }
}

/// 1 for a positive number whose products and quotients in the compact forms are normal
/// numbers: 2^-200 <= v < 2^200 in float64 and 2^-30 <= v < 2^30 in float32. 0 for all other
/// numbers, zero, infinity and NaN. An integer result lets a kernel combine many checks
/// without a branch.
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE unsigned int vjp_in_range(Real v) noexcept {
    if constexpr (sizeof(Real) == sizeof(double)) {
        const std::uint32_t h = static_cast<std::uint32_t>(high_word_f64(static_cast<double>(v)));
        return (h - ((1023U - 200U) << 20) < (400U << 20)) ? 1U : 0U;
    } else if constexpr (sizeof(Real) == sizeof(float)) {
        std::uint32_t h = 0;
#if defined(__HIP_DEVICE_COMPILE__)
        h = __builtin_bit_cast(std::uint32_t, v);
#else
        std::memcpy(&h, &v, sizeof(h));
#endif
        return (h - ((127U - 30U) << 23) < (60U << 23)) ? 1U : 0U;
    } else {
        return (v > Real(0)) ? 1U : 0U;
    }
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real fused_dot(
    const tenuon::core::Vec3<Real>& a, const tenuon::core::Vec3<Real>& b) noexcept {
    using M = tenuon::core::Math<Real>;
    return M::mul_add(a.x, b.x, M::mul_add(a.y, b.y, a.z * b.z));
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> fused_cross(
    const tenuon::core::Vec3<Real>& a, const tenuon::core::Vec3<Real>& b) noexcept {
    using M = tenuon::core::Math<Real>;
    return {M::mul_add(a.y, b.z, -(a.z * b.y)), M::mul_add(a.z, b.x, -(a.x * b.z)),
            M::mul_add(a.x, b.y, -(a.y * b.x))};
}

/// a s + b
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> fused_axpy(
    const tenuon::core::Vec3<Real>& a, Real s, const tenuon::core::Vec3<Real>& b) noexcept {
    using M = tenuon::core::Math<Real>;
    return {M::mul_add(a.x, s, b.x), M::mul_add(a.y, s, b.y), M::mul_add(a.z, s, b.z)};
}

/// a x b + w
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> fused_cross_add(
    const tenuon::core::Vec3<Real>& a, const tenuon::core::Vec3<Real>& b,
    const tenuon::core::Vec3<Real>& w) noexcept {
    using M = tenuon::core::Math<Real>;
    return {M::mul_add(a.y, b.z, M::mul_add(-a.z, b.y, w.x)),
            M::mul_add(a.z, b.x, M::mul_add(-a.x, b.z, w.y)),
            M::mul_add(a.x, b.y, M::mul_add(-a.y, b.x, w.z))};
}

/// Displacement r from a path node to the target, with d = |r|^2, n = |r| and i = 1 / |r|.
template <typename Real>
struct PathNode {
    tenuon::core::Vec3<Real> r;
    Real d, n, i;
};

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE PathNode<Real> make_path_node(
    const tenuon::core::Vec3<Real>& r, Real d) noexcept {
    const Real i = vjp_reciprocal_root(d);
    return {r, d, d * i, i};
}

/// Gradient with respect to the displacement of a node: g + r (e - i (i^2 s + t)).
template <typename Real>
struct NodeAdjoint {
    tenuon::core::Vec3<Real> g;
    Real s, t, e;

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE NodeAdjoint zero() noexcept {
        return {tenuon::core::Vec3<Real>::zero(), Real(0), Real(0), Real(0)};
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> value(
        const PathNode<Real>& a) const noexcept {
        using M = tenuon::core::Math<Real>;
        return fused_axpy(a.r, M::mul_add(-a.i, M::mul_add(a.i * a.i, s, t), e), g);
    }
};

/// Sums of a pair: velocity times 4 pi, and the derivative with respect to r_c^2.
template <typename Real>
struct PairSums {
    tenuon::core::Vec3<Real> v;
    Real core;

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE PairSums zero() noexcept {
        return {tenuon::core::Vec3<Real>::zero(), Real(0)};
    }
};

/// Squared core radius r_c^2 and 2 r_c^2.
template <typename Real>
struct CoreRadius {
    Real c, twice;
};

/// Add the value and the gradients of the segment from node a to node b. u includes the
/// factor 1 / (4 pi). The cross product uses r_0 = x_b - x_a and the shorter of r_a and r_b
/// to avoid cancellation on short far segments. The gradient with respect to r_0 from the cross
/// product is returned in gr0 (the caller subtracts it from a and adds it to b). The gradient
/// with respect to L^2 is not a part of ga and gb: the function adds twice this derivative to
/// g_length, and the caller multiplies the sum by x_b - x_a. A segment that is not active, or
/// that has Z = 0, adds nothing.
template <typename Real>
TENUON_HD TENUON_FORCEINLINE void add_segment_vjp(
    const PathNode<Real>& a, const PathNode<Real>& b, const tenuon::core::Vec3<Real>& r0,
    Real length_sq, const CoreRadius<Real>& rc, bool active, const tenuon::core::Vec3<Real>& u,
    NodeAdjoint<Real>& ga, NodeAdjoint<Real>& gb, PairSums<Real>& sums,
    Real& g_length, tenuon::core::Vec3<Real>& gr0) noexcept {
    using M = tenuon::core::Math<Real>;
    const bool use_a = a.d <= b.d;
    const auto r_s = use_a ? a.r : b.r;
    const auto c = fused_cross(r0, r_s);
    const Real t = fused_dot(a.r, b.r);
    const Real cc = fused_dot(c, c);
    const bool before = a.d < t;
    const bool after = !before & (b.d < t);
    const bool outside = before | after;
    const bool acute = !(t < Real(0));
    const Real e = M::mul_add(a.n, b.n, M::abs(t));
    const Real scale = outside ? Real(1) : length_sq;
    const Real x = outside ? (before ? a.d : b.d) : cc;
    const Real z = M::mul_add(rc.c, scale, x);
    const Real ie = vjp_reciprocal(e);
    Real iz = Real(0);
    if (active & (z > vjp_forms_floor<Real>())) {
        if constexpr (sizeof(Real) == sizeof(double)) {
            iz = vjp_rcp_in_range(z) ? vjp_reciprocal(z) : (Real(1) / z);
        } else {
            iz = vjp_reciprocal(z);
        }
    }

    const Real gk = fused_dot(u, c);
    const Real j = a.i + b.i;
    const Real q = (acute ? ie : e) * iz;
    const Real qx = acute ? q * x : q;
    const Real gj = gk * j;
    const Real k = j * qx;
    const Real phi = gj * qx;
    const Real psi = gk * qx;
    const Real chi = phi * ie;
    // w = phi / (x z) or phi / z. The factor f is twice the derivative of phi with respect
    // to |c|^2 or D^2 through X and Z.
    const Real w = gj * q * iz;
    const Real theta = acute ? w * x : w;
    const Real f = w * (acute ? rc.twice * scale : Real(-2));

    const Real chi_t = acute ? chi : -chi;
    ga.s += psi;
    gb.s += psi;
    ga.t = M::mul_add(chi_t, b.n, ga.t);
    gb.t = M::mul_add(chi_t, a.n, gb.t);
    ga.e += before ? f : Real(0);
    gb.e += after ? f : Real(0);
    const Real fc = outside ? Real(0) : f;
    const auto gc = fused_axpy(u, k, c * fc);
    gr0 = fused_cross(r_s, gc);
    ga.g = fused_axpy(b.r, -chi, ga.g);
    gb.g = fused_axpy(a.r, -chi, gb.g);
    if (use_a) {
        ga.g = fused_cross_add(gc, r0, ga.g);
    } else {
        gb.g = fused_cross_add(gc, r0, gb.g);
    }
    sums.v = fused_axpy(c, k, sums.v);
    sums.core = M::mul_add(-theta, scale, sums.core);
    g_length = M::mul_add(outside ? Real(0) : -theta, rc.twice, g_length);
}

/// Add the value and the gradients of the ray from node a along the unit vector dir. With
/// NEGATIVE = true the function subtracts the ray. A ray that is not active adds nothing.
template <bool NEGATIVE, typename Real>
TENUON_HD TENUON_FORCEINLINE void add_ray_vjp(
    const PathNode<Real>& a, const tenuon::core::Vec3<Real>& dir, const CoreRadius<Real>& rc,
    bool active, const tenuon::core::Vec3<Real>& u, NodeAdjoint<Real>& ga,
    tenuon::core::Vec3<Real>& g_dir, PairSums<Real>& sums,
    unsigned int* fallback = nullptr, unsigned int fallback_bit = 0U) noexcept {
    using M = tenuon::core::Math<Real>;
    const auto c = NEGATIVE ? fused_cross(a.r, dir) : fused_cross(dir, a.r);
    const Real s = fused_dot(dir, a.r);
    const Real cc = fused_dot(c, c);
    const bool behind = s < Real(0);
    const Real e = a.n + M::abs(s);
    const Real z = (behind ? a.d : cc) + rc.c;
    const Real ie = vjp_reciprocal(e);
    const bool z_pos = z > vjp_forms_floor<Real>();
    Real iz = Real(0);
    if (fallback != nullptr) {
        const bool oob = active & z_pos & !vjp_rcp_in_range(z);
        *fallback |= oob ? fallback_bit : 0U;
        iz = ((active & z_pos) & !oob) ? vjp_reciprocal(z) : Real(0);
    } else if (active & z_pos) {
        if constexpr (sizeof(Real) == sizeof(double)) {
            iz = vjp_rcp_in_range(z) ? vjp_reciprocal(z) : (Real(1) / z);
        } else {
            iz = vjp_reciprocal(z);
        }
    }

    const Real gk = fused_dot(u, c);
    const Real q = (behind ? ie : e) * iz;
    const Real qx = behind ? q * a.d : q;
    const Real gj = gk * a.i;
    const Real k = a.i * qx;
    const Real phi = gj * qx;
    const Real psi = gk * qx;
    const Real chi = phi * ie;
    const Real w = gj * q * iz;
    const Real theta = behind ? w * a.d : w;
    const Real f = w * (behind ? rc.twice : Real(-2));

    ga.s += psi;
    ga.t += behind ? chi : -chi;
    ga.e += behind ? f : Real(0);
    const Real fc = behind ? Real(0) : f;
    const auto gc = fused_axpy(u, k, c * fc);
    const auto g = fused_axpy(dir, chi, ga.g);
    const auto h = fused_axpy(a.r, chi, g_dir);
    ga.g = NEGATIVE ? fused_cross_add(dir, gc, g) : fused_cross_add(gc, dir, g);
    g_dir = NEGATIVE ? fused_cross_add(gc, a.r, h) : fused_cross_add(a.r, gc, h);
    sums.v = fused_axpy(c, k, sums.v);
    sums.core -= theta;
}

}  // namespace tenuon::ops::detail
