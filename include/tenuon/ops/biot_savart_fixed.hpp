// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// FiniteScully line-integral forms in block fixed-point arithmetic (fixed_point.hpp).
//
// The forms give the same quantity as eval_biot_savart_segment_from_r and
// eval_biot_savart_ray_from_r in biot_savart.cuh. With r_1 = x_p - x_a, r_2 = x_p - x_b,
// r_0 = x_b - x_a, n_i = |r_i|, p = n_1 n_2, e = p + |r_1 . r_2| and c = r_0 x r, where r is
// the shorter one of r_1 and r_2, the velocity of a segment is c k with
//   - target before x_a or after x_b, with D the distance to that end point:
//       k = (n_1 + n_2) D^2 / (p e (D^2 + r_c^2)),
//   - target between the end planes and r_1 . r_2 >= 0:
//       k = (n_1 + n_2) |c|^2 / (p e (|c|^2 + r_c^2 |r_0|^2)),
//   - target between the end planes and r_1 . r_2 < 0:
//       k = (n_1 + n_2) e / (p (|c|^2 + r_c^2 |r_0|^2)).
// The second form uses |c|^2 = (p - r_1 . r_2) (p + r_1 . r_2). For a ray with the unit
// direction d, c = d x r, a = d . r and e = n + |a|:
//   - a < 0:  k = n^2 / (n e (n^2 + r_c^2)),
//   - a >= 0: k = e / (n (|c|^2 + r_c^2)).
// Every sum has terms of one sign, so no form loses digits by cancellation.
//
// References:
//   - M. P. Scully, ASRL TR 178-1, MIT, 1975 (finite-filament core regularization).
//   - G. H. Vatistas, V. Kozel and W. C. Mih, "A simpler model for concentrated vortices",
//     Experiments in Fluids 11, 1991 (n = 1 member of the family).

#include "tenuon/core/config.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/ops/fixed_point.hpp"

// 1 in the device compilation of the GPUs that gain from integer arithmetic.
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
    #define TENUON_FIXED_POINT_F64 1
#else
    #define TENUON_FIXED_POINT_F64 0
#endif

#if !defined(__CUDACC__)

namespace tenuon::ops::fixed {

using Vec3d = tenuon::core::Vec3<double>;

/// Largest exponent field of three numbers.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I32 largest_field(const Vec3d& a) noexcept {
    return max_i(max_i(exponent_field(a.x), exponent_field(a.y)), exponent_field(a.z));
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Triple to_units(const Vec3d& x, I32 top) noexcept {
    return {to_units(x.x, exponent_field(x.x), top), to_units(x.y, exponent_field(x.y), top),
            to_units(x.z, exponent_field(x.z), top)};
}

/// Displacement r from a filament node to the target.
/// |r|^2 = d 2^(64 + 2 e) and |r| = n 2^e, where e is the exponent of r.
struct Node {
    Vector r;
    I64 d;
    U64 n;
};

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Node make_node(const Vector& r) noexcept {
    const I64 d = norm_sq(r.d);
    return {r, d, root(d)};
}

/// Shift limit for the cross product of the fixed-point digits. When a cross product is
/// smaller than 2^-10 of the product of the norms, the caller gives it in float64: the
/// float64 products keep small components of both vectors.
inline constexpr U32 kCrossShiftLimit = 10;

/// Unit direction of a cross product and the exponent of its components.
struct Cross {
    Digits d;
    I32 e;
};

/// c = a x b. The function object f64 returns the same product from float64 operands.
template <typename Fallback>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Cross make_cross(
    const Vector& a, const Digits& b, I32 eb, const Fallback& f64) noexcept {
    const Triple t = cross(a.d, b);
    const U32 s = normal_shift(t);
    if (s > kCrossShiftLimit) [[unlikely]] {
        const Vector v = f64();
        return {v.d, v.e};
    }
    return {digits(shift_left(t, static_cast<I32>(s))), 64 + a.e + eb - static_cast<I32>(s)};
}

/// a x b with one rounding error in each product difference.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vector cross_f64(const Vec3d& a, const Vec3d& b) noexcept {
    return make_vector(::fma(a.y, b.z, -(a.z * b.y)), ::fma(a.z, b.x, -(a.x * b.z)),
                       ::fma(a.x, b.y, -(a.y * b.x)));
}

/// Sum z 2^ez + s of two positive numbers. The result is value 2^(ez + up).
struct Regularized {
    U64 value;
    I32 up;
};

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Regularized regularize(U64 z, I32 ez, U64 m, I32 em) noexcept {
    const I32 up = em - ez;
    return {shift_right(z, max_i(up, 0)) + shift_right(m, max_i(-up, 0)), max_i(up, 0)};
}

/// Square of the core radius times |r_0|^2.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Scalar scale_core(const Scalar& rc2, const Vector& r0) noexcept {
    const U64 n = static_cast<U64>(norm_sq(r0.d));
    return {mul_high(n << 2, rc2.m << 3), rc2.m == 0U ? rc2.e : 123 + 2 * r0.e + rc2.e};
}

/// Add the velocity of the segment between two nodes. rc2_r0 = r_c^2 |r_0|^2. The function
/// object f64(first) returns r_0 x r in float64, with r = r_1 when first is true.
template <typename Fallback>
TENUON_HD TENUON_FORCEINLINE void add_segment(
    Sum& sum, const Node& a, const Node& b, const Vector& r0, const Scalar& rc2, const Scalar& rc2_r0,
    const Fallback& f64) noexcept {
    const I32 ea = a.r.e;
    const I32 eb = b.r.e;
    const I32 top = max_i(ea, eb);
    const I32 ta = top - ea;
    const I32 tb = top - eb;
    // n_1 + n_2 in units of 2^top; p, r_1 . r_2 and e in units of 2^(64 + ea + eb).
    const U64 n_sum = shift_right(a.n, ta) + shift_right(b.n, tb);
    const I64 dt = dot(a.r.d, b.r.d);
    const U64 p = mul_high(a.n, b.n);
    const U64 e = p + static_cast<U64>(dt < 0 ? -dt : dt);
    const bool before = shift_right(a.d, ta) < shift_right(dt, tb);
    const bool after = shift_right(b.d, tb) < shift_right(dt, ta);
    const bool outside = before | after;
    const bool obtuse = !outside & (dt < 0);

    const bool first = ea <= eb;
    const Digits r = {first ? a.r.d.xh : b.r.d.xh, first ? a.r.d.yh : b.r.d.yh, first ? a.r.d.zh : b.r.d.zh,
                      first ? a.r.d.xl : b.r.d.xl, first ? a.r.d.yl : b.r.d.yl, first ? a.r.d.zl : b.r.d.zl};
    const Cross c = make_cross(r0, r, min_i(ea, eb), [&] { return f64(first); });
    const I64 cc = norm_sq(c.d);

    const U64 z = static_cast<U64>(outside ? (before ? a.d : b.d) : cc);
    const I32 ez = 64 + 2 * (outside ? (before ? ea : eb) : c.e);
    const Regularized reg = regularize(z, ez, outside ? rc2.m : rc2_r0.m, outside ? rc2.e : rc2_r0.e);

    // k = u / v 2^(...) with u = n_sum z and v = p e reg, or u = n_sum e and v = p reg.
    const U64 u = mul_high(n_sum, obtuse ? (e << 2) : (z << 3));
    const U64 pe = mul_high(p << 3, e << 2);
    const U64 w = obtuse ? p : pe;
    const I32 s = leading_zeros(high(w)) - 1;
    const Quotient q = quotient(u, mul_high(w << (s & 63), reg.value << 2));
    const I32 ep = 33 + c.e - q.j + top + s - reg.up + (obtuse ? -ez : -60 - 2 * (64 + ea + eb));
    const bool skip = min_i(min_i(ea, eb), min_i(r0.e, c.e)) <= kZeroExponent;
    sum.add(c.d, q.k, ep, skip);
}

/// Add the velocity of a ray from a node. The function object f64() returns d x r, or
/// r x d for Negative = true, in float64.
template <bool Negative, typename Fallback>
TENUON_HD TENUON_FORCEINLINE void add_ray(
    Sum& sum, const Node& a, const Vector& dir, const Scalar& rc2, const Fallback& f64) noexcept {
    const I32 ea = a.r.e;
    const Cross c = Negative ? make_cross(a.r, dir.d, dir.e, f64) : make_cross(dir, a.r.d, ea, f64);
    const I64 cc = norm_sq(c.d);
    const I64 dr = dot(dir.d, a.r.d);
    const bool behind = dr < 0;
    // e = n + |a| in units of 2^(ea + up): the unit of d . r is 2^(64 + dir.e + ea), and
    // dir.e is -61 for a direction whose largest component is in [1/2, 1).
    const I32 up = 61 + dir.e;
    const U64 e = shift_right(a.n, max_i(up, 0)) +
                  shift_right(static_cast<U64>(behind ? -dr : dr) << 3, max_i(-up, 0));

    const U64 z = static_cast<U64>(behind ? a.d : cc);
    const I32 ez = 64 + 2 * (behind ? ea : c.e);
    const Regularized reg = regularize(z, ez, rc2.m, rc2.e);
    // k = z / (n e reg), or k = e / (n reg).
    const U64 w = behind ? mul_high(a.n, e) : a.n;
    const I32 s = leading_zeros(high(w)) - 1;
    const Quotient q = quotient(behind ? z : (e >> 2), mul_high(w << (s & 63), reg.value << 2));
    const I32 ep = c.e - q.j + s - reg.up + (behind ? -93 - 2 * ea - max_i(up, 0) : -27 + max_i(up, 0) - ez);
    const bool skip = min_i(ea, min_i(dir.e, c.e)) <= kZeroExponent;
    sum.add(c.d, q.k, ep, skip);
}

/// Velocity of a connected path of segments and rays at one target. The caller gives the
/// displacements in float64. A path has at most 64 legs between two calls of settle().
class Path {
public:
    TENUON_HD TENUON_FORCEINLINE Path(const Vec3d& r, double rc2) noexcept
        : sum_(Sum::zero()), node_(make_node(make_vector(r.x, r.y, r.z))), r_(r), rc2_(make_scalar(rc2)),
          top_(max_i(node_.r.e, rc2_.e + 1081 - 1083)) {}

    /// Add the segment from the current node to the node with the displacement r.
    /// r0 is the vector from the current node to the next node.
    TENUON_HD TENUON_FORCEINLINE void segment(const Vec3d& r, const Vec3d& r0) noexcept {
        const Node next = make_node(make_vector(r.x, r.y, r.z));
        const Vector v0 = make_vector(r0.x, r0.y, r0.z);
        add_segment(sum_, node_, next, v0, rc2_, scale_core(rc2_, v0),
                    [&](bool first) { return cross_f64(r0, first ? r_ : r); });
        top_ = max_i(top_, max_i(next.r.e, v0.e));
        node_ = next;
        r_ = r;
    }

    /// Add or subtract the ray from the current node along the unit direction d.
    template <bool Negative>
    TENUON_HD TENUON_FORCEINLINE void ray(const Vec3d& d) noexcept {
        const Vector dir = make_vector(d.x, d.y, d.z);
        add_ray<Negative>(sum_, node_, dir, rc2_, [&] { return Negative ? cross_f64(r_, d) : cross_f64(d, r_); });
        top_ = max_i(top_, dir.e);
    }

    /// Move to a node without a segment.
    TENUON_HD TENUON_FORCEINLINE void move(const Vec3d& r) noexcept {
        node_ = make_node(make_vector(r.x, r.y, r.z));
        r_ = r;
        top_ = max_i(top_, node_.r.e);
    }

    TENUON_HD TENUON_FORCEINLINE void settle() noexcept { sum_.settle(); }

    /// Sum times the factor s. An infinite or NaN operand gives NaN.
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vec3d result(double s) const noexcept {
        const Factor f = make_factor(s);
        if (max_i(top_, f.e + 2) >= kNotFiniteExponent) [[unlikely]] {
            const double nan = double_from_bits(0x7ff8000000000000ULL);
            return {nan, nan, nan};
        }
        return {to_double(sum_.x, sum_.e, f), to_double(sum_.y, sum_.e, f), to_double(sum_.z, sum_.e, f)};
    }

private:
    Sum sum_;
    Node node_;
    Vec3d r_;
    Scalar rc2_;
    I32 top_;
};

}  // namespace tenuon::ops::fixed

#endif  // !defined(__CUDACC__)
