// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Pair forms of FiniteScully line integrals in float32 arithmetic, for long sums and matrices.
//
// A record holds everything that depends on the source only. A pair then has no branch. It has
// one reciprocal, one or two reciprocal square roots and about 50 other float32 operations.
//
// Segment with the nodes x_a and x_b, r_0 = x_b - x_a, r_a = x_p - x_a and r_b = x_p - x_b. Let r
// be the shorter one of r_a and r_b, d = |r|^2, and let o be the part of r . r_0 that is outside
// of the segment: o = -r . r_0 for r = r_a, and o = r . r_0 for r = r_b. Then
//   g = r_a . r_b = d + o,    e = |r_a| |r_b| + |g|,    y = 1 / |r_a| + 1 / |r_b|,
//   z = |r_0 x r|^2 + max(o, 0)^2 = D^2 |r_0|^2,        c = z + r_c^2 |r_0|^2,
// where D is the distance from the target to the segment. The velocity is k r_0 x r with
//   g >= 0:  k = y z / (e c),    g < 0:  k = y e / c.
// The code uses s = r_0 2^-m with a largest component between 1/2 and 1. The scale is a power of
// two, so it causes no error. The denominator is then near |r|^4 and has a large range.
//
// Ray from a node along the unit direction d. With r = x_p - x_a, n = |r|, a = d . r and
// b = n + |a|, the velocity is k d x r with
//   a >= 0:  k = b / (n (|d x r|^2 + r_c^2)),    a < 0:  k = n / (b (n^2 + r_c^2)).
// Rays from the same node along several directions share the parts without d. With y = 1 / n and
// u = 1 + |a| y, their form is
//   a >= 0:  k = u / (|d x r|^2 + r_c^2),    a < 0:  k = 1 / (u (n^2 + r_c^2)).
// Every sum has terms of one sign, except o + d for a target next to the middle of the segment,
// where e is large. No form loses digits by cancellation.
//
// With the type Cutoff, r_c is a cutoff distance and not a core radius (Regularization::Cutoff).
// The formulas then have r_c = 0. A target gets no velocity from a source when the distance to
// the source is not larger than r_c. This distance is D for g < 0, |r| for g >= 0, |d x r| for
// a >= 0, and n for a < 0.
//
// Accuracy: the estimates of 1 / a and 1 / sqrt(a) have an error of at most one unit in the last
// place. The quotient gets a correction with its exact remainder. For random pairs, with the
// largest error in each estimate, the root mean square of the relative error is 1.0e-7 to 1.3e-7.
// The forms in biot_savart.cuh with correctly rounded roots and quotients have 1.2e-7.
//
// A pair is "rare" when the reciprocal of its denominator is not a normal number: a target on a
// node, a target on the line of a segment without a core radius, extreme units, or an operand
// that is not finite. A target next to a cutoff distance is a rare pair too. The functions for
// pairs add nothing for a rare pair and return true. The caller evaluates it with the forms in
// biot_savart.cuh.
//
// A float64 coordinate is the sum of two float32 numbers with at least 48 bits. A difference of
// two coordinates then needs three float32 operations and has an error near one unit in the last
// place of the float32 result, also for points that are next to each other.
//
// References:
//   - M. P. Scully, ASRL TR 178-1, MIT, 1975 (finite-filament core regularization).
//   - T. J. Dekker, "A floating-point technique for extending the available precision",
//     Numerische Mathematik 18, 1971 (numbers as sums of two parts).
//   - D. E. Knuth, "The Art of Computer Programming", volume 2, 3rd ed., Addison-Wesley, 1997,
//     section 4.2.2 (error of a floating-point sum).

#include <cmath>
#include <limits>
#include <type_traits>

#include "tenuon/core/config.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/ops/fixed_point.hpp"

#if !defined(__CUDACC__)

namespace tenuon::ops::compact {

using fixed::I32;
using fixed::U32;
using fixed::U64;
using Vec3f = tenuon::core::Vec3<float>;

// ---------------------------------------------------------------------------
// Coordinates
// ---------------------------------------------------------------------------

/// Number hi + lo.
struct FloatPair {
    float hi, lo;
};

/// Float64 number as a pair. A number outside the float32 range becomes 0 or infinity, and a NaN
/// becomes infinity.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FloatPair split(double x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    // The 24 leading bits and the other 29 bits of the mantissa are integers. On RDNA GPUs these
    // operations are much faster than float64 conversions.
    const U64 b = fixed::double_bits(x);
    const U32 h = fixed::high(b);
    const U32 l = fixed::low(b);
    const I32 e = static_cast<I32>((h >> 20) & 0x7ffU) - 1075;
    const U32 lead = (fixed::funnel(h, l, 29) & 0x7fffffU) | 0x800000U;
    const float sign = __builtin_bit_cast(float, h);
    return {__builtin_copysignf(::ldexpf(static_cast<float>(static_cast<I32>(lead)), e + 29), sign),
            __builtin_copysignf(::ldexpf(static_cast<float>(static_cast<I32>(l & 0x1fffffffU)), e), sign)};
#else
    const float hi = static_cast<float>(x);
    const float lo = static_cast<float>(x - static_cast<double>(hi));
    return {hi, lo == lo ? lo : 0.0f};
#endif
}

/// Float32 number next to x.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float to_float(double x) noexcept {
    const FloatPair p = split(x);
    return x == x ? p.hi + p.lo : std::numeric_limits<float>::quiet_NaN();
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float to_float(float x) noexcept { return x; }

/// Point with coordinates of the type Real. A float64 coordinate is hi + lo.
template <typename Real>
struct Point {
    Vec3f hi;
};

template <>
struct Point<double> {
    Vec3f hi, lo;
};

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Point<float> make_point(const Vec3f& x) noexcept { return {x}; }

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Point<double> make_point(const tenuon::core::Vec3<double>& x) noexcept {
    const FloatPair a = split(x.x);
    const FloatPair b = split(x.y);
    const FloatPair c = split(x.z);
    return {{a.hi, b.hi, c.hi}, {a.lo, b.lo, c.lo}};
}

/// a - b
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vec3f difference(const Point<float>& a, const Point<float>& b) noexcept {
    return a.hi - b.hi;
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vec3f difference(const Point<double>& a, const Point<double>& b) noexcept {
    return (a.hi - b.hi) + (a.lo - b.lo);
}

// ---------------------------------------------------------------------------
// Vector operations with fused operations on all targets
// ---------------------------------------------------------------------------

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float dot(const Vec3f& a, const Vec3f& b) noexcept {
    return ::fmaf(a.z, b.z, ::fmaf(a.y, b.y, a.x * b.x));
}

/// a x b, where m = -a. The products then need no sign change.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vec3f cross(const Vec3f& a, const Vec3f& m, const Vec3f& b) noexcept {
    return {::fmaf(a.y, b.z, m.z * b.y), ::fmaf(a.z, b.x, m.x * b.z), ::fmaf(a.x, b.y, m.y * b.x)};
}

/// True when v is a positive normal number.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool is_positive_normal(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int kPositiveNormal = 1 << 8;
    return __builtin_amdgcn_classf(v, kPositiveNormal);
#else
    return v >= std::numeric_limits<float>::min() && v <= std::numeric_limits<float>::max();
#endif
}

/// Quotient a / b. The flag rare is true when 1 / b is not a positive normal number.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float quotient(float a, float b, bool& rare) noexcept {
    const float y = fixed::reciprocal_estimate(b);
    rare = !is_positive_normal(y);
    const float q = a * y;
    return ::fmaf(::fmaf(-q, b, a), y, q);
}

// ---------------------------------------------------------------------------
// Sums
// ---------------------------------------------------------------------------

/// Sum of float32 terms with the sum of the rounding errors.
struct ErrorSum {
    float sum, error;

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE ErrorSum zero() noexcept { return {0.0f, 0.0f}; }

    TENUON_HD TENUON_FORCEINLINE void add(float v) noexcept {
        const float s = sum + v;
        const float b = s - sum;
        error += (sum - (s - b)) + (v - b);
        sum = s;
    }

    TENUON_HD TENUON_FORCEINLINE void add(const ErrorSum& v) noexcept {
        add(v.sum);
        error += v.error;
    }

    /// The sum plus its error. An infinite sum has no error.
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE double value() const noexcept {
        const bool finite = tenuon::core::Math<float>::isfinite(error);
        return static_cast<double>(sum) + (finite ? static_cast<double>(error) : 0.0);
    }
};

// ---------------------------------------------------------------------------
// Source records
// ---------------------------------------------------------------------------

/// Strength and squared core radius of a source. A source with valid = false has no effect.
struct SourceScalars {
    float strength;
    float rc2;
    bool valid;
};

/// Squared core radius that a target adds to the core of a source.
struct ExtraCore {
    float rc2;
};

/// The pair has only the core of the source.
struct NoExtraCore {};

/// Core c + (extra core) f.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float add_core(float c, float f, const ExtraCore& extra) noexcept {
    return ::fmaf(extra.rc2, f, c);
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float add_core(float c, float, const NoExtraCore&) noexcept { return c; }

/// The squared core radii of the pair are the square of a cutoff distance.
template <typename Extra>
struct Cutoff {
    Extra extra;
};

template <typename Extra>
inline constexpr bool kIsCutoff = false;
template <typename Extra>
inline constexpr bool kIsCutoff<Cutoff<Extra>> = true;

/// True when the squared distance v is below the square of the cutoff distance, which is limit.
/// The flag near is set for a target next to the limit. The errors of v and limit are a few
/// units in the last place of the number largest.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool inside_cutoff(float v, float limit, float largest, bool& near) noexcept {
    const float d = v - limit;
    near = !(::fabsf(d) > (limit + largest) * 0x1p-20f);
    return !near & (d < 0.0f);
}

/// Data of one segment.
template <typename Real>
struct SegmentRecord {
    Point<Real> a, b;  // nodes
    Vec3f s, m;        // s = r_0 2^-m, and -s
    float size, size2;  // 2^m and 4^m
    float ss;          // |s|^2
    float core;        // r_c^2 |s|^2
    float w;           // strength times 2^m
    bool live;         // the segment has an effect
};

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE SegmentRecord<Real> make_segment_record(
    const Point<Real>& a, const Point<Real>& b, const SourceScalars& g) noexcept {
    const Vec3f d = difference(b, a);
    const float largest = ::fmaxf(::fmaxf(::fabsf(d.x), ::fabsf(d.y)), ::fabsf(d.z));
    const I32 e = fixed::float_exponent(largest);
    SegmentRecord<Real> r;
    r.a = a;
    r.b = b;
    r.s = {g.valid ? ::ldexpf(d.x, -e) : 0.0f, g.valid ? ::ldexpf(d.y, -e) : 0.0f,
           g.valid ? ::ldexpf(d.z, -e) : 0.0f};
    r.m = {-r.s.x, -r.s.y, -r.s.z};
    r.size = ::ldexpf(1.0f, e);
    r.size2 = r.size * r.size;
    r.ss = dot(r.s, r.s);
    r.core = g.rc2 * r.ss;
    r.w = g.strength * r.size;
    r.live = !(r.ss == 0.0f);
    return r;
}

/// Data of one ray from a node along a unit direction.
template <typename Real>
struct RayRecord {
    Point<Real> a;  // node
    Vec3f s, m;     // direction d, and -d
    float core;     // r_c^2
    float w;        // strength
    bool live;
};

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE RayRecord<Real> make_ray_record(
    const Point<Real>& a, const Vec3f& d, const SourceScalars& g) noexcept {
    return {a, d, {-d.x, -d.y, -d.z}, g.rc2, g.valid ? g.strength : 0.0f, g.valid};
}

// ---------------------------------------------------------------------------
// Pairs
// ---------------------------------------------------------------------------

/// Velocity f c of a pair without the factor 1 / (4 pi). A rare pair has f = 0.
struct Term {
    Vec3f c;
    float f;
    bool rare;
};

/// Finish the term v = c w a / (b (z + core)). For a cutoff, distance is the squared distance to
/// compare with the core, and largest is not smaller than the parts of its sum.
template <typename Extra>
TENUON_HD TENUON_FORCEINLINE void finish_term(
    Term& v, float w, float a, float b, float z, float core, [[maybe_unused]] float distance,
    [[maybe_unused]] float largest) noexcept {
    if constexpr (kIsCutoff<Extra>) {
        bool near;
        const bool inside = inside_cutoff(distance, core, largest, near);
        const float k = quotient(a, b * z, v.rare);
        v.rare = (v.rare | near) & !inside;
        // The general form gives a zero, and not a NaN, for a coordinate that is not finite.
        const bool none = v.rare | inside;
        v.f = none ? 0.0f : k * w;
        v.c = {none ? 0.0f : v.c.x, none ? 0.0f : v.c.y, none ? 0.0f : v.c.z};
    } else {
        const float k = quotient(a, b * (z + core), v.rare);
        v.f = v.rare ? 0.0f : k * w;
        v.c = {v.rare ? 0.0f : v.c.x, v.rare ? 0.0f : v.c.y, v.rare ? 0.0f : v.c.z};
    }
}

template <typename Extra>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float add_core(float c, float f, const Cutoff<Extra>& cutoff) noexcept {
    return add_core(c, f, cutoff.extra);
}

/// Displacement r from a node to the target, d = |r|^2, and an estimate y of 1 / |r|.
struct NodeDistance {
    Vec3f r;
    float d, y;
};

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE NodeDistance node_distance(const Vec3f& r) noexcept {
    const float d = dot(r, r);
    return {r, d, fixed::rsqrt_estimate(d)};
}

/// Velocity of a segment, from the distances of its two nodes.
template <typename Real, typename Extra>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Term segment_term(
    const NodeDistance& a, const NodeDistance& b, const SegmentRecord<Real>& s, const Extra& extra) noexcept {
    const bool first = a.d <= b.d;
    const Vec3f r = {first ? a.r.x : b.r.x, first ? a.r.y : b.r.y, first ? a.r.z : b.r.z};
    const float t = dot(s.s, r);
    const float o = first ? -t : t;
    const float g = ::fmaf(o, s.size, first ? a.d : b.d);
    const float e = ::fmaf(a.d * a.y, b.d * b.y, ::fabsf(g));
    const float q = ::fmaxf(o, 0.0f);
    Term v;
    v.c = cross(s.s, s.m, r);
    const float z = ::fmaf(v.c.z, v.c.z, ::fmaf(v.c.y, v.c.y, ::fmaf(v.c.x, v.c.x, q * q)));
    const bool acute = g >= 0.0f;
    const float whole = (first ? a.d : b.d) * s.ss;
    finish_term<Extra>(v, s.w, (a.y + b.y) * (acute ? z : e), acute ? e : s.size2, z,
                       add_core(s.core, s.ss, extra), acute ? whole : z, whole);
    return v;
}

template <typename Real, typename Extra>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Term segment_term(
    const Point<Real>& p, const SegmentRecord<Real>& s, const Extra& extra) noexcept {
    const Vec3f ra = difference(p, s.a);
    const Vec3f rb = difference(p, s.b);
    const float da = dot(ra, ra);
    const float db = dot(rb, rb);
    const float ya = fixed::rsqrt_estimate(da);
    const float yb = fixed::rsqrt_estimate(db);
    return segment_term(NodeDistance{ra, da, ya}, NodeDistance{rb, db, yb}, s, extra);
}

template <typename Real, typename Extra>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Term ray_term(
    const Point<Real>& p, const RayRecord<Real>& s, const Extra& extra) noexcept {
    const Vec3f r = difference(p, s.a);
    const float d = dot(r, r);
    const float n = d * fixed::rsqrt_estimate(d);
    const float a = dot(s.s, r);
    const float b = n + ::fabsf(a);
    Term v;
    v.c = cross(s.s, s.m, r);
    const float cc = dot(v.c, v.c);
    const bool behind = a < 0.0f;
    const float z = behind ? d : cc;
    finish_term<Extra>(v, s.w, behind ? n : b, behind ? b : n, z, add_core(s.core, 1.0f, extra), z, d);
    return v;
}

/// Data of a node that all rays from this node share: r, an estimate y of 1 / |r|, and
/// |r|^2 + r_c^2.
struct RayEnd {
    Vec3f r;
    float y, whole;
};

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE RayEnd ray_end(const NodeDistance& node, float rc2) noexcept {
    return {node.r, node.y, node.d + rc2};
}

/// Velocity of the ray with strength 1 from the node e along the unit direction s. For a target on
/// the node, u is not a number and the divisor can be a normal number. The flag rare thus depends
/// on the quotient, which is a positive normal number for all other pairs.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Term ray_term(const RayEnd& e, const Vec3f& s, float rc2) noexcept {
    const Vec3f& r = e.r;
    const float a = dot(s, r);
    const float u = ::fmaf(::fabsf(a), e.y, 1.0f);
    Term v;
    v.c = {::fmaf(s.y, r.z, -(s.z * r.y)), ::fmaf(s.z, r.x, -(s.x * r.z)), ::fmaf(s.x, r.y, -(s.y * r.x))};
    const float z = ::fmaf(v.c.z, v.c.z, ::fmaf(v.c.y, v.c.y, ::fmaf(v.c.x, v.c.x, rc2)));
    const bool behind = a < 0.0f;
    bool extreme;
    const float k = quotient(behind ? 1.0f : u, behind ? u * e.whole : z, extreme);
    v.rare = !is_positive_normal(k);
    v.f = v.rare ? 0.0f : k;
    v.c = {v.rare ? 0.0f : v.c.x, v.rare ? 0.0f : v.c.y, v.rare ? 0.0f : v.c.z};
    return v;
}

}  // namespace tenuon::ops::compact

#endif  // !defined(__CUDACC__)
