// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Pair forms of FiniteScully line integrals for long sums in block fixed-point arithmetic.
//
// The forms in biot_savart_fixed.hpp evaluate one target and one path without any other data.
// The forms here split the work. A record holds everything that depends on the source only. A
// pair then needs one coordinate difference, one or two square roots and one quotient.
//
// Segment with the nodes x_a and x_a + r_0. With r_a = x_p - x_a, r_b = r_a - r_0,
// t_a = r_a . r_0 and n = |r|:
//   |r_b|^2 = |r_a|^2 - 2 t_a + |r_0|^2,    g = r_a . r_b = |r_a|^2 - t_a,    p = n_a n_b.
// Let m = min(|r_a|^2, |r_b|^2), and let t be the part of the segment from its nearer end to the
// foot of the target, t = max(t_a, 0) or t = max(|r_0|^2 - t_a, 0). Then
//   z = m |r_0|^2 - t^2 = D^2 |r_0|^2,    c = z + r_c^2 |r_0|^2,
// where D is the distance from the target to the segment. The velocity is k r_0 x r_a with
//   g >= 0:  k = (n_a + n_b) z / (p (p + g) c),
//   g <  0:  k = (n_a + n_b) (p - g) / (p c).
//
// Ray from a node along the unit direction d. With r = x_p - x_a, a = d . r and
// h^2 = |d x r|^2, the velocity is k d x r with
//   a >= 0:  k = (n + a) / (n (h^2 + r_c^2)),
//   a <  0:  k = n / ((n + |a|) (n^2 + r_c^2)).
//
// With the type Cutoff, r_c is a cutoff distance and not a core radius (Regularization::Cutoff).
// The formulas then have r_c = 0. A target gets no velocity from a source when the distance to
// the source is not larger than r_c. This distance is D for g < 0, the distance to the nearer
// node for g >= 0, h for a >= 0, and n for a < 0.
//
// The functions for pairs return true for a "near" pair, and add nothing. The caller evaluates
// these pairs with the forms in biot_savart_fixed.hpp. A pair is near when
//   - the displacement from the node has less than about 2^-8 of the size of the coordinates,
//   - for a segment, m or D^2 + r_c^2 is below about 2^-7 of |r_a|^2, or the angle between r_a
//     and r_0 is below about 2^-6,
//   - for a ray, the angle between r and the line of the ray is below about 2^-10, or the
//     length of the direction is not 1,
//   - with a cutoff, the target is next to the cutoff distance.
// For targets in all directions, the root mean square of the error of the other pairs is about
// 2^-51 of the term. For a segment, the error is about 2^-52 divided by the angle between r_a
// and r_0. The tests limit the largest error. A source without an effect (no source, a strength
// of zero or a segment without a length) has live = false, and the results of its pairs have no
// meaning.
//
// References:
//   - M. P. Scully, ASRL TR 178-1, MIT, 1975 (finite-filament core regularization).
//   - J. H. Wilkinson, "Rounding Errors in Algebraic Processes", HMSO, 1963.
//   - R. P. Brent and P. Zimmermann, "Modern Computer Arithmetic", Cambridge University
//     Press, 2010, chapters 1 and 3 (division and square root with a remainder).

#include "tenuon/ops/biot_savart_fixed.hpp"

#if !defined(__CUDACC__)

namespace tenuon::ops::fixed {

/// Largest shift of a displacement. The coordinates of nearer targets have too few digits.
inline constexpr U32 kPairShiftLimit = 8;
/// Smallest squared distance of a node, as a high word in units of the pair.
inline constexpr I32 kNearestNode = 1 << 19;
/// A pair is near when D^2 + r_c^2 is below m 2^(2 up - kLineShift), where m 2^(2 up) is in
/// [2^60, 2^62). This is an absolute limit of about 2^51 in the unit of the squared distances,
/// which have an error of about 2^5.
inline constexpr I32 kLineShift = 10;
/// Largest shift of the cross product of a ray. A target next to the line of the ray has more.
inline constexpr U32 kAxisShiftLimit = 10;
/// Smallest high word of a component of the product of a segment and a displacement.
inline constexpr I32 kSmallestCross = 1 << 18;

/// Positive number i + t with |t| < 1. The float32 number f is next to i.
struct Length {
    U32 i;
    float f, t;
};

/// sqrt(d) for 2^48 <= d < 2^62. The relative error is near 2^-55.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Length length_of(I64 d) noexcept {
    const U32 h = high(static_cast<U64>(d));
    const U32 l = low(static_cast<U64>(d));
    // d 2^-32 = a + b 2^-25, where a is the float32 number nearest to the high word.
    const float a = static_cast<float>(static_cast<I32>(h));
    const float b = rest_of_word(h, l, a, 7);
    const float y = rsqrt_estimate(a);
    const float g = a * y;
    const float r = ::fmaf(b, 0x1p-25f, ::fmaf(-g, g, a));
    const float f = g * 0x1p16f;
    const U32 n = static_cast<U32>(wrapped_sum(static_cast<I32>(f), nearest_small(r * (y * 0x1p15f))));
    // The remainder d - n^2 is below 2^31, so the low words give it without an error.
    const I32 p = static_cast<I32>(l - n * n);
    return {n, f, static_cast<float>(p) * (y * 0x1p-17f)};
}

/// a b for two lengths below 2^31.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I64 length_product(const Length& a, const Length& b) noexcept {
    const float m = ::fmaf(a.f, b.t, a.t * b.f);
    return mad(static_cast<I32>(a.i), static_cast<I32>(b.i), static_cast<I64>(nearest(m)));
}

/// a a / 2^64
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE U64 square_high(U64 a) noexcept {
    return mad(high(a), high(a), mad(high(a), low(a), U64{0}) >> 31);
}

/// Number q + f 2^-64. q has 30 bits and qf is q in float32.
struct Ratio {
    I32 q;
    float qf, f;
};

/// Quotient k 2^-j.
struct PairQuotient {
    Ratio k;
    I32 j;
};

/// u / v for u < 2^63 and 2^32 < v < 2^63.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE PairQuotient pair_quotient(U64 u, U64 v) noexcept {
    // v 2^-32 = a + b 2^-24 and u 2^-32 = c + d 2^-24 with float32 numbers. The pair quotient
    // has an error of about 2^-44.
    const U32 vh = high(v);
    const U32 vl = low(v);
    const float a = static_cast<float>(static_cast<I32>(vh));
    const float b = rest_of_word(vh, vl, a, 8);
    const float c = static_cast<float>(static_cast<I32>(high(u)));
    const float d = rest_of_word(high(u), low(u), c, 8);
    const float y = reciprocal_estimate(a);
    const float g = c * y;
    const float r = ::fmaf(::fmaf(-g, b, d), 0x1p-24f, ::fmaf(-g, a, c));
    const I32 j = 30 - float_exponent(g);
    const I32 q = wrapped_sum(static_cast<I32>(::ldexpf(g, j)), nearest_small(::ldexpf(r * y, j)));
    // Remainder u 2^j - q v modulo 2^64. Its magnitude is near v / 2, so the value is exact.
    const U32 nq = 0U - static_cast<U32>(q);
    const U64 m = mad(nq, vl, u << (j & 63));
    const I32 rh = static_cast<I32>(high(m) + nq * vh - vl);
    const float rest = ::fmaf(static_cast<float>(low(m)), 0x1p-32f, static_cast<float>(rh));
    return {{q, static_cast<float>(q), rest * (y * 0x1p64f)}, j};
}

/// (s_a + s_b) x / (2^32 v) for two lengths with a sum below 2^31.5, x < 2^61 and v < 2^63.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE PairQuotient pair_quotient(
    const Length& sa, const Length& sb, U64 x, U64 v) noexcept {
    // The sum of the lengths is i + t 2^-31 with 0 <= t < 2^32.
    const U32 i = sa.i + sb.i - 1U;
    const U32 t = static_cast<U32>(::fmaf(sa.t + sb.t, 0x1p31f, 0x1p31f));
    return pair_quotient(mad(i, high(x), static_cast<U64>(high(mad(i, low(x), mad(t, high(x) << 1, U64{0}))))), v);
}

// ---------------------------------------------------------------------------
// Source records
// ---------------------------------------------------------------------------

/// Vector with digits up to 2^31. The float32 values have factors: 2^-64 for the high digits
/// and 2^-32 for the low digits.
struct WeightVector {
    I32 xh, yh, zh;
    float xf, yf, zf, xl, yl, zl;
};

/// Data of one segment. A digit has the exponent es, and a squared length has 64 + 2 es.
struct SegmentRecord {
    Triple x;       // first node in the unit of the coordinates
    SplitVector s;  // r_0 (split_scaled)
    U64 sq;         // |r_0|^2
    U64 unit;       // |r_0|^2 2^(2 kappa), in [2^61, 2^63)
    U64 core;       // r_c^2 |r_0|^2 as an integer, or 0
    WeightVector w;  // strength times r_0, largest component in [2^62, 2^63)
    I32 es, kappa, ec, ew;
    bool live;      // the segment has an effect
};

/// a g / 2^64
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE I64 scale_digit(I64 a, I64 g) noexcept {
    const I64 mid = mad(digit_high(a), digit_low(g), mad(digit_low(a), digit_high(g), I64{0}));
    return mad(digit_high(a), digit_high(g), signed_high(mid));
}

/// Left shift that moves the largest component into [2^60, 2^61), and one less when its rounded
/// high digit is a power of two. The digits of the vector times 2^2 are then 32-bit numbers.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE U32 rounded_shift(const Triple& a) noexcept {
    // The digit -2^k has one more sign bit than 2^k, but it needs the same shift.
    auto run = [](I64 v) {
        const I32 h = digit_high(v);
        return sign_run(static_cast<U32>(h + (h >> 31)));
    };
    return min_u(min_u(run(a.x), run(a.y)), run(a.z)) - 3U;
}

/// Digits of a vector with rounded high digits below 2^31.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE WeightVector make_weight_vector(const Triple& a) noexcept {
    const Digits d = digits(a);
    return {d.xh, d.yh, d.zh, static_cast<float>(d.xh) * 0x1p-64f, static_cast<float>(d.yh) * 0x1p-64f,
            static_cast<float>(d.zh) * 0x1p-64f, static_cast<float>(d.xl) * 0x1p-32f,
            static_cast<float>(d.yl) * 0x1p-32f, static_cast<float>(d.zl) * 0x1p-32f};
}

/// Square of a float64 number a as a scalar with 2^60 <= m < 2^62, or m = 0.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Scalar make_square(double a) noexcept {
    const U64 b = double_bits(a);
    const I32 ex = static_cast<I32>((high(b) >> 20) & 0x7ffU);
    const U64 m = ((b & 0xfffffffffffffULL) | 0x10000000000000ULL) << 10;
    return {ex == 0 ? U64{0} : square_high(m), ex == 0 ? -(1 << 20) : 2 * (ex - 1085) + 64};
}

/// Record without the first node. The vector r_0 = t 2^es has its largest component in
/// [2^60, 2^61), or it is zero. The core is r_c^2 = m 2^e with m < 2^62. The strength g counts
/// only when valid is true. All operands are finite.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE SegmentRecord make_segment_record(
    const Triple& t, I32 es, const Scalar& core, double g, bool valid) noexcept {
    SegmentRecord r;
    const Digits d = digits(t);
    r.x = {0, 0, 0};
    r.es = es;
    r.s = split_scaled(d);
    r.sq = static_cast<U64>(norm_sq(d));
    r.kappa = (leading_zeros(high(r.sq) | 1U) - 1) >> 1;
    r.unit = r.sq << ((2 * r.kappa) & 63);
    // The unit of the squared distance in a pair is 2^(64 + 2 e_pair - 2 up), see segment_factor.
    r.core = mul_high(core.m, r.unit);
    r.ec = core.e - 64;
    // Strength as an integer in [2^61, 2^62) with a sign.
    const U64 bits = double_bits(g);
    const I32 field = static_cast<I32>((high(bits) >> 20) & 0x7ffU);
    const bool zero = !valid | (field == 0);
    const I64 m = zero ? I64{0} : static_cast<I64>(((bits & 0xfffffffffffffULL) | 0x10000000000000ULL) << 9);
    const I64 sign = static_cast<I64>(static_cast<I32>(high(bits)) >> 31);
    const I64 gm = (m ^ sign) - sign;
    const Triple w = {scale_digit(t.x, gm), scale_digit(t.y, gm), scale_digit(t.z, gm)};
    const I32 up = min_i(static_cast<I32>(rounded_shift(w) + 2U), 8);
    r.w = make_weight_vector(shift_left(w, up));
    r.live = !zero & (r.sq != 0U);
    r.ew = r.live ? es + field - 1020 - up : -(1 << 20);
    return r;
}

/// Data of one ray from a node along a unit direction.
struct RayRecord {
    Triple x;       // node in the unit of the coordinates
    SplitVector d;  // direction in units of 2^-61 (split_scaled)
    U64 core;       // r_c^2 = core 2^ec with core < 2^62
    I32 gh;         // strength = (gh + gl) 2^eg
    float gf, gl;   // gh as a float32 number, and the low digit
    I32 ec, eg;
    bool unit;      // the length of the direction is next to 1
    bool live;      // the ray has an effect
};

/// Record without the node. The direction is d 2^-60, and the flag in_range tells that its
/// components are below 2. The core is r_c^2 = m 2^e with m < 2^62. The strength g counts only
/// when valid is true. All operands are finite.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE RayRecord make_ray_record(
    const Triple& d, bool in_range, const Scalar& core, double g, bool valid) noexcept {
    RayRecord r;
    r.x = {0, 0, 0};
    const Digits t = digits(shift_left(d, 1));
    r.d = split_scaled(t);
    // |d|^2 has the unit 2^-58. A length with an error above 2^-21 uses the single-pair form.
    const U64 excess = static_cast<U64>(norm_sq(t) - (I64{1} << 58) + (I64{1} << 38));
    r.unit = in_range & (high(excess) < (1U << 7));
    r.core = core.m;
    r.ec = core.e;
    const U64 bits = double_bits(g);
    const I32 field = static_cast<I32>((high(bits) >> 20) & 0x7ffU);
    const bool zero = !valid | (field == 0);
    const I64 m = zero ? I64{0} : static_cast<I64>(((bits & 0xfffffffffffffULL) | 0x10000000000000ULL) << 9);
    const I64 sign = static_cast<I64>(static_cast<I32>(high(bits)) >> 31);
    const I64 gm = (m ^ sign) - sign;
    r.gh = digit_high(gm);
    r.gf = static_cast<float>(r.gh);
    r.gl = static_cast<float>(digit_low(gm)) * 0x1p-32f;
    r.live = !zero;
    r.eg = zero ? -(1 << 20) : field - 1052;
    return r;
}

/// Strength and core of a source. The core is a radius, or a squared radius when squared is
/// true. A source with valid = false has no effect.
struct SourceScalars {
    double strength;
    double core;
    bool valid;
    bool squared;

    /// 2047 or more when the strength or the core is infinite or NaN, or when a squared radius
    /// is negative.
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE I32 range() const noexcept {
        return max_i(exponent_field(strength), squared ? positive_field(core) : exponent_field(core));
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Scalar squared_core() const noexcept {
        return squared ? make_scalar(core) : make_square(core);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE double rc2() const noexcept {
        return squared ? core : core * core;
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE double factor() const noexcept {
        return strength * tenuon::core::Math<double>::inv_4pi();
    }
};

/// Vector b - a as digits with the exponent e and the largest component in [2^60, 2^61), or
/// zero.
struct Direction {
    Triple t;
    I32 e;
};

/// Direction between two nodes in units 2^unit. f64() returns the float64 difference, which is
/// exact for near points.
template <typename Difference>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Direction make_direction(
    const Triple& a, const Triple& b, I32 unit, const Difference& f64) noexcept {
    const Triple d = {b.x - a.x, b.y - a.y, b.z - a.z};
    const I32 up = static_cast<I32>(normal_shift(d));
    if (static_cast<U32>(up) > kNearShiftLimit) [[unlikely]] {
        const Vec3d r = f64();
        const I32 ex = exponent_field(r.x);
        const I32 ey = exponent_field(r.y);
        const I32 ez = exponent_field(r.z);
        const I32 top = max_i(max_i(ex, ey), ez);
        if (top == 0) {
            return {{0, 0, 0}, unit};
        }
        return {{to_fixed(r.x, ex, top), to_fixed(r.y, ey, top), to_fixed(r.z, ez, top)}, top - 1083};
    }
    return {shift_left(d, up), unit - up};
}

/// Record of the segment from a to b. The unit of the coordinates is 2^(top - 1082), and top is
/// not less than the exponent field of a coordinate of the source.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE SegmentRecord make_segment_record(
    const Vec3d& a, const Vec3d& b, const SourceScalars& s, I32 top) noexcept {
    const Triple x = to_units(a, top);
    const Direction d = make_direction(x, to_units(b, top), top - 1082, [&] { return b - a; });
    SegmentRecord r = make_segment_record(d.t, d.e, s.squared_core(), s.strength, s.valid);
    r.x = x;
    return r;
}

/// Record of the ray from o along the unit direction d.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE RayRecord make_ray_record(
    const Vec3d& o, const Vec3d& d, const SourceScalars& s, I32 top) noexcept {
    const auto part = [](double v) { return to_fixed(v, min_i(exponent_field(v), 1023), 1023); };
    RayRecord r = make_ray_record({part(d.x), part(d.y), part(d.z)}, largest_field(d) <= 1023,
                                  s.squared_core(), s.strength, s.valid);
    r.x = to_units(o, top);
    return r;
}

// ---------------------------------------------------------------------------
// Pairs
// ---------------------------------------------------------------------------

/// Squared core radius m 2^e, with m < 2^60, that a target adds to the core of a source.
struct ExtraCore {
    U64 m;
    I32 e;
};

/// Exponent of an additional core without an effect.
inline constexpr I32 kNoCoreExponent = -(1 << 22);

/// The pair has only the core of the source.
struct NoExtraCore {};

/// The squared core radii of the pair are the square of a cutoff distance.
template <typename Extra>
struct Cutoff {
    Extra extra;
};

template <typename Extra>
inline constexpr bool kIsCutoff = false;
template <typename Extra>
inline constexpr bool kIsCutoff<Cutoff<Extra>> = true;

/// Sum of a squared distance z and squared core radii, in units of z 2^down.
struct CoreSum {
    U64 c;
    I32 down;
};

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE CoreSum add_core(U64 z, U64 a, I32 ea) noexcept {
    const I32 down = max_i(ea, 0);
    return {shift_right(z, down) + shift_right(a, down - ea), down};
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE CoreSum add_core(U64 z, U64 a, I32 ea, U64 b, I32 eb) noexcept {
    const I32 down = max_i(max_i(ea, eb), 0);
    return {shift_right(z, down) + shift_right(a, down - ea) + shift_right(b, down - eb), down};
}

/// True when the squared distance v is below the square of the cutoff distance, which is limit.
/// The flag near is set for a target next to the limit.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool inside_cutoff(U64 v, const CoreSum& limit, bool& near) noexcept {
    const I32 d = static_cast<I32>(high(shift_right(v, limit.down)) - high(limit.c));
    near = near | (static_cast<U32>(d + 1) < 2U);
    return !near & (d < 0);
}

/// First node of a pair: r = digits 2^e, |r|^2 = d 2^(64 + 2 e).
struct PairFrame {
    SplitVector r;
    I64 d;
    I32 e;
    bool near;
};

/// r is a displacement in units 2^u. The exponent of the pair is at least es.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE PairFrame make_pair_frame(const Triple& r, I32 u, I32 es) noexcept {
    const I32 up = min_i(static_cast<I32>(normal_shift(r)), u - es);
    PairFrame f;
    f.near = static_cast<U32>(up) > kPairShiftLimit;
    f.r = split(shift_left(r, up));
    f.d = norm_sq(f.r);
    f.e = u - up;
    return f;
}

/// Factor k 2^e of a segment.
struct SegmentFactor {
    Ratio k;
    I32 e;
};

/// z plus the squared cores times |r_0|^2, for a z with the exponent -ez relative to |r_0|^2.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE CoreSum add_cores(
    U64 z, const SegmentRecord& s, I32 ez, const NoExtraCore&) noexcept {
    return add_core(z, s.core, s.ec + ez);
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE CoreSum add_cores(
    U64 z, const SegmentRecord& s, I32 ez, const ExtraCore& extra) noexcept {
    return add_core(z, s.core, s.ec + ez, mul_high(extra.m, s.unit), extra.e - 64 + ez);
}

/// Factor k of the segment between two nodes. ta = r_a . r_0 has the exponent 64 + f.e + s.es.
/// The flag near is set for a target near the line of the segment, and skip is set for a target
/// inside of the cutoff distance.
template <typename Extra>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE SegmentFactor segment_factor(
    const PairFrame& f, I64 da, const Length& na, I64 db, const Length& nb, I64 ta, const SegmentRecord& s,
    const Extra& extra, bool& near, [[maybe_unused]] bool& skip) noexcept {
    const I32 sigma = f.e - s.es;
    const U64 p = static_cast<U64>(length_product(na, nb));
    const I64 g = da - shift_right(ta, sigma);
    const bool obtuse = g < 0;
    const U64 e = p + static_cast<U64>(obtuse ? -g : g);
    const bool first = da <= db;
    const U64 m = static_cast<U64>(first ? da : db);
    const I64 tn = first ? ta : static_cast<I64>(shift_right(s.sq, sigma)) - ta;
    // m 2^(2 up) is in [2^60, 2^62). The unit of z is 2^(192 + 2 (f.e + s.es - up - kappa)).
    const I32 up = (leading_zeros(high(m) | 1U) - 2) >> 1;
    const U64 mr = mul_high(m << ((2 * up) & 63), s.unit);
    const U64 z = mr - square_high(static_cast<U64>(tn < 0 ? I64{0} : tn) << ((s.kappa + up) & 63));
    // c = z + r_c^2 |r_0|^2 in units of z 2^down.
    const I32 ez = 2 * (up - f.e);
    const CoreSum c = [&] {
        if constexpr (kIsCutoff<Extra>) {
            skip = inside_cutoff(obtuse ? z : mr, add_cores(U64{0}, s, ez, extra.extra), near);
            return CoreSum{z, 0};
        } else {
            return add_cores(z, s, ez, extra);
        }
    }();
    // The shift is not negative for m above the limit kNearestNode.
    near = near | (high(c.c) < (high(mr) >> (min_i(kLineShift + c.down - 2 * up, 31) & 31)));
    // k = (n_a + n_b) x / (w c)
    const U64 x = obtuse ? e : z;
    const U64 w = obtuse ? p : mul_high(p << 2, e << 1);
    const I32 lz = leading_zeros(high(w) | 1U) - 1;
    const PairQuotient q = pair_quotient(na, nb, x, mul_high(w << (lz & 63), c.c));
    return {q.k, lz - q.j - c.down - 3 * f.e - 189 + (obtuse ? 2 * (up + s.kappa + sigma) - 3 : 0)};
}

// ---------------------------------------------------------------------------
// Sum of cross products
// ---------------------------------------------------------------------------

/// Digits of k w / 2^32 with |k w / 2^32| < 2^61. The float32 values have the factor 2^-32.
struct ScaledWeight {
    I32 xh, yh, zh;
    float xf, yf, zf, xl, yl, zl;
};

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE ScaledWeight scale_weight(const Ratio& k, const WeightVector& w) noexcept {
    // The addend is the middle product plus 2^31, so the high word of the sum is the rounded
    // high digit, and the low word is the low digit plus 2^31.
    auto product = [&](I32 h, float hf, float lf) {
        const U32 mid = static_cast<U32>(nearest(::fmaf(k.qf, lf, k.f * hf))) ^ 0x80000000U;
        return static_cast<U64>(mad(k.q, h, static_cast<I64>(static_cast<U64>(mid))));
    };
    auto low_digit = [](U64 v) { return ::fmaf(static_cast<float>(low(v)), 0x1p-32f, -0.5f); };
    const U64 x = product(w.xh, w.xf, w.xl);
    const U64 y = product(w.yh, w.yf, w.yl);
    const U64 z = product(w.zh, w.zf, w.zl);
    return {static_cast<I32>(high(x)), static_cast<I32>(high(y)), static_cast<I32>(high(z)),
            k.qf * w.xf, k.qf * w.yf, k.qf * w.zf, low_digit(x), low_digit(y), low_digit(z)};
}

/// Sum of terms with a running exponent. A term has at most 56 bits, so 64 terms fit.
struct CrossSum {
    I64 x, y, z;
    I32 e;

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE CrossSum zero() noexcept {
        return {0, 0, 0, -(1 << 22)};
    }

    /// Add w x r 2^(ew - 64) for |w| < 2^61 and |r| < 2^61. When near is true, or when the
    /// product has few digits, the function adds nothing and returns true.
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool add(
        const ScaledWeight& w, const SplitVector& r, I32 ew, bool near) noexcept {
        const I32 n = e - ew;
        const float half = half_unit(n);
        const I32 cx = nearest(::fmaf(w.yf, r.zl, ::fmaf(w.yl, r.zf, ::fmaf(-w.zf, r.yl, ::fmaf(-w.zl, r.yf, half)))));
        const I32 cy = nearest(::fmaf(w.zf, r.xl, ::fmaf(w.zl, r.xf, ::fmaf(-w.xf, r.zl, ::fmaf(-w.xl, r.zf, half)))));
        const I32 cz = nearest(::fmaf(w.xf, r.yl, ::fmaf(w.xl, r.yf, ::fmaf(-w.yf, r.xl, ::fmaf(-w.yl, r.xf, half)))));
        const Triple t = {mad(w.yh, r.zh, mad(-w.zh, r.yh, static_cast<I64>(cx))),
                          mad(w.zh, r.xh, mad(-w.xh, r.zh, static_cast<I64>(cy))),
                          mad(w.xh, r.yh, mad(-w.yh, r.xh, static_cast<I64>(cz)))};
        auto offset = [](I64 v) { return high(static_cast<U64>(v)) + static_cast<U32>(kSmallestCross); };
        near = near | ((offset(t.x) | offset(t.y) | offset(t.z)) < 2U * static_cast<U32>(kSmallestCross));
        add_term(t, n, near);
        return near;
    }

    /// Add c (q + f) 2^(ew - 32) for |c| < 2^61 (split_scaled), |q| <= 2^30 and |f| <= 1/2. The
    /// flag skip drops the term.
    TENUON_HD TENUON_FORCEINLINE void add(const SplitVector& c, I32 q, float f, I32 ew, bool skip) noexcept {
        const I32 n = e - ew;
        const float half = half_unit(n);
        const float qf = static_cast<float>(q);
        const float fs = f * 0x1p32f;
        add_term({mad(c.xh, q, static_cast<I64>(nearest(::fmaf(c.xl, qf, ::fmaf(c.xf, fs, half))))),
                  mad(c.yh, q, static_cast<I64>(nearest(::fmaf(c.yl, qf, ::fmaf(c.yf, fs, half))))),
                  mad(c.zh, q, static_cast<I64>(nearest(::fmaf(c.zl, qf, ::fmaf(c.zf, fs, half)))))}, n, skip);
    }

    /// Give a sum of at most 31 terms space for 30 more terms. Only a sum above 2^56 gets a
    /// larger unit, so a sum that gets no more large terms keeps its digits.
    TENUON_HD TENUON_FORCEINLINE void make_room() noexcept {
        const I32 n = 5 - static_cast<I32>(min_u(normal_shift({x, y, z}), 5U));
        const I64 half = (I64{1} << n) >> 1;
        x = shift_right(x + half, n);
        y = shift_right(y + half, n);
        z = shift_right(z + half, n);
        e += n;
    }

    /// Value of the sum times the factor s.
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vec3d value(const Factor& s) const noexcept {
        return {to_double(x, e, s), to_double(y, e, s), to_double(z, e, s)};
    }

    /// Product with the vector n times the factor s. The sum has at most 31 terms after zero() or
    /// 30 terms after make_room(), and the components of n are finite. The error of the product
    /// is about as large as the error of value().
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE double dot(const Vec3d& n, const Factor& s) const noexcept {
        const Vector v = make_vector(n.x, n.y, n.z);
        const Triple t = {x, y, z};
        const I32 up = static_cast<I32>(min_u(normal_shift(t), 28U));
        const I64 d = tenuon::ops::fixed::dot(split(shift_left(t, up)), split_scaled(v.d));
        return to_double(v.e == kZeroExponent ? I64{0} : d, e - up + 64 + v.e, s);
    }

private:
    /// Half a unit of the sum rounds a term that shifts to the right by n bits.
    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE float half_unit(I32 n) noexcept {
        return ::ldexpf(0.5f, min_i(n, 31));
    }

    /// Add t 2^-n with the rounding from half_unit(n). A term that is larger than every earlier
    /// term gives the sum a larger unit. A dropped term must not do that, because its value can
    /// be much smaller than its unit.
    TENUON_HD TENUON_FORCEINLINE void add_term(Triple t, I32 n, bool skip) noexcept {
        if (skip) {
            return;
        }
        if (n < 3) [[unlikely]] {
            const I32 up = 5 - n;
            x = shift_right(x, up);
            y = shift_right(y, up);
            z = shift_right(z, up);
            e += up;
            t = {t.x + 16, t.y + 16, t.z + 16};
            n = 5;
        }
        x += shift_right(t.x, n);
        y += shift_right(t.y, n);
        z += shift_right(t.z, n);
    }
};

/// Add the velocity of the segment with the record s. r is the displacement from its first
/// node in units 2^u. Return true for a near pair, which adds nothing.
template <typename Extra = NoExtraCore>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool add_segment_pair(
    CrossSum& sum, const Triple& r, I32 u, const SegmentRecord& s, const Extra& extra = {}) noexcept {
    const PairFrame f = make_pair_frame(r, u, s.es);
    const I32 sigma = f.e - s.es;
    const I64 ta = dot(f.r, s.s);
    const I64 db = f.d - shift_right(2 * ta - static_cast<I64>(shift_right(s.sq, sigma)), sigma);
    // Rounding errors can make a small d_b negative.
    bool near = f.near | (min_i(static_cast<I32>(high(static_cast<U64>(f.d))), static_cast<I32>(high(static_cast<U64>(db)))) < kNearestNode);
    const Length na = length_of(f.d);
    const Length nb = length_of(db);
    bool skip = false;
    const SegmentFactor k = segment_factor(f, f.d, na, db, nb, ta, s, extra, near, skip);
    return sum.add(scale_weight(k.k, s.w), f.r, 96 + s.ew + f.e + k.e, near | skip) & !skip;
}

/// d x r / 2^64 with d from split_scaled.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Triple cross(const SplitVector& d, const SplitVector& r) noexcept {
    const I32 cx = nearest(::fmaf(d.yf, r.zl, ::fmaf(d.yl, r.zf, ::fmaf(-d.zf, r.yl, -d.zl * r.yf))));
    const I32 cy = nearest(::fmaf(d.zf, r.xl, ::fmaf(d.zl, r.xf, ::fmaf(-d.xf, r.zl, -d.xl * r.zf))));
    const I32 cz = nearest(::fmaf(d.xf, r.yl, ::fmaf(d.xl, r.yf, ::fmaf(-d.yf, r.xl, -d.yl * r.xf))));
    return {mad(d.yh, r.zh, mad(-d.zh, r.yh, static_cast<I64>(cx))),
            mad(d.zh, r.xh, mad(-d.xh, r.zh, static_cast<I64>(cy))),
            mad(d.xh, r.yh, mad(-d.yh, r.xh, static_cast<I64>(cz)))};
}

/// z plus the squared cores, for a z with the exponent ez.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE CoreSum add_cores(
    U64 z, const RayRecord& s, I32 ez, const NoExtraCore&) noexcept {
    return add_core(z, s.core, s.ec - ez);
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE CoreSum add_cores(
    U64 z, const RayRecord& s, I32 ez, const ExtraCore& extra) noexcept {
    return add_core(z, s.core, s.ec - ez, extra.m, extra.e - ez);
}

/// Add the velocity of the ray with the record s. r is the displacement from its node in units
/// 2^u. Return true for a near pair, which adds nothing. With n = |r|, a = d . r and
/// h^2 = |d x r|^2, the velocity is k d x r with
///   a >= 0:  k = (n + a) / (n (h^2 + r_c^2)),    a < 0:  k = n / ((n + |a|) (n^2 + r_c^2)).
template <typename Extra = NoExtraCore>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool add_ray_pair(
    CrossSum& sum, const Triple& r, I32 u, const RayRecord& s, [[maybe_unused]] const Extra& extra = {}) noexcept {
    const U32 up = normal_shift(r);
    const SplitVector rs = split(shift_left(r, static_cast<I32>(up)));
    const I32 e = u - static_cast<I32>(up);
    const I64 d = norm_sq(rs);
    const Length n = length_of(d);
    // The unit of n and |a| is 2^e.
    const I64 dr = dot(rs, s.d);
    const bool behind = dr < 0;
    const U64 nn = (static_cast<U64>(n.i) << 32) + static_cast<U64>(static_cast<I64>(static_cast<I32>(n.t * 0x1p31f)) * 2);
    const U64 na = nn + (static_cast<U64>(behind ? -dr : dr) << 3);
    // d x r = c 2^(64 + ex) with the largest component of c in [2^60, 2^61).
    const Triple dxr = cross(s.d, rs);
    const U32 uc = normal_shift(dxr);
    const I32 ex = e - 61 - static_cast<I32>(uc);
    const SplitVector c = split_scaled(digits(shift_left(dxr, static_cast<I32>(uc))));
    const float m = ::fmaf(c.xf, c.xl, ::fmaf(c.yf, c.yl, c.zf * c.zl)) * 0x1p33f;
    const I64 cc = mad(c.xh, c.xh, mad(c.yh, c.yh, mad(c.zh, c.zh, static_cast<I64>(static_cast<I32>(m)))));
    // v = z + r_c^2 in units of 2^(ez + down).
    const U64 z = static_cast<U64>(behind ? d : cc) << 2;
    const I32 ez = 62 + 2 * (behind ? e : ex + 64);
    bool near = !s.unit | (up > kPairShiftLimit) | (uc > kAxisShiftLimit);
    bool skip = false;
    const CoreSum v = [&] {
        if constexpr (kIsCutoff<Extra>) {
            skip = inside_cutoff(z, add_cores(U64{0}, s, ez, extra.extra), near);
            return CoreSum{z, 0};
        } else {
            return add_cores(z, s, ez, extra);
        }
    }();
    const I32 lz = leading_zeros(high(v.c) | 1U) - 1;
    const PairQuotient q = pair_quotient(behind ? nn : na, mul_high(behind ? na : nn, v.c << (lz & 63)));
    // Strength times k as p + f with 28 to 30 bits in p.
    const I32 mid = nearest(::fmaf(q.k.qf, s.gl, q.k.f * (s.gf * 0x1p-64f)));
    const U64 g = static_cast<U64>(mad(q.k.q, s.gh, static_cast<I64>(mid + (1 << 29))));
    const I32 p = static_cast<I32>(funnel(high(g), low(g), 30));
    const float f = ::fmaf(static_cast<float>(low(g) & 0x3fffffffU), 0x1p-30f, -0.5f);
    sum.add(c, p, f, s.eg + lz - q.j - ez - v.down + ex + 62, near | skip);
    return near;
}

}  // namespace tenuon::ops::fixed

#endif  // !defined(__CUDACC__)
