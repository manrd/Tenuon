// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Far field of the planar polygon potentials in 64-bit fixed-point arithmetic, for GPUs with
// slow float64 units.
//
// The formulas are those of eval_far_panel in laplace_polygon_panel.hpp. With the area A, the
// second moments Q, the normal n, the distance vector r and t = 1 / r^2 they are
//   a = 1.5 t r Q r / A = ((r u)^2 + (r v)^2) t,   h = trace(Q) / (2 A),
//   phi_s = -A / (4 pi |r|) (1 + t (a - h)),
//   phi_d = -A (r n) / (4 pi |r|^3) (1 + t (5 a - 3 h)).
//
// Targets and polygon centers are fixed-point numbers with a common origin and a common scale, so
// their difference is exact. The origin is near the geometry, which keeps the resolution when all
// coordinates are large. Each pair then shifts r, so that its largest component is between 1/2
// and 1. The terms with a and h are below 1/8 of the first term, so they need fewer bits. Float32
// instructions evaluate the products of the high words with the low words where this is
// sufficient. All results have an error near the rounding error of float64 numbers.

#include <cmath>
#include <cstdint>

#include "tenuon/core/config.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/ops/laplace_fixed_math.hpp"
#include "tenuon/ops/laplace_polygon_panel.hpp"

namespace tenuon::ops::detail {

/// Three fixed-point coordinates in units of 2^(E - 61). All of them are below 2^E.
struct FixedPoint {
    std::int64_t x, y, z;
};

/// Smallest far-field ratio for these functions. It limits the terms with a and h.
inline constexpr double kMinFixedFarRatio = 4.0;

/// Exponent E for coordinates with the largest magnitude `size`. The fixed-point far field is
/// not possible for the value kNoFixedScale.
inline constexpr int kNoFixedScale = 1000;

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE int fixed_scale(float size) noexcept {
    const float s = ::fmaxf(size, 0x1p-99F);
    const int e = static_cast<int>(bits_of_f32(s) >> 23) - 126;
    return (s < 0x1p100F) ? e : kNoFixedScale;
}

/// Coordinates relative to `origin` in units of 2^(e - 61). The rounded difference d and its error
/// have the exact sum p - origin (Knuth, vol. 2, section 4.2.2). Each of them loses less than one unit.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FixedPoint fixed_point(
    const tenuon::core::Vec3<double>& p, const tenuon::core::Vec3<double>& origin, int e) noexcept {
    const std::uint32_t top = static_cast<std::uint32_t>(1024 + e);
    const auto convert = [top](double a, double b) {
        const double d = a - b;
        const double c = d - a;
        const double error = (a - (d - c)) - (b + c);
        return fixed_from_f64(d, top) + fixed_from_f64(error, top);
    };
    return {convert(p.x, origin.x), convert(p.y, origin.y), convert(p.z, origin.z)};
}

/// Largest coordinate of p relative to `origin`.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE float relative_size(
    const tenuon::core::Vec3<double>& p, const tenuon::core::Vec3<double>& origin) noexcept {
    return ::fmaxf(::fmaxf(::fabsf(static_cast<float>(p.x - origin.x)), ::fabsf(static_cast<float>(p.y - origin.y))),
                   ::fabsf(static_cast<float>(p.z - origin.z)));
}

/// The point p, or zero when a coordinate is infinite or undefined.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<double> usable_origin(
    const tenuon::core::Vec3<double>& p) noexcept {
    const bool number = ::fabs(p.x + p.y + p.z) <= 0x1p1000;
    return number ? p : tenuon::core::Vec3<double>{0.0, 0.0, 0.0};
}

/// Signed digits of a number h 2^32 + l with |l| <= 2^31, and the float32 values of the digits.
struct FloatDigits {
    std::int32_t h;
    float hf, lf;
};

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE FloatDigits float_digits(std::int64_t a) noexcept {
    const std::uint64_t u = static_cast<std::uint64_t>(a);
    const std::int32_t h = static_cast<std::int32_t>(high_word(u + 0x80000000ULL));
    return {h, static_cast<float>(h), static_cast<float>(static_cast<std::int32_t>(low_word(u)))};
}

/// Shape of a polygon for the far field in fixed-point numbers. 2^D is above its diameter.
struct FixedFarShape {
    FloatDigits u[3], v[3];  // u and v of the header comment divided by 2^D, 2^-61.
    FloatDigits n[3];        // Unit normal, 2^-61.
    std::uint64_t area;      // Mantissa of A / (4 pi), 2^-63.
    std::int64_t hs, hd;     // 1/2 - h / 4^D and 1/2 - 3 h / 4^D, 2^-56.
};

/// Polygon data without a relation to the scale of the targets.
struct FixedFarSource {
    FixedFarShape shape;
    FixedPoint center;  // 2^(scale - 61)
    int scale;          // Exponent for the coordinates of the center.
    int diameter;       // D
    int exponent;       // A / (4 pi) = area 2^(exponent - 63).
    int valid;          // Zero when the fixed-point functions do not apply.
};

/// Polygon data for targets with a given scale.
struct FixedFarPanel {
    FixedFarShape shape;
    FixedPoint center;    // 2^(S - 61)
    std::uint32_t shift;  // S - E for the scale E of the targets.
    int size;             // S + 1 - D.
    int exponent_s, exponent_d;
};

/// Derive the far-field data of a polygon for coordinates relative to `origin`.
template <class Element>
TENUON_HD TENUON_FORCEINLINE void make_fixed_far_source(
    const Element& elem, bool quadrupole, const tenuon::core::Vec3<double>& origin, FixedFarSource& p) noexcept {
    constexpr double kInv4Pi = 0.07957747154594766788444188168626;
    p.scale = fixed_scale(relative_size(elem.far_center, origin));
    p.center = fixed_point(elem.far_center, origin, p.scale);
    const std::uint32_t eb = (high_bits_f64(elem.diameter) >> 20) & 0x7FFU;
    p.diameter = static_cast<int>(eb) - 1022;
    const double inv_d = f64_of_bits(static_cast<std::uint64_t>((2045U - eb) & 0x7FFU) << 52);
    const double inv_a = (elem.area > 0.0) ? ((inv_d * inv_d) * reciprocal_f64(elem.area)) : 0.0;
    const bool positive = elem.q_xx > 0.0;
    const double m = positive ? elem.q_xy * reciprocal_f64(elem.q_xx) : 0.0;
    const double w = ::fma(-m, elem.q_xy, elem.q_yy);
    const double k = quadrupole ? 1.5 * inv_a : 0.0;
    const double ku = k * elem.q_xx;
    const double kv = k * w;
    const double su = (ku > 0.0) ? sqrt_pos_f64(ku) : 0.0;
    const double sv = (kv > 0.0) ? sqrt_pos_f64(kv) : 0.0;
    const auto digits = [](const tenuon::core::Vec3<double>& a, FloatDigits (&out)[3]) {
        out[0] = float_digits(fixed_from_f64(a.x, 1024U));
        out[1] = float_digits(fixed_from_f64(a.y, 1024U));
        out[2] = float_digits(fixed_from_f64(a.z, 1024U));
    };
    digits((elem.e1 + elem.e2 * m) * su, p.shape.u);
    digits(elem.e2 * sv, p.shape.v);
    digits(elem.normal, p.shape.n);
    const double h = quadrupole ? 0.5 * inv_a * (elem.q_xx + elem.q_yy) : 0.0;
    const std::int64_t hf = fixed_from_f64(h, 1029U);
    p.shape.hs = (std::int64_t{1} << 55) - hf;
    p.shape.hd = (std::int64_t{1} << 55) - 3 * hf;
    const std::uint64_t ab = bits_of_f64(kInv4Pi * elem.area);
    const std::uint32_t ea = static_cast<std::uint32_t>(ab >> 52);
    p.shape.area = ((ab & 0x000FFFFFFFFFFFFFULL) | 0x0010000000000000ULL) << 10;
    p.exponent = static_cast<int>(ea) - 1022;
    const bool valid = (p.scale != kNoFixedScale) & (eb > 1023U - 100U) & (eb < 1023U + 100U) &
                       (ea > 1023U - 300U) & (ea < 1023U + 300U) & positive & (w >= -1.0e-13 * elem.q_xx) & (h < 0.125);
    p.valid = valid ? 1 : 0;
}

/// Relate the data of a polygon to targets with the scale `e_target`. The return value is false when
/// the fixed-point functions do not apply.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool place_fixed_far_panel(
    const FixedFarSource& source, int e_target, FixedFarPanel& p) noexcept {
    const int s = source.scale > e_target ? source.scale : e_target;
    p.shape = source.shape;
    const std::uint32_t right = static_cast<std::uint32_t>(s - source.scale < 63 ? s - source.scale : 63);
    p.center = {source.center.x >> right, source.center.y >> right, source.center.z >> right};
    p.shift = static_cast<std::uint32_t>(s - e_target < 63 ? s - e_target : 63);
    p.size = s + 1 - source.diameter;
    p.exponent_s = source.exponent - (s + 1) - 59;
    p.exponent_d = source.exponent - 2 * (s + 1) - 57;
    return (source.valid != 0) & (e_target != kNoFixedScale);
}

/// (a 2^left) 2^-right for a signed number.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t scaled_right(
    std::int64_t a, std::uint32_t left, std::uint32_t right) noexcept {
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) << left) >> right;
}

/// Scalar product in units of 2^-59 of a vector in units of 2^-62 and a vector in units of 2^-61.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t dot_digits(
    const FloatDigits (&a)[3], const FloatDigits (&b)[3]) noexcept {
    std::int64_t high = wide_product_signed(a[0].h, b[0].h);
    high += wide_product_signed(a[1].h, b[1].h);
    high += wide_product_signed(a[2].h, b[2].h);
    float cross = a[0].hf * b[0].lf;
    cross = ::fmaf(a[1].hf, b[1].lf, cross);
    cross = ::fmaf(a[2].hf, b[2].lf, cross);
    cross = ::fmaf(a[0].lf, b[0].hf, cross);
    cross = ::fmaf(a[1].lf, b[1].hf, cross);
    cross = ::fmaf(a[2].lf, b[2].hf, cross);
    return high + static_cast<std::int32_t>(cross * 0x1p-32F);
}

/// Evaluate the far field of a polygon with unit density for a target in units of 2^(E - 61). The
/// return value is false when the target is too close to the polygon for the common scale.
template <int kWhat>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool eval_fixed_far_panel(
    const FixedFarPanel& p, const FixedPoint& target, PanelValues& out) noexcept {
    // The target is r 2^(S + 1 - k) away, where the largest component of r is between 1/2 and 1.
    const std::int64_t rx = (target.x >> p.shift) - p.center.x;
    const std::int64_t ry = (target.y >> p.shift) - p.center.y;
    const std::int64_t rz = (target.z >> p.shift) - p.center.z;
    const auto magnitude = [](std::int64_t a) {
        const std::uint32_t h = high_word(static_cast<std::uint64_t>(a));
        return h ^ (0U - (h >> 31));
    };
    const int k = leading_zeros(magnitude(rx) | magnitude(ry) | magnitude(rz)) - 2;
    const int j = p.size - k;
    const auto scaled = [k](std::int64_t a) {
        return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) << (static_cast<std::uint32_t>(k) & 63U));
    };
    const std::int64_t x = scaled(rx);
    const std::int64_t y = scaled(ry);
    const std::int64_t z = scaled(rz);
    const bool ok = (k <= 8) & (j >= 1);

    // w = r^2 in units of 2^-60. The number q / 2^15 with 16 bits is an estimate of 1 / |r|, so
    // 1 / r^2 = p / (1 - e) with p = q^2 / 2^30 and a residual e = 1 - w p below 2^-13.
    FixedSquares squares{1, 0};
    squares.add(split_fixed(x));
    squares.add(split_fixed(y));
    squares.add(split_fixed(z));
    const std::uint64_t w = squares.value();
    const float estimate = rsqrt_seed_f32(static_cast<float>(high_word(w)) * 0x1p-28F);
    const std::uint32_t q = static_cast<std::uint32_t>(::fminf(::fmaf(estimate, 32768.0F, 0.5F), 65535.0F));
    const std::uint32_t q2 = q * q;
    const std::int64_t e = static_cast<std::int64_t>((1ULL << 58) - scale_fixed(w, q2));
    const float ef = static_cast<float>(static_cast<std::int32_t>(e >> 14));  // 2^-44
    const float e2 = (ef * 0x1p-30F) * ef;                                    // e^2, 2^-58
    // 1 / |r| = q / 2^15 root, and 1 / r^2 = t.
    const std::uint64_t root =
        (1ULL << 62) + (static_cast<std::uint64_t>(
                            2 * e + static_cast<std::int32_t>(e2 * ::fmaf(ef, 1.25F * 0x1p-44F, 1.5F)))
                        << 2);  // 2^-62
    const std::uint64_t t = scale_fixed(
        (1ULL << 62) +
            (static_cast<std::uint64_t>(e + static_cast<std::int32_t>(::fmaf(e2 * ef, 0x1p-44F, e2))) << 4),
        q2);  // 2^-60

    const FloatDigits r[3] = {float_digits(x), float_digits(y), float_digits(z)};
    const auto upper = [](std::int64_t a) {
        return float_digits(static_cast<std::int64_t>(static_cast<std::uint64_t>(a) << 3));
    };
    const FloatDigits xu = upper(dot_digits(r, p.shape.u));
    const FloatDigits xv = upper(dot_digits(r, p.shape.v));
    std::int64_t form = wide_product_signed(xu.h, xu.h);
    form += wide_product_signed(xv.h, xv.h);
    form += static_cast<std::int32_t>(::fmaf(xu.hf, xu.lf, xv.hf * xv.lf) * 0x1p-31F);  // 2^-60
    const std::uint64_t a = mul_high_fixed(static_cast<std::uint64_t>(form), t);        // 2^-56
    const int raw_down = 2 * j - 2;
    const bool keep_corr = (raw_down >= 0) & (raw_down < 64);
    const std::uint32_t down = keep_corr ? static_cast<std::uint32_t>(raw_down) : 0U;
    const std::uint64_t scale = mul_high_fixed(scale_fixed(p.shape.area, q << 16), root) << 1;  // 2^-61
    if constexpr ((kWhat & kPanelSingle) != 0) {
        // The offset 1/2 makes the factor positive.
        const std::uint64_t g = (a + static_cast<std::uint64_t>(p.shape.hs)) << 6;
        const std::int64_t c = static_cast<std::int64_t>(mul_high_fixed(g, t) - (t >> 3));  // 2^-58
        const std::int64_t corr = keep_corr ? scaled_right(c, 2U, down) : std::int64_t{0};
        const std::uint64_t sum = (1ULL << 62) + static_cast<std::uint64_t>(corr);
        out.phi_s = -f64_from_fixed(mul_high_fixed(scale, sum), p.exponent_s + k);
    }
    if constexpr ((kWhat & kPanelDouble) != 0) {
        const std::uint64_t g = (5U * a + static_cast<std::uint64_t>(p.shape.hd)) << 5;
        const std::int64_t c = static_cast<std::int64_t>(mul_high_fixed(g, t) - (t >> 4));  // 2^-57
        const std::int64_t corr = keep_corr ? scaled_right(c, 3U, down) : std::int64_t{0};
        const std::uint64_t sum = (1ULL << 62) + static_cast<std::uint64_t>(corr);
        const std::int64_t zn = dot_digits(r, p.shape.n);
        const std::int64_t sign = zn >> 63;
        const std::uint64_t za = static_cast<std::uint64_t>((zn ^ sign) - sign) << 3;  // 2^-62
        const std::uint64_t cube = mul_high_fixed(mul_high_fixed(scale, sum) << 2, t) << 2;  // 2^-59
        const double value = f64_from_fixed(mul_high_fixed(cube, za), p.exponent_d + 2 * k);
        out.phi_d = f64_of_bits(bits_of_f64(value) | (~static_cast<std::uint64_t>(sign) & 0x8000000000000000ULL));
    }
    return ok;
}

}  // namespace tenuon::ops::detail
