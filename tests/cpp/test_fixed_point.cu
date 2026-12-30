// Author: Manuel Alejandro Rodriguez Diaz, PhD
// Accuracy tests of the block fixed-point line-integral forms (fixed_point.hpp,
// biot_savart_fixed.hpp and biot_savart_fixed_pair.hpp). The reference uses long double. Every
// check runs on the host.
// When a GPU is present, a kernel evaluates the same cases, and the same limits apply.
// CUDA builds do not use these forms.
#include <iostream>

#if defined(__CUDACC__)
int main() {
    std::cout << "test_fixed_point: not used on CUDA\n";
    return 0;
}
#else

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

#include "gpu_test_backend.hpp"
#include "tenuon/core/config.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/ops/biot_savart_fixed.hpp"
#include "tenuon/ops/biot_savart_fixed_pair.hpp"

#define TENUON_TEST_CHECK(cond)                                                 \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__      \
                      << ": " << #cond << "\n";                                 \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

namespace {

namespace fx = tenuon::ops::fixed;
using Vec = tenuon::core::Vec3<double>;
using Real = long double;

// MSVC has no extended long double. The reference then has its own rounding errors.
constexpr bool kExtended = std::numeric_limits<Real>::digits > 60;

/// One path: a ray from v[0], three segments and a ray from v[3], or a part of it.
enum class Shape { Segment, RayAdd, RaySubtract, Path };

struct Case {
    Vec target;
    Vec v[4];
    Vec dir;
    double rc2;
    double scale;
    Shape shape;
};

TENUON_HD Vec evaluate(const Case& c) {
    fx::Path path(c.target - c.v[0], c.rc2);
    if (c.shape == Shape::RayAdd) {
        path.ray<false>(c.dir);
        return path.result(c.scale);
    }
    if (c.shape == Shape::RaySubtract || c.shape == Shape::Path) {
        path.ray<true>(c.dir);
        if (c.shape == Shape::RaySubtract) {
            return path.result(c.scale);
        }
    }
    const int last = (c.shape == Shape::Segment) ? 1 : 3;
    for (int m = 1; m <= last; ++m) {
        path.segment(c.target - c.v[m], c.v[m] - c.v[m - 1]);
    }
    if (c.shape == Shape::Path) {
        path.settle();
        path.ray<false>(c.dir);
    }
    return path.result(c.scale);
}

/// Value of the same path from the records and pair forms, and the number of near pairs,
/// which use the single-pair form.
struct RecordResult {
    Vec v;
    int near_pairs;
};

TENUON_HD RecordResult evaluate_records(const Case& c) {
    fx::I32 top = fx::largest_field(c.target);
    for (const Vec& x : c.v) {
        top = fx::max_i(top, fx::largest_field(x));
    }
    const fx::I32 unit = top - 1082;
    const fx::Triple p = fx::to_units(c.target, top);
    auto from = [&](const fx::Triple& x) { return fx::Triple{p.x - x.x, p.y - x.y, p.z - x.z}; };
    fx::CrossSum sum = fx::CrossSum::zero();
    RecordResult result = {{0.0, 0.0, 0.0}, 0};
    auto segment = [&](const Vec& a, const Vec& b) {
        const fx::SegmentRecord s = fx::make_segment_record(a, b, {c.scale, c.rc2, true, true}, top);
        if (fx::add_segment_pair(sum, from(s.x), unit, s) && s.live) {
            fx::Path path(c.target - a, c.rc2);
            path.segment(c.target - b, b - a);
            result.v += path.result(c.scale);
            ++result.near_pairs;
        }
    };
    auto ray = [&](const Vec& o, double scale) {
        const fx::RayRecord s = fx::make_ray_record(o, c.dir, {scale, c.rc2, true, true}, top);
        if (fx::add_ray_pair(sum, from(s.x), unit, s) && s.live) {
            fx::Path path(c.target - o, c.rc2);
            path.ray<false>(c.dir);
            result.v += path.result(scale);
            ++result.near_pairs;
        }
    };
    if (c.shape != Shape::Segment) {
        ray(c.v[0], c.shape == Shape::RayAdd ? c.scale : -c.scale);
    }
    if (c.shape == Shape::Segment || c.shape == Shape::Path) {
        for (int m = 1; m <= (c.shape == Shape::Segment ? 1 : 3); ++m) {
            segment(c.v[m - 1], c.v[m]);
        }
    }
    if (c.shape == Shape::Path) {
        ray(c.v[3], c.scale);
    }
    result.v += sum.value(fx::make_factor(1.0));
    return result;
}

// ---------------------------------------------------------------------------
// Reference in extended precision
// ---------------------------------------------------------------------------

struct Ext {
    Real x, y, z;
};

Ext difference(const Vec& a, const Vec& b) {
    return {Real(a.x) - Real(b.x), Real(a.y) - Real(b.y), Real(a.z) - Real(b.z)};
}

Real dot(const Ext& a, const Ext& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Ext cross(const Ext& a, const Ext& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

/// |s| |v|. The math functions are in host functions, because the device pass of a HIP compiler
/// also reads the lambdas and has no overloads for long double.
Real magnitude(const Ext& v, Real s = 1) {
    return std::fabs(s) * std::sqrt(dot(v, v));
}

Ext segment_reference(const Ext& r1, const Ext& r2, const Ext& r0, Real rc2) {
    const Real d1 = dot(r1, r1);
    const Real d2 = dot(r2, r2);
    const Real dt = dot(r1, r2);
    const Ext c = cross(r0, d1 < d2 ? r1 : r2);
    const Real cc = dot(c, c);
    if (cc == 0) {
        return {0, 0, 0};
    }
    const Real n1 = std::sqrt(d1);
    const Real n2 = std::sqrt(d2);
    const Real p = n1 * n2;
    const bool before = dot(r0, r1) < 0;
    Real k = 0;
    if (before || dot(r0, r2) > 0) {
        const Real d = before ? d1 : d2;
        k = (n1 + n2) / (p * (p + dt)) * (d / (d + rc2));
    } else {
        const Real den = cc + rc2 * dot(r0, r0);
        k = dt >= 0 ? (n1 + n2) * (cc / den) / (p * (p + dt)) : (n1 + n2) * (p - dt) / (p * den);
    }
    return {c.x * k, c.y * k, c.z * k};
}

Ext ray_reference(const Ext& r, const Ext& dir, Real rc2) {
    const Ext c = cross(dir, r);
    const Real cc = dot(c, c);
    if (cc == 0) {
        return {0, 0, 0};
    }
    const Real d = dot(r, r);
    const Real n = std::sqrt(d);
    const Real a = dot(dir, r);
    const Real k = a < 0 ? d / (n * (n - a) * (d + rc2)) : (n + a) / (n * (cc + rc2));
    return {c.x * k, c.y * k, c.z * k};
}

/// Sum of the parts and the sum of their magnitudes.
struct Reference {
    Ext value;
    Real magnitude;
};

/// Power of two that brings the largest coordinate of a case to about one. The change of the
/// length unit has no rounding error. The products then also stay in the range of float64,
/// which is the type of the reference when the compiler has no extended precision.
Real length_factor(const Case& c) {
    double top = 0.0;
    for (const Vec& p : {c.target, c.v[0], c.v[1], c.v[2], c.v[3]}) {
        top = std::max({top, std::fabs(p.x), std::fabs(p.y), std::fabs(p.z)});
    }
    return std::ldexp(Real(1), -std::ilogb(top));
}

Reference reference(const Case& c) {
    Reference sum = {{0, 0, 0}, 0};
    auto add = [&](const Ext& v, Real s) {
        sum.value = {sum.value.x + s * v.x, sum.value.y + s * v.y, sum.value.z + s * v.z};
        sum.magnitude += magnitude(v, s);
    };
    const Real unit = length_factor(c);
    auto between = [&](const Vec& a, const Vec& b) {
        const Ext d = difference(a, b);
        return Ext{d.x * unit, d.y * unit, d.z * unit};
    };
    const Ext dir = {Real(c.dir.x), Real(c.dir.y), Real(c.dir.z)};
    const Real rc2 = Real(c.rc2) * unit * unit;
    // The value of a path is proportional to the inverse of the length unit.
    const Real scale = Real(c.scale) * unit;
    if (c.shape != Shape::Segment) {
        add(ray_reference(between(c.target, c.v[0]), dir, rc2), c.shape == Shape::RayAdd ? scale : -scale);
    }
    if (c.shape == Shape::Segment || c.shape == Shape::Path) {
        const int last = (c.shape == Shape::Segment) ? 1 : 3;
        for (int m = 1; m <= last; ++m) {
            add(segment_reference(between(c.target, c.v[m - 1]), between(c.target, c.v[m]),
                                  between(c.v[m], c.v[m - 1]), rc2), scale);
        }
    }
    if (c.shape == Shape::Path) {
        add(ray_reference(between(c.target, c.v[3]), dir, rc2), scale);
    }
    return sum;
}

// ---------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------

struct Group {
    const char* name;
    double length;   // size of a segment, the coordinates are in [-1.5, 1.5]
    double flat;     // factor for the y and z coordinates
    double decades;  // range of the length scale
};

constexpr Group kGroups[] = {
    {"unit segments", 0.3, 1.0, 0.0},
    {"long segments", 2.0, 1.0, 0.0},
    {"short segments", 1.0e-3, 1.0, 0.0},
    {"flat geometry", 0.3, 1.0e-3, 0.0},
    {"very flat geometry", 0.3, 1.0e-6, 0.0},
    {"length scale 1e-70 to 1e70", 0.3, 1.0, 70.0},
};

// Limits of the error of a sum relative to the magnitude of its parts. The worst cases have
// a target near the line of a segment, where the cross product has few digits.
constexpr double kRmsLimit = 4.0e-16;
constexpr double kWorstLimit = 4.0e-14;
// Limits for the pair forms with source records. In flat geometry all targets are near the line
// of the segment, and the error of a pair is near 2^-52 divided by the angle.
constexpr double kRecordRmsLimit = 1.0e-15;
constexpr double kRecordFlatRmsLimit = 5.0e-15;
constexpr double kRecordWorstLimit = 1.0e-13;

std::vector<Case> make_cases(const Group& g, Shape shape) {
    std::mt19937_64 rng(97U + static_cast<unsigned int>(shape));
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    std::vector<Case> cases(8192);
    int i = 0;
    for (Case& c : cases) {
        const double size = std::pow(10.0, g.decades * uni(rng));
        auto random = [&](double a) {
            return Vec{a * uni(rng) * size, a * uni(rng) * size * g.flat, a * uni(rng) * size * g.flat};
        };
        c.target = random(1.5);
        c.v[0] = random(1.5);
        for (int m = 1; m < 4; ++m) {
            c.v[m] = c.v[m - 1] + random(g.length);
        }
        const Vec d = random(1.0);
        const double n = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
        c.dir = {d.x / n, d.y / n, d.z / n};
        const double rc = ((i++ % 5) == 0) ? 0.0 : (0.05 + 0.04 * uni(rng)) * size;
        c.rc2 = rc * rc;
        c.scale = uni(rng);
        c.shape = shape;
    }
    return cases;
}

void check_cases(const char* where, const Group& g, Shape shape, const std::vector<Case>& cases,
                 const std::vector<Vec>& got, double rms_limit = kRmsLimit, double worst_limit = kWorstLimit) {
    Real sum = 0;
    Real worst = 0;
    std::size_t count = 0;
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const Reference ref = reference(cases[i]);
        if (!(ref.magnitude > 0)) {
            continue;
        }
        const Ext e = {Real(got[i].x) - ref.value.x, Real(got[i].y) - ref.value.y, Real(got[i].z) - ref.value.z};
        const Real err = std::sqrt(dot(e, e)) / ref.magnitude;
        sum += err * err;
        worst = std::max(worst, err);
        ++count;
    }
    const double rms = static_cast<double>(std::sqrt(sum / static_cast<Real>(count)));
    std::cout << "  " << where << " " << g.name << ", shape " << static_cast<int>(shape) << ": rms " << rms
              << ", worst " << static_cast<double>(worst) << "\n";
    // Without extended precision the reference loses digits near the line of a segment.
    TENUON_TEST_CHECK(rms <= rms_limit * (kExtended ? 1.0 : 1000.0));
    TENUON_TEST_CHECK(static_cast<double>(worst) <= worst_limit * (kExtended ? 1.0 : 1000.0));
}

/// Checks of the record forms. The number of near pairs has a limit for segments that are not
/// longer than the distance of the targets, because these pairs are slow.
void check_records(const char* where, const Group& g, Shape shape, const std::vector<Case>& cases,
                   const std::vector<RecordResult>& got) {
    std::vector<Vec> values(got.size());
    std::size_t near_pairs = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        values[i] = got[i].v;
        near_pairs += static_cast<std::size_t>(got[i].near_pairs);
    }
    check_cases(where, g, shape, cases, values, g.flat < 1.0 ? kRecordFlatRmsLimit : kRecordRmsLimit, kRecordWorstLimit);
    const std::size_t parts = shape == Shape::Path ? 5 : 1;
    std::cout << "    near pairs: " << near_pairs << " of " << parts * got.size() << "\n";
    if (g.length < 1.0 && g.flat == 1.0) {
        TENUON_TEST_CHECK(near_pairs * 100 < parts * got.size());
    }
}

/// Segments with digits next to a power of two, where the rounded high digit has one more bit.
std::vector<Case> make_digit_cases() {
    std::vector<Case> cases;
    const Vec target = {0.25, 0.75, -0.5};
    for (const double x : {1.0, std::nextafter(1.0, 0.0), 1.0 - 0x1p-33, 1.0 - 0x1p-32, 1.0 - 0x1p-31, 1.0 + 0x1p-52,
                           1.0 + 0x1p-33, 1.0 + 0x1p-32, 1.0 + 0x1p-31}) {
        for (const double scale : {1.0, std::nextafter(1.0, 0.0), -1.0, 1.0 - 0x1p-32, 2.0 - 0x1p-31}) {
            for (const Shape shape : {Shape::Segment, Shape::RayAdd}) {
                const Vec o = {0.0, 0.0, 0.0};
                const Vec b = {x, 0.0, 0.0};
                cases.push_back({target, {o, b, b, b}, {1.0, 0.0, 0.0}, 0.01, scale, shape});
                cases.push_back({target, {o, {0.0, -x, 0.0}, b, b}, {0.0, -1.0, 0.0}, 0.01, scale, shape});
                cases.push_back({target, {o, {-x, x, 0.0}, b, b}, {-0.6, 0.0, 0.8}, 0.01, scale, shape});
            }
        }
    }
    return cases;
}

/// Limit of the error of each case relative to its value.
void check_digit_cases(const std::vector<Case>& cases, const std::vector<RecordResult>& got) {
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const Reference ref = reference(cases[i]);
        const Ext e = {Real(got[i].v.x) - ref.value.x, Real(got[i].v.y) - ref.value.y, Real(got[i].v.z) - ref.value.z};
        TENUON_TEST_CHECK(std::sqrt(dot(e, e)) <= Real(kExtended ? 2.0e-15 : 1.0e-14) * ref.magnitude);
        TENUON_TEST_CHECK(got[i].near_pairs == 0);
    }
}

/// The first exact cases give zero from the record forms, too.
void check_exact_records(const std::vector<RecordResult>& got) {
    for (std::size_t i = 0; i < 6U; ++i) {
        TENUON_TEST_CHECK(got[i].v.x == 0.0 && got[i].v.y == 0.0 && got[i].v.z == 0.0);
    }
}

/// Cases whose result does not depend on rounding errors.
std::vector<Case> make_exact_cases() {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const Vec o = {0.0, 0.0, 0.0};
    const Vec x = {1.0, 0.0, 0.0};
    const Vec y = {0.0, 1.0, 0.0};
    return {
        {o, {o, x, x, x}, x, 0.01, 1.0, Shape::Segment},                      // target on a node
        {{2.0, 0.0, 0.0}, {o, x, x, x}, x, 0.0, 1.0, Shape::Segment},         // target on the line
        {{0.5, 0.0, 0.0}, {o, x, x, x}, x, 0.0, 1.0, Shape::Segment},         // target on the segment
        {y, {x, x, x, x}, x, 0.01, 1.0, Shape::Segment},                      // segment of length zero
        {{2.0, 0.0, 0.0}, {o, x, x, x}, x, 0.0, 1.0, Shape::RayAdd},          // target on the ray
        {y, {o, x, x, x}, x, 0.01, 0.0, Shape::Segment},                      // factor zero
        {{nan, 0.0, 0.0}, {o, x, x, x}, x, 0.01, 1.0, Shape::Segment},
        {{0.0, inf, 0.0}, {o, x, x, x}, x, 0.01, 1.0, Shape::Segment},
        {y, {o, x, x, x}, {nan, 0.0, 0.0}, 0.01, 1.0, Shape::RayAdd},
        {y, {o, x, x, x}, x, nan, 1.0, Shape::Segment},
        {y, {o, x, x, x}, x, 0.01, nan, Shape::Segment},
    };
}

void check_exact_cases(const std::vector<Vec>& got) {
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (i < 6U) {
            TENUON_TEST_CHECK(got[i].x == 0.0 && got[i].y == 0.0 && got[i].z == 0.0);
        } else {
            TENUON_TEST_CHECK(std::isnan(got[i].x) && std::isnan(got[i].y) && std::isnan(got[i].z));
        }
    }
}

// ---------------------------------------------------------------------------
// Elementary functions
// ---------------------------------------------------------------------------

/// Largest value and root mean square of a relative error.
struct Error {
    Real worst = 0;
    Real sum = 0;
    int count = 0;

    void add(Real value, Real ref) {
        add(value, ref, ref);
    }
    void add(Real value, Real ref, Real scale) {
        const Real e = std::fabs(value - ref) / std::fabs(scale);
        worst = std::max(worst, e);
        sum += e * e;
        ++count;
    }
    void check(const char* name, double rms_limit = 3.0e-17, double worst_limit = 2.3e-16) const {
        const double rms = static_cast<double>(std::sqrt(sum / static_cast<Real>(count)));
        std::cout << "  host " << name << ": rms " << rms << ", worst " << static_cast<double>(worst) << "\n";
        const double add = kExtended ? 0.0 : 1.0e-15;
        TENUON_TEST_CHECK(rms <= rms_limit + add);
        TENUON_TEST_CHECK(static_cast<double>(worst) <= worst_limit + add);
    }
};

void test_elementary_functions() {
    std::mt19937_64 rng(3U);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    Error root;
    Error quotient;
    for (int i = 0; i < 400000; ++i) {
        const auto d = static_cast<fx::I64>(std::exp2(56.0 + 3.99 * uni(rng)));
        root.add(static_cast<Real>(fx::root(d)), std::ldexp(std::sqrt(static_cast<Real>(d)), 32));

        const auto u = static_cast<fx::U64>(std::exp2(50.0 + 11.99 * uni(rng)));
        const auto v = static_cast<fx::U64>(std::exp2(56.0 + 5.99 * uni(rng)));
        const fx::Quotient q = fx::quotient(u, v);
        quotient.add(std::ldexp(static_cast<Real>(q.k), -31 - q.j), static_cast<Real>(u) / static_cast<Real>(v));

        // A float64 number goes through the vector format and back without a change.
        const double x = (uni(rng) - 0.5) * std::exp2(600.0 * (uni(rng) - 0.5));
        const fx::I32 e = fx::exponent_field(x);
        TENUON_TEST_CHECK(fx::to_double(fx::to_fixed(x, e, e), e - 1083, fx::make_factor(1.0)) == x);
    }
    root.check("root");
    quotient.check("quotient");
    // Subnormal and overflowing results.
    const fx::Factor one = fx::make_factor(1.0);
    TENUON_TEST_CHECK(fx::to_double(3, -1074, one) == 3.0 * std::numeric_limits<double>::denorm_min());
    TENUON_TEST_CHECK(fx::to_double(-3, 1100, one) == -std::numeric_limits<double>::infinity());
    TENUON_TEST_CHECK(fx::to_double(-3, 0, fx::make_factor(-2.0)) == 6.0);
}

/// Products and quotients with float32 middle terms, and the scalar sum.
void test_split_forms() {
    std::mt19937_64 rng(4U);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    auto random = [&](double bits) { return static_cast<fx::I64>(uni(rng) * std::exp2(bits)); };
    auto real_dot = [](const fx::Triple& a, const fx::Triple& b) {
        return Real(a.x) * Real(b.x) + Real(a.y) * Real(b.y) + Real(a.z) * Real(b.z);
    };
    Error ratio;
    Error dot_error;
    Error norm;
    for (int i = 0; i < 400000; ++i) {
        const auto v = static_cast<fx::U64>(std::exp2(56.0 + 5.99 * std::fabs(uni(rng))));
        const auto u = static_cast<fx::I64>(uni(rng) * std::min(3.89 * static_cast<double>(v), 0x1p62));
        const fx::RatioDigits k = fx::negative_ratio(u, v);
        ratio.add(std::ldexp(Real(k.q), -28) + std::ldexp(Real(k.f), -56), -Real(u) / Real(v), Real(1));

        // The largest component of a normal vector has a magnitude of at least 2^60.
        const fx::Triple a = {random(61.0), (i % 3) != 0 ? random(61.0) : random(30.0),
                              (fx::I64{1} << 60) + std::abs(random(60.0))};
        const fx::Triple b = {(fx::I64{1} << 60) + std::abs(random(60.0)), random(61.0), random(45.0)};
        const Real scale = std::sqrt(real_dot(a, a) * real_dot(b, b));
        const fx::SplitVector sa = fx::split(a);
        dot_error.add(std::ldexp(Real(fx::dot(sa, fx::split_scaled(fx::digits(b)))), 64), real_dot(a, b), scale);
        norm.add(std::ldexp(Real(fx::norm_sq(sa)), 64), real_dot(a, a));
    }
    ratio.check("ratio digits (absolute error)", 8.0e-17, 1.0e-15);
    dot_error.check("dot of split vectors", 7.0e-17, 4.5e-16);
    norm.check("norm of split vectors", 7.0e-17, 1.0e-15);

    // Sums of 112 terms with weights of the same size and with weights of very different sizes.
    // The error is relative to the sum of the weight magnitudes, because a ratio has a fixed
    // absolute error. When one weight is much larger than the others, the rounding errors of
    // all terms are relative to this weight, as in a float64 sum.
    Error same_size;
    Error mixed_size;
    for (int i = 0; i < 20000; ++i) {
        fx::ScalarSum sum = fx::ScalarSum::zero();
        Real ref = 0;
        Real scale = 0;
        const int decades = (i % 4) * 20;
        for (int m = 1; m <= 112; ++m) {
            const fx::I64 size = (fx::I64{1} << 54) + std::abs(random(54.0));
            const fx::I64 w = (m % 17) == 0 ? fx::I64{0} : (uni(rng) < 0.0 ? -size : size);
            // A weight of zero has a small exponent, so it does not change the unit of the sum.
            const auto ew = w == 0 ? -1077 : static_cast<fx::I32>(decades * uni(rng));
            const auto v = static_cast<fx::U64>(std::exp2(56.0 + 5.9 * std::fabs(uni(rng))));
            const auto u = static_cast<fx::I64>(uni(rng) * std::min(3.89 * static_cast<double>(v), 0x1p62));
            const fx::RatioDigits k = fx::negative_ratio(u, v);
            sum.add(w, ew, k);
            const Real weight = std::ldexp(Real(w), ew);
            ref += weight * (std::ldexp(Real(k.q), -28) + std::ldexp(Real(k.f), -56));
            scale += std::fabs(weight);
            if ((m & 15) == 0) {
                sum.carry();
            }
        }
        (decades == 0 ? same_size : mixed_size)
            .add(Real(fx::to_double(sum, 0, fx::make_factor(1.0))), ref, scale);
    }
    same_size.check("sum of 112 terms with weights of one size", 3.0e-17, 2.3e-16);
    mixed_size.check("sum of 112 terms with weights of many sizes", 3.0e-16, 4.0e-15);
}

/// Vector sums with changes of the unit, and their product with a normal. In some sums only the
/// first terms count, so the later calls of make_room() must not remove their digits.
void test_vector_sum() {
    std::mt19937_64 rng(5U);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    auto random = [&](double bits) { return static_cast<fx::I64>(uni(rng) * std::exp2(bits)); };
    const double s = -0.079577471545947673;
    const fx::Factor factor = fx::make_factor(s);
    Error value_error;
    Error dot_error;
    for (int i = 0; i < 4000; ++i) {
        fx::CrossSum sum = fx::CrossSum::zero();
        Ext ref = {0, 0, 0};
        Real scale = 0;
        const int terms = 1 + (i % 7) * 49;
        const int used = (i % 3) == 0 ? 1 + i % 5 : terms;
        const int spread = (i % 4) * 9;
        int space = 31;
        for (int m = 0; m < terms; ++m, --space) {
            if (space == 0) {
                sum.make_room();
                space = 30;
            }
            const fx::Triple c = {random(61.0), (fx::I64{1} << 60) + std::abs(random(60.0)), random(50.0)};
            const auto q = static_cast<fx::I32>((uni(rng) < 0.0 ? -1.0 : 1.0) * std::exp2(29.0 + uni(rng)));
            const auto f = static_cast<float>(0.5 * uni(rng));
            const auto ew = static_cast<fx::I32>(spread * uni(rng));
            sum.add(fx::split_scaled(fx::digits(c)), q, f, ew, m >= used);
            if (m < used) {
                const Real k = std::ldexp((Real(q) + Real(f)) * Real(s), ew - 32);
                const Ext t = {Real(c.x) * k, Real(c.y) * k, Real(c.z) * k};
                ref = {ref.x + t.x, ref.y + t.y, ref.z + t.z};
                scale += std::sqrt(dot(t, t));
            }
        }
        const Vec v = sum.value(factor);
        value_error.add(Real(v.x), ref.x, scale);
        value_error.add(Real(v.y), ref.y, scale);
        value_error.add(Real(v.z), ref.z, scale);
        const double size = std::exp2(200.0 * uni(rng));
        const Vec n = {(i % 5) != 0 ? size * uni(rng) : 0.0, (i % 6) != 0 ? size * uni(rng) : 0.0, size * uni(rng)};
        const Ext e = {Real(n.x), Real(n.y), Real(n.z)};
        dot_error.add(Real(sum.dot(n, factor)), dot(ref, e), scale * std::sqrt(dot(e, e)));
        TENUON_TEST_CHECK(sum.dot({0.0, 0.0, 0.0}, factor) == 0.0);
        TENUON_TEST_CHECK(fx::CrossSum::zero().dot(n, factor) == 0.0);
    }
    value_error.check("vector sum with changes of the unit", 3.0e-16, 4.0e-15);
    dot_error.check("product of a vector sum with a normal", 3.0e-16, 4.0e-15);
}

/// Functions of a case: the single-pair forms, or the records and pair forms.
struct SingleForms {
    using Result = Vec;
    TENUON_HD static Result run(const Case& c) { return evaluate(c); }
};

struct RecordForms {
    using Result = RecordResult;
    TENUON_HD static Result run(const Case& c) { return evaluate_records(c); }
};

#if TENUON_GPU_DEVICE_COMPILATION
template <typename Forms>
__global__ void evaluate_kernel(const Case* cases, typename Forms::Result* out, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[i] = Forms::run(cases[i]);
    }
}

template <typename Forms>
std::vector<typename Forms::Result> evaluate_on_gpu(const std::vector<Case>& cases) {
    using Result = typename Forms::Result;
    using namespace tenuon::core;
    const Backend gpu = tenuon::test::gpu_backend();
    Stream st(gpu);
    const std::size_t n = cases.size();
    DeviceBuffer<Case> in(n, st, gpu);
    DeviceBuffer<Result> out(n, st, gpu);
    in.copy_from_host(cases.data(), n, st);
    evaluate_kernel<Forms><<<static_cast<unsigned int>((n + 127U) / 128U), 128, 0, st.native_handle()>>>(
        in.data(), out.data(), static_cast<int>(n));
    TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
    st.synchronize();
    std::vector<Result> got(n);
    out.copy_to_host(got.data(), n, st);
    st.synchronize();
    return got;
}
#endif

template <typename Forms>
std::vector<typename Forms::Result> evaluate_on_host(const std::vector<Case>& cases) {
    std::vector<typename Forms::Result> got(cases.size());
    std::transform(cases.begin(), cases.end(), got.begin(), [](const Case& c) { return Forms::run(c); });
    return got;
}

void test_zero_and_subnormal_components() {
    // Verify that ex == 0 (zero, negative zero, and subnormals) never injects the
    // implicit IEEE-754 mantissa bit 0x100000U when 0 < top < 61.
    const double sub = std::numeric_limits<double>::denorm_min();
    const double sub_hi = std::ldexp(1.0, -1023);  // Largest subnormal magnitude order.
    for (const fx::I32 top : {fx::I32{1}, fx::I32{9}, fx::I32{30}, fx::I32{60}}) {
        for (const double x : {0.0, -0.0, sub, -sub, sub_hi, -sub_hi}) {
            TENUON_TEST_CHECK(fx::exponent_field(x) == 0);
            TENUON_TEST_CHECK(fx::to_fixed(x, 0, top) == 0);
            TENUON_TEST_CHECK(fx::to_units(x, 0, top) == 0);
        }
    }
    // Check make_vector when one component is subnormal and another has 0 < ex < 61.
    const double big = std::ldexp(1.0, -1022 + 9);  // exponent field = 10
    const fx::Vector v = fx::make_vector(big, sub_hi, -sub);
    TENUON_TEST_CHECK(v.hi[1] == 0 && v.lo[1] == 0);
    TENUON_TEST_CHECK(v.hi[2] == 0 && v.lo[2] == 0);
    TENUON_TEST_CHECK(v.hi[0] != 0 || v.lo[0] != 0);
}

}  // namespace

int main() {
    test_zero_and_subnormal_components();
    test_elementary_functions();
    test_split_forms();
    test_vector_sum();
    for (const Group& g : kGroups) {
        for (const Shape shape : {Shape::Segment, Shape::RayAdd, Shape::RaySubtract, Shape::Path}) {
            const std::vector<Case> cases = make_cases(g, shape);
            check_cases("host", g, shape, cases, evaluate_on_host<SingleForms>(cases));
            check_records("host records", g, shape, cases, evaluate_on_host<RecordForms>(cases));
#if TENUON_GPU_DEVICE_COMPILATION
            if (tenuon::test::has_gpu()) {
                check_cases(tenuon::test::gpu_label(), g, shape, cases, evaluate_on_gpu<SingleForms>(cases));
                check_records("GPU records", g, shape, cases, evaluate_on_gpu<RecordForms>(cases));
            }
#endif
        }
    }
    const std::vector<Case> exact = make_exact_cases();
    const std::vector<Case> digits = make_digit_cases();
    check_exact_cases(evaluate_on_host<SingleForms>(exact));
    check_exact_records(evaluate_on_host<RecordForms>(exact));
    check_digit_cases(digits, evaluate_on_host<RecordForms>(digits));
#if TENUON_GPU_DEVICE_COMPILATION
    if (tenuon::test::has_gpu()) {
        check_exact_cases(evaluate_on_gpu<SingleForms>(exact));
        check_exact_records(evaluate_on_gpu<RecordForms>(exact));
        check_digit_cases(digits, evaluate_on_gpu<RecordForms>(digits));
    }
#endif
    std::cout << "test_fixed_point: passed\n";
    return 0;
}

#endif  // !defined(__CUDACC__)
