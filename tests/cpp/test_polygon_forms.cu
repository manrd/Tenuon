// Author: Manuel Alejandro Rodriguez Diaz, PhD
// Accuracy tests of the compact polygon forms of the ROCm backend (laplace_polygon_panel.hpp),
// of the float64 functions with float32 start values (laplace_gpu_math.hpp), which all Laplace
// operators use, and of the potentials in fixed-point arithmetic (laplace_polygon_fixed.hpp,
// laplace_polygon_fixed_far.hpp).
// Every check runs on the host. When a GPU is present, a kernel evaluates the same functions
// and gets the same checks. The CUDA backend does not use these forms.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "gpu_test_backend.hpp"

#if !defined(__CUDACC__) || defined(__HIP__)

#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/ops/laplace_fixed_math.hpp"
#include "tenuon/ops/laplace_polygon.cuh"
#include "tenuon/ops/laplace_polygon_fixed.hpp"
#include "tenuon/ops/laplace_polygon_fixed_far.hpp"
#include "tenuon/ops/laplace_polygon_panel.hpp"

#define TENUON_TEST_CHECK(cond)                                                 \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__      \
                      << ": " << #cond << "\n";                                 \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

namespace {

namespace td = tenuon::ops::detail;
using Element = tenuon::ops::Polygon3DElement<double>;
using V3 = tenuon::core::Vec3<double>;
using tenuon::ops::FarFieldMode;
using tenuon::ops::PlaneLimit;

// sqrt(a), 1 / sqrt(a), atanh(a / b), angle and 2 pi - angle of (b, a), b / a, ln(a) / 2, 3 / a and a^(-3/2)
constexpr int kFunctions = 9;

/// Value of a function for the arguments a and b, and its validity flag.
TENUON_HD double function_value(int function, double a, double b, bool& ok) {
    ok = true;
    float r32 = 0.0F;
    switch (function) {
        case 0:
            return td::sqrt_seeded_f64(a, r32);
        case 1:
            return td::rsqrt_seeded_f64(a);
        case 2:
            return td::atanh_ratio_f64(a, static_cast<float>(a), b, static_cast<float>(b), ok);
        case 3:
        case 4:
            return td::angle_f64(a, b, function == 4);
        case 5:
            return td::scaled_reciprocal_f64(a, b);
        case 6:
            return td::half_log_f64(a);
        default:
            break;
    }
    double three_inv = 0.0;
    double inv32 = 0.0;
    td::inverse_powers_f64(a, three_inv, inv32);
    return function == 7 ? three_inv : inv32;
}

long double function_reference(int function, long double a, long double b) {
    const long double pi = 3.14159265358979323846264338327950288L;
    switch (function) {
        case 0:
            return std::sqrt(a);
        case 1:
            return 1.0L / std::sqrt(a);
        case 2:
            return 0.5L * std::log1p(2.0L * a / (b - a));
        case 3:
            return std::atan2(a, b);
        case 4:
            return 2.0L * pi - std::atan2(a, b);
        case 5:
            return b / a;
        case 6:
            return 0.5L * std::log(a);
        case 7:
            return 3.0L / a;
        default:
            return 1.0L / (a * std::sqrt(a));
    }
}

struct Arguments {
    std::vector<int> function;
    std::vector<double> a;
    std::vector<double> b;
};

Arguments make_arguments() {
    std::mt19937_64 rng(77U);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    Arguments x;
    auto add = [&](int f, double a, double b) {
        x.function.push_back(f);
        x.a.push_back(a);
        x.b.push_back(b);
    };
    for (int i = 0; i < 20000; ++i) {
        const double wide = std::exp2(80.0 * (uni(rng) - 0.5));
        const double x0 = (i % 2) == 0 ? wide * wide : 1.0 + 3.0 * uni(rng);
        for (const int f : {0, 1, 6, 7, 8}) {
            add(f, x0, 0.0);
        }
        add(5, x0, 2.0 * uni(rng) - 1.0);
        // Ratios near 0, near 1 and between.
        const double s = std::exp2(20.0 * (uni(rng) - 0.5));
        const double u = uni(rng);
        const double ratio =
            (i % 3) == 0 ? u : ((i % 3) == 1 ? 1.0 - 0.0008 / (0.01 + u) : std::exp2(-40.0 * u));
        add(2, s * ratio, s);
        const double y = (i % 4) == 0 ? std::exp2(-40.0 * uni(rng)) : uni(rng);
        const double z = (i % 5) == 0 ? std::exp2(-40.0 * uni(rng)) : uni(rng);
        add(3, s * y, (i % 2) == 0 ? s * z : -s * z);
        add(4, s * y, (i % 2) == 0 ? s * z : -s * z);
    }
    add(2, 0.0, 1.5);
    add(3, 0.0, -2.0);
    return x;
}

/// Condition number of atanh(a / b) for a rounding error of its argument.
double condition_number(double a, double b) {
    if (a <= 0.0) {
        return 1.0;
    }
    const long double q = static_cast<long double>(a) / b;
    return static_cast<double>(q / ((1.0L - q * q) * function_reference(2, a, b)));
}

/// Check the errors in units in the last place of the result. For atanh(a / b) the unit
/// contains the condition number: near a / b = 1 the rounding of an argument to float64
/// changes the result by this number of units. The logarithm has an absolute error, so its
/// unit is at least 2^-52. The limits allow one unit more for the reference when long double
/// has the precision of float64.
void check_functions(
    const Arguments& x, const std::vector<double>& got, const std::vector<int>& ok, const char* where) {
    const double limit[kFunctions] = {2.0, 2.0, 3.0, 3.0, 2.0, 2.0, 8.0, 3.0, 4.0};
    const double extra = std::numeric_limits<long double>::digits > 53 ? 0.0 : 1.0;
    double worst[kFunctions] = {};
    int valid[kFunctions] = {};
    int count[kFunctions] = {};
    for (std::size_t i = 0; i < got.size(); ++i) {
        const int f = x.function[i];
        ++count[f];
        if (ok[i] == 0) {
            TENUON_TEST_CHECK(f == 2 && x.a[i] > 0.999 * x.b[i]);
            continue;
        }
        ++valid[f];
        const long double ref = function_reference(f, x.a[i], x.b[i]);
        const double size = std::max(std::fabs(static_cast<double>(ref)), f == 6 ? 1.0 : 0.0);
        const double ulp = std::nextafter(size, std::numeric_limits<double>::infinity()) - size;
        const double unit = std::max(ulp, 1.0e-36) * (f == 2 ? 1.0 + condition_number(x.a[i], x.b[i]) : 1.0);
        const double err = static_cast<double>(std::fabs(static_cast<long double>(got[i]) - ref));
        worst[f] = std::max(worst[f], err / unit);
    }
    std::cout << "  " << where << " functions, worst errors in units in the last place:";
    for (int f = 0; f < kFunctions; ++f) {
        std::cout << " " << worst[f];
        TENUON_TEST_CHECK(worst[f] <= limit[f] + extra);
        TENUON_TEST_CHECK(valid[f] > (4 * count[f]) / 5);
    }
    std::cout << "\n";
}

constexpr std::uint32_t kMantissas = 1U << 24;  // All float32 numbers from 1 to 4.

/// Largest relative errors, in units of 2^-53, of the reciprocal square root of x and of
/// atan(n / x) with n / x = 1 / 256, for x = float32 number i and the last float64 number
/// before the next float32 number. The start values of both functions depend on the
/// mantissa of x only, so the sweep finds a residual outside of its range.
TENUON_HD void sweep_mantissa(std::uint32_t i, double& root, double& quotient) {
    const double x0 = static_cast<double>(tenuon::ops::detail::f32_of_bits(0x3F800000U + i));
    for (int k = 0; k < 2; ++k) {
        const double x = (k == 0) ? x0 : td::f64_of_bits(td::bits_of_f64(x0) + 0x1FFFFFFFULL);
        const double y = td::rsqrt_seeded_f64(x);
        const double p = y * y;
        const double residual = ::fma(-x, p, 1.0) - x * ::fma(y, y, -p);
        root = ::fmax(root, ::fabs(residual) * 0x1p52);
        // atan(1 / 256) is the sum of these two numbers.
        const double err = (td::odd_series_f64<-1>(x * 0.00390625, x, 0.0) - 0.0039062301319669718) -
                           7.023852623639644e-20;
        quotient = ::fmax(quotient, ::fabs(err) * (0x1p53 * 256.0));
    }
}

void check_sweep(double root, double quotient, const char* where) {
    std::cout << "  " << where << " mantissa sweep, worst errors in units of 2^-53: " << root << " " << quotient
              << "\n";
    TENUON_TEST_CHECK(root <= 3.0);
    TENUON_TEST_CHECK(quotient <= 4.0);
}

// Fixed-point functions: sqrt(a), atanh(b / a), angle of (b, a 2^-fine), a b 2^-64 without and with
// signs, conversion from float64 and conversion to float64.
constexpr int kFixedFunctions = 7;

struct FixedCase {
    int function;
    std::uint32_t fine;
    std::uint64_t a, b;
};

struct FixedValue {
    std::uint64_t value;
    std::uint32_t extra;
    int ok;
};

TENUON_HD FixedValue fixed_value(const FixedCase& c) {
    FixedValue v{0U, 0U, 1};
    bool ok = true;
    td::FixedSum sum;
    switch (c.function) {
        case 0:
            v.value = td::sqrt_fixed(c.a);
            break;
        case 1:
            v.value = static_cast<std::uint64_t>(td::half_log_ratio_fixed(c.a, c.b, ok));
            break;
        case 2:
            v.value = td::angle_fixed(c.a, c.fine, static_cast<std::int64_t>(c.b), v.extra);
            break;
        case 3:
            v.value = td::mul_high_fixed(c.a, c.b);
            break;
        case 4:
            sum.add(td::split_fixed(static_cast<std::int64_t>(c.a)), td::split_fixed(static_cast<std::int64_t>(c.b)));
            v.value = static_cast<std::uint64_t>(sum.value());
            break;
        case 5:
            v.value = static_cast<std::uint64_t>(td::fixed_from_f64(td::f64_of_bits(c.a), 1024U));
            break;
        default:
            v.value = td::bits_of_f64(td::f64_from_signed_fixed(static_cast<std::int64_t>(c.a), -61));
            break;
    }
    v.ok = ok ? 1 : 0;
    return v;
}

std::vector<FixedCase> make_fixed_cases() {
    std::mt19937_64 rng(55U);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<FixedCase> cases;
    const auto fixed = [](double x) { return static_cast<std::uint64_t>(static_cast<std::int64_t>(x)); };
    for (int i = 0; i < 20000; ++i) {
        // Numbers of all sizes, and numbers next to a power of two.
        const double e = 32.0 + 28.0 * uni(rng);
        const std::uint64_t power = 1ULL << static_cast<int>(e);
        cases.push_back({0, 0U, (i % 5) == 0 ? power + (rng() & 3U) : fixed(std::exp2(e)) ^ (rng() & 0xFFFFU), 0U});
        // Ratios from 1 to 1024 and above.
        const double s = 0x1p61 * (0.05 + 1.9 * uni(rng));
        const double q = (i % 3) == 0 ? uni(rng) : ((i % 3) == 1 ? std::exp2(-40.0 * uni(rng)) : 1.0 - 0.06 * uni(rng));
        cases.push_back({1, 0U, fixed(s), fixed(s * q)});
        // Angles in all quadrants with y >= 0, small angles and angles near pi / 2.
        const double r = std::exp2(57.0 + 3.5 * uni(rng));
        const double angle = (i % 4) == 0   ? std::exp2(-20.0 * uni(rng))
                             : (i % 4) == 1 ? 1.5707963267948966 + (uni(rng) - 0.5) * std::exp2(-10.0 * uni(rng))
                                            : 3.1415926 * uni(rng);
        const double y = r * std::sin(angle);
        const int fine = static_cast<int>(std::min(30.0 * uni(rng), 60.5 - std::log2(y)));
        cases.push_back({2, static_cast<std::uint32_t>(std::max(fine, 0)),
                         fixed(y * std::exp2(std::max(fine, 0))), fixed(r * std::cos(angle))});
        const std::uint64_t a = rng();
        const std::uint64_t b = rng();
        cases.push_back({3, 0U, a >> 1, b >> 1});
        cases.push_back({4, 0U, fixed(std::ldexp(static_cast<double>(static_cast<std::int64_t>(a)), -2)) | (a & 0xFFU),
                         fixed(std::ldexp(static_cast<double>(static_cast<std::int64_t>(b)), -2)) | (b & 0xFFU)});
        const double x = (uni(rng) - 0.5) * std::exp2(-30.0 * uni(rng));
        cases.push_back({5, 0U, td::bits_of_f64(x), 0U});
        cases.push_back({6, 0U, a >> (1U + (b & 60U)), 0U});
        cases.push_back({6, 0U, ~(a >> (1U + (b & 60U))), 0U});
    }
    cases.push_back({5, 0U, 0U, 0U});
    return cases;
}

/// Check the absolute errors in units of the last bit, which is 2^-61 for the root, the logarithm
/// and the angle. For the last two functions, the unit contains the error of the last bit of the
/// arguments, and the limit is 4.4e-17. The conversion to float64 is checked in units of 2^-53 of
/// the value.
void check_fixed_functions(
    const std::vector<FixedCase>& cases, const std::vector<FixedValue>& got, const char* where) {
    const double limit[kFixedFunctions] = {2.0, 100.0, 100.0, 3.0, 4.0, 1.0, 1.01};
    // A reference in float64 has 53 significant bits.
    const long double precision = std::ldexp(1.0L, 1 - std::numeric_limits<long double>::digits);
    double worst[kFixedFunctions] = {};
    int valid[kFixedFunctions] = {};
    int count[kFixedFunctions] = {};
    for (std::size_t i = 0; i < got.size(); ++i) {
        const FixedCase& c = cases[i];
        const int f = c.function;
        ++count[f];
        const long double a = static_cast<long double>(c.a);
        const long double b = static_cast<long double>(c.b);
        const long double sb = static_cast<long double>(static_cast<std::int64_t>(c.b));
        if (got[i].ok == 0) {
            TENUON_TEST_CHECK(f == 1 && a + b > 1000.0L * (a - b));
            continue;
        }
        ++valid[f];
        long double value = static_cast<long double>(got[i].value);
        long double ref = 0.0L;
        long double unit = 1.0L;
        switch (f) {
            case 0:
                ref = std::sqrt(a) * 0x1p32L;
                break;
            case 1:
                ref = 0.5L * std::log1p(2.0L * b / (a - b)) * 0x1p61L;
                unit = 1.0L + 0x1p61L / (a - b);
                break;
            case 2: {
                const long double y = std::ldexp(a, -static_cast<int>(c.fine));
                const long double scale = std::ldexp(1.0L, static_cast<int>(got[i].extra));
                TENUON_TEST_CHECK(got[i].extra <= c.fine);
                ref = std::atan2(y, sb) * 0x1p61L * scale;
                unit = 1.0L + 0x1p61L / std::sqrt(y * y + sb * sb);
                break;
            }
            case 3:
                ref = a * b * 0x1p-64L;
                break;
            case 4:
                value = static_cast<long double>(static_cast<std::int64_t>(got[i].value));
                ref = static_cast<long double>(static_cast<std::int64_t>(c.a)) * sb * 0x1p-64L;
                break;
            case 5:
                value = static_cast<long double>(static_cast<std::int64_t>(got[i].value));
                ref = static_cast<long double>(td::f64_of_bits(c.a)) * 0x1p61L;
                break;
            default:
                value = static_cast<long double>(td::f64_of_bits(got[i].value));
                ref = static_cast<long double>(static_cast<std::int64_t>(c.a)) * 0x1p-61L;
                unit = std::fabs(ref) * 0x1p-53L + 0x1p-61L * (c.a == 0U || c.a == ~0ULL ? 1.0L : 0.0L);
                break;
        }
        unit += 2.0L * precision * std::fabs(ref) * (precision > 0x1p-60L ? 1.0L : 0.0L);
        worst[f] = std::max(worst[f], static_cast<double>(std::fabs(value - ref) / unit));
    }
    std::cout << "  " << where << " fixed-point functions, worst errors in units of the last bit:";
    for (int f = 0; f < kFixedFunctions; ++f) {
        std::cout << " " << worst[f];
        TENUON_TEST_CHECK(worst[f] <= limit[f]);
        TENUON_TEST_CHECK(valid[f] > (4 * count[f]) / 5);
    }
    std::cout << "\n";
}

/// Planar polygons: convex, non-convex, a triangle, thin, tilted, small and large ones, a
/// quadrilateral with a very short edge, and one far away from the origin.
std::vector<Element> make_elements() {
    const double quads[9][12] = {
        {0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.9, 0.8, 0.0, 0.1, 0.7, 0.0},
        {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.25, 0.25, 0.0, 0.0, 1.0, 0.0},
        {0.0, 0.0, 0.0, 1.0, 0.2, 0.0, 0.3, 0.9, 0.0, 0.3, 0.9, 0.0},
        {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.05, 0.0, 0.0, 0.05, 0.0},
        {-1.0, -1.0, 0.3, 1.0, -1.0, 0.1, 1.0, 1.0, 0.4, -1.0, 1.0, 0.6},
        {1.0e-3, 2.0e-3, 0.0, 1.5e-3, 2.1e-3, 1.0e-4, 1.4e-3, 2.6e-3, 2.0e-4, 0.9e-3, 2.5e-3, 1.0e-4},
        {900.0, 0.0, 50.0, 900.0, 400.0, 50.0, 500.0, 450.0, 80.0, 450.0, 10.0, 90.0},
        {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0e-3, 0.0, 0.0, 1.0, 0.0},
        {1.0e4, -3.0e3, 500.0, 1.0001e4, -3.0e3, 500.0, 1.0001e4, -2.999e3, 500.0, 1.0e4, -2.999e3, 500.0},
    };
    std::vector<Element> elems(9);
    for (std::size_t k = 0; k < elems.size(); ++k) {
        tenuon::ops::precompute_polygons_3d_from_corners_cpu<double>(quads[k], 1, &elems[k]);
    }
    return elems;
}

struct Pairs {
    std::vector<Element> elems;
    std::vector<int> elem;
    std::vector<V3> target;
};

/// Targets around each polygon: general points, points close to the plane on both sides (the
/// sum of the two half angles is above pi there), and far points.
Pairs make_pairs() {
    std::mt19937_64 rng(99U);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    Pairs p;
    p.elems = make_elements();
    for (std::size_t k = 0; k < p.elems.size(); ++k) {
        const Element& e = p.elems[k];
        for (int i = 0; i < 6000; ++i) {
            const double size = (i % 4 == 3) ? 9.0 : 1.5;
            const double u = size * e.diameter * uni(rng);
            const double v = size * e.diameter * uni(rng);
            double h = size * e.diameter * uni(rng);
            if ((i % 4) == 1) {
                h *= std::exp2(-20.0 * std::fabs(uni(rng)));
            }
            p.elem.push_back(static_cast<int>(k));
            p.target.push_back(e.far_center + e.e1 * u + e.e2 * v + e.normal * h);
        }
    }
    return p;
}

constexpr double kRatio = 5.0;
constexpr int kAll = td::kPanelDouble | td::kPanelSingle | td::kPanelSingleGrad | td::kPanelDoubleGrad;

struct FormResult {
    td::PanelValues value;
    int field;  // 0 = near, 1 = far, 2 = reference function
};

TENUON_HD FormResult evaluate_forms(const Element& e, const V3& xp) {
    FormResult r{};
    const td::PanelRange range = td::make_panel_range(e, kRatio);
    r.field = td::select_panel_field(
        range, static_cast<float>(xp.x), static_cast<float>(xp.y), static_cast<float>(xp.z));
    const bool far = td::is_far_panel(e, xp, kRatio);
    if (r.field == 2) {
        r.field = far ? 1 : 0;
    }
    if ((r.field == 1) != far) {
        r.field = -1;  // The float32 selection must agree with the float64 selection.
        return r;
    }
    if (far) {
        td::FarPanel p{};
        r.field = td::make_far_panel(e, true, p) ? 1 : 2;
        td::eval_far_panel<kAll>(p, xp, r.value);
    } else {
        td::NearPanel p{};
        bool ok = td::make_near_panel(e, p);
        ok = ok & td::eval_near_panel<kAll>(p, xp, r.value);
        r.field = ok ? 0 : 2;
    }
    return r;
}

/// Far-field options for the fixed-point forms.
struct FixedOptions {
    double ratio;
    FarFieldMode mode;
};

/// Potentials in fixed-point arithmetic. The fields 2 (near) and 3 (far) mean that the caller has to
/// use the float64 functions. The number `index` of the pair selects the origin and the scale of the
/// coordinates for the far field. A larger scale represents another target of the block that is
/// far away from the origin.
TENUON_HD FormResult evaluate_fixed(
    const Element& e, const V3& xp, const FixedOptions& opt, int spread, int index) {
    constexpr int kWhat = td::kPanelDouble | td::kPanelSingle;
    FormResult r{};
    if (td::is_far_panel(e, xp, opt.ratio)) {
        const int k = (index / 4) % 8;
        const V3 origin = ((index & 32) != 0) ? V3{0.0, 0.0, 0.0} : e.corners_proj[1];
        const int scale = td::fixed_scale(td::relative_size(xp, origin)) + ((k == 7) ? 12 : (k % 4));
        td::FixedFarSource source{};
        td::FixedFarPanel p{};
        td::make_fixed_far_source(e, opt.mode == FarFieldMode::Quadrupole, origin, source);
        const bool ok = opt.ratio >= td::kMinFixedFarRatio && td::place_fixed_far_panel(source, scale, p) &&
                        td::eval_fixed_far_panel<kWhat>(p, td::fixed_point(xp, origin, scale), r.value);
        r.field = ok ? 1 : 3;
    } else {
        td::FixedPanel p{};
        const bool ok = td::make_fixed_panel(e, spread, p) && td::eval_fixed_panel<kWhat>(p, xp, r.value);
        r.field = ok ? 0 : 2;
    }
    return r;
}

double max_abs(const V3& v) {
    return std::max({std::fabs(v.x), std::fabs(v.y), std::fabs(v.z)});
}

void check_forms(const Pairs& p, const std::vector<FormResult>& got, const char* where) {
    double worst[4] = {};
    int fields[3] = {};
    for (std::size_t i = 0; i < got.size(); ++i) {
        const Element& e = p.elems[static_cast<std::size_t>(p.elem[i])];
        TENUON_TEST_CHECK(got[i].field >= 0);
        ++fields[got[i].field];
        if (got[i].field == 2) {
            continue;
        }
        double phi_d = 0.0;
        double phi_s = 0.0;
        V3 grad_d{};
        V3 grad_s{};
        tenuon::ops::eval_laplace_polygon_all<double>(
            p.target[i], e, 0.0, PlaneLimit::MinusNormal, kRatio, FarFieldMode::Quadrupole,
            phi_d, phi_s, grad_d, grad_s);
        const td::PanelValues& v = got[i].value;
        worst[0] = std::max(worst[0], std::fabs(v.phi_d - phi_d));
        worst[1] = std::max(worst[1], std::fabs(v.phi_s - phi_s) / e.diameter);
        worst[2] = std::max(worst[2], max_abs(v.grad_s - grad_s));
        worst[3] = std::max(worst[3], max_abs(v.grad_d - grad_d) / std::max(max_abs(grad_d), 0.1 / e.diameter));
    }
    std::cout << "  " << where << " forms: near " << fields[0] << ", far " << fields[1] << ", reference " << fields[2]
              << ", worst differences " << worst[0] << " " << worst[1] << " " << worst[2] << " " << worst[3] << "\n";
    TENUON_TEST_CHECK(fields[2] < static_cast<int>(got.size()) / 20);
    TENUON_TEST_CHECK(fields[1] > static_cast<int>(got.size()) / 20);
    for (const double w : worst) {
        TENUON_TEST_CHECK(w <= 2.0e-13);
    }
}

void check_fixed_forms(
    const Pairs& p, const std::vector<FormResult>& got, const FixedOptions& opt, const char* where) {
    double worst[4] = {};
    int fields[4] = {};
    for (std::size_t i = 0; i < got.size(); ++i) {
        const Element& e = p.elems[static_cast<std::size_t>(p.elem[i])];
        const int field = got[i].field;
        ++fields[field];
        if (field > 1) {
            continue;
        }
        double phi_d = 0.0;
        double phi_s = 0.0;
        tenuon::ops::eval_laplace_polygon_potentials<double>(
            p.target[i], e, PlaneLimit::MinusNormal, opt.ratio, opt.mode, phi_d, phi_s);
        // The errors of the far field are relative to the potentials of a point with this area.
        const V3 r = p.target[i] - e.far_center;
        const double size_d = (field == 0) ? 1.0 : e.area / (12.566370614359172 * tenuon::core::dot(r, r));
        const double size_s = (field == 0) ? e.diameter : std::fabs(phi_s);
        const int k = 2 * field;
        worst[k] = std::max(worst[k], std::fabs(got[i].value.phi_d - phi_d) / size_d);
        worst[k + 1] = std::max(worst[k + 1], std::fabs(got[i].value.phi_s - phi_s) / size_s);
    }
    std::cout << "  " << where << " fixed-point forms, ratio " << opt.ratio
              << (opt.mode == FarFieldMode::Monopole ? " (monopole)" : "") << ": near " << fields[0] << ", far "
              << fields[1] << ", float64 " << fields[2] << " and " << fields[3] << ", worst differences " << worst[0]
              << " " << worst[1] << ", " << worst[2] << " " << worst[3] << "\n";
    TENUON_TEST_CHECK(fields[0] > 3 * fields[2]);
    if (opt.ratio < td::kMinFixedFarRatio) {
        TENUON_TEST_CHECK(fields[1] == 0);
    } else if (opt.ratio < 10.0) {
        TENUON_TEST_CHECK(fields[1] > 3 * fields[3]);
    }
    TENUON_TEST_CHECK(worst[0] <= 5.0e-14);
    TENUON_TEST_CHECK(worst[1] <= 1.0e-14);
    TENUON_TEST_CHECK(worst[2] <= 2.0e-15);
    TENUON_TEST_CHECK(worst[3] <= 2.0e-15);
}

/// Far-field ratios with the scale margins 0, 0, 2 and 4 for the near field. The fixed-point far
/// field starts at the ratio 4.
constexpr int kFixedOptionCount = 6;
constexpr FixedOptions kFixedOptions[kFixedOptionCount] = {
    {1.5, FarFieldMode::Quadrupole}, {kRatio, FarFieldMode::Quadrupole}, {20.0, FarFieldMode::Quadrupole},
    {96.0, FarFieldMode::Quadrupole}, {4.0, FarFieldMode::Quadrupole}, {kRatio, FarFieldMode::Monopole}};

void check_spread() {
    const int expected[4] = {0, 0, 2, 4};
    for (int k = 0; k < 4; ++k) {
        TENUON_TEST_CHECK(td::fixed_panel_spread(kFixedOptions[k].ratio) == expected[k]);
    }
    TENUON_TEST_CHECK(td::fixed_panel_spread(100.0) == -1);
    TENUON_TEST_CHECK(td::fixed_panel_spread(std::numeric_limits<double>::infinity()) == -1);
    TENUON_TEST_CHECK(td::fixed_panel_spread(std::numeric_limits<double>::quiet_NaN()) == -1);
}

void check_fixed_far_edge_cases() {
    // Shift clamp when |r| >= 2^32 * D (j >= 33): quadrupole correction must not wrap mod 64.
    {
        const double unit_quad[12] = {
            -0.5, -0.5, 0.0,
             0.5, -0.5, 0.0,
             0.5,  0.5, 0.0,
            -0.5,  0.5, 0.0,
        };
        Element elem{};
        tenuon::ops::precompute_polygons_3d_from_corners_cpu<double>(unit_quad, 1, &elem);
        const V3 xp{std::ldexp(1.0, 33), 0.0, std::ldexp(1.0, 31)};
        const V3 origin{0.0, 0.0, 0.0};
        td::FixedFarSource src{};
        td::make_fixed_far_source(elem, true, origin, src);
        TENUON_TEST_CHECK(src.valid != 0);
        const int scale = td::fixed_scale(td::relative_size(xp, origin));
        td::FixedFarPanel panel{};
        TENUON_TEST_CHECK(td::place_fixed_far_panel(src, scale, panel));
        td::PanelValues got{};
        TENUON_TEST_CHECK((td::eval_fixed_far_panel<td::kPanelDouble | td::kPanelSingle>(
            panel, td::fixed_point(xp, origin, scale), got)));
        double ref_d = 0.0;
        double ref_s = 0.0;
        tenuon::ops::eval_laplace_polygon_potentials<double>(
            xp, elem, PlaneLimit::MinusNormal, 5.0, FarFieldMode::Quadrupole, ref_d, ref_s);
        TENUON_TEST_CHECK(std::fabs(got.phi_s - ref_s) <= 1.0e-13 * std::fabs(ref_s));
        TENUON_TEST_CHECK(std::fabs(got.phi_d - ref_d) <= 1.0e-13 * std::fabs(ref_d));
    }

    // Extreme polygon side lengths L = 1e20 and L = 1e-20 (area outside float32 exponent range).
    for (double side : {1.0e20, 1.0e-20}) {
        const double h = 0.5 * side;
        const double quad[12] = {
            -h, -h, 0.0,
             h, -h, 0.0,
             h,  h, 0.0,
            -h,  h, 0.0,
        };
        Element elem{};
        tenuon::ops::precompute_polygons_3d_from_corners_cpu<double>(quad, 1, &elem);
        const V3 xp{12.0 * side, 3.0 * side, 5.0 * side};
        const V3 origin{0.0, 0.0, 0.0};
        td::FixedFarSource src{};
        td::make_fixed_far_source(elem, true, origin, src);
        TENUON_TEST_CHECK(src.valid != 0);
        const int scale = td::fixed_scale(td::relative_size(xp, origin));
        td::FixedFarPanel panel{};
        TENUON_TEST_CHECK(td::place_fixed_far_panel(src, scale, panel));
        td::PanelValues got{};
        TENUON_TEST_CHECK((td::eval_fixed_far_panel<td::kPanelDouble | td::kPanelSingle>(
            panel, td::fixed_point(xp, origin, scale), got)));
        double ref_d = 0.0;
        double ref_s = 0.0;
        tenuon::ops::eval_laplace_polygon_potentials<double>(
            xp, elem, PlaneLimit::MinusNormal, 5.0, FarFieldMode::Quadrupole, ref_d, ref_s);
        TENUON_TEST_CHECK(std::fabs(got.phi_s - ref_s) <= 1.0e-13 * std::fabs(ref_s));
        TENUON_TEST_CHECK(std::fabs(got.phi_d - ref_d) <= 1.0e-13 * std::fabs(ref_d));
    }

    // Distance range guards in select_panel_field: |r| >= 2^64 and |r| < 2^-63 route to reference (2).
    {
        const double unit_quad[12] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0};
        Element elem{};
        tenuon::ops::precompute_polygons_3d_from_corners_cpu<double>(unit_quad, 1, &elem);
        const td::PanelRange r_unit = td::make_panel_range(elem, 5.0);
        TENUON_TEST_CHECK(td::select_panel_field(r_unit, std::ldexp(1.0F, 64), 0.0F, 0.0F) == 2);

        const double tiny = std::ldexp(1.0, -70);
        const double tiny_quad[12] = {
            0.0, 0.0, 0.0, tiny, 0.0, 0.0, tiny, tiny, 0.0, 0.0, tiny, 0.0,
        };
        Element tiny_elem{};
        tenuon::ops::precompute_polygons_3d_from_corners_cpu<double>(tiny_quad, 1, &tiny_elem);
        const td::PanelRange r_tiny = td::make_panel_range(tiny_elem, 5.0);
        TENUON_TEST_CHECK(td::select_panel_field(r_tiny, std::ldexp(1.0F, -64), 0.0F, 0.0F) == 2);
    }
}

#if TENUON_GPU_DEVICE_COMPILATION

__global__ void fixed_function_kernel(int n, const FixedCase* cases, FixedValue* out) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[i] = fixed_value(cases[i]);
    }
}

__global__ void fixed_form_kernel(
    int n, const Element* elems, const int* elem, const V3* target, FixedOptions opt, int spread, FormResult* out) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[i] = evaluate_fixed(elems[elem[i]], target[i], opt, spread, i);
    }
}

__global__ void function_kernel(int n, const int* function, const double* a, const double* b, double* out, int* ok) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        bool good = false;
        out[i] = function_value(function[i], a[i], b[i], good);
        ok[i] = good ? 1 : 0;
    }
}

/// Every thread tests 256 numbers and stores its two largest errors.
__global__ void sweep_kernel(double* root, double* quotient) {
    const std::uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    double r = 0.0;
    double q = 0.0;
    for (std::uint32_t k = 0; k < 256U; ++k) {
        sweep_mantissa(t * 256U + k, r, q);
    }
    root[t] = r;
    quotient[t] = q;
}

__global__ void form_kernel(int n, const Element* elems, const int* elem, const V3* target, FormResult* out) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[i] = evaluate_forms(elems[elem[i]], target[i]);
    }
}

template <typename T>
tenuon::core::DeviceBuffer<T> upload(const std::vector<T>& host, const tenuon::core::Stream& stream) {
    tenuon::core::DeviceBuffer<T> buffer(host.size(), stream, stream.backend());
    buffer.copy_from_host(host.data(), host.size(), stream);
    return buffer;
}

/// Number of blocks for n work items.
unsigned int block_count(std::size_t n, std::size_t block_size) {
    return static_cast<unsigned int>((n + block_size - 1U) / block_size);
}

void test_on_gpu(const Arguments& x, const Pairs& p) {
    const tenuon::core::Stream stream(tenuon::test::gpu_backend());
    const std::size_t n = x.a.size();
    const auto function = upload(x.function, stream);
    const auto a = upload(x.a, stream);
    const auto b = upload(x.b, stream);
    tenuon::core::DeviceBuffer<double> value(n, stream, stream.backend());
    tenuon::core::DeviceBuffer<int> ok(n, stream, stream.backend());
    function_kernel<<<block_count(n, 128), 128, 0, stream.native_handle()>>>(
        static_cast<int>(n), function.data(), a.data(), b.data(), value.data(), ok.data());
    TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
    std::vector<double> host_value(n);
    std::vector<int> host_ok(n);
    value.copy_to_host(host_value.data(), n, stream);
    ok.copy_to_host(host_ok.data(), n, stream);
    stream.synchronize();
    check_functions(x, host_value, host_ok, tenuon::test::gpu_label());

    const std::size_t threads = kMantissas / 256U;
    tenuon::core::DeviceBuffer<double> root(threads, stream, stream.backend());
    tenuon::core::DeviceBuffer<double> quotient(threads, stream, stream.backend());
    sweep_kernel<<<block_count(threads, 256), 256, 0, stream.native_handle()>>>(root.data(), quotient.data());
    TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
    std::vector<double> host_root(threads);
    std::vector<double> host_quotient(threads);
    root.copy_to_host(host_root.data(), threads, stream);
    quotient.copy_to_host(host_quotient.data(), threads, stream);
    stream.synchronize();
    check_sweep(*std::max_element(host_root.begin(), host_root.end()),
                *std::max_element(host_quotient.begin(), host_quotient.end()), tenuon::test::gpu_label());

    const std::size_t m = p.target.size();
    const auto elems = upload(p.elems, stream);
    const auto elem = upload(p.elem, stream);
    const auto target = upload(p.target, stream);
    tenuon::core::DeviceBuffer<FormResult> result(m, stream, stream.backend());
    form_kernel<<<block_count(m, 64), 64, 0, stream.native_handle()>>>(
        static_cast<int>(m), elems.data(), elem.data(), target.data(), result.data());
    TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
    std::vector<FormResult> host_result(m);
    result.copy_to_host(host_result.data(), m, stream);
    stream.synchronize();
    check_forms(p, host_result, tenuon::test::gpu_label());

    const std::vector<FixedCase> cases = make_fixed_cases();
    const auto fixed_cases = upload(cases, stream);
    tenuon::core::DeviceBuffer<FixedValue> fixed(cases.size(), stream, stream.backend());
    fixed_function_kernel<<<block_count(cases.size(), 128), 128, 0, stream.native_handle()>>>(
        static_cast<int>(cases.size()), fixed_cases.data(), fixed.data());
    TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
    std::vector<FixedValue> host_fixed(cases.size());
    fixed.copy_to_host(host_fixed.data(), cases.size(), stream);
    stream.synchronize();
    check_fixed_functions(cases, host_fixed, tenuon::test::gpu_label());
    for (const FixedOptions& opt : kFixedOptions) {
        fixed_form_kernel<<<block_count(m, 64), 64, 0, stream.native_handle()>>>(
            static_cast<int>(m), elems.data(), elem.data(), target.data(), opt, td::fixed_panel_spread(opt.ratio),
            result.data());
        TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
        result.copy_to_host(host_result.data(), m, stream);
        stream.synchronize();
        check_fixed_forms(p, host_result, opt, tenuon::test::gpu_label());
    }
}

#endif

}  // namespace

int main() {
    std::cout << "Polygon forms\n";
    const Arguments x = make_arguments();
    std::vector<double> value(x.a.size());
    std::vector<int> ok(x.a.size());
    for (std::size_t i = 0; i < x.a.size(); ++i) {
        bool good = false;
        value[i] = function_value(x.function[i], x.a[i], x.b[i], good);
        ok[i] = good ? 1 : 0;
    }
    check_functions(x, value, ok, "host");

    double root = 0.0;
    double quotient = 0.0;
    for (std::uint32_t i = 0; i < kMantissas; i += 41U) {
        sweep_mantissa(i, root, quotient);
    }
    check_sweep(root, quotient, "host");

    const Pairs p = make_pairs();
    std::vector<FormResult> result(p.target.size());
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = evaluate_forms(p.elems[static_cast<std::size_t>(p.elem[i])], p.target[i]);
    }
    check_forms(p, result, "host");

    const std::vector<FixedCase> cases = make_fixed_cases();
    std::vector<FixedValue> fixed(cases.size());
    for (std::size_t i = 0; i < cases.size(); ++i) {
        fixed[i] = fixed_value(cases[i]);
    }
    check_fixed_functions(cases, fixed, "host");
    check_spread();
    check_fixed_far_edge_cases();
    for (const FixedOptions& opt : kFixedOptions) {
        for (std::size_t i = 0; i < result.size(); ++i) {
            result[i] = evaluate_fixed(p.elems[static_cast<std::size_t>(p.elem[i])], p.target[i], opt,
                                       td::fixed_panel_spread(opt.ratio), static_cast<int>(i));
        }
        check_fixed_forms(p, result, opt, "host");
    }
#if TENUON_GPU_DEVICE_COMPILATION
    if (tenuon::test::has_gpu()) {
        test_on_gpu(x, p);
    }
#endif
    std::cout << "All polygon form tests passed\n";
    return 0;
}

#else

int main() {
    std::cout << "The CUDA backend does not use the compact polygon forms\n";
    return 0;
}

#endif
