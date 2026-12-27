// Author: Manuel Alejandro Rodriguez Diaz, PhD
// Accuracy tests of the float32 pair forms in biot_savart_compact_pair.hpp. The reference uses
// float64. Every check runs on the host. When a GPU is present, a kernel evaluates the same cases,
// and the same limits apply. CUDA builds do not use these forms.
#include <iostream>

#if defined(__CUDACC__)
int main() {
    std::cout << "test_compact_forms: not used on CUDA\n";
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
#include "tenuon/ops/biot_savart_compact_pair.hpp"

#define TENUON_TEST_CHECK(cond)                                                 \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__      \
                      << ": " << #cond << "\n";                                 \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

namespace {

namespace cp = tenuon::ops::compact;
using Vec = tenuon::core::Vec3<double>;
using Vecf = tenuon::core::Vec3<float>;

/// A target with one segment from a to b, or with one ray from a along b.
struct Case {
    Vec target, a, b;
    float strength, rc2, extra;
    bool ray;
};

struct Result {
    Vecf velocity;
    bool rare;
};

/// Pair form with float64 coordinates (Real = double) or with their float32 values.
template <typename Real, typename Extra>
TENUON_HD Result evaluate_pair(const Case& c, const Extra& extra) {
    const auto point = [](const Vec& x) {
        return cp::make_point(tenuon::core::Vec3<Real>{
            static_cast<Real>(x.x), static_cast<Real>(x.y), static_cast<Real>(x.z)});
    };
    const cp::SourceScalars g = {c.strength, c.rc2, true};
    cp::Term v;
    if (c.ray) {
        const Vecf d = {static_cast<float>(c.b.x), static_cast<float>(c.b.y), static_cast<float>(c.b.z)};
        v = cp::ray_term(point(c.target), cp::make_ray_record(point(c.a), d, g), extra);
    } else {
        v = cp::segment_term(point(c.target), cp::make_segment_record(point(c.a), point(c.b), g), extra);
    }
    return {{v.c.x * v.f, v.c.y * v.f, v.c.z * v.f}, v.rare};
}

template <typename Real>
struct PairForm {
    TENUON_HD static Result run(const Case& c) {
        return c.extra != 0.0f ? evaluate_pair<Real>(c, cp::ExtraCore{c.extra})
                               : evaluate_pair<Real>(c, cp::NoExtraCore{});
    }
};

/// Form for several rays from one node. It has no source record, so the strength comes last.
struct SharedRayForm {
    TENUON_HD static Result run(const Case& c) {
        const auto round = [](const Vec& x) {
            return Vecf{static_cast<float>(x.x), static_cast<float>(x.y), static_cast<float>(x.z)};
        };
        const float rc2 = c.rc2 + c.extra;
        const cp::NodeDistance node = cp::node_distance(round(c.target) - round(c.a));
        const cp::Term v = cp::ray_term(cp::ray_end(node, rc2), round(c.b), rc2);
        const float f = v.f * c.strength;
        return {{v.c.x * f, v.c.y * f, v.c.z * f}, v.rare};
    }
};

/// Float64 velocity, and its size without the cancellation in the cross product.
struct Reference {
    Vec velocity;
    double size;
};

Reference reference(const Case& c) {
    using tenuon::core::cross;
    using tenuon::core::dot;
    const double rc2 = static_cast<double>(c.rc2) + static_cast<double>(c.extra);
    const double g = c.strength;
    if (c.ray) {
        const Vec r = c.target - c.a;
        const Vec v = cross(c.b, r);
        const double n = std::sqrt(dot(r, r));
        const double a = dot(c.b, r);
        const double k = g * (a < 0.0 ? n / ((n - a) * (n * n + rc2)) : (n + a) / (n * (dot(v, v) + rc2)));
        return {v * k, std::abs(k) * n};
    }
    const Vec ra = c.target - c.a;
    const Vec rb = c.target - c.b;
    const Vec s = c.b - c.a;
    const double na = std::sqrt(dot(ra, ra));
    const double nb = std::sqrt(dot(rb, rb));
    const Vec r = na < nb ? ra : rb;
    const Vec v = cross(s, r);
    const double along = na < nb ? -dot(s, ra) : dot(s, rb);
    const double o = std::max(along, 0.0);
    const double z = dot(v, v) + o * o;
    const double p = na * nb;
    const double t = std::min(na, nb) * std::min(na, nb) + along;
    const double den = p * (z + rc2 * dot(s, s));
    const double k = g * (na + nb) * (t >= 0.0 ? z / ((p + t) * den) : (p - t) / den);
    return {v * k, std::abs(k) * std::sqrt(dot(s, s) * dot(r, r))};
}

enum class Place { Anywhere, NearNode, NearLine, Far };

struct Group {
    const char* name;
    Place place;
    double length;  // length of the segments
    double offset;  // distance from the origin
    double core;    // largest core radius
};

constexpr Group kGroups[] = {
    {"targets around the source", Place::Anywhere, 0.5, 0.0, 0.1},
    {"no core radius", Place::Anywhere, 0.5, 0.0, 0.0},
    {"long sources", Place::Anywhere, 40.0, 0.0, 0.1},
    {"targets next to a node", Place::NearNode, 0.5, 0.0, 0.1},
    {"targets next to the line", Place::NearLine, 0.5, 0.0, 0.1},
    {"targets far away", Place::Far, 0.01, 0.0, 0.1},
    {"far from the origin", Place::Anywhere, 0.5, 1.0e4, 0.1},
};

std::vector<Case> make_cases(const Group& g, bool ray, bool float_inputs) {
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    const auto vec = [&](double size) { return Vec{size * uni(rng), size * uni(rng), size * uni(rng)}; };
    const auto round = [&](const Vec& x) {
        const auto f = [&](double v) { return float_inputs ? static_cast<double>(static_cast<float>(v)) : v; };
        return Vec{f(x.x), f(x.y), f(x.z)};
    };
    std::vector<Case> cases(20000);
    for (std::size_t i = 0; i < cases.size(); ++i) {
        Case& c = cases[i];
        const Vec a = vec(2.0);
        const Vec d = vec(1.0) + Vec{0.0, 0.0, uni(rng) > 0.0 ? 0.05 : -0.05};
        Vec x = vec(2.0);
        if (g.place == Place::NearNode) {
            x = a + vec(1.0e-3);
        } else if (g.place == Place::NearLine) {
            x = a + d * (g.length * (0.5 + 1.5 * uni(rng))) + vec(1.0e-3);
        } else if (g.place == Place::Far) {
            x = a + vec(10.0);
        }
        const Vec base = {g.offset, -g.offset, g.offset};
        c.target = round(x + base);
        c.a = round(a + base);
        c.b = round(ray ? d * (1.0 / std::sqrt(tenuon::core::dot(d, d))) : a + d * g.length + base);
        c.strength = static_cast<float>(uni(rng) + 1.5);
        const double rc = g.core * uni(rng);
        c.rc2 = static_cast<float>(rc * rc);
        c.extra = (i % 4) == 0 ? 0.01f : 0.0f;
        c.ray = ray;
    }
    return cases;
}

/// Largest error and root mean square of the errors, relative to the size of the velocity.
void check_cases(const char* where, const Group& g, const std::vector<Case>& cases,
                 const std::vector<Result>& got) {
    double worst = 0.0;
    double squares = 0.0;
    std::size_t count = 0;
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const Reference ref = reference(cases[i]);
        if (got[i].rare) {
            TENUON_TEST_CHECK(got[i].velocity.x == 0.0f && got[i].velocity.y == 0.0f && got[i].velocity.z == 0.0f);
            continue;
        }
        const Vec d = Vec{got[i].velocity.x, got[i].velocity.y, got[i].velocity.z} - ref.velocity;
        const double e = std::sqrt(tenuon::core::dot(d, d)) / ref.size;
        worst = std::max(worst, e);
        squares += e * e;
        ++count;
    }
    const double rms = std::sqrt(squares / static_cast<double>(count));
    std::cout << where << ", " << (cases[0].ray ? "rays, " : "segments, ") << g.name << ": rms " << rms
              << ", largest " << worst << "\n";
    TENUON_TEST_CHECK(count == cases.size());
    TENUON_TEST_CHECK(rms < 2.0e-7);
    TENUON_TEST_CHECK(worst < 1.2e-6);
}

/// Pairs that the caller must evaluate with the general forms. far is a distance at which the
/// divisor of the form is out of range.
std::vector<Case> make_rare_cases(const std::vector<bool>& kinds, double far) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<Case> cases;
    for (const bool ray : kinds) {
        const Case c = {{0.3, 0.2, 0.1}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, 1.0f, 0.01f, 0.0f, ray};
        const auto add = [&](auto change) {
            Case x = c;
            change(x);
            cases.push_back(x);
        };
        add([](Case& x) { x.target = x.a; });
        add([](Case& x) { x.target = x.a; x.rc2 = 0.0f; });
        add([](Case& x) { x.target = {0.0, 0.0, 0.5}; x.rc2 = 0.0f; });
        add([=](Case& x) { x.target = {far, 0.0, 0.0}; });
        for (const double v : {nan, inf}) {
            add([=](Case& x) { x.target.y = v; });
            add([=](Case& x) { x.a.z = v; });
            add([=](Case& x) { x.b.x = v; });
        }
        add([=](Case& x) { x.rc2 = static_cast<float>(nan); });
        add([=](Case& x) { x.rc2 = static_cast<float>(inf); });
    }
    return cases;
}

void test_parts_of_numbers() {
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    for (int i = 0; i < 100000; ++i) {
        const double x = std::ldexp(uni(rng), static_cast<int>(60.0 * uni(rng)));
        const cp::FloatPair p = cp::split(x);
        TENUON_TEST_CHECK(std::abs(static_cast<double>(p.hi) + static_cast<double>(p.lo) - x) <=
                          std::ldexp(std::abs(x), -47));
        TENUON_TEST_CHECK(std::abs(static_cast<double>(cp::to_float(x)) - x) <= std::ldexp(std::abs(x), -23));
    }
    const double inf = std::numeric_limits<double>::infinity();
    TENUON_TEST_CHECK(cp::to_float(0.0) == 0.0f && cp::to_float(1.0e-300) == 0.0f);
    TENUON_TEST_CHECK(cp::to_float(inf) == std::numeric_limits<float>::infinity());
    TENUON_TEST_CHECK(cp::to_float(-inf) == -std::numeric_limits<float>::infinity());
    TENUON_TEST_CHECK(std::isnan(cp::to_float(std::numeric_limits<double>::quiet_NaN())));
}

/// Sums of many terms with changes of sign and size.
void test_sum_with_errors() {
    std::mt19937_64 rng(6);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    for (int i = 0; i < 50; ++i) {
        cp::ErrorSum total = cp::ErrorSum::zero();
        double exact = 0.0;
        double size = 0.0;
        for (int k = 0; k < 64; ++k) {
            cp::ErrorSum part = cp::ErrorSum::zero();
            for (int j = 0; j < 500; ++j) {
                const float v = static_cast<float>(std::ldexp(uni(rng), static_cast<int>(8.0 * uni(rng))));
                part.add(v);
                exact += v;
                size += std::abs(v);
            }
            total.add(part);
        }
        TENUON_TEST_CHECK(std::abs(total.value() - exact) < 1.0e-12 * size);
    }
}

#if TENUON_GPU_DEVICE_COMPILATION
template <typename Form>
__global__ void evaluate_kernel(const Case* cases, Result* out, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[i] = Form::run(cases[i]);
    }
}

template <typename Form>
std::vector<Result> evaluate_on_gpu(const std::vector<Case>& cases) {
    using namespace tenuon::core;
    const Backend gpu = tenuon::test::gpu_backend();
    Stream st(gpu);
    const std::size_t n = cases.size();
    DeviceBuffer<Case> in(n, st, gpu);
    DeviceBuffer<Result> out(n, st, gpu);
    in.copy_from_host(cases.data(), n, st);
    evaluate_kernel<Form><<<static_cast<unsigned int>((n + 127U) / 128U), 128, 0, st.native_handle()>>>(
        in.data(), out.data(), static_cast<int>(n));
    TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
    st.synchronize();
    std::vector<Result> got(n);
    out.copy_to_host(got.data(), n, st);
    st.synchronize();
    return got;
}
#endif

template <typename Form>
std::vector<Result> evaluate_on_host(const std::vector<Case>& cases) {
    std::vector<Result> got(cases.size());
    std::transform(cases.begin(), cases.end(), got.begin(), [](const Case& c) { return Form::run(c); });
    return got;
}

/// Accuracy of a form for segments (kinds has false) and rays (kinds has true).
template <typename Form>
void test_pairs(const char* host, [[maybe_unused]] const char* gpu, bool float_inputs,
                const std::vector<bool>& kinds, double far) {
    const auto all_rare = [](const std::vector<Result>& got) {
        return std::all_of(got.begin(), got.end(), [](const Result& r) { return r.rare; });
    };
    for (const Group& g : kGroups) {
        for (const bool ray : kinds) {
            const std::vector<Case> cases = make_cases(g, ray, float_inputs);
            check_cases(host, g, cases, evaluate_on_host<Form>(cases));
#if TENUON_GPU_DEVICE_COMPILATION
            if (tenuon::test::has_gpu()) {
                check_cases(gpu, g, cases, evaluate_on_gpu<Form>(cases));
            }
#endif
        }
    }
    const std::vector<Case> rare = make_rare_cases(kinds, far);
    TENUON_TEST_CHECK(all_rare(evaluate_on_host<Form>(rare)));
#if TENUON_GPU_DEVICE_COMPILATION
    if (tenuon::test::has_gpu()) {
        TENUON_TEST_CHECK(all_rare(evaluate_on_gpu<Form>(rare)));
    }
#endif
}

}  // namespace

int main() {
    test_parts_of_numbers();
    test_sum_with_errors();
    test_pairs<PairForm<float>>("host, float32", "GPU, float32", true, {false, true}, 1.0e14);
    test_pairs<PairForm<double>>("host, float64 coordinates", "GPU, float64 coordinates", false, {false, true},
                                 1.0e14);
    test_pairs<SharedRayForm>("host, shared node", "GPU, shared node", true, {true}, 1.0e20);
    std::cout << "test_compact_forms: passed\n";
    return 0;
}

#endif  // !defined(__CUDACC__)
