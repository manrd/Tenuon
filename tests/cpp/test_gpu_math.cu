// Author: Manuel Alejandro Rodriguez Diaz, PhD
// Accuracy tests of the float64 elementary functions for GPU kernels (gpu_math.hpp).
// Every check runs on the host. When a GPU is present, the same functions run in a kernel
// and give the same accuracy.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "gpu_test_backend.hpp"
#include "tenuon/core/config.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/ops/gpu_math.hpp"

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

constexpr double kPi = 3.14159265358979323846;

double ulp_error(double got, double ref) {
    if (got == ref) {
        return 0.0;
    }
    const double a = std::fabs(ref);
    const double ulp = std::nextafter(a, std::numeric_limits<double>::infinity()) - a;
    return std::fabs(got - ref) / ulp;
}

/// Argument pairs: function 0 = 1 / v, 1 = ln(n / d), 2 = atan2(y, x), 3 = sqrt(v) and
/// 4 = 1 / sqrt(v). Functions of one argument use the second value of a pair.
constexpr int kFunctions = 5;

struct Pairs {
    std::vector<double> a;
    std::vector<double> b;
};

Pairs make_pairs(int function) {
    std::mt19937_64 rng(1234U + static_cast<unsigned int>(function));
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    Pairs p;
    auto add = [&](double x, double y) {
        p.a.push_back(x);
        p.b.push_back(y);
    };
    constexpr int kCount = 20000;
    for (int i = 0; i < kCount; ++i) {
        const double scale = std::exp2(200.0 * uni(rng));
        const double r = std::exp2(((i % 3) == 0) ? (40.0 * uni(rng)) : (2.0 * uni(rng)));
        if (function == 0 || function >= 3) {
            add(0.0, scale * (1.5 + uni(rng) * 0.5));
        } else if (function == 1) {
            // Every fourth ratio is close to one: the logarithm is then small.
            const double close = 1.0 + std::exp2(-10.0 - 40.0 * std::fabs(uni(rng))) * uni(rng);
            const double d = scale * (1.5 + uni(rng) * 0.4);
            add(((i % 4) == 0) ? (d * close) : (d * r), d);
        } else {
            const double angle = kPi * uni(rng);
            const double radius = scale * (1.0 + 0.5 * uni(rng));
            if ((i % 3) == 0) {
                add(((i % 2) == 0 ? 1.0 : -1.0) * radius * r, ((i % 4) < 2 ? 1.0 : -1.0) * radius);
            } else {
                add(radius * std::sin(angle), radius * std::cos(angle));
            }
        }
    }
    if (function == 1) {
        add(1.0, 1.0);
        add(8.0, 1.0);
        add(4.0, 4.0e-320);  // subnormal denominator (target very close to an edge line)
        add(3.0e-200, 3.0e200);
    }
    if (function == 2) {
        for (const double y : {0.0, -0.0, 1.0, -1.0}) {
            for (const double x : {1.0, -1.0, 0.0, -0.0}) {
                if (y != 0.0 || x != 0.0) {
                    add(y, x);
                }
            }
        }
    }
    return p;
}

double reference(int function, double a, double b) {
    if (function == 0) {
        return 1.0 / b;
    }
    if (function >= 3) {
        return (function == 3) ? std::sqrt(b) : (1.0 / std::sqrt(b));
    }
    if (function == 1) {
        const double t = (a - b) / (a + b);
        // atanh keeps the relative accuracy for ratios near one.
        return (std::fabs(t) < 0.4) ? (2.0 * std::atanh(t)) : (std::log(a) - std::log(b));
    }
    return std::atan2(a, b);
}

TENUON_HD double evaluate(int function, double a, double b) {
    if (function == 0) {
        return td::reciprocal_f64(b);
    }
    if (function >= 3) {
        return (function == 3) ? td::sqrt_pos_f64(b) : td::rsqrt_pos_f64(b);
    }
    return (function == 1) ? td::log_ratio_f64(a, b) : td::atan2_f64(a, b);
}

void check_functions(const char* where, int function, const Pairs& p, const std::vector<double>& got) {
    // Limits include the error of the reference itself (about one or two units).
    const double limit[kFunctions] = {1.0, 6.0, 4.0, 1.0, 2.0};
    double worst = 0.0;
    for (std::size_t i = 0; i < p.a.size(); ++i) {
        const double ref = reference(function, p.a[i], p.b[i]);
        // For ln, differences of two large logarithms have an absolute error.
        const double extra = (function == 1)
            ? 2.3e-16 * (std::fabs(std::log(p.a[i])) + std::fabs(std::log(p.b[i]))) : 0.0;
        const double err = (std::fabs(got[i] - ref) <= ((std::fabs(ref) > 0.8) ? extra : 0.0))
            ? 0.0 : ulp_error(got[i], ref);
        worst = std::max(worst, err);
        TENUON_TEST_CHECK(std::isfinite(got[i]));
        TENUON_TEST_CHECK(std::signbit(got[i]) == std::signbit(ref) || got[i] == ref);
    }
    std::cout << "  " << where << " function " << function << ": worst error " << worst << " ulp\n";
    TENUON_TEST_CHECK(worst <= limit[function]);
}

#if TENUON_GPU_DEVICE_COMPILATION
__global__ void evaluate_kernel(int function, const double* a, const double* b, double* out, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[i] = evaluate(function, a[i], b[i]);
    }
}

void test_functions_on_gpu() {
    using namespace tenuon::core;
    const Backend gpu = tenuon::test::gpu_backend();
    Stream st(gpu);
    for (int function = 0; function < kFunctions; ++function) {
        const Pairs p = make_pairs(function);
        const std::size_t n = p.a.size();
        DeviceBuffer<double> da(n, st, gpu);
        DeviceBuffer<double> db(n, st, gpu);
        DeviceBuffer<double> dout(n, st, gpu);
        da.copy_from_host(p.a.data(), n, st);
        db.copy_from_host(p.b.data(), n, st);
        evaluate_kernel<<<static_cast<unsigned int>((n + 127U) / 128U), 128, 0, st.native_handle()>>>(
            function, da.data(), db.data(), dout.data(), static_cast<int>(n));
        TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
        st.synchronize();
        std::vector<double> got(n);
        dout.copy_to_host(got.data(), n, st);
        st.synchronize();
        check_functions(tenuon::test::gpu_label(), function, p, got);
    }
}
#endif

}  // namespace

int main() {
    for (int function = 0; function < kFunctions; ++function) {
        const Pairs p = make_pairs(function);
        std::vector<double> got(p.a.size());
        for (std::size_t i = 0; i < got.size(); ++i) {
            got[i] = evaluate(function, p.a[i], p.b[i]);
        }
        check_functions("host", function, p, got);
    }
#if TENUON_GPU_DEVICE_COMPILATION
    if (tenuon::test::has_gpu()) {
        test_functions_on_gpu();
    }
#endif
    std::cout << "test_gpu_math: passed\n";
    return 0;
}
