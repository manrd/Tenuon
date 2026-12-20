// Author: Manuel Alejandro Rodriguez Diaz, PhD
// Accuracy gate for clean-room AVX2+FMA3 avx2_log_pd and avx2_atan2_pd (<= 2 ULP).

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>

#ifndef TENUON_HAVE_AVX2_DISPATCH
#define TENUON_HAVE_AVX2_DISPATCH 0
#endif

#if TENUON_HAVE_AVX2_DISPATCH
#include "tenuon/ops/dispatch.hpp"
#include "tenuon/ops/simd_math_avx2.hpp"
#endif

void run_avx512_simd_math_tests();

#define TENUON_TEST_CHECK(cond)                                                 \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__      \
                      << ": " << #cond << "\n";                                 \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

#if TENUON_HAVE_AVX2_DISPATCH
namespace {

std::uint64_t next_u64(std::uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

std::int64_t ordered_int(double v) noexcept {
    const std::int64_t bits = std::bit_cast<std::int64_t>(v);
    return (bits < 0) ? (static_cast<std::int64_t>(0x8000000000000000ULL) - bits) : bits;
}

std::uint64_t ulp_distance(double a, double b) noexcept {
    if (std::isnan(a) && std::isnan(b)) {
        return 0;
    }
    if (a == b) {
        return 0;
    }
    if (!std::isfinite(a) || !std::isfinite(b)) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    const std::int64_t ia = ordered_int(a);
    const std::int64_t ib = ordered_int(b);
    return static_cast<std::uint64_t>((ia > ib) ? (ia - ib) : (ib - ia));
}

void test_log_pd() {
    constexpr std::uint64_t kSamples = 10000000ULL;
    std::uint64_t rng = 0x123456789ABCDEF0ULL;
    std::uint64_t max_ulp = 0;
    alignas(32) double in[4];
    alignas(32) double out[4];

    for (std::uint64_t i = 0; i < kSamples; i += 4) {
        for (int k = 0; k < 4; ++k) {
            const std::uint64_t r = next_u64(rng);
            const std::uint64_t bucket = (i + k) & 7ULL;
            if (bucket < 2ULL) {
                // Near 1.0 (critical cancellation region for edge logs).
                const double u = static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
                in[k] = 0.5 + 1.5 * u;
            } else if (bucket < 5ULL) {
                // Wide positive normal range across 10^-200 .. 10^+200.
                const std::uint64_t exp = 1ULL + (r % 2046ULL);
                const std::uint64_t mant = (r >> 12) & 0x000FFFFFFFFFFFFFULL;
                in[k] = std::bit_cast<double>((exp << 52) | mant);
            } else if (bucket == 5ULL) {
                // Exact powers of two.
                const std::uint64_t exp = 1ULL + (r % 2046ULL);
                in[k] = std::bit_cast<double>(exp << 52);
            } else {
                // Very close to 1.0 (within +-1e-6).
                const double u = static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
                in[k] = 1.0 + (2.0 * u - 1.0) * 1.0e-6;
            }
        }
        _mm256_store_pd(out, tenuon::ops::detail::avx2_log_pd(_mm256_load_pd(in)));
        for (int k = 0; k < 4; ++k) {
            const double ref = std::log(in[k]);
            const std::uint64_t u = ulp_distance(out[k], ref);
            if (u > max_ulp) {
                max_ulp = u;
            }
        }
    }

    // Special IEEE-754 values (subnormals, 0, -0, negative, +Inf, NaN).
    const double specials[] = {
        0.0, -0.0, -1.0,
        std::numeric_limits<double>::denorm_min(),
        std::numeric_limits<double>::min(),
        std::numeric_limits<double>::max(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN(),
    };
    for (std::size_t idx = 0; idx < 8; idx += 4) {
        for (int k = 0; k < 4; ++k) {
            in[k] = specials[idx + k];
        }
        _mm256_store_pd(out, tenuon::ops::detail::avx2_log_pd(_mm256_load_pd(in)));
        for (int k = 0; k < 4; ++k) {
            const double ref = std::log(in[k]);
            if (std::isnan(ref)) {
                TENUON_TEST_CHECK(std::isnan(out[k]));
            } else {
                TENUON_TEST_CHECK(out[k] == ref);
            }
        }
    }

    std::cout << "avx2_log_pd max_ulp = " << max_ulp << "\n";
    TENUON_TEST_CHECK(max_ulp <= 2ULL);
}

void test_log1p_pd() {
    constexpr std::uint64_t kSamples = 10000000ULL;
    std::uint64_t rng = 0xCAFEBABE12345678ULL;
    std::uint64_t max_ulp = 0;
    std::uint64_t max_ulp_small = 0;
    alignas(32) double in[4];
    alignas(32) double out[4];

    for (std::uint64_t i = 0; i < kSamples; i += 4) {
        for (int k = 0; k < 4; ++k) {
            const std::uint64_t r = next_u64(rng);
            const double u = static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
            const std::uint64_t bucket = (i + k) & 7ULL;
            if (bucket < 2ULL) {
                // Inside polynomial range [-0.25, 0.25].
                in[k] = (2.0 * u - 1.0) * 0.25;
            } else if (bucket < 4ULL) {
                // Tiny cancellation-critical range [-1e-8, 1e-8].
                in[k] = (2.0 * u - 1.0) * 1.0e-8;
            } else if (bucket < 6ULL) {
                // Ultra-tiny range [-1e-16, 1e-16].
                in[k] = (2.0 * u - 1.0) * 1.0e-16;
            } else if (bucket == 6ULL) {
                // Transition region near 0.25..10.
                in[k] = -0.99 + 11.0 * u;
            } else {
                // Large positive values.
                in[k] = std::ldexp(1.0 + u, static_cast<int>(r % 400ULL));
            }
        }
        _mm256_store_pd(out, tenuon::ops::detail::avx2_log1p_pd(_mm256_load_pd(in)));
        for (int k = 0; k < 4; ++k) {
            const double ref = std::log1p(in[k]);
            const std::uint64_t u_dist = ulp_distance(out[k], ref);
            if (u_dist > max_ulp) {
                max_ulp = u_dist;
            }
            if (std::abs(in[k]) <= 0.25 && u_dist > max_ulp_small) {
                max_ulp_small = u_dist;
            }
        }
    }

    const double specials[] = {
        0.0, -0.0, -1.0, -2.0,
        std::numeric_limits<double>::denorm_min(),
        std::numeric_limits<double>::max(),
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN(),
    };
    for (std::size_t idx = 0; idx < 8; idx += 4) {
        for (int k = 0; k < 4; ++k) {
            in[k] = specials[idx + k];
        }
        _mm256_store_pd(out, tenuon::ops::detail::avx2_log1p_pd(_mm256_load_pd(in)));
        for (int k = 0; k < 4; ++k) {
            const double ref = std::log1p(in[k]);
            if (std::isnan(ref)) {
                TENUON_TEST_CHECK(std::isnan(out[k]));
            } else {
                TENUON_TEST_CHECK(out[k] == ref);
            }
        }
    }

    std::cout << "avx2_log1p_pd max_ulp = " << max_ulp
              << " (small = " << max_ulp_small << ")\n";
    TENUON_TEST_CHECK(max_ulp <= 2ULL);
    TENUON_TEST_CHECK(max_ulp_small <= 1ULL);
}

void test_atan2_pd() {
    constexpr std::uint64_t kSamples = 10000000ULL;
    std::uint64_t rng = 0x0FEDCBA987654321ULL;
    std::uint64_t max_ulp = 0;
    alignas(32) double yin[4];
    alignas(32) double xin[4];
    alignas(32) double out[4];

    for (std::uint64_t i = 0; i < kSamples; i += 4) {
        for (int k = 0; k < 4; ++k) {
            const std::uint64_t r1 = next_u64(rng);
            const std::uint64_t r2 = next_u64(rng);
            const double s1 = (r1 & 1ULL) ? -1.0 : 1.0;
            const double s2 = (r2 & 1ULL) ? -1.0 : 1.0;
            const std::uint64_t bucket = (i + k) & 7ULL;
            if (bucket < 4ULL) {
                const double a = static_cast<double>(r1 >> 11) * (1.0 / 9007199254740992.0);
                const double b = static_cast<double>(r2 >> 11) * (1.0 / 9007199254740992.0);
                yin[k] = s1 * (a * 100.0 + 1e-12);
                xin[k] = s2 * (b * 100.0 + 1e-12);
            } else if (bucket == 4ULL) {
                // Near breakpoints tan(pi/16), tan(pi/8), tan(3*pi/16), 1.0.
                const double bp[4] = {0.198912367379658, 0.414213562373095, 0.668178637919299, 1.0};
                const double u = static_cast<double>(r2 >> 11) * (1.0 / 9007199254740992.0);
                const double ratio = bp[r1 & 3ULL] + (2.0 * u - 1.0) * 1.0e-5;
                xin[k] = s1 * 3.7;
                yin[k] = s2 * 3.7 * ratio;
            } else {
                // Wide exponent ratios.
                const int e1 = -100 + static_cast<int>(r1 % 200ULL);
                const int e2 = e1 + static_cast<int>(r2 % 60ULL) - 30;
                yin[k] = s1 * std::ldexp(1.0 + static_cast<double>(r1 & 0xFFFFULL) / 65536.0, e1);
                xin[k] = s2 * std::ldexp(1.0 + static_cast<double>(r2 & 0xFFFFULL) / 65536.0, e2);
            }
        }
        _mm256_store_pd(out, tenuon::ops::detail::avx2_atan2_pd(_mm256_load_pd(yin), _mm256_load_pd(xin)));
        for (int k = 0; k < 4; ++k) {
            const double ref = std::atan2(yin[k], xin[k]);
            const std::uint64_t u = ulp_distance(out[k], ref);
            if (u > max_ulp) {
                max_ulp = u;
            }
        }
    }

    const double ys[] = {0.0, -0.0, 1.0, -1.0, std::numeric_limits<double>::infinity(), -1.0, 0.0, std::numeric_limits<double>::quiet_NaN()};
    const double xs[] = {0.0, -0.0, 0.0, -0.0, 1.0, std::numeric_limits<double>::infinity(), -1.0, 1.0};
    for (int base = 0; base < 8; base += 4) {
        for (int k = 0; k < 4; ++k) {
            yin[k] = ys[base + k];
            xin[k] = xs[base + k];
        }
        _mm256_store_pd(out, tenuon::ops::detail::avx2_atan2_pd(_mm256_load_pd(yin), _mm256_load_pd(xin)));
        for (int k = 0; k < 4; ++k) {
            const double ref = std::atan2(yin[k], xin[k]);
            if (std::isnan(ref)) {
                TENUON_TEST_CHECK(std::isnan(out[k]));
            } else {
                TENUON_TEST_CHECK(out[k] == ref);
            }
        }
    }

    std::cout << "avx2_atan2_pd max_ulp = " << max_ulp << "\n";
    TENUON_TEST_CHECK(max_ulp <= 2ULL);
}

}  // namespace
#endif

int main() {
#if TENUON_HAVE_AVX2_DISPATCH
    if (!tenuon::ops::cpu_avx2_enabled()) {
        std::cout << "test_simd_math: skipped (AVX2+FMA3 disabled)\n";
        return 0;
    }
    test_log_pd();
    test_log1p_pd();
    test_atan2_pd();
    if (tenuon::ops::cpu_avx512_enabled()) {
        run_avx512_simd_math_tests();
    } else {
        std::cout << "test_simd_math: skipped AVX-512 checks (AVX-512F/DQ unavailable or disabled)\n";
    }
    std::cout << "test_simd_math: passed\n";
#else
    std::cout << "test_simd_math: skipped (non-x86_64 target)\n";
#endif
    return 0;
}
