// Author: Manuel Alejandro Rodriguez Diaz, PhD
// Tests of the dense LU factorization and solve (DenseLU). The matrices need row
// interchanges, and the sizes include all block boundaries of dense_lu_blocked.cuh. A build
// without a GPU solver tests only the error of the stub.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "gpu_test_backend.hpp"
#include "tenuon/core/config.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/ops/dense_lu.hpp"
#include "tenuon/ops/dense_lu_blocked.cuh"

#if defined(TENUON_ENABLE_ROCSOLVER) && (TENUON_ENABLE_ROCSOLVER != 0)
    #include <rocblas/rocblas.h>
#endif

#if (defined(TENUON_ENABLE_CUSOLVER) && (TENUON_ENABLE_CUSOLVER != 0)) || \
    (defined(TENUON_ENABLE_ROCSOLVER) && (TENUON_ENABLE_ROCSOLVER != 0))
    #define TENUON_TEST_HAS_SOLVER 1
#else
    #define TENUON_TEST_HAS_SOLVER 0
#endif

#define TENUON_TEST_CHECK(cond)                                                 \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__      \
                      << ": " << #cond << "\n";                                 \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

namespace {

using tenuon::core::Backend;
using tenuon::core::DeviceBuffer;
using tenuon::core::Index;
using tenuon::core::Layout;
using tenuon::core::MatrixView;
using tenuon::core::Stream;
using tenuon::ops::DenseLU;

#if TENUON_TEST_HAS_SOLVER

/// Matrix kinds of the tests.
enum class Kind {
    Random,    // normal values: interchanges in nearly every column
    Dominant,  // large diagonal: no interchanges
    Reversed,  // large values on the other diagonal: an interchange in every column
    Signs,     // values +1 and -1: many candidates have the same magnitude
};

constexpr double kPad = -77.0;  // value of the memory between the columns

/// Column-major matrix with ld >= rows. The rows from `rows` to ld - 1 have the value kPad.
template <typename Real>
struct HostMatrix {
    int rows = 0;
    int cols = 0;
    int ld = 0;
    std::vector<Real> v;

    HostMatrix(int n_rows, int n_cols, int pad)
        : rows(n_rows), cols(n_cols), ld(n_rows + pad),
          v(static_cast<std::size_t>(ld) * static_cast<std::size_t>(n_cols), static_cast<Real>(kPad)) {}

    Real& at(int i, int j) { return v[static_cast<std::size_t>(j) * static_cast<std::size_t>(ld) + static_cast<std::size_t>(i)]; }
    const Real& at(int i, int j) const {
        return v[static_cast<std::size_t>(j) * static_cast<std::size_t>(ld) + static_cast<std::size_t>(i)];
    }
};

template <typename Real>
HostMatrix<Real> make_matrix(int n, int pad, Kind kind, unsigned int seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    HostMatrix<Real> a(n, n, pad);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const double g = normal(rng);
            double value = g;
            if (kind == Kind::Dominant) {
                value = g / std::sqrt(static_cast<double>(n)) + ((i == j) ? 4.0 : 0.0);
            } else if (kind == Kind::Reversed) {
                value = 0.5 * g / std::sqrt(static_cast<double>(n)) + ((i + j == n - 1) ? 8.0 : 0.0);
            } else if (kind == Kind::Signs) {
                value = (g < 0.0) ? -1.0 : 1.0;
            }
            a.at(i, j) = static_cast<Real>(value);
        }
    }
    return a;
}

template <typename Real>
HostMatrix<Real> make_rhs(int n, int nrhs, int pad, unsigned int seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    HostMatrix<Real> b(n, nrhs, pad);
    for (int j = 0; j < nrhs; ++j) {
        for (int i = 0; i < n; ++i) {
            b.at(i, j) = static_cast<Real>(normal(rng));
        }
    }
    return b;
}

/// Matrix in GPU memory with the same leading dimension as the host matrix.
template <typename Real>
struct GpuMatrix {
    DeviceBuffer<Real> buffer;
    int rows;
    int cols;
    int ld;

    GpuMatrix(const HostMatrix<Real>& h, const Stream& st)
        : buffer(h.v.size(), st, tenuon::test::gpu_backend()), rows(h.rows), cols(h.cols), ld(h.ld) {
        buffer.copy_from_host(h.v.data(), h.v.size(), st);
        st.synchronize();
    }

    [[nodiscard]] MatrixView<Real> view() {
        return {buffer.data(), rows, cols, ld, Layout::ColMajor};
    }

    void to_host(HostMatrix<Real>& h, const Stream& st) const {
        buffer.copy_to_host(h.v.data(), h.v.size(), st);
        st.synchronize();
    }
};

template <typename Real>
bool padding_is_unchanged(const HostMatrix<Real>& h) {
    for (int j = 0; j < h.cols; ++j) {
        for (int i = h.rows; i < h.ld; ++i) {
            if (h.at(i, j) != static_cast<Real>(kPad)) {
                return false;
            }
        }
    }
    return true;
}

/// Largest normwise backward error |b - op(A) x| / (|op(A)| |x| + |b|) of the columns, in
/// units of the machine epsilon.
template <typename Real>
double backward_error(
    const HostMatrix<Real>& a, const HostMatrix<Real>& x, const HostMatrix<Real>& b, bool trans = false) {
    const int n = a.rows;
    std::vector<double> row_sum(static_cast<std::size_t>(n), 0.0);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            row_sum[static_cast<std::size_t>(trans ? j : i)] += std::fabs(static_cast<double>(a.at(i, j)));
        }
    }
    const double norm_a = *std::max_element(row_sum.begin(), row_sum.end());
    double worst = 0.0;
    std::vector<double> r(static_cast<std::size_t>(n));
    for (int c = 0; c < b.cols; ++c) {
        double norm_x = 0.0;
        double norm_b = 0.0;
        for (int i = 0; i < n; ++i) {
            r[static_cast<std::size_t>(i)] = static_cast<double>(b.at(i, c));
            norm_x = std::max(norm_x, std::fabs(static_cast<double>(x.at(i, c))));
            norm_b = std::max(norm_b, std::fabs(static_cast<double>(b.at(i, c))));
        }
        for (int j = 0; j < n; ++j) {
            const double xj = static_cast<double>(x.at(j, c));
            double sum = 0.0;
            for (int i = 0; i < n; ++i) {
                const double v = static_cast<double>(a.at(i, j));
                if (trans) {
                    sum += v * static_cast<double>(x.at(i, c));
                } else {
                    r[static_cast<std::size_t>(i)] -= v * xj;
                }
            }
            if (trans) {
                r[static_cast<std::size_t>(j)] -= sum;
            }
        }
        for (const double v : r) {
            const double e = std::fabs(v) / (norm_a * norm_x + norm_b);
            worst = (e <= worst) ? worst : e;  // keeps a NaN
        }
    }
    return worst / static_cast<double>(std::numeric_limits<Real>::epsilon());
}

/// Factorize and solve through the public class, and check the backward error.
template <typename Real>
double check_solve(DenseLU<Real>& lu, int n, int nrhs, int pad, Kind kind, const Stream& st) {
    const unsigned int seed = 1000U * static_cast<unsigned int>(n) + static_cast<unsigned int>(kind);
    const HostMatrix<Real> a = make_matrix<Real>(n, pad, kind, seed);
    const HostMatrix<Real> b = make_rhs<Real>(n, nrhs, pad, seed + 7U);
    GpuMatrix<Real> ga(a, st);
    GpuMatrix<Real> gb(b, st);
    lu.factorize(ga.view(), st);
    TENUON_TEST_CHECK(lu.is_factorized());
    TENUON_TEST_CHECK(lu.size() == n);
    lu.solve(gb.view(), st);
    HostMatrix<Real> x = b;
    gb.to_host(x, st);
    HostMatrix<Real> factors = a;
    ga.to_host(factors, st);
    TENUON_TEST_CHECK(padding_is_unchanged(x));
    TENUON_TEST_CHECK(padding_is_unchanged(factors));
    const double error = backward_error(a, x, b);
    if (!(error <= 4.0 * std::sqrt(static_cast<double>(n)) + 4.0)) {
        std::cerr << "n = " << n << ", nrhs = " << nrhs << ", kind = " << static_cast<int>(kind)
                  << ": backward error " << error << " eps\n";
        TENUON_TEST_CHECK(false);
    }
    // A second solve with the same factors, for the transpose of the matrix.
    const HostMatrix<Real> b2 = make_rhs<Real>(n, (n % 3) + 1, pad, seed + 8U);
    GpuMatrix<Real> gb2(b2, st);
    lu.solve(gb2.view(), st, /*trans=*/true);
    HostMatrix<Real> x2 = b2;
    gb2.to_host(x2, st);
    TENUON_TEST_CHECK(padding_is_unchanged(x2));
    const double error_trans = backward_error(a, x2, b2, /*trans=*/true);
    if (!(error_trans <= 4.0 * std::sqrt(static_cast<double>(n)) + 4.0)) {
        std::cerr << "n = " << n << ", kind = " << static_cast<int>(kind)
                  << ": backward error of the transpose " << error_trans << " eps\n";
        TENUON_TEST_CHECK(false);
    }
    return std::max(error, error_trans);
}

template <typename Real>
void test_solve_sizes(const char* name) {
    const Stream st(tenuon::test::gpu_backend());
    constexpr int kMax = tenuon::ops::detail::kLuMaxRows<Real>;
    constexpr int kInner = tenuon::ops::detail::kLuInnerRows<Real>;
    std::vector<int> sizes{1, 2, 3, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 40, 47, 63, 64, 65, 100, 127, 129, 160,
                           193, 255, 256, 257, 272, 289, 511, 513, 640, 959, kInner - 1, kInner, kInner + 1};
    if constexpr (kMax > kInner) {
        sizes.insert(sizes.end(), {kInner + 129, kMax - 1, kMax, kMax + 1});
    }
    const int rhs_counts[4] = {1, 3, 6, 40};
    const Kind kinds[4] = {Kind::Random, Kind::Dominant, Kind::Reversed, Kind::Signs};
    DenseLU<Real> lu;
    double worst = 0.0;
    int cases = 0;
    for (std::size_t s = 0; s < sizes.size(); ++s) {
        const int n = sizes[s];
        for (std::size_t k = 0; k < 4U; ++k) {
            // Small matrices of +1 and -1 are often singular.
            if (kinds[k] == Kind::Signs && n < 15) {
                continue;
            }
            // Two kinds with many interchanges are sufficient for very large matrices.
            if (n > kInner + 1 && k % 2U == 1U) {
                continue;
            }
            const int nrhs = rhs_counts[(s + k) % 4U];
            const int pad = ((s + k) % 2U == 0U) ? 0 : 5;
            worst = std::max(worst, check_solve<Real>(lu, n, nrhs, pad, kinds[k], st));
            ++cases;
        }
    }
    // More right-hand sides than blocks that run at the same time.
    worst = std::max(worst, check_solve<Real>(lu, 96, 1003, 3, Kind::Random, st));
    std::cout << "  " << name << ": " << (cases + 1) << " systems up to n = " << (kMax + 1)
              << ", worst backward error " << worst << " eps\n";
}

/// Batches of systems, also with a singular system between the others. The status codes and the
/// solutions of the other systems must not change.
template <typename Real>
void test_batch(const char* name) {
    const Stream st(tenuon::test::gpu_backend());
    constexpr int kMax = tenuon::ops::detail::kLuMaxRows<Real>;
    constexpr int kInner = tenuon::ops::detail::kLuInnerRows<Real>;
    struct Shape {
        int batch;
        int n;
        int nrhs;
    };
    const Shape shapes[] = {{1, 1, 1},   {5, 1, 2},   {300, 7, 1},    {64, 16, 3},        {1, 33, 40},
                            {17, 48, 6}, {8, 257, 6}, {3, 640, 2},    {2, kInner, 1},     {3, kInner + 1, 2},
                            {2, kMax, 1}, {2, kMax + 1, 2}};
    double worst = 0.0;
    for (const Shape& shape : shapes) {
        for (const bool trans : {false, true}) {
            const int n = shape.n;
            const int singular = (shape.batch > 2 && n > 1) ? (shape.batch / 2) : -1;
            const int column = n / 3;
            std::vector<HostMatrix<Real>> a;
            std::vector<HostMatrix<Real>> b;
            HostMatrix<Real> all_a(n, n * shape.batch, 0);
            HostMatrix<Real> all_b(n, shape.nrhs * shape.batch, 0);
            for (int k = 0; k < shape.batch; ++k) {
                const auto seed = static_cast<unsigned int>(100 * n + k);
                a.push_back(make_matrix<Real>(n, 0, (k % 2 == 0) ? Kind::Random : Kind::Reversed, seed));
                b.push_back(make_rhs<Real>(n, shape.nrhs, 0, seed + 1U));
                if (k == singular) {
                    for (int i = 0; i < n; ++i) {
                        a.back().at(i, column) = Real(0);
                    }
                }
                std::copy(a.back().v.begin(), a.back().v.end(),
                          all_a.v.begin() + static_cast<std::ptrdiff_t>(k) * n * n);
                std::copy(b.back().v.begin(), b.back().v.end(),
                          all_b.v.begin() + static_cast<std::ptrdiff_t>(k) * n * shape.nrhs);
            }
            GpuMatrix<Real> ga(all_a, st);
            GpuMatrix<Real> gb(all_b, st);
            DeviceBuffer<int> info(static_cast<std::size_t>(shape.batch), st, tenuon::test::gpu_backend());
            tenuon::ops::dense_lu_batch_solve<Real>(
                shape.batch, n, shape.nrhs, ga.buffer.data(), gb.buffer.data(), info.data(), st, trans);
            gb.to_host(all_b, st);
            std::vector<int> h_info(static_cast<std::size_t>(shape.batch), -1);
            info.copy_to_host(h_info.data(), h_info.size(), st);
            st.synchronize();
            for (int k = 0; k < shape.batch; ++k) {
                const auto item = static_cast<std::size_t>(k);
                if (k == singular) {
                    TENUON_TEST_CHECK(h_info[item] == column + 1);
                    continue;
                }
                TENUON_TEST_CHECK(h_info[item] == 0);
                HostMatrix<Real> x = b[item];
                const auto first = all_b.v.begin() + static_cast<std::ptrdiff_t>(k) * n * shape.nrhs;
                std::copy(first, first + static_cast<std::ptrdiff_t>(n) * shape.nrhs, x.v.begin());
                const double error = backward_error(a[item], x, b[item], trans);
                if (!(error <= 4.0 * std::sqrt(static_cast<double>(n)) + 4.0)) {
                    std::cerr << "batch " << shape.batch << ", n = " << n << ", system " << k << ", trans " << trans
                              << ": backward error " << error << " eps\n";
                    TENUON_TEST_CHECK(false);
                }
                worst = std::max(worst, error);
            }
        }
    }
    std::cout << "  " << name << ": worst backward error " << worst << " eps\n";
}

/// Pivots near the limits of the number range. The scale of the matrix and of the
/// right-hand side does not change the solution, so the check uses the values before the
/// scale. Subnormal numbers have a fixed spacing, which limits the accuracy. The large
/// matrices have no growth in the factors, because the factors must not overflow.
template <typename Real>
void test_pivot_range(const char* name) {
    using Limits = std::numeric_limits<Real>;
    const Stream st(tenuon::test::gpu_backend());
    const double eps = static_cast<double>(Limits::epsilon());
    DenseLU<Real> lu;
    double worst = 0.0;
    const std::pair<int, Kind> cases[] = {{Limits::min_exponent - 9, Kind::Random},
                                          {Limits::min_exponent, Kind::Random},
                                          {Limits::max_exponent - 5, Kind::Reversed}};
    for (const auto& [power, kind] : cases) {
        const int exponent = power;
        const double spacing = std::ldexp(static_cast<double>(Limits::denorm_min()) / eps, -exponent);
        for (const int n : {1, 24, 70, 300}) {
            HostMatrix<Real> a = make_matrix<Real>(n, 1, kind, 31U + static_cast<unsigned int>(n));
            HostMatrix<Real> b = make_rhs<Real>(n, 3, 0, 32U + static_cast<unsigned int>(n));
            HostMatrix<Real> scaled_a = a;
            HostMatrix<Real> scaled_b = b;
            const auto scale = [&](HostMatrix<Real>& scaled, HostMatrix<Real>& original) {
                for (std::size_t i = 0; i < scaled.v.size(); ++i) {
                    scaled.v[i] = std::ldexp(original.v[i], exponent);
                    original.v[i] = std::ldexp(scaled.v[i], -exponent);
                }
            };
            scale(scaled_a, a);
            scale(scaled_b, b);
            GpuMatrix<Real> ga(scaled_a, st);
            GpuMatrix<Real> gb(scaled_b, st);
            lu.factorize(ga.view(), st);
            lu.solve(gb.view(), st);
            HostMatrix<Real> x = b;
            gb.to_host(x, st);
            const double error = backward_error(a, x, b) / std::max(1.0, spacing);
            if (!(error <= 4.0 * std::sqrt(static_cast<double>(n)) + 4.0)) {
                std::cerr << "n = " << n << ", scale 2^" << exponent << ": backward error " << error << "\n";
                TENUON_TEST_CHECK(false);
            }
            worst = std::max(worst, error);
        }
    }
    std::cout << "  " << name << ": worst backward error " << worst << " units\n";
}

/// A zero column gives a zero pivot in the same column. DenseLU must report it, and the
/// object must work for the next matrix.
template <typename Real>
void test_singular() {
    const Stream st(tenuon::test::gpu_backend());
    DenseLU<Real> lu;
    constexpr int kMax = tenuon::ops::detail::kLuMaxRows<Real>;
    constexpr int kInner = tenuon::ops::detail::kLuInnerRows<Real>;
    const std::pair<int, int> cases[] = {{1, 0}, {5, 4}, {40, 0}, {40, 7}, {40, 8}, {70, 31}, {70, 32}, {70, 69},
                                         {300, 157}, {kInner + 40, 5}, {kInner + 40, 130}, {kInner + 40, kInner},
                                         {kMax + 8, 19}};
    for (const auto& [n, column] : cases) {
        HostMatrix<Real> a = make_matrix<Real>(n, 2, Kind::Random, 99U);
        for (int i = 0; i < n; ++i) {
            a.at(i, column) = Real(0);
        }
        GpuMatrix<Real> ga(a, st);
        std::string message;
        try {
            lu.factorize(ga.view(), st);
        } catch (const std::runtime_error& e) {
            message = e.what();
        }
        const std::string index = std::to_string(column + 1);
        if (message.find("U(" + index + "," + index + ")") == std::string::npos) {
            std::cerr << "n = " << n << ", zero column " << column << ": message \"" << message << "\"\n";
            TENUON_TEST_CHECK(false);
        }
        TENUON_TEST_CHECK(!lu.is_factorized());
        TENUON_TEST_CHECK(lu.is_singular());

        // The same matrix without an exception, and with a status that the caller reads later.
        GpuMatrix<Real> gb(a, st);
        lu.factorize(gb.view(), st, /*check_singular=*/false);
        TENUON_TEST_CHECK(lu.is_factorized());
        TENUON_TEST_CHECK(lu.last_info() == column + 1);
        TENUON_TEST_CHECK(lu.is_singular());
        GpuMatrix<Real> gc(a, st);
        lu.factorize(gc.view(), st, /*check_singular=*/true, /*sync_info=*/false);
        TENUON_TEST_CHECK(lu.is_factorized());
        TENUON_TEST_CHECK(lu.last_info() == 0);
        TENUON_TEST_CHECK(!lu.is_singular());
        TENUON_TEST_CHECK(lu.sync_info(st) == column + 1);
        TENUON_TEST_CHECK(lu.last_info() == column + 1);
        TENUON_TEST_CHECK(lu.is_singular());
        (void)check_solve<Real>(lu, 33, 1, 0, Kind::Random, st);
        TENUON_TEST_CHECK(lu.last_info() == 0);
        TENUON_TEST_CHECK(!lu.is_singular());
    }
}

/// Objects that stop before a caller reads their status must not disturb later objects.
template <typename Real>
void test_deferred_status() {
    const Stream st(tenuon::test::gpu_backend());
    const Stream blocking(tenuon::test::gpu_backend(), /*blocking=*/true);
    const HostMatrix<Real> good = make_matrix<Real>(48, 0, Kind::Random, 3U);
    HostMatrix<Real> bad = good;
    for (int i = 0; i < 48; ++i) {
        bad.at(i, 20) = Real(0);
    }
    for (int k = 0; k < 40; ++k) {
        GpuMatrix<Real> g_bad(bad, st);
        GpuMatrix<Real> g_good(good, st);
        {
            DenseLU<Real> forgotten;
            forgotten.factorize(g_bad.view(), st, /*check_singular=*/false, /*sync_info=*/false);
        }
        DenseLU<Real> lu;
        lu.factorize(g_good.view(), (k % 2 == 0) ? st : blocking);
        TENUON_TEST_CHECK(lu.last_info() == 0);
        TENUON_TEST_CHECK(lu.sync_info(st) == 0);
        DenseLU<Real> moved;
        moved = std::move(lu);
        TENUON_TEST_CHECK(moved.is_factorized());
        TENUON_TEST_CHECK(!lu.is_factorized());
#if TENUON_ROCM_DEVICE_COMPILATION
        (void)check_solve<Real>(lu, 17, 1, 0, Kind::Random, blocking);  // reuse the source object
#else
        // On CUDA, the move takes the cuSOLVER handle, and the source object gets no new one.
        (void)check_solve<Real>(moved, 17, 1, 0, Kind::Random, blocking);
#endif
    }
}

/// Mixed precision: float64 accuracy with float32 factors, no change of the matrix, and a
/// solver that moves to another object between the calls.
void test_mixed_precision() {
    const Stream st(tenuon::test::gpu_backend());
    double worst = 0.0;
    int cases = 0;
    DenseLU<double> first;
    for (const int n : {256, 257, 511, 640, 2047, 2049}) {
        for (const Kind kind : {Kind::Dominant, Kind::Reversed}) {
            const unsigned int seed = 77U * static_cast<unsigned int>(n) + static_cast<unsigned int>(kind);
            const int pad = (cases % 2) * 9;
            const HostMatrix<double> a = make_matrix<double>(n, pad, kind, seed);
            GpuMatrix<double> ga(a, st);
            first.set_mixed_precision(true);
            const bool wait = (cases % 3) != 0;
            first.factorize(ga.view(), st, /*check_singular=*/true, /*sync_info=*/wait);
            DenseLU<double> second(std::move(first));
            for (const bool trans : {false, true, false}) {
                const HostMatrix<double> b = make_rhs<double>(n, (cases % 4 == 1) ? 19 : 1 + cases % 7, pad, seed + 1U);
                GpuMatrix<double> gb(b, st);
                second.solve(gb.view(), st, trans);
                HostMatrix<double> x = b;
                gb.to_host(x, st);
                TENUON_TEST_CHECK(padding_is_unchanged(x));
                TENUON_TEST_CHECK(!second.refinement_fallback());
                TENUON_TEST_CHECK(second.last_refinement_iterations() >= 1);
                TENUON_TEST_CHECK(second.last_refinement_iterations() <= 10);
                // The stopping test permits a residual of sqrt(n) eps |A| |x|.
                const double error = backward_error(a, x, b, trans);
                TENUON_TEST_CHECK(error <= std::sqrt(static_cast<double>(n)) + 1.0);
                worst = std::max(worst, error);
                ++cases;
            }
            TENUON_TEST_CHECK(second.last_info() == 0);
            HostMatrix<double> unchanged = a;
            ga.to_host(unchanged, st);
            TENUON_TEST_CHECK(unchanged.v == a.v);
            first = std::move(second);
        }
    }
    std::cout << "  mixed precision: " << cases << " solves, worst backward error " << worst << " eps\n";
}

template <typename Exception, typename Call>
bool throws(Call&& call) {
    try {
        call();
    } catch (const Exception&) {
        return true;
    }
    return false;
}

void test_arguments() {
    const Stream st(tenuon::test::gpu_backend());
    const HostMatrix<double> a = make_matrix<double>(6, 0, Kind::Dominant, 5U);
    GpuMatrix<double> ga(a, st);
    DenseLU<double> lu;
    TENUON_TEST_CHECK(throws<std::logic_error>([&] { lu.solve(ga.view(), st); }));
    MatrixView<double> row_major = ga.view();
    row_major.layout = Layout::RowMajor;
    TENUON_TEST_CHECK(throws<std::invalid_argument>([&] { lu.factorize(row_major, st); }));
    MatrixView<double> not_square = ga.view();
    not_square.cols = 5;
    TENUON_TEST_CHECK(throws<std::invalid_argument>([&] { lu.factorize(not_square, st); }));
    lu.factorize(ga.view(), st);
    TENUON_TEST_CHECK(throws<std::invalid_argument>([&] { lu.solve(row_major, st); }));
#if !defined(TENUON_ENABLE_CUSOLVER) || (TENUON_ENABLE_CUSOLVER == 0)
    MatrixView<double> small_ld = ga.view();
    small_ld.ld = 5;
    TENUON_TEST_CHECK(throws<std::invalid_argument>([&] { lu.solve(small_ld, st); }));
    DenseLU<double> second;
    TENUON_TEST_CHECK(throws<std::invalid_argument>([&] { second.factorize(small_ld, st); }));
#endif
    MatrixView<double> short_rhs = ga.view();
    short_rhs.rows = 5;
    TENUON_TEST_CHECK(throws<std::invalid_argument>([&] { lu.solve(short_rhs, st); }));

    // A moved object keeps the factors, and the source can be used again.
    const HostMatrix<double> b = make_rhs<double>(6, 1, 0, 6U);
    GpuMatrix<double> gb(b, st);
    DenseLU<double> other(std::move(lu));
    TENUON_TEST_CHECK(other.is_factorized());
    other.solve(gb.view(), st);
    HostMatrix<double> x = b;
    gb.to_host(x, st);
    TENUON_TEST_CHECK(backward_error(a, x, b) <= 16.0);
}

#if TENUON_ROCM_DEVICE_COMPILATION

/// Check P A = L U, the size of the multipliers and the interchanges of the blocked
/// kernels. The check multiplies with random vectors, so the host cost is O(n^2).
template <typename Real>
void test_factors(const char* name) {
    namespace td = tenuon::ops::detail;
    const Stream st(tenuon::test::gpu_backend());
    const double eps = static_cast<double>(std::numeric_limits<Real>::epsilon());
    double worst = 0.0;
    double largest_multiplier = 0.0;
    rocblas_handle handle = nullptr;
    TENUON_TEST_CHECK(rocblas_create_handle(&handle) == rocblas_status_success);
    TENUON_TEST_CHECK(rocblas_set_stream(handle, st.native_handle()) == rocblas_status_success);
    for (const int n : {1, 5, 16, 31, 33, 80, 200, 257, 500, 777, td::kLuInnerRows<Real>,
                        td::kLuMaxRows<Real> - 300, td::kLuMaxRows<Real>}) {
        for (const Kind kind : {Kind::Random, Kind::Reversed}) {
            const HostMatrix<Real> a = make_matrix<Real>(n, 3, kind, 17U + static_cast<unsigned int>(n));
            GpuMatrix<Real> ga(a, st);
            const std::size_t count = static_cast<std::size_t>(n);
            DeviceBuffer<int> ipiv(count, st, tenuon::test::gpu_backend());
            DeviceBuffer<int> info(1U, st, tenuon::test::gpu_backend());
            DeviceBuffer<int> work(td::lu_workspace_ints(n), st, tenuon::test::gpu_backend());
            const auto multiply = [&](int m, int k, const Real* left, const Real* right, Real* result) {
                const Real minus_one = Real(-1);
                const Real one = Real(1);
                constexpr rocblas_operation none = rocblas_operation_none;
                if constexpr (std::is_same_v<Real, float>) {
                    TENUON_TEST_CHECK(
                        rocblas_sgemm(handle, none, none, m, m, k, &minus_one, left, ga.ld, right, ga.ld, &one, result,
                                      ga.ld) == rocblas_status_success);
                } else {
                    TENUON_TEST_CHECK(
                        rocblas_dgemm(handle, none, none, m, m, k, &minus_one, left, ga.ld, right, ga.ld, &one, result,
                                      ga.ld) == rocblas_status_success);
                }
            };
            td::lu_factorize_blocked<Real>(
                ga.buffer.data(), ga.ld, n, ipiv.data(), work.data(), info.data(), multiply, st);
            HostMatrix<Real> f = a;
            ga.to_host(f, st);
            std::vector<int> h_ipiv(count);
            std::vector<int> h_perm(count);
            int h_info = -1;
            ipiv.copy_to_host(h_ipiv.data(), count, st);
            work.copy_to_host(h_perm.data(), count, st);
            info.copy_to_host(&h_info, 1U, st);
            st.synchronize();
            TENUON_TEST_CHECK(h_info == 0);

            // The interchanges in sequence give the row permutation.
            std::vector<int> order(count);
            for (int i = 0; i < n; ++i) {
                order[static_cast<std::size_t>(i)] = i;
            }
            for (int i = 0; i < n; ++i) {
                const int p = h_ipiv[static_cast<std::size_t>(i)] - 1;
                TENUON_TEST_CHECK(p >= i && p < n);
                std::swap(order[static_cast<std::size_t>(i)], order[static_cast<std::size_t>(p)]);
            }
            TENUON_TEST_CHECK(order == h_perm);

            double norm_a = 0.0;
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    norm_a = std::max(norm_a, std::fabs(static_cast<double>(a.at(i, j))));
                    if (i > j) {
                        largest_multiplier = std::max(largest_multiplier, std::fabs(static_cast<double>(f.at(i, j))));
                    }
                }
            }
            std::mt19937_64 rng(3U);
            std::uniform_real_distribution<double> uni(-1.0, 1.0);
            std::vector<double> z(count);
            std::vector<double> az(count, 0.0);
            std::vector<double> uz(count, 0.0);
            std::vector<double> luz(count, 0.0);
            for (double& v : z) {
                v = uni(rng);
            }
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    az[static_cast<std::size_t>(i)] += static_cast<double>(a.at(i, j)) * z[static_cast<std::size_t>(j)];
                    if (i <= j) {
                        uz[static_cast<std::size_t>(i)] += static_cast<double>(f.at(i, j)) * z[static_cast<std::size_t>(j)];
                    }
                }
            }
            for (int j = 0; j < n; ++j) {
                luz[static_cast<std::size_t>(j)] += uz[static_cast<std::size_t>(j)];
                for (int i = j + 1; i < n; ++i) {
                    luz[static_cast<std::size_t>(i)] += static_cast<double>(f.at(i, j)) * uz[static_cast<std::size_t>(j)];
                }
            }
            for (int i = 0; i < n; ++i) {
                const double e = std::fabs(luz[static_cast<std::size_t>(i)] -
                                           az[static_cast<std::size_t>(h_perm[static_cast<std::size_t>(i)])]);
                worst = std::max(worst, e / (eps * norm_a * static_cast<double>(n)));
            }
        }
    }
    std::cout << "  " << name << ": worst |P A - L U| " << worst << " n eps |A|, largest multiplier - 1 = "
              << (largest_multiplier - 1.0) << "\n";
    TENUON_TEST_CHECK(worst <= 4.0);
    TENUON_TEST_CHECK(largest_multiplier <= 1.0 + 4.0 * eps + 1.0e-11);
    TENUON_TEST_CHECK(rocblas_destroy_handle(handle) == rocblas_status_success);
}

#endif  // TENUON_ROCM_DEVICE_COMPILATION

#endif  // TENUON_TEST_HAS_SOLVER

/// Without a GPU solver, the class must throw a clear error.
void test_stub() {
#if !TENUON_TEST_HAS_SOLVER
    const Stream st(Backend::Cpu);
    std::vector<double> values(4U, 1.0);
    DenseLU<double> lu;
    TENUON_TEST_CHECK(!lu.is_factorized());
    bool thrown = false;
    try {
        lu.factorize({values.data(), 2, 2, 2, Layout::ColMajor}, st);
    } catch (const std::runtime_error&) {
        thrown = true;
    }
    TENUON_TEST_CHECK(thrown);
#endif
}

}  // namespace

int main() {
    std::cout << "test_dense_lu (GPU backend: " << tenuon::test::gpu_label() << ")\n";
    try {
        test_stub();
#if TENUON_TEST_HAS_SOLVER
        if (tenuon::test::has_gpu()) {
#if TENUON_ROCM_DEVICE_COMPILATION
            test_factors<double>("float64 factors");
            test_factors<float>("float32 factors");
            // cuSOLVER gives NaN for a subnormal pivot, so this test is for the ROCm kernels only.
            test_pivot_range<double>("float64 pivots near the range limits");
            test_pivot_range<float>("float32 pivots near the range limits");
#endif
            test_solve_sizes<double>("float64 solve");
            test_solve_sizes<float>("float32 solve");
            test_batch<double>("float64 batches");
            test_batch<float>("float32 batches");
            test_singular<double>();
            test_singular<float>();
            test_deferred_status<double>();
            test_deferred_status<float>();
            test_mixed_precision();
            test_arguments();
        }
#endif
    } catch (const std::exception& e) {
        // Windows prints no text for an exception that leaves main().
        std::cerr << "test_dense_lu: exception: " << e.what() << "\n";
        return 1;
    }
    std::cout << "test_dense_lu passed\n";
    return 0;
}
