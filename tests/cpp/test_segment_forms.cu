// Author: Manuel Alejandro Rodriguez Diaz, PhD
// Accuracy tests of the compact 2D segment forms of the ROCm backend
// (laplace_segment_forms.hpp, laplace_segment_forms_f32.hpp, laplace_segment_sum.hpp), and of
// their pair arithmetic (laplace_float_pair.hpp).
// Every check runs on the host. When a GPU is present, a kernel evaluates the same functions
// and gets the same checks. The CUDA backend does not use these forms.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#include "gpu_test_backend.hpp"

#if !defined(__CUDACC__) || defined(__HIP__)

#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/ops/laplace_2d.cuh"
#include "tenuon/ops/laplace_segment_forms.hpp"
#include "tenuon/ops/laplace_segment_forms_f32.hpp"
#include "tenuon/ops/laplace_segment_sum.hpp"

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
using tenuon::ops::StreamBranch2D;

constexpr double kTolerance = 1.0e-12;
constexpr double kDensity[3] = {0.7, -1.3, 0.4};  // Linear (two values) and constant density.

/// Operators in the order of the results: velocity of the linear shape functions (4 values),
/// velocity of the constant one (2), stream function of the linear ones (2), stream function
/// of the constant one for the three branch cuts (3), and the velocity sum (2).
constexpr int kValues = 13;
constexpr int kGroups = 5;
constexpr int kGroupStart[kGroups + 1] = {0, 4, 6, 8, 11, 13};

template <typename Real>
struct Pair {
    Real ax, ay, bx, by, px, py;
};

struct Result {
    double value[kValues];
    int field;       // 0 = near, 1 = far
    unsigned valid;  // Bit k: the form of operator group k is valid.
};

/// All forms of one pair in float64.
TENUON_HD Result evaluate_forms(const Pair<double>& p) {
    Result r{};
    td::SegmentFrame f{};
    if (!td::make_segment_frame(p.ax, p.ay, p.bx, p.by, kTolerance, true, f)) {
        return r;
    }
    const td::Complex32 z = td::segment_offset(f, static_cast<float>(p.px), static_cast<float>(p.py));
    const bool far = z.re * z.re + z.im * z.im > f.limit2;
    r.field = far ? 1 : 0;
    td::SegmentVelocityLinear vl{};
    vl.setup(f);
    double g4[4] = {};
    bool ok = far ? vl.far(f, p.px, p.py, g4) : vl.near(f, p.px, p.py, g4);
    r.valid |= ok ? 1U : 0U;
    for (int k = 0; k < 4; ++k) {
        r.value[k] = g4[k];
    }
    td::SegmentVelocityConst vc{};
    vc.setup(f);
    double g2[2] = {};
    ok = far ? vc.far(f, p.px, p.py, g2) : vc.near(f, p.px, p.py, g2);
    r.valid |= ok ? 2U : 0U;
    r.value[4] = g2[0];
    r.value[5] = g2[1];
    td::SegmentStreamLinear sl{};
    sl.setup(f);
    ok = far ? sl.far(f, p.px, p.py, g2) : sl.near(f, p.px, p.py, g2);
    r.valid |= ok ? 4U : 0U;
    r.value[6] = g2[0];
    r.value[7] = g2[1];
    bool all = true;
    for (int cut = 0; cut < 3; ++cut) {
        // The cut along the global -y direction does not use the tolerance.
        td::SegmentFrame fc{};
        ok = td::make_segment_frame(p.ax, p.ay, p.bx, p.by, cut == 2 ? 0.0 : kTolerance, cut != 2, fc);
        td::SegmentStreamConst sc{};
        sc.setup(fc, p.ax, p.ay, p.bx, p.by, cut, cut != 1);
        double g1[1] = {};
        const bool good = far ? sc.far(fc, p.px, p.py, g1) : sc.near(fc, p.px, p.py, g1);
        all = all & ok & good;
        r.value[8 + cut] = g1[0];
    }
    r.valid |= all ? 8U : 0U;
    td::SegmentSource source{};
    td::make_segment_source(
        p.ax, p.ay, p.bx, p.by, kDensity[0], kDensity[1], kDensity[2], true, kTolerance, true, source);
    td::SegmentSum sum{};
    ok = true;
    if (!far) {
        ok = td::add_segment_near(source, p.px, p.py, sum);
    } else if (z.re * z.re + z.im * z.im > td::kSegmentFarRatio2 * f.limit2) {
        td::add_segment_far<td::SegmentField::Far>(source, p.px, p.py, true, sum);
    } else {
        td::add_segment_far<td::SegmentField::Middle>(source, p.px, p.py, true, sum);
    }
    td::normalize_segment_sum(sum);
    td::finish_segment_sum(sum, g2);
    r.valid |= ok ? 16U : 0U;
    r.value[11] = g2[0];
    r.value[12] = g2[1];
    return r;
}

/// All forms of one pair in float32.
TENUON_HD Result evaluate_forms(const Pair<float>& p) {
    Result r{};
    const float tol = static_cast<float>(kTolerance);
    td::SegmentFrameF32 f{};
    if (!td::make_segment_frame(p.ax, p.ay, p.bx, p.by, tol, true, f)) {
        return r;
    }
    const td::Complex32 z = td::segment_offset(f, p.px, p.py);
    const bool far = z.re * z.re + z.im * z.im > f.limit2;
    r.field = far ? 1 : 0;
    td::SegmentVelocityLinearF32 vl{};
    vl.setup(f);
    float g4[4] = {};
    bool ok = far ? vl.far(f, p.px, p.py, g4) : vl.near(f, p.px, p.py, g4);
    r.valid |= ok ? 1U : 0U;
    for (int k = 0; k < 4; ++k) {
        r.value[k] = static_cast<double>(g4[k]);
    }
    td::SegmentVelocityConstF32 vc{};
    vc.setup(f);
    float g2[2] = {};
    ok = far ? vc.far(f, p.px, p.py, g2) : vc.near(f, p.px, p.py, g2);
    r.valid |= ok ? 2U : 0U;
    r.value[4] = static_cast<double>(g2[0]);
    r.value[5] = static_cast<double>(g2[1]);
    td::SegmentStreamLinearF32 sl{};
    sl.setup(f);
    ok = far ? sl.far(f, p.px, p.py, g2) : sl.near(f, p.px, p.py, g2);
    r.valid |= ok ? 4U : 0U;
    r.value[6] = static_cast<double>(g2[0]);
    r.value[7] = static_cast<double>(g2[1]);
    bool all = true;
    for (int cut = 0; cut < 3; ++cut) {
        td::SegmentFrameF32 fc{};
        ok = td::make_segment_frame(p.ax, p.ay, p.bx, p.by, cut == 2 ? 0.0F : tol, cut != 2, fc);
        td::SegmentStreamConstF32 sc{};
        sc.setup(fc, p.ax, p.ay, p.bx, p.by, cut, cut != 1);
        float g1[1] = {};
        const bool good = far ? sc.far(fc, p.px, p.py, g1) : sc.near(fc, p.px, p.py, g1);
        all = all & ok & good;
        r.value[8 + cut] = static_cast<double>(g1[0]);
    }
    r.valid |= all ? 8U : 0U;
    td::SegmentSourceF32 source{};
    td::make_segment_source(p.ax, p.ay, p.bx, p.by, static_cast<float>(kDensity[0]), static_cast<float>(kDensity[1]),
                            static_cast<float>(kDensity[2]), true, tol, true, source);
    td::SegmentSumF32 sum{};
    ok = true;
    const float r2 = z.re * z.re + z.im * z.im;
    if (!far) {
        ok = td::add_segment_near(source, p.px, p.py, sum);
    } else if (r2 > source.far_limit2) {
        td::add_segment_far(source, z, r2, true, sum);
    } else {
        td::add_segment_middle(source, p.px, p.py, sum);
    }
    td::normalize_segment_sum(sum);
    td::finish_segment_sum(sum, g2);
    r.valid |= ok ? 16U : 0U;
    r.value[11] = static_cast<double>(g2[0]);
    r.value[12] = static_cast<double>(g2[1]);
    return r;
}

/// Reference functions of laplace_2d.cuh in float64.
template <typename Real>
void evaluate_reference(const Pair<Real>& q, double (&v)[kValues]) {
    const Pair<double> p{static_cast<double>(q.ax), static_cast<double>(q.ay), static_cast<double>(q.bx),
                         static_cast<double>(q.by), static_cast<double>(q.px), static_cast<double>(q.py)};
    const auto seg = td::make_segment_2d_geom<double>(p.ax, p.ay, p.bx, p.by);
    td::eval_vel_linear_pair<double>(p.px, p.py, seg, 0.0, v[0], v[1], v[2], v[3], kTolerance);
    td::eval_vel_const_pair<double>(p.px, p.py, seg, 0.0, kTolerance, v[4], v[5]);
    td::eval_stream_linear_pair<double>(p.px, p.py, seg, 0.0, kTolerance, v[6], v[7]);
    for (int cut = 0; cut < 3; ++cut) {
        v[8 + cut] = td::eval_stream_const_pair<double>(
            p.px, p.py, seg, static_cast<StreamBranch2D>(cut), cut != 1, 0.0, kTolerance);
    }
    for (int k = 0; k < 2; ++k) {
        v[11 + k] = kDensity[0] * v[k] + kDensity[1] * v[2 + k] + kDensity[2] * v[4 + k];
    }
}

/// Segments with lengths from 1e-3 to 1 at random positions, and targets with a distance from
/// 0.03 to 3000 segment lengths. Some targets are close to the line of the segment or on it,
/// and some segments are parallel to an axis.
template <typename Real>
std::vector<Pair<Real>> make_pairs(int count) {
    std::mt19937_64 rng(41U);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<Pair<Real>> pairs;
    for (int i = 0; i < count; ++i) {
        const double len = std::pow(10.0, -3.0 * uni(rng));
        const double pi = 3.14159265358979323846;
        const double angle = (i % 7 == 0) ? 0.5 * pi * std::floor(4.0 * uni(rng)) : 2.0 * pi * uni(rng);
        const double ax = 2.0 * uni(rng) - 1.0;
        const double ay = 2.0 * uni(rng) - 1.0;
        const double hx = (i % 7 == 0) ? std::round(std::cos(angle)) : std::cos(angle);
        const double hy = (i % 7 == 0) ? std::round(std::sin(angle)) : std::sin(angle);
        const double rho = len * std::pow(10.0, -1.5 + 5.0 * uni(rng));
        const double dir = (i % 5 == 0) ? 1.0e-3 * (uni(rng) - 0.5) + pi * std::floor(2.0 * uni(rng))
                                        : 2.0 * pi * uni(rng);
        const double u = 0.5 * len + rho * std::cos(dir);
        const double w = (i % 25 == 0) ? 0.0 : rho * std::sin(dir);
        pairs.push_back({static_cast<Real>(ax), static_cast<Real>(ay), static_cast<Real>(ax + len * hx),
                         static_cast<Real>(ay + len * hy), static_cast<Real>(ax + u * hx - w * hy),
                         static_cast<Real>(ay + u * hy + w * hx)});
    }
    return pairs;
}

/// Compare the valid forms with the reference. Velocities have a relative error, and stream
/// functions have an error relative to the segment length. Below a segment, the branch cut
/// makes the stream function depend on the position along the segment, so the rounding of a
/// large distance also changes the value.
template <typename Real>
void check_forms(const std::vector<Pair<Real>>& pairs, const std::vector<Result>& got, const double (&limit)[kGroups],
                 const char* where) {
    double worst[2][kGroups] = {};
    int count[2] = {};
    int rejected[kGroups] = {};
    for (std::size_t i = 0; i < got.size(); ++i) {
        const Pair<Real>& p = pairs[i];
        double ref[kValues] = {};
        evaluate_reference(p, ref);
        const double len = std::hypot(static_cast<double>(p.bx) - static_cast<double>(p.ax),
                                      static_cast<double>(p.by) - static_cast<double>(p.ay));
        const double distance = std::hypot(static_cast<double>(p.px) - static_cast<double>(p.ax),
                                           static_cast<double>(p.py) - static_cast<double>(p.ay));
        const double size = std::max(len, 0.02 * distance);
        ++count[got[i].field];
        for (int g = 0; g < kGroups; ++g) {
            if ((got[i].valid & (1U << g)) == 0U) {
                ++rejected[g];
                continue;
            }
            double scale = (g == 2 || g == 3) ? size : 0.0;
            double err = 0.0;
            for (int k = kGroupStart[g]; k < kGroupStart[g + 1]; ++k) {
                scale = (g == 2 || g == 3) ? scale : std::max(scale, std::fabs(ref[k]));
                err = std::max(err, std::fabs(got[i].value[k] - ref[k]));
            }
            if (g == 4) {
                // The parts of the sum can cancel.
                for (int k = 0; k < 6; ++k) {
                    scale = std::max(scale, 0.4 * std::fabs(ref[k]));
                }
            }
            worst[got[i].field][g] = std::max(worst[got[i].field][g], err / scale);
        }
    }
    std::cout << "  " << where << ": near " << count[0] << ", far " << count[1] << "\n";
    for (int field = 0; field < 2; ++field) {
        std::cout << (field == 0 ? "    near" : "    far ") << " worst errors:";
        for (int g = 0; g < kGroups; ++g) {
            std::cout << " " << worst[field][g];
        }
        std::cout << "\n";
    }
    std::cout << "    pairs for the reference functions:";
    for (int g = 0; g < kGroups; ++g) {
        std::cout << " " << rejected[g];
    }
    std::cout << "\n";
    TENUON_TEST_CHECK(count[0] > static_cast<int>(got.size()) / 5);
    TENUON_TEST_CHECK(count[1] > static_cast<int>(got.size()) / 5);
    for (int g = 0; g < kGroups; ++g) {
        TENUON_TEST_CHECK(worst[0][g] <= limit[g]);
        TENUON_TEST_CHECK(worst[1][g] <= limit[g]);
        // One target in 25 is on the line of the segment.
        TENUON_TEST_CHECK(rejected[g] < static_cast<int>(got.size()) / 12);
    }
}

/// Relative errors of the pair functions for a sum, a product and a round trip.
TENUON_HD double pair_error(double a, double b) {
    const td::FloatPair x = td::pair_from_f64(a);
    const td::FloatPair y = td::pair_from_f64(b);
    double worst = ::fabs(td::f64_from_pair(x) - a) / ::fabs(a);
    worst = ::fmax(worst, ::fabs(td::f64_from_pair(td::pair_mul(x, y)) - a * b) / ::fabs(a * b));
    const double sum = ::fabs(td::f64_from_pair(td::pair_add(x, y)) - (a + b));
    worst = ::fmax(worst, sum / (::fabs(a) + ::fabs(b)));
    return ::fmax(worst, ::fabs(td::f64_from_pair(td::pair_reciprocal(x)) * a - 1.0));
}

struct PairArguments {
    std::vector<double> a;
    std::vector<double> b;
};

PairArguments make_pair_arguments() {
    std::mt19937_64 rng(43U);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    PairArguments x;
    for (int i = 0; i < 20000; ++i) {
        x.a.push_back(uni(rng) * std::exp2(std::floor(20.0 * uni(rng))));
        x.b.push_back((i % 3 == 0) ? -x.a.back() * (1.0 + 0x1p-20 * uni(rng)) : uni(rng));
    }
    return x;
}

void check_pairs(const std::vector<double>& error, const char* where) {
    const double worst = *std::max_element(error.begin(), error.end());
    std::cout << "  " << where << " pair arithmetic, worst relative error: " << worst << "\n";
    TENUON_TEST_CHECK(worst <= 0x1p-44);
}

// The closed form of the reference for a constant density loses precision in the far field,
// which is most of the difference in the second and in the last group.
constexpr double kLimit64[kGroups] = {3.0e-13, 3.0e-12, 2.0e-14, 2.0e-14, 3.0e-12};
constexpr double kLimit32[kGroups] = {5.0e-6, 2.0e-6, 1.0e-6, 1.0e-5, 1.0e-5};

template <typename Real>
std::vector<Result> evaluate_on_host(const std::vector<Pair<Real>>& pairs) {
    std::vector<Result> result(pairs.size());
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        result[i] = evaluate_forms(pairs[i]);
    }
    return result;
}

#if TENUON_GPU_DEVICE_COMPILATION

template <typename Real>
__global__ void form_kernel(int n, const Pair<Real>* pairs, Result* out) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[i] = evaluate_forms(pairs[i]);
    }
}

__global__ void pair_kernel(int n, const double* a, const double* b, double* out) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[i] = pair_error(a[i], b[i]);
    }
}

template <typename T>
tenuon::core::DeviceBuffer<T> upload(const std::vector<T>& host, const tenuon::core::Stream& stream) {
    tenuon::core::DeviceBuffer<T> buffer(host.size(), stream, stream.backend());
    buffer.copy_from_host(host.data(), host.size(), stream);
    return buffer;
}

template <typename T>
std::vector<T> download(const tenuon::core::DeviceBuffer<T>& buffer, const tenuon::core::Stream& stream) {
    std::vector<T> host(buffer.size());
    buffer.copy_to_host(host.data(), host.size(), stream);
    stream.synchronize();
    return host;
}

template <typename Real>
std::vector<Result> evaluate_on_gpu(const std::vector<Pair<Real>>& pairs, const tenuon::core::Stream& stream) {
    const auto device_pairs = upload(pairs, stream);
    tenuon::core::DeviceBuffer<Result> result(pairs.size(), stream, stream.backend());
    const int n = static_cast<int>(pairs.size());
    form_kernel<Real><<<(n + 63) / 64, 64, 0, stream.native_handle()>>>(n, device_pairs.data(), result.data());
    TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
    return download(result, stream);
}

std::vector<double> pair_errors_on_gpu(const PairArguments& x, const tenuon::core::Stream& stream) {
    const auto a = upload(x.a, stream);
    const auto b = upload(x.b, stream);
    tenuon::core::DeviceBuffer<double> error(x.a.size(), stream, stream.backend());
    const int n = static_cast<int>(x.a.size());
    pair_kernel<<<(n + 127) / 128, 128, 0, stream.native_handle()>>>(n, a.data(), b.data(), error.data());
    TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
    return download(error, stream);
}

#endif

}  // namespace

int main() {
    std::cout << "Segment forms\n";
    const PairArguments x = make_pair_arguments();
    std::vector<double> error(x.a.size());
    for (std::size_t i = 0; i < error.size(); ++i) {
        error[i] = pair_error(x.a[i], x.b[i]);
    }
    check_pairs(error, "host");
    const auto pairs64 = make_pairs<double>(60000);
    const auto pairs32 = make_pairs<float>(60000);
    check_forms(pairs64, evaluate_on_host(pairs64), kLimit64, "host float64");
    check_forms(pairs32, evaluate_on_host(pairs32), kLimit32, "host float32");
    {
        td::SegmentFrame frame{};
        TENUON_TEST_CHECK(td::make_segment_frame(0.0, 0.0, 1.0, 0.0, 1.0e-12, true, frame));
        td::SegmentStreamConst form{};
        form.setup(frame, 0.0, 0.0, 1.0, 0.0, static_cast<int>(StreamBranch2D::NegNormal), true);
        double out[1] = {0.0};
        TENUON_TEST_CHECK(!form.far(frame, std::ldexp(1.0, 62), 0.0, out));
        TENUON_TEST_CHECK(!form.far(frame, 0.0, std::ldexp(1.0, 62), out));
    }
#if TENUON_GPU_DEVICE_COMPILATION
    if (tenuon::test::has_gpu()) {
        const tenuon::core::Stream stream(tenuon::test::gpu_backend());
        check_pairs(pair_errors_on_gpu(x, stream), tenuon::test::gpu_label());
        std::cout << "  " << tenuon::test::gpu_label() << "\n";
        check_forms(pairs64, evaluate_on_gpu(pairs64, stream), kLimit64, "GPU float64");
        check_forms(pairs32, evaluate_on_gpu(pairs32, stream), kLimit32, "GPU float32");
    }
#endif
    std::cout << "All segment form tests passed\n";
    return 0;
}

#else

int main() {
    std::cout << "The CUDA backend does not use the compact segment forms\n";
    return 0;
}

#endif
