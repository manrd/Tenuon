// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Calls of two line-integral operators for test_dispatch_odr. The host unit and the device unit
// include this header, so both objects have an out-of-line instance of each operator template.

#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include "tenuon/core/config.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/ops/biot_savart.cuh"

namespace {

constexpr tenuon::core::Index kOdrTargets = 300;
constexpr tenuon::core::Index kOdrSources = 700;

/// Views of the operands. The array has the targets, the first nodes, the second nodes and the
/// unit vectors of the rays, with 3 values for each point.
struct OdrOperands {
    tenuon::core::ConstVec3AoS<double> targets;
    tenuon::ops::SegmentSourceView<double> segments;
    tenuon::ops::RaySourceView<double> rays;

    explicit OdrOperands(const double* in) {
        const double* first = in + 3 * kOdrTargets;
        const double* second = first + 3 * kOdrSources;
        targets = {in, kOdrTargets};
        segments = {first, second, nullptr, nullptr, 0.01, kOdrSources};
        rays = {first, second + 3 * kOdrSources, nullptr, nullptr, 0.01, kOdrSources};
    }
};

/// Views of the two sums in one array.
struct OdrResults {
    static constexpr std::size_t kValues = 6U * static_cast<std::size_t>(kOdrTargets);

    tenuon::core::Vec3AoS<double> segment_sum;
    tenuon::core::Vec3AoS<double> ray_sum;

    explicit OdrResults(double* out) {
        segment_sum = {out, kOdrTargets};
        ray_sum = {out + 3 * kOdrTargets, kOdrTargets};
    }
};

std::vector<double> odr_operand_values() {
    std::mt19937_64 engine(11);
    std::uniform_real_distribution<double> value(-2.0, 2.0);
    std::vector<double> points(3U * static_cast<std::size_t>(kOdrTargets + 3 * kOdrSources));
    for (double& p : points) {
        p = value(engine);
    }
    for (std::size_t j = points.size() - 3U * static_cast<std::size_t>(kOdrSources); j < points.size(); j += 3U) {
        const double length = std::sqrt(points[j] * points[j] + points[j + 1U] * points[j + 1U] +
                                        points[j + 2U] * points[j + 2U]);
        for (std::size_t c = 0; c < 3U; ++c) {
            points[j + c] /= length;
        }
    }
    return points;
}

/// Call the operators through volatile pointers. The compiler cannot copy the functions into this
/// function, so the program uses the instance that the linker keeps.
void call_odr_operators(
    const double* in, double* out, tenuon::core::Backend backend, const tenuon::core::Stream& stream) {
    using namespace tenuon::ops;
    using tenuon::core::Backend;
    using tenuon::core::Stream;
    using Targets = tenuon::core::ConstVec3AoS<double>;
    using Sum = tenuon::core::Vec3AoS<double>;
    using Segments = SegmentSourceView<double>;
    using Rays = RaySourceView<double>;
    using SegmentSum =
        void (*)(Targets, Segments, Sum, Regularization, Backend, const Stream&, AccumulateMode, int);
    using RaySum = void (*)(Targets, Rays, Sum, Regularization, Backend, const Stream&, AccumulateMode, int);
    SegmentSum volatile segment_sum = &biot_savart_segment_eval<double>;
    RaySum volatile ray_sum = &biot_savart_ray_eval<double>;

    const OdrOperands operand(in);
    const OdrResults result(out);
    constexpr Regularization kReg = Regularization::FiniteScully;
    segment_sum(operand.targets, operand.segments, result.segment_sum, kReg, backend, stream, AccumulateMode::Auto, 1);
    ray_sum(operand.targets, operand.rays, result.ray_sum, kReg, backend, stream, AccumulateMode::Auto, 1);
}

}  // namespace
