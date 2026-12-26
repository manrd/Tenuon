// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// ROCm kernels of the 2D segment operators.
//
// One thread holds one segment in registers and evaluates it for a group of targets. The
// kernel first selects the field of every pair of the group in float32 and stores the
// result in bit masks. Then each thread evaluates its near pairs, its far pairs and the few
// pairs for the reference functions in separate loops. So the threads of a wave execute the
// same field most of the time, and all of them do useful work.
//
// The velocity evaluation shares the setup of a segment between many targets, and it holds the
// sum of a target in registers. There are two versions:
//   - Small numbers of pairs: the threads of a block store a tile of segments in shared memory.
//   - Large numbers of pairs: a first kernel stores the data of all segments in the device
//     memory. The threads of a wave then evaluate the same segment for different targets.
//     So the data of the segment are in scalar registers, and one load serves the wave.
//
// The mirror image about y = 0 is a second segment with the end points (ax, -ay) and
// (bx, -by). A second pass of the same loops adds its values.
//
// laplace_2d.cuh includes this file after the reference functions.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "tenuon/core/scratch_arena.hpp"
#include "tenuon/ops/laplace_gpu_launch.hpp"
#include "tenuon/ops/laplace_segment_forms.hpp"
#include "tenuon/ops/laplace_segment_forms_f32.hpp"
#include "tenuon/ops/laplace_segment_sum.hpp"

namespace tenuon::ops::detail {

/// Options of the 2D segment evaluation.
template <typename Real>
struct SegmentOptions {
    Real mirror_linear;  // Weight of the mirror image. Matrices use the first weight only.
    Real mirror_const;
    Real clean_eta_tol;
    StreamBranch2D branch;
    bool include_theta;
};

/// End points of the segments, (x, y) for each point.
template <typename Real>
struct SegmentPoints {
    const Real* TENUON_RESTRICT start;
    const Real* TENUON_RESTRICT end;
    tenuon::core::Index size;
};

/// One segment of a pass: the segment itself or its mirror image.
template <typename Real>
struct SegmentImage {
    Real ax, ay, bx, by;
    bool mirrored;

    /// Geometry for the reference functions. The image uses the geometry of the segment, so
    /// that the values are the same as those of the reference.
    [[nodiscard]] __device__ __forceinline__ Segment2DGeom<Real> geometry() const noexcept {
        Segment2DGeom<Real> g =
            make_segment_2d_geom<Real>(ax, mirrored ? -ay : ay, bx, mirrored ? -by : by);
        if (mirrored) {
            g.sy = -g.sy;
            g.ty = -g.ty;
            g.theta = -g.theta;
        }
        return g;
    }
};

/// Target in shared memory.
template <typename Real>
struct SegmentTarget {
    Real x, y;
};

template <>
struct SegmentTarget<double> {
    double x, y;
    float xf, yf;
};

[[nodiscard]] __device__ __forceinline__ SegmentTarget<double> make_segment_target(double x, double y) noexcept {
    return {x, y, static_cast<float>(x), static_cast<float>(y)};
}

[[nodiscard]] __device__ __forceinline__ SegmentTarget<float> make_segment_target(float x, float y) noexcept {
    return {x, y};
}

[[nodiscard]] __device__ __forceinline__ Complex32 segment_offset(
    const SegmentFrame& f, const SegmentTarget<double>& p) noexcept {
    return segment_offset(f, p.xf, p.yf);
}

[[nodiscard]] __device__ __forceinline__ Complex32 segment_offset(
    const SegmentFrameF32& f, const SegmentTarget<float>& p) noexcept {
    return segment_offset(f, p.x, p.y);
}

template <typename Real>
using SegmentFrameOf = std::conditional_t<std::is_same_v<Real, double>, SegmentFrame, SegmentFrameF32>;

template <typename Real, class Form64, class Form32>
using SegmentFormOf = std::conditional_t<std::is_same_v<Real, double>, Form64, Form32>;

/// Operators of the matrix kernel. kOutputs is the number of matrices, and kRows is the number
/// of rows for each target (the components of a velocity). A negative tolerance means that
/// the normal coordinate is not cleaned. kMaxGroup is the largest number of targets for a
/// thread: the memory limits the time of the float32 kernels, and small groups write to
/// fewer rows of the matrix at the same time.

/// Stream function of the linear shape functions.
template <typename Real_>
struct SegmentStreamLinearOp {
    using Real = Real_;
    using Form = SegmentFormOf<Real, SegmentStreamLinear, SegmentStreamLinearF32>;
    static constexpr int kOutputs = 2;
    static constexpr int kRows = 1;
    static constexpr int kMaxGroup = std::is_same_v<Real, double> ? 64 : 4;

    [[nodiscard]] static __device__ __forceinline__ Real tolerance(
        const SegmentOptions<Real>& opt, bool mirrored) noexcept {
        return mirrored ? Real(-1) : opt.clean_eta_tol;
    }

    static __device__ __forceinline__ void setup(
        Form& form, const SegmentFrameOf<Real>& f, const SegmentImage<Real>&, const SegmentOptions<Real>&) noexcept {
        form.setup(f);
    }

    static __device__ __forceinline__ void reference(
        Real px, Real py, const Segment2DGeom<Real>& seg, Real tol, const SegmentOptions<Real>&, bool,
        Real (&g)[2]) noexcept {
        eval_stream_linear_pair(px, py, seg, Real(0), tol, g[0], g[1]);
    }
};

/// Stream function of the constant shape function.
template <typename Real_>
struct SegmentStreamConstOp {
    using Real = Real_;
    using Form = SegmentFormOf<Real, SegmentStreamConst, SegmentStreamConstF32>;
    static constexpr int kOutputs = 1;
    static constexpr int kRows = 1;
    static constexpr int kMaxGroup = std::is_same_v<Real, double> ? 64 : 16;

    /// The image always uses the global branch cut and includes the angle of the segment.
    [[nodiscard]] static __device__ __forceinline__ StreamBranch2D branch(
        const SegmentOptions<Real>& opt, bool mirrored) noexcept {
        return mirrored ? StreamBranch2D::GlobalNegY : opt.branch;
    }

    [[nodiscard]] static __device__ __forceinline__ Real tolerance(
        const SegmentOptions<Real>& opt, bool mirrored) noexcept {
        return (branch(opt, mirrored) == StreamBranch2D::GlobalNegY) ? Real(-1) : opt.clean_eta_tol;
    }

    static __device__ __forceinline__ void setup(
        Form& form, const SegmentFrameOf<Real>& f, const SegmentImage<Real>& s,
        const SegmentOptions<Real>& opt) noexcept {
        form.setup(f, s.ax, s.ay, s.bx, s.by, static_cast<int>(branch(opt, s.mirrored)),
                   s.mirrored | opt.include_theta);
    }

    static __device__ __forceinline__ void reference(
        Real px, Real py, const Segment2DGeom<Real>& seg, Real tol, const SegmentOptions<Real>& opt,
        bool mirrored, Real (&g)[1]) noexcept {
        g[0] = eval_stream_const_pair(
            px, py, seg, branch(opt, mirrored), mirrored | opt.include_theta, Real(0), tol);
    }
};

/// Velocity of the linear shape functions.
template <typename Real_>
struct SegmentVelocityLinearOp {
    using Real = Real_;
    using Form = SegmentFormOf<Real, SegmentVelocityLinear, SegmentVelocityLinearF32>;
    static constexpr int kOutputs = 2;
    static constexpr int kRows = 2;
    static constexpr int kMaxGroup = std::is_same_v<Real, double> ? 64 : 2;

    [[nodiscard]] static __device__ __forceinline__ Real tolerance(
        const SegmentOptions<Real>& opt, bool mirrored) noexcept {
        return mirrored ? Real(-1) : opt.clean_eta_tol;
    }

    static __device__ __forceinline__ void setup(
        Form& form, const SegmentFrameOf<Real>& f, const SegmentImage<Real>&, const SegmentOptions<Real>&) noexcept {
        form.setup(f);
    }

    static __device__ __forceinline__ void reference(
        Real px, Real py, const Segment2DGeom<Real>& seg, Real tol, const SegmentOptions<Real>&, bool,
        Real (&g)[4]) noexcept {
        eval_vel_linear_pair(px, py, seg, Real(0), g[0], g[1], g[2], g[3], tol);
    }
};

/// Velocity of the constant shape function.
template <typename Real_>
struct SegmentVelocityConstOp {
    using Real = Real_;
    using Form = SegmentFormOf<Real, SegmentVelocityConst, SegmentVelocityConstF32>;
    static constexpr int kOutputs = 1;
    static constexpr int kRows = 2;
    static constexpr int kMaxGroup = std::is_same_v<Real, double> ? 64 : 4;

    [[nodiscard]] static __device__ __forceinline__ Real tolerance(
        const SegmentOptions<Real>& opt, bool) noexcept {
        return opt.clean_eta_tol;
    }

    static __device__ __forceinline__ void setup(
        Form& form, const SegmentFrameOf<Real>& f, const SegmentImage<Real>&, const SegmentOptions<Real>&) noexcept {
        form.setup(f);
    }

    static __device__ __forceinline__ void reference(
        Real px, Real py, const Segment2DGeom<Real>& seg, Real tol, const SegmentOptions<Real>&, bool,
        Real (&g)[2]) noexcept {
        eval_vel_const_pair(px, py, seg, Real(0), tol, g[0], g[1]);
    }
};

/// Index of the lowest bit of a mask that is not zero.
[[nodiscard]] __device__ __forceinline__ int lowest_bit(std::uint32_t mask) noexcept {
    return __ffs(static_cast<int>(mask)) - 1;
}

[[nodiscard]] __device__ __forceinline__ int lowest_bit(std::uint64_t mask) noexcept {
    return __ffsll(static_cast<long long>(mask)) - 1;
}

/// Call near(t), far(t) or rest(t) for the targets t < count of one segment, where count is at
/// most the number of bits of Mask. The functions near and far return false for a pair that
/// needs the reference functions.
template <class Mask, class Frame, class Target, class Near, class Far, class Rest>
__device__ __forceinline__ void sweep_segment(
    const Frame& frame, bool valid, const Target* targets, int count,
    const Near& near, const Far& far, const Rest& rest) noexcept {
    Mask near_mask = 0U;
    Mask far_mask = 0U;
    for (int t = 0; t < count; ++t) {
        const Complex32 z = segment_offset(frame, targets[t]);
        const float r2 = ::fmaf(z.re, z.re, z.im * z.im);
        const bool is_near = valid & (r2 <= frame.limit2);
        const bool is_far = valid & (r2 > frame.limit2) & (r2 < 1.0e30F) & !segment_far_on_line(frame, z);
        const Mask bit = Mask{1U} << t;
        near_mask |= is_near ? bit : Mask{0U};
        far_mask |= is_far ? bit : Mask{0U};
    }
    const Mask all = static_cast<Mask>(~Mask{0U}) >> (static_cast<int>(8U * sizeof(Mask)) - count);
    Mask rest_mask = all & ~(near_mask | far_mask);
    while (near_mask != 0U) {
        const int t = lowest_bit(near_mask);
        near_mask &= near_mask - 1U;
        rest_mask |= near(t) ? Mask{0U} : (Mask{1U} << t);
    }
    while (far_mask != 0U) {
        const int t = lowest_bit(far_mask);
        far_mask &= far_mask - 1U;
        rest_mask |= far(t) ? Mask{0U} : (Mask{1U} << t);
    }
    while (rest_mask != 0U) {
        const int t = lowest_bit(rest_mask);
        rest_mask &= rest_mask - 1U;
        rest(t);
    }
}

/// Copy the targets of a block to shared memory.
template <typename Real>
__device__ __forceinline__ void load_segment_targets(
    const Real* TENUON_RESTRICT targets, tenuon::core::Index first, int count,
    SegmentTarget<Real>* sh_target) noexcept {
    const Real* p = targets + 2 * static_cast<std::int64_t>(first);
    for (int t = static_cast<int>(threadIdx.x); t < count; t += static_cast<int>(blockDim.x)) {
        sh_target[t] = make_segment_target(p[2 * t], p[2 * t + 1]);
    }
    __syncthreads();
}

/// Matrix kernel. Block (x, y) holds the segments of column block x and the target group y.
template <class Op, int BLOCK_SIZE>
__global__ void __launch_bounds__(BLOCK_SIZE) laplace_2d_matrix_kernel(
    const typename Op::Real* TENUON_RESTRICT targets,
    tenuon::core::Index n_t,
    SegmentPoints<typename Op::Real> segs,
    int group,
    SegmentOptions<typename Op::Real> opt,
    typename Op::Real* TENUON_RESTRICT out_1,
    typename Op::Real* TENUON_RESTRICT out_2) {
    using Real = typename Op::Real;
    using Mask = std::conditional_t<(Op::kMaxGroup > 32), std::uint64_t, std::uint32_t>;
    constexpr int kValues = Op::kOutputs * Op::kRows;
    __shared__ SegmentTarget<Real> sh_target[Op::kMaxGroup];
    const tenuon::core::Index first = static_cast<tenuon::core::Index>(blockIdx.y) * group;
    const int count = (n_t - first < group) ? static_cast<int>(n_t - first) : group;
    load_segment_targets(targets, first, count, sh_target);
    const tenuon::core::Index j =
        static_cast<tenuon::core::Index>(blockIdx.x) * BLOCK_SIZE + static_cast<int>(threadIdx.x);
    if (j >= segs.size) {
        return;
    }
    const std::int64_t k = 2 * static_cast<std::int64_t>(j);
    SegmentImage<Real> seg{segs.start[k], segs.start[k + 1], segs.end[k], segs.end[k + 1], false};
    const int passes = (opt.mirror_linear != Real(0)) ? 2 : 1;
    for (int pass = 0; pass < passes; ++pass) {
        const Real tol = Op::tolerance(opt, seg.mirrored);
        SegmentFrameOf<Real> frame;
        const bool valid = make_segment_frame(
            seg.ax, seg.ay, seg.bx, seg.by, (tol > Real(0)) ? tol : Real(0), tol >= Real(0), frame);
        typename Op::Form form;
        Op::setup(form, frame, seg, opt);
        const auto store = [&](int t, const Real (&g)[kValues]) {
            std::int64_t at = static_cast<std::int64_t>(first + t) * Op::kRows * segs.size + j;
            for (int r = 0; r < Op::kRows; ++r) {
                const bool add = seg.mirrored;
                const Real w = opt.mirror_linear;
                out_1[at] = add ? out_1[at] + w * g[r] : g[r];
                if constexpr (Op::kOutputs == 2) {
                    out_2[at] = add ? out_2[at] + w * g[Op::kRows + r] : g[Op::kRows + r];
                }
                at += segs.size;
            }
        };
        sweep_segment<Mask>(
            frame, valid, sh_target, count,
            [&](int t) {
                Real g[kValues];
                const bool ok = form.near(frame, sh_target[t].x, sh_target[t].y, g);
                if (ok) {
                    store(t, g);
                }
                return ok;
            },
            [&](int t) {
                Real g[kValues];
                const bool ok = form.far(frame, sh_target[t].x, sh_target[t].y, g);
                if (ok) {
                    store(t, g);
                }
                return ok;
            },
            [&](int t) {
                Real g[kValues];
                Op::reference(sh_target[t].x, sh_target[t].y, seg.geometry(), tol, opt, seg.mirrored, g);
                store(t, g);
            });
        seg = SegmentImage<Real>{seg.ax, -seg.ay, seg.bx, -seg.by, true};
    }
}

/// Densities of the segments. A null pointer means zero.
template <typename Real>
struct SegmentDensities {
    const Real* TENUON_RESTRICT linear_1;
    const Real* TENUON_RESTRICT linear_2;
    const Real* TENUON_RESTRICT constant;
};

/// One segment with its densities, or its mirror image with the weights of the image.
template <typename Real>
struct WeightedSegment {
    SegmentImage<Real> image;
    Real s1, s2, sc;
};

/// Load segment j.
template <typename Real>
[[nodiscard]] __device__ __forceinline__ WeightedSegment<Real> load_segment(
    const SegmentPoints<Real>& segs, const SegmentDensities<Real>& density, const SegmentOptions<Real>& opt,
    tenuon::core::Index j, bool mirrored) noexcept {
    const std::int64_t k = 2 * static_cast<std::int64_t>(j);
    const bool has_linear = density.linear_1 != nullptr && density.linear_2 != nullptr;
    WeightedSegment<Real> w{
        {segs.start[k], segs.start[k + 1], segs.end[k], segs.end[k + 1], mirrored},
        has_linear ? density.linear_1[j] : Real(0), has_linear ? density.linear_2[j] : Real(0),
        density.constant != nullptr ? density.constant[j] : Real(0)};
    if (mirrored) {
        w.image.ay = -w.image.ay;
        w.image.by = -w.image.by;
        w.s1 *= opt.mirror_linear;
        w.s2 *= opt.mirror_linear;
        w.sc *= opt.mirror_const;
    }
    return w;
}

/// Velocity of one segment with the reference functions.
template <typename Real>
__device__ __forceinline__ void segment_velocity_reference(
    const WeightedSegment<Real>& w, Real px, Real py, Real tol, Real (&v)[2]) noexcept {
    const Segment2DGeom<Real> geom = w.image.geometry();
    v[0] = Real(0);
    v[1] = Real(0);
    if ((w.s1 != Real(0)) | (w.s2 != Real(0))) {
        Real g[4];
        eval_vel_linear_pair(px, py, geom, Real(0), g[0], g[1], g[2], g[3], w.image.mirrored ? Real(-1) : tol);
        v[0] = w.s1 * g[0] + w.s2 * g[2];
        v[1] = w.s1 * g[1] + w.s2 * g[3];
    }
    if (w.sc != Real(0)) {
        Real g[2];
        eval_vel_const_pair(px, py, geom, Real(0), tol, g[0], g[1]);
        v[0] += w.sc * g[0];
        v[1] += w.sc * g[1];
    }
}

/// Test if the condition is true for a thread of the wave. The result is the same for all of
/// its threads.
[[nodiscard]] __device__ __forceinline__ bool any_lane(bool condition) noexcept {
    return __ballot(condition) != 0U;
}

/// Types of the velocity evaluation.
template <typename Real>
struct SegmentSumTypes;

template <>
struct SegmentSumTypes<double> {
    using Far = SegmentFarSource;
    using Near = SegmentNearSource;
    using Source = SegmentSource;
    using Sum = SegmentSum;
    // Smallest tolerance for which source_on_line has an effect.
    static constexpr double kLineTolerance = 0.9e-11;
};

template <>
struct SegmentSumTypes<float> {
    using Far = SegmentFarSourceF32;
    using Near = SegmentNearSourceF32;
    using Source = SegmentSourceF32;
    using Sum = SegmentSumF32;
    static constexpr float kLineTolerance = 0.9e-7F;
};

/// Sources of a block in shared memory: source i is entry part + i parts of the tile.
template <class Source>
struct SegmentTileView {
    const Source* tile;
    int part;
    int parts;

    [[nodiscard]] __device__ __forceinline__ const Source& far(int i) const noexcept { return tile[part + i * parts]; }
    [[nodiscard]] __device__ __forceinline__ const Source& near(int i) const noexcept { return tile[part + i * parts]; }
};

/// Sources in two arrays of the device memory.
template <typename Real>
struct SegmentArrayView {
    using Types = SegmentSumTypes<Real>;
    const typename Types::Far* TENUON_RESTRICT far_sources;
    const typename Types::Near* TENUON_RESTRICT near_sources;

    [[nodiscard]] __device__ __forceinline__ const typename Types::Far& far(std::int64_t i) const noexcept {
        return far_sources[i];
    }
    /// The near field in float32 also needs the data of the far field.
    [[nodiscard]] __device__ __forceinline__ auto near(std::int64_t i) const noexcept {
        if constexpr (std::is_same_v<Real, double>) {
            return near_sources[i];
        } else {
            return SegmentSourceF32{far_sources[i], near_sources[i]};
        }
    }
};

/// Conditions of a velocity evaluation.
struct SegmentSumOptions {
    int passes;       // 2 with the mirror image.
    bool has_const;
    bool check_line;  // The tolerance has an effect on the far field.
};

template <typename Real>
[[nodiscard]] __device__ __forceinline__ SegmentSumOptions make_segment_sum_options(
    const SegmentDensities<Real>& density, const SegmentOptions<Real>& opt) noexcept {
    const bool has_linear = density.linear_1 != nullptr && density.linear_2 != nullptr;
    const bool has_const = density.constant != nullptr;
    const bool mirror = (has_linear & (opt.mirror_linear != Real(0))) | (has_const & (opt.mirror_const != Real(0)));
    return {mirror ? 2 : 1, has_const, opt.clean_eta_tol > SegmentSumTypes<Real>::kLineTolerance};
}

/// Set up the source of segment j or of its mirror image.
template <typename Real>
[[nodiscard]] __device__ __forceinline__ typename SegmentSumTypes<Real>::Source load_segment_source(
    const SegmentPoints<Real>& segs, const SegmentDensities<Real>& density, const SegmentOptions<Real>& opt,
    tenuon::core::Index j, bool mirrored) noexcept {
    const bool has_linear = density.linear_1 != nullptr && density.linear_2 != nullptr;
    const bool has_const = density.constant != nullptr;
    // The linear part of the image has no tolerance, but the constant part has one. Then
    // targets near the line of the segment need the reference functions.
    const Real tol = (mirrored & !has_const) ? Real(0) : opt.clean_eta_tol;
    const bool snap = !(mirrored & has_linear) & (tol >= Real(0));
    const WeightedSegment<Real> w = load_segment(segs, density, opt, j, mirrored);
    typename SegmentSumTypes<Real>::Source s;
    make_segment_source(w.image.ax, w.image.ay, w.image.bx, w.image.by, w.s1, w.s2, w.sc, has_const,
                        (tol > Real(0)) ? tol : Real(0), snap, s);
    return s;
}

/// Add the near sources of the mask `near`, and the sources of the mask `rest` with the reference
/// functions. reference(i, v) gives the velocity of source i. At the end, normalize the sum.
template <class View, class Target, class Sum, class Reference>
__device__ __forceinline__ void add_near_segments(
    const View& view, std::int64_t start, std::uint32_t near, std::uint32_t rest, const Target& p, Sum& sum,
    const Reference& reference) noexcept {
    while (near != 0U) {
        const int i = lowest_bit(near);
        const std::uint32_t bit = near & (0U - near);
        near ^= bit;
        const bool ok = add_segment_near(view.near(start + i), p.x, p.y, sum);
        rest |= ok ? 0U : bit;
    }
    while (rest != 0U) {
        const int i = lowest_bit(rest);
        rest &= rest - 1U;
        decltype(p.x) v[2];
        reference(i, v);
        add_segment_velocity(v, sum);
    }
    normalize_segment_sum(sum);
}

/// Field of a pair in float64: near, outside of the near field, and in the middle field. A pair that
/// is neither near nor outside needs the reference functions.
struct SegmentRange {
    bool near, outside, middle;
};

[[nodiscard]] __device__ __forceinline__ SegmentRange select_segment_field(
    const SegmentFarSource& s, const SegmentTarget<double>& p, bool check_line) noexcept {
    const Complex32 z = segment_offset(s, p.xf, p.yf);
    const float r2 = ::fmaf(z.re, z.re, z.im * z.im);
    bool outside = (r2 > s.limit2) & (r2 < 1.0e30F);
    if (check_line) {
        const bool on_line = source_on_line(s, z);
        outside = outside & !on_line;
    }
    const bool middle = outside && r2 <= kSegmentFarRatio2 * s.limit2;
    return {r2 <= s.limit2, outside, middle};
}

/// Add `count` sources of a tile, at most 32, in float64. The threads of a wave have different
/// sources. So each thread first selects the field of all its sources.
template <class Reference>
__device__ __forceinline__ void add_segment_tile(
    const SegmentTileView<SegmentSource>& view, int count, const SegmentTarget<double>& p,
    const SegmentSumOptions& o, SegmentSum& sum, const Reference& reference) noexcept {
    std::uint32_t near = 0U;
    std::uint32_t outside = 0U;
    std::uint32_t rest = 0U;
    bool middle = false;
    for (int i = 0; i < count; ++i) {
        const SegmentRange f = select_segment_field(view.far(i), p, o.check_line);
        const std::uint32_t bit = 1U << i;
        near |= f.near ? bit : 0U;
        outside |= f.outside ? bit : 0U;
        rest |= (f.near | f.outside) ? 0U : bit;
        middle = middle | f.middle;
    }
    // The form of the middle field is also valid in the far field. So one loop serves all
    // threads of the wave.
    const bool any_middle = any_lane(middle);
    while (outside != 0U) {
        const SegmentFarSource& s = view.far(lowest_bit(outside));
        outside &= outside - 1U;
        if (any_middle) {
            add_segment_far<SegmentField::Middle>(s, p.x, p.y, o.has_const, sum);
        } else {
            add_segment_far<SegmentField::Far>(s, p.x, p.y, o.has_const, sum);
        }
    }
    add_near_segments(view, 0, near, rest, p, sum, reference);
}

/// Add the sources of the mask `close`, which are not in the far field, in float32.
template <class View, class Reference>
__device__ __forceinline__ void add_close_segments(
    const View& view, std::int64_t start, std::uint32_t close, const SegmentTarget<float>& p, SegmentSumF32& sum,
    const Reference& reference) noexcept {
    std::uint32_t near = 0U;
    std::uint32_t middle = 0U;
    std::uint32_t rest = 0U;
    while (close != 0U) {
        const int i = lowest_bit(close);
        const std::uint32_t bit = close & (0U - close);
        close ^= bit;
        const SegmentSourceF32 s = view.near(start + i);
        const Complex32 z = segment_offset(s, p.x, p.y);
        const float r2 = ::fmaf(z.re, z.re, z.im * z.im);
        const bool on_line = source_on_line(s, z);
        const bool is_near = r2 <= s.limit2;
        const bool is_middle = (r2 > s.limit2) & (r2 < 1.0e30F) & !on_line;
        near |= is_near ? bit : 0U;
        middle |= is_middle ? bit : 0U;
        rest |= (is_near | is_middle) ? 0U : bit;
    }
    while (middle != 0U) {
        const int i = lowest_bit(middle);
        middle &= middle - 1U;
        add_segment_middle(view.near(start + i), p.x, p.y, sum);
    }
    add_near_segments(view, start, near, rest, p, sum, reference);
}

/// Add the far field of a source in float32. The return value is false when the pair is not in the
/// far field. Then the sum does not change.
[[nodiscard]] __device__ __forceinline__ bool add_far_segment(
    const SegmentFarSourceF32& s, const SegmentTarget<float>& p, bool check_line, SegmentSumF32& sum) noexcept {
    const Complex32 z = segment_offset(s, p.x, p.y);
    const float r2 = ::fmaf(z.re, z.re, z.im * z.im);
    bool is_far = (r2 > s.far_limit2) & (r2 < 1.0e30F);
    if (check_line) {
        const bool on_line = source_on_line(s, z);
        is_far = is_far & !on_line;
    }
    add_segment_far(s, z, r2, is_far, sum);
    return is_far;
}

/// Add `count` sources of a tile in float32. Most pairs are in the far field, so the first loop
/// evaluates it.
template <class Reference>
__device__ __forceinline__ void add_segment_tile(
    const SegmentTileView<SegmentSourceF32>& view, int count, const SegmentTarget<float>& p,
    const SegmentSumOptions& o, SegmentSumF32& sum, const Reference& reference) noexcept {
    std::uint32_t close = 0U;
    for (int i = 0; i < count; ++i) {
        const bool is_far = add_far_segment(view.far(i), p, o.check_line, sum);
        close |= is_far ? 0U : (1U << i);
    }
    add_close_segments(view, 0, close, p, sum, reference);
}

/// Velocity kernel for small numbers of pairs. A block has `group` targets, and `parts` threads
/// share the segments of each target. The threads set up a tile of segments in shared memory.
/// Then each thread evaluates its part of the tile. At the end, the kernel adds the partial sums
/// in a fixed order. BLOCK_SIZE is a multiple of TILE_SIZE, and `parts` is at least TILE_SIZE / 32.
template <typename Real, int BLOCK_SIZE, int TILE_SIZE>
__global__ void __launch_bounds__(BLOCK_SIZE) laplace_2d_velocity_tile_kernel(
    const Real* TENUON_RESTRICT targets,
    tenuon::core::Index n_t,
    SegmentPoints<Real> segs,
    SegmentDensities<Real> density,
    int group,
    int parts,
    SegmentOptions<Real> opt,
    Real* TENUON_RESTRICT out) {
    using Types = SegmentSumTypes<Real>;
    __shared__ typename Types::Source sh_source[TILE_SIZE];
    __shared__ Real sh_sum[BLOCK_SIZE][2];
    const int thread = static_cast<int>(threadIdx.x);
    const int part = thread / group;
    const int slot = thread - part * group;
    const std::int64_t first = static_cast<std::int64_t>(blockIdx.x) * group;
    const bool active = (part < parts) & (first + slot < n_t);
    SegmentTarget<Real> target{};
    if (active) {
        target = make_segment_target(targets[2 * (first + slot)], targets[2 * (first + slot) + 1]);
    }
    const SegmentSumOptions options = make_segment_sum_options(density, opt);
    typename Types::Sum sum{};
    for (tenuon::core::Index start = 0; start < segs.size; start += TILE_SIZE) {
        const int size = (segs.size - start < TILE_SIZE) ? static_cast<int>(segs.size - start) : TILE_SIZE;
        const int count = (part < size) ? (size - 1 - part) / parts + 1 : 0;
        // Another part of the block sets up each tile.
        const int k = static_cast<int>((static_cast<unsigned int>(thread) + static_cast<unsigned int>(start)) %
                                       static_cast<unsigned int>(BLOCK_SIZE));
        for (int pass = 0; pass < options.passes; ++pass) {
            const bool mirrored = pass != 0;
            if (k < size) {
                sh_source[k] = load_segment_source(segs, density, opt, start + k, mirrored);
            }
            __syncthreads();
            if (active) {
                add_segment_tile(SegmentTileView<typename Types::Source>{sh_source, part, parts}, count, target,
                                 options, sum, [&](int i, Real (&v)[2]) {
                                     segment_velocity_reference(
                                         load_segment(segs, density, opt, start + part + i * parts, mirrored),
                                         target.x, target.y, opt.clean_eta_tol, v);
                                 });
            }
            __syncthreads();
        }
    }
    Real v[2];
    finish_segment_sum(sum, v);
    sh_sum[thread][0] = v[0];
    sh_sum[thread][1] = v[1];
    __syncthreads();
    // Entry e is component e % 2 of target e / 2.
    for (int e = thread; e < 2 * group; e += BLOCK_SIZE) {
        if (first + (e >> 1) < n_t) {
            Real total = Real(0);
            for (int i = e >> 1; i < parts * group; i += group) {
                total += sh_sum[i][e & 1];
            }
            out[2 * first + e] = total;
        }
    }
}

/// Number of threads in the blocks of the kernels for prepared sources.
inline constexpr int kSegmentBlock = 64;

/// Prepared sources and partial sums of a velocity evaluation in one allocation. Source i is
/// segment i, and source n_s + i is its mirror image.
template <typename Real>
struct SegmentSumStorage {
    using Far = typename SegmentSumTypes<Real>::Far;
    using Near = typename SegmentSumTypes<Real>::Near;

    std::byte* base;
    std::int64_t n_sources;
    std::int64_t n_t;
    int parts;

    [[nodiscard]] TENUON_HD Far* far_sources() const noexcept { return reinterpret_cast<Far*>(base); }
    [[nodiscard]] TENUON_HD Near* near_sources() const noexcept {
        return reinterpret_cast<Near*>(far_sources() + n_sources);
    }
    /// (x, y) for each part of the sources and each target.
    [[nodiscard]] TENUON_HD Real* partial(std::int64_t part, std::int64_t t) const noexcept {
        return reinterpret_cast<Real*>(near_sources() + n_sources) + 2 * (part * n_t + t);
    }
    /// Number of finished parts for each target.
    [[nodiscard]] TENUON_HD int* finished() const noexcept { return reinterpret_cast<int*>(partial(parts, 0)); }

    [[nodiscard]] std::size_t bytes() const noexcept {
        return static_cast<std::size_t>(n_sources) * (sizeof(Far) + sizeof(Near)) +
               static_cast<std::size_t>(n_t) * (static_cast<std::size_t>(parts) * 2U * sizeof(Real) + sizeof(int));
    }
};

/// Set up all sources, and set the counters to zero.
template <typename Real>
__global__ void __launch_bounds__(kSegmentBlock) laplace_2d_segment_source_kernel(
    SegmentPoints<Real> segs,
    SegmentDensities<Real> density,
    SegmentOptions<Real> opt,
    SegmentSumStorage<Real> store) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * kSegmentBlock + threadIdx.x;
    if (i < store.n_sources) {
        const bool mirrored = i >= segs.size;
        const typename SegmentSumTypes<Real>::Source s = load_segment_source(
            segs, density, opt, static_cast<tenuon::core::Index>(mirrored ? i - segs.size : i), mirrored);
        store.far_sources()[i] = s;
        store.near_sources()[i] = s;
    }
    if (i < store.n_t) {
        store.finished()[i] = 0;
    }
}

/// Add the sources start ... start + count - 1, at most 32, in float64. All threads have the same
/// source at the same time.
template <class Reference>
__device__ __forceinline__ void add_segment_run(
    const SegmentArrayView<double>& view, std::int64_t start, int count, const SegmentTarget<double>& p,
    const SegmentSumOptions& o, SegmentSum& sum, const Reference& reference) noexcept {
    std::uint32_t near = 0U;
    std::uint32_t rest = 0U;
    for (int i = 0; i < count; ++i) {
        const SegmentFarSource& s = view.far(start + i);
        const SegmentRange f = select_segment_field(s, p, o.check_line);
        near |= f.near ? (1U << i) : 0U;
        rest |= (f.near | f.outside) ? 0U : (1U << i);
        if (any_lane(f.middle)) {
            if (f.outside) {
                add_segment_far<SegmentField::Middle>(s, p.x, p.y, o.has_const, sum);
            }
        } else if (f.outside) {
            add_segment_far<SegmentField::Far>(s, p.x, p.y, o.has_const, sum);
        }
    }
    add_near_segments(view, start, near, rest, p, sum, reference);
}

/// The same in float32. The loop loads two sources at a time, so that it waits less often.
template <class Reference>
__device__ __forceinline__ void add_segment_run(
    const SegmentArrayView<float>& view, std::int64_t start, int count, const SegmentTarget<float>& p,
    const SegmentSumOptions& o, SegmentSumF32& sum, const Reference& reference) noexcept {
    std::uint32_t close = 0U;
    int i = 0;
    for (; i + 1 < count; i += 2) {
        const SegmentFarSourceF32 first = view.far(start + i);
        const SegmentFarSourceF32 second = view.far(start + i + 1);
        const bool far_1 = add_far_segment(first, p, o.check_line, sum);
        const bool far_2 = add_far_segment(second, p, o.check_line, sum);
        close |= (far_1 ? 0U : (1U << i)) | (far_2 ? 0U : (2U << i));
    }
    if (i < count) {
        const bool is_far = add_far_segment(view.far(start + i), p, o.check_line, sum);
        close |= is_far ? 0U : (1U << i);
    }
    add_close_segments(view, start, close, p, sum, reference);
}

/// Velocity kernel for prepared sources. Block (x, y) evaluates part y of the sources for the
/// target group x. All its threads have the same source at the same time, so the data of the
/// source stay in scalar registers. The last thread of each target adds the partial sums in a
/// fixed order.
template <typename Real>
__global__ void __launch_bounds__(kSegmentBlock) laplace_2d_velocity_part_kernel(
    const Real* TENUON_RESTRICT targets,
    SegmentPoints<Real> segs,
    SegmentDensities<Real> density,
    SegmentOptions<Real> opt,
    std::int64_t part_size,
    SegmentSumStorage<Real> store,
    Real* TENUON_RESTRICT out) {
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x) * kSegmentBlock + threadIdx.x;
    if (t >= store.n_t) {
        return;
    }
    const SegmentTarget<Real> target = make_segment_target(targets[2 * t], targets[2 * t + 1]);
    const SegmentSumOptions options = make_segment_sum_options(density, opt);
    const SegmentArrayView<Real> view{store.far_sources(), store.near_sources()};
    const std::int64_t begin = static_cast<std::int64_t>(blockIdx.y) * part_size;
    const std::int64_t end = (begin + part_size < store.n_sources) ? begin + part_size : store.n_sources;
    typename SegmentSumTypes<Real>::Sum sum{};
    for (std::int64_t start = begin; start < end; start += 32) {
        const int count = (end - start < 32) ? static_cast<int>(end - start) : 32;
        add_segment_run(view, start, count, target, options, sum, [&](int i, Real (&v)[2]) {
            const std::int64_t j = start + i;
            const bool mirrored = j >= segs.size;
            segment_velocity_reference(
                load_segment(segs, density, opt,
                             static_cast<tenuon::core::Index>(mirrored ? j - segs.size : j), mirrored),
                target.x, target.y, opt.clean_eta_tol, v);
        });
    }
    Real v[2];
    finish_segment_sum(sum, v);
    if (store.parts > 1) {
        Real* const mine = store.partial(blockIdx.y, t);
        mine[0] = v[0];
        mine[1] = v[1];
        const int before =
            __hip_atomic_fetch_add(store.finished() + t, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (before + 1 != store.parts) {
            return;
        }
        v[0] = Real(0);
        v[1] = Real(0);
        for (int k = 0; k < store.parts; ++k) {
            const Real* const p = store.partial(k, t);
            v[0] += p[0];
            v[1] += p[1];
        }
    }
    out[2 * t] = v[0];
    out[2 * t + 1] = v[1];
}

/// Launch the matrix kernel of the operator Op.
template <class Op>
void launch_segment_matrix(
    const typename Op::Real* targets,
    tenuon::core::Index n_t,
    const SegmentPoints<typename Op::Real>& segs,
    const SegmentOptions<typename Op::Real>& opt,
    typename Op::Real* out_1,
    typename Op::Real* out_2,
    const tenuon::core::Stream& stream) {
    constexpr int kBlock = 64;
    const int group = panel_target_group(static_cast<std::int64_t>(n_t) * segs.size, Op::kMaxGroup);
    const dim3 grid(static_cast<unsigned int>((segs.size + kBlock - 1) / kBlock),
                    static_cast<unsigned int>((n_t + group - 1) / group));
    laplace_2d_matrix_kernel<Op, kBlock>
        <<<grid, kBlock, 0, stream.native_handle()>>>(targets, n_t, segs, group, opt, out_1, out_2);
    TENUON_GPU_CHECK(cudaGetLastError());
}

/// Number of targets for each block of the tile kernel. With few targets, the pairs of a wave are
/// close together and most of them are in the same field. With many targets or few sources, more
/// targets share the setup.
[[nodiscard]] inline int segment_tile_group(tenuon::core::Index n_t, tenuon::core::Index n_s) {
    const int least = (n_t < 640) ? 4 : 8;
    const int group = (n_s > 8) ? static_cast<int>(256 / n_s) : 32;
    return (group < least) ? least : group;
}

/// Number of sources in a part for the part kernel, a multiple of 4. There are about 80 waves of
/// 32 threads for each SIMD unit, so that all units finish at about the same time. A part has at
/// least 32 sources.
[[nodiscard]] inline std::int64_t segment_part_size(tenuon::core::Index n_t, std::int64_t n_sources) {
    const std::int64_t units = static_cast<std::int64_t>(tenuon::core::current_device_sm_count()) * 4;
    const std::int64_t waves = 2 * ((static_cast<std::int64_t>(n_t) + kSegmentBlock - 1) / kSegmentBlock);
    const std::int64_t size = n_sources * waves / (80 * units);
    const std::int64_t limited = (size < 32) ? 32 : ((size > n_sources) ? n_sources : size);
    return (limited + 3) / 4 * 4;
}

/// Launch the velocity evaluation.
template <typename Real>
void launch_segment_velocity_sum(
    const Real* targets,
    tenuon::core::Index n_t,
    const SegmentPoints<Real>& segs,
    const SegmentDensities<Real>& density,
    const SegmentOptions<Real>& opt,
    Real* out,
    const tenuon::core::Stream& stream) {
    constexpr std::int64_t kMinPairs = std::is_same_v<Real, double> ? 1000 * 1000 : 1400 * 1400;
    if (static_cast<std::int64_t>(n_t) * segs.size < kMinPairs) {
        constexpr int kBlock = 128;
        constexpr int kTile = 128;
        const int group = segment_tile_group(n_t, segs.size);
        laplace_2d_velocity_tile_kernel<Real, kBlock, kTile>
            <<<static_cast<unsigned int>((n_t + group - 1) / group), kBlock, 0, stream.native_handle()>>>(
                targets, n_t, segs, density, group, kBlock / group, opt, out);
        TENUON_GPU_CHECK(cudaGetLastError());
        return;
    }
    const bool linear = density.linear_1 != nullptr && density.linear_2 != nullptr && opt.mirror_linear != Real(0);
    const bool constant = density.constant != nullptr && opt.mirror_const != Real(0);
    const std::int64_t n_sources = static_cast<std::int64_t>(segs.size) * ((linear || constant) ? 2 : 1);
    const std::int64_t part_size = segment_part_size(n_t, n_sources);
    SegmentSumStorage<Real> store{
        nullptr, n_sources, n_t, static_cast<int>((n_sources + part_size - 1) / part_size)};
    const tenuon::core::ScratchArena arena(stream.backend());
    auto memory = arena.allocate<std::byte>(store.bytes(), stream);
    store.base = memory.data();
    const std::int64_t entries = (n_sources > n_t) ? n_sources : n_t;
    laplace_2d_segment_source_kernel<Real>
        <<<static_cast<unsigned int>((entries + kSegmentBlock - 1) / kSegmentBlock), kSegmentBlock, 0,
           stream.native_handle()>>>(segs, density, opt, store);
    TENUON_GPU_CHECK(cudaGetLastError());
    const dim3 grid(static_cast<unsigned int>((n_t + kSegmentBlock - 1) / kSegmentBlock),
                    static_cast<unsigned int>(store.parts));
    laplace_2d_velocity_part_kernel<Real><<<grid, kSegmentBlock, 0, stream.native_handle()>>>(
        targets, segs, density, opt, part_size, store, out);
    TENUON_GPU_CHECK(cudaGetLastError());
}

}  // namespace tenuon::ops::detail
