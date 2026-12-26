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
// The mirror image about y = 0 is a second segment with the end points (ax, -ay) and
// (bx, -by). A second pass of the same loops adds its values.
//
// laplace_2d.cuh includes this file after the reference functions.

#include <cstdint>
#include <type_traits>

#include "tenuon/ops/laplace_gpu_launch.hpp"
#include "tenuon/ops/laplace_segment_forms.hpp"
#include "tenuon/ops/laplace_segment_forms_f32.hpp"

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

/// Velocity kernel. A block serves a group of targets. Each thread adds the velocities of its
/// segments in shared memory, and then the threads add the partial sums in a fixed order.
template <typename Real, int BLOCK_SIZE, int MAX_GROUP>
__global__ void __launch_bounds__(BLOCK_SIZE) laplace_2d_velocity_sum_kernel(
    const Real* TENUON_RESTRICT targets,
    tenuon::core::Index n_t,
    SegmentPoints<Real> segs,
    SegmentDensities<Real> density,
    int group,
    SegmentOptions<Real> opt,
    Real* TENUON_RESTRICT out) {
    __shared__ SegmentTarget<Real> sh_target[MAX_GROUP];
    __shared__ Real sh_sum[BLOCK_SIZE][MAX_GROUP][2];
    const int lane = static_cast<int>(threadIdx.x);
    const tenuon::core::Index first = static_cast<tenuon::core::Index>(blockIdx.x) * group;
    const int count = (n_t - first < group) ? static_cast<int>(n_t - first) : group;
    load_segment_targets(targets, first, count, sh_target);
    for (int t = 0; t < count; ++t) {
        sh_sum[lane][t][0] = Real(0);
        sh_sum[lane][t][1] = Real(0);
    }
    const bool has_linear = density.linear_1 != nullptr && density.linear_2 != nullptr;
    const bool has_const = density.constant != nullptr;
    for (std::int64_t j = lane; j < segs.size; j += BLOCK_SIZE) {
        SegmentImage<Real> seg{
            segs.start[2 * j], segs.start[2 * j + 1], segs.end[2 * j], segs.end[2 * j + 1], false};
        Real s1 = has_linear ? density.linear_1[j] : Real(0);
        Real s2 = has_linear ? density.linear_2[j] : Real(0);
        Real sc = has_const ? density.constant[j] : Real(0);
        const int passes = ((has_linear & (opt.mirror_linear != Real(0))) |
                            (has_const & (opt.mirror_const != Real(0)))) ? 2 : 1;
        for (int pass = 0; pass < passes; ++pass) {
            // The linear part of the image has no tolerance, but the constant part has one. Then
            // targets near the line of the segment need the reference functions.
            const bool snap = !(seg.mirrored & has_linear);
            const Real tol = (seg.mirrored & !has_const) ? Real(0) : opt.clean_eta_tol;
            SegmentFrameOf<Real> frame;
            const bool valid = make_segment_frame(
                seg.ax, seg.ay, seg.bx, seg.by, (tol > Real(0)) ? tol : Real(0), snap & (tol >= Real(0)), frame);
            SegmentFormOf<Real, SegmentVelocitySum, SegmentVelocitySumF32> form;
            form.setup(frame, s1, s2, sc);
            sweep_segment<std::uint32_t>(
                frame, valid, sh_target, count,
                [&](int t) {
                    Real g[2];
                    const bool ok = form.near(frame, sh_target[t].x, sh_target[t].y, g);
                    if (ok) {
                        sh_sum[lane][t][0] += g[0];
                        sh_sum[lane][t][1] += g[1];
                    }
                    return ok;
                },
                [&](int t) {
                    Real sum[2] = {sh_sum[lane][t][0], sh_sum[lane][t][1]};
                    form.far(frame, sh_target[t].x, sh_target[t].y, sum);
                    sh_sum[lane][t][0] = sum[0];
                    sh_sum[lane][t][1] = sum[1];
                    return true;
                },
                [&](int t) {
                    const Segment2DGeom<Real> geom = seg.geometry();
                    if (has_linear) {
                        Real g[4];
                        eval_vel_linear_pair(
                            sh_target[t].x, sh_target[t].y, geom, Real(0), g[0], g[1], g[2], g[3],
                            seg.mirrored ? Real(-1) : opt.clean_eta_tol);
                        sh_sum[lane][t][0] += s1 * g[0] + s2 * g[2];
                        sh_sum[lane][t][1] += s1 * g[1] + s2 * g[3];
                    }
                    if (sc != Real(0)) {
                        Real g[2];
                        eval_vel_const_pair(
                            sh_target[t].x, sh_target[t].y, geom, Real(0), opt.clean_eta_tol, g[0], g[1]);
                        sh_sum[lane][t][0] += sc * g[0];
                        sh_sum[lane][t][1] += sc * g[1];
                    }
                });
            seg = SegmentImage<Real>{seg.ax, -seg.ay, seg.bx, -seg.by, true};
            s1 *= opt.mirror_linear;
            s2 *= opt.mirror_linear;
            sc *= opt.mirror_const;
        }
    }
    __syncthreads();
    for (int e = lane; e < 2 * count; e += BLOCK_SIZE) {
        Real sum = Real(0);
        for (int k = 0; k < BLOCK_SIZE; ++k) {
            sum += sh_sum[k][e >> 1][e & 1];
        }
        out[2 * static_cast<std::int64_t>(first) + e] = sum;
    }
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

/// Launch the velocity kernel.
template <typename Real>
void launch_segment_velocity_sum(
    const Real* targets,
    tenuon::core::Index n_t,
    const SegmentPoints<Real>& segs,
    const SegmentDensities<Real>& density,
    const SegmentOptions<Real>& opt,
    Real* out,
    const tenuon::core::Stream& stream) {
    constexpr int kBlock = 128;
    constexpr int kMaxGroup = 20;
    const int group = panel_block_targets(n_t, kMaxGroup);
    laplace_2d_velocity_sum_kernel<Real, kBlock, kMaxGroup>
        <<<static_cast<int>((n_t + group - 1) / group), kBlock, 0, stream.native_handle()>>>(
            targets, n_t, segs, density, group, opt, out);
    TENUON_GPU_CHECK(cudaGetLastError());
}

}  // namespace tenuon::ops::detail
