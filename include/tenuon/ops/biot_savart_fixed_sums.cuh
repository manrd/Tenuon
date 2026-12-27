// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Float64 velocity sums over line-integral sources in block fixed-point arithmetic, for GPUs
// with a slow float64 unit.
//
// The loop has the structure of the kernels in biot_savart_fixed.cuh. One wave of 32 lanes
// evaluates a few targets, and each lane loads every 32nd source. A lane first computes the
// record of its source (biot_savart_fixed_pair.hpp), and all targets of the wave use it. Two
// routes keep the accuracy and the results of the forms for single pairs:
//   - A pair that the record form cannot evaluate accurately uses the single-pair form.
//   - A group of sources with an infinite operand, a NaN operand or a negative squared core
//     radius uses the single-pair form for all its pairs. The same is true when every
//     coordinate is below 2^-959.
// When more than half of the evaluations have a near pair, for example for segments that are
// much longer than the distance of the targets, a wave uses only the single-pair form for the
// next groups. The cost then stays next to the cost of the kernels with that form.
//
// A policy class gives the sources: segments, rays, the legs of closed loops, or the legs and
// the end rays of open polylines. The lane sums are combined in a fixed order, so the results
// are repeatable.

#include "tenuon/ops/biot_savart_fixed_pair.hpp"
#include "tenuon/ops/fixed_lanes.cuh"

#if TENUON_ROCM_DEVICE_COMPILATION

namespace tenuon::ops::fixed {

using tenuon::core::Index;

/// Copy of a value from scalar_copy() that the compiler computes after the vector value order. The
/// targets of a wave then run one after the other, and their temporary values use the same
/// registers.
__device__ TENUON_FORCEINLINE Triple scalar_after(Triple a, [[maybe_unused]] I64 order) noexcept {
#if TENUON_FIXED_POINT_F64
    __asm__("" : "+s"(a.x), "+s"(a.y), "+s"(a.z) : "v"(order));
#endif
    return a;
}

/// Segments of the 32 lanes of a wave. The number top is the largest exponent field of the
/// coordinates, or 2047 when a source of the wave has a value outside the range of the
/// integer form.
struct SegmentGroup {
    Vec3d a, b;
    SourceScalars s;
    I32 top;
    I64 id = 0;  // group of the source for the target cores
};

/// Steps that are equal for all sources with straight segments.
struct SegmentSteps {
    using Group = SegmentGroup;
    using Record = SegmentRecord;

    __device__ static TENUON_FORCEINLINE Group make_group(
        const Vec3d& a, const Vec3d& b, const SourceScalars& s) noexcept {
        const I32 special = s.range() >= 2047 ? 2047 : 0;
        return {a, b, s, wave_max(max_i(max_i(largest_field(a), largest_field(b)), special)), 0};
    }

    __device__ static TENUON_FORCEINLINE Record record(const Group& g, I32 top) noexcept {
        return make_segment_record(g.a, g.b, g.s, top);
    }

    template <typename Extra>
    __device__ static TENUON_FORCEINLINE bool add(
        CrossSum& sum, const Triple& r, I32 unit, const Record& s, const Extra& extra) noexcept {
        return add_segment_pair(sum, r, unit, s, extra);
    }

    /// Velocity of one source from the single-pair form.
    __device__ static TENUON_FORCEINLINE Vec3d single(const Vec3d& p, const Group& g, double extra_rc2) noexcept {
        Path path(p - g.a, g.s.rc2() + extra_rc2);
        path.segment(p - g.b, g.b - g.a);
        return path.result(g.s.factor());
    }
};

/// Rays of the 32 lanes of a wave.
struct RayGroup {
    Vec3d o, d;
    SourceScalars s;
    I32 top;
    I64 id = 0;
};

/// Steps that are equal for all sources with rays.
struct RaySteps {
    using Group = RayGroup;
    using Record = RayRecord;

    __device__ static TENUON_FORCEINLINE Group make_group(
        const Vec3d& o, const Vec3d& d, const SourceScalars& s) noexcept {
        const I32 special = max_i(s.range(), largest_field(d)) >= 2047 ? 2047 : 0;
        return {o, d, s, wave_max(max_i(largest_field(o), special)), 0};
    }

    __device__ static TENUON_FORCEINLINE Record record(const Group& g, I32 top) noexcept {
        return make_ray_record(g.o, g.d, g.s, top);
    }

    template <typename Extra>
    __device__ static TENUON_FORCEINLINE bool add(
        CrossSum& sum, const Triple& r, I32 unit, const Record& s, const Extra& extra) noexcept {
        return add_ray_pair(sum, r, unit, s, extra);
    }

    /// Velocity of one source from the single-pair form.
    __device__ static TENUON_FORCEINLINE Vec3d single(const Vec3d& p, const Group& g, double extra_rc2) noexcept {
        Path path(p - g.o, g.s.rc2() + extra_rc2);
        path.template ray<false>(g.d);
        return path.result(g.s.factor());
    }
};

__device__ TENUON_FORCEINLINE Vec3d load_row(const double* p, Index i) noexcept {
    const std::size_t base = static_cast<std::size_t>(i) * 3U;
    return {p[base], p[base + 1U], p[base + 2U]};
}

/// Strength and core of row j. A core radius array has priority over the scalar.
__device__ TENUON_FORCEINLINE SourceScalars load_scalars(
    const double* strength, const double* radius, double rc2, Index j, bool valid) noexcept {
    return {strength != nullptr ? strength[j] : 1.0, radius != nullptr ? radius[j] : rc2, valid, radius == nullptr};
}

/// Independent segments.
struct SegmentForm : SegmentSteps {
    using Sources = SegmentSourceView<double>;

    TENUON_HD static TENUON_FORCEINLINE Index count(const Sources& s) noexcept { return s.size; }

    __device__ static TENUON_FORCEINLINE Group load(const Sources& s, Index first, int lane) noexcept {
        const bool valid = first + lane < s.size;
        const Index j = valid ? first + lane : s.size - 1;
        return make_group(load_row(s.seg_a, j), load_row(s.seg_b, j),
                          load_scalars(s.strength, s.reg_radius, s.scalar_rc_sq, j, valid));
    }
};

/// Independent rays.
struct RayForm : RaySteps {
    using Sources = RaySourceView<double>;

    TENUON_HD static TENUON_FORCEINLINE Index count(const Sources& s) noexcept { return s.size; }

    __device__ static TENUON_FORCEINLINE Group load(const Sources& s, Index first, int lane) noexcept {
        const bool valid = first + lane < s.size;
        const Index j = valid ? first + lane : s.size - 1;
        return make_group(load_row(s.origin, j), load_row(s.direction, j),
                          load_scalars(s.strength, s.reg_radius, s.scalar_rc_sq, j, valid));
    }
};

/// Open polylines. The legs of a polyline have the same strength, and the end rays are the ray
/// from the last node minus the ray from the first node.
struct PolylineSources {
    OpenPolylineView<double> lines;
    bool segments;
    bool rays;

    /// Number of polylines, rounded up to full waves. All lanes of a wave then use the same leg.
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Index stride() const noexcept {
        return (lines.size + kLanes - 1) / kLanes * kLanes;
    }
};

struct PolylineLegForm : SegmentSteps {
    using Sources = PolylineSources;

    TENUON_HD static TENUON_FORCEINLINE Index count(const Sources& s) noexcept {
        return s.segments ? (s.lines.n_verts - 1) * s.stride() : 0;
    }

    __device__ static TENUON_FORCEINLINE Group load(const Sources& s, Index first, int lane) noexcept {
        const Index stride = s.stride();
        const Index leg = min_i(static_cast<Index>(static_cast<U32>(first) / static_cast<U32>(stride)),
                                s.lines.n_verts - 2);
        const Index row = first - leg * stride + lane;
        const bool valid = row < s.lines.size;
        const Index j = valid ? row : s.lines.size - 1;
        Group g = make_group(s.lines.load_vertex(j, leg), s.lines.load_vertex(j, leg + 1),
                             {s.lines.weight != nullptr ? s.lines.weight[j] : 1.0,
                              s.lines.rc2_src != nullptr ? s.lines.rc2_src[j] : s.lines.scalar_rc2, valid, true});
        g.id = s.lines.has_src_group() ? s.lines.load_src_group(j) : 0;
        return g;
    }
};

struct PolylineRayForm : RaySteps {
    using Sources = PolylineSources;

    TENUON_HD static TENUON_FORCEINLINE Index count(const Sources& s) noexcept {
        return s.rays ? 2 * s.stride() : 0;
    }

    __device__ static TENUON_FORCEINLINE Group load(const Sources& s, Index first, int lane) noexcept {
        const Index stride = s.stride();
        const bool last = first >= stride;
        const Index row = first - (last ? stride : 0) + lane;
        const bool valid = row < s.lines.size;
        const Index j = valid ? row : s.lines.size - 1;
        const double w = s.lines.weight != nullptr ? s.lines.weight[j] : 1.0;
        Group g = make_group(s.lines.load_vertex(j, last ? s.lines.n_verts - 1 : 0), load_row(s.lines.ray_dir, j),
                             {last ? w : -w, s.lines.rc2_src != nullptr ? s.lines.rc2_src[j] : s.lines.scalar_rc2,
                              valid, true});
        g.id = s.lines.has_src_group() ? s.lines.load_src_group(j) : 0;
        return g;
    }
};

/// Placeholder for the second source type of a kernel.
struct NoForm {};

/// Targets without a core radius: only the core of the source counts. The number kMostTargets is
/// the largest number of targets per wave whose data fits in the registers.
struct SourceCores {
    static constexpr int kMostTargets = 8;

    struct Core {
        [[nodiscard]] __device__ TENUON_FORCEINLINE NoExtraCore extra(I64) const noexcept { return {}; }
    };

    [[nodiscard]] __device__ TENUON_FORCEINLINE I32 core_field(Index) const noexcept { return 0; }
    [[nodiscard]] __device__ TENUON_FORCEINLINE Core core(Index) const noexcept { return {}; }
    [[nodiscard]] __device__ TENUON_FORCEINLINE double extra_rc2(Index, I64) const noexcept { return 0.0; }
};

/// Targets and results of a velocity sum.
struct VelocityOutput : SourceCores {
    tenuon::core::ConstVec3AoS<double> targets;
    tenuon::core::Vec3AoS<double> out;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Index size() const noexcept { return targets.size; }
    [[nodiscard]] __device__ TENUON_FORCEINLINE Vec3d target(Index i) const noexcept { return targets.load(i); }
    __device__ TENUON_FORCEINLINE void store(Index i, const Vec3d& v) const noexcept { out.store(i, v); }
};

/// Targets of the type Output that add a squared core radius to the sources of other groups.
template <typename Output>
struct WithTargetCores : Output {
    static constexpr int kMostTargets = 6;

    TargetCoreView<double> cores;

    struct Core {
        U64 m;
        I32 e;
        I64 id;

        [[nodiscard]] __device__ TENUON_FORCEINLINE ExtraCore extra(I64 source) const noexcept {
            return {m, id != source ? e : kNoCoreExponent};
        }
    };

    [[nodiscard]] __device__ TENUON_FORCEINLINE I64 group(Index i) const noexcept {
        return cores.target_group != nullptr ? static_cast<I64>(cores.target_group[i]) : cores.target_group_i64[i];
    }

    [[nodiscard]] __device__ TENUON_FORCEINLINE I32 core_field(Index i) const noexcept {
        return positive_field(cores.target_rc2[i]) >= 2047 ? 2047 : 0;
    }

    /// Core data in vector registers. The scalar registers cannot hold them for all targets.
    [[nodiscard]] __device__ TENUON_FORCEINLINE Core core(Index i) const noexcept {
        const Scalar c = make_scalar(cores.target_rc2[i]);
        return {lane_copy(c.m), lane_copy(c.e), lane_copy(group(i))};
    }

    [[nodiscard]] __device__ TENUON_FORCEINLINE double extra_rc2(Index i, I64 source) const noexcept {
        return group(i) != source ? cores.target_rc2[i] : 0.0;
    }
};

/// Targets and results of a normal velocity sum.
struct NormalVelocityOutput : SourceCores {
    OrientedTargetView<double> targets;
    double* TENUON_RESTRICT out;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Index size() const noexcept { return targets.size; }
    [[nodiscard]] __device__ TENUON_FORCEINLINE Vec3d target(Index i) const noexcept { return targets.load(i).pos; }
    __device__ TENUON_FORCEINLINE void store(Index i, const Vec3d& v) const noexcept {
        out[i] = tenuon::core::dot(v, targets.load(i).normal);
    }
};

/// Velocity sums over the sources of the policy First, and then of the policy Second. A wave
/// evaluates TARGETS targets. With SPLIT, the four waves of a block evaluate the same targets,
/// and each wave takes every fourth group of sources.
template <typename First, typename Second, typename Output, int TARGETS, bool SPLIT>
__global__ void __launch_bounds__(4 * kLanes) velocity_sum_fixed_kernel(
    [[maybe_unused]] Output output, [[maybe_unused]] typename First::Sources sources) {
#if TENUON_FIXED_POINT_F64
    __shared__ double sh_total[TARGETS][3][4 * kLanes];
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % kLanes;
    const int wave = first_lane(static_cast<I32>(threadIdx.x) / kLanes);
    const Index base = static_cast<Index>(blockIdx.x) * (SPLIT ? 1 : 4) * TARGETS + (SPLIT ? 0 : wave * TARGETS);
    const Index nt = output.size();
    const auto row = [&](int t) {
        const Index i = late_value(base) + t;
        return i < nt ? i : nt - 1;
    };
    const auto add_total = [&](int t, const Vec3d& v) {
        sh_total[t][0][thread] += v.x;
        sh_total[t][1][thread] += v.y;
        sh_total[t][2][thread] += v.z;
    };

    I32 top = 0;
    TENUON_UNROLL
    for (int t = 0; t < TARGETS; ++t) {
        top = max_i(top, max_i(largest_field(output.target(row(t))), output.core_field(row(t))));
        sh_total[t][0][thread] = 0.0;
        sh_total[t][1][thread] = 0.0;
        sh_total[t][2][thread] = 0.0;
    }
    top = first_lane(top);

    const auto add_sources = [&]<typename Form>(Form) {
        constexpr int kStep = (SPLIT ? 4 : 1) * kLanes;
        constexpr int kSumTerms = 64;
        constexpr int kSingleGroups = 15;
        const Index ns = Form::count(sources);
        Index j0 = SPLIT ? wave * kLanes : 0;
        int single_groups = 0;
        #pragma unroll 1
        while (j0 < ns) {
            typename Form::Group src = Form::load(sources, j0, lane);
            const I32 top_new = max_i(top, src.top);
            if ((static_cast<U32>(top_new - 64) >= 2047U - 64U) | (single_groups > 0)) [[unlikely]] {
                #pragma unroll 1
                for (int t = 0; t < TARGETS; ++t) {
                    if (src.s.valid) {
                        add_total(t, Form::single(output.target(row(t)), src, output.extra_rc2(row(t), src.id)));
                    }
                }
                j0 += kStep;
                single_groups = max_i(single_groups - 1, 0);
                continue;
            }

            // Integer form with the unit 2^(top - 1082) of the coordinates. The inner loop ends
            // at a group with a larger coordinate or a value that is not finite, when the sums
            // are full, and when many pairs are near.
            top = top_new;
            Triple q[TARGETS];
            typename Output::Core core[TARGETS];
            CrossSum sum[TARGETS];
            TENUON_UNROLL
            for (int t = 0; t < TARGETS; ++t) {
                q[t] = scalar_copy(to_units(output.target(row(t)), top));
                core[t] = output.core(row(t));
                sum[t] = CrossSum::zero();
            }
            int count = 0;
            int spare = TARGETS;  // targets without a near pair minus targets with one
            #pragma unroll 1
            do {
                const typename Form::Record rec = Form::record(src, top);
                U32 near = 0;
                TENUON_UNROLL
                for (int t = 0; t < TARGETS; ++t) {
                    const Triple p = t == 0 ? q[t] : scalar_after(q[t], sum[t - (t > 0)].z);
                    const Triple r = {p.x - rec.x.x, p.y - rec.x.y, p.z - rec.x.z};
                    near |= static_cast<U32>(Form::add(sum[t], r, top - 1082, rec, core[t].extra(src.id))) << t;
                }
                near = rec.live ? near : 0U;
                spare += TARGETS;
                if (any_lane(near != 0U)) [[unlikely]] {
                    spare -= 2 * __builtin_popcount(wave_or(near));
                    #pragma unroll 1
                    while (near != 0U) {
                        const int t = __builtin_ctz(near);
                        near &= near - 1U;
                        add_total(t, Form::single(output.target(row(t)), src, output.extra_rc2(row(t), src.id)));
                    }
                }
                ++count;
                j0 += kStep;
                src = Form::load(sources, min_i(j0, ns - 1), lane);
            } while ((j0 < ns) & (max_i(top, src.top) == top) & (count < kSumTerms) & (spare >= 0));
            single_groups = spare < 0 ? kSingleGroups : 0;

            const Factor scale = make_factor(tenuon::core::Math<double>::inv_4pi());
            TENUON_UNROLL
            for (int t = 0; t < TARGETS; ++t) {
                add_total(t, sum[t].value(scale));
            }
        }
    };
    add_sources(First{});
    if constexpr (!std::is_same_v<Second, NoForm>) {
        add_sources(Second{});
    }

    #pragma unroll 1
    for (int t = 0; t < TARGETS; ++t) {
        const Vec3d v = {wave_sum(sh_total[t][0][thread]), wave_sum(sh_total[t][1][thread]),
                         wave_sum(sh_total[t][2][thread])};
        if constexpr (SPLIT) {
            if (lane == 0) {
                sh_total[t][0][thread] = v.x;
                sh_total[t][1][thread] = v.y;
                sh_total[t][2][thread] = v.z;
            }
        } else if (lane == 0 && base + t < nt) {
            output.store(base + t, v);
        }
    }
    if constexpr (SPLIT) {
        __syncthreads();
        if (thread < TARGETS && base + thread < nt) {
            const auto part = [&](int c) {
                const double* s = sh_total[thread][c];
                return (s[0] + s[kLanes]) + (s[2 * kLanes] + s[3 * kLanes]);
            };
            output.store(base + thread, {part(0), part(1), part(2)});
        }
    }
#endif
}

/// Launch velocity_sum_fixed_kernel. The function is a template, so that only a translation
/// unit that calls it compiles the kernels.
template <typename First, typename Second = NoForm, typename Output>
void velocity_sum_fixed_rocm(
    const Output& output, const typename First::Sources& sources, const tenuon::core::Stream& stream) {
    constexpr int kBlock = 4 * kLanes;
    const std::int64_t nt = output.size();
    const auto launch = [&]<int TARGETS, bool SPLIT>() {
        const int per_block = (SPLIT ? 1 : 4) * TARGETS;
        const int grid = static_cast<int>((nt + per_block - 1) / per_block);
        velocity_sum_fixed_kernel<First, Second, Output, TARGETS, SPLIT>
            <<<grid, kBlock, 0, stream.native_handle()>>>(output, sources);
        TENUON_GPU_CHECK(cudaGetLastError());
    };
    std::int64_t terms = First::count(sources);
    if constexpr (!std::is_same_v<Second, NoForm>) {
        terms += Second::count(sources);
    }
    const std::int64_t units = tenuon::core::current_device_sm_count();
    if (terms < 2 * kBlock && nt >= 64 * units) {
        launch.template operator()<Output::kMostTargets, false>();
    } else if (nt < 24 * units) {
        launch.template operator()<2, true>();
    } else if (nt < 64 * units) {
        launch.template operator()<4, true>();
    } else if (nt < 128 * units) {
        launch.template operator()<6, true>();
    } else {
        launch.template operator()<Output::kMostTargets, true>();
    }
}

}  // namespace tenuon::ops::fixed

#endif  // TENUON_ROCM_DEVICE_COMPILATION
