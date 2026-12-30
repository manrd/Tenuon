// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Float32 velocity sums over line-integral sources, for GPUs with waves of 32 lanes.
//
// The kernel has the structure of biot_savart_fixed_sums.cuh. One wave evaluates a few targets,
// and each lane loads every 32nd source. A lane first computes the record of its source
// (biot_savart_compact_pair.hpp), and all targets of the wave use it. A rare pair uses the forms
// in biot_savart.cuh.
//
// Sources and targets have the type Real. With Real = double, the operators have mixed precision:
// the kernel computes the differences of the coordinates from two float32 parts of each number,
// and all other operations are the same.
//
// A lane adds PART terms in float32 and then adds this part to a sum with an error term. The sum
// thus has the rounding errors of a few additions, for any number of sources. With PART = 1, each
// term goes to the sum with an error term, which has the accuracy of a float64 sum of float32
// terms. All sums have a fixed order, so the results are repeatable.
//
// Reference:
//   - P. Blanchard, N. J. Higham, T. Mary, "A class of fast and accurate summation algorithms",
//     SIAM Journal on Scientific Computing 42(3), 2020 (sums of blocks with an error term).

#include "tenuon/ops/biot_savart_compact_pair.hpp"
#include "tenuon/ops/fixed_lanes.cuh"

#if TENUON_ROCM_DEVICE_COMPILATION

namespace tenuon::ops::compact {

using fixed::any_lane;
using fixed::first_lane;
using fixed::I64;
using fixed::kLanes;
using fixed::late_value;
using tenuon::core::Index;
using tenuon::core::Vec3;

// ---------------------------------------------------------------------------
// Lane functions
// ---------------------------------------------------------------------------

/// Value of the first lane in a scalar register.
__device__ TENUON_FORCEINLINE float scalar_copy(float v) noexcept {
    return __builtin_bit_cast(float, fixed::scalar_copy(__builtin_bit_cast(I32, v)));
}

__device__ TENUON_FORCEINLINE Vec3f scalar_copy(const Vec3f& a) noexcept {
    return {scalar_copy(a.x), scalar_copy(a.y), scalar_copy(a.z)};
}

__device__ TENUON_FORCEINLINE Point<float> scalar_copy(const Point<float>& a) noexcept {
    return {scalar_copy(a.hi)};
}

__device__ TENUON_FORCEINLINE Point<double> scalar_copy(const Point<double>& a) noexcept {
    return {scalar_copy(a.hi), scalar_copy(a.lo)};
}

/// Copy of a value from scalar_copy() that the compiler computes after the vector value order
/// (see scalar_after() in biot_savart_fixed_sums.cuh).
__device__ TENUON_FORCEINLINE Vec3f scalar_after(Vec3f a, [[maybe_unused]] float order) noexcept {
#if TENUON_FIXED_POINT_F64
    __asm__("" : "+s"(a.x), "+s"(a.y), "+s"(a.z) : "v"(order));
#endif
    return a;
}

__device__ TENUON_FORCEINLINE Point<float> scalar_after(const Point<float>& a, float order) noexcept {
    return {scalar_after(a.hi, order)};
}

__device__ TENUON_FORCEINLINE Point<double> scalar_after(const Point<double>& a, float order) noexcept {
    return {scalar_after(a.hi, order), a.lo};
}

/// Sum of the 32 lanes in a fixed order. All lanes must make this call.
__device__ TENUON_FORCEINLINE ErrorSum wave_sum(ErrorSum v) noexcept {
#if TENUON_FIXED_POINT_F64
    auto step = [](ErrorSum a, auto control) {
        constexpr unsigned int c = decltype(control)::value;
        const I32 s = __builtin_bit_cast(I32, a.sum);
        const I32 e = __builtin_bit_cast(I32, a.error);
        a.add(ErrorSum{__builtin_bit_cast(float, __builtin_amdgcn_update_dpp(s, s, c, 0xF, 0xF, true)),
                       __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(e, e, c, 0xF, 0xF, true))});
        return a;
    };
    // Lane patterns of the DPP control as in fixed_lanes.cuh.
    v = step(v, std::integral_constant<unsigned int, 0xB1>{});
    v = step(v, std::integral_constant<unsigned int, 0x4E>{});
    v = step(v, std::integral_constant<unsigned int, 0x141>{});
    v = step(v, std::integral_constant<unsigned int, 0x140>{});
    auto lane = [&](int i) {
        return ErrorSum{__builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(I32, v.sum), i)),
                        __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(I32, v.error), i))};
    };
    ErrorSum s = lane(0);
    s.add(lane(16));
    return s;
#else
    return v;
#endif
}

// ---------------------------------------------------------------------------
// Sources
// ---------------------------------------------------------------------------

template <typename Real>
__device__ TENUON_FORCEINLINE Vec3<Real> load_row(const Real* p, Index i) noexcept {
    const std::size_t base = static_cast<std::size_t>(i) * 3U;
    return {p[base], p[base + 1U], p[base + 2U]};
}

template <typename Real>
__device__ TENUON_FORCEINLINE Vec3f to_float(const Vec3<Real>& a) noexcept {
    return {to_float(a.x), to_float(a.y), to_float(a.z)};
}

/// Difference of two points for the forms in biot_savart.cuh.
template <typename Real>
__device__ TENUON_FORCEINLINE Vec3f rounded_difference(const Vec3<Real>& a, const Vec3<Real>& b) noexcept {
    return {static_cast<float>(a.x - b.x), static_cast<float>(a.y - b.y), static_cast<float>(a.z - b.z)};
}

/// Segments of the 32 lanes of a wave. id is the group of the source for the target cores.
template <typename Real>
struct SegmentGroup {
    Vec3<Real> a, b;
    SourceScalars s;
    I64 id;
};

/// Steps that are equal for all sources with straight segments.
template <typename Real>
struct SegmentSteps {
    using Group = SegmentGroup<Real>;
    using Record = SegmentRecord<Real>;

    __device__ static TENUON_FORCEINLINE Record record(const Group& g) noexcept {
        return make_segment_record(make_point(g.a), make_point(g.b), g.s);
    }

    template <typename Extra>
    __device__ static TENUON_FORCEINLINE Term term(
        const Point<Real>& p, const Record& s, const Extra& extra) noexcept {
        return segment_term(p, s, extra);
    }

    /// Velocity of one source from the general form, without the factor 1 / (4 pi).
    template <Regularization REG = Regularization::FiniteScully>
    __device__ static TENUON_FORCEINLINE Vec3f single(const Vec3<Real>& p, const Group& g, float extra_rc2) noexcept {
        const Vec3f r1 = rounded_difference(p, g.a);
        const Vec3f r2 = rounded_difference(p, g.b);
        const Vec3f r0 = rounded_difference(g.b, g.a);
        if ((r0.x == 0.0f) & (r0.y == 0.0f) & (r0.z == 0.0f)) {
            return Vec3f::zero();
        }
        const float d1 = tenuon::core::dot(r1, r1);
        const float d2 = tenuon::core::dot(r2, r2);
        const float eps = (REG == Regularization::FiniteScully) ? tenuon::core::Math<float>::eps_floor() : 0.0f;
        return eval_biot_savart_segment_from_r<float, REG>(
                   r1, d1, ::sqrtf(d1 + eps), r2, d2, ::sqrtf(d2 + eps), r0, tenuon::core::dot(r0, r0),
                   g.s.rc2 + extra_rc2) * g.s.strength;
    }
};

/// Rays of the 32 lanes of a wave.
template <typename Real>
struct RayGroup {
    Vec3<Real> o;
    Vec3f d;
    SourceScalars s;
    I64 id;
};

/// Steps that are equal for all sources with rays.
template <typename Real>
struct RaySteps {
    using Group = RayGroup<Real>;
    using Record = RayRecord<Real>;

    __device__ static TENUON_FORCEINLINE Record record(const Group& g) noexcept {
        return make_ray_record(make_point(g.o), g.d, g.s);
    }

    template <typename Extra>
    __device__ static TENUON_FORCEINLINE Term term(
        const Point<Real>& p, const Record& s, const Extra& extra) noexcept {
        return ray_term(p, s, extra);
    }

    template <Regularization REG = Regularization::FiniteScully>
    __device__ static TENUON_FORCEINLINE Vec3f single(const Vec3<Real>& p, const Group& g, float extra_rc2) noexcept {
        const Vec3f r = rounded_difference(p, g.o);
        const float d = tenuon::core::dot(r, r);
        const float eps = (REG == Regularization::FiniteScully) ? tenuon::core::Math<float>::eps_floor() : 0.0f;
        return eval_biot_savart_ray_from_r<float, REG>(
                   r, d, ::sqrtf(d + eps), g.d, g.s.rc2 + extra_rc2) *
               g.s.strength;
    }
};

/// Strength and core of row j. A core radius array has priority over the scalar.
template <typename Real>
__device__ TENUON_FORCEINLINE SourceScalars load_scalars(
    const Real* strength, const Real* radius, Real rc2, Index j, bool valid) noexcept {
    const float r = radius != nullptr ? to_float(radius[j]) : 0.0f;
    return {strength != nullptr ? to_float(strength[j]) : 1.0f, radius != nullptr ? r * r : to_float(rc2), valid};
}

/// True for a row number from zero to size - 1.
TENUON_HD TENUON_FORCEINLINE constexpr bool in_range(Index i, Index size) noexcept {
    return static_cast<U32>(i) < static_cast<U32>(size);
}

/// Independent segments.
template <typename Real>
struct SegmentForm : SegmentSteps<Real> {
    using Sources = SegmentSourceView<Real>;
    using Group = SegmentGroup<Real>;

    TENUON_HD static TENUON_FORCEINLINE Index count(const Sources& s) noexcept { return s.size; }

    __device__ static TENUON_FORCEINLINE Group load(const Sources& s, Index first, int lane) noexcept {
        const bool valid = in_range(first + lane, s.size);
        const Index j = valid ? first + lane : s.size - 1;
        return {load_row(s.seg_a, j), load_row(s.seg_b, j),
                load_scalars(s.strength, s.reg_radius, s.scalar_rc_sq, j, valid), 0};
    }
};

/// Independent rays.
template <typename Real>
struct RayForm : RaySteps<Real> {
    using Sources = RaySourceView<Real>;
    using Group = RayGroup<Real>;

    TENUON_HD static TENUON_FORCEINLINE Index count(const Sources& s) noexcept { return s.size; }

    __device__ static TENUON_FORCEINLINE Group load(const Sources& s, Index first, int lane) noexcept {
        const bool valid = in_range(first + lane, s.size);
        const Index j = valid ? first + lane : s.size - 1;
        return {load_row(s.origin, j), to_float(load_row(s.direction, j)),
                load_scalars(s.strength, s.reg_radius, s.scalar_rc_sq, j, valid), 0};
    }
};

/// Open polylines. The legs of a polyline have the same strength, and the end rays are the ray
/// from the last node minus the ray from the first node.
template <typename Real>
struct PolylineSources {
    OpenPolylineView<Real> lines;
    bool segments;
    bool rays;

    /// Number of polylines, rounded up to full waves. All lanes of a wave then use the same leg.
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Index stride() const noexcept {
        return (lines.size + kLanes - 1) / kLanes * kLanes;
    }
};

template <typename Real>
__device__ TENUON_FORCEINLINE SourceScalars load_scalars(
    const OpenPolylineView<Real>& lines, Index j, bool valid) noexcept {
    return {lines.weight != nullptr ? to_float(lines.weight[j]) : 1.0f,
            to_float(lines.rc2_src != nullptr ? lines.rc2_src[j] : lines.scalar_rc2), valid};
}

template <typename Real>
struct PolylineLegForm : SegmentSteps<Real> {
    using Sources = PolylineSources<Real>;
    using Group = SegmentGroup<Real>;

    TENUON_HD static TENUON_FORCEINLINE Index count(const Sources& s) noexcept {
        return s.segments ? (s.lines.n_verts - 1) * s.stride() : 0;
    }

    __device__ static TENUON_FORCEINLINE Group load(const Sources& s, Index first, int lane) noexcept {
        const Index stride = s.stride();
        const Index leg = fixed::min_i(static_cast<Index>(static_cast<U32>(first) / static_cast<U32>(stride)),
                                       s.lines.n_verts - 2);
        const Index row = first - leg * stride + lane;
        const bool valid = row < s.lines.size;
        const Index j = valid ? row : s.lines.size - 1;
        return {s.lines.load_vertex(j, leg), s.lines.load_vertex(j, leg + 1), load_scalars(s.lines, j, valid),
                s.lines.has_src_group() ? s.lines.load_src_group(j) : 0};
    }
};

template <typename Real>
struct PolylineRayForm : RaySteps<Real> {
    using Sources = PolylineSources<Real>;
    using Group = RayGroup<Real>;

    TENUON_HD static TENUON_FORCEINLINE Index count(const Sources& s) noexcept {
        return s.rays ? 2 * s.stride() : 0;
    }

    __device__ static TENUON_FORCEINLINE Group load(const Sources& s, Index first, int lane) noexcept {
        const Index stride = s.stride();
        const bool last = first >= stride;
        const Index row = first - (last ? stride : 0) + lane;
        const bool valid = row < s.lines.size;
        const Index j = valid ? row : s.lines.size - 1;
        SourceScalars scalars = load_scalars(s.lines, j, valid);
        scalars.strength = last ? scalars.strength : -scalars.strength;
        return {s.lines.load_vertex(j, last ? s.lines.n_verts - 1 : 0), to_float(load_row(s.lines.ray_dir, j)),
                scalars, s.lines.has_src_group() ? s.lines.load_src_group(j) : 0};
    }
};

/// The sources of the policy Form, where the core radius is a cutoff distance. A source with a
/// strength that is not finite has no effect, as in the forms in biot_savart.cuh.
template <typename Form>
struct WithCutoff : Form {
    __device__ static TENUON_FORCEINLINE typename Form::Record record(typename Form::Group g) noexcept {
        g.s.valid = g.s.valid && !tenuon::core::Math<float>::isinf(g.s.strength);
        return Form::record(g);
    }

    template <typename Target, typename Extra>
    __device__ static TENUON_FORCEINLINE Term term(
        const Target& p, const typename Form::Record& s, const Extra& extra) noexcept {
        return Form::term(p, s, Cutoff<Extra>{extra});
    }

    template <typename Real>
    __device__ static TENUON_FORCEINLINE Vec3f single(
        const Vec3<Real>& p, const typename Form::Group& g, float extra_rc2) noexcept {
        return Form::template single<Regularization::Cutoff>(p, g, extra_rc2);
    }
};

/// Placeholder for the second source type of a kernel.
struct NoForm {};

// ---------------------------------------------------------------------------
// Targets and results
// ---------------------------------------------------------------------------

/// Targets without a core radius. The number kMostTargets is the largest number of targets per
/// wave whose data fits in the scalar registers.
struct SourceCores {
    static constexpr int kMostTargets = 8;

    struct Core {
        [[nodiscard]] __device__ TENUON_FORCEINLINE NoExtraCore extra(I64) const noexcept { return {}; }
    };

    [[nodiscard]] __device__ TENUON_FORCEINLINE Core core(Index) const noexcept { return {}; }
    [[nodiscard]] __device__ TENUON_FORCEINLINE float extra_rc2(Index, I64) const noexcept { return 0.0f; }
};

/// Targets and results of a velocity sum.
template <typename Real>
struct VelocityOutput : SourceCores {
    using Scalar = Real;

    tenuon::core::ConstVec3AoS<Real> targets;
    tenuon::core::Vec3AoS<float> out;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Index size() const noexcept { return targets.size; }
    [[nodiscard]] __device__ TENUON_FORCEINLINE Vec3<Real> target(Index i) const noexcept { return targets.load(i); }
    __device__ TENUON_FORCEINLINE void store(Index i, const Vec3<double>& v) const noexcept {
        out.store(i, {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)});
    }
};

/// Targets and results of a normal velocity sum.
template <typename Real>
struct NormalVelocityOutput : SourceCores {
    using Scalar = Real;

    OrientedTargetView<Real> targets;
    float* TENUON_RESTRICT out;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Index size() const noexcept { return targets.size; }
    [[nodiscard]] __device__ TENUON_FORCEINLINE Vec3<Real> target(Index i) const noexcept { return targets.load(i).pos; }
    __device__ TENUON_FORCEINLINE void store(Index i, const Vec3<double>& v) const noexcept {
        const Vec3<Real> n = targets.load(i).normal;
        out[i] = static_cast<float>(v.x * n.x + v.y * n.y + v.z * n.z);
    }
};

/// Targets of the type Output that add a squared core radius to the sources of other groups.
template <typename Output>
struct WithTargetCores : Output {
    static constexpr int kMostTargets = std::is_same_v<typename Output::Scalar, double> ? 4 : 6;

    TargetCoreView<typename Output::Scalar> cores;

    struct Core {
        float rc2;
        I64 id;

        [[nodiscard]] __device__ TENUON_FORCEINLINE ExtraCore extra(I64 source) const noexcept {
            return {id != source ? rc2 : 0.0f};
        }
    };

    [[nodiscard]] __device__ TENUON_FORCEINLINE I64 group(Index i) const noexcept {
        return cores.target_group != nullptr ? static_cast<I64>(cores.target_group[i]) : cores.target_group_i64[i];
    }

    [[nodiscard]] __device__ TENUON_FORCEINLINE Core core(Index i) const noexcept {
        return {scalar_copy(to_float(cores.target_rc2[i])), fixed::scalar_copy(group(i))};
    }

    [[nodiscard]] __device__ TENUON_FORCEINLINE float extra_rc2(Index i, I64 source) const noexcept {
        return group(i) != source ? to_float(cores.target_rc2[i]) : 0.0f;
    }
};

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------

/// Velocity sums over the sources of the policy First, and then of the policy Second. A wave
/// evaluates TARGETS targets. With SPLIT, the four waves of a block evaluate the same targets,
/// and each wave takes every fourth group of sources.
template <typename First, typename Second, typename Output, int TARGETS, int PART, bool SPLIT>
__global__ void __launch_bounds__(4 * kLanes) velocity_sum_compact_kernel(
    [[maybe_unused]] Output output, [[maybe_unused]] typename First::Sources sources) {
#if TENUON_FIXED_POINT_F64
    using Real = typename Output::Scalar;
    __shared__ ErrorSum sh_sum[TARGETS][3][4];
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % kLanes;
    const int wave = first_lane(static_cast<I32>(threadIdx.x) / kLanes);
    const Index base = static_cast<Index>(blockIdx.x) * (SPLIT ? 1 : 4) * TARGETS + (SPLIT ? 0 : wave * TARGETS);
    const Index nt = output.size();
    const auto row = [&](int t) {
        const Index i = late_value(base) + t;
        return i < nt ? i : nt - 1;
    };

    Point<Real> q[TARGETS];
    typename Output::Core core[TARGETS];
    ErrorSum sum[TARGETS][3];
    TENUON_UNROLL
    for (int t = 0; t < TARGETS; ++t) {
        q[t] = scalar_copy(make_point(output.target(row(t))));
        core[t] = output.core(row(t));
        sum[t][0] = sum[t][1] = sum[t][2] = ErrorSum::zero();
    }

    const auto add_sources = [&]<typename Form>(Form) {
        constexpr int kStep = (SPLIT ? 4 : 1) * kLanes;
        const Index ns = Form::count(sources);
        Index j = SPLIT ? wave * kLanes : 0;
        if (j >= ns) {
            return;
        }
        typename Form::Group src = Form::load(sources, j, lane);
        #pragma unroll 1
        do {
            Vec3f part[TARGETS];
            TENUON_UNROLL
            for (int t = 0; t < TARGETS; ++t) {
                part[t] = Vec3f::zero();
            }
            int terms = 0;
            #pragma unroll 1
            do {
                const typename Form::Record rec = Form::record(src);
                bool rare[TARGETS];
                bool any = false;
                TENUON_UNROLL
                for (int t = 0; t < TARGETS; ++t) {
                    const Point<Real> p = t == 0 ? q[t] : scalar_after(q[t], part[t - (t > 0)].z);
                    const Term v = Form::term(p, rec, core[t].extra(src.id));
                    part[t] = {::fmaf(v.f, v.c.x, part[t].x), ::fmaf(v.f, v.c.y, part[t].y),
                               ::fmaf(v.f, v.c.z, part[t].z)};
                    rare[t] = v.rare;
                    any |= v.rare;
                }
                if (any_lane(any & rec.live)) [[unlikely]] {
                    U32 todo = 0;
                    TENUON_UNROLL
                    for (int t = 0; t < TARGETS; ++t) {
                        todo |= rare[t] ? 1U << t : 0U;
                    }
                    todo = rec.live ? todo : 0U;
                    #pragma unroll 1
                    while (todo != 0U) {
                        const int t = __builtin_ctz(todo);
                        todo &= todo - 1U;
                        const Vec3f v = Form::single(output.target(row(t)), src, output.extra_rc2(row(t), src.id));
                        TENUON_UNROLL
                        for (int u = 0; u < TARGETS; ++u) {
                            part[u].x = u == t ? part[u].x + v.x : part[u].x;
                            part[u].y = u == t ? part[u].y + v.y : part[u].y;
                            part[u].z = u == t ? part[u].z + v.z : part[u].z;
                        }
                    }
                }
                ++terms;
                j += kStep;
                src = Form::load(sources, fixed::min_i(j, ns - 1), lane);
            } while ((j < ns) & (terms < PART));
            TENUON_UNROLL
            for (int t = 0; t < TARGETS; ++t) {
                sum[t][0].add(part[t].x);
                sum[t][1].add(part[t].y);
                sum[t][2].add(part[t].z);
            }
        } while (j < ns);
    };
    add_sources(First{});
    if constexpr (!std::is_same_v<Second, NoForm>) {
        add_sources(Second{});
    }

    TENUON_UNROLL
    for (int t = 0; t < TARGETS; ++t) {
        TENUON_UNROLL
        for (int c = 0; c < 3; ++c) {
            const ErrorSum v = wave_sum(sum[t][c]);
            if (lane == 0) {
                sh_sum[t][c][wave] = v;
            }
        }
    }
    __syncthreads();
    // One thread for each target of the block.
    const Index i = (SPLIT ? base : base - wave * TARGETS) + thread;
    if (thread < (SPLIT ? 1 : 4) * TARGETS && i < nt) {
        constexpr double kFactor = 0.079577471545947667884441881686257181;  // 1 / (4 pi)
        const auto total = [&](int c) {
            ErrorSum v = sh_sum[thread % TARGETS][c][SPLIT ? 0 : thread / TARGETS];
            TENUON_UNROLL
            for (int w = 1; w < (SPLIT ? 4 : 1); ++w) {
                v.add(sh_sum[thread][c][w]);
            }
            return v.value() * kFactor;
        };
        output.store(i, {total(0), total(1), total(2)});
    }
#endif
}

/// Number of terms that a lane adds in float32 before it adds them to the sum with an error term.
inline constexpr int kPartTerms = 16;

/// Launch velocity_sum_compact_kernel. The function is a template, so that only a translation
/// unit that calls it compiles the kernels.
template <typename First, typename Second = NoForm, int PART = kPartTerms, typename Output>
void velocity_sum_compact_rocm(
    const Output& output, const typename First::Sources& sources, const tenuon::core::Stream& stream) {
    constexpr int kBlock = 4 * kLanes;
    const std::int64_t nt = output.size();
    const auto launch = [&]<int TARGETS, bool SPLIT>() {
        const int per_block = (SPLIT ? 1 : 4) * TARGETS;
        const int grid = static_cast<int>((nt + per_block - 1) / per_block);
        velocity_sum_compact_kernel<First, Second, Output, TARGETS, PART, SPLIT>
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
    } else {
        launch.template operator()<Output::kMostTargets, true>();
    }
}

}  // namespace tenuon::ops::compact

#endif  // TENUON_ROCM_DEVICE_COMPILATION
