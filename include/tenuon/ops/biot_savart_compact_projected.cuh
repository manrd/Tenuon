// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Float32 projected 2D sums (biot_savart_2d_proj), for GPUs with waves of 32 lanes.
//
// With the displacement r from a source to a target, the term of the pair is
//   (axis x r) . n g / (|r|^2 + rc2) = (r . m) g / (|r|^2 + rc2),    m = n x axis.
// The vector m depends on the target only. A pair then needs one reciprocal and about 13 other
// float32 operations.
//
// The kernel has the structure of biot_savart_compact_sums.cuh: one wave evaluates a few targets,
// each lane loads every 32nd source, and the sums have an error term. The operators with mixed
// precision use the same kernel with Real = double. A pair is "rare" when the reciprocal of its
// denominator is not a positive normal number, or when m is not finite. It uses the general form:
// a denominator above zero, or no term.

#include "tenuon/ops/biot_savart_compact_sums.cuh"

#if TENUON_ROCM_DEVICE_COMPILATION

namespace tenuon::ops::compact {

/// a x b. The error of each component is below two units in the last place.
__device__ TENUON_FORCEINLINE Vec3f accurate_cross(const Vec3f& a, const Vec3f& b) noexcept {
    // The second sum has the rounding error of the product c d.
    const auto minor = [](float p, float q, float c, float d) {
        const float w = c * d;
        return ::fmaf(p, q, -w) + ::fmaf(-c, d, w);
    };
    return {minor(a.y, b.z, a.z, b.y), minor(a.z, b.x, a.x, b.z), minor(a.x, b.y, a.y, b.x)};
}

/// Sources of the 32 lanes of a wave. id is the group of the source for the target cores.
template <typename Real>
struct LineSourceGroup {
    Vec3<Real> p;
    float strength;
    float rc2;
    I64 id;
    bool valid;
};

template <typename Real>
__device__ TENUON_FORCEINLINE LineSourceGroup<Real> load_line_sources(
    const Line2DSourceView<Real>& s, Index first, int lane) noexcept {
    const bool valid = first + lane < s.size;
    const Index j = valid ? first + lane : s.size - 1;
    const bool has_group = (s.src_group != nullptr) | (s.src_group_i64 != nullptr);
    return {load_row(s.sources, j), valid ? to_float(s.strength[j]) : 0.0f,
            to_float(s.rc2_src != nullptr ? s.rc2_src[j] : s.scalar_rc2),
            has_group ? detail::load_group_id(s.src_group, s.src_group_i64, j) : 0, valid};
}

/// Targets and results of a projected sum.
template <typename Real>
struct ProjectedOutput : SourceCores {
    static constexpr int kMostTargets = std::is_same_v<Real, double> ? 6 : 8;

    using Scalar = Real;

    OrientedTargetView<Real> targets;
    Vec3<Real> axis;
    float* TENUON_RESTRICT out;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Index size() const noexcept { return targets.size; }

    [[nodiscard]] __device__ TENUON_FORCEINLINE Vec3f direction(Index i) const noexcept {
        return accurate_cross(to_float(targets.load(i).normal), to_float(axis));
    }

    /// Position of the target. It is a NaN when the direction m is not finite, so that all pairs
    /// use the general form.
    [[nodiscard]] __device__ TENUON_FORCEINLINE Point<Real> point(Index i, const Vec3f& m) const noexcept {
        Point<Real> p = make_point(targets.load(i).pos);
        const bool finite = tenuon::core::Math<float>::isfinite((m.x + m.y) + m.z);
        p.hi.x = finite ? p.hi.x : std::numeric_limits<float>::quiet_NaN();
        return p;
    }

    /// Term of one pair from the general form, without the factor 1 / (2 pi).
    [[nodiscard]] __device__ TENUON_FORCEINLINE float single(
        Index i, const LineSourceGroup<Real>& s, float extra_rc2) const noexcept {
        using M = tenuon::core::Math<Real>;
        const OrientedTarget<Real> t = targets.load(i);
        if (M::isnan(t.pos.x) || M::isnan(t.pos.y) || M::isnan(t.pos.z)) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        const Vec3f r = rounded_difference(t.pos, s.p);
        const float d = tenuon::core::dot(r, r) + (s.rc2 + extra_rc2);
        const Vec3f v = tenuon::core::cross(to_float(axis), r);
        return d > 0.0f ? tenuon::core::dot(v, to_float(t.normal)) * (s.strength / d) : 0.0f;
    }
};

/// Projected sums. A wave evaluates TARGETS targets, and a lane adds PART terms in float32 before
/// it adds them to the sum with an error term. With SPLIT, the four waves of a block evaluate the
/// same targets, and each wave takes every fourth group of sources.
template <typename Output, int TARGETS, int PART, bool SPLIT>
__global__ void __launch_bounds__(4 * kLanes) projected_sum_compact_kernel(
    [[maybe_unused]] Output output, [[maybe_unused]] Line2DSourceView<typename Output::Scalar> sources) {
#if TENUON_FIXED_POINT_F64
    using Real = typename Output::Scalar;
    __shared__ ErrorSum sh_sum[TARGETS][4];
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
    Vec3f m[TARGETS];
    typename Output::Core core[TARGETS];
    ErrorSum sum[TARGETS];
    TENUON_UNROLL
    for (int t = 0; t < TARGETS; ++t) {
        m[t] = scalar_copy(output.direction(row(t)));
        q[t] = scalar_copy(output.point(row(t), m[t]));
        core[t] = output.core(row(t));
        sum[t] = ErrorSum::zero();
    }

    constexpr int kStep = (SPLIT ? 4 : 1) * kLanes;
    const Index ns = sources.size;
    Index j = SPLIT ? wave * kLanes : 0;
    if (j < ns) {
        LineSourceGroup<Real> src = load_line_sources(sources, j, lane);
        #pragma unroll 1
        do {
            float part[TARGETS];
            TENUON_UNROLL
            for (int t = 0; t < TARGETS; ++t) {
                part[t] = 0.0f;
            }
            int terms = 0;
            #pragma unroll 1
            do {
                const Point<Real> x = make_point(src.p);
                bool rare[TARGETS];
                bool any = false;
                TENUON_UNROLL
                for (int t = 0; t < TARGETS; ++t) {
                    const Point<Real> p = t == 0 ? q[t] : scalar_after(q[t], part[t - (t > 0)]);
                    const Vec3f r = difference(p, x);
                    const float d = ::fmaf(r.z, r.z, ::fmaf(r.y, r.y, ::fmaf(
                        r.x, r.x, add_core(src.rc2, 1.0f, core[t].extra(src.id)))));
                    const float k = quotient(dot(r, m[t]), d, rare[t]);
                    part[t] = ::fmaf(rare[t] ? 0.0f : k, src.strength, part[t]);
                    any |= rare[t];
                }
                if (any_lane(any & src.valid)) [[unlikely]] {
                    U32 todo = 0;
                    TENUON_UNROLL
                    for (int t = 0; t < TARGETS; ++t) {
                        todo |= rare[t] ? 1U << t : 0U;
                    }
                    todo = src.valid ? todo : 0U;
                    #pragma unroll 1
                    while (todo != 0U) {
                        const int t = __builtin_ctz(todo);
                        todo &= todo - 1U;
                        const float v = output.single(row(t), src, output.extra_rc2(row(t), src.id));
                        TENUON_UNROLL
                        for (int u = 0; u < TARGETS; ++u) {
                            part[u] = u == t ? part[u] + v : part[u];
                        }
                    }
                }
                ++terms;
                j += kStep;
                src = load_line_sources(sources, fixed::min_i(j, ns - 1), lane);
            } while ((j < ns) & (terms < PART));
            TENUON_UNROLL
            for (int t = 0; t < TARGETS; ++t) {
                sum[t].add(part[t]);
            }
        } while (j < ns);
    }

    TENUON_UNROLL
    for (int t = 0; t < TARGETS; ++t) {
        const ErrorSum v = wave_sum(sum[t]);
        if (lane == 0) {
            sh_sum[t][wave] = v;
        }
    }
    __syncthreads();
    // One thread for each target of the block.
    const Index i = (SPLIT ? base : base - wave * TARGETS) + thread;
    if (thread < (SPLIT ? 1 : 4) * TARGETS && i < nt) {
        ErrorSum v = sh_sum[thread % TARGETS][SPLIT ? 0 : thread / TARGETS];
        TENUON_UNROLL
        for (int w = 1; w < (SPLIT ? 4 : 1); ++w) {
            v.add(sh_sum[thread][w]);
        }
        output.out[i] = static_cast<float>(v.value() * 0.15915494309189533576888376337251436);  // 1 / (2 pi)
    }
#endif
}

/// Launch projected_sum_compact_kernel. The function is a template, so that only a translation
/// unit that calls it compiles the kernels.
template <int PART = kPartTerms, typename Real>
void projected_sum_compact_rocm(
    const OrientedTargetView<Real>& targets, const Line2DSourceView<Real>& sources, const Vec3<Real>& axis,
    const TargetCoreView<Real>& cores, float* TENUON_RESTRICT out, const tenuon::core::Stream& stream) {
    constexpr int kBlock = 4 * kLanes;
    const std::int64_t nt = targets.size;
    const std::int64_t units = tenuon::core::current_device_sm_count();
    const auto run = [&]<typename Output>(const Output& output) {
        const auto launch = [&]<int TARGETS, bool SPLIT>() {
            const int per_block = (SPLIT ? 1 : 4) * TARGETS;
            const int grid = static_cast<int>((nt + per_block - 1) / per_block);
            projected_sum_compact_kernel<Output, TARGETS, PART, SPLIT>
                <<<grid, kBlock, 0, stream.native_handle()>>>(output, sources);
            TENUON_GPU_CHECK(cudaGetLastError());
        };
        if (sources.size < 2 * kBlock && nt >= 64 * units) {
            launch.template operator()<Output::kMostTargets, false>();
        } else if (nt < 24 * units) {
            launch.template operator()<2, true>();
        } else if (nt < 64 * units) {
            launch.template operator()<4, true>();
        } else {
            launch.template operator()<Output::kMostTargets, true>();
        }
    };
    const ProjectedOutput<Real> output{{}, targets, axis, out};
    if (cores.use_cross_group && cores.target_rc2 != nullptr &&
        (cores.target_group != nullptr || cores.target_group_i64 != nullptr) &&
        (sources.src_group != nullptr || sources.src_group_i64 != nullptr)) {
        run(WithTargetCores<ProjectedOutput<Real>>{output, cores});
    } else {
        run(output);
    }
}

}  // namespace tenuon::ops::compact

#endif  // TENUON_ROCM_DEVICE_COMPILATION
