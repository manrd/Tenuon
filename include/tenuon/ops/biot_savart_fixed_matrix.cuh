// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Float64 influence matrices and tensors of line-integral sources in block fixed-point
// arithmetic, for GPUs with a slow float64 unit.
//
// One wave of 32 lanes evaluates a few targets, and each lane has one column. The path of a
// column has one or more parts (segments and rays). For each part, a lane computes the record of
// biot_savart_fixed_pair.hpp once, and all targets of the wave use it. The integer sum has all
// parts of an entry, and the product with the target normal is an integer product. Only the
// result is a float64 number.
//
// A part uses the form for single pairs when the record form cannot evaluate it accurately, or
// when an operand is infinite or NaN (see biot_savart_fixed_sums.cuh). The lane adds this part
// to the entry in float64 arithmetic. When more than half of the parts of a unit of work need
// that form, the wave uses only that form for the next units. The order of all sums is fixed, so
// the results are repeatable.

#include "tenuon/core/kernel_args.hpp"
#include "tenuon/ops/biot_savart_fixed_sums.cuh"

#if TENUON_ROCM_DEVICE_COMPILATION

namespace tenuon::ops::fixed {

/// One segment for each column.
struct SegmentColumns {
    using Sources = SegmentSourceView<double>;

    TENUON_HD static TENUON_FORCEINLINE Index count(const Sources& s) noexcept { return s.size; }

    /// Call f(steps, group) for each part of the 32 columns from the column first. The sources s
    /// are in the argument memory of the kernel.
    template <typename Function>
    __device__ static TENUON_FORCEINLINE void for_each_part(
        const Sources& s, Index first, int lane, const Function& f) noexcept {
        f(SegmentSteps{}, SegmentForm::load(s, first, lane));
    }
};

/// One ray for each column.
struct RayColumns {
    using Sources = RaySourceView<double>;

    TENUON_HD static TENUON_FORCEINLINE Index count(const Sources& s) noexcept { return s.size; }

    template <typename Function>
    __device__ static TENUON_FORCEINLINE void for_each_part(
        const Sources& s, Index first, int lane, const Function& f) noexcept {
        f(RaySteps{}, RayForm::load(s, first, lane));
    }
};

/// Sources and column lists of an open-polyline matrix. Without lists, column c has the polyline
/// c. With lists, it has the polylines col_src[k] for col_ptr[c] <= k < col_ptr[c + 1].
struct PolylineColumnSources {
    PolylineSources paths;
    Index cols;
    const std::int32_t* TENUON_RESTRICT col_ptr;
    const std::int32_t* TENUON_RESTRICT col_src;
};

template <bool LISTS>
struct PolylineColumns {
    using Sources = PolylineColumnSources;

    TENUON_HD static TENUON_FORCEINLINE Index count(const Sources& s) noexcept { return s.cols; }

    template <typename Function>
    __device__ static TENUON_FORCEINLINE void for_each_part(
        const Sources& s, Index first, int lane, const Function& f) noexcept {
        const Index column = first + lane;
        const bool inside = column < s.cols;
        if constexpr (LISTS) {
            const Index c = inside ? column : 0;
            const I32 begin = s.col_ptr[c];
            const I32 paths = inside ? s.col_ptr[c + 1] - begin : 0;
            const I32 most = wave_max(paths);
            #pragma unroll 1
            for (I32 k = 0; k < most; ++k) {
                // A lane without a path reads an entry that exists, and does not use it.
                const bool valid = k < paths;
                path_parts(s.paths, static_cast<Index>(s.col_src[valid ? begin + k : 0]), valid, f);
            }
        } else {
            path_parts(s.paths, inside ? column : s.cols - 1, inside, f);
        }
    }

private:
    /// Parts of the polyline j: the end rays and the legs.
    template <typename Function>
    __device__ static TENUON_FORCEINLINE void path_parts(
        const PolylineSources& s, Index j, bool valid, const Function& f) noexcept {
        #pragma unroll 1
        for (I32 end = 0; end < (s.rays ? 2 : 0); ++end) {
            const OpenPolylineView<double>& lines = tenuon::core::reload_kernel_argument(s.lines);
            SourceScalars scalars = load_scalars(lines, j, valid);
            scalars.strength = end != 0 ? scalars.strength : -scalars.strength;
            RayGroup ray = RaySteps::make_group(lines.load_vertex(j, end != 0 ? lines.n_verts - 1 : 0),
                                                load_row(lines.ray_dir, j), scalars);
            ray.id = lines.has_src_group() ? lines.load_src_group(j) : 0;
            f(RaySteps{}, ray);
        }
        #pragma unroll 1
        for (Index m = 1; m < (s.segments ? s.lines.n_verts : 0); ++m) {
            const OpenPolylineView<double>& lines = tenuon::core::reload_kernel_argument(s.lines);
            SegmentGroup leg = SegmentSteps::make_group(lines.load_vertex(j, m - 1), lines.load_vertex(j, m),
                                                        load_scalars(lines, j, valid));
            leg.id = lines.has_src_group() ? lines.load_src_group(j) : 0;
            f(SegmentSteps{}, leg);
        }
    }

    __device__ static TENUON_FORCEINLINE SourceScalars load_scalars(
        const OpenPolylineView<double>& lines, Index j, bool valid) noexcept {
        return {lines.weight != nullptr ? lines.weight[j] : 1.0,
                lines.rc2_src != nullptr ? lines.rc2_src[j] : lines.scalar_rc2, valid, true};
    }
};

/// Entries of a matrix: the velocity of a column times the target normal.
struct MatrixOutput : SourceCores {
    OrientedTargetView<double> targets;
    tenuon::core::MatrixView<double> out;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Index size() const noexcept { return targets.size; }
    [[nodiscard]] __device__ TENUON_FORCEINLINE Vec3d target(Index i) const noexcept { return targets.load(i).pos; }

    /// 2047 when the row i needs float64 arithmetic for its result.
    [[nodiscard]] __device__ TENUON_FORCEINLINE I32 row_field(Index i) const noexcept {
        return largest_field(targets.load(i).normal) >= 2047 ? 2047 : 0;
    }

    __device__ TENUON_FORCEINLINE void store(Index i, Index c, const CrossSum& v, const Factor& s) const noexcept {
        out.at(i, c) = v.dot(targets.load(i).normal, s);
    }

    __device__ TENUON_FORCEINLINE void add(Index i, Index c, const Vec3d& v) const noexcept {
        out.at(i, c) += tenuon::core::dot(v, targets.load(i).normal);
    }
};

/// Entries of a tensor: the three velocity components of a column.
struct TensorOutput : SourceCores {
    tenuon::core::ConstVec3AoS<double> targets;
    double* TENUON_RESTRICT out;
    Index cols;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Index size() const noexcept { return targets.size; }
    [[nodiscard]] __device__ TENUON_FORCEINLINE Vec3d target(Index i) const noexcept { return targets.load(i); }
    [[nodiscard]] __device__ TENUON_FORCEINLINE I32 row_field(Index) const noexcept { return 0; }

    __device__ TENUON_FORCEINLINE void store(Index i, Index c, const CrossSum& v, const Factor& s) const noexcept {
        double* e = entry(i, c);
        const Vec3d u = v.value(s);
        e[0] = u.x;
        e[1] = u.y;
        e[2] = u.z;
    }

    __device__ TENUON_FORCEINLINE void add(Index i, Index c, const Vec3d& v) const noexcept {
        double* e = entry(i, c);
        e[0] += v.x;
        e[1] += v.y;
        e[2] += v.z;
    }

private:
    [[nodiscard]] __device__ TENUON_FORCEINLINE double* entry(Index i, Index c) const noexcept {
        return out + (static_cast<std::size_t>(i) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c)) * 3U;
    }
};

/// Arguments of the kernel. A unit of work is one group of targets and one group of 32 columns. A
/// wave takes units that are next to each other, and the group of columns runs fastest.
template <typename Columns, typename Output>
struct MatrixArguments {
    Output output;
    typename Columns::Sources sources;
    I32 units;
    I32 per_wave;
};

/// The scalar registers have the coordinates of the targets, so the kernel reads its arguments
/// again at each use (reload_kernel_argument).
template <typename Columns, typename Output, int TARGETS>
__global__ void __launch_bounds__(4 * kLanes) velocity_matrix_fixed_kernel(
    [[maybe_unused]] MatrixArguments<Columns, Output> by_value) {
#if TENUON_FIXED_POINT_F64
    using tenuon::core::reload_kernel_argument;
    constexpr int kSumTerms = 31;
    constexpr int kSingleUnits = 15;
    __shared__ double sh_part[TARGETS][3][4 * kLanes];
    const auto& args = tenuon::core::kernel_argument_block(by_value);
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % kLanes;
    const int wave = first_lane(static_cast<I32>(threadIdx.x) / kLanes);
    const I32 groups = static_cast<I32>((Columns::count(args.sources) + kLanes - 1) / kLanes);
    I32 unit = min_i((4 * static_cast<I32>(blockIdx.x) + wave) * args.per_wave, args.units);
    const I32 last = min_i(unit + args.per_wave, args.units);
    int single_units = 0;

    #pragma unroll 1
    while (unit < last) {
        const Index base = static_cast<Index>(unit / groups) * TARGETS;
        I32 group = unit % groups;
        // The last group of targets can have fewer rows. It then uses the last row more than once.
        const auto row = [&](const Output& output, int t) {
            return min_i(late_value(base) + t, output.size() - 1);
        };
        I32 rows_top = 0;
        typename Output::Core core[TARGETS];
        {
            const Output& output = reload_kernel_argument(args.output);
            TENUON_UNROLL
            for (int t = 0; t < TARGETS; ++t) {
                const Index i = row(output, t);
                rows_top = max_i(max_i(rows_top, largest_field(output.target(i))),
                                 max_i(output.core_field(i), output.row_field(i)));
                core[t] = output.core(i);
            }
            rows_top = first_lane(rows_top);
        }

        // The coordinates have the unit 2^(top - 1082). A larger coordinate changes the unit.
        I32 top = 0;
        Triple q[TARGETS] = {};
        #pragma unroll 1
        do {
            CrossSum sum[TARGETS];
            TENUON_UNROLL
            for (int t = 0; t < TARGETS; ++t) {
                sum[t] = CrossSum::zero();
            }
            U32 parts = 0;  // targets with a part in sh_part
            int terms = 0;
            int spare = 0;  // record parts minus single-pair parts
            const auto add_part = [&]<typename Steps>(Steps, const typename Steps::Group& src) {
                const I32 need = max_i(rows_top, src.top);
                U32 single = src.s.valid ? (1U << TARGETS) - 1U : 0U;
                if ((static_cast<U32>(need - 64) < 2047U - 64U) & (single_units == 0)) [[likely]] {
                    if (need > top) {
                        top = need;
                        const Output& output = reload_kernel_argument(args.output);
                        TENUON_UNROLL
                        for (int t = 0; t < TARGETS; ++t) {
                            q[t] = scalar_copy(to_units(output.target(row(output, t)), top));
                        }
                    }
                    if (terms == kSumTerms) [[unlikely]] {
                        terms = 1;
                        TENUON_UNROLL
                        for (int t = 0; t < TARGETS; ++t) {
                            sum[t].make_room();
                        }
                    }
                    ++terms;
                    const typename Steps::Record rec = Steps::record(src, top);
                    U32 near = 0;
                    TENUON_UNROLL
                    for (int t = 0; t < TARGETS; ++t) {
                        const Triple p = t == 0 ? q[t] : scalar_after(q[t], sum[t - (t > 0)].z);
                        const Triple r = {p.x - rec.x.x, p.y - rec.x.y, p.z - rec.x.z};
                        near |= static_cast<U32>(Steps::add(sum[t], r, top - 1082, rec, core[t].extra(src.id))) << t;
                    }
                    single = rec.live ? near : 0U;
                }
                spare += TARGETS;
                if (any_lane(single != 0U)) [[unlikely]] {
                    const Output& output = reload_kernel_argument(args.output);
                    U32 any = wave_or(single);
                    spare -= 2 * __builtin_popcount(any);
                    #pragma unroll 1
                    do {
                        const int t = __builtin_ctz(any);
                        any &= any - 1U;
                        const Index i = row(output, t);
                        const Vec3d v = Steps::single(output.target(i), src, output.extra_rc2(i, src.id));
                        if (((single >> t) & 1U) != 0U) {
                            const bool more = ((parts >> t) & 1U) != 0U;
                            double* part = &sh_part[t][0][thread];
                            part[0] = v.x + (more ? part[0] : 0.0);
                            part[4 * kLanes] = v.y + (more ? part[4 * kLanes] : 0.0);
                            part[8 * kLanes] = v.z + (more ? part[8 * kLanes] : 0.0);
                        }
                    } while (any != 0U);
                    parts |= single;
                }
            };
            Columns::for_each_part(args.sources, static_cast<Index>(group) * kLanes, lane, add_part);
            single_units = single_units > 0 ? single_units - 1 : (spare < 0 ? kSingleUnits : 0);

            const Output& output = reload_kernel_argument(args.output);
            const Index column = static_cast<Index>(group) * kLanes + lane;
            const bool inside = column < Columns::count(reload_kernel_argument(args.sources));
            const Index rows = output.size() - base;
            const Factor scale = make_factor(tenuon::core::Math<double>::inv_4pi());
            TENUON_UNROLL
            for (int t = 0; t < TARGETS; ++t) {
                if (inside && t < rows) {
                    output.store(row(output, t), column, sum[t], scale);
                }
            }
            #pragma unroll 1
            while (parts != 0U) {
                const int t = __builtin_ctz(parts);
                parts &= parts - 1U;
                if (t < rows) {
                    output.add(base + t, column,
                               {sh_part[t][0][thread], sh_part[t][1][thread], sh_part[t][2][thread]});
                }
            }
            ++unit;
            ++group;
        } while ((unit < last) & (group < groups));
    }
#endif
}

/// Number of SIMD units of the current device.
[[nodiscard]] inline std::int64_t simd_count() {
    return 4 * static_cast<std::int64_t>(tenuon::core::current_device_sm_count());
}

/// True when velocity_matrix_fixed_kernel is the better kernel for a matrix. The first run of its
/// code is slower than the first run of the kernels with one thread for each entry. With fewer
/// than about 512 pairs (target, source) for each SIMD unit, this costs more than the kernel
/// saves. The number of units of work must be a 32-bit integer.
[[nodiscard]] inline bool matrix_kernel_is_better(std::int64_t targets, std::int64_t sources, std::int64_t cols) {
    return cols > 0 && targets * sources >= 512 * simd_count() &&
           (targets + 1) / 2 * ((cols + kLanes - 1) / kLanes) < (std::int64_t{1} << 30);
}

/// Launch velocity_matrix_fixed_kernel. The caller checks matrix_kernel_is_better() first.
template <typename Columns, typename Output>
void velocity_matrix_fixed_rocm(
    const Output& output, const typename Columns::Sources& sources, const tenuon::core::Stream& stream) {
    const std::int64_t nt = output.size();
    const std::int64_t groups = (static_cast<std::int64_t>(Columns::count(sources)) + kLanes - 1) / kLanes;
    const std::int64_t simds = simd_count();
    const auto launch = [&]<int TARGETS>() {
        // About 64 waves for each SIMD give an equal load.
        const std::int64_t units = (nt + TARGETS - 1) / TARGETS * groups;
        const std::int64_t per_wave = (units + 64 * simds - 1) / (64 * simds);
        const std::int64_t waves = (units + per_wave - 1) / per_wave;
        velocity_matrix_fixed_kernel<Columns, Output, TARGETS>
            <<<static_cast<int>((waves + 3) / 4), 4 * kLanes, 0, stream.native_handle()>>>(
                MatrixArguments<Columns, Output>{
                    output, sources, static_cast<I32>(units), static_cast<I32>(per_wave)});
        TENUON_GPU_CHECK(cudaGetLastError());
    };
    if ((nt + Output::kMostTargets - 1) / Output::kMostTargets * groups < 4 * simds) {
        launch.template operator()<2>();
    } else {
        launch.template operator()<Output::kMostTargets>();
    }
}

/// True when the fixed-point kernels support the open polylines on the current device.
template <typename Real>
[[nodiscard]] bool supports_polylines(
    const OpenPolylineView<Real>& sources, bool segments, bool rays, Regularization reg) {
    return std::is_same_v<Real, double> && reg == Regularization::FiniteScully && (segments || rays) &&
           sources.size > 0 && sources.n_verts >= 2 && tenuon::core::current_device_is_rdna();
}

/// True when targets add their core radius to the sources of other groups.
[[nodiscard]] inline bool has_target_cores(
    const TargetCoreView<double>& cores, const OpenPolylineView<double>& sources) noexcept {
    return cores.use_cross_group && cores.target_rc2 != nullptr && sources.has_src_group() &&
           (cores.target_group != nullptr || cores.target_group_i64 != nullptr);
}

/// Launch the matrix kernel for open polylines, with column lists when col_ptr is not null.
template <typename Output>
void polyline_matrix_fixed_rocm(
    const Output& output, const TargetCoreView<double>& cores, const PolylineColumnSources& sources,
    const tenuon::core::Stream& stream) {
    const auto launch = [&](const auto& result) {
        if (sources.col_ptr != nullptr) {
            velocity_matrix_fixed_rocm<PolylineColumns<true>>(result, sources, stream);
        } else {
            velocity_matrix_fixed_rocm<PolylineColumns<false>>(result, sources, stream);
        }
    };
    if (has_target_cores(cores, sources.paths.lines)) {
        launch(WithTargetCores<Output>{output, cores});
    } else {
        launch(output);
    }
}

}  // namespace tenuon::ops::fixed

#endif  // TENUON_ROCM_DEVICE_COMPILATION
