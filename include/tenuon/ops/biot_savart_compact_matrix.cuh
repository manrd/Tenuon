// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Float32 influence matrices and tensors of line-integral sources, for GPUs with waves of 32
// lanes.
//
// The kernel has the structure of biot_savart_fixed_matrix.cuh. One wave of 32 lanes evaluates a
// few targets, and each lane has one column. The path of a column has one or more parts (segments
// and rays). For each part, a lane computes the record of biot_savart_compact_pair.hpp once, and
// all targets of the wave use it. The scalar registers have the coordinates and the normals of
// the targets.
//
// A rare part uses the forms in biot_savart.cuh. The order of all sums is fixed, so the results are
// repeatable.
//
// The memory limits the time of a large output with little arithmetic. A unit of work of such an
// output has 64 columns, see line_stores.cuh.

#include "tenuon/core/kernel_args.hpp"
#include "tenuon/ops/biot_savart_compact_sums.cuh"
#include "tenuon/ops/biot_savart_fixed_matrix.cuh"
#include "tenuon/ops/line_stores.cuh"

#if TENUON_ROCM_DEVICE_COMPILATION

namespace tenuon::ops::compact {

using fixed::SourceColumns;

/// The largest number of targets per wave for a type of columns. A cutoff form needs more scalar
/// registers than the other forms.
template <typename Columns>
inline constexpr int kTargetLimit = 8;
template <typename Form>
inline constexpr int kTargetLimit<SourceColumns<WithCutoff<Form>>> = 6;

/// Sources and column lists of an open-polyline matrix. Without lists, column c has the polyline
/// c. With lists, it has the polylines col_src[k] for col_ptr[c] <= k < col_ptr[c + 1].
template <typename Real>
struct PolylineColumnSources {
    PolylineSources<Real> paths;
    Index cols;
    const std::int32_t* TENUON_RESTRICT col_ptr;
    const std::int32_t* TENUON_RESTRICT col_src;
};

template <typename Real, bool LISTS>
struct PolylineColumns {
    using Sources = PolylineColumnSources<Real>;

    TENUON_HD static TENUON_FORCEINLINE Index count(const Sources& s) noexcept { return s.cols; }

    template <typename Function>
    __device__ static TENUON_FORCEINLINE void for_each_part(
        const Sources& s, Index first, int lane, const Function& f) noexcept {
        const Index column = first + lane;
        const bool inside = in_range(column, s.cols);
        if constexpr (LISTS) {
            const Index c = inside ? column : 0;
            const I32 begin = s.col_ptr[c];
            const I32 paths = inside ? s.col_ptr[c + 1] - begin : 0;
            const I32 most = fixed::wave_max(paths);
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
        const PolylineSources<Real>& s, Index j, bool valid, const Function& f) noexcept {
        #pragma unroll 1
        for (I32 end = 0; end < (s.rays ? 2 : 0); ++end) {
            const OpenPolylineView<Real>& lines = tenuon::core::reload_kernel_argument(s.lines);
            SourceScalars scalars = load_scalars(lines, j, valid);
            scalars.strength = end != 0 ? scalars.strength : -scalars.strength;
            f(RaySteps<Real>{}, RayGroup<Real>{lines.load_vertex(j, end != 0 ? lines.n_verts - 1 : 0),
                                               to_float(load_row(lines.ray_dir, j)), scalars,
                                               lines.has_src_group() ? lines.load_src_group(j) : 0});
        }
        #pragma unroll 1
        for (Index m = 1; m < (s.segments ? s.lines.n_verts : 0); ++m) {
            const OpenPolylineView<Real>& lines = tenuon::core::reload_kernel_argument(s.lines);
            f(SegmentSteps<Real>{}, SegmentGroup<Real>{lines.load_vertex(j, m - 1), lines.load_vertex(j, m),
                                                       load_scalars(lines, j, valid),
                                                       lines.has_src_group() ? lines.load_src_group(j) : 0});
        }
    }
};

/// Column lists and float64 coordinates together also need more scalar registers.
template <>
inline constexpr int kTargetLimit<PolylineColumns<double, true>> = 6;

/// Factor of the entries of a matrix row: the normal of the target times 1 / (4 pi).
struct NormalRow {
    Vec3f n;
};

/// The entries of a tensor row need no data of the target.
struct TensorRow {};

__device__ TENUON_FORCEINLINE NormalRow scalar_copy(const NormalRow& a) noexcept { return {scalar_copy(a.n)}; }
__device__ TENUON_FORCEINLINE TensorRow scalar_copy(const TensorRow& a) noexcept { return a; }

/// Entries of a matrix: the velocity of a column times the target normal.
template <typename Real>
struct MatrixOutput : SourceCores {
    static constexpr int kMostTargets = std::is_same_v<Real, double> ? 6 : 8;

    /// Number of float32 values of an entry.
    static constexpr int kValues = 1;

    using Scalar = Real;
    using Row = NormalRow;
    using Entry = float;

    OrientedTargetView<Real> targets;
    tenuon::core::MatrixView<float> out;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Index size() const noexcept { return targets.size; }
    [[nodiscard]] __device__ TENUON_FORCEINLINE Vec3<Real> target(Index i) const noexcept { return targets.load(i).pos; }

    [[nodiscard]] __device__ TENUON_FORCEINLINE Row row(Index i) const noexcept {
        return {to_float(targets.load(i).normal) * tenuon::core::Math<float>::inv_4pi()};
    }

    /// Number of float32 values between two columns, and between two rows.
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Index step() const noexcept {
        return out.layout == tenuon::core::Layout::RowMajor ? 1 : out.ld;
    }
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t row_step() const noexcept {
        return out.layout == tenuon::core::Layout::RowMajor ? out.ld : 1;
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE float* entry(Index i, Index c) const noexcept { return &out.at(i, c); }

    __device__ static TENUON_FORCEINLINE Entry value(const Row& r, const Vec3f& v) noexcept { return dot(v, r.n); }
    __device__ static TENUON_FORCEINLINE void store(float* e, const Entry& v) noexcept { *e = v; }
};

/// Entries of a tensor: the three velocity components of a column.
template <typename Real>
struct TensorOutput : SourceCores {
    static constexpr int kValues = 3;

    using Scalar = Real;
    using Row = TensorRow;
    using Entry = Vec3f;

    tenuon::core::ConstVec3AoS<Real> targets;
    float* TENUON_RESTRICT out;
    Index cols;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Index size() const noexcept { return targets.size; }
    [[nodiscard]] __device__ TENUON_FORCEINLINE Vec3<Real> target(Index i) const noexcept { return targets.load(i); }
    [[nodiscard]] __device__ TENUON_FORCEINLINE Row row(Index) const noexcept { return {}; }
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Index step() const noexcept { return 3; }
    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t row_step() const noexcept {
        return 3 * static_cast<std::int64_t>(cols);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE float* entry(Index i, Index c) const noexcept {
        return out + (static_cast<std::size_t>(i) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c)) * 3U;
    }

    __device__ static TENUON_FORCEINLINE Entry value(const Row&, const Vec3f& v) noexcept {
        return v * tenuon::core::Math<float>::inv_4pi();
    }
    __device__ static TENUON_FORCEINLINE void store(float* e, const Entry& v) noexcept {
        e[0] = v.x;
        e[1] = v.y;
        e[2] = v.z;
    }
};

/// Arguments of the kernel. A unit of work is one group of targets and one group of columns. A wave
/// takes units that are next to each other, and the group of columns runs fastest.
template <typename Columns, typename Output>
struct MatrixArguments {
    Output output;
    typename Columns::Sources sources;
    I32 units;
    I32 per_wave;
    /// Groups of columns.
    I32 col_groups;
    /// Distance of the rows of a group of targets, and the number of groups for each first row. A
    /// distance of more than one is only for units of 64 columns.
    I32 row_distance;
    I32 row_groups;
};

/// Matrix or tensor entries. With WIDE, a unit of work has 64 columns. The scalar registers have the
/// data of the targets, so the kernel reads its arguments again at each use (reload_kernel_argument).
template <typename Columns, typename Output, int TARGETS, bool WIDE>
__global__ void __launch_bounds__(4 * kLanes) velocity_matrix_compact_kernel(
    [[maybe_unused]] MatrixArguments<Columns, Output> by_value) {
#if TENUON_FIXED_POINT_F64
    using tenuon::core::reload_kernel_argument;
    using Real = typename Output::Scalar;
    using Entry = typename Output::Entry;
    constexpr int kParts = WIDE ? 2 : 1;
    const auto& args = tenuon::core::kernel_argument_block(by_value);
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % kLanes;
    const int wave = first_lane(static_cast<I32>(threadIdx.x) / kLanes);
    const I32 groups = args.col_groups;
    I32 unit = fixed::min_i((4 * static_cast<I32>(blockIdx.x) + wave) * args.per_wave, args.units);
    const I32 last = fixed::min_i(unit + args.per_wave, args.units);

    #pragma unroll 1
    while (unit < last) {
        // The first row of the unit, and the distance of its rows.
        Index base = static_cast<Index>(unit / groups);
        if constexpr (WIDE) {
            base = RowOrder::first_row(base, args.row_distance, args.row_groups, TARGETS);
        } else {
            base *= TARGETS;
        }
        const auto distance = [&] { return WIDE ? reload_kernel_argument(args.row_distance) : 1; };
        // The first column of the unit. It can be before column zero or after the last column.
        Index first = static_cast<Index>(unit % groups) * (WIDE ? kLineColumns : kLanes);
        if constexpr (WIDE) {
            const Output& output = reload_kernel_argument(args.output);
            first -= entries_after_line<Output::kValues>(output.entry(base, 0));
            if (base >= output.size() || first >= Columns::count(reload_kernel_argument(args.sources))) {
                ++unit;
                continue;
            }
        }
        // The last group of targets can have fewer rows. It then uses the last row more than once.
        const auto row = [&](const Output& output, int t) {
            return fixed::min_i(late_value(base) + t * distance(), output.size() - 1);
        };
        Point<Real> q[TARGETS];
        typename Output::Core core[TARGETS];
        typename Output::Row rows[TARGETS];
        {
            const Output& output = reload_kernel_argument(args.output);
            TENUON_UNROLL
            for (int t = 0; t < TARGETS; ++t) {
                const Index i = row(output, t);
                q[t] = scalar_copy(make_point(output.target(i)));
                core[t] = output.core(i);
                rows[t] = scalar_copy(output.row(i));
            }
        }

        #pragma unroll 1
        do {
            // With WIDE, the entries of the first 32 columns wait here for the other 32 columns.
            Entry held[TARGETS] = {};
            #pragma unroll 1
            for (int part = 0; part < kParts; ++part) {
                Vec3f sum[TARGETS];
                TENUON_UNROLL
                for (int t = 0; t < TARGETS; ++t) {
                    sum[t] = Vec3f::zero();
                }
                const auto add_part = [&]<typename Steps>(Steps, const typename Steps::Group& src) {
                    const typename Steps::Record rec = Steps::record(src);
                    bool rare[TARGETS];
                    bool any = false;
                    TENUON_UNROLL
                    for (int t = 0; t < TARGETS; ++t) {
                        const Point<Real> p = t == 0 ? q[t] : scalar_after(q[t], sum[t - (t > 0)].z);
                        const Term v = Steps::term(p, rec, core[t].extra(src.id));
                        sum[t] = {::fmaf(v.f, v.c.x, sum[t].x), ::fmaf(v.f, v.c.y, sum[t].y),
                                  ::fmaf(v.f, v.c.z, sum[t].z)};
                        rare[t] = v.rare;
                        any |= v.rare;
                    }
                    if (any_lane(any & rec.live)) [[unlikely]] {
                        const Output& output = reload_kernel_argument(args.output);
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
                            const Index i = row(output, t);
                            const Vec3f v = Steps::single(output.target(i), src, output.extra_rc2(i, src.id));
                            TENUON_UNROLL
                            for (int u = 0; u < TARGETS; ++u) {
                                sum[u].x = u == t ? sum[u].x + v.x : sum[u].x;
                                sum[u].y = u == t ? sum[u].y + v.y : sum[u].y;
                                sum[u].z = u == t ? sum[u].z + v.z : sum[u].z;
                            }
                        }
                    }
                };
                Columns::for_each_part(args.sources, first + part * kLanes, lane, add_part);
                Entry value[TARGETS];
                TENUON_UNROLL
                for (int t = 0; t < TARGETS; ++t) {
                    value[t] = Output::value(rows[t], sum[t]);
                }
                if (WIDE && part == 0) {
                    TENUON_UNROLL
                    for (int t = 0; t < TARGETS; ++t) {
                        held[t] = value[t];
                    }
                    continue;
                }

                const Output& output = reload_kernel_argument(args.output);
                const Index cols = Columns::count(reload_kernel_argument(args.sources));
                const Index left = output.size() - base;
                // The launch function limits the distance of 32 columns to a 32-bit number of bytes.
                const U32 offset = static_cast<U32>(lane) * static_cast<U32>(output.step());
                if constexpr (WIDE) {
                    const Index step = distance();
                    if ((first >= 0) & (cols - first >= 2 * kLanes)) [[likely]] {
                        // Both halves of a line, one directly after the other.
                        TENUON_UNROLL
                        for (int t = 0; t < TARGETS; ++t) {
                            if (t * step < left) {
                                float* const e = output.entry(base + t * step, first) + offset;
                                Output::store(e, held[t]);
                                Output::store(e + kLanes * Output::kValues, value[t]);
                            }
                        }
                    } else {
                        const Index column = first + lane;
                        TENUON_UNROLL
                        for (int t = 0; t < TARGETS; ++t) {
                            if (t * step < left) {
                                if (in_range(column, cols)) {
                                    Output::store(output.entry(base + t * step, column), held[t]);
                                }
                                if (in_range(column + kLanes, cols)) {
                                    Output::store(output.entry(base + t * step, column + kLanes), value[t]);
                                }
                            }
                        }
                    }
                } else {
                    TENUON_UNROLL
                    for (int t = 0; t < TARGETS; ++t) {
                        if (first + lane < cols && t < left) {
                            Output::store(output.entry(base + t, first) + offset, value[t]);
                        }
                    }
                }
            }
            ++unit;
            first += kParts * kLanes;
        } while ((unit < last) & (first < Columns::count(reload_kernel_argument(args.sources))));
    }
#endif
}

/// True when the memory can limit the time of a large output: the coordinates are float32, and a
/// column has one part or an entry has three values. In all other cases the arithmetic is the limit.
template <typename Columns, typename Output>
inline constexpr bool kMemoryLimit = std::is_same_v<typename Output::Scalar, float> && Output::kValues == 3;
template <typename Form, typename Output>
inline constexpr bool kMemoryLimit<SourceColumns<Form>, Output> = std::is_same_v<typename Output::Scalar, float>;

/// True when velocity_matrix_compact_kernel is the better kernel for a matrix (see
/// fixed::matrix_kernel_is_better()). The bytes between 32 columns must be a 32-bit number.
template <typename Output>
[[nodiscard]] bool matrix_kernel_is_better(const Output& output, std::int64_t sources, std::int64_t cols) {
    return fixed::matrix_kernel_is_better(output.size(), sources, cols) &&
           static_cast<std::int64_t>(output.step()) * kLanes < (std::int64_t{1} << 30);
}

/// Launch velocity_matrix_compact_kernel. The caller checks matrix_kernel_is_better() first.
template <typename Columns, typename Output>
void velocity_matrix_compact_rocm(
    const Output& output, const typename Columns::Sources& sources, const tenuon::core::Stream& stream) {
    const std::int64_t nt = output.size();
    const std::int64_t cols = Columns::count(sources);
    const std::int64_t simds = fixed::simd_count();
    const auto launch = [&]<int TARGETS, bool WIDE>(std::int64_t distance, std::int64_t row_groups, std::int64_t col_groups) {
        // About 64 waves for each SIMD unit give an equal load. With units of 64 columns, shorter waves
        // are up to 10 % faster.
        constexpr std::int64_t kWaves = WIDE ? 256 : 64;
        const std::int64_t units = distance * row_groups * col_groups;
        const std::int64_t per_wave = (units + kWaves * simds - 1) / (kWaves * simds);
        const std::int64_t waves = (units + per_wave - 1) / per_wave;
        velocity_matrix_compact_kernel<Columns, Output, TARGETS, WIDE>
            <<<static_cast<int>((waves + 3) / 4), 4 * kLanes, 0, stream.native_handle()>>>(
                MatrixArguments<Columns, Output>{
                    output, sources, static_cast<I32>(units), static_cast<I32>(per_wave), static_cast<I32>(col_groups),
                    static_cast<I32>(distance), static_cast<I32>(row_groups)});
        TENUON_GPU_CHECK(cudaGetLastError());
    };
    constexpr int kMost = Output::kMostTargets < kTargetLimit<Columns> ? Output::kMostTargets : kTargetLimit<Columns>;
    const std::int64_t groups = (cols + kLanes - 1) / kLanes;
    const std::int64_t rows = (nt + kMost - 1) / kMost;
    if (rows * groups < 4 * simds) {
        launch.template operator()<2, false>(1, (nt + 1) / 2, groups);
        return;
    }
    // One half of a line needs 32 columns.
    static_assert(kLineColumns == 2 * kLanes);
    if constexpr (kMemoryLimit<Columns, Output>) {
        if (output.step() == Output::kValues && memory_is_limit(nt * cols * Output::kValues)) {
            const RowOrder order = row_order(output.row_step(), nt, kMost);
            launch.template operator()<kMost, true>(
                order.distance, order.groups, (cols + 2 * (kLineColumns - 1)) / kLineColumns);
            return;
        }
    }
    launch.template operator()<kMost, false>(1, rows, groups);
}

/// True when the float32 kernels support the open polylines on the current device.
template <typename Real>
[[nodiscard]] bool supports_polylines(
    const OpenPolylineView<Real>& sources, bool segments, bool rays, Regularization reg) {
    return reg == Regularization::FiniteScully && (segments || rays) && sources.size > 0 && sources.n_verts >= 2 &&
           static_cast<std::int64_t>(sources.size + kLanes) * (sources.n_verts + 1) < (std::int64_t{1} << 31) &&
           tenuon::core::current_device_is_rdna();
}

/// True when targets add their core radius to the sources of other groups.
template <typename Real>
[[nodiscard]] bool has_target_cores(const TargetCoreView<Real>& cores, const OpenPolylineView<Real>& sources) noexcept {
    return cores.use_cross_group && cores.target_rc2 != nullptr && sources.has_src_group() &&
           (cores.target_group != nullptr || cores.target_group_i64 != nullptr);
}

/// Launch the sum kernel for open polylines.
template <int PART = kPartTerms, typename Real>
void polyline_sum_compact_rocm(
    const VelocityOutput<Real>& output, const TargetCoreView<Real>& cores, const PolylineSources<Real>& sources,
    const tenuon::core::Stream& stream) {
    using Legs = PolylineLegForm<Real>;
    using Rays = PolylineRayForm<Real>;
    if (has_target_cores(cores, sources.lines)) {
        const WithTargetCores<VelocityOutput<Real>> result = {output, cores};
        velocity_sum_compact_rocm<Legs, Rays, PART>(result, sources, stream);
    } else {
        velocity_sum_compact_rocm<Legs, Rays, PART>(output, sources, stream);
    }
}

/// Launch the matrix kernel for open polylines, with column lists when col_ptr is not null. Return
/// false without a launch when another kernel must or should evaluate the matrix.
template <typename Output>
[[nodiscard]] bool launch_polyline_matrix(
    const Output& output, const TargetCoreView<typename Output::Scalar>& cores,
    const PolylineColumnSources<typename Output::Scalar>& sources, Regularization reg,
    const tenuon::core::Stream& stream) {
    using Real = typename Output::Scalar;
    const PolylineSources<Real>& paths = sources.paths;
    if (!supports_polylines(paths.lines, paths.segments, paths.rays, reg) ||
        !matrix_kernel_is_better(output, paths.lines.size, sources.cols)) {
        return false;
    }
    const auto launch = [&](const auto& result) {
        if (sources.col_ptr != nullptr) {
            velocity_matrix_compact_rocm<PolylineColumns<Real, true>>(result, sources, stream);
        } else {
            velocity_matrix_compact_rocm<PolylineColumns<Real, false>>(result, sources, stream);
        }
    };
    if (has_target_cores(cores, paths.lines)) {
        launch(WithTargetCores<Output>{output, cores});
    } else {
        launch(output);
    }
    return true;
}

}  // namespace tenuon::ops::compact

#endif  // TENUON_ROCM_DEVICE_COMPILATION
