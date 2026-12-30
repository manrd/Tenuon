// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Float64 kernels of the batched line integrals for AMD RDNA GPUs.
//
// All cases of a batch have the same targets and the same sources. The cases differ in the
// source strengths, and in the direction of the end rays or in the projection axis. So a block
// evaluates up to eight cases together and computes the geometry of a pair one time.
//   - Path: the velocity of the legs, and for each path end the distance n, 1 / n and
//     n / (n^2 + rc2). With c = d x r and a = d . r, the factor of a ray (without 1 / (4 pi)) is
//       (1 + a / n) / (|c|^2 + rc2)       for a >= 0,
//       n / (n^2 + rc2) / (n - a)         for a < 0.
//     The two rays of a path use one reciprocal of the product of their divisors. A case needs
//     about 50 float64 instructions in place of about 140 for a complete path.
//   - Projected 2D sum: q = r / (|r|^2 + rc2). A case adds strength * q, and the product with
//     normal x axis follows after the sum over the sources.
//
// A pair outside the range of these forms uses the reference form of the ray. This includes a
// target very near to the line of a ray, where the cross product loses its accuracy.
//
// Reference: M. P. Scully, ASRL TR 178-1, MIT, 1975 (finite-filament core regularization).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "tenuon/core/kernel_args.hpp"
#include "tenuon/core/scratch_arena.hpp"
#include "tenuon/ops/biot_savart_fixed.cuh"
#include "tenuon/ops/biot_savart_vjp_forms.hpp"
#include "tenuon/ops/partial_sums.cuh"

#if TENUON_ROCM_DEVICE_COMPILATION

namespace tenuon::ops::detail {

/// Lanes of a wave, waves of a block, and cases that a block evaluates together.
inline constexpr int kBatchLanes = 32;
inline constexpr int kBatchWaves = 4;
inline constexpr int kBatchCases = 8;

/// Arguments of the path kernels. normals is a null pointer when the output is a vector.
struct BatchPathArgs {
    tenuon::core::ConstVec3AoS<double> targets;
    const double* normals;
    OpenPolylineView<double> sources;
    const double* ray_dir;
    const double* strength;
    double* out;
    tenuon::core::Index n_batch;
    /// Rows of four sources of a block (sums), or targets of a block (entries).
    tenuon::core::Index slice;
    bool ray_dir_per_source;
    bool include_segments;
    bool include_rays;
};

/// Data of a path end that all ray directions share.
struct RayEnd {
    fixed::Vec3d r;
    double n;
    /// 1 / (4 pi n), and n / (4 pi (n^2 + rc2)).
    double inv_n;
    double behind;
    /// Smallest value of |d x r|^2 + rc2 for the short form.
    double limit;
};

/// Data of a pair that all cases share. The velocity of the legs has the factor 1 / (4 pi).
struct PathGeometry {
    fixed::Vec3d legs;
    RayEnd first, last;
    double rc2;
};

#if TENUON_FIXED_POINT_F64
__device__ TENUON_FORCEINLINE RayEnd make_ray_end(const fixed::Vec3d& r, double rc2) noexcept {
    const double inv_4pi = tenuon::core::Math<double>::inv_4pi();
    const double d = fused_dot(r, r);
    const double i = rsqrt_pos_f64(d);
    const double n = d * i;
    const bool ok = (vjp_in_range(d) & (vjp_in_range(rc2) | (rc2 == 0.0 ? 1U : 0U))) != 0U;
    return {r, n, i * inv_4pi, n * inv_4pi * reciprocal_f64(d + rc2), ok ? d * 0x1p-40 : __builtin_huge_val()};
}

__device__ TENUON_FORCEINLINE PathGeometry path_geometry(
    const fixed::Vec3d& x, const BatchPathArgs& args, tenuon::core::Index j) noexcept {
    const OpenPolylineView<double>& s = args.sources;
    PathGeometry g;
    g.rc2 = load_source_rc2(s.rc2_src, s.scalar_rc2, j);
    g.legs = fixed::Vec3d::zero();
    if (args.include_segments) {
        const auto load = [&](tenuon::core::Index m) { return s.load_vertex(j, m); };
        g.legs = eval_open_path_fixed(x, load, s.n_verts, fixed::Vec3d::zero(), g.rc2, true, false);
    }
    g.first = make_ray_end(x - s.load_vertex(j, 0), g.rc2);
    g.last = make_ray_end(x - s.load_vertex(j, s.n_verts - 1), g.rc2);
    return g;
}

/// Velocities k_first c_first and k_last c_last of the two rays of a path, with the factor
/// 1 / (4 pi) and without the negative sign of the first ray.
struct RayPair {
    fixed::Vec3d c_first, c_last;
    double k_first, k_last;
};

__device__ TENUON_FORCEINLINE RayPair ray_pair(const PathGeometry& g, const fixed::Vec3d& d) noexcept {
    using M = tenuon::core::Math<double>;
    const double inv_4pi = M::inv_4pi();
    RayPair v;
    v.c_first = fused_cross(d, g.first.r);
    v.c_last = fused_cross(d, g.last.r);
    const double a0 = fused_dot(d, g.first.r);
    const double a1 = fused_dot(d, g.last.r);
    const auto square = [&](const fixed::Vec3d& c) {
        return M::mul_add(c.x, c.x, M::mul_add(c.y, c.y, M::mul_add(c.z, c.z, g.rc2)));
    };
    const double q0 = square(v.c_first);
    const double q1 = square(v.c_last);
    const double num0 = a0 >= 0.0 ? M::mul_add(a0, g.first.inv_n, inv_4pi) : g.first.behind;
    const double num1 = a1 >= 0.0 ? M::mul_add(a1, g.last.inv_n, inv_4pi) : g.last.behind;
    const double den0 = a0 >= 0.0 ? q0 : g.first.n - a0;
    const double den1 = a1 >= 0.0 ? q1 : g.last.n - a1;
    const double p = den0 * den1;
    const double inv = reciprocal_f64(p);
    v.k_first = num0 * (inv * den1);
    v.k_last = num1 * (inv * den0);
    // Exponent of the product: 2^-900 <= p < 2^900. The test is false for a NaN operand.
    const std::uint32_t h = static_cast<std::uint32_t>(high_word_f64(p));
    const bool in_range = h - ((1023U - 900U) << 20) < (1800U << 20);
    if (!(in_range && q0 >= g.first.limit && q1 >= g.last.limit)) [[unlikely]] {
        const auto reference = [&](const fixed::Vec3d& r) {
            const double d2 = tenuon::core::dot(r, r);
            return eval_biot_savart_ray_from_r<double>(r, d2, M::sqrt(d2 + M::eps_floor()), d, g.rc2);
        };
        v.c_first = reference(g.first.r);
        v.c_last = reference(g.last.r);
        v.k_first = inv_4pi;
        v.k_last = inv_4pi;
    }
    return v;
}
#endif

/// Sums over the sources for all cases (biot_savart_open_polyline_eval_batch). Block (x, y, z)
/// has 32 targets, a slice of the sources and up to eight cases. Its four waves share the
/// targets, and each wave takes every fourth source. The sums of the cases are in shared
/// memory: one read and one write cost 3 percent of the arithmetic of a case.
template <int WAVES>
__global__ void __launch_bounds__(WAVES * kBatchLanes) batch_path_sum_kernel([[maybe_unused]] BatchPathArgs by_value) {
#if TENUON_FIXED_POINT_F64
    static_assert(WAVES == 4, "The final sum adds the parts of four waves.");
    using tenuon::core::Index;
    using V3 = fixed::Vec3d;
    const BatchPathArgs& args = tenuon::core::kernel_argument_block(by_value);
    __shared__ double sh[WAVES][kBatchCases][3][kBatchLanes];
    const int lane = static_cast<int>(threadIdx.x) % kBatchLanes;
    const int wave = fixed::first_lane(static_cast<int>(threadIdx.x) / kBatchLanes);
    const Index nt = args.targets.size;
    const Index ns = args.sources.size;
    const Index i = static_cast<Index>(blockIdx.x) * kBatchLanes + lane;
    const bool valid = i < nt;
    const V3 x = args.targets.load(valid ? i : nt - 1);
    const Index j0 = static_cast<Index>(blockIdx.y) * args.slice * WAVES;
    const Index j1 = (j0 + args.slice * WAVES < ns) ? j0 + args.slice * WAVES : ns;
    const Index k0 = static_cast<Index>(blockIdx.z) * kBatchCases;
    const int cases = static_cast<int>((args.n_batch - k0 < kBatchCases) ? args.n_batch - k0 : kBatchCases);
    double(*const sums)[3][kBatchLanes] = sh[wave];
    #pragma unroll 1
    for (int c = 0; c < cases; ++c) {
        sums[c][0][lane] = 0.0;
        sums[c][1][lane] = 0.0;
        sums[c][2][lane] = 0.0;
    }
    #pragma unroll 1
    for (Index j = j0 + wave; j < j1; j += WAVES) {
        const PathGeometry g = path_geometry(x, args, j);
        #pragma unroll 1
        for (int c = 0; c < cases; ++c) {
            const Index k = k0 + c;
            const double s = args.strength[static_cast<std::size_t>(k) * static_cast<std::size_t>(ns) + static_cast<std::size_t>(j)];
            V3 v = {sums[c][0][lane], sums[c][1][lane], sums[c][2][lane]};
            v = fused_axpy(g.legs, s, v);
            if (args.include_rays) {
                const RayPair q = ray_pair(g, load_batch_ray_dir(args.ray_dir, args.ray_dir_per_source, ns, k, j, true));
                v = fused_axpy(q.c_last, s * q.k_last, fused_axpy(q.c_first, -s * q.k_first, v));
            }
            sums[c][0][lane] = v.x;
            sums[c][1][lane] = v.y;
            sums[c][2][lane] = v.z;
        }
    }
    __syncthreads();
    // Each wave adds the parts of the four waves for every fourth case.
    const std::size_t values = static_cast<std::size_t>(args.n_batch) * static_cast<std::size_t>(nt) * 3U;
    #pragma unroll 1
    for (int c = wave; c < cases; c += WAVES) {
        double* dst = args.out + static_cast<std::size_t>(blockIdx.y) * values +
                      (static_cast<std::size_t>(k0 + c) * static_cast<std::size_t>(nt) + static_cast<std::size_t>(i)) * 3U;
        TENUON_UNROLL
        for (int q = 0; q < 3; ++q) {
            const double sum = (sh[0][c][q][lane] + sh[1][c][q][lane]) + (sh[2][c][q][lane] + sh[3][c][q][lane]);
            if (valid) {
                dst[q] = sum;
            }
        }
    }
#endif
}

/// Matrix or tensor entries for all cases. A wave has 32 sources, a slice of the targets and
/// up to eight cases. PROJECTED: one entry is the product of the velocity and the normal.
template <bool PROJECTED>
__global__ void __launch_bounds__(kBatchLanes) batch_path_entries_kernel([[maybe_unused]] BatchPathArgs by_value) {
#if TENUON_FIXED_POINT_F64
    using tenuon::core::Index;
    using V3 = fixed::Vec3d;
    const BatchPathArgs& args = tenuon::core::kernel_argument_block(by_value);
    const Index nt = args.targets.size;
    const Index ns = args.sources.size;
    const Index column = static_cast<Index>(blockIdx.x) * kBatchLanes + static_cast<Index>(threadIdx.x);
    const bool valid = column < ns;
    const Index j = valid ? column : ns - 1;
    const Index i0 = static_cast<Index>(blockIdx.y) * args.slice;
    const Index i1 = (i0 + args.slice < nt) ? i0 + args.slice : nt;
    const Index k0 = static_cast<Index>(blockIdx.z) * kBatchCases;
    const int cases = static_cast<int>((args.n_batch - k0 < kBatchCases) ? args.n_batch - k0 : kBatchCases);
    #pragma unroll 1
    for (Index i = i0; i < i1; ++i) {
        const PathGeometry g = path_geometry(args.targets.load(i), args, j);
        V3 normal = V3::zero();
        double legs = 0.0;
        if constexpr (PROJECTED) {
            const std::size_t i3 = static_cast<std::size_t>(i) * 3U;
            normal = {args.normals[i3], args.normals[i3 + 1U], args.normals[i3 + 2U]};
            legs = fused_dot(g.legs, normal);
        }
        #pragma unroll 1
        for (int c = 0; c < cases; ++c) {
            const Index k = k0 + c;
            RayPair q{V3::zero(), V3::zero(), 0.0, 0.0};
            if (args.include_rays) {
                q = ray_pair(g, load_batch_ray_dir(args.ray_dir, args.ray_dir_per_source, ns, k, j, true));
            }
            const std::size_t e = (static_cast<std::size_t>(k) * static_cast<std::size_t>(nt) + static_cast<std::size_t>(i)) *
                                      static_cast<std::size_t>(ns) + static_cast<std::size_t>(j);
            if constexpr (PROJECTED) {
                using M = tenuon::core::Math<double>;
                const double value = M::mul_add(q.k_last, fused_dot(q.c_last, normal),
                                                M::mul_add(-q.k_first, fused_dot(q.c_first, normal), legs));
                if (valid) {
                    args.out[e] = value;
                }
            } else {
                const V3 value = fused_axpy(q.c_last, q.k_last, fused_axpy(q.c_first, -q.k_first, g.legs));
                if (valid) {
                    args.out[3U * e] = value.x;
                    args.out[3U * e + 1U] = value.y;
                    args.out[3U * e + 2U] = value.z;
                }
            }
        }
    }
#endif
}

/// Arguments of batch_line_sum_kernel.
struct BatchLineArgs {
    OrientedTargetView<double> targets;
    Line2DSourceView<double> sources;
    const double* strength;
    const double* axis;
    double* out;
    tenuon::core::Index n_batch;
    /// Rows of four sources of a block.
    tenuon::core::Index slice;
};

/// Projected 2D sums for all cases (biot_savart_2d_proj_batch), with the block layout of
/// batch_path_sum_kernel. The sums of the cases are in registers.
template <int WAVES>
__global__ void __launch_bounds__(WAVES * kBatchLanes) batch_line_sum_kernel([[maybe_unused]] BatchLineArgs by_value) {
#if TENUON_FIXED_POINT_F64
    static_assert(WAVES == 4, "The final sum adds the parts of four waves.");
    using tenuon::core::Index;
    using M = tenuon::core::Math<double>;
    using V3 = fixed::Vec3d;
    const BatchLineArgs& args = tenuon::core::kernel_argument_block(by_value);
    __shared__ double sh[WAVES][kBatchCases][kBatchLanes];
    const int lane = static_cast<int>(threadIdx.x) % kBatchLanes;
    const int wave = fixed::first_lane(static_cast<int>(threadIdx.x) / kBatchLanes);
    const Index nt = args.targets.size;
    const Index ns = args.sources.size;
    const Index i = static_cast<Index>(blockIdx.x) * kBatchLanes + lane;
    const bool valid = i < nt;
    const auto target = args.targets.load(valid ? i : nt - 1);
    const Index j0 = static_cast<Index>(blockIdx.y) * args.slice * WAVES;
    const Index j1 = (j0 + args.slice * WAVES < ns) ? j0 + args.slice * WAVES : ns;
    const Index k0 = static_cast<Index>(blockIdx.z) * kBatchCases;
    // A case after the last one repeats the last case, and its result is not used.
    const auto case_index = [&](int c) { return (k0 + c < args.n_batch) ? k0 + c : args.n_batch - 1; };
    V3 sum[kBatchCases];
    TENUON_UNROLL
    for (int c = 0; c < kBatchCases; ++c) {
        sum[c] = V3::zero();
    }
    #pragma unroll 1
    for (Index j = j0 + wave; j < j1; j += WAVES) {
        const std::size_t j3 = static_cast<std::size_t>(j) * 3U;
        const V3 r = target.pos - V3{args.sources.sources[j3], args.sources.sources[j3 + 1U], args.sources.sources[j3 + 2U]};
        const double rc2 = load_source_rc2(args.sources.rc2_src, args.sources.scalar_rc2, j);
        const double d = M::mul_add(r.x, r.x, M::mul_add(r.y, r.y, M::mul_add(r.z, r.z, rc2)));
        double inv = reciprocal_f64(d);
        if (vjp_in_range(d) == 0U) [[unlikely]] {
            inv = 1.0 / d;
        }
        // A pair with a divisor that is not positive has no term.
        const bool used = d > 0.0;
        const V3 q = {used ? r.x * inv : 0.0, used ? r.y * inv : 0.0, used ? r.z * inv : 0.0};
        TENUON_UNROLL
        for (int c = 0; c < kBatchCases; ++c) {
            const double s = args.strength[static_cast<std::size_t>(case_index(c)) * static_cast<std::size_t>(ns) + static_cast<std::size_t>(j)];
            sum[c] = fused_axpy(q, s, sum[c]);
        }
    }
    const double inv_2pi = 2.0 * M::inv_4pi();
    TENUON_UNROLL
    for (int c = 0; c < kBatchCases; ++c) {
        const std::size_t k3 = static_cast<std::size_t>(case_index(c)) * 3U;
        const V3 axis = {args.axis[k3], args.axis[k3 + 1U], args.axis[k3 + 2U]};
        sh[wave][c][lane] = tenuon::core::dot(tenuon::core::cross(target.normal, axis), sum[c]) * inv_2pi;
    }
    __syncthreads();
    const bool nan_q = (ns > 0) && (M::isnan(target.pos.x) || M::isnan(target.pos.y) || M::isnan(target.pos.z));
    const std::size_t values = static_cast<std::size_t>(args.n_batch) * static_cast<std::size_t>(nt);
    TENUON_UNROLL
    for (int q = 0; q < kBatchCases / WAVES; ++q) {
        const int c = wave + q * WAVES;
        const double total = (sh[0][c][lane] + sh[1][c][lane]) + (sh[2][c][lane] + sh[3][c][lane]);
        if (valid && k0 + c < args.n_batch) {
            args.out[static_cast<std::size_t>(blockIdx.y) * values + static_cast<std::size_t>(k0 + c) * static_cast<std::size_t>(nt) +
                     static_cast<std::size_t>(i)] = nan_q ? std::numeric_limits<double>::quiet_NaN() : total;
        }
    }
#endif
}

/// Blocks for n items with size items in a block.
[[nodiscard]] inline unsigned int blocks_for(std::int64_t n, std::int64_t size) noexcept {
    return static_cast<unsigned int>((n + size - 1) / size);
}

/// Maximum batch cases per kernel launch so grid.z stays within 65535.
inline constexpr std::int64_t kMaxBatchCases = std::int64_t{65535} * kBatchCases;

[[nodiscard]] inline BatchPathArgs offset_batch_args(
    BatchPathArgs args, std::int64_t k_base, tenuon::core::Index k_chunk, std::size_t per_case_out) noexcept {
    const std::size_t base = static_cast<std::size_t>(k_base);
    const std::size_t ns = static_cast<std::size_t>(args.sources.size);
    if (args.strength != nullptr) {
        args.strength += base * ns;
    }
    if (args.ray_dir != nullptr) {
        args.ray_dir += base * (args.ray_dir_per_source ? ns : 1U) * 3U;
    }
    args.out += base * per_case_out;
    args.n_batch = k_chunk;
    return args;
}

[[nodiscard]] inline BatchLineArgs offset_batch_args(
    BatchLineArgs args, std::int64_t k_base, tenuon::core::Index k_chunk, std::size_t per_case_out) noexcept {
    const std::size_t base = static_cast<std::size_t>(k_base);
    const std::size_t ns = static_cast<std::size_t>(args.sources.size);
    args.strength += base * ns;
    args.axis += base * 3U;
    args.out += base * per_case_out;
    args.n_batch = k_chunk;
    return args;
}

/// Launch a sum kernel over the sources. values is the number of output numbers of the batch.
/// The kernel writes to the output, or to partial sums when several blocks share a target.
template <typename Args, typename Launch>
void launch_batch_sums(
    Args args, std::size_t values, const RowSlices& slices, const tenuon::core::Stream& stream, const Launch& launch) {
    if (args.n_batch <= 0) {
        return;
    }
    const std::size_t per_case = values / static_cast<std::size_t>(args.n_batch);
    const std::int64_t total_batch = args.n_batch;
    constexpr int kBlock = 128;
    for (std::int64_t k_base = 0; k_base < total_batch; k_base += kMaxBatchCases) {
        const tenuon::core::Index k_chunk =
            static_cast<tenuon::core::Index>(std::min<std::int64_t>(total_batch - k_base, kMaxBatchCases));
        Args chunk_args = offset_batch_args(args, k_base, k_chunk, per_case);
        const std::size_t chunk_values = static_cast<std::size_t>(k_chunk) * per_case;
        chunk_args.slice = static_cast<tenuon::core::Index>(slices.size);
        const dim3 grid(blocks_for(chunk_args.targets.size, kBatchLanes), static_cast<unsigned int>(slices.count),
                        blocks_for(chunk_args.n_batch, kBatchCases));
        if (slices.count == 1) {
            launch(grid, chunk_args);
            TENUON_GPU_CHECK(cudaGetLastError());
            continue;
        }
        tenuon::core::ScratchArena arena(stream.backend());
        auto parts = arena.allocate<double>(static_cast<std::size_t>(slices.count) * chunk_values, stream);
        double* const out = chunk_args.out;
        chunk_args.out = parts.data();
        launch(grid, chunk_args);
        TENUON_GPU_CHECK(cudaGetLastError());
        add_parts_kernel<double><<<blocks_for(static_cast<std::int64_t>(chunk_values), kBlock), kBlock, 0, stream.native_handle()>>>(
            parts.data(), chunk_values, static_cast<tenuon::core::Index>(slices.count), out);
        TENUON_GPU_CHECK(cudaGetLastError());
    }
}

// The three launchers are templates, so that only a translation unit that calls them compiles
// their kernels. Real is always double.

/// Launch of batch_path_sum_kernel. The unit of the times is one source of a wave.
template <typename Real>
void launch_batch_path_sums(const BatchPathArgs& args, const tenuon::core::Stream& stream) {
    static_assert(std::is_same_v<Real, double>);
    const std::int64_t others = static_cast<std::int64_t>(blocks_for(args.targets.size, kBatchLanes)) * blocks_for(args.n_batch, kBatchCases);
    const RowSlices slices = balanced_slices(blocks_for(args.sources.size, kBatchWaves), others,
                                             tenuon::core::current_device_sm_count(), 0.5, 0.05, 1.0);
    const std::size_t values = static_cast<std::size_t>(args.n_batch) * static_cast<std::size_t>(args.targets.size) * 3U;
    launch_batch_sums(args, values, slices, stream, [&](const dim3& grid, const BatchPathArgs& a) {
        batch_path_sum_kernel<kBatchWaves><<<grid, kBatchWaves * kBatchLanes, 0, stream.native_handle()>>>(a);
    });
}

/// Launch of batch_path_entries_kernel. The device does not give the waves to its SIMD units
/// (four in a compute unit) in equal numbers. So the slices are small enough for about eight
/// waves in each unit, with at least four targets in a slice.
template <typename Real>
void launch_batch_path_entries(BatchPathArgs args, const tenuon::core::Stream& stream) {
    static_assert(std::is_same_v<Real, double>);
    if (args.n_batch <= 0) {
        return;
    }
    const unsigned int columns = blocks_for(args.sources.size, kBatchLanes);
    const std::size_t per_case = static_cast<std::size_t>(args.targets.size) *
                                 static_cast<std::size_t>(args.sources.size) *
                                 static_cast<std::size_t>(args.normals != nullptr ? 1 : 3);
    const std::int64_t units = static_cast<std::int64_t>(4) * tenuon::core::current_device_sm_count();
    const std::int64_t total_batch = args.n_batch;
    for (std::int64_t k_base = 0; k_base < total_batch; k_base += kMaxBatchCases) {
        const tenuon::core::Index k_chunk =
            static_cast<tenuon::core::Index>(std::min<std::int64_t>(total_batch - k_base, kMaxBatchCases));
        BatchPathArgs chunk_args = offset_batch_args(args, k_base, k_chunk, per_case);
        const unsigned int groups = blocks_for(chunk_args.n_batch, kBatchCases);
        const std::int64_t tiles = static_cast<std::int64_t>(columns) * groups;
        const std::int64_t slices = std::clamp<std::int64_t>((8 * units + tiles - 1) / tiles, 1, 65535);
        chunk_args.slice = static_cast<tenuon::core::Index>(
            std::max<std::int64_t>((chunk_args.targets.size + slices - 1) / slices, 4));
        const dim3 grid(columns, blocks_for(chunk_args.targets.size, chunk_args.slice), groups);
        if (chunk_args.normals != nullptr) {
            batch_path_entries_kernel<true><<<grid, kBatchLanes, 0, stream.native_handle()>>>(chunk_args);
        } else {
            batch_path_entries_kernel<false><<<grid, kBatchLanes, 0, stream.native_handle()>>>(chunk_args);
        }
        TENUON_GPU_CHECK(cudaGetLastError());
    }
}

/// Launch of batch_line_sum_kernel. The unit of the times is one source of a wave.
template <typename Real>
void launch_batch_line_sums(const BatchLineArgs& args, const tenuon::core::Stream& stream) {
    static_assert(std::is_same_v<Real, double>);
    const std::int64_t others = static_cast<std::int64_t>(blocks_for(args.targets.size, kBatchLanes)) * blocks_for(args.n_batch, kBatchCases);
    const RowSlices slices = balanced_slices(blocks_for(args.sources.size, kBatchWaves), others,
                                             tenuon::core::current_device_sm_count(), 4.0, 0.2, 10.0);
    const std::size_t values = static_cast<std::size_t>(args.n_batch) * static_cast<std::size_t>(args.targets.size);
    launch_batch_sums(args, values, slices, stream, [&](const dim3& grid, const BatchLineArgs& a) {
        batch_line_sum_kernel<kBatchWaves><<<grid, kBatchWaves * kBatchLanes, 0, stream.native_handle()>>>(a);
    });
}

}  // namespace tenuon::ops::detail

#endif  // TENUON_ROCM_DEVICE_COMPILATION
