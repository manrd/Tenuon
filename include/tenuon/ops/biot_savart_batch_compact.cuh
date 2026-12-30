// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Float32 kernels of the batched line integrals, for GPUs with waves of 32 lanes.
//
// All cases of a batch have the same targets and the same sources. The cases differ in the source
// strengths, and in the direction of the end rays or in the projection axis. A wave evaluates up to
// eight cases together. It computes the velocity of the legs and the data of the two path ends one
// time for all cases. A case then needs about 65 float32 operations for a pair, and a complete path
// with three legs about 230.
//
//   - Sums: a lane has one target, and the lanes of a wave use the same source. The four waves of a
//     block have the same targets, and each wave takes every fourth source.
//   - Matrices and tensors: a lane has one source, and the lanes of a wave use the same targets. For
//     a large output, a lane has two sources and stores both results directly one after the other
//     (see line_stores.cuh).
//   - Projected 2D sums: with the displacement r from a source to a target and m = n x axis, the
//     term of a pair is g (q . m), where q = r / (|r|^2 + rc2) is the same in all cases.
//
// The pair forms are in biot_savart_compact_pair.hpp. A rare leg or a rare ray uses the forms in
// biot_savart.cuh. A lane adds PART terms in float32 and then adds this part to a sum with an error
// term, as in biot_savart_compact_sums.cuh. All sums have a fixed order, so the results are
// repeatable.

#include <algorithm>
#include <limits>
#include <cstddef>
#include <cstdint>

#include "tenuon/core/kernel_args.hpp"
#include "tenuon/core/scratch_arena.hpp"
#include "tenuon/ops/biot_savart_batch_rocm.cuh"
#include "tenuon/ops/biot_savart_compact_projected.cuh"
#include "tenuon/ops/biot_savart_compact_sums.cuh"
#include "tenuon/ops/line_stores.cuh"
#include "tenuon/ops/partial_sums.cuh"

#if TENUON_ROCM_DEVICE_COMPILATION

namespace tenuon::ops::compact {

/// Waves of a block of a sum kernel, and cases that a wave evaluates together.
inline constexpr int kBatchWaves = 4;
inline constexpr int kBatchCases = 8;

/// 1 / (4 pi) and 1 / (2 pi) as sums of two float32 numbers.
inline constexpr FloatPair kInv4Pi = {0x1.45f306p-4f, 0x1.b9391p-29f};
inline constexpr FloatPair kInv2Pi = {0x1.45f306p-3f, 0x1.b9391p-28f};

/// Product of a sum and a factor. An infinite sum has no error.
__device__ TENUON_FORCEINLINE float scaled_value(const ErrorSum& v, const FloatPair& factor) noexcept {
    const float low = ::fmaf(v.error, factor.hi, v.sum * factor.lo);
    return ::fmaf(v.sum, factor.hi, tenuon::core::Math<float>::isfinite(low) ? low : 0.0f);
}

/// s + f v
__device__ TENUON_FORCEINLINE Vec3f add_product(float f, const Vec3f& v, const Vec3f& s) noexcept {
    return {::fmaf(f, v.x, s.x), ::fmaf(f, v.y, s.y), ::fmaf(f, v.z, s.z)};
}

/// Read a number that no kernel changes. The compiler can then use a scalar load for an address
/// that is equal in all lanes, also in a loop with stores.
__device__ TENUON_FORCEINLINE float constant_load(const float* p) noexcept {
    using Constant = const __attribute__((address_space(4))) float;
    return *(Constant*)p;
}

__device__ TENUON_FORCEINLINE Vec3f constant_row(const float* p, std::size_t row) noexcept {
    return {constant_load(p + 3U * row), constant_load(p + 3U * row + 1U), constant_load(p + 3U * row + 2U)};
}

/// Vertex m of the path j (see OpenPolylineView::load_vertex).
__device__ TENUON_FORCEINLINE Vec3f constant_vertex(const OpenPolylineView<float>& s, Index j, Index m) noexcept {
    const std::size_t row = static_cast<std::size_t>(j);
    const bool one_array = s.vertices != nullptr;
    return constant_row(one_array ? s.vertices : s.vert_ptrs[m],
                        one_array ? row * static_cast<std::size_t>(s.n_verts) + static_cast<std::size_t>(m) : row);
}

/// Squared core radius of the source j (see detail::load_source_rc2).
__device__ TENUON_FORCEINLINE float constant_rc2(const float* rc2_src, float scalar_rc2, Index j) noexcept {
    return rc2_src != nullptr ? constant_load(rc2_src + j) : scalar_rc2;
}

/// Arguments of the path kernels. normals is a null pointer when the output is a vector.
struct BatchPathArguments {
    tenuon::core::ConstVec3AoS<float> targets;
    const float* normals;
    OpenPolylineView<float> sources;
    const float* ray_dir;
    const float* strength;
    float* out;
    /// Partial sums, or a null pointer when a block writes complete sums.
    ErrorSum* parts;
    Index n_batch;
    /// Rows of four sources of a block (sums), or groups of targets of a block (entries).
    Index slice;
    bool ray_dir_per_source;
    bool segments;
    bool rays;
    /// Order of the targets for the entries of a large output (see RowOrder).
    Index row_distance = 1;
    Index row_groups = 1;
};

/// Strengths and ray directions of the source j in the cases of a wave. A case after the last one
/// has the data of the last case.
struct CaseData {
    float strength[kBatchCases];
    Vec3f direction[kBatchCases];
};

__device__ TENUON_FORCEINLINE CaseData load_cases(
    const BatchPathArguments& args, Index first_case, int cases, Index j) noexcept {
    const std::size_t ns = static_cast<std::size_t>(args.sources.size);
    const std::size_t k = static_cast<std::size_t>(first_case);
    const float* strength = args.strength + k * ns + static_cast<std::size_t>(j);
    // Without rays, the kernel reads a row that exists and does not use it.
    const std::size_t row = args.ray_dir_per_source ? k * ns + static_cast<std::size_t>(j) : k;
    const std::size_t rows = args.ray_dir_per_source ? ns : 1U;
    const float* direction = args.rays ? args.ray_dir + 3U * row : args.targets.ptr;
    const std::size_t step = args.rays ? 3U * rows : 0U;
    CaseData v;
    TENUON_UNROLL
    for (int c = 0; c < kBatchCases; ++c) {
        v.strength[c] = constant_load(strength);
        v.direction[c] = constant_row(direction, 0U);
        strength += c + 1 < cases ? ns : 0U;
        direction += c + 1 < cases ? step : 0U;
    }
    return v;
}

/// Velocity of the legs of a path and the data of its two ends, for a few targets.
template <int TARGETS>
struct PathGeometry {
    Vec3f legs[TARGETS];
    RayEnd first[TARGETS], last[TARGETS];
};

template <int TARGETS>
__device__ TENUON_FORCEINLINE PathGeometry<TARGETS> path_geometry(
    const Vec3f (&x)[TARGETS], const BatchPathArguments& args, Index j, float rc2) noexcept {
    const OpenPolylineView<float>& s = args.sources;
    PathGeometry<TARGETS> g;
    NodeDistance node[TARGETS];
    Vec3f a = constant_vertex(s, j, 0);
    TENUON_UNROLL
    for (int t = 0; t < TARGETS; ++t) {
        node[t] = node_distance(x[t] - a);
        g.first[t] = ray_end(node[t], rc2);
        g.legs[t] = Vec3f::zero();
    }
    if (args.segments) {
        #pragma unroll 1
        for (Index m = 1; m < s.n_verts; ++m) {
            const Vec3f b = constant_vertex(s, j, m);
            const SegmentGroup<float> leg = {a, b, {1.0f, rc2, true}, 0};
            const SegmentRecord<float> rec = SegmentSteps<float>::record(leg);
            bool rare[TARGETS];
            bool any = false;
            TENUON_UNROLL
            for (int t = 0; t < TARGETS; ++t) {
                const NodeDistance next = node_distance(x[t] - b);
                const Term v = segment_term(node[t], next, rec, NoExtraCore{});
                g.legs[t] = add_product(v.f, v.c, g.legs[t]);
                rare[t] = v.rare & rec.live;
                any |= rare[t];
                node[t] = next;
            }
            if (any_lane(any)) [[unlikely]] {
                TENUON_UNROLL
                for (int t = 0; t < TARGETS; ++t) {
                    if (rare[t]) {
                        g.legs[t] += SegmentSteps<float>::single(x[t], leg, 0.0f);
                    }
                }
            }
            a = b;
        }
    } else {
        a = constant_vertex(s, j, s.n_verts - 1);
        TENUON_UNROLL
        for (int t = 0; t < TARGETS; ++t) {
            node[t] = node_distance(x[t] - a);
        }
    }
    TENUON_UNROLL
    for (int t = 0; t < TARGETS; ++t) {
        g.last[t] = ray_end(node[t], rc2);
    }
    return g;
}

/// Velocity of a ray with strength 1 from the first or from the last node of the path j. The
/// result is zero when the ray is not rare.
__device__ TENUON_FORCEINLINE Vec3f rare_ray(
    const Vec3f& x, const RayEnd& e, const Vec3f& d, const OpenPolylineView<float>& s, Index j, bool last,
    float rc2) noexcept {
    if (!ray_term(e, d, rc2).rare) {
        return Vec3f::zero();
    }
    const RayGroup<float> ray = {s.load_vertex(j, last ? s.n_verts - 1 : 0), d, {1.0f, rc2, true}, 0};
    return RaySteps<float>::single(x, ray, 0.0f);
}

/// Add the parts of the four waves for one value of a lane.
__device__ TENUON_FORCEINLINE ErrorSum add_waves(const ErrorSum (&v)[kBatchWaves]) noexcept {
    ErrorSum total = v[0];
    TENUON_UNROLL
    for (int w = 1; w < kBatchWaves; ++w) {
        total.add(v[w]);
    }
    return total;
}

/// Sums over the sources for all cases (biot_savart_open_polyline_eval_batch). Block (x, y, z) has
/// 32 targets, a slice of the sources and up to eight cases.
template <int PART>
__global__ void __launch_bounds__(kBatchWaves * kLanes) batch_path_sum_compact_kernel(
    [[maybe_unused]] BatchPathArguments by_value) {
#if TENUON_FIXED_POINT_F64
    const BatchPathArguments& args = tenuon::core::kernel_argument_block(by_value);
    // The waves exchange the sums of two cases at a time. More shared memory would limit the
    // number of blocks that run together.
    __shared__ ErrorSum sh[2][3][kLanes][kBatchWaves];
    const int lane = static_cast<int>(threadIdx.x) % kLanes;
    const int wave = first_lane(static_cast<I32>(threadIdx.x) / kLanes);
    const Index nt = args.targets.size;
    const Index ns = args.sources.size;
    const Index i = static_cast<Index>(blockIdx.x) * kLanes + lane;
    const bool valid = i < nt;
    const Vec3f x[1] = {args.targets.load(valid ? i : nt - 1)};
    const Index begin = static_cast<Index>(blockIdx.y) * args.slice * kBatchWaves;
    const Index end = fixed::min_i(begin + args.slice * kBatchWaves, ns);
    const Index k0 = static_cast<Index>(blockIdx.z) * kBatchCases;
    const int cases = fixed::min_i(args.n_batch - k0, kBatchCases);

    ErrorSum sum[kBatchCases][3];
    TENUON_UNROLL
    for (int c = 0; c < kBatchCases; ++c) {
        sum[c][0] = sum[c][1] = sum[c][2] = ErrorSum::zero();
    }
    Index j = begin + wave;
    #pragma unroll 1
    while (j < end) {
        Vec3f part[kBatchCases];
        TENUON_UNROLL
        for (int c = 0; c < kBatchCases; ++c) {
            part[c] = Vec3f::zero();
        }
        int terms = 0;
        #pragma unroll 1
        do {
            // The scalar registers have the data of the cases, so the kernel reads its arguments
            // again for each source.
            const BatchPathArguments& now = tenuon::core::reload_kernel_argument(args);
            const CaseData data = load_cases(now, k0, cases, j);
            const float rc2 = constant_rc2(now.sources.rc2_src, now.sources.scalar_rc2, j);
            const PathGeometry<1> g = path_geometry(x, now, j, rc2);
            const bool rays = now.rays;
            bool rare = false;
            TENUON_UNROLL
            for (int c = 0; c < kBatchCases; ++c) {
                if (c < cases) {
                    const float w = data.strength[c];
                    part[c] = add_product(w, g.legs[0], part[c]);
                    if (rays) {
                        const Term a = ray_term(g.first[0], data.direction[c], rc2);
                        const Term b = ray_term(g.last[0], data.direction[c], rc2);
                        part[c] = add_product(-w * a.f, a.c, part[c]);
                        part[c] = add_product(w * b.f, b.c, part[c]);
                        rare |= a.rare | b.rare;
                    }
                }
            }
            if (any_lane(rare)) [[unlikely]] {
                #pragma unroll 1
                for (int c = 0; c < cases; ++c) {
                    const BatchPathArguments& late = tenuon::core::reload_kernel_argument(args);
                    const Index k = k0 + c;
                    const float w = late.strength[static_cast<std::size_t>(k) * static_cast<std::size_t>(ns) + static_cast<std::size_t>(j)];
                    const Vec3f d = detail::load_batch_ray_dir(late.ray_dir, late.ray_dir_per_source, ns, k, j, true);
                    const Vec3f v = (rare_ray(x[0], g.last[0], d, late.sources, j, true, rc2) -
                                     rare_ray(x[0], g.first[0], d, late.sources, j, false, rc2)) * w;
                    TENUON_UNROLL
                    for (int u = 0; u < kBatchCases; ++u) {
                        part[u].x = u == c ? part[u].x + v.x : part[u].x;
                        part[u].y = u == c ? part[u].y + v.y : part[u].y;
                        part[u].z = u == c ? part[u].z + v.z : part[u].z;
                    }
                }
            }
            ++terms;
            j += kBatchWaves;
        } while ((j < end) & (terms < PART));
        TENUON_UNROLL
        for (int c = 0; c < kBatchCases; ++c) {
            sum[c][0].add(part[c].x);
            sum[c][1].add(part[c].y);
            sum[c][2].add(part[c].z);
        }
    }

    const std::size_t values = static_cast<std::size_t>(args.n_batch) * static_cast<std::size_t>(nt) * 3U;
    TENUON_UNROLL
    for (int c = 0; c < kBatchCases; c += 2) {
        if (c < cases) {
            TENUON_UNROLL
            for (int q = 0; q < 3; ++q) {
                sh[0][q][lane][wave] = sum[c][q];
                sh[1][q][lane][wave] = sum[c + 1][q];
            }
            __syncthreads();
            if (valid && wave < 2 && c + wave < cases) {
                const std::size_t e =
                    (static_cast<std::size_t>(k0 + c + wave) * static_cast<std::size_t>(nt) + static_cast<std::size_t>(i)) * 3U;
                TENUON_UNROLL
                for (int q = 0; q < 3; ++q) {
                    const ErrorSum total = add_waves(sh[wave][q][lane]);
                    if (args.parts != nullptr) {
                        args.parts[static_cast<std::size_t>(blockIdx.y) * values + e + static_cast<std::size_t>(q)] = total;
                    } else {
                        args.out[e + static_cast<std::size_t>(q)] = scaled_value(total, kInv4Pi);
                    }
                }
            }
            __syncthreads();
        }
    }
#endif
}

/// Matrix or tensor entries for all cases. A wave has 32 sources, a slice of the targets and up to
/// eight cases, and it evaluates TARGETS targets together. With WIDE, a wave has 64 sources (see
/// line_stores.cuh). PROJECTED: one entry is the product of the velocity and the normal.
template <bool PROJECTED, int TARGETS, bool WIDE>
__global__ void __launch_bounds__(kLanes) batch_path_entries_compact_kernel(
    [[maybe_unused]] BatchPathArguments by_value) {
#if TENUON_FIXED_POINT_F64
    const BatchPathArguments& args = tenuon::core::kernel_argument_block(by_value);
    constexpr int kValues = PROJECTED ? 1 : 3;
    constexpr int kParts = WIDE ? 2 : 1;
    using Entry = std::conditional_t<PROJECTED, float, Vec3f>;
    const int lane = static_cast<int>(threadIdx.x);
    const Index nt = args.targets.size;
    const Index ns = args.sources.size;
    const Index k0 = static_cast<Index>(blockIdx.z) * kBatchCases;
    const int cases = fixed::min_i(args.n_batch - k0, kBatchCases);
    const Index distance = WIDE ? args.row_distance : 1;
    // First entry of a row of the case k, or of a row of the first case.
    const auto entry = [&](Index k, Index i) {
        return args.out + (static_cast<std::size_t>(k) * static_cast<std::size_t>(nt) + static_cast<std::size_t>(i)) *
                              static_cast<std::size_t>(ns) * kValues;
    };
    const auto store = [](float* e, const Entry& v) {
        if constexpr (PROJECTED) {
            *e = v;
        } else {
            e[0] = v.x;
            e[1] = v.y;
            e[2] = v.z;
        }
    };
    Index group = static_cast<Index>(blockIdx.y) * args.slice;
    const Index last_group =
        fixed::min_i(group + args.slice, WIDE ? distance * args.row_groups : (nt + TARGETS - 1) / TARGETS);
    #pragma unroll 1
    for (; group < last_group; ++group) {
        // The first target of the group, and the first source of the wave. With WIDE, the first
        // source can be before source zero or after the last source.
        const Index base = WIDE ? RowOrder::first_row(group, distance, args.row_groups, TARGETS) : group * TARGETS;
        Index first = static_cast<Index>(blockIdx.x) * (WIDE ? kLineColumns : kLanes);
        if constexpr (WIDE) {
            first -= entries_after_line<kValues>(entry(0, base));
            if (base >= nt || first >= ns) {
                continue;
            }
        }
        // The last group can have fewer targets. It then uses the last target more than once.
        Vec3f x[TARGETS];
        Vec3f normal[TARGETS];
        TENUON_UNROLL
        for (int t = 0; t < TARGETS; ++t) {
            const std::size_t row = static_cast<std::size_t>(fixed::min_i(base + t * distance, nt - 1));
            x[t] = constant_row(args.targets.ptr, row);
            normal[t] = PROJECTED ? constant_row(args.normals, row) * tenuon::core::Math<float>::inv_4pi() : Vec3f::zero();
            if constexpr (WIDE && PROJECTED) {
#if defined(__GFX12__)
                // Keep the target normals in vector registers so gfx1201 stays within its SGPR limit.
                asm("" : "+v"(normal[t].x));
                asm("" : "+v"(normal[t].y));
                asm("" : "+v"(normal[t].z));
#endif
            }
        }
        // Entries of the source j in the case k.
        const auto entries = [&](const PathGeometry<TARGETS>& g, Index j, float rc2, Index k, Entry (&e)[TARGETS]) {
            Vec3f d = Vec3f::zero();
            if (args.rays) {
                d = args.ray_dir_per_source
                        ? detail::load_batch_ray_dir(args.ray_dir, true, ns, k, j, true)
                        : constant_row(args.ray_dir, static_cast<std::size_t>(k));
            }
            Vec3f v[TARGETS];
            bool rare = false;
            TENUON_UNROLL
            for (int t = 0; t < TARGETS; ++t) {
                v[t] = g.legs[t];
                if (args.rays) {
                    const Term a = ray_term(g.first[t], d, rc2);
                    const Term b = ray_term(g.last[t], d, rc2);
                    v[t] = add_product(b.f, b.c, add_product(-a.f, a.c, v[t]));
                    rare |= a.rare | b.rare;
                }
            }
            if (any_lane(rare)) [[unlikely]] {
                TENUON_UNROLL
                for (int t = 0; t < TARGETS; ++t) {
                    v[t] += rare_ray(x[t], g.last[t], d, args.sources, j, true, rc2);
                    v[t] -= rare_ray(x[t], g.first[t], d, args.sources, j, false, rc2);
                }
            }
            TENUON_UNROLL
            for (int t = 0; t < TARGETS; ++t) {
                if constexpr (PROJECTED) {
                    e[t] = dot(v[t], normal[t]);
                } else {
                    e[t] = v[t] * tenuon::core::Math<float>::inv_4pi();
                }
            }
        };
        // With WIDE, the geometry of the first 32 sources waits here for the other 32 sources.
        PathGeometry<TARGETS> held = {};
        Index held_source = 0;
        float held_rc2 = 0.0f;
        #pragma unroll 1
        for (int part = 0; part < kParts; ++part) {
            const Index column = first + part * kLanes + lane;
            const bool inside = in_range(column, ns);
            const Index j = inside ? column : ns - 1;
            const float rc2 = detail::load_source_rc2(args.sources.rc2_src, args.sources.scalar_rc2, j);
            const PathGeometry<TARGETS> g = path_geometry(x, args, j, rc2);
            if (WIDE && part == 0) {
                held = g;
                held_source = j;
                held_rc2 = rc2;
                continue;
            }
            #pragma unroll 1
            for (int c = 0; c < cases; ++c) {
                const Index k = k0 + c;
                Entry value[TARGETS];
                if constexpr (WIDE) {
                    Entry left[TARGETS];
                    entries(held, held_source, held_rc2, k, left);
                    entries(g, j, rc2, k, value);
                    const bool all = (first >= 0) & (ns - first >= kLineColumns);
                    TENUON_UNROLL
                    for (int t = 0; t < TARGETS; ++t) {
                        const Index i = base + t * distance;
                        if (i < nt) {
                            float* const e = entry(k, i) + static_cast<std::ptrdiff_t>(first) * kValues + lane * kValues;
                            if (all) [[likely]] {
                                // Both halves of a line, one directly after the other.
                                store(e, left[t]);
                                store(e + kLanes * kValues, value[t]);
                            } else {
                                if (in_range(first + lane, ns)) {
                                    store(e, left[t]);
                                }
                                if (inside) {
                                    store(e + kLanes * kValues, value[t]);
                                }
                            }
                        }
                    }
                } else {
                    entries(g, j, rc2, k, value);
                    float* const e = entry(k, base) + static_cast<std::size_t>(first) * kValues;
                    TENUON_UNROLL
                    for (int t = 0; t < TARGETS; ++t) {
                        if (inside && base + t < nt) {
                            store(e + static_cast<std::size_t>(t) * static_cast<std::size_t>(ns) * kValues + lane * kValues,
                                  value[t]);
                        }
                    }
                }
            }
        }
    }
#endif
}

/// Arguments of batch_line_sum_compact_kernel.
struct BatchLineArguments {
    OrientedTargetView<float> targets;
    Line2DSourceView<float> sources;
    const float* strength;
    const float* axis;
    float* out;
    /// Partial sums, or a null pointer when a block writes complete sums.
    ErrorSum* parts;
    Index n_batch;
    /// Rows of four sources of a block.
    Index slice;
};

/// Projected 2D sums for all cases (biot_savart_2d_proj_batch), with the block layout of
/// batch_path_sum_compact_kernel.
template <int PART>
__global__ void __launch_bounds__(kBatchWaves * kLanes) batch_line_sum_compact_kernel(
    [[maybe_unused]] BatchLineArguments by_value) {
#if TENUON_FIXED_POINT_F64
    const BatchLineArguments& args = tenuon::core::kernel_argument_block(by_value);
    __shared__ ErrorSum sh[kBatchCases][kLanes][kBatchWaves];
    const int lane = static_cast<int>(threadIdx.x) % kLanes;
    const int wave = first_lane(static_cast<I32>(threadIdx.x) / kLanes);
    const Index nt = args.targets.size;
    const Index ns = args.sources.size;
    const Index i = static_cast<Index>(blockIdx.x) * kLanes + lane;
    const bool valid = i < nt;
    const auto target = args.targets.load(valid ? i : nt - 1);
    const Index begin = static_cast<Index>(blockIdx.y) * args.slice * kBatchWaves;
    const Index end = fixed::min_i(begin + args.slice * kBatchWaves, ns);
    const Index k0 = static_cast<Index>(blockIdx.z) * kBatchCases;
    // A case after the last one repeats the last case, and its result is not used.
    const auto case_index = [&](int c) { return static_cast<std::size_t>(fixed::min_i(k0 + c, args.n_batch - 1)); };

    Vec3f m[kBatchCases];
    ErrorSum sum[kBatchCases];
    TENUON_UNROLL
    for (int c = 0; c < kBatchCases; ++c) {
        const float* const axis = args.axis + 3U * case_index(c);
        m[c] = accurate_cross(target.normal, Vec3f{axis[0], axis[1], axis[2]});
        sum[c] = ErrorSum::zero();
    }
    Index j = begin + wave;
    #pragma unroll 1
    while (j < end) {
        float part[kBatchCases];
        TENUON_UNROLL
        for (int c = 0; c < kBatchCases; ++c) {
            part[c] = 0.0f;
        }
        int terms = 0;
        #pragma unroll 1
        do {
            float strength[kBatchCases];
            TENUON_UNROLL
            for (int c = 0; c < kBatchCases; ++c) {
                strength[c] = args.strength[case_index(c) * static_cast<std::size_t>(ns) + static_cast<std::size_t>(j)];
            }
            const Vec3f r = target.pos - load_row(args.sources.sources, j);
            const float rc2 = detail::load_source_rc2(args.sources.rc2_src, args.sources.scalar_rc2, j);
            const float d = ::fmaf(r.z, r.z, ::fmaf(r.y, r.y, ::fmaf(r.x, r.x, rc2)));
            bool rare;
            const float inv = quotient(1.0f, d, rare);
            // A coordinate that is not a number has no term. The product with zero would keep it.
            const Vec3f q = {rare ? 0.0f : r.x * inv, rare ? 0.0f : r.y * inv, rare ? 0.0f : r.z * inv};
            TENUON_UNROLL
            for (int c = 0; c < kBatchCases; ++c) {
                part[c] = ::fmaf(dot(q, m[c]), strength[c], part[c]);
            }
            if (any_lane(rare)) [[unlikely]] {
                // The general form: a divisor above zero, or no term.
                TENUON_UNROLL
                for (int c = 0; c < kBatchCases; ++c) {
                    part[c] += (rare & (d > 0.0f)) ? dot(r, m[c]) * (strength[c] / d) : 0.0f;
                }
            }
            ++terms;
            j += kBatchWaves;
        } while ((j < end) & (terms < PART));
        TENUON_UNROLL
        for (int c = 0; c < kBatchCases; ++c) {
            sum[c].add(part[c]);
        }
    }
    TENUON_UNROLL
    for (int c = 0; c < kBatchCases; ++c) {
        sh[c][lane][wave] = sum[c];
    }
    __syncthreads();
    // Each wave adds the parts of the four waves for every fourth case.
    const bool nan_q = (ns > 0) && (tenuon::core::Math<float>::isnan(target.pos.x) ||
                                    tenuon::core::Math<float>::isnan(target.pos.y) ||
                                    tenuon::core::Math<float>::isnan(target.pos.z));
    const std::size_t values = static_cast<std::size_t>(args.n_batch) * static_cast<std::size_t>(nt);
    TENUON_UNROLL
    for (int c = 0; c < kBatchCases; c += kBatchWaves) {
        const Index k = k0 + c + wave;
        if (valid && k < args.n_batch) {
            const ErrorSum total = add_waves(sh[c + wave][lane]);
            const std::size_t e = static_cast<std::size_t>(k) * static_cast<std::size_t>(nt) + static_cast<std::size_t>(i);
            if (args.parts != nullptr) {
                args.parts[static_cast<std::size_t>(blockIdx.y) * values + e] =
                    nan_q ? ErrorSum{std::numeric_limits<float>::quiet_NaN(), 0.0f} : total;
            } else {
                args.out[e] = nan_q ? std::numeric_limits<float>::quiet_NaN() : scaled_value(total, kInv2Pi);
            }
        }
    }
#endif
}

/// out[e] = factor times the sum over t < n_parts of parts[t][e], for the n_values numbers of a part.
template <typename Real>
__global__ void add_error_sums_kernel(
    const ErrorSum* parts, std::size_t n_values, Index n_parts, FloatPair factor, Real* out) {
    constexpr int kAhead = 8;
    const std::size_t e = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= n_values) {
        return;
    }
    ErrorSum total = ErrorSum::zero();
    #pragma unroll 1
    for (Index b = 0; b < n_parts; b += kAhead) {
        // The loads of eight numbers overlap.
        ErrorSum v[kAhead];
        TENUON_UNROLL
        for (int k = 0; k < kAhead; ++k) {
            v[k] = parts[static_cast<std::size_t>(fixed::min_i(b + k, n_parts - 1)) * n_values + e];
        }
        TENUON_UNROLL
        for (int k = 0; k < kAhead; ++k) {
            const bool used = b + k < n_parts;
            total.add(ErrorSum{used ? v[k].sum : 0.0f, used ? v[k].error : 0.0f});
        }
    }
    out[e] = scaled_value(total, factor);
}

/// Maximum batch cases per kernel launch so grid.z stays within 65535.
inline constexpr std::int64_t kMaxBatchCases = std::int64_t{65535} * kBatchCases;

[[nodiscard]] inline BatchPathArguments offset_batch_args(
    BatchPathArguments args, std::int64_t k_base, Index k_chunk, std::size_t per_case_out) noexcept {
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

[[nodiscard]] inline BatchLineArguments offset_batch_args(
    BatchLineArguments args, std::int64_t k_base, Index k_chunk, std::size_t per_case_out) noexcept {
    const std::size_t base = static_cast<std::size_t>(k_base);
    const std::size_t ns = static_cast<std::size_t>(args.sources.size);
    args.strength += base * ns;
    args.axis += base * 3U;
    args.out += base * per_case_out;
    args.n_batch = k_chunk;
    return args;
}

/// Launch a sum kernel over the sources. values is the number of output numbers of the batch. The
/// kernel writes complete sums, or partial sums when several blocks share a target.
template <typename Arguments, typename Launch>
void launch_batch_sums(
    Arguments args, std::size_t values, const FloatPair& factor, const detail::RowSlices& slices,
    const tenuon::core::Stream& stream, const Launch& launch) {
    using detail::blocks_for;
    if (args.n_batch <= 0) {
        return;
    }
    const std::size_t per_case = values / static_cast<std::size_t>(args.n_batch);
    const std::int64_t total_batch = args.n_batch;
    constexpr int kBlock = 128;
    for (std::int64_t k_base = 0; k_base < total_batch; k_base += kMaxBatchCases) {
        const Index k_chunk = static_cast<Index>(std::min<std::int64_t>(total_batch - k_base, kMaxBatchCases));
        Arguments chunk_args = offset_batch_args(args, k_base, k_chunk, per_case);
        const std::size_t chunk_values = static_cast<std::size_t>(k_chunk) * per_case;
        chunk_args.slice = static_cast<Index>(slices.size);
        const dim3 grid(blocks_for(chunk_args.targets.size, kLanes), static_cast<unsigned int>(slices.count),
                        blocks_for(chunk_args.n_batch, kBatchCases));
        if (slices.count == 1) {
            launch(grid, chunk_args);
            TENUON_GPU_CHECK(cudaGetLastError());
            continue;
        }
        tenuon::core::ScratchArena arena(stream.backend());
        auto parts = arena.allocate<ErrorSum>(static_cast<std::size_t>(slices.count) * chunk_values, stream);
        chunk_args.parts = parts.data();
        launch(grid, chunk_args);
        TENUON_GPU_CHECK(cudaGetLastError());
        add_error_sums_kernel<float>
            <<<blocks_for(static_cast<std::int64_t>(chunk_values), kBlock), kBlock, 0, stream.native_handle()>>>(
                parts.data(), chunk_values, static_cast<Index>(slices.count), factor, chunk_args.out);
        TENUON_GPU_CHECK(cudaGetLastError());
    }
}

/// Slices of the sources for a sum kernel: about `waves` waves for each SIMD unit, and at least
/// `least` sources for each wave. A float32 instruction waits for the result of the one before
/// it, so a SIMD unit needs many waves. The memory for the partial sums depends on the number of
/// SIMD units, not on the number of pairs.
template <typename Arguments>
[[nodiscard]] detail::RowSlices batch_slices(const Arguments& args, std::int64_t waves, std::int64_t least) {
    using detail::blocks_for;
    const std::int64_t rows = blocks_for(args.sources.size, kBatchWaves);
    const std::int64_t others = static_cast<std::int64_t>(blocks_for(args.targets.size, kLanes)) *
                                blocks_for(args.n_batch, kBatchCases);
    const std::int64_t wanted = (waves * tenuon::core::current_device_sm_count() + others - 1) / others;
    const std::int64_t slices = std::clamp<std::int64_t>(wanted, 1, std::max<std::int64_t>(rows / least, 1));
    const std::int64_t size = (rows + slices - 1) / slices;
    return {size, (rows + size - 1) / size};
}

/// Launch of batch_path_sum_compact_kernel.
template <int PART = kPartTerms>
void batch_path_sum_compact_rocm(const BatchPathArguments& args, const tenuon::core::Stream& stream) {
    const std::size_t values = static_cast<std::size_t>(args.n_batch) * static_cast<std::size_t>(args.targets.size) * 3U;
    launch_batch_sums(args, values, kInv4Pi, batch_slices(args, 32, 4), stream,
                      [&](const dim3& grid, const BatchPathArguments& a) {
        batch_path_sum_compact_kernel<PART><<<grid, kBatchWaves * kLanes, 0, stream.native_handle()>>>(a);
    });
}

/// Launch of batch_line_sum_compact_kernel.
template <int PART = kPartTerms>
void batch_line_sum_compact_rocm(const BatchLineArguments& args, const tenuon::core::Stream& stream) {
    const std::size_t values = static_cast<std::size_t>(args.n_batch) * static_cast<std::size_t>(args.targets.size);
    launch_batch_sums(args, values, kInv2Pi, batch_slices(args, 16, 24), stream,
                      [&](const dim3& grid, const BatchLineArguments& a) {
        batch_line_sum_compact_kernel<PART><<<grid, kBatchWaves * kLanes, 0, stream.native_handle()>>>(a);
    });
}

/// Launch of batch_path_entries_compact_kernel, with about 24 waves for each SIMD unit, or with 64
/// waves for a large output.
template <int TARGETS = 4>
void batch_path_entries_compact_rocm(BatchPathArguments args, const tenuon::core::Stream& stream) {
    using detail::blocks_for;
    if (args.n_batch <= 0) {
        return;
    }
    const std::int64_t nt = args.targets.size;
    const std::int64_t row = static_cast<std::int64_t>(args.sources.size) * (args.normals != nullptr ? 1 : 3);
    const std::size_t per_case = static_cast<std::size_t>(nt) * static_cast<std::size_t>(row);
    const RowOrder order = row_order(row, nt, TARGETS);
    const std::int64_t total_batch = args.n_batch;
    for (std::int64_t k_base = 0; k_base < total_batch; k_base += kMaxBatchCases) {
        const Index k_chunk = static_cast<Index>(std::min<std::int64_t>(total_batch - k_base, kMaxBatchCases));
        BatchPathArguments chunk_args = offset_batch_args(args, k_base, k_chunk, per_case);
        // All cases have the same position of the lines when a case has complete lines.
        const bool wide = memory_is_limit(row * nt * chunk_args.n_batch) &&
                          (chunk_args.n_batch == 1 || nt * row % kLineColumns == 0) &&
                          order.distance * order.groups < (std::int64_t{1} << 31) / TARGETS;
        const std::int64_t row_groups = wide ? order.distance * order.groups : (nt + TARGETS - 1) / TARGETS;
        const unsigned int columns = wide ? blocks_for(chunk_args.sources.size + std::int64_t{kLineColumns - 1}, kLineColumns)
                                          : blocks_for(chunk_args.sources.size, kLanes);
        const unsigned int groups = blocks_for(chunk_args.n_batch, kBatchCases);
        const std::int64_t tiles = static_cast<std::int64_t>(columns) * groups;
        // Fewer waves with 64 sources than with 32 sources are in a SIMD unit at the same time, so an equal
        // load needs shorter waves.
        const std::int64_t waves = wide ? 64 : 24;
        const std::int64_t slices = std::clamp<std::int64_t>((waves * fixed::simd_count() + tiles - 1) / tiles, 1, 65535);
        chunk_args.slice = static_cast<Index>((row_groups + slices - 1) / slices);
        chunk_args.row_distance = static_cast<Index>(order.distance);
        chunk_args.row_groups = static_cast<Index>(order.groups);
        const dim3 grid(columns, blocks_for(row_groups, chunk_args.slice), groups);
        const auto launch = [&]<bool WIDE>() {
            if (chunk_args.normals != nullptr) {
                batch_path_entries_compact_kernel<true, TARGETS, WIDE><<<grid, kLanes, 0, stream.native_handle()>>>(chunk_args);
            } else {
                batch_path_entries_compact_kernel<false, TARGETS, WIDE><<<grid, kLanes, 0, stream.native_handle()>>>(chunk_args);
            }
        };
        if (wide) {
            launch.template operator()<true>();
        } else {
            launch.template operator()<false>();
        }
        TENUON_GPU_CHECK(cudaGetLastError());
    }
}

}  // namespace tenuon::ops::compact

#endif  // TENUON_ROCM_DEVICE_COMPILATION
