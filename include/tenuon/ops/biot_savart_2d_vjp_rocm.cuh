// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Reverse-mode kernels of the projected 2D line integral for AMD RDNA GPUs.
//
// Target: position q, unit vector n, adjoint g, core t2. Source: position p, strength G, core
// s2. With r = q - p, D = |r|^2 + c2, m = n x axis and e = r . m, a pair adds G e / (2 pi D) to
// the forward result. All gradients follow from sums over one side of the pairs.
//   Target sums:  A = sum G r / D,   B = sum G / D,   C = sum G e r / D^2,   E = sum G e / D^2
//     d position = g (B m - 2 C) / (2 pi),   d vector = g (axis x A) / (2 pi),
//     d axis = g (A x n) / (2 pi),           d core = -g E / (2 pi) (sources of other groups)
//   Source sums:  P = sum g (m / D - 2 e r / D^2),   S = sum g e / D^2,   T = sum g e / D
//     d position = -G P / (2 pi),   d core = -G S / (2 pi),   d strength = T / (2 pi)
// A pair needs 33 floating-point instructions in place of about 100, because the constant
// factors of a target or of a source leave the pair loop.
//
// Data flow. A wave holds 32 targets and 32 sources, one of each in every lane. The sources
// and their sums move from lane to lane. After 32 steps, each target has met each source, and
// the sums of a source are back in its first lane. So the pair loop has no sum over the lanes
// and no access to memory. The four waves of a block share their targets and split the sources
// of the block. The partial sums of the blocks are added by proj2d_vjp_ring_finish_kernel in a
// fixed order, so the results are repeatable.
//
// Reference: L. Nyland, M. Harris and J. Prins, "Fast N-Body Simulation with CUDA", GPU Gems 3,
// chapter 31, Addison-Wesley, 2007 (all-pairs tiles).

#include "tenuon/ops/biot_savart_vjp_rocm.cuh"

#if TENUON_ROCM_DEVICE_COMPILATION

namespace tenuon::ops::detail {

/// Lanes of a wave, waves of a block, and the largest number of sources of a block.
inline constexpr int kRingLanes = 32;
inline constexpr int kRingWaves = 4;
inline constexpr int kRingBlock = kRingLanes * kRingWaves;
inline constexpr int kRingMaxTile = 512;
/// Partial sums of a target: A, B, C, E. Partial sums of a source: P, S, T.
inline constexpr int kRingTargetSums = 8;
inline constexpr int kRingSourceSums = 5;

/// Apply f to each 32-bit word of v.
template <typename T, typename F>
__device__ TENUON_FORCEINLINE T map_words(T v, F f) noexcept {
    if constexpr (sizeof(T) == 4U) {
        return __builtin_bit_cast(T, f(__builtin_bit_cast(int, v)));
    } else {
        const std::uint64_t b = __builtin_bit_cast(std::uint64_t, v);
        const auto lo = static_cast<std::uint32_t>(f(static_cast<int>(static_cast<std::uint32_t>(b))));
        const auto hi = static_cast<std::uint32_t>(f(static_cast<int>(static_cast<std::uint32_t>(b >> 32))));
        return __builtin_bit_cast(T, (static_cast<std::uint64_t>(hi) << 32) | lo);
    }
}

/// Value of the previous lane in a ring of 16 lanes. All lanes must make this call.
template <typename T>
__device__ TENUON_FORCEINLINE T ring_next(T v) noexcept {
#if TENUON_FIXED_POINT_F64
    // Lane pattern "row, rotate right by 1".
    return map_words(v, [](int w) { return __builtin_amdgcn_update_dpp(w, w, 0x121, 0xF, 0xF, true); });
#else
    return v;
#endif
}

/// Value of the same lane in the other row of 16 lanes. All lanes must make this call.
template <typename T>
__device__ TENUON_FORCEINLINE T other_row(T v) noexcept {
#if TENUON_FIXED_POINT_F64
    return map_words(v, [](int w) {
        const auto u = static_cast<unsigned int>(w);
        return static_cast<int>(__builtin_amdgcn_permlanex16(u, u, 0x76543210U, 0xfedcba98U, true, true));
    });
#else
    return v;
#endif
}

/// A source with its gradient sums. The factor -2 of e is part of the sums s and t.
template <typename Real, bool GROUPS>
struct RingSource {
    using V3 = tenuon::core::Vec3<Real>;
    V3 pos;
    Real strength;
    Real rc2;
    std::int64_t group;
    V3 p;
    Real s;
    Real t;

    /// Move the source and its sums with the lane function f.
    template <typename F>
    __device__ TENUON_FORCEINLINE void move(F f) noexcept {
        pos = {f(pos.x), f(pos.y), f(pos.z)};
        strength = f(strength);
        rc2 = f(rc2);
        if constexpr (GROUPS) {
            group = f(group);
        }
        p = {f(p.x), f(p.y), f(p.z)};
        s = f(s);
        t = f(t);
    }
};

/// A target with its sums. m2 is -2 m.
template <typename Real>
struct RingTarget {
    using V3 = tenuon::core::Vec3<Real>;
    V3 pos;
    V3 m;
    V3 m2;
    Real adj;
    Real rc2;
    std::int64_t group;
    V3 a;
    Real b;
    V3 c;
    Real e;
};

/// Reciprocal for every v. The short form needs a third of the instructions.
template <typename Real>
__device__ TENUON_FORCEINLINE Real ring_reciprocal(Real v) noexcept {
    Real inv = vjp_reciprocal(v);
    if constexpr (sizeof(Real) == sizeof(double)) {
        if (vjp_in_range(v) == 0U) [[unlikely]] {
            inv = Real(1) / v;
        }
    }
    return inv;
}

/// Add one pair to the sums of the target and of the source.
template <typename Real, bool GROUPS>
__device__ TENUON_FORCEINLINE void ring_pair(RingTarget<Real>& t, RingSource<Real, GROUPS>& s) noexcept {
    using M = tenuon::core::Math<Real>;
    const auto r = t.pos - s.pos;
    Real c2 = s.rc2;
    bool other = false;
    if constexpr (GROUPS) {
        other = t.group != s.group;
        c2 += other ? t.rc2 : Real(0);
    }
    const Real denom = M::mul_add(r.x, r.x, M::mul_add(r.y, r.y, M::mul_add(r.z, r.z, c2)));
    if (!(denom > Real(0))) {
        return;
    }
    const Real inv = ring_reciprocal(denom);
    const Real e = fused_dot(r, t.m2);
    const Real k = e * inv;
    const Real b = s.strength * inv;
    const Real c = b * k;
    const Real g = t.adj * inv;
    const Real h = g * k;
    t.a = fused_axpy(r, b, t.a);
    t.b += b;
    t.c = fused_axpy(r, c, t.c);
    if constexpr (GROUPS) {
        t.e += other ? c : Real(0);
    }
    s.p = fused_axpy(r, h, fused_axpy(t.m, g, s.p));
    s.s += h;
    s.t = M::mul_add(g, e, s.t);
}

/// Arguments of the ring kernels.
template <typename Real>
struct RingVjpArgs {
    OrientedTargetView<Real> targets;
    Line2DSourceView<Real> sources;
    tenuon::core::Vec3<Real> axis;
    TargetCoreView<Real> core;
    const Real* adj_out;
    /// Sources of a block (a multiple of 128), and targets of a block (a multiple of 32).
    tenuon::core::Index tile;
    tenuon::core::Index slice;
    Real* tgt_part;
    Real* src_part;
    Real* axis_part;
};

/// Block (sx, ty) evaluates all pairs of source tile sx and target slice ty. The sums of the
/// targets go to tgt_part[sx][i], the sums of the sources to src_part[ty][j], and the axis
/// gradient of the block to axis_part.
template <typename Real, bool GROUPS>
__global__ void __launch_bounds__(128) proj2d_vjp_ring_kernel([[maybe_unused]] RingVjpArgs<Real> by_value) {
#if TENUON_FIXED_POINT_F64
    using tenuon::core::Index;
    using V3 = tenuon::core::Vec3<Real>;
    const RingVjpArgs<Real>& args = tenuon::core::kernel_argument_block(by_value);
    __shared__ Real sh_src[kRingSourceSums][kRingMaxTile];
    __shared__ Real sh_tgt[kRingWaves][kRingTargetSums][kRingLanes];
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread & (kRingLanes - 1);
    const int wave = fixed::first_lane(thread / kRingLanes);
    const Index nt = args.targets.size;
    const Index sx = static_cast<Index>(blockIdx.x);
    const Index ty = static_cast<Index>(blockIdx.y);
    const Index j0 = sx * args.tile;
    const int count = static_cast<int>((args.sources.size - j0 < args.tile) ? args.sources.size - j0 : args.tile);
    const Index i0 = ty * args.slice;
    const Index i1 = (i0 + args.slice < nt) ? i0 + args.slice : nt;
    #pragma unroll 1
    for (int q = thread; q < count; q += kRingBlock) {
        TENUON_UNROLL
        for (int c = 0; c < kRingSourceSums; ++c) {
            sh_src[c][q] = Real(0);
        }
    }
    V3 axis_sum = V3::zero();
    #pragma unroll 1
    for (Index g0 = i0; g0 < i1; g0 += kRingLanes) {
        // A lane without a target takes the last target with the adjoint zero.
        const Index i = g0 + lane;
        const bool valid = i < i1;
        const Index row = valid ? i : i1 - 1;
        const auto oriented = args.targets.load(row);
        RingTarget<Real> t;
        t.pos = oriented.pos;
        t.m = tenuon::core::cross(oriented.normal, args.axis);
        t.m2 = t.m * Real(-2);
        t.adj = args.adj_out[row];
        t.adj = valid ? t.adj : Real(0);
        t.rc2 = GROUPS ? args.core.target_rc2[row] : Real(0);
        t.group = GROUPS ? load_group_id(args.core.target_group, args.core.target_group_i64, row) : 0;
        t.a = V3::zero();
        t.b = Real(0);
        t.c = V3::zero();
        t.e = Real(0);
        #pragma unroll 1
        for (int s0 = wave * kRingLanes; s0 < count; s0 += kRingBlock) {
            // A lane without a source takes the last source with the strength zero.
            const bool used = s0 + lane < count;
            const Index j = j0 + (used ? s0 + lane : count - 1);
            const std::size_t j3 = static_cast<std::size_t>(j) * 3U;
            const Line2DSourceView<Real>& view = args.sources;
            RingSource<Real, GROUPS> s;
            s.pos = {view.sources[j3], view.sources[j3 + 1U], view.sources[j3 + 2U]};
            s.strength = view.strength[j];
            s.strength = used ? s.strength : Real(0);
            s.rc2 = (view.rc2_src != nullptr) ? view.rc2_src[j] : view.scalar_rc2;
            s.group = GROUPS ? load_group_id(view.src_group, view.src_group_i64, j) : 0;
            s.p = V3::zero();
            s.s = Real(0);
            s.t = Real(0);
            #pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                #pragma unroll 1
                for (int step = 0; step < kRingLanes / 2; ++step) {
                    ring_pair(t, s);
                    s.move([](auto v) { return ring_next(v); });
                }
                s.move([](auto v) { return other_row(v); });
            }
            if (used) {
                const int q = s0 + lane;
                sh_src[0][q] += s.p.x;
                sh_src[1][q] += s.p.y;
                sh_src[2][q] += s.p.z;
                sh_src[3][q] += s.s;
                sh_src[4][q] += s.t;
            }
        }
        axis_sum += tenuon::core::cross(t.a, oriented.normal) * t.adj;
        // Each thread adds the parts of the four waves for two sums of a target.
        const Real part[kRingTargetSums] = {t.a.x, t.a.y, t.a.z, t.b, t.c.x, t.c.y, t.c.z, t.e};
        __syncthreads();
        TENUON_UNROLL
        for (int c = 0; c < kRingTargetSums; ++c) {
            sh_tgt[wave][c][lane] = part[c];
        }
        __syncthreads();
        if (valid) {
            Real* dst = args.tgt_part + (static_cast<std::size_t>(sx) * static_cast<std::size_t>(nt) +
                                         static_cast<std::size_t>(i)) * kRingTargetSums;
            TENUON_UNROLL
            for (int c = 2 * wave; c < 2 * wave + 2; ++c) {
                dst[c] = ((sh_tgt[0][c][lane] + sh_tgt[1][c][lane]) + sh_tgt[2][c][lane]) + sh_tgt[3][c][lane];
            }
        }
    }
    #pragma unroll 1
    for (int q = thread; q < count; q += kRingBlock) {
        Real* dst = args.src_part + (static_cast<std::size_t>(ty) * static_cast<std::size_t>(args.sources.size) +
                                     static_cast<std::size_t>(j0 + q)) * kRingSourceSums;
        TENUON_UNROLL
        for (int c = 0; c < kRingSourceSums; ++c) {
            dst[c] = sh_src[c][q];
        }
    }
    // Axis gradient of the block: sums over the lanes, then over the waves.
    const Real sums[3] = {static_cast<Real>(fixed::wave_sum(static_cast<double>(axis_sum.x))),
                          static_cast<Real>(fixed::wave_sum(static_cast<double>(axis_sum.y))),
                          static_cast<Real>(fixed::wave_sum(static_cast<double>(axis_sum.z)))};
    __syncthreads();
    if (lane < 3) {
        sh_tgt[wave][0][lane] = sums[lane];
    }
    __syncthreads();
    if (thread < 3) {
        const std::size_t block = static_cast<std::size_t>(ty) * gridDim.x + static_cast<std::size_t>(sx);
        args.axis_part[block * 3U + static_cast<std::size_t>(thread)] =
            ((sh_tgt[0][0][thread] + sh_tgt[1][0][thread]) + sh_tgt[2][0][thread]) + sh_tgt[3][0][thread];
    }
#endif
}

/// Arguments of proj2d_vjp_ring_finish_kernel.
template <typename Real>
struct RingFinishArgs {
    RingVjpArgs<Real> main;
    Proj2DVjpOut<Real> out;
    tenuon::core::Index n_tiles;
    tenuon::core::Index n_slices;
};

/// Final gradients. The first blocks have one thread for each partial sum of the targets, the
/// next blocks one thread for each partial sum of the sources, and the last block adds the
/// axis gradients of all blocks.
template <typename Real>
__global__ void __launch_bounds__(128) proj2d_vjp_ring_finish_kernel([[maybe_unused]] RingFinishArgs<Real> by_value) {
#if TENUON_FIXED_POINT_F64
    using tenuon::core::Index;
    using V3 = tenuon::core::Vec3<Real>;
    const RingFinishArgs<Real>& args = tenuon::core::kernel_argument_block(by_value);
    __shared__ Real sh[kRingBlock];
    const Real inv_4pi = tenuon::core::Math<Real>::inv_4pi();
    const Real inv_2pi = Real(2) * inv_4pi;
    const Index nt = args.main.targets.size;
    const Index ns = args.main.sources.size;
    const int thread = static_cast<int>(threadIdx.x);
    constexpr int kRows = kRingBlock / kRingTargetSums;
    const Index target_blocks = (nt + kRows - 1) / kRows;
    const Index block = static_cast<Index>(blockIdx.x);
    if (block + 1 == static_cast<Index>(gridDim.x)) {
        // Threads 32 c to 32 c + 31 add component c.
        const int c = thread / 32;
        const int lane = thread % 32;
        Real sum = Real(0);
        if (c < 3) {
            const Index n = args.n_tiles * args.n_slices;
            #pragma unroll 1
            for (Index b = lane; b < n; b += 32) {
                sum += args.main.axis_part[static_cast<std::size_t>(b) * 3U + static_cast<std::size_t>(c)];
            }
        }
        const Real total = static_cast<Real>(fixed::wave_sum(static_cast<double>(sum)));
        if (c < 3 && lane == 0) {
            args.out.g_axis[c] = total * inv_2pi;
        }
        return;
    }
    // Eight neighbor threads work on one row. Source rows leave three of them without work.
    const bool target = block < target_blocks;
    const int c = thread & 7;
    const Index row = (target ? block : block - target_blocks) * kRows + (thread >> 3);
    const Index rows = target ? nt : ns;
    const int columns = target ? kRingTargetSums : kRingSourceSums;
    Real sum = Real(0);
    if (row < rows && c < columns) {
        sum = strided_sum((target ? args.main.tgt_part : args.main.src_part) +
                              static_cast<std::size_t>(row) * static_cast<std::size_t>(columns) + c,
                          static_cast<std::size_t>(rows) * static_cast<std::size_t>(columns),
                          target ? args.n_tiles : args.n_slices);
    }
    sh[thread] = sum;
    __syncthreads();
    if (row >= rows || c != 0) {
        return;
    }
    const Real* v = sh + thread;
    const std::size_t r3 = static_cast<std::size_t>(row) * 3U;
    if (target) {
        const auto oriented = args.main.targets.load(row);
        const V3 axis = args.main.axis;
        const Real g = args.main.adj_out[row] * inv_2pi;
        const V3 pos = (tenuon::core::cross(oriented.normal, axis) * v[3] + V3{v[4], v[5], v[6]}) * g;
        const V3 normal = tenuon::core::cross(axis, V3{v[0], v[1], v[2]}) * g;
        args.out.g_targets[r3] = pos.x;
        args.out.g_targets[r3 + 1U] = pos.y;
        args.out.g_targets[r3 + 2U] = pos.z;
        args.out.g_normals[r3] = normal.x;
        args.out.g_normals[r3 + 1U] = normal.y;
        args.out.g_normals[r3 + 2U] = normal.z;
        args.out.g_target_rc2[row] = v[7] * g * Real(0.5);
    } else {
        const Real g = args.main.sources.strength[row] * inv_2pi;
        args.out.g_sources[r3] = -v[0] * g;
        args.out.g_sources[r3 + 1U] = -v[1] * g;
        args.out.g_sources[r3 + 2U] = -v[2] * g;
        args.out.g_src_rc2[row] = v[3] * g * Real(0.5);
        args.out.g_weight[row] = -v[4] * inv_4pi;
    }
#endif
}

/// Launch of the projected 2D gradient on an RDNA GPU.
template <typename Real>
void launch_proj2d_vjp_ring(
    const OrientedTargetView<Real>& targets,
    const Line2DSourceView<Real>& sources,
    const tenuon::core::Vec3<Real>& axis,
    const TargetCoreView<Real>& core,
    const Real* adj_out,
    const Proj2DVjpOut<Real>& out,
    const tenuon::core::Stream& stream) {
    using tenuon::core::Index;
    const auto cs = stream.native_handle();
    const Index nt = targets.size;
    const Index ns = sources.size;
    // The unit of the times is one ring of 32 targets and 32 sources. Each group of 32 targets
    // costs two barriers and one write of the target sums.
    constexpr bool kDouble = sizeof(Real) == sizeof(double);
    const std::int64_t groups = (static_cast<std::int64_t>(nt) + kRingLanes - 1) / kRingLanes;
    const std::int64_t units = tenuon::core::current_device_sm_count();
    std::int64_t tile = 0;
    RowSlices slices{groups, 1};
    double best = 0.0;
    for (std::int64_t t = kRingBlock; t <= kRingMaxTile; t *= 2) {
        const std::int64_t n_tiles = (static_cast<std::int64_t>(ns) + t - 1) / t;
        const double rings = static_cast<double>(t / kRingBlock) + (kDouble ? 0.1 : 1.0);
        const RowSlices s = balanced_slices(groups, n_tiles, units, (kDouble ? 0.3 : 3.0) / rings, 0.0);
        const std::int64_t rounds = (n_tiles * s.count + units - 1) / units;
        const double time = static_cast<double>(rounds) * (static_cast<double>(s.size) * rings + (kDouble ? 0.3 : 3.0));
        if (tile == 0 || time <= best) {
            tile = t;
            slices = s;
            best = time;
        }
    }
    const std::int64_t n_tiles = (static_cast<std::int64_t>(ns) + tile - 1) / tile;
    tenuon::core::ScratchArena arena(stream.backend());
    auto tgt_part = arena.allocate<Real>(static_cast<std::size_t>(n_tiles) * static_cast<std::size_t>(nt) * kRingTargetSums, stream);
    auto src_part = arena.allocate<Real>(static_cast<std::size_t>(slices.count) * static_cast<std::size_t>(ns) * kRingSourceSums, stream);
    auto axis_part = arena.allocate<Real>(static_cast<std::size_t>(n_tiles * slices.count) * 3U, stream);
    const RingVjpArgs<Real> args{targets, sources, axis, core, adj_out, static_cast<Index>(tile),
                                 static_cast<Index>(slices.size * kRingLanes),
                                 tgt_part.data(), src_part.data(), axis_part.data()};
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(slices.count));
    const bool use_groups = core.use_cross_group && (core.target_group != nullptr || core.target_group_i64 != nullptr) &&
                            core.target_rc2 != nullptr &&
                            (sources.src_group != nullptr || sources.src_group_i64 != nullptr);
    if (use_groups) {
        proj2d_vjp_ring_kernel<Real, true><<<grid, kRingBlock, 0, cs>>>(args);
    } else {
        proj2d_vjp_ring_kernel<Real, false><<<grid, kRingBlock, 0, cs>>>(args);
    }
    TENUON_GPU_CHECK(cudaGetLastError());
    constexpr int kRows = kRingBlock / kRingTargetSums;
    const int blocks = static_cast<int>((nt + kRows - 1) / kRows + (ns + kRows - 1) / kRows + 1);
    proj2d_vjp_ring_finish_kernel<Real><<<blocks, kRingBlock, 0, cs>>>(
        RingFinishArgs<Real>{args, out, static_cast<Index>(n_tiles), static_cast<Index>(slices.count)});
    TENUON_GPU_CHECK(cudaGetLastError());
}

}  // namespace tenuon::ops::detail

#endif  // TENUON_ROCM_DEVICE_COMPILATION
