// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// ROCm kernel of the line-singularity evaluation.
//
// There are two versions:
//   - Small numbers of pairs: a block serves a group of targets, and several threads share the
//     sources of one target. The sources go through shared memory in tiles.
//   - Large numbers of pairs: the threads of a wave have different targets and the same source,
//     see laplace_partial_sums.hpp.
// The kernels add the partial sums of a target in a fixed order, so the result is repeatable.
//
// laplace_singularity.cuh includes this file after its common functions.

#include <cstdint>
#include <limits>
#include <type_traits>

#include "tenuon/core/scratch_arena.hpp"
#include "tenuon/ops/laplace_gpu_math.hpp"
#include "tenuon/ops/laplace_partial_sums.hpp"

namespace tenuon::ops::detail {

/// Source in shared memory. The alignment permits loads of 16 bytes.
template <typename Real>
struct alignas(16) SingularitySource {
    Real x, y, z, monopole;
    Real dx, dy, dz, pad;
};

/// Load source j.
template <typename Real>
[[nodiscard]] __device__ __forceinline__ SingularitySource<Real> load_singularity(
    const Real* TENUON_RESTRICT sources,
    const Real* TENUON_RESTRICT monopole,
    const Real* TENUON_RESTRICT dipole,
    tenuon::core::Index j) noexcept {
    const std::int64_t k = 3 * static_cast<std::int64_t>(j);
    return {sources[k], sources[k + 1], sources[k + 2], monopole[j],
            dipole[k], dipole[k + 1], dipole[k + 2], Real(0)};
}

/// 3 / x and x^(-3/2). The return value is false for x outside of 2^-100 .. 2^100. Then the
/// results have no meaning.
[[nodiscard]] __device__ __forceinline__ bool singularity_powers(double x, double& three_inv, double& inv32) noexcept {
    inverse_powers_f64(x, three_inv, inv32);
    return ((high_bits_f64(x) >> 20) - (1023U - 100U)) < 200U;
}

/// The hardware estimate of 1 / sqrt(x) has an error of one unit in the last place, so the
/// results have relative errors below 4 units of 2^-23. A zero or a very small x gives an
/// infinite result, which also makes the sum of the field infinite or NaN.
[[nodiscard]] __device__ __forceinline__ bool singularity_powers(float x, float& three_inv, float& inv32) noexcept {
    const float y = rsqrt_seed_f32(x);
    const float y2 = y * y;
    three_inv = 3.0F * y2;
    inv32 = y2 * y;
    return true;
}

/// Add the field of one source at the target (tx, ty, tz) to u. When the distance is zero or
/// extreme, the return value is false or the sum is not finite.
template <typename Real>
[[nodiscard]] __device__ __forceinline__ bool add_singularity(
    const SingularitySource<Real>& s, Real tx, Real ty, Real tz, Real (&u)[3]) noexcept {
    using M = tenuon::core::Math<Real>;
    const Real rx = tx - s.x;
    const Real ry = ty - s.y;
    const Real rz = tz - s.z;
    const Real r2 = M::fma(rz, rz, M::fma(ry, ry, rx * rx));
    Real three_inv_r2;
    Real inv_r3;
    const bool ok = singularity_powers(r2, three_inv_r2, inv_r3);
    const Real dot_rd = M::fma(rz, s.dz, M::fma(ry, s.dy, rx * s.dx));
    const Real radial = M::fma(-three_inv_r2, dot_rd, s.monopole);
    u[0] = M::fma(M::fma(radial, rx, s.dx), inv_r3, u[0]);
    u[1] = M::fma(M::fma(radial, ry, s.dy), inv_r3, u[1]);
    u[2] = M::fma(M::fma(radial, rz, s.dz), inv_r3, u[2]);
    return ok;
}

/// The same for all distances. A zero distance gives NaN in all components.
template <typename Real>
__device__ __forceinline__ void add_singularity_checked(
    const SingularitySource<Real>& s, Real tx, Real ty, Real tz, Real (&u)[3]) noexcept {
    const Real rx = tx - s.x;
    const Real ry = ty - s.y;
    const Real rz = tz - s.z;
    const Real r2 = rx * rx + ry * ry + rz * rz;
    if (r2 == Real(0)) {
        u[0] = u[1] = u[2] = std::numeric_limits<Real>::quiet_NaN();
        return;
    }
    const Real inv_r2 = Real(1) / r2;
    const Real inv_r3 = inv_r2 * (Real(1) / tenuon::core::Math<Real>::sqrt(r2));
    const Real dot_rd = rx * s.dx + ry * s.dy + rz * s.dz;
    const Real radial = s.monopole - Real(3) * dot_rd * inv_r2;
    u[0] += (radial * rx + s.dx) * inv_r3;
    u[1] += (radial * ry + s.dy) * inv_r3;
    u[2] += (radial * rz + s.dz) * inv_r3;
}

/// Evaluation kernel. A block has `group` targets (a power of two, at least 2), and
/// BLOCK_SIZE / group threads share the sources of each target.
template <typename Real, int BLOCK_SIZE>
__global__ void __launch_bounds__(BLOCK_SIZE) laplace_line_singularity_kernel(
    const Real* TENUON_RESTRICT targets,
    tenuon::core::Index n_t,
    const Real* TENUON_RESTRICT sources,
    const Real* TENUON_RESTRICT monopole,
    const Real* TENUON_RESTRICT dipole,
    tenuon::core::Index n_s,
    int group,
    Real* TENUON_RESTRICT out) {
    __shared__ SingularitySource<Real> sh_source[BLOCK_SIZE];
    __shared__ Real sh_sum[BLOCK_SIZE][3];
    const int thread = static_cast<int>(threadIdx.x);
    const int slot = thread & (group - 1);
    // A thread evaluates every source number part + n parts of a tile. So the threads of a wave
    // read neighboring entries of the shared memory, which are in different banks.
    const int parts = BLOCK_SIZE / group;
    const int part = thread / group;
    const std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * group;
    const bool active = base + slot < n_t;
    Real t[3] = {Real(0), Real(0), Real(0)};
    if (active) {
        const Real* p = targets + 3 * (base + slot);
        t[0] = p[0];
        t[1] = p[1];
        t[2] = p[2];
    }
    Real u[3] = {Real(0), Real(0), Real(0)};
    bool ok = true;
    for (tenuon::core::Index start = 0; start < n_s; start += BLOCK_SIZE) {
        const tenuon::core::Index left = n_s - start;
        if (thread < left) {
            sh_source[thread] = load_singularity(sources, monopole, dipole, start + thread);
        }
        __syncthreads();
        if (active && left >= BLOCK_SIZE) {
            // A full tile: all threads execute the same number of passes with two sources.
            for (int k = 0; k < group; k += 2) {
                const bool good_1 = add_singularity(sh_source[part + k * parts], t[0], t[1], t[2], u);
                const bool good_2 = add_singularity(sh_source[part + (k + 1) * parts], t[0], t[1], t[2], u);
                ok = ok & good_1 & good_2;
            }
        } else if (active) {
            for (int k = part; k < left; k += parts) {
                const bool good = add_singularity(sh_source[k], t[0], t[1], t[2], u);
                ok = ok & good;
            }
        }
        __syncthreads();
    }
    if (!ok || !::isfinite(u[0] + u[1] + u[2])) {
        u[0] = u[1] = u[2] = Real(0);
        for (tenuon::core::Index j = part; j < n_s; j += parts) {
            add_singularity_checked(load_singularity(sources, monopole, dipole, j), t[0], t[1], t[2], u);
        }
    }
    sh_sum[thread][0] = u[0];
    sh_sum[thread][1] = u[1];
    sh_sum[thread][2] = u[2];
    __syncthreads();
    // Entry e is component e % 3 of target e / 3.
    for (int e = thread; e < 3 * group; e += BLOCK_SIZE) {
        const int q = e / 3;
        if (base + q < n_t) {
            Real total = Real(0);
            for (int k = q; k < BLOCK_SIZE; k += group) {
                total += sh_sum[k][e - 3 * q];
            }
            out[3 * base + e] = total * laplace_singularity_inv_4pi<Real>();
        }
    }
}

/// Evaluation kernel for large numbers of pairs. Block (x, y) evaluates part y of the sources for
/// the target group x. All its threads have the same source at the same time.
template <typename Real>
__global__ void __launch_bounds__(kPartBlock) laplace_line_singularity_part_kernel(
    const Real* TENUON_RESTRICT targets,
    const Real* TENUON_RESTRICT sources,
    const Real* TENUON_RESTRICT monopole,
    const Real* TENUON_RESTRICT dipole,
    tenuon::core::Index n_s,
    std::int64_t part_size,
    PartialSums<Real, 3> partial,
    Real* TENUON_RESTRICT out) {
    constexpr int kUnroll = std::is_same_v<Real, double> ? 2 : 4;
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x) * kPartBlock + threadIdx.x;
    if (t >= partial.n_t) {
        return;
    }
    const Real tx = targets[3 * t];
    const Real ty = targets[3 * t + 1];
    const Real tz = targets[3 * t + 2];
    const std::int64_t begin = static_cast<std::int64_t>(blockIdx.y) * part_size;
    const std::int64_t end = (begin + part_size < n_s) ? begin + part_size : n_s;
    Real u[3] = {Real(0), Real(0), Real(0)};
    bool ok = true;
    std::int64_t j = begin;
    for (; j + kUnroll <= end; j += kUnroll) {
        SingularitySource<Real> s[kUnroll];
        TENUON_UNROLL
        for (int k = 0; k < kUnroll; ++k) {
            s[k] = load_singularity(sources, monopole, dipole, static_cast<tenuon::core::Index>(j + k));
        }
        TENUON_UNROLL
        for (int k = 0; k < kUnroll; ++k) {
            const bool good = add_singularity(s[k], tx, ty, tz, u);
            ok = ok & good;
        }
    }
    for (; j < end; ++j) {
        const bool good = add_singularity(
            load_singularity(sources, monopole, dipole, static_cast<tenuon::core::Index>(j)), tx, ty, tz, u);
        ok = ok & good;
    }
    if (!ok || !::isfinite(u[0] + u[1] + u[2])) {
        u[0] = u[1] = u[2] = Real(0);
        for (j = begin; j < end; ++j) {
            add_singularity_checked(
                load_singularity(sources, monopole, dipole, static_cast<tenuon::core::Index>(j)), tx, ty, tz, u);
        }
    }
    if (partial.combine(blockIdx.y, t, u)) {
        out[3 * t] = u[0] * laplace_singularity_inv_4pi<Real>();
        out[3 * t + 1] = u[1] * laplace_singularity_inv_4pi<Real>();
        out[3 * t + 2] = u[2] * laplace_singularity_inv_4pi<Real>();
    }
}

/// Launch the evaluation. The number of blocks is several times the number of compute
/// units when there are enough targets, so that all units finish at about the same time.
template <typename Real>
void launch_line_singularity(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* sources,
    const Real* monopole,
    const Real* dipole,
    tenuon::core::Index n_s,
    Real* out,
    const tenuon::core::Stream& stream) {
    constexpr std::int64_t kMinPairs = std::int64_t{2000} * 2000;
    if (static_cast<std::int64_t>(n_t) * n_s >= kMinPairs) {
        const std::int64_t part_size = source_part_size(n_t, n_s);
        PartialSums<Real, 3> partial{nullptr, n_t, static_cast<int>((n_s + part_size - 1) / part_size)};
        const tenuon::core::ScratchArena arena(stream.backend());
        auto memory = arena.allocate<Real>(partial.bytes() / sizeof(Real) + 1U, stream);
        partial.values = memory.data();
        laplace_clear_counters_kernel<int><<<part_blocks(n_t), kPartBlock, 0, stream.native_handle()>>>(
            partial.finished(), n_t);
        TENUON_GPU_CHECK(cudaGetLastError());
        const dim3 grid(part_blocks(n_t), static_cast<unsigned int>(partial.parts));
        laplace_line_singularity_part_kernel<Real><<<grid, kPartBlock, 0, stream.native_handle()>>>(
            targets, sources, monopole, dipole, n_s, part_size, partial, out);
        TENUON_GPU_CHECK(cudaGetLastError());
        return;
    }
    constexpr int kBlock = 128;
    constexpr int kMaxGroup = std::is_same_v<Real, double> ? 8 : kBlock;
    const std::int64_t blocks = static_cast<std::int64_t>(tenuon::core::current_device_sm_count()) * 8;
    int group = 4;
    while (group < kMaxGroup && n_t >= 2 * group * blocks) {
        group *= 2;
    }
    laplace_line_singularity_kernel<Real, kBlock>
        <<<static_cast<unsigned int>((n_t + group - 1) / group), kBlock, 0, stream.native_handle()>>>(
            targets, n_t, sources, monopole, dipole, n_s, group, out);
    TENUON_GPU_CHECK(cudaGetLastError());
}

}  // namespace tenuon::ops::detail
