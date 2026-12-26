// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Float64 sum kernels in block fixed-point arithmetic (fixed_point.hpp) for GPUs with a slow
// float64 unit.
//
// One wave of 32 lanes evaluates a few targets. Each lane loads every 32nd source, so the
// kernels need no shared memory and no barrier for the source data. The coordinates of the
// sources and of the targets become 64-bit integers with one common unit, and a displacement
// is an integer subtraction. The unit follows the largest coordinate that the wave has read.
// Two routes keep the accuracy and the results of the float64 code:
//   - A target and a source with a distance below 2^-8 of the largest coordinate use the
//     float64 difference of the coordinates. That difference is exact for near points.
//   - A group of sources with an infinite operand, a NaN operand or a negative squared core
//     radius uses the float64 form of the operator. The same is true when every coordinate
//     is below 2^-959.
//
// The lane sums are combined in a fixed order, so the results are repeatable.

#include "tenuon/ops/biot_savart_fixed.hpp"

#if TENUON_ROCM_DEVICE_COMPILATION

namespace tenuon::ops::fixed {

/// Number of lanes that share one group of sources.
inline constexpr int kLanes = 32;
/// Shift limit for a displacement in the common unit (see the first route above).
inline constexpr U32 kNearShiftLimit = 8;

/// Value of the first lane. The compiler then keeps the value in a scalar register.
__device__ TENUON_FORCEINLINE I32 first_lane(I32 v) noexcept {
#if TENUON_FIXED_POINT_F64
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

/// Copy of a value in vector registers. The data of many targets does not fit in the scalar
/// registers, where the compiler puts every value that is equal in all lanes.
template <typename T>
__device__ TENUON_FORCEINLINE T lane_copy(T v) noexcept {
#if TENUON_FIXED_POINT_F64
    __asm__("" : "+v"(v));
#endif
    return v;
}

__device__ TENUON_FORCEINLINE Triple lane_copy(const Triple& a) noexcept {
    return {lane_copy(a.x), lane_copy(a.y), lane_copy(a.z)};
}

__device__ TENUON_FORCEINLINE SplitVector lane_copy(const SplitVector& a) noexcept {
    return {lane_copy(a.xh), lane_copy(a.yh), lane_copy(a.zh), lane_copy(a.xf), lane_copy(a.yf),
            lane_copy(a.zf), lane_copy(a.xl), lane_copy(a.yl), lane_copy(a.zl)};
}

/// Scalar value that the compiler does not compute before the branch of the caller. An address
/// that only a rare branch uses then takes no scalar register in the hot loop.
template <typename T>
__device__ TENUON_FORCEINLINE T late_value(T v) noexcept {
#if TENUON_FIXED_POINT_F64
    __asm__ volatile("" : "+s"(v));
#endif
    return v;
}

/// Largest value of the 32 lanes. All lanes must make this call.
__device__ TENUON_FORCEINLINE I32 wave_max(I32 v) noexcept {
#if TENUON_FIXED_POINT_F64
    // Lane patterns of the DPP control: swap pairs, swap pairs of pairs, mirror 8 lanes,
    // mirror 16 lanes.
    v = max_i(v, __builtin_amdgcn_update_dpp(v, v, 0xB1, 0xF, 0xF, true));
    v = max_i(v, __builtin_amdgcn_update_dpp(v, v, 0x4E, 0xF, 0xF, true));
    v = max_i(v, __builtin_amdgcn_update_dpp(v, v, 0x141, 0xF, 0xF, true));
    v = max_i(v, __builtin_amdgcn_update_dpp(v, v, 0x140, 0xF, 0xF, true));
    return max_i(__builtin_amdgcn_readlane(v, 0), __builtin_amdgcn_readlane(v, 16));
#else
    return v;
#endif
}

/// Sum of the 32 lanes in a fixed order. All lanes must make this call.
__device__ TENUON_FORCEINLINE double wave_sum(double v) noexcept {
#if TENUON_FIXED_POINT_F64
    auto step = [](double a, auto control) {
        constexpr unsigned int c = decltype(control)::value;
        const I32 lo = static_cast<I32>(low(double_bits(a)));
        const I32 hi = static_cast<I32>(high(double_bits(a)));
        const U32 l = static_cast<U32>(__builtin_amdgcn_update_dpp(lo, lo, c, 0xF, 0xF, true));
        const U32 h = static_cast<U32>(__builtin_amdgcn_update_dpp(hi, hi, c, 0xF, 0xF, true));
        return a + double_from_bits((static_cast<U64>(h) << 32) | l);
    };
    v = step(v, std::integral_constant<unsigned int, 0xB1>{});
    v = step(v, std::integral_constant<unsigned int, 0x4E>{});
    v = step(v, std::integral_constant<unsigned int, 0x141>{});
    v = step(v, std::integral_constant<unsigned int, 0x140>{});
    auto lane = [&](int i) {
        const U32 l = static_cast<U32>(__builtin_amdgcn_readlane(static_cast<I32>(low(double_bits(v))), i));
        const U32 h = static_cast<U32>(__builtin_amdgcn_readlane(static_cast<I32>(high(double_bits(v))), i));
        return double_from_bits((static_cast<U64>(h) << 32) | l);
    };
    return lane(0) + lane(16);
#else
    return v;
#endif
}

/// x / 2^(top - 1082) truncated to an integer. A number with an exponent field much smaller
/// than top becomes zero. For numbers with exponent fields up to top, the difference of two
/// results is below 2^61, and a coordinate above 2^-7 of the largest one is exact.
__device__ TENUON_FORCEINLINE I64 to_units(double x, I32 ex, I32 top) noexcept {
    const U64 b = double_bits(x);
    const U32 h = (high(b) & 0xfffffU) | 0x100000U;
    const U64 m = (static_cast<U64>(funnel(h, low(b), 24)) << 32) | (low(b) << 8);
    const I64 v = static_cast<I64>(m >> (min_i(top + 1 - ex, 63) & 63));
    const I64 s = static_cast<I64>(static_cast<I32>(high(b)) >> 31);
    return (v ^ s) - s;
}

__device__ TENUON_FORCEINLINE Triple to_units(const Vec3d& x, I32 top) noexcept {
    return {to_units(x.x, exponent_field(x.x), top), to_units(x.y, exponent_field(x.y), top),
            to_units(x.z, exponent_field(x.z), top)};
}

/// Signed factor v 2^e of a sum term, with |v| in [2^54, 2^55) or v = 0.
struct Weight {
    I64 v;
    I32 e;
};

__device__ TENUON_FORCEINLINE Weight make_weight(double w, bool valid) noexcept {
    const U64 b = double_bits(w);
    const I32 ex = static_cast<I32>((high(b) >> 20) & 0x7ffU);
    const U64 m = ((b & 0xfffffffffffffULL) | 0x10000000000000ULL) << 2;
    const I64 s = static_cast<I64>(static_cast<I32>(high(b)) >> 31);
    return {(valid && ex != 0) ? (static_cast<I64>(m) ^ s) - s : I64{0}, ex - 1077};
}

/// Exponent field of a float64 number, or 2047 and more for an infinite, NaN or negative number.
__device__ TENUON_FORCEINLINE I32 positive_field(double x) noexcept {
    return static_cast<I32>(high(double_bits(x)) >> 20);
}

/// Uniform data and running sum of one target of biot_savart_2d_proj_fixed_kernel.
struct ProjTarget {
    SplitVector m;
    I32 em;
    Scalar core;
    std::int64_t group;
    ScalarSum sum;
    double total;
};

/// Sources of the 32 lanes of a wave.
struct LineSources {
    Vec3d p;
    double strength;
    double rc2;
    std::int64_t group;
    bool valid;
    /// Largest exponent field of the coordinates in the wave, or 2047 when a value of the wave
    /// is infinite or NaN, or when a squared core radius is negative.
    I32 top;
};

template <bool CROSS>
__device__ TENUON_FORCEINLINE LineSources load_line_sources(
    const Line2DSourceView<double>& sources, tenuon::core::Index i) noexcept {
    LineSources s;
    s.valid = i < sources.size;
    const tenuon::core::Index j = s.valid ? i : sources.size - 1;
    const std::size_t off = static_cast<std::size_t>(j) * 3U;
    s.p = {sources.sources[off], sources.sources[off + 1U], sources.sources[off + 2U]};
    s.strength = sources.strength[j];
    s.rc2 = detail::load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
    s.group = CROSS ? detail::load_group_id(sources.src_group, sources.src_group_i64, j) : 0;
    const I32 finite = max_i(exponent_field(s.strength), positive_field(s.rc2)) >= 2047 ? 2047 : 0;
    const I32 field = max_i(max_i(exponent_field(s.p.x), exponent_field(s.p.y)), exponent_field(s.p.z));
    s.top = wave_max(max_i(field, finite));
    return s;
}

/// 2D projected sums (biot_savart_2d_proj). The term of a pair with the displacement r is
///   (axis x r) . n g / (|r|^2 + rc2) = (r . m) g / (|r|^2 + rc2),   m = n x axis.
/// A wave evaluates TARGETS targets. With SPLIT, the four waves of a block evaluate the same
/// targets, and each wave takes every fourth group of sources.
template <int TARGETS, bool SPLIT, bool CROSS>
__global__ void __launch_bounds__(4 * kLanes) biot_savart_2d_proj_fixed_kernel(
    [[maybe_unused]] OrientedTargetView<double> targets,
    [[maybe_unused]] Line2DSourceView<double> sources,
    [[maybe_unused]] tenuon::core::Vec3<double> axis,
    [[maybe_unused]] TargetCoreView<double> target_core,
    [[maybe_unused]] double* TENUON_RESTRICT out) {
#if TENUON_FIXED_POINT_F64
    using tenuon::core::Index;
    __shared__ double sh_sum[SPLIT ? 4 : 1][SPLIT ? TARGETS : 1];
    const int lane = static_cast<int>(threadIdx.x) % kLanes;
    const int wave = first_lane(static_cast<I32>(threadIdx.x) / kLanes);
    const Index base = static_cast<Index>(blockIdx.x) * (SPLIT ? 1 : 4) * TARGETS + (SPLIT ? 0 : wave * TARGETS);
    const Index nt = targets.size;
    const Index ns = sources.size;
    const double inv_2pi = 2.0 * tenuon::core::Math<double>::inv_4pi();
    if (base >= nt) {
        return;
    }
    const auto row = [&](int t) {
        const Index i = late_value(base) + t;
        return i < nt ? i : nt - 1;
    };

    ProjTarget tg[TARGETS];
    I32 top = 0;
    TENUON_UNROLL
    for (int t = 0; t < TARGETS; ++t) {
        const auto tgt = targets.load(row(t));
        const Vector a = make_vector(axis.x, axis.y, axis.z);
        const Vector n = make_vector(tgt.normal.x, tgt.normal.y, tgt.normal.z);
        const Cross c = make_cross(n, a.d, a.e, [&] { return cross_f64(tgt.normal, axis); });
        tg[t].m = lane_copy(split_scaled(c.e == kZeroExponent ? Digits{} : c.d));
        tg[t].em = lane_copy(c.e);
        const double rc2 = CROSS ? target_core.target_rc2[row(t)] : 0.0;
        if constexpr (CROSS) {
            const Scalar core = make_scalar(rc2);
            tg[t].core = {lane_copy(core.m), lane_copy(core.e)};
            tg[t].group =
                lane_copy(detail::load_group_id(target_core.target_group, target_core.target_group_i64, row(t)));
        }
        tg[t].sum = ScalarSum::zero();
        tg[t].total = 0.0;
        const I32 finite = max_i(max_i(a.e, n.e) + 1083, CROSS ? positive_field(rc2) : 0) >= 2047 ? 2047 : 0;
        top = max_i(top, max_i(finite, max_i(exponent_field(tgt.pos.x),
                                             max_i(exponent_field(tgt.pos.y), exponent_field(tgt.pos.z)))));
    }
    top = first_lane(top);

    constexpr int kStep = (SPLIT ? 4 : 1) * kLanes;
    constexpr int kSumTerms = 112;
    Index j0 = SPLIT ? wave * kLanes : 0;
    #pragma unroll 1
    while (j0 < ns) {
        LineSources src = load_line_sources<CROSS>(sources, j0 + lane);
        const I32 top_new = max_i(top, src.top);
        if (__builtin_expect(static_cast<U32>(top_new - 64) >= 2047U - 64U, 0)) {
            // Float64 form for the whole group of sources.
            for (int t = 0; t < TARGETS; ++t) {
                const auto tgt = targets.load(row(t));
                const Vec3d r = tgt.pos - src.p;
                double denom = tenuon::core::dot(r, r) + src.rc2;
                if constexpr (CROSS) {
                    if (tg[t].group != src.group) {
                        denom = tenuon::core::dot(r, r) + (src.rc2 + target_core.target_rc2[row(t)]);
                    }
                }
                if (src.valid && denom > 0.0) {
                    const double fac = inv_2pi * src.strength / denom;
                    tg[t].total += tenuon::core::dot(tenuon::core::cross(axis, r), tgt.normal) * fac;
                }
            }
            j0 += kStep;
            continue;
        }

        // Integer form with the unit 2^(top - 1082) of the coordinates. The inner loop ends at a
        // source group with a larger coordinate or a value that is not finite, and when the
        // sums are full.
        top = top_new;
        const I32 unit = top - 1082;
        Triple q[TARGETS];
        TENUON_UNROLL
        for (int t = 0; t < TARGETS; ++t) {
            q[t] = lane_copy(to_units(targets.load(row(t)).pos, top));
        }
        int count = 0;
        #pragma unroll 1
        do {
            const Triple s = to_units(src.p, top);
            const Weight w = make_weight(src.strength, src.valid);
            const Scalar c = make_scalar(src.rc2);
            const I32 ec = c.e - 64 - 2 * unit;
            TENUON_UNROLL
            for (int t = 0; t < TARGETS; ++t) {
                Triple d = {q[t].x - s.x, q[t].y - s.y, q[t].z - s.z};
                I32 up = static_cast<I32>(normal_shift(d));
                if (__builtin_expect(static_cast<U32>(up) > kNearShiftLimit, 0)) {
                    const Vec3d r = targets.load(row(t)).pos - src.p;
                    const I32 ex = exponent_field(r.x);
                    const I32 ey = exponent_field(r.y);
                    const I32 ez = exponent_field(r.z);
                    const I32 er = max_i(max_i(ex, ey), ez);
                    // The exponent of a zero displacement is large, so its term is zero.
                    d = er == 0 ? Triple{0, 0, 0}
                                : Triple{to_fixed(r.x, ex, er), to_fixed(r.y, ey, er), to_fixed(r.z, ez, er)};
                    up = er == 0 ? -(1 << 12) : unit - (er - 1083);
                } else {
                    d = shift_left(d, up);
                }
                // The displacement is d 2^(unit - up).
                const SplitVector r = split(d);
                const I32 a = ec + 2 * up;
                I32 low_bits = max_i(a, 0);
                U64 v = shift_right(static_cast<U64>(norm_sq(r)), low_bits) + shift_right(c.m, max_i(-a, 0));
                if constexpr (CROSS) {
                    const I32 at = tg[t].core.e - 64 - 2 * unit + 2 * up - low_bits;
                    const I32 more = tg[t].group != src.group ? max_i(at, 0) : 0;
                    const U64 m = tg[t].group != src.group ? tg[t].core.m : U64{0};
                    v = shift_right(v, more) + shift_right(m, max_i(-at, 0));
                    low_bits += more;
                }
                // A value of zero has the numerator zero. The smallest divisor is then 2^56.
                v = (static_cast<U64>(max_u(high(v), 0x1000000U)) << 32) | low(v);
                const RatioDigits k = negative_ratio(dot(r, tg[t].m), v);
                tg[t].sum.add(w.v, w.e - unit + up - low_bits, k);
            }
            ++count;
            if ((count & 15) == 0) {
                TENUON_UNROLL
                for (int t = 0; t < TARGETS; ++t) {
                    tg[t].sum.carry();
                }
            }
            j0 += kStep;
            src = load_line_sources<CROSS>(sources, j0 + lane);
        } while ((j0 < ns) & (max_i(top, src.top) == top) & (count < kSumTerms));

        TENUON_UNROLL
        for (int t = 0; t < TARGETS; ++t) {
            tg[t].total += to_double(tg[t].sum, tg[t].em, make_factor(-inv_2pi));
            tg[t].sum = ScalarSum::zero();
        }
    }

    TENUON_UNROLL
    for (int t = 0; t < TARGETS; ++t) {
        const double total = wave_sum(tg[t].total);
        if constexpr (SPLIT) {
            if (lane == 0) {
                sh_sum[wave][t] = total;
            }
        } else if (lane == t && base + t < nt) {
            out[base + t] = total;
        }
    }
    if constexpr (SPLIT) {
        __syncthreads();
        const int t = static_cast<int>(threadIdx.x);
        if (t < TARGETS && base + t < nt) {
            out[base + t] = (sh_sum[0][t] + sh_sum[1][t]) + (sh_sum[2][t] + sh_sum[3][t]);
        }
    }
#endif
}

/// Launch biot_savart_2d_proj_fixed_kernel. A wave evaluates two targets, or eight targets when
/// the problem then still fills the device. The waves of a block share the sources, because
/// short waves finish at almost the same time. The function is a template, so that only a
/// translation unit that calls it compiles the kernels.
template <typename Real>
void biot_savart_2d_proj_fixed_rocm(
    const OrientedTargetView<Real>& targets,
    const Line2DSourceView<Real>& sources,
    const tenuon::core::Vec3<Real>& axis,
    const TargetCoreView<Real>& target_core,
    Real* TENUON_RESTRICT out,
    const tenuon::core::Stream& stream) {
    static_assert(std::is_same_v<Real, double>);
    constexpr int kBlock = 4 * kLanes;
    const bool cross = target_core.use_cross_group && target_core.target_rc2 != nullptr &&
                       (target_core.target_group != nullptr || target_core.target_group_i64 != nullptr) &&
                       (sources.src_group != nullptr || sources.src_group_i64 != nullptr);
    const auto launch = [&]<int TARGETS, bool SPLIT, bool CROSS>() {
        const int per_block = (SPLIT ? 1 : 4) * TARGETS;
        const int grid = static_cast<int>((targets.size + per_block - 1) / per_block);
        biot_savart_2d_proj_fixed_kernel<TARGETS, SPLIT, CROSS>
            <<<grid, kBlock, 0, stream.native_handle()>>>(targets, sources, axis, target_core, out);
        TENUON_GPU_CHECK(cudaGetLastError());
    };
    const bool few_targets = static_cast<std::int64_t>(targets.size) <
                             64 * static_cast<std::int64_t>(tenuon::core::current_device_sm_count());
    const bool long_rows = sources.size >= 2 * kBlock;
    // The data of eight targets with groups does not fit in the registers.
    if (cross) {
        if (few_targets) {
            launch.template operator()<2, true, true>();
        } else if (long_rows) {
            launch.template operator()<4, true, true>();
        } else {
            launch.template operator()<4, false, true>();
        }
    } else if (few_targets) {
        launch.template operator()<2, true, false>();
    } else if (long_rows) {
        launch.template operator()<8, true, false>();
    } else {
        launch.template operator()<8, false, false>();
    }
}

}  // namespace tenuon::ops::fixed

#endif  // TENUON_ROCM_DEVICE_COMPILATION
