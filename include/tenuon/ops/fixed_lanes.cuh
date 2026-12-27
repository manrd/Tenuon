// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Lane functions of the block fixed-point sum kernels (biot_savart_fixed.cuh and
// biot_savart_fixed_sums.cuh): register control and reductions over the 32 lanes of a wave.

#include "tenuon/ops/biot_savart_fixed.hpp"

#if TENUON_ROCM_DEVICE_COMPILATION

namespace tenuon::ops::fixed {

/// Number of lanes that share one group of sources.
inline constexpr int kLanes = 32;

/// Value of the first lane. The compiler then keeps the value in a scalar register.
__device__ TENUON_FORCEINLINE I32 first_lane(I32 v) noexcept {
#if TENUON_FIXED_POINT_F64
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

__device__ TENUON_FORCEINLINE I64 first_lane(I64 v) noexcept {
    const U32 l = static_cast<U32>(first_lane(static_cast<I32>(low(static_cast<U64>(v)))));
    const U32 h = static_cast<U32>(first_lane(static_cast<I32>(high(static_cast<U64>(v)))));
    return static_cast<I64>((static_cast<U64>(h) << 32) | l);
}

__device__ TENUON_FORCEINLINE Triple first_lane(const Triple& a) noexcept {
    return {first_lane(a.x), first_lane(a.y), first_lane(a.z)};
}

/// Value of the first lane as an operand for an assembler statement with scalar registers. The
/// compiler can remove first_lane() for a value that is equal in all lanes, and the value can
/// then be in a vector register.
__device__ TENUON_FORCEINLINE I32 scalar_copy(I32 v) noexcept {
#if TENUON_FIXED_POINT_F64
    I32 s = 0;
    __asm__("v_readfirstlane_b32 %0, %1" : "=s"(s) : "v"(v));
    return s;
#else
    return v;
#endif
}

__device__ TENUON_FORCEINLINE I64 scalar_copy(I64 v) noexcept {
    const U32 l = static_cast<U32>(scalar_copy(static_cast<I32>(low(static_cast<U64>(v)))));
    const U32 h = static_cast<U32>(scalar_copy(static_cast<I32>(high(static_cast<U64>(v)))));
    return static_cast<I64>((static_cast<U64>(h) << 32) | l);
}

__device__ TENUON_FORCEINLINE Triple scalar_copy(const Triple& a) noexcept {
    return {scalar_copy(a.x), scalar_copy(a.y), scalar_copy(a.z)};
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

/// Bitwise or of the 32 lanes. All lanes must make this call.
__device__ TENUON_FORCEINLINE U32 wave_or(U32 v) noexcept {
#if TENUON_FIXED_POINT_F64
    v |= __builtin_amdgcn_update_dpp(v, v, 0xB1, 0xF, 0xF, true);
    v |= __builtin_amdgcn_update_dpp(v, v, 0x4E, 0xF, 0xF, true);
    v |= __builtin_amdgcn_update_dpp(v, v, 0x141, 0xF, 0xF, true);
    v |= __builtin_amdgcn_update_dpp(v, v, 0x140, 0xF, 0xF, true);
    return __builtin_amdgcn_readlane(v, 0) | __builtin_amdgcn_readlane(v, 16);
#else
    return v;
#endif
}

/// True when the flag is set in one of the active lanes. The result is equal in all lanes.
__device__ TENUON_FORCEINLINE bool any_lane(bool flag) noexcept {
#if TENUON_FIXED_POINT_F64
    return __builtin_amdgcn_ballot_w32(flag) != 0U;
#else
    return flag;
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

}  // namespace tenuon::ops::fixed

#endif  // TENUON_ROCM_DEVICE_COMPILATION
