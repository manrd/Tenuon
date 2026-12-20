// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

#include <type_traits>

#include "tenuon/core/math_types.hpp"

namespace tenuon::core {

/// Decoupled storage and compute precision policy for mixed-precision kernels.
template <typename StorageT, typename ComputeT = StorageT>
struct Precision {
    static_assert(std::is_floating_point_v<StorageT>, "StorageT must be floating-point");
    static_assert(std::is_floating_point_v<ComputeT>, "ComputeT must be floating-point");

    using storage_type = StorageT;
    using compute_type = ComputeT;

    static constexpr bool is_mixed = !std::is_same_v<StorageT, ComputeT>;

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE compute_type to_compute(storage_type v) noexcept {
        return static_cast<compute_type>(v);
    }

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE storage_type to_storage(compute_type v) noexcept {
        return static_cast<storage_type>(v);
    }

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE Vec3<compute_type> to_compute(
        const Vec3<storage_type>& v) noexcept {
        return {
            static_cast<compute_type>(v.x),
            static_cast<compute_type>(v.y),
            static_cast<compute_type>(v.z),
        };
    }

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE Vec3<storage_type> to_storage(
        const Vec3<compute_type>& v) noexcept {
        return {
            static_cast<storage_type>(v.x),
            static_cast<storage_type>(v.y),
            static_cast<storage_type>(v.z),
        };
    }
};

using FP32 = Precision<float, float>;
using FP64 = Precision<double, double>;
using MixedFP32FP64 = Precision<float, double>;

}  // namespace tenuon::core
