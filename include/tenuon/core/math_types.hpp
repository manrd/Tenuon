// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

#include <cmath>
#include <limits>
#include <type_traits>

#include "tenuon/core/config.hpp"

namespace tenuon::core {

/// Scalar mathematical constants and precision-dispatched intrinsics.
template <typename Real>
struct Math {
    static_assert(std::is_floating_point_v<Real>, "Real must be a floating-point type");

    [[nodiscard]] static TENUON_HD constexpr Real pi() noexcept {
        return static_cast<Real>(3.141592653589793238462643383279502884L);
    }

    [[nodiscard]] static TENUON_HD constexpr Real inv_4pi() noexcept {
        return static_cast<Real>(0.079577471545947667884441881686257181L);
    }

    [[nodiscard]] static TENUON_HD constexpr Real inv_2pi() noexcept {
        return static_cast<Real>(0.159154943091895335768883763372514362L);
    }

    [[nodiscard]] static TENUON_HD constexpr Real eps_floor() noexcept {
        if constexpr (std::is_same_v<Real, float>) {
            return 1.0e-30f;
        } else {
            return 1.0e-300;
        }
    }

    [[nodiscard]] static TENUON_HD constexpr Real algebraic_eps() noexcept {
        if constexpr (std::is_same_v<Real, float>) {
            return 1.0e-24f;
        } else {
            return 1.0e-30;
        }
    }

    [[nodiscard]] static TENUON_HD constexpr Real mach_eps() noexcept {
        if constexpr (std::is_same_v<Real, float>) {
            return 1.1920928955078125e-7f;
        } else {
            return 2.2204460492503130808472633361816e-16;
        }
    }

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE Real fma(Real a, Real b, Real c) noexcept {
        if constexpr (std::is_same_v<Real, float>) {
            return ::fmaf(a, b, c);
        } else {
            return ::fma(a, b, c);
        }
    }

    /// a * b + c: one fused operation on the GPU, separate operations on the host. The GPU
    /// code compiles without automatic contraction, and a float64 multiply, add or fused
    /// operation has the same cost there. A host fma can be a slow library call.
    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE Real mul_add(Real a, Real b, Real c) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return fma(a, b, c);
#else
        return a * b + c;
#endif
    }

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE Real sqrt(Real x) noexcept {
        if constexpr (std::is_same_v<Real, float>) {
            return ::sqrtf(x);
        } else {
            return ::sqrt(x);
        }
    }

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE Real rsqrt(Real x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        if constexpr (std::is_same_v<Real, float>) {
            return ::rsqrtf(x);
        } else {
            return ::rsqrt(x);
        }
#else
        return static_cast<Real>(1) / sqrt(x);
#endif
    }

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE Real atan2(Real y, Real x) noexcept {
        if constexpr (std::is_same_v<Real, float>) {
            return ::atan2f(y, x);
        } else {
            return ::atan2(y, x);
        }
    }

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE Real log(Real x) noexcept {
        if constexpr (std::is_same_v<Real, float>) {
            return ::logf(x);
        } else {
            return ::log(x);
        }
    }

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE Real abs(Real x) noexcept {
        if constexpr (std::is_same_v<Real, float>) {
            return ::fabsf(x);
        } else {
            return ::fabs(x);
        }
    }

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE Real hypot(Real x, Real y) noexcept {
        if constexpr (std::is_same_v<Real, float>) {
            return ::hypotf(x, y);
        } else {
            return ::hypot(x, y);
        }
    }

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE Real min(Real a, Real b) noexcept {
        return a < b ? a : b;
    }

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE Real max(Real a, Real b) noexcept {
        return a > b ? a : b;
    }

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE bool isfinite(Real x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return ::isfinite(x) != 0;
#else
        return std::isfinite(x);
#endif
    }

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE bool isnan(Real x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return ::isnan(x) != 0;
#else
        return std::isnan(x);
#endif
    }

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE bool isinf(Real x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return ::isinf(x) != 0;
#else
        return std::isinf(x);
#endif
    }
};

/// 3-component POD vector templated on floating-point type Real.
template <typename Real>
struct Vec3 {
    static_assert(std::is_floating_point_v<Real>, "Vec3 requires a floating-point type");

    Real x;
    Real y;
    Real z;

    [[nodiscard]] static TENUON_HD constexpr Vec3 zero() noexcept {
        return {Real(0), Real(0), Real(0)};
    }

    TENUON_HD TENUON_FORCEINLINE Vec3& operator+=(const Vec3& rhs) noexcept {
        x += rhs.x;
        y += rhs.y;
        z += rhs.z;
        return *this;
    }

    TENUON_HD TENUON_FORCEINLINE Vec3& operator-=(const Vec3& rhs) noexcept {
        x -= rhs.x;
        y -= rhs.y;
        z -= rhs.z;
        return *this;
    }

    TENUON_HD TENUON_FORCEINLINE Vec3& operator*=(Real s) noexcept {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }
};

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vec3<Real> operator+(
    const Vec3<Real>& a, const Vec3<Real>& b) noexcept {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vec3<Real> operator-(
    const Vec3<Real>& a, const Vec3<Real>& b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vec3<Real> operator-(const Vec3<Real>& a) noexcept {
    return {-a.x, -a.y, -a.z};
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vec3<Real> operator*(
    const Vec3<Real>& a, Real s) noexcept {
    return {a.x * s, a.y * s, a.z * s};
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vec3<Real> operator*(
    Real s, const Vec3<Real>& a) noexcept {
    return {s * a.x, s * a.y, s * a.z};
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vec3<Real> operator/(
    const Vec3<Real>& a, Real s) noexcept {
    const Real inv = Real(1) / s;
    return {a.x * inv, a.y * inv, a.z * inv};
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real dot(
    const Vec3<Real>& a, const Vec3<Real>& b) noexcept {
    return Math<Real>::fma(a.x, b.x, Math<Real>::fma(a.y, b.y, a.z * b.z));
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vec3<Real> cross(
    const Vec3<Real>& a, const Vec3<Real>& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real norm_sq(const Vec3<Real>& a) noexcept {
    return dot(a, a);
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real norm(const Vec3<Real>& a) noexcept {
    return Math<Real>::sqrt(norm_sq(a));
}

/// 4-component POD vector templated on Real (use only when .w holds real payload data).
template <typename Real>
struct alignas(sizeof(Real) * 4) Vec4 {
    static_assert(std::is_floating_point_v<Real>, "Vec4 requires a floating-point type");

    Real x;
    Real y;
    Real z;
    Real w;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vec3<Real> xyz() const noexcept {
        return {x, y, z};
    }

    [[nodiscard]] static TENUON_HD constexpr Vec4 from_xyz(const Vec3<Real>& v, Real w_val) noexcept {
        return {v.x, v.y, v.z, w_val};
    }
};

static_assert(std::is_trivially_copyable_v<Vec3<float>>);
static_assert(std::is_trivially_copyable_v<Vec3<double>>);
static_assert(std::is_trivially_copyable_v<Vec4<float>>);
static_assert(std::is_trivially_copyable_v<Vec4<double>>);

}  // namespace tenuon::core
