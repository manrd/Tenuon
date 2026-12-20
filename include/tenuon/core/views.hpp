// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "tenuon/core/config.hpp"
#include "tenuon/core/math_types.hpp"

namespace tenuon::core {

/// Non-owning trivially copyable contiguous view of 1D elements.
template <typename T>
struct Span {
    T* TENUON_RESTRICT ptr = nullptr;
    Index size = 0;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE T& operator[](Index i) const noexcept {
        return ptr[i];
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool empty() const noexcept {
        return size <= 0;
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Span<const T> as_const() const noexcept {
        return {ptr, size};
    }
};

/// Non-owning trivially copyable Structure-of-Arrays (SoA) view of 3D vectors.
template <typename Real>
struct Vec3SoA {
    static_assert(std::is_floating_point_v<Real>, "Vec3SoA requires a floating-point type");

    Real* TENUON_RESTRICT x = nullptr;
    Real* TENUON_RESTRICT y = nullptr;
    Real* TENUON_RESTRICT z = nullptr;
    Index size = 0;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vec3<Real> load(Index i) const noexcept {
        return {x[i], y[i], z[i]};
    }

    TENUON_HD TENUON_FORCEINLINE void store(Index i, const Vec3<Real>& v) const noexcept {
        x[i] = v.x;
        y[i] = v.y;
        z[i] = v.z;
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool empty() const noexcept {
        return size <= 0;
    }
};

/// Const non-owning SoA view of 3D vectors.
template <typename Real>
struct ConstVec3SoA {
    static_assert(std::is_floating_point_v<Real>, "ConstVec3SoA requires a floating-point type");

    const Real* TENUON_RESTRICT x = nullptr;
    const Real* TENUON_RESTRICT y = nullptr;
    const Real* TENUON_RESTRICT z = nullptr;
    Index size = 0;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vec3<Real> load(Index i) const noexcept {
        return {x[i], y[i], z[i]};
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool empty() const noexcept {
        return size <= 0;
    }
};

/// Const non-owning AoS view of contiguous (N, 3) vectors (row stride = 3).
template <typename Real>
struct ConstVec3AoS {
    static_assert(std::is_floating_point_v<Real>, "ConstVec3AoS requires a floating-point type");

    const Real* TENUON_RESTRICT ptr = nullptr;
    Index size = 0;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vec3<Real> load(Index i) const noexcept {
        const std::size_t base = static_cast<std::size_t>(i) * 3U;
        return {ptr[base], ptr[base + 1U], ptr[base + 2U]};
    }
};

/// Mutable non-owning AoS view of contiguous (N, 3) vectors (row stride = 3).
template <typename Real>
struct Vec3AoS {
    static_assert(std::is_floating_point_v<Real>, "Vec3AoS requires a floating-point type");

    Real* TENUON_RESTRICT ptr = nullptr;
    Index size = 0;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Vec3<Real> load(Index i) const noexcept {
        const std::size_t base = static_cast<std::size_t>(i) * 3U;
        return {ptr[base], ptr[base + 1U], ptr[base + 2U]};
    }

    TENUON_HD TENUON_FORCEINLINE void store(Index i, const Vec3<Real>& v) const noexcept {
        const std::size_t base = static_cast<std::size_t>(i) * 3U;
        ptr[base] = v.x;
        ptr[base + 1U] = v.y;
        ptr[base + 2U] = v.z;
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE ConstVec3AoS<Real> as_const() const noexcept {
        return {ptr, size};
    }
};

/// Dense 2D matrix storage order.
enum class Layout : std::uint8_t {
    RowMajor = 0,
    ColMajor = 1,
};

/// Non-owning trivially copyable 2D dense matrix view.
/// Defaults to RowMajor (C-contiguous) for zero-copy NumPy and PyTorch interop,
/// with full ColMajor support for LAPACK and cuSOLVER zero-transpose solves.
template <typename Real>
struct MatrixView {
    static_assert(std::is_floating_point_v<Real>, "MatrixView requires a floating-point type");

    Real* TENUON_RESTRICT ptr = nullptr;
    Index rows = 0;
    Index cols = 0;
    Index ld = 0;
    Layout layout = Layout::RowMajor;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::size_t offset(Index row, Index col) const noexcept {
        if (layout == Layout::RowMajor) {
            return static_cast<std::size_t>(row) * static_cast<std::size_t>(ld)
                 + static_cast<std::size_t>(col);
        }
        return static_cast<std::size_t>(col) * static_cast<std::size_t>(ld)
             + static_cast<std::size_t>(row);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real& at(Index row, Index col) const noexcept {
        return ptr[offset(row, col)];
    }

    [[nodiscard]] static TENUON_HD constexpr MatrixView make(
        Real* data, Index n_rows, Index n_cols, Layout mat_layout = Layout::RowMajor) noexcept {
        const Index leading = (mat_layout == Layout::RowMajor) ? n_cols : n_rows;
        return {data, n_rows, n_cols, leading, mat_layout};
    }
};

static_assert(std::is_trivially_copyable_v<Span<float>>);
static_assert(std::is_trivially_copyable_v<Span<double>>);
static_assert(std::is_trivially_copyable_v<Vec3SoA<float>>);
static_assert(std::is_trivially_copyable_v<Vec3SoA<double>>);
static_assert(std::is_trivially_copyable_v<MatrixView<float>>);
static_assert(std::is_trivially_copyable_v<MatrixView<double>>);

}  // namespace tenuon::core
