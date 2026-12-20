// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Optional cuSOLVER / rocSOLVER dense LU factorization wrapper.
// Guarded by TENUON_ENABLE_CUSOLVER (CUDA) or TENUON_ENABLE_ROCSOLVER (ROCm).
// Operates directly on MatrixView<Real> in VRAM (Layout::ColMajor) with zero host sync
// so callers can factorize once and solve repeatedly across right-hand sides.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "tenuon/core/config.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"

#if defined(TENUON_ENABLE_CUSOLVER) && (TENUON_ENABLE_CUSOLVER != 0)
    #include <cublas_v2.h>
    #include <cusolverDn.h>
#elif defined(TENUON_ENABLE_ROCSOLVER) && (TENUON_ENABLE_ROCSOLVER != 0)
    #include <rocblas/rocblas.h>
    #include <rocsolver/rocsolver.h>
#endif

namespace tenuon::ops {

/// GPU-resident dense LU factorization and multi-RHS triangular solve via cuSOLVER or rocSOLVER.
template <typename Real>
class DenseLU {
    static_assert(std::is_floating_point_v<Real>, "DenseLU requires float or double");

public:
    DenseLU();
    ~DenseLU() noexcept;

    DenseLU(const DenseLU&) = delete;
    DenseLU& operator=(const DenseLU&) = delete;
    DenseLU(DenseLU&& other) noexcept;
    DenseLU& operator=(DenseLU&& other) noexcept;

    /// Factorize an n x n ColMajor matrix in place on the given GPU stream.
    void factorize(tenuon::core::MatrixView<Real> matrix, const tenuon::core::Stream& stream);

    /// Solve A * X = B in place (overwriting rhs, shape n x nrhs, ColMajor) on stream.
    void solve(tenuon::core::MatrixView<Real> rhs, const tenuon::core::Stream& stream) const;

    [[nodiscard]] tenuon::core::Index size() const noexcept { return n_; }
    [[nodiscard]] bool is_factorized() const noexcept { return factorized_; }

    /// Select the mixed-precision mode for the next factorize() call.
    /// The mode has an effect only for Real = double on the cuSOLVER backend.
    /// When enabled, factorize() computes a float32 LU of a float32 copy of the
    /// matrix and does not overwrite the matrix. The matrix must stay unchanged
    /// until the last solve(). solve() then applies float64 iterative refinement
    /// until the residual meets the float64 stopping test. If the refinement does
    /// not converge, solve() computes a float64 LU of the matrix and uses it.
    /// Matrices with fewer than 256 rows always use the float64 LU, because it
    /// is faster than the refinement at that size.
    /// References: J. Langou et al., "Exploiting the performance of 32 bit floating
    /// point arithmetic in obtaining 64 bit accuracy", SC 2006; N. J. Higham,
    /// "Accuracy and Stability of Numerical Algorithms", 2nd ed., SIAM 2002, ch. 12.
    void set_mixed_precision(bool enable) noexcept { mixed_requested_ = enable; }
    [[nodiscard]] bool mixed_precision() const noexcept { return mixed_requested_; }
    /// Refinement iterations of the last solve() (0 for a direct solve).
    [[nodiscard]] int last_refinement_iterations() const noexcept { return last_iters_; }
    /// True when the current factorization uses the float64 fallback LU.
    [[nodiscard]] bool refinement_fallback() const noexcept { return fallback_active_; }

private:
    void release() noexcept;

#if defined(TENUON_ENABLE_CUSOLVER) && (TENUON_ENABLE_CUSOLVER != 0)
    void factorize_mixed(tenuon::core::MatrixView<Real> matrix, const tenuon::core::Stream& stream);
    void factorize_fallback(const tenuon::core::Stream& stream) const;
    void solve_mixed(tenuon::core::MatrixView<Real> rhs, const tenuon::core::Stream& stream) const;
    cusolverDnHandle_t handle_ = nullptr;
    cusolverDnParams_t params_ = nullptr;
    tenuon::core::DeviceBuffer<std::int64_t> ipiv_{tenuon::core::Backend::Cpu};
    mutable cublasHandle_t blas_ = nullptr;
    // Mixed-precision state (used only for Real = double).
    mutable tenuon::core::DeviceBuffer<float> low_{tenuon::core::Backend::Cpu};
    mutable tenuon::core::DeviceBuffer<float> low_rhs_{tenuon::core::Backend::Cpu};
    mutable tenuon::core::DeviceBuffer<Real> work_{tenuon::core::Backend::Cpu};
    mutable tenuon::core::DeviceBuffer<Real> norms_{tenuon::core::Backend::Cpu};
    mutable tenuon::core::DeviceBuffer<int> flag_{tenuon::core::Backend::Cpu};
    mutable tenuon::core::DeviceBuffer<Real> lu64_{tenuon::core::Backend::Cpu};
    mutable tenuon::core::DeviceBuffer<std::int64_t> ipiv64_{tenuon::core::Backend::Cpu};
    mutable tenuon::core::DeviceBuffer<std::uint8_t> work_lu64_{tenuon::core::Backend::Cpu};
    mutable std::vector<std::uint8_t> host_lu64_{};
#elif defined(TENUON_ENABLE_ROCSOLVER) && (TENUON_ENABLE_ROCSOLVER != 0)
    rocblas_handle handle_ = nullptr;
    void* params_ = nullptr;
    tenuon::core::DeviceBuffer<rocblas_int> ipiv_{tenuon::core::Backend::Cpu};
#else
    void* handle_ = nullptr;
    void* params_ = nullptr;
    tenuon::core::DeviceBuffer<std::int64_t> ipiv_{tenuon::core::Backend::Cpu};
#endif
    tenuon::core::MatrixView<Real> lu_view_{};
    tenuon::core::DeviceBuffer<std::uint8_t> dev_workspace_{tenuon::core::Backend::Cpu};
    tenuon::core::DeviceBuffer<int> dev_info_{tenuon::core::Backend::Cpu};
    std::vector<std::uint8_t> host_workspace_{};
    tenuon::core::Index n_ = 0;
    bool factorized_ = false;
    bool mixed_requested_ = false;
    bool mixed_active_ = false;
    mutable bool fallback_active_ = false;
    mutable int last_iters_ = 0;
};

}  // namespace tenuon::ops
