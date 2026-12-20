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

private:
    void release() noexcept;

#if defined(TENUON_ENABLE_CUSOLVER) && (TENUON_ENABLE_CUSOLVER != 0)
    cusolverDnHandle_t handle_ = nullptr;
    cusolverDnParams_t params_ = nullptr;
    tenuon::core::DeviceBuffer<std::int64_t> ipiv_{tenuon::core::Backend::Cpu};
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
};

}  // namespace tenuon::ops
