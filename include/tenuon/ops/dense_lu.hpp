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
    /// When check_singular and sync_info are both true, throws std::runtime_error
    /// on a zero pivot. When sync_info is false, returns without synchronizing the
    /// stream; call sync_info(stream) later to populate last_info() and is_singular().
    void factorize(
        tenuon::core::MatrixView<Real> matrix,
        const tenuon::core::Stream& stream,
        bool check_singular = true,
        bool sync_info = true);

    /// Solve op(A) * X = B in place (overwriting rhs, shape n x nrhs, ColMajor) on stream.
    /// Uses op(A) = A when trans is false, and op(A) = A^T when trans is true.
    void solve(
        tenuon::core::MatrixView<Real> rhs,
        const tenuon::core::Stream& stream,
        bool trans = false) const;

    [[nodiscard]] tenuon::core::Index size() const noexcept { return n_; }
    [[nodiscard]] bool is_factorized() const noexcept { return factorized_; }
    /// Factorization status code from the last synchronized factorize() or sync_info() call.
    [[nodiscard]] int last_info() const noexcept { return last_info_; }
    /// True when the factorization info has been synchronized and reports a zero pivot.
    [[nodiscard]] bool is_singular() const noexcept { return info_synced_ && last_info_ > 0; }
    /// Copy factorization status from device, synchronize stream, update last_info()
    /// and is_singular(), and return the status code. Does not throw on singular pivots.
    int sync_info(const tenuon::core::Stream& stream) const;

    /// Select the mixed-precision mode for the next factorize() call.
    /// The mode has an effect only for Real = double.
    /// When enabled, factorize() computes a float32 LU of a float32 copy of the
    /// matrix and does not overwrite the matrix. The matrix must stay unchanged
    /// until the last solve(). solve() then applies float64 iterative refinement
    /// until the residual meets the float64 stopping test. If the refinement does
    /// not converge, solve() computes a float64 LU of the matrix and uses it.
    /// Small matrices always use the float64 LU, because it is faster than the
    /// refinement at that size. The limit is 256 rows with cuSOLVER and 128 rows
    /// with ROCm. The stopping test with cuSOLVER accepts a backward error of
    /// sqrt(n) * eps. The test with ROCm is stricter, see dense_lu_refine.cuh.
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
    void factorize_mixed(
        tenuon::core::MatrixView<Real> matrix,
        const tenuon::core::Stream& stream,
        bool check_singular,
        bool sync_info);
    void factorize_fallback(const tenuon::core::Stream& stream, bool check_singular = true) const;
    void solve_mixed(
        tenuon::core::MatrixView<Real> rhs,
        const tenuon::core::Stream& stream,
        bool trans = false) const;
    cusolverDnHandle_t handle_ = nullptr;
    cusolverDnParams_t params_ = nullptr;
    tenuon::core::DeviceBuffer<std::int64_t> ipiv_{tenuon::core::Backend::Cpu};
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
    void factorize_mixed(
        tenuon::core::MatrixView<Real> matrix,
        const tenuon::core::Stream& stream,
        bool check_singular,
        bool sync_info);
    void factorize_fallback(const tenuon::core::Stream& stream, bool check_singular = true) const;
    void solve_mixed(
        tenuon::core::MatrixView<Real> rhs,
        const tenuon::core::Stream& stream,
        bool trans = false) const;
    // Only systems above the size limit of dense_lu_blocked.cuh create the library handle.
    mutable rocblas_handle handle_ = nullptr;
    void* params_ = nullptr;
    // Pinned host memory. The GPU writes its status words to it, so no copy is necessary.
    int* host_info_ = nullptr;
    tenuon::core::DeviceBuffer<rocblas_int> ipiv_{tenuon::core::Backend::Cpu};
    // Mixed-precision state (used only for Real = double).
    tenuon::core::DeviceBuffer<float> low_{tenuon::core::Backend::Cpu};
    mutable tenuon::core::DeviceBuffer<float> low_rhs_{tenuon::core::Backend::Cpu};
    mutable tenuon::core::DeviceBuffer<Real> work_{tenuon::core::Backend::Cpu};
    mutable tenuon::core::DeviceBuffer<unsigned long long> state_{tenuon::core::Backend::Cpu};
    mutable bool norm_known_[2] = {false, false};  // for A and for its transpose
    mutable tenuon::core::DeviceBuffer<Real> lu64_{tenuon::core::Backend::Cpu};
    mutable tenuon::core::DeviceBuffer<rocblas_int> ipiv64_{tenuon::core::Backend::Cpu};
    mutable tenuon::core::DeviceBuffer<std::uint8_t> work_lu64_{tenuon::core::Backend::Cpu};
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
    mutable int last_info_ = 0;
    mutable bool info_synced_ = true;
};

/// Factorize and solve a batch of dense n x n systems on GPU without host sync.
/// Each slice of matrices has ColMajor layout with shape (n, n) and batch stride n * n.
/// Each slice of rhs has ColMajor layout with shape (n, nrhs) and batch stride n * nrhs.
/// Both matrices and rhs are overwritten in place. Per-slice factorization status codes
/// are written to dev_info_out (length batch, device memory).
template <typename Real>
void dense_lu_batch_solve(
    tenuon::core::Index batch,
    tenuon::core::Index n,
    tenuon::core::Index nrhs,
    Real* matrices,
    Real* rhs,
    int* dev_info_out,
    const tenuon::core::Stream& stream,
    bool trans = false);

}  // namespace tenuon::ops
