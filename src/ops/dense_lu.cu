// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/dense_lu.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace tenuon::ops {

#if defined(TENUON_ENABLE_CUSOLVER) && (TENUON_ENABLE_CUSOLVER != 0)

namespace {

inline void check_cusolver(cusolverStatus_t status, const char* call) {
    if (status != CUSOLVER_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string("cuSOLVER error (") + call + "): code " + std::to_string(static_cast<int>(status)));
    }
}

template <typename Real>
constexpr cudaDataType cuda_data_type() noexcept {
    if constexpr (std::is_same_v<Real, float>) {
        return CUDA_R_32F;
    } else {
        return CUDA_R_64F;
    }
}

}  // namespace

template <typename Real>
DenseLU<Real>::DenseLU()
    : ipiv_(tenuon::core::Backend::Cuda),
      dev_workspace_(tenuon::core::Backend::Cuda),
      dev_info_(tenuon::core::Backend::Cuda) {
    check_cusolver(cusolverDnCreate(&handle_), "cusolverDnCreate");
    check_cusolver(cusolverDnCreateParams(&params_), "cusolverDnCreateParams");
}

template <typename Real>
DenseLU<Real>::~DenseLU() noexcept {
    release();
}

template <typename Real>
DenseLU<Real>::DenseLU(DenseLU&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)),
      params_(std::exchange(other.params_, nullptr)),
      lu_view_(other.lu_view_),
      ipiv_(std::move(other.ipiv_)),
      dev_workspace_(std::move(other.dev_workspace_)),
      dev_info_(std::move(other.dev_info_)),
      host_workspace_(std::move(other.host_workspace_)),
      n_(std::exchange(other.n_, 0)),
      factorized_(std::exchange(other.factorized_, false)) {}

template <typename Real>
DenseLU<Real>& DenseLU<Real>::operator=(DenseLU&& other) noexcept {
    if (this != &other) {
        release();
        handle_ = std::exchange(other.handle_, nullptr);
        params_ = std::exchange(other.params_, nullptr);
        lu_view_ = other.lu_view_;
        ipiv_ = std::move(other.ipiv_);
        dev_workspace_ = std::move(other.dev_workspace_);
        dev_info_ = std::move(other.dev_info_);
        host_workspace_ = std::move(other.host_workspace_);
        n_ = std::exchange(other.n_, 0);
        factorized_ = std::exchange(other.factorized_, false);
    }
    return *this;
}

template <typename Real>
void DenseLU<Real>::release() noexcept {
    if (params_ != nullptr) {
        (void)cusolverDnDestroyParams(params_);
        params_ = nullptr;
    }
    if (handle_ != nullptr) {
        (void)cusolverDnDestroy(handle_);
        handle_ = nullptr;
    }
}

template <typename Real>
void DenseLU<Real>::factorize(
    tenuon::core::MatrixView<Real> matrix, const tenuon::core::Stream& stream) {
    tenuon::core::require_cuda_stream(stream, "DenseLU::factorize");
    if (matrix.layout != tenuon::core::Layout::ColMajor) {
        throw std::invalid_argument("DenseLU::factorize requires a ColMajor matrix");
    }
    if (matrix.rows != matrix.cols || matrix.rows <= 0) {
        throw std::invalid_argument("DenseLU::factorize requires a non-empty square matrix");
    }
    factorized_ = false;
    check_cusolver(cusolverDnSetStream(handle_, stream.native_handle()), "cusolverDnSetStream");

    const std::int64_t n = static_cast<std::int64_t>(matrix.rows);
    const std::int64_t lda = static_cast<std::int64_t>(matrix.ld);
    const cudaDataType dt = cuda_data_type<Real>();

    std::size_t d_bytes = 0U;
    std::size_t h_bytes = 0U;
    check_cusolver(
        cusolverDnXgetrf_bufferSize(
            handle_, params_, n, n, dt, matrix.ptr, lda, dt, &d_bytes, &h_bytes),
        "cusolverDnXgetrf_bufferSize");

    ipiv_.resize(static_cast<std::size_t>(n), stream);
    dev_workspace_.resize(d_bytes, stream);
    dev_info_.resize(1U, stream);
    host_workspace_.resize(h_bytes);

    check_cusolver(
        cusolverDnXgetrf(
            handle_, params_, n, n, dt, matrix.ptr, lda, ipiv_.data(), dt,
            dev_workspace_.data(), d_bytes,
            h_bytes > 0U ? host_workspace_.data() : nullptr, h_bytes,
            dev_info_.data()),
        "cusolverDnXgetrf");

    int host_info = 0;
    dev_info_.copy_to_host(&host_info, 1U, stream);
    stream.synchronize();
    if (host_info < 0) {
        throw std::invalid_argument(
            "DenseLU::factorize invalid cuSOLVER parameter at index " + std::to_string(-host_info));
    }
    if (host_info > 0) {
        throw std::runtime_error(
            "DenseLU::factorize singular matrix: zero pivot U(" +
            std::to_string(host_info) + "," + std::to_string(host_info) + ")");
    }

    lu_view_ = matrix;
    n_ = matrix.rows;
    factorized_ = true;
}

template <typename Real>
void DenseLU<Real>::solve(
    tenuon::core::MatrixView<Real> rhs, const tenuon::core::Stream& stream) const {
    tenuon::core::require_cuda_stream(stream, "DenseLU::solve");
    if (!factorized_) {
        throw std::logic_error("DenseLU::solve called before factorize()");
    }
    if (rhs.layout != tenuon::core::Layout::ColMajor) {
        throw std::invalid_argument("DenseLU::solve requires a ColMajor rhs matrix");
    }
    if (rhs.rows != n_ || rhs.cols <= 0) {
        throw std::invalid_argument("DenseLU::solve rhs row count does not match factorized matrix");
    }
    check_cusolver(cusolverDnSetStream(handle_, stream.native_handle()), "cusolverDnSetStream");

    const cudaDataType dt = cuda_data_type<Real>();
    check_cusolver(
        cusolverDnXgetrs(
            handle_, params_, CUBLAS_OP_N,
            static_cast<std::int64_t>(n_),
            static_cast<std::int64_t>(rhs.cols),
            dt, lu_view_.ptr, static_cast<std::int64_t>(lu_view_.ld),
            ipiv_.data(),
            dt, rhs.ptr, static_cast<std::int64_t>(rhs.ld),
            const_cast<int*>(dev_info_.data())),
        "cusolverDnXgetrs");
}

#elif defined(TENUON_ENABLE_ROCSOLVER) && (TENUON_ENABLE_ROCSOLVER != 0)

namespace {

inline void check_rocblas(rocblas_status status, const char* call) {
    if (status != rocblas_status_success) {
        throw std::runtime_error(
            std::string("rocSOLVER/rocBLAS error (") + call + "): code " +
            std::to_string(static_cast<int>(status)));
    }
}

}  // namespace

template <typename Real>
DenseLU<Real>::DenseLU()
    : ipiv_(tenuon::core::Backend::Rocm),
      dev_workspace_(tenuon::core::Backend::Rocm),
      dev_info_(tenuon::core::Backend::Rocm) {
    check_rocblas(rocblas_create_handle(&handle_), "rocblas_create_handle");
}

template <typename Real>
DenseLU<Real>::~DenseLU() noexcept {
    release();
}

template <typename Real>
DenseLU<Real>::DenseLU(DenseLU&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)),
      params_(std::exchange(other.params_, nullptr)),
      ipiv_(std::move(other.ipiv_)),
      lu_view_(other.lu_view_),
      dev_workspace_(std::move(other.dev_workspace_)),
      dev_info_(std::move(other.dev_info_)),
      host_workspace_(std::move(other.host_workspace_)),
      n_(std::exchange(other.n_, 0)),
      factorized_(std::exchange(other.factorized_, false)) {}

template <typename Real>
DenseLU<Real>& DenseLU<Real>::operator=(DenseLU&& other) noexcept {
    if (this != &other) {
        release();
        handle_ = std::exchange(other.handle_, nullptr);
        params_ = std::exchange(other.params_, nullptr);
        ipiv_ = std::move(other.ipiv_);
        lu_view_ = other.lu_view_;
        dev_workspace_ = std::move(other.dev_workspace_);
        dev_info_ = std::move(other.dev_info_);
        host_workspace_ = std::move(other.host_workspace_);
        n_ = std::exchange(other.n_, 0);
        factorized_ = std::exchange(other.factorized_, false);
    }
    return *this;
}

template <typename Real>
void DenseLU<Real>::release() noexcept {
    if (handle_ != nullptr) {
        (void)rocblas_destroy_handle(handle_);
        handle_ = nullptr;
    }
}

template <typename Real>
void DenseLU<Real>::factorize(
    tenuon::core::MatrixView<Real> matrix, const tenuon::core::Stream& stream) {
    tenuon::core::require_rocm_stream(stream, "DenseLU::factorize");
    if (matrix.layout != tenuon::core::Layout::ColMajor) {
        throw std::invalid_argument("DenseLU::factorize requires a ColMajor matrix");
    }
    if (matrix.rows != matrix.cols || matrix.rows <= 0) {
        throw std::invalid_argument("DenseLU::factorize requires a non-empty square matrix");
    }
    factorized_ = false;
    check_rocblas(rocblas_set_stream(handle_, stream.native_handle()), "rocblas_set_stream");

    const rocblas_int n = static_cast<rocblas_int>(matrix.rows);
    const rocblas_int lda = static_cast<rocblas_int>(matrix.ld);
    ipiv_.resize(static_cast<std::size_t>(n), stream);
    dev_info_.resize(1U, stream);

    if constexpr (std::is_same_v<Real, float>) {
        check_rocblas(
            rocsolver_sgetrf(handle_, n, n, matrix.ptr, lda, ipiv_.data(), dev_info_.data()),
            "rocsolver_sgetrf");
    } else {
        check_rocblas(
            rocsolver_dgetrf(handle_, n, n, matrix.ptr, lda, ipiv_.data(), dev_info_.data()),
            "rocsolver_dgetrf");
    }

    int host_info = 0;
    dev_info_.copy_to_host(&host_info, 1U, stream);
    stream.synchronize();
    if (host_info < 0) {
        throw std::invalid_argument(
            "DenseLU::factorize invalid rocSOLVER parameter at index " + std::to_string(-host_info));
    }
    if (host_info > 0) {
        throw std::runtime_error(
            "DenseLU::factorize singular matrix: zero pivot U(" +
            std::to_string(host_info) + "," + std::to_string(host_info) + ")");
    }

    lu_view_ = matrix;
    n_ = matrix.rows;
    factorized_ = true;
}

template <typename Real>
void DenseLU<Real>::solve(
    tenuon::core::MatrixView<Real> rhs, const tenuon::core::Stream& stream) const {
    tenuon::core::require_rocm_stream(stream, "DenseLU::solve");
    if (!factorized_) {
        throw std::logic_error("DenseLU::solve called before factorize()");
    }
    if (rhs.layout != tenuon::core::Layout::ColMajor) {
        throw std::invalid_argument("DenseLU::solve requires a ColMajor rhs matrix");
    }
    if (rhs.rows != n_ || rhs.cols <= 0) {
        throw std::invalid_argument("DenseLU::solve rhs row count does not match factorized matrix");
    }
    check_rocblas(rocblas_set_stream(handle_, stream.native_handle()), "rocblas_set_stream");

    const rocblas_int n = static_cast<rocblas_int>(n_);
    const rocblas_int nrhs = static_cast<rocblas_int>(rhs.cols);
    const rocblas_int lda = static_cast<rocblas_int>(lu_view_.ld);
    const rocblas_int ldb = static_cast<rocblas_int>(rhs.ld);

    if constexpr (std::is_same_v<Real, float>) {
        check_rocblas(
            rocsolver_sgetrs(
                handle_, rocblas_operation_none, n, nrhs,
                lu_view_.ptr, lda, ipiv_.data(), rhs.ptr, ldb),
            "rocsolver_sgetrs");
    } else {
        check_rocblas(
            rocsolver_dgetrs(
                handle_, rocblas_operation_none, n, nrhs,
                lu_view_.ptr, lda, ipiv_.data(), rhs.ptr, ldb),
            "rocsolver_dgetrs");
    }
}

#else

template <typename Real>
DenseLU<Real>::DenseLU() = default;

template <typename Real>
DenseLU<Real>::~DenseLU() noexcept = default;

template <typename Real>
DenseLU<Real>::DenseLU(DenseLU&& other) noexcept = default;

template <typename Real>
DenseLU<Real>& DenseLU<Real>::operator=(DenseLU&& other) noexcept = default;

template <typename Real>
void DenseLU<Real>::release() noexcept {}

template <typename Real>
void DenseLU<Real>::factorize(
    tenuon::core::MatrixView<Real> /*matrix*/, const tenuon::core::Stream& /*stream*/) {
    throw std::runtime_error(
        "DenseLU requires TENUON_ENABLE_CUSOLVER=ON with CUDA or TENUON_ENABLE_ROCSOLVER=ON with ROCm");
}

template <typename Real>
void DenseLU<Real>::solve(
    tenuon::core::MatrixView<Real> /*rhs*/, const tenuon::core::Stream& /*stream*/) const {
    throw std::runtime_error(
        "DenseLU requires TENUON_ENABLE_CUSOLVER=ON with CUDA or TENUON_ENABLE_ROCSOLVER=ON with ROCm");
}

#endif

template class DenseLU<float>;
template class DenseLU<double>;

}  // namespace tenuon::ops
