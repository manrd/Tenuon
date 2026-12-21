// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/dense_lu.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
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

// Mixed-precision refinement limits. Below kMixedMinSize the float64 LU is
// faster than one float32 LU plus the refinement steps, so it is used instead.
constexpr int kMaxRefineIterations = 10;
constexpr tenuon::core::Index kMixedMinSize = 256;
constexpr int kNormChunkColumns = 128;
constexpr int kMaxNormChunks = 32;

/// Copy a ColMajor matrix with element conversion: dst = Dst(src).
template <typename Src, typename Dst>
__global__ void convert_matrix_kernel(
    std::int64_t rows, std::int64_t cols,
    const Src* __restrict__ src, std::int64_t lds,
    Dst* __restrict__ dst, std::int64_t ldd) {
    const std::int64_t total = rows * cols;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t j = idx / rows;
        const std::int64_t i = idx - j * rows;
        dst[i + j * ldd] = static_cast<Dst>(src[i + j * lds]);
    }
}

/// x += double(d) for a ColMajor block.
__global__ void add_low_kernel(
    std::int64_t rows, std::int64_t cols,
    const float* __restrict__ d, std::int64_t ldd,
    double* __restrict__ x, std::int64_t ldx) {
    const std::int64_t total = rows * cols;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t j = idx / rows;
        const std::int64_t i = idx - j * rows;
        x[i + j * ldx] += static_cast<double>(d[i + j * ldd]);
    }
}

/// Convert A to float32 and accumulate partial absolute row sums per column chunk.
/// partial[k * n + i] holds the sum of |A(i, j)| over the columns of chunk k.
__global__ void convert_and_row_partial_kernel(
    std::int64_t n, const double* __restrict__ a, std::int64_t lda,
    float* __restrict__ low, double* __restrict__ partial, int chunk_cols) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t k = blockIdx.y;
    if (i >= n) {
        return;
    }
    const std::int64_t j0 = k * chunk_cols;
    const std::int64_t j1 = (j0 + chunk_cols < n) ? (j0 + chunk_cols) : n;
    double sum = 0.0;
    for (std::int64_t j = j0; j < j1; ++j) {
        const double v = a[i + j * lda];
        sum += fabs(v);
        low[i + j * n] = static_cast<float>(v);
    }
    partial[k * n + i] = sum;
}

/// Finish the infinity norm: sum the chunk partials of every row in chunk
/// order, then take the maximum over rows. One block, deterministic.
template <int BLOCK>
__global__ void __launch_bounds__(BLOCK) finish_inf_norm_kernel(
    std::int64_t n, const double* __restrict__ partial, int n_chunks, double* __restrict__ norm) {
    __shared__ double sh[BLOCK];
    double best = 0.0;
    for (std::int64_t i = threadIdx.x; i < n; i += BLOCK) {
        double s = 0.0;
        for (int k = 0; k < n_chunks; ++k) {
            s += partial[static_cast<std::int64_t>(k) * n + i];
        }
        best = (s > best || s != s) ? s : best;
    }
    sh[threadIdx.x] = best;
    __syncthreads();
    for (int off = BLOCK / 2; off > 0; off >>= 1) {
        if (static_cast<int>(threadIdx.x) < off) {
            const double o = sh[threadIdx.x + off];
            const double m = sh[threadIdx.x];
            sh[threadIdx.x] = (o > m || o != o) ? o : m;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        norm[0] = sh[0];
    }
}

/// Stopping test of the refinement for every right-hand side c:
///   max_i |r(i, c)| <= sqrt(n) * eps * ||A||_inf * max_i |x(i, c)|.
/// flag = 1 when all columns pass, 0 when one fails, 2 when a value is not finite.
template <int BLOCK>
__global__ void __launch_bounds__(BLOCK) refine_check_kernel(
    std::int64_t n, std::int64_t m,
    const double* __restrict__ r, std::int64_t ldr,
    const double* __restrict__ x, std::int64_t ldx,
    const double* __restrict__ a_norm, double scale, int* __restrict__ flag) {
    __shared__ double sh_r[BLOCK];
    __shared__ double sh_x[BLOCK];
    __shared__ int sh_state;
    if (threadIdx.x == 0) {
        sh_state = 1;
    }
    __syncthreads();
    for (std::int64_t c = 0; c < m; ++c) {
        double rmax = 0.0;
        double xmax = 0.0;
        for (std::int64_t i = threadIdx.x; i < n; i += BLOCK) {
            const double rv = fabs(r[i + c * ldr]);
            const double xv = fabs(x[i + c * ldx]);
            rmax = (rv > rmax || rv != rv) ? rv : rmax;
            xmax = (xv > xmax || xv != xv) ? xv : xmax;
        }
        sh_r[threadIdx.x] = rmax;
        sh_x[threadIdx.x] = xmax;
        __syncthreads();
        for (int off = BLOCK / 2; off > 0; off >>= 1) {
            if (static_cast<int>(threadIdx.x) < off) {
                const double ro = sh_r[threadIdx.x + off];
                const double xo = sh_x[threadIdx.x + off];
                if (ro > sh_r[threadIdx.x] || ro != ro) {
                    sh_r[threadIdx.x] = ro;
                }
                if (xo > sh_x[threadIdx.x] || xo != xo) {
                    sh_x[threadIdx.x] = xo;
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            const double rr = sh_r[0];
            const double xx = sh_x[0];
            if (!isfinite(rr) || !isfinite(xx) || !isfinite(a_norm[0])) {
                sh_state = 2;
            } else if (sh_state == 1 && rr > scale * a_norm[0] * xx) {
                sh_state = 0;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        flag[0] = sh_state;
    }
}

// Residual r = b - A x for the refinement, without cuBLAS. A column chunk of
// kResidualChunk columns and a block of rows give one partial sum per row and
// right-hand side; the finish kernel adds the chunks in chunk order, so the
// result is deterministic. A is ColMajor, so threads of a block read
// consecutive rows of one column (coalesced).
constexpr int kResidualRows = 128;
constexpr int kResidualChunk = 256;
constexpr int kResidualRhs = 8;

__global__ void __launch_bounds__(kResidualRows) residual_partial_kernel(
    std::int64_t n, std::int64_t m, const double* __restrict__ a, std::int64_t lda,
    const double* __restrict__ x, std::int64_t ldx, double* __restrict__ part) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * kResidualRows + threadIdx.x;
    const std::int64_t kc = blockIdx.y;
    const std::int64_t k0 = kc * kResidualChunk;
    const std::int64_t k1 = (k0 + kResidualChunk < n) ? (k0 + kResidualChunk) : n;
    __shared__ double s_x[kResidualChunk][kResidualRhs];
    for (std::int64_t c0 = 0; c0 < m; c0 += kResidualRhs) {
        const std::int64_t cb = (m - c0 < kResidualRhs) ? (m - c0) : kResidualRhs;
        __syncthreads();
        for (std::int64_t t = threadIdx.x; t < (k1 - k0) * kResidualRhs; t += kResidualRows) {
            const std::int64_t kk = t / kResidualRhs;
            const std::int64_t c = t - kk * kResidualRhs;
            s_x[kk][c] = (c < cb) ? x[(k0 + kk) + (c0 + c) * ldx] : 0.0;
        }
        __syncthreads();
        if (i < n) {
            double acc[kResidualRhs];
#pragma unroll
            for (int c = 0; c < kResidualRhs; ++c) {
                acc[c] = 0.0;
            }
            for (std::int64_t k = k0; k < k1; ++k) {
                const double av = a[i + k * lda];
#pragma unroll
                for (int c = 0; c < kResidualRhs; ++c) {
                    acc[c] += av * s_x[k - k0][c];
                }
            }
#pragma unroll
            for (int c = 0; c < kResidualRhs; ++c) {
                if (c < cb) {
                    part[(kc * m + c0 + c) * n + i] = acc[c];
                }
            }
        }
    }
}

__global__ void residual_finish_kernel(
    std::int64_t n, std::int64_t m, std::int64_t n_chunks, const double* __restrict__ part,
    const double* __restrict__ b, double* __restrict__ r) {
    const std::int64_t total = n * m;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t c = idx / n;
        const std::int64_t i = idx - c * n;
        double ax = 0.0;
        for (std::int64_t kc = 0; kc < n_chunks; ++kc) {
            ax += part[(kc * m + c) * n + i];
        }
        r[i + c * n] = b[i + c * n] - ax;
    }
}

inline int elementwise_grid(std::int64_t total) {
    const std::int64_t want = (total + 255) / 256;
    return static_cast<int>(want < 4096 ? (want > 0 ? want : 1) : 4096);
}

}  // namespace

template <typename Real>
DenseLU<Real>::DenseLU()
    : ipiv_(tenuon::core::Backend::Cuda),
      low_(tenuon::core::Backend::Cuda),
      low_rhs_(tenuon::core::Backend::Cuda),
      work_(tenuon::core::Backend::Cuda),
      norms_(tenuon::core::Backend::Cuda),
      flag_(tenuon::core::Backend::Cuda),
      lu64_(tenuon::core::Backend::Cuda),
      ipiv64_(tenuon::core::Backend::Cuda),
      work_lu64_(tenuon::core::Backend::Cuda),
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
      ipiv_(std::move(other.ipiv_)),
      low_(std::move(other.low_)),
      low_rhs_(std::move(other.low_rhs_)),
      work_(std::move(other.work_)),
      norms_(std::move(other.norms_)),
      flag_(std::move(other.flag_)),
      lu64_(std::move(other.lu64_)),
      ipiv64_(std::move(other.ipiv64_)),
      work_lu64_(std::move(other.work_lu64_)),
      host_lu64_(std::move(other.host_lu64_)),
      lu_view_(other.lu_view_),
      dev_workspace_(std::move(other.dev_workspace_)),
      dev_info_(std::move(other.dev_info_)),
      host_workspace_(std::move(other.host_workspace_)),
      n_(std::exchange(other.n_, 0)),
      factorized_(std::exchange(other.factorized_, false)),
      mixed_requested_(other.mixed_requested_),
      mixed_active_(std::exchange(other.mixed_active_, false)),
      fallback_active_(std::exchange(other.fallback_active_, false)),
      last_iters_(std::exchange(other.last_iters_, 0)) {}

template <typename Real>
DenseLU<Real>& DenseLU<Real>::operator=(DenseLU&& other) noexcept {
    if (this != &other) {
        release();
        handle_ = std::exchange(other.handle_, nullptr);
        params_ = std::exchange(other.params_, nullptr);
        ipiv_ = std::move(other.ipiv_);
        low_ = std::move(other.low_);
        low_rhs_ = std::move(other.low_rhs_);
        work_ = std::move(other.work_);
        norms_ = std::move(other.norms_);
        flag_ = std::move(other.flag_);
        lu64_ = std::move(other.lu64_);
        ipiv64_ = std::move(other.ipiv64_);
        work_lu64_ = std::move(other.work_lu64_);
        host_lu64_ = std::move(other.host_lu64_);
        lu_view_ = other.lu_view_;
        dev_workspace_ = std::move(other.dev_workspace_);
        dev_info_ = std::move(other.dev_info_);
        host_workspace_ = std::move(other.host_workspace_);
        n_ = std::exchange(other.n_, 0);
        factorized_ = std::exchange(other.factorized_, false);
        mixed_requested_ = other.mixed_requested_;
        mixed_active_ = std::exchange(other.mixed_active_, false);
        fallback_active_ = std::exchange(other.fallback_active_, false);
        last_iters_ = std::exchange(other.last_iters_, 0);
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
    mixed_active_ = false;
    fallback_active_ = false;
    last_iters_ = 0;
    if constexpr (std::is_same_v<Real, double>) {
        if (mixed_requested_ && matrix.rows >= kMixedMinSize) {
            factorize_mixed(matrix, stream);
            return;
        }
    }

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
void DenseLU<Real>::factorize_mixed(
    tenuon::core::MatrixView<Real> matrix, const tenuon::core::Stream& stream) {
    if constexpr (std::is_same_v<Real, double>) {
        check_cusolver(cusolverDnSetStream(handle_, stream.native_handle()), "cusolverDnSetStream");
        const std::int64_t n = static_cast<std::int64_t>(matrix.rows);
        const std::int64_t lda = static_cast<std::int64_t>(matrix.ld);
        const auto nn = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
        const int n_chunks = static_cast<int>(
            (n + kNormChunkColumns - 1) / kNormChunkColumns < kMaxNormChunks
                ? (n + kNormChunkColumns - 1) / kNormChunkColumns
                : kMaxNormChunks);
        const int chunk_cols = static_cast<int>((n + n_chunks - 1) / n_chunks);

        low_.resize(nn, stream);
        work_.reserve(static_cast<std::size_t>(n_chunks) * static_cast<std::size_t>(n), stream);
        norms_.resize(1U, stream);
        flag_.resize(1U, stream);

        // float32 copy of A and the infinity norm of A (for the stopping test).
        const dim3 grid(static_cast<unsigned>((n + 255) / 256), static_cast<unsigned>(n_chunks));
        convert_and_row_partial_kernel<<<grid, 256, 0, stream.native_handle()>>>(
            n, matrix.ptr, lda, low_.data(), work_.data(), chunk_cols);
        TENUON_GPU_CHECK(cudaGetLastError());
        finish_inf_norm_kernel<1024><<<1, 1024, 0, stream.native_handle()>>>(
            n, work_.data(), n_chunks, norms_.data());
        TENUON_GPU_CHECK(cudaGetLastError());

        std::size_t d_bytes = 0U;
        std::size_t h_bytes = 0U;
        check_cusolver(
            cusolverDnXgetrf_bufferSize(
                handle_, params_, n, n, CUDA_R_32F, low_.data(), n, CUDA_R_32F, &d_bytes, &h_bytes),
            "cusolverDnXgetrf_bufferSize");
        ipiv_.resize(static_cast<std::size_t>(n), stream);
        dev_workspace_.resize(d_bytes, stream);
        dev_info_.resize(1U, stream);
        host_workspace_.resize(h_bytes);
        check_cusolver(
            cusolverDnXgetrf(
                handle_, params_, n, n, CUDA_R_32F, low_.data(), n, ipiv_.data(), CUDA_R_32F,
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
        lu_view_ = matrix;
        n_ = matrix.rows;
        mixed_active_ = true;
        if (host_info > 0) {
            // The float32 factor is singular (or the float32 copy overflowed).
            // Use the float64 LU instead. It throws when A is singular.
            factorize_fallback(stream);
        }
        factorized_ = true;
    } else {
        (void)matrix;
        (void)stream;
    }
}

template <typename Real>
void DenseLU<Real>::factorize_fallback(const tenuon::core::Stream& stream) const {
    if constexpr (std::is_same_v<Real, double>) {
        const std::int64_t n = static_cast<std::int64_t>(n_);
        const auto nn = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
        lu64_.resize(nn, stream);
        convert_matrix_kernel<double, double><<<elementwise_grid(n * n), 256, 0, stream.native_handle()>>>(
            n, n, lu_view_.ptr, static_cast<std::int64_t>(lu_view_.ld), lu64_.data(), n);
        TENUON_GPU_CHECK(cudaGetLastError());
        std::size_t d_bytes = 0U;
        std::size_t h_bytes = 0U;
        check_cusolver(
            cusolverDnXgetrf_bufferSize(
                handle_, params_, n, n, CUDA_R_64F, lu64_.data(), n, CUDA_R_64F, &d_bytes, &h_bytes),
            "cusolverDnXgetrf_bufferSize");
        ipiv64_.resize(static_cast<std::size_t>(n), stream);
        work_lu64_.resize(d_bytes, stream);
        host_lu64_.resize(h_bytes);
        check_cusolver(
            cusolverDnXgetrf(
                handle_, params_, n, n, CUDA_R_64F, lu64_.data(), n, ipiv64_.data(), CUDA_R_64F,
                work_lu64_.data(), d_bytes,
                h_bytes > 0U ? host_lu64_.data() : nullptr, h_bytes,
                const_cast<int*>(dev_info_.data())),
            "cusolverDnXgetrf");
        int host_info = 0;
        TENUON_GPU_CHECK(cudaMemcpyAsync(
            &host_info, dev_info_.data(), sizeof(int), cudaMemcpyDeviceToHost, stream.native_handle()));
        stream.synchronize();
        if (host_info > 0) {
            throw std::runtime_error(
                "DenseLU::factorize singular matrix: zero pivot U(" +
                std::to_string(host_info) + "," + std::to_string(host_info) + ")");
        }
        fallback_active_ = true;
    } else {
        (void)stream;
    }
}

template <typename Real>
void DenseLU<Real>::solve_mixed(
    tenuon::core::MatrixView<Real> rhs, const tenuon::core::Stream& stream) const {
    if constexpr (std::is_same_v<Real, double>) {
        const std::int64_t n = static_cast<std::int64_t>(n_);
        const std::int64_t m = static_cast<std::int64_t>(rhs.cols);
        const std::int64_t ldx = static_cast<std::int64_t>(rhs.ld);
        const std::int64_t lda = static_cast<std::int64_t>(lu_view_.ld);
        const auto nm = static_cast<std::size_t>(n) * static_cast<std::size_t>(m);
        const cudaStream_t s = stream.native_handle();

        if (fallback_active_) {
            last_iters_ = 0;
            check_cusolver(
                cusolverDnXgetrs(
                    handle_, params_, CUBLAS_OP_N, n, m, CUDA_R_64F, lu64_.data(), n,
                    ipiv64_.data(), CUDA_R_64F, rhs.ptr, ldx, const_cast<int*>(dev_info_.data())),
                "cusolverDnXgetrs");
            return;
        }

        // work_ holds b (n x m), r (n x m) and the residual partial sums, all
        // with leading dimension n.
        const std::int64_t n_chunks = (n + kResidualChunk - 1) / kResidualChunk;
        work_.reserve((2U + static_cast<std::size_t>(n_chunks)) * nm, stream);
        low_rhs_.resize(nm, stream);
        double* b_copy = work_.data();
        double* r = work_.data() + nm;
        double* part = work_.data() + 2U * nm;
        const dim3 res_grid(static_cast<unsigned>((n + kResidualRows - 1) / kResidualRows),
                            static_cast<unsigned>(n_chunks));
        const int grid = elementwise_grid(n * m);

        convert_matrix_kernel<double, double><<<grid, 256, 0, s>>>(n, m, rhs.ptr, ldx, b_copy, n);
        TENUON_GPU_CHECK(cudaGetLastError());
        // x0 = LU32 \ float(b).
        convert_matrix_kernel<double, float><<<grid, 256, 0, s>>>(n, m, rhs.ptr, ldx, low_rhs_.data(), n);
        TENUON_GPU_CHECK(cudaGetLastError());
        check_cusolver(
            cusolverDnXgetrs(
                handle_, params_, CUBLAS_OP_N, n, m, CUDA_R_32F, low_.data(), n,
                ipiv_.data(), CUDA_R_32F, low_rhs_.data(), n, const_cast<int*>(dev_info_.data())),
            "cusolverDnXgetrs");
        convert_matrix_kernel<float, double><<<grid, 256, 0, s>>>(n, m, low_rhs_.data(), n, rhs.ptr, ldx);
        TENUON_GPU_CHECK(cudaGetLastError());

        const double scale =
            std::sqrt(static_cast<double>(n)) * std::numeric_limits<double>::epsilon();
        bool converged = false;
        int iters = 0;
        for (int it = 0; it <= kMaxRefineIterations; ++it) {
            // r = b - A x in float64.
            residual_partial_kernel<<<res_grid, kResidualRows, 0, s>>>(
                n, m, lu_view_.ptr, lda, rhs.ptr, ldx, part);
            TENUON_GPU_CHECK(cudaGetLastError());
            residual_finish_kernel<<<grid, 256, 0, s>>>(n, m, n_chunks, part, b_copy, r);
            TENUON_GPU_CHECK(cudaGetLastError());
            refine_check_kernel<256><<<1, 256, 0, s>>>(
                n, m, r, n, rhs.ptr, ldx, norms_.data(), scale, flag_.data());
            TENUON_GPU_CHECK(cudaGetLastError());
            int host_flag = 0;
            TENUON_GPU_CHECK(cudaMemcpyAsync(&host_flag, flag_.data(), sizeof(int), cudaMemcpyDeviceToHost, s));
            stream.synchronize();
            if (host_flag == 1) {
                converged = true;
                break;
            }
            if (host_flag == 2 || it == kMaxRefineIterations) {
                break;
            }
            // x += double(LU32 \ float(r)).
            convert_matrix_kernel<double, float><<<grid, 256, 0, s>>>(n, m, r, n, low_rhs_.data(), n);
            TENUON_GPU_CHECK(cudaGetLastError());
            check_cusolver(
                cusolverDnXgetrs(
                    handle_, params_, CUBLAS_OP_N, n, m, CUDA_R_32F, low_.data(), n,
                    ipiv_.data(), CUDA_R_32F, low_rhs_.data(), n, const_cast<int*>(dev_info_.data())),
                "cusolverDnXgetrs");
            add_low_kernel<<<grid, 256, 0, s>>>(n, m, low_rhs_.data(), n, rhs.ptr, ldx);
            TENUON_GPU_CHECK(cudaGetLastError());
            iters = it + 1;
        }
        last_iters_ = iters;
        if (!converged) {
            // The refinement did not reach float64 accuracy: factorize A in
            // float64 and solve again from the saved right-hand side.
            factorize_fallback(stream);
            convert_matrix_kernel<double, double><<<grid, 256, 0, s>>>(n, m, b_copy, n, rhs.ptr, ldx);
            TENUON_GPU_CHECK(cudaGetLastError());
            check_cusolver(
                cusolverDnXgetrs(
                    handle_, params_, CUBLAS_OP_N, n, m, CUDA_R_64F, lu64_.data(), n,
                    ipiv64_.data(), CUDA_R_64F, rhs.ptr, ldx, const_cast<int*>(dev_info_.data())),
                "cusolverDnXgetrs");
        }
    } else {
        (void)rhs;
        (void)stream;
    }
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
    if (mixed_active_) {
        solve_mixed(rhs, stream);
        return;
    }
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
