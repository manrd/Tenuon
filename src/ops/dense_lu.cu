// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/dense_lu.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "gpu_preload.hpp"

#if defined(TENUON_ENABLE_CUSOLVER) && (TENUON_ENABLE_CUSOLVER != 0)
    #include <cstdint>
    #include <functional>
    #include <memory>
    #include <mutex>
    #include <unordered_map>
    #include <vector>
#endif

#if defined(TENUON_ENABLE_ROCSOLVER) && (TENUON_ENABLE_ROCSOLVER != 0)
    #include <cstdint>
    #include <functional>
    #include <memory>
    #include <mutex>
    #include <unordered_map>
    #include <vector>

    #include "tenuon/ops/dense_lu_blocked.cuh"
    #include "tenuon/ops/dense_lu_refine.cuh"
#endif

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

/// Accumulate partial absolute column sums per row chunk.
/// partial[k * n + j] holds the sum of |A(i, j)| over the rows of chunk k.
template <int BLOCK>
__global__ void __launch_bounds__(BLOCK) col_partial_kernel(
    std::int64_t n, const double* __restrict__ a, std::int64_t lda,
    double* __restrict__ partial, int chunk_rows) {
    __shared__ double sh[BLOCK];
    const std::int64_t j = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t k = static_cast<std::int64_t>(blockIdx.y);
    const std::int64_t i0 = k * chunk_rows;
    const std::int64_t i1 = (i0 + chunk_rows < n) ? (i0 + chunk_rows) : n;
    double sum = 0.0;
    for (std::int64_t i = i0 + threadIdx.x; i < i1; i += BLOCK) {
        sum += fabs(a[i + j * lda]);
    }
    sh[threadIdx.x] = sum;
    __syncthreads();
    for (int off = BLOCK / 2; off > 0; off >>= 1) {
        if (static_cast<int>(threadIdx.x) < off) {
            sh[threadIdx.x] += sh[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partial[k * n + j] = sh[0];
    }
}

/// Finish the infinity norm (block 0) and 1-norm (block 1) by summing chunk
/// partials in chunk order and taking the maximum. Deterministic.
template <int BLOCK>
__global__ void __launch_bounds__(BLOCK) finish_norms_kernel(
    std::int64_t n,
    const double* __restrict__ row_partial,
    const double* __restrict__ col_partial,
    int n_chunks,
    double* __restrict__ norms) {
    __shared__ double sh[BLOCK];
    const double* partial = (blockIdx.x == 0U) ? row_partial : col_partial;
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
        norms[blockIdx.x] = sh[0];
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

/// Transpose residual partial sums for (A^T x)(i, c) = sum_k A(k, i) * x(k, c).
/// Each block handles one output row i and one chunk of k, so threads read
/// consecutive rows of column i of A and columns of x (coalesced).
__global__ void __launch_bounds__(kResidualRows) residual_partial_trans_kernel(
    std::int64_t n, std::int64_t m, const double* __restrict__ a, std::int64_t lda,
    const double* __restrict__ x, std::int64_t ldx, double* __restrict__ part) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t kc = static_cast<std::int64_t>(blockIdx.y);
    const std::int64_t k0 = kc * kResidualChunk;
    const std::int64_t k1 = (k0 + kResidualChunk < n) ? (k0 + kResidualChunk) : n;
    __shared__ double sh[kResidualRows];
    for (std::int64_t c0 = 0; c0 < m; c0 += kResidualRhs) {
        const std::int64_t cb = (m - c0 < kResidualRhs) ? (m - c0) : kResidualRhs;
        double acc[kResidualRhs];
#pragma unroll
        for (int c = 0; c < kResidualRhs; ++c) {
            acc[c] = 0.0;
        }
        for (std::int64_t k = k0 + threadIdx.x; k < k1; k += kResidualRows) {
            const double av = a[k + i * lda];
#pragma unroll
            for (int c = 0; c < kResidualRhs; ++c) {
                if (c < cb) {
                    acc[c] += av * x[k + (c0 + c) * ldx];
                }
            }
        }
        // Unroll so acc[] stays in registers with zero local-memory spills.
#pragma unroll
        for (int c = 0; c < kResidualRhs; ++c) {
            if (c < cb) {
                sh[threadIdx.x] = acc[c];
                __syncthreads();
                for (int off = kResidualRows / 2; off > 0; off >>= 1) {
                    if (static_cast<int>(threadIdx.x) < off) {
                        sh[threadIdx.x] += sh[threadIdx.x + off];
                    }
                    __syncthreads();
                }
                if (threadIdx.x == 0) {
                    part[(kc * m + c0 + c) * n + i] = sh[0];
                }
                __syncthreads();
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
    try {
        check_cusolver(cusolverDnCreateParams(&params_), "cusolverDnCreateParams");
    } catch (...) {
        (void)cusolverDnDestroy(handle_);
        handle_ = nullptr;
        throw;
    }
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
      last_iters_(std::exchange(other.last_iters_, 0)),
      last_info_(std::exchange(other.last_info_, 0)),
      info_synced_(std::exchange(other.info_synced_, true)) {}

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
        last_info_ = std::exchange(other.last_info_, 0);
        info_synced_ = std::exchange(other.info_synced_, true);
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
    tenuon::core::MatrixView<Real> matrix,
    const tenuon::core::Stream& stream,
    bool check_singular,
    bool sync_info) {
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
    last_info_ = 0;
    info_synced_ = true;
    if constexpr (std::is_same_v<Real, double>) {
        if (mixed_requested_ && matrix.rows >= kMixedMinSize) {
            factorize_mixed(matrix, stream, check_singular, sync_info);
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
    // Slot 0 stores getrf info; slot 1 stores getrs info so solve() cannot clobber getrf info.
    dev_info_.resize(2U, stream);
    host_workspace_.resize(h_bytes);

    check_cusolver(
        cusolverDnXgetrf(
            handle_, params_, n, n, dt, matrix.ptr, lda, ipiv_.data(), dt,
            dev_workspace_.data(), d_bytes,
            h_bytes > 0U ? host_workspace_.data() : nullptr, h_bytes,
            dev_info_.data()),
        "cusolverDnXgetrf");

    if (sync_info) {
        int host_info = 0;
        dev_info_.copy_to_host(&host_info, 1U, stream);
        stream.synchronize();
        last_info_ = host_info;
        info_synced_ = true;
        if (host_info < 0) {
            throw std::invalid_argument(
                "DenseLU::factorize invalid cuSOLVER parameter at index " + std::to_string(-host_info));
        }
        if (host_info > 0 && check_singular) {
            throw std::runtime_error(
                "DenseLU::factorize singular matrix: zero pivot U(" +
                std::to_string(host_info) + "," + std::to_string(host_info) + ")");
        }
    } else {
        last_info_ = 0;
        info_synced_ = false;
    }

    lu_view_ = matrix;
    n_ = matrix.rows;
    factorized_ = true;
}

template <typename Real>
int DenseLU<Real>::sync_info(const tenuon::core::Stream& stream) const {
    tenuon::core::require_cuda_stream(stream, "DenseLU::sync_info");
    if (info_synced_ || dev_info_.size() == 0U) {
        return last_info_;
    }
    int host_info = 0;
    dev_info_.copy_to_host(&host_info, 1U, stream);
    stream.synchronize();
    last_info_ = host_info;
    info_synced_ = true;
    if constexpr (std::is_same_v<Real, double>) {
        if (mixed_active_ && !fallback_active_ && host_info > 0) {
            factorize_fallback(stream, /*check_singular=*/false);
        }
    }
    return last_info_;
}

template <typename Real>
void DenseLU<Real>::factorize_mixed(
    tenuon::core::MatrixView<Real> matrix,
    const tenuon::core::Stream& stream,
    bool check_singular,
    bool sync_info) {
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
        const std::size_t partial_elems = static_cast<std::size_t>(n_chunks) * static_cast<std::size_t>(n);

        low_.resize(nn, stream);
        work_.reserve(2U * partial_elems, stream);
        norms_.resize(2U, stream);
        flag_.resize(1U, stream);

        double* row_partial = work_.data();
        double* col_partial = work_.data() + partial_elems;

        // float32 copy of A plus ||A||_inf (norms_[0]) and ||A||_1 (norms_[1]).
        const dim3 row_grid(static_cast<unsigned>((n + 255) / 256), static_cast<unsigned>(n_chunks));
        convert_and_row_partial_kernel<<<row_grid, 256, 0, stream.native_handle()>>>(
            n, matrix.ptr, lda, low_.data(), row_partial, chunk_cols);
        TENUON_GPU_CHECK(cudaGetLastError());
        const dim3 col_grid(static_cast<unsigned>(n), static_cast<unsigned>(n_chunks));
        col_partial_kernel<256><<<col_grid, 256, 0, stream.native_handle()>>>(
            n, matrix.ptr, lda, col_partial, chunk_cols);
        TENUON_GPU_CHECK(cudaGetLastError());
        finish_norms_kernel<1024><<<2, 1024, 0, stream.native_handle()>>>(
            n, row_partial, col_partial, n_chunks, norms_.data());
        TENUON_GPU_CHECK(cudaGetLastError());

        std::size_t d_bytes = 0U;
        std::size_t h_bytes = 0U;
        check_cusolver(
            cusolverDnXgetrf_bufferSize(
                handle_, params_, n, n, CUDA_R_32F, low_.data(), n, CUDA_R_32F, &d_bytes, &h_bytes),
            "cusolverDnXgetrf_bufferSize");
        ipiv_.resize(static_cast<std::size_t>(n), stream);
        dev_workspace_.resize(d_bytes, stream);
        dev_info_.resize(2U, stream);
        host_workspace_.resize(h_bytes);
        check_cusolver(
            cusolverDnXgetrf(
                handle_, params_, n, n, CUDA_R_32F, low_.data(), n, ipiv_.data(), CUDA_R_32F,
                dev_workspace_.data(), d_bytes,
                h_bytes > 0U ? host_workspace_.data() : nullptr, h_bytes,
                dev_info_.data()),
            "cusolverDnXgetrf");

        lu_view_ = matrix;
        n_ = matrix.rows;
        mixed_active_ = true;

        if (!sync_info) {
            last_info_ = 0;
            info_synced_ = false;
            factorized_ = true;
            return;
        }

        int host_info = 0;
        dev_info_.copy_to_host(&host_info, 1U, stream);
        stream.synchronize();
        last_info_ = host_info;
        info_synced_ = true;
        if (host_info < 0) {
            throw std::invalid_argument(
                "DenseLU::factorize invalid cuSOLVER parameter at index " + std::to_string(-host_info));
        }
        if (host_info > 0) {
            // The float32 factor is singular (or the float32 copy overflowed).
            // Use the float64 LU instead. It throws when A is singular and check_singular is true.
            factorize_fallback(stream, check_singular);
        }
        factorized_ = true;
    } else {
        (void)matrix;
        (void)stream;
        (void)check_singular;
        (void)sync_info;
    }
}

template <typename Real>
void DenseLU<Real>::factorize_fallback(const tenuon::core::Stream& stream, bool check_singular) const {
    if constexpr (std::is_same_v<Real, double>) {
        check_cusolver(cusolverDnSetStream(handle_, stream.native_handle()), "cusolverDnSetStream");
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
        dev_info_.copy_to_host(&host_info, 1U, stream);
        stream.synchronize();
        last_info_ = host_info;
        info_synced_ = true;
        if (host_info < 0) {
            throw std::invalid_argument(
                "DenseLU::factorize invalid cuSOLVER parameter at index " + std::to_string(-host_info));
        }
        if (host_info > 0 && check_singular) {
            throw std::runtime_error(
                "DenseLU::factorize singular matrix: zero pivot U(" +
                std::to_string(host_info) + "," + std::to_string(host_info) + ")");
        }
        fallback_active_ = true;
    } else {
        (void)stream;
        (void)check_singular;
    }
}

template <typename Real>
void DenseLU<Real>::solve_mixed(
    tenuon::core::MatrixView<Real> rhs, const tenuon::core::Stream& stream, bool trans) const {
    if constexpr (std::is_same_v<Real, double>) {
        if (!info_synced_) {
            (void)sync_info(stream);
        }
        const std::int64_t n = static_cast<std::int64_t>(n_);
        const std::int64_t m = static_cast<std::int64_t>(rhs.cols);
        const std::int64_t ldx = static_cast<std::int64_t>(rhs.ld);
        const std::int64_t lda = static_cast<std::int64_t>(lu_view_.ld);
        const auto nm = static_cast<std::size_t>(n) * static_cast<std::size_t>(m);
        const cudaStream_t s = stream.native_handle();
        const cublasOperation_t op = trans ? CUBLAS_OP_T : CUBLAS_OP_N;
        int* solve_info = const_cast<int*>(dev_info_.data() + 1);

        if (fallback_active_) {
            last_iters_ = 0;
            check_cusolver(
                cusolverDnXgetrs(
                    handle_, params_, op, n, m, CUDA_R_64F, lu64_.data(), n,
                    ipiv64_.data(), CUDA_R_64F, rhs.ptr, ldx, solve_info),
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
        const dim3 res_grid = trans
            ? dim3(static_cast<unsigned>(n), static_cast<unsigned>(n_chunks))
            : dim3(static_cast<unsigned>((n + kResidualRows - 1) / kResidualRows),
                   static_cast<unsigned>(n_chunks));
        const double* norm_ptr = norms_.data() + (trans ? 1 : 0);
        const int grid = elementwise_grid(n * m);

        convert_matrix_kernel<double, double><<<grid, 256, 0, s>>>(n, m, rhs.ptr, ldx, b_copy, n);
        TENUON_GPU_CHECK(cudaGetLastError());
        // x0 = op(LU32) \ float(b).
        convert_matrix_kernel<double, float><<<grid, 256, 0, s>>>(n, m, rhs.ptr, ldx, low_rhs_.data(), n);
        TENUON_GPU_CHECK(cudaGetLastError());
        check_cusolver(
            cusolverDnXgetrs(
                handle_, params_, op, n, m, CUDA_R_32F, low_.data(), n,
                ipiv_.data(), CUDA_R_32F, low_rhs_.data(), n, solve_info),
            "cusolverDnXgetrs");
        convert_matrix_kernel<float, double><<<grid, 256, 0, s>>>(n, m, low_rhs_.data(), n, rhs.ptr, ldx);
        TENUON_GPU_CHECK(cudaGetLastError());

        const double scale =
            std::sqrt(static_cast<double>(n)) * std::numeric_limits<double>::epsilon();
        bool converged = false;
        int iters = 0;
        for (int it = 0; it <= kMaxRefineIterations; ++it) {
            // r = b - op(A) x in float64.
            if (trans) {
                residual_partial_trans_kernel<<<res_grid, kResidualRows, 0, s>>>(
                    n, m, lu_view_.ptr, lda, rhs.ptr, ldx, part);
            } else {
                residual_partial_kernel<<<res_grid, kResidualRows, 0, s>>>(
                    n, m, lu_view_.ptr, lda, rhs.ptr, ldx, part);
            }
            TENUON_GPU_CHECK(cudaGetLastError());
            residual_finish_kernel<<<grid, 256, 0, s>>>(n, m, n_chunks, part, b_copy, r);
            TENUON_GPU_CHECK(cudaGetLastError());
            refine_check_kernel<256><<<1, 256, 0, s>>>(
                n, m, r, n, rhs.ptr, ldx, norm_ptr, scale, flag_.data());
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
            // x += double(op(LU32) \ float(r)).
            convert_matrix_kernel<double, float><<<grid, 256, 0, s>>>(n, m, r, n, low_rhs_.data(), n);
            TENUON_GPU_CHECK(cudaGetLastError());
            check_cusolver(
                cusolverDnXgetrs(
                    handle_, params_, op, n, m, CUDA_R_32F, low_.data(), n,
                    ipiv_.data(), CUDA_R_32F, low_rhs_.data(), n, solve_info),
                "cusolverDnXgetrs");
            add_low_kernel<<<grid, 256, 0, s>>>(n, m, low_rhs_.data(), n, rhs.ptr, ldx);
            TENUON_GPU_CHECK(cudaGetLastError());
            iters = it + 1;
        }
        last_iters_ = iters;
        if (!converged) {
            // The refinement did not reach float64 accuracy: factorize A in
            // float64 and solve again from the saved right-hand side.
            factorize_fallback(stream, /*check_singular=*/true);
            convert_matrix_kernel<double, double><<<grid, 256, 0, s>>>(n, m, b_copy, n, rhs.ptr, ldx);
            TENUON_GPU_CHECK(cudaGetLastError());
            check_cusolver(
                cusolverDnXgetrs(
                    handle_, params_, op, n, m, CUDA_R_64F, lu64_.data(), n,
                    ipiv64_.data(), CUDA_R_64F, rhs.ptr, ldx, solve_info),
                "cusolverDnXgetrs");
        }
    } else {
        (void)rhs;
        (void)stream;
        (void)trans;
    }
}

template <typename Real>
void DenseLU<Real>::solve(
    tenuon::core::MatrixView<Real> rhs, const tenuon::core::Stream& stream, bool trans) const {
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
        solve_mixed(rhs, stream, trans);
        return;
    }
    const cudaDataType dt = cuda_data_type<Real>();
    const cublasOperation_t op = trans ? CUBLAS_OP_T : CUBLAS_OP_N;
    check_cusolver(
        cusolverDnXgetrs(
            handle_, params_, op,
            static_cast<std::int64_t>(n_),
            static_cast<std::int64_t>(rhs.cols),
            dt, lu_view_.ptr, static_cast<std::int64_t>(lu_view_.ld),
            ipiv_.data(),
            dt, rhs.ptr, static_cast<std::int64_t>(rhs.ld),
            const_cast<int*>(dev_info_.data() + 1)),
        "cusolverDnXgetrs");
}

namespace {

struct CusolverStreamKey {
    int device_id = 0;
    cudaStream_t stream = nullptr;

    bool operator==(const CusolverStreamKey& other) const noexcept {
        return device_id == other.device_id && stream == other.stream;
    }
};

struct CusolverStreamKeyHash {
    std::size_t operator()(const CusolverStreamKey& k) const noexcept {
        const std::size_t h1 = std::hash<int>{}(k.device_id);
        const std::size_t h2 =
            std::hash<std::uintptr_t>{}(reinterpret_cast<std::uintptr_t>(k.stream));
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6U) + (h1 >> 2U));
    }
};

struct CusolverBatchEntry {
    std::mutex mutex;
    cusolverDnHandle_t handle = nullptr;
    cusolverDnParams_t params = nullptr;
    std::vector<std::uint8_t> host_workspace;

    CusolverBatchEntry() {
        check_cusolver(cusolverDnCreate(&handle), "cusolverDnCreate");
        try {
            check_cusolver(cusolverDnCreateParams(&params), "cusolverDnCreateParams");
        } catch (...) {
            (void)cusolverDnDestroy(handle);
            handle = nullptr;
            throw;
        }
    }

    ~CusolverBatchEntry() noexcept {
        if (params != nullptr) {
            (void)cusolverDnDestroyParams(params);
        }
        if (handle != nullptr) {
            (void)cusolverDnDestroy(handle);
        }
    }

    CusolverBatchEntry(const CusolverBatchEntry&) = delete;
    CusolverBatchEntry& operator=(const CusolverBatchEntry&) = delete;
};

struct CusolverBatchCache {
    std::mutex map_mutex;
    std::unordered_map<CusolverStreamKey, std::unique_ptr<CusolverBatchEntry>, CusolverStreamKeyHash>
        entries;
};

CusolverBatchCache& cusolver_batch_cache() {
    // Immortal heap cache: handles must never be destroyed while async work may
    // still be in flight or during thread or process teardown.
    static auto* cache = new CusolverBatchCache();
    return *cache;
}

CusolverBatchEntry& get_cusolver_batch_entry(int device_id, cudaStream_t stream) {
    CusolverBatchCache& cache = cusolver_batch_cache();
    const CusolverStreamKey key{device_id, stream};
    std::lock_guard<std::mutex> lock(cache.map_mutex);
    auto& slot = cache.entries[key];
    if (!slot) {
        auto created = std::make_unique<CusolverBatchEntry>();
        check_cusolver(cusolverDnSetStream(created->handle, stream), "cusolverDnSetStream");
        slot = std::move(created);
    }
    return *slot;
}

}  // namespace

template <typename Real>
void dense_lu_batch_solve(
    tenuon::core::Index batch,
    tenuon::core::Index n,
    tenuon::core::Index nrhs,
    Real* matrices,
    Real* rhs,
    int* dev_info_out,
    const tenuon::core::Stream& stream,
    bool trans) {
    tenuon::core::require_cuda_stream(stream, "dense_lu_batch_solve");
    if (batch < 0 || n < 0 || nrhs < 0) {
        throw std::invalid_argument("dense_lu_batch_solve dimensions must be non-negative");
    }
    if (batch == 0 || n == 0 || nrhs == 0) {
        return;
    }
    if (matrices == nullptr || rhs == nullptr || dev_info_out == nullptr) {
        throw std::invalid_argument("dense_lu_batch_solve received a null device pointer");
    }

    int device_id = 0;
    TENUON_GPU_CHECK(cudaGetDevice(&device_id));
    CusolverBatchEntry& ctx = get_cusolver_batch_entry(device_id, stream.native_handle());
    std::lock_guard<std::mutex> entry_lock(ctx.mutex);

    const std::int64_t n64 = static_cast<std::int64_t>(n);
    const std::int64_t nrhs64 = static_cast<std::int64_t>(nrhs);
    const std::size_t mat_stride = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    const std::size_t rhs_stride = static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs);
    const cudaDataType dt = cuda_data_type<Real>();
    const cublasOperation_t op = trans ? CUBLAS_OP_T : CUBLAS_OP_N;

    std::size_t d_bytes = 0U;
    std::size_t h_bytes = 0U;
    check_cusolver(
        cusolverDnXgetrf_bufferSize(
            ctx.handle, ctx.params, n64, n64, dt, matrices, n64, dt, &d_bytes, &h_bytes),
        "cusolverDnXgetrf_bufferSize");

    tenuon::core::DeviceBuffer<std::int64_t> ipiv(
        static_cast<std::size_t>(n), stream, tenuon::core::Backend::Cuda);
    tenuon::core::DeviceBuffer<std::uint8_t> dev_workspace(
        d_bytes, stream, tenuon::core::Backend::Cuda);
    tenuon::core::DeviceBuffer<int> dev_solve_info(
        1U, stream, tenuon::core::Backend::Cuda);
    if (h_bytes > ctx.host_workspace.size()) {
        ctx.host_workspace.resize(h_bytes);
    }
    void* host_ptr = h_bytes > 0U ? ctx.host_workspace.data() : nullptr;

    for (tenuon::core::Index k = 0; k < batch; ++k) {
        Real* a_k = matrices + static_cast<std::size_t>(k) * mat_stride;
        Real* b_k = rhs + static_cast<std::size_t>(k) * rhs_stride;
        check_cusolver(
            cusolverDnXgetrf(
                ctx.handle, ctx.params, n64, n64, dt, a_k, n64, ipiv.data(), dt,
                dev_workspace.data(), d_bytes, host_ptr, h_bytes, dev_info_out + k),
            "cusolverDnXgetrf");
        check_cusolver(
            cusolverDnXgetrs(
                ctx.handle, ctx.params, op, n64, nrhs64, dt, a_k, n64,
                ipiv.data(), dt, b_k, n64, dev_solve_info.data()),
            "cusolverDnXgetrs");
    }

    dev_solve_info.clear_and_free(stream);
    dev_workspace.clear_and_free(stream);
    ipiv.clear_and_free(stream);
}

#elif defined(TENUON_ENABLE_ROCSOLVER) && (TENUON_ENABLE_ROCSOLVER != 0)

namespace {

using tenuon::core::Backend;
using tenuon::core::DeviceBuffer;
using tenuon::core::Index;
using tenuon::core::Stream;

// Mixed-precision limits. Below kMixedMinRows a float64 LU needs less time than a float32 LU
// and the refinement, so it is used instead.
constexpr int kMaxRefineIterations = 10;
constexpr Index kMixedMinRows = 128;

// Random matrices of this size usually need three iterations.
constexpr Index kManyIterationsRows = 256;

// Words of the pinned host memory of one solver: the status code of the factorization, the
// outcome of the refinement and its number of iterations.
constexpr int kHostRefine = 1;

/// Leading dimension of a private copy of a matrix: each column starts at a cache line.
template <typename Real>
constexpr Index copy_stride(Index n) noexcept {
    constexpr Index line = static_cast<Index>(tenuon::core::kAlignmentBytes / sizeof(Real));
    return ((n + line - 1) / line) * line;
}

inline void check_rocblas(rocblas_status status, const char* call) {
    if (status != rocblas_status_success) {
        throw std::runtime_error(
            std::string("rocSOLVER/rocBLAS error (") + call + "): code " +
            std::to_string(static_cast<int>(status)));
    }
}

/// Library handle for the stream. The first call creates the handle.
inline rocblas_handle library_handle(rocblas_handle& handle, const Stream& stream) {
    if (handle == nullptr) {
        check_rocblas(rocblas_create_handle(&handle), "rocblas_create_handle");
    }
    check_rocblas(rocblas_set_stream(handle, stream.native_handle()), "rocblas_set_stream");
    return handle;
}

// Status words in pinned host memory. An allocation needs much more time than a short
// kernel, so released words stay in a list for the next object.
struct HostInfoCache {
    std::mutex mutex;
    std::vector<int*> free_words;
};

HostInfoCache& host_info_cache() {
    // The cache has no destructor call at exit, because the runtime can stop before it.
    static HostInfoCache* const cache = new HostInfoCache();
    return *cache;
}

int* acquire_host_info() {
    HostInfoCache& cache = host_info_cache();
    {
        const std::lock_guard<std::mutex> lock(cache.mutex);
        if (!cache.free_words.empty()) {
            int* const word = cache.free_words.back();
            cache.free_words.pop_back();
            return word;
        }
    }
    void* word = nullptr;
    TENUON_GPU_CHECK(hipHostMalloc(&word, tenuon::core::kAlignmentBytes, hipHostMallocDefault));
    return static_cast<int*>(word);
}

/// Release a status word. The GPU can still write to a word that no caller waited for, so
/// only the runtime can free such a word.
void release_host_info(int* word, bool gpu_is_done) noexcept {
    if (word == nullptr) {
        return;
    }
    if (gpu_is_done) {
        try {
            HostInfoCache& cache = host_info_cache();
            const std::lock_guard<std::mutex> lock(cache.mutex);
            cache.free_words.push_back(word);
            return;
        } catch (...) {
            // Free the word below.
        }
    }
    (void)hipHostFree(word);
}

/// Wait on the host for the work of the default stream if `stream` depends on it. The
/// kernels of a blocking stream wait for the default stream on the GPU, and that wait
/// between two queues can need more time than a small factorization. The callers wait for
/// the result of the factorization in all cases.
void finish_default_stream(const Stream& stream) {
    unsigned int flags = hipStreamNonBlocking;
    TENUON_GPU_CHECK(hipStreamGetFlags(stream.native_handle(), &flags));
    if ((flags & hipStreamNonBlocking) == 0U && hipStreamQuery(nullptr) == hipErrorNotReady) {
        TENUON_GPU_CHECK(hipStreamSynchronize(nullptr));
    }
}

/// True if the kernels of dense_lu_blocked.cuh support the size of the matrix.
template <typename Real>
bool uses_blocked_kernels(Index n, Index ld) noexcept {
    return n <= detail::kLuMaxRows<Real> && ld <= detail::kLuMaxStride;
}

/// Launch result -= left * right for all systems of a batch, see lu_factorize_blocked.
template <typename Real>
void launch_multiply(
    rocblas_handle handle, int m, int k, const Real* left, const Real* right, Real* result, Index ld,
    const detail::LuBatch& batch) {
    const Real minus_one = Real(-1);
    const Real one = Real(1);
    constexpr rocblas_operation none = rocblas_operation_none;
    if constexpr (std::is_same_v<Real, float>) {
        check_rocblas(
            rocblas_sgemm_strided_batched(
                handle, none, none, m, m, k, &minus_one, left, ld, batch.matrix, right, ld, batch.matrix, &one,
                result, ld, batch.matrix, batch.count),
            "rocblas_sgemm_strided_batched");
    } else {
        check_rocblas(
            rocblas_dgemm_strided_batched(
                handle, none, none, m, m, k, &minus_one, left, ld, batch.matrix, right, ld, batch.matrix, &one,
                result, ld, batch.matrix, batch.count),
            "rocblas_dgemm_strided_batched");
    }
}

/// Launch the blocked factorization of a batch. Only large systems need the library handle.
template <typename Real>
void factorize_blocked(
    rocblas_handle& handle, Real* a, Index ld, Index n, int* ipiv, int* work, int* info_out, const Stream& stream,
    const detail::LuBatch& batch = {}) {
    const rocblas_handle h = (n > detail::kLuInnerRows<Real>) ? library_handle(handle, stream) : nullptr;
    const auto multiply = [&](int m, int k, const Real* left, const Real* right, Real* result) {
        launch_multiply<Real>(h, m, k, left, right, result, ld, batch);
    };
    detail::lu_factorize_blocked<Real>(a, ld, n, ipiv, work, info_out, multiply, stream, batch);
}

/// LU factorization of the n x n matrix a in place. ipiv receives the one-based row
/// interchanges. `work` keeps the data that solve_factored needs. The GPU writes the status
/// code to host_info.
template <typename Real>
void factorize_in_place(
    rocblas_handle& handle, Real* a, Index ld, Index n, DeviceBuffer<rocblas_int>& ipiv,
    DeviceBuffer<std::uint8_t>& work, int* host_info, const Stream& stream) {
    ipiv.resize(static_cast<std::size_t>(n), stream);
    if (uses_blocked_kernels<Real>(n, ld)) {
        work.resize(detail::lu_workspace_ints(n) * sizeof(int), stream);
        factorize_blocked<Real>(
            handle, a, ld, n, ipiv.data(), reinterpret_cast<int*>(work.data()), host_info, stream);
        return;
    }
    const rocblas_handle h = library_handle(handle, stream);
    work.resize(sizeof(rocblas_int), stream);
    auto* const info = reinterpret_cast<rocblas_int*>(work.data());
    if constexpr (std::is_same_v<Real, float>) {
        check_rocblas(rocsolver_sgetrf(h, n, n, a, ld, ipiv.data(), info), "rocsolver_sgetrf");
    } else {
        check_rocblas(rocsolver_dgetrf(h, n, n, a, ld, ipiv.data(), info), "rocsolver_dgetrf");
    }
    TENUON_GPU_CHECK(
        hipMemcpyAsync(host_info, info, sizeof(int), hipMemcpyDeviceToHost, stream.native_handle()));
}

/// Solve op(A) X = B in place with the result of factorize_in_place.
template <typename Real>
void solve_factored(
    rocblas_handle& handle, Real* a, Index ld, Index n, const DeviceBuffer<rocblas_int>& ipiv,
    const DeviceBuffer<std::uint8_t>& work, Real* b, Index ldb, Index nrhs, bool trans, const Stream& stream) {
    if (uses_blocked_kernels<Real>(n, ld)) {
        detail::lu_solve_blocked<Real>(
            a, ld, n, reinterpret_cast<const int*>(work.data()), b, ldb, nrhs, trans, stream);
        return;
    }
    const rocblas_handle h = library_handle(handle, stream);
    const rocblas_operation op = trans ? rocblas_operation_transpose : rocblas_operation_none;
    if constexpr (std::is_same_v<Real, float>) {
        check_rocblas(rocsolver_sgetrs(h, op, n, nrhs, a, ld, ipiv.data(), b, ldb), "rocsolver_sgetrs");
    } else {
        check_rocblas(rocsolver_dgetrs(h, op, n, nrhs, a, ld, ipiv.data(), b, ldb), "rocsolver_dgetrs");
    }
}

/// Throw the exceptions of DenseLU::factorize for a status code.
void check_factorization_info(int info, bool check_singular) {
    if (info < 0) {
        throw std::invalid_argument(
            "DenseLU::factorize invalid rocSOLVER parameter at index " + std::to_string(-info));
    }
    if (info > 0 && check_singular) {
        throw std::runtime_error(
            "DenseLU::factorize singular matrix: zero pivot U(" + std::to_string(info) + "," +
            std::to_string(info) + ")");
    }
}

}  // namespace

template <typename Real>
DenseLU<Real>::DenseLU()
    : host_info_(acquire_host_info()),
      ipiv_(Backend::Rocm),
      low_(Backend::Rocm),
      low_rhs_(Backend::Rocm),
      work_(Backend::Rocm),
      state_(Backend::Rocm),
      lu64_(Backend::Rocm),
      ipiv64_(Backend::Rocm),
      work_lu64_(Backend::Rocm),
      dev_workspace_(Backend::Rocm),
      dev_info_(Backend::Rocm) {}

template <typename Real>
DenseLU<Real>::~DenseLU() noexcept {
    release();
}

template <typename Real>
DenseLU<Real>::DenseLU(DenseLU&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)),
      params_(std::exchange(other.params_, nullptr)),
      host_info_(std::exchange(other.host_info_, nullptr)),
      ipiv_(std::move(other.ipiv_)),
      low_(std::move(other.low_)),
      low_rhs_(std::move(other.low_rhs_)),
      work_(std::move(other.work_)),
      state_(std::move(other.state_)),
      norm_known_{other.norm_known_[0], other.norm_known_[1]},
      lu64_(std::move(other.lu64_)),
      ipiv64_(std::move(other.ipiv64_)),
      work_lu64_(std::move(other.work_lu64_)),
      lu_view_(other.lu_view_),
      dev_workspace_(std::move(other.dev_workspace_)),
      dev_info_(std::move(other.dev_info_)),
      host_workspace_(std::move(other.host_workspace_)),
      n_(std::exchange(other.n_, 0)),
      factorized_(std::exchange(other.factorized_, false)),
      mixed_requested_(other.mixed_requested_),
      mixed_active_(std::exchange(other.mixed_active_, false)),
      fallback_active_(std::exchange(other.fallback_active_, false)),
      last_iters_(std::exchange(other.last_iters_, 0)),
      last_info_(std::exchange(other.last_info_, 0)),
      info_synced_(std::exchange(other.info_synced_, true)) {}

template <typename Real>
DenseLU<Real>& DenseLU<Real>::operator=(DenseLU&& other) noexcept {
    if (this != &other) {
        release();
        handle_ = std::exchange(other.handle_, nullptr);
        params_ = std::exchange(other.params_, nullptr);
        host_info_ = std::exchange(other.host_info_, nullptr);
        ipiv_ = std::move(other.ipiv_);
        low_ = std::move(other.low_);
        low_rhs_ = std::move(other.low_rhs_);
        work_ = std::move(other.work_);
        state_ = std::move(other.state_);
        norm_known_[0] = other.norm_known_[0];
        norm_known_[1] = other.norm_known_[1];
        lu64_ = std::move(other.lu64_);
        ipiv64_ = std::move(other.ipiv64_);
        work_lu64_ = std::move(other.work_lu64_);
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
        last_info_ = std::exchange(other.last_info_, 0);
        info_synced_ = std::exchange(other.info_synced_, true);
    }
    return *this;
}

template <typename Real>
void DenseLU<Real>::release() noexcept {
    if (handle_ != nullptr) {
        (void)rocblas_destroy_handle(handle_);
        handle_ = nullptr;
    }
    release_host_info(std::exchange(host_info_, nullptr), info_synced_);
}

template <typename Real>
void DenseLU<Real>::factorize(
    tenuon::core::MatrixView<Real> matrix,
    const tenuon::core::Stream& stream,
    bool check_singular,
    bool sync_info) {
    tenuon::core::require_rocm_stream(stream, "DenseLU::factorize");
    if (matrix.layout != tenuon::core::Layout::ColMajor) {
        throw std::invalid_argument("DenseLU::factorize requires a ColMajor matrix");
    }
    if (matrix.rows != matrix.cols || matrix.rows <= 0) {
        throw std::invalid_argument("DenseLU::factorize requires a non-empty square matrix");
    }
    if (matrix.ld < matrix.rows) {
        throw std::invalid_argument("DenseLU::factorize requires a leading dimension of at least the row count");
    }
    factorized_ = false;
    mixed_active_ = false;
    fallback_active_ = false;
    last_iters_ = 0;
    last_info_ = 0;
    if (host_info_ == nullptr) {
        host_info_ = acquire_host_info();  // The object was moved from.
    }

    if (sync_info) {
        finish_default_stream(stream);
    }
    // The GPU writes to the status word until a caller waits for the stream.
    info_synced_ = false;
    if constexpr (std::is_same_v<Real, double>) {
        if (mixed_requested_ && matrix.rows >= kMixedMinRows) {
            factorize_mixed(matrix, stream, check_singular, sync_info);
            return;
        }
    }
    factorize_in_place<Real>(
        handle_, matrix.ptr, matrix.ld, matrix.rows, ipiv_, dev_workspace_, host_info_, stream);
    if (sync_info) {
        stream.synchronize();
        last_info_ = *host_info_;
        info_synced_ = true;
        check_factorization_info(last_info_, check_singular);
    }

    lu_view_ = matrix;
    n_ = matrix.rows;
    factorized_ = true;
}

template <typename Real>
int DenseLU<Real>::sync_info(const tenuon::core::Stream& stream) const {
    tenuon::core::require_rocm_stream(stream, "DenseLU::sync_info");
    if (info_synced_) {
        return last_info_;
    }
    stream.synchronize();
    last_info_ = *host_info_;
    info_synced_ = true;
    if constexpr (std::is_same_v<Real, double>) {
        if (mixed_active_ && !fallback_active_ && last_info_ > 0) {
            factorize_fallback(stream, /*check_singular=*/false);
        }
    }
    return last_info_;
}

template <typename Real>
void DenseLU<Real>::factorize_mixed(
    tenuon::core::MatrixView<Real> matrix,
    const tenuon::core::Stream& stream,
    bool check_singular,
    bool sync_info) {
    if constexpr (std::is_same_v<Real, double>) {
        const Index n = matrix.rows;
        const Index ld = copy_stride<float>(n);
        low_.resize(static_cast<std::size_t>(ld) * static_cast<std::size_t>(n), stream);
        detail::lu_to_float(n, matrix.ptr, matrix.ld, low_.data(), ld, stream);
        factorize_in_place<float>(handle_, low_.data(), ld, n, ipiv_, dev_workspace_, host_info_, stream);

        lu_view_ = matrix;
        n_ = n;
        mixed_active_ = true;
        norm_known_[0] = false;
        norm_known_[1] = false;
        if (sync_info) {
            stream.synchronize();
            last_info_ = *host_info_;
            info_synced_ = true;
            check_factorization_info(last_info_, /*check_singular=*/false);
            if (last_info_ > 0) {
                // The float32 factor is singular (or the float32 copy overflowed).
                // Use the float64 LU instead. It throws when A is singular and check_singular is true.
                factorize_fallback(stream, check_singular);
            }
        }
        factorized_ = true;
    } else {
        (void)matrix;
        (void)stream;
        (void)check_singular;
        (void)sync_info;
    }
}

template <typename Real>
void DenseLU<Real>::factorize_fallback(const tenuon::core::Stream& stream, bool check_singular) const {
    if constexpr (std::is_same_v<Real, double>) {
        const Index ld = copy_stride<double>(n_);
        lu64_.resize(static_cast<std::size_t>(ld) * static_cast<std::size_t>(n_), stream);
        detail::lu_copy(n_, n_, lu_view_.ptr, lu_view_.ld, lu64_.data(), ld, stream);
        info_synced_ = false;
        factorize_in_place<double>(handle_, lu64_.data(), ld, n_, ipiv64_, work_lu64_, host_info_, stream);
        stream.synchronize();
        last_info_ = *host_info_;
        info_synced_ = true;
        check_factorization_info(last_info_, check_singular);
        fallback_active_ = true;
    } else {
        (void)stream;
        (void)check_singular;
    }
}

template <typename Real>
void DenseLU<Real>::solve_mixed(
    tenuon::core::MatrixView<Real> rhs, const tenuon::core::Stream& stream, bool trans) const {
    if constexpr (std::is_same_v<Real, double>) {
        if (!info_synced_) {
            (void)sync_info(stream);
        }
        const Index n = n_;
        const Index nrhs = rhs.cols;
        const auto direct_solve = [&] {
            solve_factored<double>(
                handle_, lu64_.data(), copy_stride<double>(n), n, ipiv64_, work_lu64_, rhs.ptr, rhs.ld, nrhs,
                trans, stream);
        };
        if (fallback_active_) {
            last_iters_ = 0;
            direct_solve();
            return;
        }

        finish_default_stream(stream);
        const auto elements = static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs);
        const std::size_t state_words = detail::lu_refine_state_words(nrhs);
        if (state_words > state_.capacity()) {
            state_.clear_and_free(stream);  // The new buffer does not contain the norms.
            norm_known_[0] = false;
            norm_known_[1] = false;
        }
        state_.resize(state_words, stream);
        work_.resize(elements, stream);
        low_rhs_.resize(elements, stream);
        double* const saved = work_.data();
        float* const low = low_rhs_.data();
        unsigned long long* const state = state_.data();
        const Index ld = copy_stride<float>(n);
        const cudaStream_t s = stream.native_handle();
        const auto columns = static_cast<unsigned int>(nrhs);
        const bool blocked = uses_blocked_kernels<float>(n, ld);
        const auto* const perm = reinterpret_cast<const int*>(dev_workspace_.data());
        const bool with_norm = !norm_known_[trans ? 1 : 0];
        const double limit = std::sqrt(static_cast<double>(n)) * std::numeric_limits<double>::epsilon();

        // x = op(LU32) \ float(b) or x += op(LU32) \ float(r).
        const auto solve_step = [&](bool first) {
            if (blocked && first) {
                if (trans) {
                    detail::lu_refine_start_kernel<true, float><<<columns, detail::kLuThreads, 0, s>>>(
                        n, low_.data(), ld, perm, rhs.ptr, rhs.ld, saved, state, with_norm);
                } else {
                    detail::lu_refine_start_kernel<false, float><<<columns, detail::kLuThreads, 0, s>>>(
                        n, low_.data(), ld, perm, rhs.ptr, rhs.ld, saved, state, with_norm);
                }
                TENUON_GPU_CHECK(cudaGetLastError());
                return;
            }
            if (blocked) {
                if (trans) {
                    detail::lu_refine_correct_kernel<true, float><<<columns, detail::kLuThreads, 0, s>>>(
                        n, low_.data(), ld, perm, low, rhs.ptr, rhs.ld, state);
                } else {
                    detail::lu_refine_correct_kernel<false, float><<<columns, detail::kLuThreads, 0, s>>>(
                        n, low_.data(), ld, perm, low, rhs.ptr, rhs.ld, state);
                }
                TENUON_GPU_CHECK(cudaGetLastError());
                return;
            }
            if (first) {
                detail::lu_refine_begin_kernel<float><<<columns, detail::kLuThreads, 0, s>>>(
                    n, rhs.ptr, rhs.ld, saved, low, state, with_norm, trans);
                TENUON_GPU_CHECK(cudaGetLastError());
            }
            // The factors are not const for the library, but it does not change them.
            solve_factored<float>(
                handle_, const_cast<float*>(low_.data()), ld, n, ipiv_, dev_workspace_, low, n, nrhs, trans, stream);
            detail::lu_refine_add_kernel<float><<<columns, detail::kLuThreads, 0, s>>>(
                n, low, rhs.ptr, rhs.ld, state, first);
            TENUON_GPU_CHECK(cudaGetLastError());
        };
        const auto residual_step = [&](int iteration) {
            detail::lu_refine_residual(
                n, nrhs, lu_view_.ptr, lu_view_.ld, saved, rhs.ptr, rhs.ld, low, state, with_norm && iteration == 0,
                limit, iteration, host_info_ + kHostRefine, trans, stream);
        };

        volatile int* const outcome = host_info_ + kHostRefine;
        outcome[0] = detail::kLuRefineContinue;
        solve_step(true);
        residual_step(0);
        norm_known_[trans ? 1 : 0] = true;
        // Two or three iterations are usual. The kernels of an unnecessary iteration return at
        // once, but the library functions always do all their work.
        int iteration = 0;
        int next_wait = blocked ? ((n < kManyIterationsRows) ? 2 : 3) : 1;
        for (;;) {
            while (iteration < next_wait) {
                solve_step(false);
                residual_step(++iteration);
            }
            stream.synchronize();
            if (outcome[0] != detail::kLuRefineContinue) {
                iteration = outcome[1];
                break;
            }
            if (iteration == kMaxRefineIterations) {
                break;
            }
            next_wait = iteration + 1;
        }
        last_iters_ = iteration;
        if (outcome[0] != detail::kLuRefineConverged) {
            // The refinement did not reach float64 accuracy: factorize A in
            // float64 and solve again from the saved right-hand side.
            factorize_fallback(stream, /*check_singular=*/true);
            detail::lu_copy(n, nrhs, saved, n, rhs.ptr, rhs.ld, stream);
            direct_solve();
        }
    } else {
        (void)rhs;
        (void)stream;
        (void)trans;
    }
}

template <typename Real>
void DenseLU<Real>::solve(
    tenuon::core::MatrixView<Real> rhs, const tenuon::core::Stream& stream, bool trans) const {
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
    if (rhs.ld < rhs.rows) {
        throw std::invalid_argument("DenseLU::solve requires a leading dimension of at least the row count");
    }
    if (mixed_active_) {
        solve_mixed(rhs, stream, trans);
        return;
    }
    solve_factored<Real>(
        handle_, lu_view_.ptr, lu_view_.ld, n_, ipiv_, dev_workspace_, rhs.ptr, rhs.ld, rhs.cols, trans, stream);
}

template <typename Real>
void dense_lu_batch_solve(
    tenuon::core::Index batch,
    tenuon::core::Index n,
    tenuon::core::Index nrhs,
    Real* matrices,
    Real* rhs,
    int* dev_info_out,
    const tenuon::core::Stream& stream,
    bool trans) {
    tenuon::core::require_rocm_stream(stream, "dense_lu_batch_solve");
    if (batch < 0 || n < 0 || nrhs < 0) {
        throw std::invalid_argument("dense_lu_batch_solve dimensions must be non-negative");
    }
    if (batch == 0 || n == 0 || nrhs == 0) {
        return;
    }
    if (matrices == nullptr || rhs == nullptr || dev_info_out == nullptr) {
        throw std::invalid_argument("dense_lu_batch_solve received a null device pointer");
    }

    struct RocblasStreamKey {
        int device_id = 0;
        hipStream_t stream = nullptr;

        bool operator==(const RocblasStreamKey& other) const noexcept {
            return device_id == other.device_id && stream == other.stream;
        }
    };

    struct RocblasStreamKeyHash {
        std::size_t operator()(const RocblasStreamKey& k) const noexcept {
            const std::size_t h1 = std::hash<int>{}(k.device_id);
            const std::size_t h2 =
                std::hash<std::uintptr_t>{}(reinterpret_cast<std::uintptr_t>(k.stream));
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6U) + (h1 >> 2U));
        }
    };

    struct RocblasBatchEntry {
        std::mutex mutex;
        rocblas_handle handle = nullptr;
    };

    struct RocblasBatchCache {
        std::mutex map_mutex;
        std::unordered_map<RocblasStreamKey, std::unique_ptr<RocblasBatchEntry>, RocblasStreamKeyHash>
            entries;
    };

    // Immortal heap cache: handles must never be destroyed while async work may
    // still be in flight or during thread or process teardown.
    static auto* cache = new RocblasBatchCache();
    int device_id = 0;
    TENUON_GPU_CHECK(hipGetDevice(&device_id));
    RocblasBatchEntry* context_ptr = nullptr;
    {
        std::lock_guard<std::mutex> map_lock(cache->map_mutex);
        auto& slot = cache->entries[RocblasStreamKey{device_id, stream.native_handle()}];
        if (!slot) {
            slot = std::make_unique<RocblasBatchEntry>();
        }
        context_ptr = slot.get();
    }
    RocblasBatchEntry& context = *context_ptr;
    std::lock_guard<std::mutex> entry_lock(context.mutex);
    detail::LuBatch layout;
    layout.count = static_cast<int>(batch);
    layout.matrix = static_cast<long long>(n) * n;
    layout.rhs = static_cast<long long>(n) * nrhs;
    const auto pivots = static_cast<std::size_t>(batch) * static_cast<std::size_t>(n);
    if (uses_blocked_kernels<Real>(n, n)) {
        const std::size_t ints = detail::lu_workspace_ints(n);
        layout.work = static_cast<long long>(ints);
        DeviceBuffer<int> work(static_cast<std::size_t>(batch) * ints + pivots, stream, Backend::Rocm);
        int* const ipiv = work.data() + static_cast<std::size_t>(batch) * ints;
        factorize_blocked<Real>(
            context.handle, matrices, n, n, ipiv, work.data(), dev_info_out, stream, layout);
        detail::lu_solve_blocked<Real>(matrices, n, n, work.data(), rhs, n, nrhs, trans, stream, layout);
        work.clear_and_free(stream);
        return;
    }

    // Large systems use the batched library functions.
    const rocblas_handle h = library_handle(context.handle, stream);
    const rocblas_operation op = trans ? rocblas_operation_transpose : rocblas_operation_none;
    DeviceBuffer<rocblas_int> ipiv(pivots, stream, Backend::Rocm);
    if constexpr (std::is_same_v<Real, float>) {
        check_rocblas(
            rocsolver_sgetrf_strided_batched(
                h, n, n, matrices, n, layout.matrix, ipiv.data(), n, dev_info_out, layout.count),
            "rocsolver_sgetrf_strided_batched");
        check_rocblas(
            rocsolver_sgetrs_strided_batched(
                h, op, n, nrhs, matrices, n, layout.matrix, ipiv.data(), n, rhs, n, layout.rhs, layout.count),
            "rocsolver_sgetrs_strided_batched");
    } else {
        check_rocblas(
            rocsolver_dgetrf_strided_batched(
                h, n, n, matrices, n, layout.matrix, ipiv.data(), n, dev_info_out, layout.count),
            "rocsolver_dgetrf_strided_batched");
        check_rocblas(
            rocsolver_dgetrs_strided_batched(
                h, op, n, nrhs, matrices, n, layout.matrix, ipiv.data(), n, rhs, n, layout.rhs, layout.count),
            "rocsolver_dgetrs_strided_batched");
    }
    ipiv.clear_and_free(stream);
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
    tenuon::core::MatrixView<Real> /*matrix*/,
    const tenuon::core::Stream& /*stream*/,
    bool /*check_singular*/,
    bool /*sync_info*/) {
    throw std::runtime_error(
        "DenseLU requires TENUON_ENABLE_CUSOLVER=ON with CUDA or TENUON_ENABLE_ROCSOLVER=ON with ROCm");
}

template <typename Real>
int DenseLU<Real>::sync_info(const tenuon::core::Stream& /*stream*/) const {
    throw std::runtime_error(
        "DenseLU requires TENUON_ENABLE_CUSOLVER=ON with CUDA or TENUON_ENABLE_ROCSOLVER=ON with ROCm");
}

template <typename Real>
void DenseLU<Real>::solve(
    tenuon::core::MatrixView<Real> /*rhs*/,
    const tenuon::core::Stream& /*stream*/,
    bool /*trans*/) const {
    throw std::runtime_error(
        "DenseLU requires TENUON_ENABLE_CUSOLVER=ON with CUDA or TENUON_ENABLE_ROCSOLVER=ON with ROCm");
}

template <typename Real>
void dense_lu_batch_solve(
    tenuon::core::Index /*batch*/,
    tenuon::core::Index /*n*/,
    tenuon::core::Index /*nrhs*/,
    Real* /*matrices*/,
    Real* /*rhs*/,
    int* /*dev_info_out*/,
    const tenuon::core::Stream& /*stream*/,
    bool /*trans*/) {
    throw std::runtime_error(
        "dense_lu_batch_solve requires TENUON_ENABLE_CUSOLVER=ON with CUDA or TENUON_ENABLE_ROCSOLVER=ON with ROCm");
}

#endif

#if TENUON_ROCM_ENABLED && defined(TENUON_ENABLE_ROCSOLVER) && (TENUON_ENABLE_ROCSOLVER != 0)
namespace {
__global__ void dense_lu_preload_kernel() {}
}  // namespace

/// Load the code object of this file, see gpu_preload.hpp. The first allocation of pinned host
/// memory in a process needs about 0.5 ms, and later small allocations need a few microseconds.
/// Make the first allocation here, and keep the memory in the list of status words. The preload
/// of the memory pool gives the device memory.
void gpu_preload_dense_lu(const tenuon::core::Stream& stream) {
    dense_lu_preload_kernel<<<1, 1, 0, stream.native_handle()>>>();
    TENUON_GPU_CHECK(cudaGetLastError());
    release_host_info(acquire_host_info(), /*gpu_is_done=*/true);
}
#else
TENUON_DEFINE_GPU_PRELOAD(dense_lu)
#endif

template class DenseLU<float>;
template class DenseLU<double>;

template void dense_lu_batch_solve<float>(
    tenuon::core::Index, tenuon::core::Index, tenuon::core::Index,
    float*, float*, int*, const tenuon::core::Stream&, bool);
template void dense_lu_batch_solve<double>(
    tenuon::core::Index, tenuon::core::Index, tenuon::core::Index,
    double*, double*, int*, const tenuon::core::Stream&, bool);

}  // namespace tenuon::ops
