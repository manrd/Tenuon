// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Iterative refinement for a dense float64 system with a float32 LU factorization on the GPU.
//
// One iteration computes the residual r = b - op(A) x in float64, solves op(A) d = r with the
// float32 factors and adds d to x. For each right-hand side c, the backward error is
//     e(c) = max_i |r(i, c)| / (||op(A)||_inf * max_i |x(i, c)|).
// The refinement of a right-hand side is complete if the last correction was small,
//     max_i |d(i, c)| <= sqrt(eps) * max_i |x(i, c)|,
// and if one of these conditions is true:
//   - e(c) <= eps / 2. The rounding of the exact solution to float64 can cause this error.
//   - e(c) <= sqrt(n) * eps, and the last iteration did not divide the residual by two or
//     more. Then x has the best accuracy that float64 residuals permit.
// The limit sqrt(n) * eps alone is a usual test, but it stops too early: one more iteration
// often makes the error of x smaller by some powers of ten. The test of the correction finds
// matrices that are nearly singular in float32. Their residual can be small although x has no
// correct digit, but the corrections do not become smaller.
// The GPU does the test. A state word on the device stops the kernels of later iterations, so
// the host can start the usual number of iterations at once and waits for the GPU one time.
//
// References:
//   - J. Langou et al., "Exploiting the performance of 32 bit floating point arithmetic in
//     obtaining 64 bit accuracy", SC 2006.
//   - N. J. Higham, "Accuracy and Stability of Numerical Algorithms", 2nd ed., SIAM, 2002,
//     chapter 12 (iterative refinement).
//   - J. Demmel et al., "Error bounds from extra-precise iterative refinement", ACM
//     Transactions on Mathematical Software 32(2), 2006 (tests of the corrections).

#include <cstddef>
#include <limits>

#include "tenuon/core/config.hpp"
#include "tenuon/core/gpu_compat.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/ops/dense_lu_blocked.cuh"

namespace tenuon::ops::detail {

/// Outcome of the stopping test.
inline constexpr int kLuRefineContinue = 0;   // a right-hand side did not pass the test
inline constexpr int kLuRefineConverged = 1;  // all right-hand sides passed the test
inline constexpr int kLuRefineFailed = 2;     // a value is not finite

/// Device state of the refinement, in 64-bit words. Maxima are the bit patterns of
/// non-negative float64 values: their order is the order of the values, and the values that
/// are not finite are the largest.
inline constexpr int kLuRefineStatus = 0;  // outcome of the last test
inline constexpr int kLuRefineBlocks = 1;  // blocks that added their maxima
inline constexpr int kLuRefineNorm = 2;    // ||A||_inf, then ||A^T||_inf
inline constexpr int kLuRefineMaxima = 4;  // max |r| and max |x| for each right-hand side
// After these 2 * nrhs words, the state has two more words for each right-hand side:
//   - max |r| of the last iteration, or zero for a right-hand side that passed the test (nrhs
//     words),
//   - max |d| of the last correction (nrhs words).

[[nodiscard]] constexpr std::size_t lu_refine_state_words(int nrhs) noexcept {
    return static_cast<std::size_t>(kLuRefineMaxima) + 4U * static_cast<std::size_t>(nrhs);
}

/// Limits of the stopping test, see the top of this file.
inline constexpr double kLuRefineGoal = 0.5 * std::numeric_limits<double>::epsilon();
inline constexpr double kLuRefineStep = 0x1p-26;

}  // namespace tenuon::ops::detail

#if TENUON_GPU_DEVICE_COMPILATION

namespace tenuon::ops::detail {

using LuRefineWord = unsigned long long;

// Low is the type of the factors. The matrix, the solution and the residual are float64.

/// Copy the n x n matrix a to the type of the factors.
template <typename Low>
__global__ void __launch_bounds__(kLuThreads) lu_to_float_kernel(
    int n, const double* TENUON_RESTRICT a, long long lda, Low* TENUON_RESTRICT low, long long ldl) {
    // One block copies kLuThreads rows of kLuPanel columns. One thread copies row t.
    const int blocks = (n + kLuThreads - 1) / kLuThreads;
    const int i = (static_cast<int>(blockIdx.x) % blocks) * kLuThreads + static_cast<int>(threadIdx.x);
    const int c0 = (static_cast<int>(blockIdx.x) / blocks) * kLuPanel;
    if (i >= n) {
        return;
    }
    TENUON_UNROLL
    for (int c = 0; c < kLuPanel; ++c) {
        if (c0 + c < n) {
            low[i + (c0 + c) * ldl] = static_cast<Low>(a[i + (c0 + c) * lda]);
        }
    }
}

/// Prepare the state for a new right-hand side c. The thread that calls it for column 0 also
/// clears the common words.
__device__ TENUON_FORCEINLINE void lu_refine_clear(
    LuRefineWord* TENUON_RESTRICT state, int c, bool clear_norm, bool trans) noexcept {
    state[kLuRefineMaxima + 2 * c] = 0U;
    state[kLuRefineMaxima + 2 * c + 1] = 0U;
    if (c == 0) {
        state[kLuRefineStatus] = static_cast<LuRefineWord>(kLuRefineContinue);
        state[kLuRefineBlocks] = 0U;
        if (clear_norm) {
            state[kLuRefineNorm + (trans ? 1 : 0)] = 0U;
        }
    }
}

/// First step for the solvers that work in place: saved = b, low = float(b), clear the state.
template <typename Low>
__global__ void __launch_bounds__(kLuThreads) lu_refine_begin_kernel(
    int n, const double* TENUON_RESTRICT b, long long ldb, double* TENUON_RESTRICT saved,
    Low* TENUON_RESTRICT low, LuRefineWord* TENUON_RESTRICT state, bool clear_norm, bool trans) {
    const int c = static_cast<int>(blockIdx.x);
    for (int i = static_cast<int>(threadIdx.x); i < n; i += kLuThreads) {
        const double v = b[i + c * ldb];
        saved[i + static_cast<long long>(c) * n] = v;
        low[i + static_cast<long long>(c) * n] = static_cast<Low>(v);
    }
    if (threadIdx.x == 0) {
        lu_refine_clear(state, c, clear_norm, trans);
    }
}

/// Larger one of `largest` and the bit pattern of |v|. The order of the bit patterns is the
/// order of the magnitudes, and a value that is not a number is the largest.
__device__ TENUON_FORCEINLINE int lu_larger_bits(int largest, float v) noexcept {
    return max(largest, __float_as_int(fabsf(v)));
}

/// Write the size of the correction of right-hand side blockIdx.x to the state. `own` is the
/// largest bit pattern of the calling thread. `shared` is zero at the start.
__device__ TENUON_FORCEINLINE void lu_refine_store_step(
    LuRefineWord* TENUON_RESTRICT state, int* shared, int own) noexcept {
    (void)atomicMax(shared, own);
    __syncthreads();
    if (threadIdx.x == 0) {
        state[kLuRefineMaxima + 3 * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x)] =
            static_cast<LuRefineWord>(__double_as_longlong(static_cast<double>(__int_as_float(*shared))));
    }
}

/// Last step for the solvers that work in place: x = low, or x += low for a correction.
template <typename Low>
__global__ void __launch_bounds__(kLuThreads) lu_refine_add_kernel(
    int n, const Low* TENUON_RESTRICT low, double* TENUON_RESTRICT x, long long ldx,
    LuRefineWord* TENUON_RESTRICT state, bool first) {
    if (!first && state[kLuRefineStatus] != static_cast<LuRefineWord>(kLuRefineContinue)) {
        return;
    }
    __shared__ int largest;
    if (threadIdx.x == 0) {
        largest = 0;
    }
    __syncthreads();
    const int c = static_cast<int>(blockIdx.x);
    int own = 0;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += kLuThreads) {
        const Low v = low[i + static_cast<long long>(c) * n];
        own = lu_larger_bits(own, v);
        const double d = static_cast<double>(v);
        x[i + c * ldx] = first ? d : (x[i + c * ldx] + d);
    }
    lu_refine_store_step(state, &largest, own);
}

/// First step with the factors of lu_factorize_blocked: saved = b, b = op(A) \ float(b) for
/// column blockIdx.x of B, clear the state.
template <bool TRANS, typename Low>
__global__ void __launch_bounds__(kLuThreads) lu_refine_start_kernel(
    int n, const Low* TENUON_RESTRICT lu, long long ldl, const int* TENUON_RESTRICT perm,
    double* TENUON_RESTRICT b, long long ldb, double* TENUON_RESTRICT saved, LuRefineWord* TENUON_RESTRICT state,
    bool clear_norm) {
    __shared__ Low x[kLuMaxRows<Low>];
    const int c = static_cast<int>(blockIdx.x);
    double* const rhs = b + c * ldb;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += kLuThreads) {
        saved[i + static_cast<long long>(c) * n] = rhs[i];
        x[i] = static_cast<Low>(rhs[lu_source_row<TRANS>(perm, i)]);
    }
    if (threadIdx.x == 0) {
        lu_refine_clear(state, c, clear_norm, TRANS);
    }
    lu_solve_sweeps<TRANS, Low>(lu, ldl, n, x);
    for (int i = static_cast<int>(threadIdx.x); i < n; i += kLuThreads) {
        rhs[lu_target_row<TRANS>(perm, i)] = static_cast<double>(x[i]);
    }
}

/// Correction with the factors of lu_factorize_blocked: x += op(A) \ r for column blockIdx.x.
template <bool TRANS, typename Low>
__global__ void __launch_bounds__(kLuThreads) lu_refine_correct_kernel(
    int n, const Low* TENUON_RESTRICT lu, long long ldl, const int* TENUON_RESTRICT perm,
    const Low* TENUON_RESTRICT r, double* TENUON_RESTRICT x, long long ldx,
    LuRefineWord* TENUON_RESTRICT state) {
    if (state[kLuRefineStatus] != static_cast<LuRefineWord>(kLuRefineContinue)) {
        return;
    }
    __shared__ Low d[kLuMaxRows<Low>];
    __shared__ int largest;
    if (threadIdx.x == 0) {
        largest = 0;
    }
    const int c = static_cast<int>(blockIdx.x);
    const Low* const rc = r + static_cast<long long>(c) * n;
    double* const xc = x + c * ldx;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += kLuThreads) {
        d[i] = rc[lu_source_row<TRANS>(perm, i)];
    }
    lu_solve_sweeps<TRANS, Low>(lu, ldl, n, d);
    int own = 0;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += kLuThreads) {
        const Low v = d[i];
        own = lu_larger_bits(own, v);
        xc[lu_target_row<TRANS>(perm, i)] += static_cast<double>(v);
    }
    lu_refine_store_step(state, &largest, own);
}

/// Copy the n x cols matrix src, one column for each block.
template <typename Real>
__global__ void __launch_bounds__(kLuThreads) lu_copy_kernel(
    int n, const Real* TENUON_RESTRICT src, long long lds, Real* TENUON_RESTRICT dst, long long ldd) {
    const long long c = blockIdx.x;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += kLuThreads) {
        dst[i + c * ldd] = src[i + c * lds];
    }
}

/// Add op(A)(i, k) * x(k, c) for the columns k0 <= k < k1 and COLS right-hand sides to sum[c].
/// `magnitude` receives the sum of |op(A)(i, k)| if with_norm is true. The elements of the
/// next columns come from memory while the thread computes, so it does not wait for them.
template <bool TRANS, int COLS>
__device__ TENUON_FORCEINLINE void lu_residual_sums(
    const double* TENUON_RESTRICT a, long long lda, const double* TENUON_RESTRICT x, long long ldx, int i, int k0,
    int k1, bool with_norm, double* TENUON_RESTRICT sum, double& magnitude) noexcept {
    constexpr int kBatch = 4;
    const double* const row = TRANS ? (a + i * lda) : (a + i);
    const long long step = TRANS ? 1 : lda;
    double next[kBatch];
    TENUON_UNROLL
    for (int q = 0; q < kBatch; ++q) {
        next[q] = row[min(k0 + q, k1 - 1) * step];
    }
    TENUON_NO_UNROLL
    for (int k = k0; k < k1; k += kBatch) {
        double v[kBatch];
        TENUON_UNROLL
        for (int q = 0; q < kBatch; ++q) {
            v[q] = (k + q < k1) ? next[q] : 0.0;
        }
        TENUON_UNROLL
        for (int q = 0; q < kBatch; ++q) {
            next[q] = row[min(k + kBatch + q, k1 - 1) * step];
        }
        TENUON_UNROLL
        for (int q = 0; q < kBatch; ++q) {
            const double* const xk = x + min(k + q, k1 - 1);
            TENUON_UNROLL
            for (int c = 0; c < COLS; ++c) {
                sum[c] = fma(v[q], xk[c * ldx], sum[c]);
            }
        }
        if (with_norm) {
            lu_keep_branch();
            TENUON_UNROLL
            for (int q = 0; q < kBatch; ++q) {
                magnitude += fabs(v[q]);
            }
        }
    }
}

/// Residual and stopping test. One block handles kLuGroup rows. Its groups of threads handle
/// different columns k, and the block adds their sums in the order of the groups, so the
/// result does not depend on the timing. The block that finishes last does the test for all
/// right-hand sides. `low` receives float(r). `limit` is the largest backward error of a
/// result. host_result receives the outcome and the number of the iteration when the refinement
/// stops.
template <bool TRANS, typename Low>
__global__ void __launch_bounds__(kLuThreads) lu_residual_kernel(
    int n, int nrhs, const double* TENUON_RESTRICT a, long long lda, const double* TENUON_RESTRICT b,
    const double* TENUON_RESTRICT x, long long ldx, Low* TENUON_RESTRICT low, LuRefineWord* TENUON_RESTRICT state,
    bool with_norm, double limit, int iteration, int* TENUON_RESTRICT host_result) {
    if (state[kLuRefineStatus] != static_cast<LuRefineWord>(kLuRefineContinue)) {
        return;
    }
    constexpr int kCols = kLuGroups;  // right-hand sides of one pass
    __shared__ double part[kLuGroups][kCols][kLuGroup];
    __shared__ double magnitudes[kLuGroups][kLuGroup];
    __shared__ LuRefineWord largest[2 * kCols];
    __shared__ LuRefineWord norm;
    __shared__ int is_last;
    __shared__ int outcome;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t % kLuGroup;
    const int group = t / kLuGroup;
    const int i = static_cast<int>(blockIdx.x) * kLuGroup + lane;
    const int k0 = static_cast<int>(static_cast<long long>(n) * group / kLuGroups);
    const int k1 = static_cast<int>(static_cast<long long>(n) * (group + 1) / kLuGroups);
    if (t < 2 * kCols) {
        largest[t] = 0U;
    }
    if (t == 0) {
        norm = 0U;
        outcome = 0;
    }
    for (int c0 = 0; c0 < nrhs; c0 += kCols) {
        const int cols = min(kCols, nrhs - c0);
        const bool add_norm = with_norm && c0 == 0;
        double sum[kCols];
        double magnitude = 0.0;
        TENUON_UNROLL
        for (int c = 0; c < kCols; ++c) {
            sum[c] = 0.0;
        }
        if (i < n && k0 < k1) {
            const double* const xc = x + c0 * ldx;
            switch (cols) {
                case 1: lu_residual_sums<TRANS, 1>(a, lda, xc, ldx, i, k0, k1, add_norm, sum, magnitude); break;
                case 2: lu_residual_sums<TRANS, 2>(a, lda, xc, ldx, i, k0, k1, add_norm, sum, magnitude); break;
                case 3: lu_residual_sums<TRANS, 3>(a, lda, xc, ldx, i, k0, k1, add_norm, sum, magnitude); break;
                case 4: lu_residual_sums<TRANS, 4>(a, lda, xc, ldx, i, k0, k1, add_norm, sum, magnitude); break;
                case 5: lu_residual_sums<TRANS, 5>(a, lda, xc, ldx, i, k0, k1, add_norm, sum, magnitude); break;
                case 6: lu_residual_sums<TRANS, 6>(a, lda, xc, ldx, i, k0, k1, add_norm, sum, magnitude); break;
                case 7: lu_residual_sums<TRANS, 7>(a, lda, xc, ldx, i, k0, k1, add_norm, sum, magnitude); break;
                default: lu_residual_sums<TRANS, 8>(a, lda, xc, ldx, i, k0, k1, add_norm, sum, magnitude); break;
            }
        }
        TENUON_UNROLL
        for (int c = 0; c < kCols; ++c) {
            part[group][c][lane] = sum[c];
        }
        magnitudes[group][lane] = magnitude;
        __syncthreads();
        // Now each group of threads handles one right-hand side.
        if (i < n && group < cols) {
            double ax = 0.0;
            TENUON_UNROLL
            for (int g = 0; g < kLuGroups; ++g) {
                ax += part[g][group][lane];
            }
            const long long c = c0 + group;
            const double r = b[i + c * n] - ax;
            low[i + c * n] = static_cast<Low>(r);
            (void)atomicMax(&largest[2 * group], static_cast<LuRefineWord>(__double_as_longlong(fabs(r))));
            (void)atomicMax(
                &largest[2 * group + 1], static_cast<LuRefineWord>(__double_as_longlong(fabs(x[i + c * ldx]))));
        }
        if (add_norm && i < n && group == 0) {
            double s = 0.0;
            TENUON_UNROLL
            for (int g = 0; g < kLuGroups; ++g) {
                s += magnitudes[g][lane];
            }
            (void)atomicMax(&norm, static_cast<LuRefineWord>(__double_as_longlong(s)));
        }
        __syncthreads();
        if (t < 2 * cols) {
            (void)atomicMax(&state[kLuRefineMaxima + 2 * c0 + t], largest[t]);
            largest[t] = 0U;
        }
        if (add_norm && t == 0) {
            (void)atomicMax(&state[kLuRefineNorm + (TRANS ? 1 : 0)], norm);
        }
        __syncthreads();
    }

    // The maxima of this block are complete before the block counts itself.
    if (t == 0) {
        __threadfence();
        const LuRefineWord before = atomicAdd(&state[kLuRefineBlocks], static_cast<LuRefineWord>(1U));
        __threadfence();
        is_last = (before + 1U == static_cast<LuRefineWord>(gridDim.x)) ? 1 : 0;
    }
    __syncthreads();
    if (is_last == 0) {
        return;
    }
    const double a_norm = __longlong_as_double(static_cast<long long>(state[kLuRefineNorm + (TRANS ? 1 : 0)]));
    for (int c = t; c < nrhs; c += kLuThreads) {
        LuRefineWord* const maxima = state + kLuRefineMaxima + 2 * c;
        LuRefineWord* const last = state + kLuRefineMaxima + 2 * nrhs + c;
        const double dmax =
            __longlong_as_double(static_cast<long long>(state[kLuRefineMaxima + 3 * nrhs + c]));
        const double rmax = __longlong_as_double(static_cast<long long>(maxima[0]));
        const double xmax = __longlong_as_double(static_cast<long long>(maxima[1]));
        const double before = __longlong_as_double(static_cast<long long>(*last));
        const double scale = a_norm * xmax;
        const bool settled = rmax <= limit * scale && rmax > 0.5 * before;
        const bool complete =
            iteration > 0 && dmax <= kLuRefineStep * xmax && (rmax <= kLuRefineGoal * scale || settled);
        *last = complete ? 0U : maxima[0];
        maxima[0] = 0U;
        maxima[1] = 0U;
        if (!isfinite(rmax) || !isfinite(xmax) || !isfinite(a_norm)) {
            (void)atomicOr(&outcome, 2);
        } else if (!complete) {
            (void)atomicOr(&outcome, 1);
        }
    }
    __syncthreads();
    if (t == 0) {
        const int status = ((outcome & 2) != 0) ? kLuRefineFailed
                                                : ((outcome == 0) ? kLuRefineConverged : kLuRefineContinue);
        state[kLuRefineBlocks] = 0U;
        state[kLuRefineStatus] = static_cast<LuRefineWord>(status);
        if (status != kLuRefineContinue) {
            host_result[1] = iteration;
            host_result[0] = status;
        }
    }
}

/// low = float(a) for an n x n matrix.
inline void lu_to_float(
    int n, const double* a, long long lda, float* low, long long ldl, const tenuon::core::Stream& stream) {
    const int blocks = ((n + kLuThreads - 1) / kLuThreads) * ((n + kLuPanel - 1) / kLuPanel);
    lu_to_float_kernel<float><<<static_cast<unsigned int>(blocks), kLuThreads, 0, stream.native_handle()>>>(
        n, a, lda, low, ldl);
    TENUON_GPU_CHECK(cudaGetLastError());
}

/// dst = src for n x cols matrices.
inline void lu_copy(
    int n, int cols, const double* src, long long lds, double* dst, long long ldd,
    const tenuon::core::Stream& stream) {
    lu_copy_kernel<double><<<static_cast<unsigned int>(cols), kLuThreads, 0, stream.native_handle()>>>(
        n, src, lds, dst, ldd);
    TENUON_GPU_CHECK(cudaGetLastError());
}

/// low = float(b - op(A) x) and the stopping test, see lu_residual_kernel.
inline void lu_refine_residual(
    int n, int nrhs, const double* a, long long lda, const double* b, const double* x, long long ldx, float* low,
    LuRefineWord* state, bool with_norm, double limit, int iteration, int* host_result, bool trans,
    const tenuon::core::Stream& stream) {
    const auto blocks = static_cast<unsigned int>((n + kLuGroup - 1) / kLuGroup);
    if (trans) {
        lu_residual_kernel<true, float><<<blocks, kLuThreads, 0, stream.native_handle()>>>(
            n, nrhs, a, lda, b, x, ldx, low, state, with_norm, limit, iteration, host_result);
    } else {
        lu_residual_kernel<false, float><<<blocks, kLuThreads, 0, stream.native_handle()>>>(
            n, nrhs, a, lda, b, x, ldx, low, state, with_norm, limit, iteration, host_result);
    }
    TENUON_GPU_CHECK(cudaGetLastError());
}

}  // namespace tenuon::ops::detail

#endif  // TENUON_GPU_DEVICE_COMPILATION
