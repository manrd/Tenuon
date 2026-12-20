// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

#include <stdexcept>

#include "tenuon/core/config.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/interact/concepts.hpp"

namespace tenuon::interact {

namespace detail {

template <typename Real>
void axpby_cuda(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<Real> y,
    bool aliased,
    const tenuon::core::Stream& stream);

template <typename Real>
void axpbypcz_cuda(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<const Real> y,
    Real gamma,
    tenuon::core::Span<const Real> z,
    Real delta,
    tenuon::core::Span<Real> w,
    const tenuon::core::Stream& stream);

template <typename Real, typename XView, typename V1View, typename V2View>
void fused_update_vec3_cuda(
    XView x,
    Real c1,
    V1View v1,
    Real c2,
    V2View v2,
    tenuon::core::Vec3<Real> c0,
    const tenuon::core::Stream& stream);

}  // namespace detail

#if TENUON_GPU_DEVICE_COMPILATION
namespace detail {

template <typename Real>
__global__ void axpby_kernel(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<Real> y) {
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < y.size) {
        y[i] = tenuon::core::Math<Real>::fma(alpha, x[i], beta * y[i]);
    }
}

template <typename Real>
__global__ void scale_inplace_kernel(Real factor, tenuon::core::Span<Real> y) {
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < y.size) {
        y[i] *= factor;
    }
}

template <typename Real>
__global__ void axpbypcz_kernel(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<const Real> y,
    Real gamma,
    tenuon::core::Span<const Real> z,
    Real delta,
    tenuon::core::Span<Real> w) {
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < w.size) {
        Real acc = tenuon::core::Math<Real>::fma(alpha, x[i], delta);
        acc = tenuon::core::Math<Real>::fma(beta, y[i], acc);
        w[i] = tenuon::core::Math<Real>::fma(gamma, z[i], acc);
    }
}

template <typename Real, typename XView, typename V1View, typename V2View>
__global__ void fused_update_vec3_kernel(
    XView x,
    Real c1,
    V1View v1,
    Real c2,
    V2View v2,
    tenuon::core::Vec3<Real> c0) {
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < x.size) {
        const auto xi = x.load(i);
        const auto a = v1.load(i);
        const auto b = v2.load(i);
        tenuon::core::Vec3<Real> res;
        res.x = tenuon::core::Math<Real>::fma(c1, a.x, tenuon::core::Math<Real>::fma(c2, b.x, xi.x + c0.x));
        res.y = tenuon::core::Math<Real>::fma(c1, a.y, tenuon::core::Math<Real>::fma(c2, b.y, xi.y + c0.y));
        res.z = tenuon::core::Math<Real>::fma(c1, a.z, tenuon::core::Math<Real>::fma(c2, b.z, xi.z + c0.z));
        x.store(i, res);
    }
}

template <typename Real>
void axpby_cuda(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<Real> y,
    bool aliased,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "axpby");
    constexpr int kBlock = 256;
    const int grid = static_cast<int>((y.size + kBlock - 1) / kBlock);
    if (aliased) {
        scale_inplace_kernel<Real><<<grid, kBlock, 0, stream.native_handle()>>>(alpha + beta, y);
    } else {
        axpby_kernel<Real><<<grid, kBlock, 0, stream.native_handle()>>>(alpha, x, beta, y);
    }
    TENUON_GPU_CHECK(cudaGetLastError());
}

template <typename Real>
void axpbypcz_cuda(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<const Real> y,
    Real gamma,
    tenuon::core::Span<const Real> z,
    Real delta,
    tenuon::core::Span<Real> w,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "axpbypcz");
    constexpr int kBlock = 256;
    const int grid = static_cast<int>((w.size + kBlock - 1) / kBlock);
    axpbypcz_kernel<Real><<<grid, kBlock, 0, stream.native_handle()>>>(
        alpha, x, beta, y, gamma, z, delta, w);
    TENUON_GPU_CHECK(cudaGetLastError());
}

template <typename Real, typename XView, typename V1View, typename V2View>
void fused_update_vec3_cuda(
    XView x,
    Real c1,
    V1View v1,
    Real c2,
    V2View v2,
    tenuon::core::Vec3<Real> c0,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "fused_update_vec3");
    constexpr int kBlock = 256;
    const int grid = static_cast<int>((x.size + kBlock - 1) / kBlock);
    fused_update_vec3_kernel<Real, XView, V1View, V2View>
        <<<grid, kBlock, 0, stream.native_handle()>>>(x, c1, v1, c2, v2, c0);
    TENUON_GPU_CHECK(cudaGetLastError());
}

}  // namespace detail
#endif

/// Compute y[i] <- alpha * x[i] + beta * y[i] in place with zero allocations.
/// Safely handles exact aliasing (x.ptr == y.ptr) without __restrict__ UB.
template <FloatingReal Real>
void axpby(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<Real> y,
    tenuon::core::Backend backend,
    const tenuon::core::Stream& stream,
    int num_threads = 0) {
    tenuon::core::require_concrete_backend(backend, "axpby");
    tenuon::core::validate_num_threads(num_threads);
    if (x.size != y.size) {
        throw std::invalid_argument("axpby: x and y must have identical lengths");
    }
    if (y.size <= 0) {
        return;
    }

    const bool aliased = (x.ptr == y.ptr);

    if (backend == tenuon::core::Backend::Cpu) {
        if (aliased) {
            const Real factor = alpha + beta;
            if (num_threads == 1) {
                for (tenuon::core::Index i = 0; i < y.size; ++i) {
                    y[i] *= factor;
                }
            } else if (num_threads > 1) {
                #pragma omp parallel for num_threads(num_threads) schedule(static)
                for (tenuon::core::Index i = 0; i < y.size; ++i) {
                    y[i] *= factor;
                }
            } else {
                #pragma omp parallel for schedule(static)
                for (tenuon::core::Index i = 0; i < y.size; ++i) {
                    y[i] *= factor;
                }
            }
        } else {
            if (num_threads == 1) {
                for (tenuon::core::Index i = 0; i < y.size; ++i) {
                    y[i] = tenuon::core::Math<Real>::fma(alpha, x[i], beta * y[i]);
                }
            } else if (num_threads > 1) {
                #pragma omp parallel for num_threads(num_threads) schedule(static)
                for (tenuon::core::Index i = 0; i < y.size; ++i) {
                    y[i] = tenuon::core::Math<Real>::fma(alpha, x[i], beta * y[i]);
                }
            } else {
                #pragma omp parallel for schedule(static)
                for (tenuon::core::Index i = 0; i < y.size; ++i) {
                    y[i] = tenuon::core::Math<Real>::fma(alpha, x[i], beta * y[i]);
                }
            }
        }
        return;
    }

#if TENUON_GPU_ENABLED
    detail::axpby_cuda<Real>(alpha, x, beta, y, aliased, stream);
#else
    (void)stream;
    throw std::runtime_error("axpby: CUDA backend requested, but CUDA is disabled");
#endif
}

/// Compute w[i] <- alpha * x[i] + beta * y[i] + gamma * z[i] + delta with zero allocations.
/// Inputs must not partially overlap w.
template <FloatingReal Real>
void axpbypcz(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<const Real> y,
    Real gamma,
    tenuon::core::Span<const Real> z,
    Real delta,
    tenuon::core::Span<Real> w,
    tenuon::core::Backend backend,
    const tenuon::core::Stream& stream,
    int num_threads = 0) {
    tenuon::core::require_concrete_backend(backend, "axpbypcz");
    tenuon::core::validate_num_threads(num_threads);
    if (x.size != w.size || y.size != w.size || z.size != w.size) {
        throw std::invalid_argument("axpbypcz: all spans must have identical lengths");
    }
    if (w.size <= 0) {
        return;
    }

    if (backend == tenuon::core::Backend::Cpu) {
        auto run_i = [&](tenuon::core::Index i) {
            Real acc = tenuon::core::Math<Real>::fma(alpha, x[i], delta);
            acc = tenuon::core::Math<Real>::fma(beta, y[i], acc);
            w[i] = tenuon::core::Math<Real>::fma(gamma, z[i], acc);
        };
        if (num_threads == 1) {
            for (tenuon::core::Index i = 0; i < w.size; ++i) {
                run_i(i);
            }
        } else if (num_threads > 1) {
            #pragma omp parallel for num_threads(num_threads) schedule(static)
            for (tenuon::core::Index i = 0; i < w.size; ++i) {
                run_i(i);
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (tenuon::core::Index i = 0; i < w.size; ++i) {
                run_i(i);
            }
        }
        return;
    }

#if TENUON_GPU_ENABLED
    detail::axpbypcz_cuda<Real>(alpha, x, beta, y, gamma, z, delta, w, stream);
#else
    (void)stream;
    throw std::runtime_error("axpbypcz: CUDA backend requested, but CUDA is disabled");
#endif
}

/// Compute x[i] <- x[i] + c1 * v1[i] + c2 * v2[i] + c0 in place over Vec3SoA or Vec3AoS views.
template <FloatingReal Real, typename XView, typename V1View, typename V2View>
    requires ReadableView<XView> && WritableView<XView, tenuon::core::Vec3<Real>> &&
             ReadableView<V1View> && ReadableView<V2View>
void fused_update_vec3(
    XView x,
    Real c1,
    V1View v1,
    Real c2,
    V2View v2,
    tenuon::core::Vec3<Real> c0,
    tenuon::core::Backend backend,
    const tenuon::core::Stream& stream,
    int num_threads = 0) {
    tenuon::core::require_concrete_backend(backend, "fused_update_vec3");
    tenuon::core::validate_num_threads(num_threads);
    if (v1.size != x.size || v2.size != x.size) {
        throw std::invalid_argument("fused_update_vec3: all vector views must have identical lengths");
    }
    if (x.size <= 0) {
        return;
    }

    if (backend == tenuon::core::Backend::Cpu) {
        auto run_i = [&](tenuon::core::Index i) {
            const auto xi = x.load(i);
            const auto a = v1.load(i);
            const auto b = v2.load(i);
            tenuon::core::Vec3<Real> res;
            res.x = tenuon::core::Math<Real>::fma(
                c1, a.x, tenuon::core::Math<Real>::fma(c2, b.x, xi.x + c0.x));
            res.y = tenuon::core::Math<Real>::fma(
                c1, a.y, tenuon::core::Math<Real>::fma(c2, b.y, xi.y + c0.y));
            res.z = tenuon::core::Math<Real>::fma(
                c1, a.z, tenuon::core::Math<Real>::fma(c2, b.z, xi.z + c0.z));
            x.store(i, res);
        };
        if (num_threads == 1) {
            for (tenuon::core::Index i = 0; i < x.size; ++i) {
                run_i(i);
            }
        } else if (num_threads > 1) {
            #pragma omp parallel for num_threads(num_threads) schedule(static)
            for (tenuon::core::Index i = 0; i < x.size; ++i) {
                run_i(i);
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (tenuon::core::Index i = 0; i < x.size; ++i) {
                run_i(i);
            }
        }
        return;
    }

#if TENUON_GPU_ENABLED
    detail::fused_update_vec3_cuda<Real, XView, V1View, V2View>(
        x, c1, v1, c2, v2, c0, stream);
#else
    (void)stream;
    throw std::runtime_error("fused_update_vec3: CUDA backend requested, but CUDA is disabled");
#endif
}

}  // namespace tenuon::interact
