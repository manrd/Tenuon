// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#if defined(TENUON_ENABLE_CUDA) && (TENUON_ENABLE_CUDA != 0)
    #define TENUON_CUDA_ENABLED 1
    #include <cuda_runtime.h>
#else
    #define TENUON_CUDA_ENABLED 0
#endif

#if TENUON_CUDA_ENABLED && defined(__CUDACC__)
    #define TENUON_CUDA_DEVICE_COMPILATION 1
#else
    #define TENUON_CUDA_DEVICE_COMPILATION 0
#endif

#include "tenuon/core/gpu_compat.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)
    #define TENUON_HD __host__ __device__
    #define TENUON_HOST __host__
    #define TENUON_DEVICE __device__
    #define TENUON_FORCEINLINE __forceinline__
#else
    #define TENUON_HD
    #define TENUON_HOST
    #define TENUON_DEVICE
    #if defined(_MSC_VER)
        #define TENUON_FORCEINLINE __forceinline
    #elif defined(__GNUC__) || defined(__clang__)
        #define TENUON_FORCEINLINE inline __attribute__((always_inline))
    #else
        #define TENUON_FORCEINLINE inline
    #endif
#endif

#if defined(_MSC_VER) && !defined(__CUDACC__) && !defined(__HIPCC__)
    #define TENUON_RESTRICT __restrict
#else
    #define TENUON_RESTRICT __restrict__
#endif

// TENUON_UNROLL unrolls the next loop completely. TENUON_NO_UNROLL keeps the next loop:
// use it when the values of all iterations do not fit in the registers.
#if defined(__HIP_DEVICE_COMPILE__)
    #define TENUON_UNROLL _Pragma("unroll")
    #define TENUON_NO_UNROLL _Pragma("nounroll")
#elif defined(__CUDA_ARCH__)
    #define TENUON_UNROLL _Pragma("unroll")
    #define TENUON_NO_UNROLL _Pragma("unroll 1")
#else
    #define TENUON_UNROLL
    #define TENUON_NO_UNROLL
#endif

#if TENUON_ROCM_ENABLED
    #define TENUON_GPU_CHECK(call)                                                      \
        do {                                                                            \
            const hipError_t tenuon_err_ = (call);                                      \
            if (tenuon_err_ != hipSuccess) {                                            \
                throw std::runtime_error(                                               \
                    std::string("HIP error at ") + __FILE__ + ":" +                     \
                    std::to_string(__LINE__) + " (" #call "): " +                       \
                    hipGetErrorString(tenuon_err_));                                    \
            }                                                                           \
        } while (0)
    #define TENUON_CUDA_CHECK(call) TENUON_GPU_CHECK(call)
#elif TENUON_CUDA_ENABLED
    #define TENUON_GPU_CHECK(call)                                                      \
        do {                                                                            \
            const cudaError_t tenuon_err_ = (call);                                     \
            if (tenuon_err_ != cudaSuccess) {                                           \
                throw std::runtime_error(                                               \
                    std::string("CUDA error at ") + __FILE__ + ":" +                    \
                    std::to_string(__LINE__) + " (" #call "): " +                       \
                    cudaGetErrorString(tenuon_err_));                                   \
            }                                                                           \
        } while (0)
    #define TENUON_CUDA_CHECK(call) TENUON_GPU_CHECK(call)
#else
    #define TENUON_GPU_CHECK(call) ((void)0)
    #define TENUON_CUDA_CHECK(call) ((void)0)
#endif

namespace tenuon::core {

/// Local 32-bit index type used across views and device kernels.
using Index = std::int32_t;

/// Default memory alignment in bytes for global buffers and SoA allocations.
inline constexpr std::size_t kAlignmentBytes = 128;

/// Execution backend selector.
enum class Backend : std::uint8_t {
    Auto = 0,
    Cpu = 1,
    Cuda = 2,
    Rocm = 3,
};

/// Return true when backend targets a GPU (CUDA or ROCm).
[[nodiscard]] inline constexpr bool is_gpu_backend(Backend b) noexcept {
    return (b == Backend::Cuda) || (b == Backend::Rocm);
}

/// Validate optional CPU OpenMP thread count (0 = runtime default, >= 1 = explicit count).
inline void validate_num_threads(int num_threads) {
    if (num_threads < 0) {
        throw std::invalid_argument("num_threads must be >= 0 (0 uses OpenMP default)");
    }
}

/// Convert a host size_t dimension to 32-bit Index with overflow checking.
[[nodiscard]] inline Index checked_index(std::size_t n, const char* name) {
    if (n > static_cast<std::size_t>(std::numeric_limits<Index>::max())) {
        throw std::overflow_error(
            std::string(name) + " length exceeds int32 maximum (" +
            std::to_string(std::numeric_limits<Index>::max()) + ")");
    }
    return static_cast<Index>(n);
}

/// Checked multiplication of count * elem_bytes, throwing std::overflow_error on overflow.
[[nodiscard]] inline std::size_t checked_byte_size(std::size_t count, std::size_t elem_bytes) {
    if (elem_bytes != 0U && count > (std::numeric_limits<std::size_t>::max() / elem_bytes)) {
        throw std::overflow_error("Buffer byte size overflows size_t");
    }
    return count * elem_bytes;
}

/// Round byte count up to a multiple of a power-of-two alignment with overflow guard.
[[nodiscard]] inline std::size_t align_up(
    std::size_t bytes,
    std::size_t alignment = kAlignmentBytes) {
    if (alignment == 0U || (alignment & (alignment - 1U)) != 0U) {
        throw std::invalid_argument("align_up requires a non-zero power-of-two alignment");
    }
    if (bytes > (std::numeric_limits<std::size_t>::max() - (alignment - 1U))) {
        throw std::overflow_error("align_up byte count overflows size_t");
    }
    return (bytes + alignment - 1U) & ~(alignment - 1U);
}

/// Return true when Tenuon was compiled with CUDA support and detects a CUDA device.
[[nodiscard]] inline bool has_cuda_backend() noexcept {
#if TENUON_CUDA_ENABLED
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess) && (count > 0);
#else
    return false;
#endif
}

/// Return true when Tenuon was compiled with ROCm support and detects a HIP device.
[[nodiscard]] inline bool has_rocm_backend() noexcept {
#if TENUON_ROCM_ENABLED
    int count = 0;
    const hipError_t err = hipGetDeviceCount(&count);
    return (err == hipSuccess) && (count > 0);
#else
    return false;
#endif
}

/// Resolve Backend::Auto to a concrete execution backend (CUDA -> ROCm -> CPU).
[[nodiscard]] inline Backend resolve_backend(Backend requested) noexcept {
    if (requested == Backend::Auto) {
        if (has_cuda_backend()) {
            return Backend::Cuda;
        }
        if (has_rocm_backend()) {
            return Backend::Rocm;
        }
        return Backend::Cpu;
    }
    return requested;
}

/// Require an explicit concrete backend (Cpu, Cuda, or Rocm); rejects Backend::Auto.
inline void require_concrete_backend(Backend backend, const char* caller) {
    if (backend == Backend::Auto) {
        throw std::invalid_argument(
            std::string(caller) +
            " requires a concrete Backend (Cpu, Cuda, or Rocm), not Backend::Auto");
    }
}

}  // namespace tenuon::core
