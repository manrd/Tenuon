#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#if defined(TENUON_ENABLE_CUDA) && (TENUON_ENABLE_CUDA != 0)
    #define TENUON_CUDA_ENABLED 1
    #include <cuda_runtime.h>
#else
    #define TENUON_CUDA_ENABLED 0
#endif

#if defined(__CUDACC__)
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

#if defined(_MSC_VER) && !defined(__CUDACC__)
    #define TENUON_RESTRICT __restrict
#else
    #define TENUON_RESTRICT __restrict__
#endif

#if TENUON_CUDA_ENABLED
    #define TENUON_CUDA_CHECK(call)                                                     \
        do {                                                                            \
            const cudaError_t tenuon_err_ = (call);                                     \
            if (tenuon_err_ != cudaSuccess) {                                           \
                throw std::runtime_error(                                               \
                    std::string("CUDA error at ") + __FILE__ + ":" +                    \
                    std::to_string(__LINE__) + " (" #call "): " +                       \
                    cudaGetErrorString(tenuon_err_));                                   \
            }                                                                           \
        } while (0)
#else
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
};

/// Round byte count up to a multiple of a power-of-two alignment.
[[nodiscard]] constexpr std::size_t align_up(
    std::size_t bytes,
    std::size_t alignment = kAlignmentBytes) noexcept {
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

/// Resolve Backend::Auto to a concrete execution backend.
[[nodiscard]] inline Backend resolve_backend(Backend requested) noexcept {
    if (requested == Backend::Auto) {
        return has_cuda_backend() ? Backend::Cuda : Backend::Cpu;
    }
    return requested;
}

}  // namespace tenuon::core
