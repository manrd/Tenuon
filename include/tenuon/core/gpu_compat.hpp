// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Clean-room AMD ROCm/HIP runtime portability layer.
// Zero effect when TENUON_ENABLE_ROCM is OFF or when compiling with CUDA.

#if defined(TENUON_ENABLE_ROCM) && (TENUON_ENABLE_ROCM != 0)
    #define TENUON_ROCM_ENABLED 1
#else
    #define TENUON_ROCM_ENABLED 0
#endif

#if TENUON_ROCM_ENABLED && defined(__HIPCC__)
    #define TENUON_ROCM_DEVICE_COMPILATION 1
#else
    #define TENUON_ROCM_DEVICE_COMPILATION 0
#endif

#if !defined(TENUON_CUDA_ENABLED)
    #if defined(TENUON_ENABLE_CUDA) && (TENUON_ENABLE_CUDA != 0)
        #define TENUON_CUDA_ENABLED 1
    #else
        #define TENUON_CUDA_ENABLED 0
    #endif
#endif

#if !defined(TENUON_CUDA_DEVICE_COMPILATION)
    #if TENUON_CUDA_ENABLED && defined(__CUDACC__)
        #define TENUON_CUDA_DEVICE_COMPILATION 1
    #else
        #define TENUON_CUDA_DEVICE_COMPILATION 0
    #endif
#endif

#define TENUON_GPU_ENABLED (TENUON_CUDA_ENABLED || TENUON_ROCM_ENABLED)
#define TENUON_GPU_DEVICE_COMPILATION \
    (TENUON_CUDA_DEVICE_COMPILATION || TENUON_ROCM_DEVICE_COMPILATION)

#if TENUON_ROCM_ENABLED && !TENUON_CUDA_ENABLED

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
    #define __HIP_PLATFORM_AMD__
#endif

#include <cstddef>
#include <hip/hip_runtime.h>

// Runtime type aliases mapping CUDA runtime names to HIP runtime names.
using cudaStream_t = hipStream_t;
using cudaEvent_t = hipEvent_t;
using cudaError_t = hipError_t;
using cudaMemcpyKind = hipMemcpyKind;

// Runtime constants and enumerators.
inline constexpr hipError_t cudaSuccess = hipSuccess;
inline constexpr hipError_t cudaErrorNotReady = hipErrorNotReady;
inline constexpr unsigned int cudaStreamDefault = hipStreamDefault;
inline constexpr unsigned int cudaStreamNonBlocking = hipStreamNonBlocking;
inline constexpr unsigned int cudaEventDisableTiming = hipEventDisableTiming;
inline constexpr hipMemcpyKind cudaMemcpyHostToDevice = hipMemcpyHostToDevice;
inline constexpr hipMemcpyKind cudaMemcpyDeviceToHost = hipMemcpyDeviceToHost;
inline constexpr hipMemcpyKind cudaMemcpyDeviceToDevice = hipMemcpyDeviceToDevice;

#if !defined(cudaStreamLegacy)
    #if defined(hipStreamLegacy)
        #define cudaStreamLegacy hipStreamLegacy
    #else
        #define cudaStreamLegacy (reinterpret_cast<hipStream_t>(0x1))
    #endif
#endif

#if !defined(cudaStreamPerThread)
    #if defined(hipStreamPerThread)
        #define cudaStreamPerThread hipStreamPerThread
    #else
        #define cudaStreamPerThread (reinterpret_cast<hipStream_t>(0x2))
    #endif
#endif

// Runtime API wrappers.
inline const char* cudaGetErrorString(hipError_t err) noexcept {
    return hipGetErrorString(err);
}

inline hipError_t cudaGetDeviceCount(int* count) noexcept {
    return hipGetDeviceCount(count);
}

inline hipError_t cudaGetDevice(int* dev) noexcept {
    return hipGetDevice(dev);
}

inline hipError_t cudaSetDevice(int dev) noexcept {
    return hipSetDevice(dev);
}

inline hipError_t cudaGetLastError() noexcept {
    return hipGetLastError();
}

inline hipError_t cudaMalloc(void** ptr, std::size_t bytes) noexcept {
    return hipMalloc(ptr, bytes);
}

inline hipError_t cudaFree(void* ptr) noexcept {
    return hipFree(ptr);
}

inline hipError_t cudaMallocAsync(void** ptr, std::size_t bytes, hipStream_t stream) noexcept {
#if defined(HIP_VERSION_MAJOR) && \
    (HIP_VERSION_MAJOR > 5 || (HIP_VERSION_MAJOR == 5 && HIP_VERSION_MINOR >= 3))
    return hipMallocAsync(ptr, bytes, stream);
#else
    (void)stream;
    return hipMalloc(ptr, bytes);
#endif
}

inline hipError_t cudaFreeAsync(void* ptr, hipStream_t stream) noexcept {
#if defined(HIP_VERSION_MAJOR) && \
    (HIP_VERSION_MAJOR > 5 || (HIP_VERSION_MAJOR == 5 && HIP_VERSION_MINOR >= 3))
    return hipFreeAsync(ptr, stream);
#else
    (void)stream;
    return hipFree(ptr);
#endif
}

inline hipError_t cudaMemcpyAsync(
    void* dst, const void* src, std::size_t bytes, hipMemcpyKind kind, hipStream_t stream) noexcept {
    return hipMemcpyAsync(dst, src, bytes, kind, stream);
}

inline hipError_t cudaMemsetAsync(
    void* dst, int value, std::size_t bytes, hipStream_t stream) noexcept {
    return hipMemsetAsync(dst, value, bytes, stream);
}

inline hipError_t cudaStreamCreateWithFlags(hipStream_t* stream, unsigned int flags) noexcept {
    return hipStreamCreateWithFlags(stream, flags);
}

inline hipError_t cudaStreamDestroy(hipStream_t stream) noexcept {
    return hipStreamDestroy(stream);
}

inline hipError_t cudaStreamSynchronize(hipStream_t stream) noexcept {
    return hipStreamSynchronize(stream);
}

inline hipError_t cudaEventCreateWithFlags(hipEvent_t* event, unsigned int flags) noexcept {
    return hipEventCreateWithFlags(event, flags);
}

inline hipError_t cudaEventRecord(hipEvent_t event, hipStream_t stream) noexcept {
    return hipEventRecord(event, stream);
}

inline hipError_t cudaStreamWaitEvent(
    hipStream_t stream, hipEvent_t event, unsigned int flags) noexcept {
    return hipStreamWaitEvent(stream, event, flags);
}

inline hipError_t cudaEventDestroy(hipEvent_t event) noexcept {
    return hipEventDestroy(event);
}

inline constexpr hipDeviceAttribute_t cudaDevAttrMultiProcessorCount =
    hipDeviceAttributeMultiprocessorCount;

inline hipError_t cudaDeviceGetAttribute(int* value, hipDeviceAttribute_t attr, int device) noexcept {
    return hipDeviceGetAttribute(value, attr, device);
}

using cudaDeviceProp = hipDeviceProp_t;

inline hipError_t cudaGetDeviceProperties(hipDeviceProp_t* prop, int device) noexcept {
    return hipGetDeviceProperties(prop, device);
}

inline hipError_t cudaEventQuery(hipEvent_t event) noexcept {
    return hipEventQuery(event);
}

inline hipError_t cudaEventCreate(hipEvent_t* event) noexcept {
    return hipEventCreate(event);
}

inline hipError_t cudaEventSynchronize(hipEvent_t event) noexcept {
    return hipEventSynchronize(event);
}

inline hipError_t cudaEventElapsedTime(float* ms, hipEvent_t start, hipEvent_t stop) noexcept {
    return hipEventElapsedTime(ms, start, stop);
}

#endif  // TENUON_ROCM_ENABLED && !TENUON_CUDA_ENABLED

// Portable warp shuffle and sync helpers for CUDA and AMD ROCm/HIP kernels.
// On AMD HIP, TENUON_SYNCWARP() emits a wave barrier and compiler memory barrier
// on device passes, and is a no-op on the host pass.
// Passing width=32 keeps 32-lane logical warp shuffles safe on both wave32 and wave64.
// The host pass of the HIP compiler also instantiates kernel templates, so the HIP
// helpers exist in both passes of a device translation unit.
#if TENUON_ROCM_DEVICE_COMPILATION
template <typename T>
__device__ __forceinline__ T tenuon_shfl_down(T val, int delta) noexcept {
    return __shfl_down(val, delta, 32);
}

template <typename T>
__device__ __forceinline__ T tenuon_shfl(T val, int src_lane) noexcept {
    return __shfl(val, src_lane, 32);
}

#if defined(__HIP_DEVICE_COMPILE__)
#define TENUON_SYNCWARP()                                                                   \
    do {                                                                                    \
        __builtin_amdgcn_wave_barrier();                                                    \
        __asm__ volatile("" ::: "memory");                                                  \
    } while (0)
#else
#define TENUON_SYNCWARP() ((void)0)
#endif
#elif defined(__CUDA_ARCH__)
template <typename T>
__device__ __forceinline__ T tenuon_shfl_down(T val, int delta) noexcept {
    return __shfl_down_sync(0xffffffffU, val, delta);
}

template <typename T>
__device__ __forceinline__ T tenuon_shfl(T val, int src_lane) noexcept {
    return __shfl_sync(0xffffffffU, val, src_lane);
}

#define TENUON_SYNCWARP() __syncwarp()
#else
#define TENUON_SYNCWARP() ((void)0)
#endif

#if TENUON_GPU_DEVICE_COMPILATION
namespace tenuon::core {

/// Move a value that all threads share to a vector register. This has an effect only on the AMD
/// devices with 64 threads in each wave. There each mask needs two scalar registers, and the
/// scalar registers are not sufficient for all shared values.
template <typename T>
__device__ __forceinline__ void use_vector_register([[maybe_unused]] T& x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && !(defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
    asm("" : "+v"(x));
#endif
}

template <typename... T>
__device__ __forceinline__ void use_vector_registers(T&... x) noexcept {
    (use_vector_register(x), ...);
}

}  // namespace tenuon::core
#endif
