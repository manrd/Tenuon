// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "tenuon/core/config.hpp"

namespace tenuon::core {

/// Shared liveness and completion state for an owned or thread-cached GPU stream.
/// Allows DeviceBuffer objects that outlive their allocating stream to order
/// stream-ordered frees after the last work queued on that stream.
struct StreamControlBlock {
    std::atomic<bool> alive{true};
    int device_id = 0;
#if TENUON_GPU_ENABLED
    std::atomic<cudaEvent_t> end_event{nullptr};
#else
    std::atomic<void*> end_event{nullptr};
#endif
    ~StreamControlBlock() noexcept;
};

/// RAII wrapper around an explicit execution stream.
/// Owns a GPU stream when constructed on CUDA or ROCm, or wraps an external stream
/// handle without taking ownership. Acts as a lightweight no-op on CPU builds.
class Stream {
public:
#if TENUON_GPU_ENABLED
    using NativeHandle = cudaStream_t;
#else
    using NativeHandle = void*;
#endif

    /// Create a new owned execution stream.
    /// When blocking is false (default), GPU streams use the non-blocking flag.
    /// When blocking is true, GPU streams synchronize with the legacy default stream.
    explicit Stream(Backend backend = Backend::Auto, bool blocking = false);

    /// Wrap an existing external stream handle without taking ownership.
    /// For GPU backends, handle must be non-null to prevent accidental legacy stream 0 launches.
    [[nodiscard]] static Stream from_external(NativeHandle handle, Backend backend = Backend::Cuda);

    /// Return a per-thread cached blocking CUDA stream for safe Python default interop
    /// with producers (PyTorch, CuPy) operating on the legacy default stream.
    [[nodiscard]] static const Stream& thread_blocking_cuda();

    /// Return a per-thread cached blocking ROCm stream for safe Python default interop
    /// with producers operating on the legacy default stream.
    [[nodiscard]] static const Stream& thread_blocking_rocm();

    /// Return a per-thread cached blocking GPU stream for the specified GPU backend.
    [[nodiscard]] static const Stream& thread_blocking_gpu(Backend backend);

    ~Stream() noexcept;

    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    Stream(Stream&& other) noexcept;
    Stream& operator=(Stream&& other) noexcept;

    /// Block the calling host thread until all queued work on this stream completes.
    void synchronize() const;

    [[nodiscard]] Backend backend() const noexcept { return backend_; }
    [[nodiscard]] bool is_owned() const noexcept { return owned_; }
    [[nodiscard]] bool is_cuda() const noexcept { return backend_ == Backend::Cuda; }
    [[nodiscard]] bool is_rocm() const noexcept { return backend_ == Backend::Rocm; }
    [[nodiscard]] bool is_gpu() const noexcept { return is_gpu_backend(backend_); }
    [[nodiscard]] bool is_valid_cuda() const noexcept {
        return backend_ == Backend::Cuda && handle_ != nullptr;
    }
    [[nodiscard]] bool is_valid_rocm() const noexcept {
        return backend_ == Backend::Rocm && handle_ != nullptr;
    }
    [[nodiscard]] bool is_valid_gpu() const noexcept {
        return is_gpu_backend(backend_) && handle_ != nullptr;
    }
    [[nodiscard]] NativeHandle native_handle() const noexcept { return handle_; }
    [[nodiscard]] std::uintptr_t raw_handle() const noexcept {
        return reinterpret_cast<std::uintptr_t>(handle_);
    }
    /// Return the shared liveness and completion control block for an owned or
    /// thread-cached GPU stream. Null for CPU streams and non-owning external streams.
    [[nodiscard]] const std::shared_ptr<StreamControlBlock>& alive_token() const noexcept {
        return alive_;
    }

private:
    Stream(
        NativeHandle handle,
        Backend backend,
        bool owned,
        std::shared_ptr<StreamControlBlock> alive = nullptr) noexcept
        : handle_(handle), backend_(backend), owned_(owned), alive_(std::move(alive)) {}

    void release() noexcept;

    NativeHandle handle_ = nullptr;
    Backend backend_ = Backend::Cpu;
    bool owned_ = false;
    std::shared_ptr<StreamControlBlock> alive_;
};

/// Verify that stream is a valid non-null CUDA stream before any CUDA operation.
inline void require_cuda_stream(const Stream& stream, const char* caller) {
    if (!stream.is_valid_cuda()) {
        throw std::invalid_argument(
            std::string(caller) +
            " requires a valid non-null CUDA stream (CPU or moved-from streams are not allowed)");
    }
}

/// Verify that stream is a valid non-null ROCm stream before any ROCm operation.
inline void require_rocm_stream(const Stream& stream, const char* caller) {
    if (!stream.is_valid_rocm()) {
        throw std::invalid_argument(
            std::string(caller) +
            " requires a valid non-null ROCm stream (CPU or moved-from streams are not allowed)");
    }
}

/// Verify that stream is a valid non-null GPU stream (CUDA or ROCm).
inline void require_gpu_stream(const Stream& stream, const char* caller) {
    if (!stream.is_valid_gpu()) {
        throw std::invalid_argument(
            std::string(caller) +
            " requires a valid non-null GPU stream (CPU or moved-from streams are not allowed)");
    }
}

#if TENUON_GPU_ENABLED
/// Allocate stream-ordered device memory from the Tenuon memory pool of the
/// current device. The pool keeps freed memory cached between calls. Release
/// the memory with cudaFreeAsync (hipFreeAsync on ROCm) on an ordered stream.
/// ROCm builds and devices without memory pool support use the default pool.
void gpu_malloc_async(void** ptr, std::size_t bytes, Stream::NativeHandle stream_handle);
#endif

#if TENUON_GPU_ENABLED
/// Return the multiprocessor count of the current GPU device.
/// The first query of each device reads the device attribute. Later queries read a cache.
/// Launch heuristics use the value to decide if a grid fills the device.
/// The function returns 1 if the query fails.
inline int current_device_sm_count() noexcept {
    constexpr int kMaxDevices = 64;
    static std::atomic<int> cache[kMaxDevices] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        return 1;
    }
    if (dev < kMaxDevices) {
        const int cached = cache[dev].load(std::memory_order_relaxed);
        if (cached > 0) {
            return cached;
        }
    }
    int count = 0;
#if TENUON_ROCM_ENABLED && !TENUON_CUDA_ENABLED
    if (hipDeviceGetAttribute(&count, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) {
        count = 0;
    }
#else
    if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        count = 0;
    }
#endif
    if (count <= 0) {
        return 1;
    }
    if (dev < kMaxDevices) {
        cache[dev].store(count, std::memory_order_relaxed);
    }
    return count;
}
#endif

#if TENUON_ROCM_ENABLED && !TENUON_CUDA_ENABLED
/// Return true when the current GPU device belongs to the RDNA families (gfx10, gfx11,
/// gfx12). Their float64 unit is slow, so launchers select kernels with integer arithmetic.
/// The first query of each device reads the device properties. Later queries read a cache.
inline bool current_device_is_rdna() noexcept {
    constexpr int kMaxDevices = 64;
    static std::atomic<int> cache[kMaxDevices] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0) {
        return false;
    }
    if (dev < kMaxDevices) {
        const int cached = cache[dev].load(std::memory_order_relaxed);
        if (cached != 0) {
            return cached == 2;
        }
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        return false;
    }
    const std::string_view name(prop.gcnArchName);
    const bool rdna = name.starts_with("gfx10") || name.starts_with("gfx11") || name.starts_with("gfx12");
    if (dev < kMaxDevices) {
        cache[dev].store(rdna ? 2 : 1, std::memory_order_relaxed);
    }
    return rdna;
}
#endif

}  // namespace tenuon::core
