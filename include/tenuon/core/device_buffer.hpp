// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>

#if defined(_WIN32)
    #include <malloc.h>
#endif

#include "tenuon/core/config.hpp"
#include "tenuon/core/gpu_pool.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"

namespace tenuon::core {

namespace detail {

[[nodiscard]] inline void* aligned_host_alloc(std::size_t bytes, std::size_t alignment) {
    if (bytes == 0U) {
        return nullptr;
    }
    const std::size_t padded = align_up(bytes, alignment);
#if defined(_WIN32)
    void* ptr = _aligned_malloc(padded, alignment);
#else
    void* ptr = std::aligned_alloc(alignment, padded);
#endif
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

inline void aligned_host_free(void* ptr) noexcept {
    if (ptr == nullptr) {
        return;
    }
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

[[nodiscard]] inline int current_device_id(Backend backend) {
    if (backend == Backend::Cpu) {
        return 0;
    }
#if TENUON_GPU_ENABLED
    if ((backend == Backend::Cuda && TENUON_CUDA_ENABLED) ||
        (backend == Backend::Rocm && TENUON_ROCM_ENABLED)) {
        int dev = 0;
        TENUON_GPU_CHECK(cudaGetDevice(&dev));
        return dev;
    }
    return 0;
#else
    return 0;
#endif
}

}  // namespace detail

/// Move-only RAII 128-byte-aligned buffer supporting CPU, CUDA, and ROCm backends.
/// Supports reserve() and resize() without reallocating while new_size <= capacity().
template <typename T>
class DeviceBuffer {
    static_assert(std::is_trivially_copyable_v<T>, "DeviceBuffer requires trivially copyable T");

public:
    using value_type = T;

    explicit DeviceBuffer(Backend backend = Backend::Auto)
        : backend_(resolve_backend(backend)),
          device_id_(detail::current_device_id(backend_)) {}

    DeviceBuffer(std::size_t count, const Stream& stream, Backend backend = Backend::Auto)
        : backend_(resolve_backend(backend)),
          device_id_(detail::current_device_id(backend_)) {
        resize(count, stream);
    }

    ~DeviceBuffer() noexcept {
        deallocate(nullptr);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          size_(std::exchange(other.size_, 0U)),
          capacity_(std::exchange(other.capacity_, 0U)),
          backend_(other.backend_),
          device_id_(other.device_id_),
          alloc_stream_(std::exchange(other.alloc_stream_, nullptr)),
          alloc_stream_alive_(std::move(other.alloc_stream_alive_)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            deallocate(nullptr);
            ptr_ = std::exchange(other.ptr_, nullptr);
            size_ = std::exchange(other.size_, 0U);
            capacity_ = std::exchange(other.capacity_, 0U);
            backend_ = other.backend_;
            device_id_ = other.device_id_;
            alloc_stream_ = std::exchange(other.alloc_stream_, nullptr);
            alloc_stream_alive_ = std::move(other.alloc_stream_alive_);
        }
        return *this;
    }

    /// Ensure at least new_capacity elements can be stored without reallocating.
    /// Existing active elements [0, size_) are preserved if reallocation occurs.
    void reserve(std::size_t new_capacity, const Stream& stream) {
        if (new_capacity <= capacity_) {
            return;
        }
        T* new_ptr = allocate(new_capacity, stream);
        if (size_ > 0U && ptr_ != nullptr) {
            try {
                copy_internal(new_ptr, ptr_, size_, stream);
            } catch (...) {
                free_raw(new_ptr, &stream);
                throw;
            }
        }
        deallocate(&stream);
        ptr_ = new_ptr;
        capacity_ = new_capacity;
        alloc_stream_ = stream.native_handle();
        alloc_stream_alive_ = stream.alive_token();
    }

    /// Resize logical element count. Never reallocates when new_size <= capacity().
    void resize(std::size_t new_size, const Stream& stream) {
        if (new_size > capacity_) {
            reserve(new_size, stream);
        }
        size_ = new_size;
    }

    /// Release memory explicitly on the given stream.
    void clear_and_free(const Stream& stream) noexcept {
        deallocate(&stream);
        size_ = 0U;
        capacity_ = 0U;
    }

    /// Copy count elements from host memory into this buffer.
    void copy_from_host(const T* src, std::size_t count, const Stream& stream) {
        if (count == 0U) {
            resize(0U, stream);
            return;
        }
        if (src == nullptr) {
            throw std::invalid_argument("DeviceBuffer::copy_from_host received null source pointer");
        }
        const std::size_t bytes = checked_byte_size(count, sizeof(T));
        resize(count, stream);
        if (backend_ == Backend::Cpu) {
            std::memcpy(ptr_, src, bytes);
        } else {
#if TENUON_GPU_ENABLED
            require_gpu_stream(stream, "DeviceBuffer::copy_from_host");
            TENUON_GPU_CHECK(cudaMemcpyAsync(
                ptr_, src, bytes, cudaMemcpyHostToDevice, stream.native_handle()));
#else
            (void)stream;
            throw std::runtime_error(
                backend_ == Backend::Rocm
                    ? "ROCm backend is not enabled in this build"
                    : "CUDA backend is not enabled in this build");
#endif
        }
    }

    /// Copy count elements from this buffer into host memory.
    void copy_to_host(T* dst, std::size_t count, const Stream& stream) const {
        if (count == 0U) {
            return;
        }
        if (count > size_) {
            throw std::out_of_range("DeviceBuffer::copy_to_host count exceeds buffer size");
        }
        if (dst == nullptr) {
            throw std::invalid_argument("DeviceBuffer::copy_to_host received null destination pointer");
        }
        const std::size_t bytes = checked_byte_size(count, sizeof(T));
        if (backend_ == Backend::Cpu) {
            std::memcpy(dst, ptr_, bytes);
        } else {
#if TENUON_GPU_ENABLED
            require_gpu_stream(stream, "DeviceBuffer::copy_to_host");
            TENUON_GPU_CHECK(cudaMemcpyAsync(
                dst, ptr_, bytes, cudaMemcpyDeviceToHost, stream.native_handle()));
#else
            (void)stream;
            throw std::runtime_error(
                backend_ == Backend::Rocm
                    ? "ROCm backend is not enabled in this build"
                    : "CUDA backend is not enabled in this build");
#endif
        }
    }

    /// Zero-fill active elements on the provided stream.
    void zero(const Stream& stream) {
        if (size_ == 0U || ptr_ == nullptr) {
            return;
        }
        const std::size_t bytes = checked_byte_size(size_, sizeof(T));
        if (backend_ == Backend::Cpu) {
            std::memset(ptr_, 0, bytes);
        } else {
#if TENUON_GPU_ENABLED
            require_gpu_stream(stream, "DeviceBuffer::zero");
            TENUON_GPU_CHECK(cudaMemsetAsync(ptr_, 0, bytes, stream.native_handle()));
#else
            (void)stream;
            throw std::runtime_error(
                backend_ == Backend::Rocm
                    ? "ROCm backend is not enabled in this build"
                    : "CUDA backend is not enabled in this build");
#endif
        }
    }

    [[nodiscard]] T* data() noexcept { return ptr_; }
    [[nodiscard]] const T* data() const noexcept { return ptr_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t nbytes() const noexcept { return size_ * sizeof(T); }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0U; }
    [[nodiscard]] Backend backend() const noexcept { return backend_; }
    [[nodiscard]] int device_id() const noexcept { return device_id_; }

    [[nodiscard]] Span<T> view() {
        return {ptr_, checked_index(size_, "DeviceBuffer::view")};
    }

    [[nodiscard]] Span<const T> view() const {
        return {ptr_, checked_index(size_, "DeviceBuffer::view")};
    }

    [[nodiscard]] Span<const T> cview() const {
        return {ptr_, checked_index(size_, "DeviceBuffer::cview")};
    }

private:
    [[nodiscard]] T* allocate(std::size_t count, const Stream& stream) const {
        if (count == 0U) {
            return nullptr;
        }
        const std::size_t raw_bytes = checked_byte_size(count, sizeof(T));
        const std::size_t bytes = align_up(raw_bytes, kAlignmentBytes);
        if (backend_ == Backend::Cpu) {
            return static_cast<T*>(detail::aligned_host_alloc(bytes, kAlignmentBytes));
        }
#if TENUON_GPU_ENABLED
        require_gpu_stream(stream, "DeviceBuffer::allocate");
        return static_cast<T*>(detail::gpu_allocate(bytes, stream.native_handle()));
#else
        (void)stream;
        throw std::runtime_error(
            backend_ == Backend::Rocm
                ? "ROCm backend is not enabled in this build"
                : "CUDA backend is not enabled in this build");
#endif
    }

    void copy_internal(T* dst, const T* src, std::size_t count, const Stream& stream) const {
        const std::size_t bytes = checked_byte_size(count, sizeof(T));
        if (backend_ == Backend::Cpu) {
            std::memcpy(dst, src, bytes);
        } else {
#if TENUON_GPU_ENABLED
            require_gpu_stream(stream, "DeviceBuffer::copy_internal");
            TENUON_GPU_CHECK(cudaMemcpyAsync(
                dst, src, bytes, cudaMemcpyDeviceToDevice, stream.native_handle()));
#else
            (void)dst;
            (void)src;
            (void)stream;
#endif
        }
    }

    void free_raw(T* ptr, const Stream* stream) const noexcept {
        if (ptr == nullptr) {
            return;
        }
        if (backend_ == Backend::Cpu) {
            detail::aligned_host_free(ptr);
        } else {
#if TENUON_GPU_ENABLED
            if (stream != nullptr && stream->is_valid_gpu() && stream->backend() == backend_) {
                detail::gpu_free(ptr, stream->native_handle());
            } else {
                detail::gpu_free(ptr, nullptr);
            }
#else
            (void)stream;
#endif
        }
    }

    void deallocate(const Stream* stream) noexcept {
        if (ptr_ == nullptr) {
            return;
        }
        if (backend_ == Backend::Cpu) {
            detail::aligned_host_free(ptr_);
        } else {
#if TENUON_GPU_ENABLED
            // Every GPU allocation is made with cudaMallocAsync (or the caching pool).
            // Release it on a live ordered stream when possible.
            if (stream != nullptr && stream->is_valid_gpu() && stream->backend() == backend_) {
                detail::gpu_free(ptr_, stream->native_handle());
            } else if (
                alloc_stream_ != nullptr &&
                (!alloc_stream_alive_ ||
                 alloc_stream_alive_->alive.load(std::memory_order_acquire))) {
                detail::gpu_free(ptr_, alloc_stream_);
            } else if (alloc_stream_alive_ != nullptr) {
#if TENUON_CUDA_ENABLED
                if (backend_ == Backend::Cuda && gpu_allocator() == GpuAllocator::Async) {
                    cudaEvent_t ev =
                        alloc_stream_alive_->end_event.load(std::memory_order_acquire);
                    if (ev != nullptr) {
                        detail::gpu_free_after_event(ptr_, alloc_stream_alive_->device_id, ev);
                    } else {
                        detail::gpu_free(ptr_, nullptr);
                    }
                } else {
                    detail::gpu_free(ptr_, nullptr);
                }
#else
                detail::gpu_free(ptr_, nullptr);
#endif
            } else {
                detail::gpu_free(ptr_, nullptr);
            }
#else
            (void)stream;
#endif
        }
        ptr_ = nullptr;
        alloc_stream_ = nullptr;
        alloc_stream_alive_.reset();
    }

    T* ptr_ = nullptr;
    std::size_t size_ = 0U;
    std::size_t capacity_ = 0U;
    Backend backend_ = Backend::Cpu;
    int device_id_ = 0;
    // Raw handle of the allocating stream, guarded by the stream control block.
    // If an owned or thread-cached stream has ended, deallocate orders the free
    // after the stream end event (when recorded in Async mode) or falls back to nullptr.
    Stream::NativeHandle alloc_stream_ = nullptr;
    std::shared_ptr<StreamControlBlock> alloc_stream_alive_;
};

}  // namespace tenuon::core
