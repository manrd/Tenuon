#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>

#if defined(_WIN32)
    #include <malloc.h>
#endif

#include "tenuon/core/config.hpp"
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

}  // namespace detail

/// Move-only RAII 128-byte-aligned buffer supporting CPU and CUDA backends.
/// Supports reserve() and resize() without reallocating while new_size <= capacity().
template <typename T>
class DeviceBuffer {
    static_assert(std::is_trivially_copyable_v<T>, "DeviceBuffer requires trivially copyable T");

public:
    using value_type = T;

    explicit DeviceBuffer(Backend backend = Backend::Auto) noexcept
        : backend_(resolve_backend(backend)) {}

    DeviceBuffer(std::size_t count, const Stream& stream, Backend backend = Backend::Auto)
        : backend_(resolve_backend(backend)) {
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
          backend_(other.backend_) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            deallocate(nullptr);
            ptr_ = std::exchange(other.ptr_, nullptr);
            size_ = std::exchange(other.size_, 0U);
            capacity_ = std::exchange(other.capacity_, 0U);
            backend_ = other.backend_;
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
            copy_internal(new_ptr, ptr_, size_, stream);
        }
        deallocate(&stream);
        ptr_ = new_ptr;
        capacity_ = new_capacity;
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
        resize(count, stream);
        if (backend_ == Backend::Cpu) {
            std::memcpy(ptr_, src, count * sizeof(T));
        } else {
#if TENUON_CUDA_ENABLED
            TENUON_CUDA_CHECK(cudaMemcpyAsync(
                ptr_, src, count * sizeof(T), cudaMemcpyHostToDevice, stream.native_handle()));
#else
            throw std::runtime_error("CUDA backend is not enabled in this build");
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
        if (backend_ == Backend::Cpu) {
            std::memcpy(dst, ptr_, count * sizeof(T));
        } else {
#if TENUON_CUDA_ENABLED
            TENUON_CUDA_CHECK(cudaMemcpyAsync(
                dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost, stream.native_handle()));
#else
            (void)stream;
            throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
        }
    }

    /// Zero-fill active elements on the provided stream.
    void zero(const Stream& stream) {
        if (size_ == 0U || ptr_ == nullptr) {
            return;
        }
        if (backend_ == Backend::Cpu) {
            std::memset(ptr_, 0, size_ * sizeof(T));
        } else {
#if TENUON_CUDA_ENABLED
            TENUON_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, size_ * sizeof(T), stream.native_handle()));
#else
            (void)stream;
            throw std::runtime_error("CUDA backend is not enabled in this build");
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

    [[nodiscard]] Span<T> view() noexcept {
        return {ptr_, static_cast<Index>(size_)};
    }

    [[nodiscard]] Span<const T> view() const noexcept {
        return {ptr_, static_cast<Index>(size_)};
    }

    [[nodiscard]] Span<const T> cview() const noexcept {
        return {ptr_, static_cast<Index>(size_)};
    }

private:
    [[nodiscard]] T* allocate(std::size_t count, const Stream& stream) const {
        if (count == 0U) {
            return nullptr;
        }
        const std::size_t bytes = align_up(count * sizeof(T), kAlignmentBytes);
        if (backend_ == Backend::Cpu) {
            return static_cast<T*>(detail::aligned_host_alloc(bytes, kAlignmentBytes));
        }
#if TENUON_CUDA_ENABLED
        void* raw = nullptr;
        TENUON_CUDA_CHECK(cudaMallocAsync(&raw, bytes, stream.native_handle()));
        return static_cast<T*>(raw);
#else
        (void)stream;
        throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
    }

    void copy_internal(T* dst, const T* src, std::size_t count, const Stream& stream) const {
        if (backend_ == Backend::Cpu) {
            std::memcpy(dst, src, count * sizeof(T));
        } else {
#if TENUON_CUDA_ENABLED
            TENUON_CUDA_CHECK(cudaMemcpyAsync(
                dst, src, count * sizeof(T), cudaMemcpyDeviceToDevice, stream.native_handle()));
#else
            (void)dst;
            (void)src;
            (void)count;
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
#if TENUON_CUDA_ENABLED
            if (stream != nullptr && stream->is_cuda()) {
                (void)cudaFreeAsync(ptr_, stream->native_handle());
            } else {
                (void)cudaFree(ptr_);
            }
#else
            (void)stream;
#endif
        }
        ptr_ = nullptr;
    }

    T* ptr_ = nullptr;
    std::size_t size_ = 0U;
    std::size_t capacity_ = 0U;
    Backend backend_ = Backend::Cpu;
};

}  // namespace tenuon::core
