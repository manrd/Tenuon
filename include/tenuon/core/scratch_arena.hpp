// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

#include <cstddef>
#include <type_traits>
#include <utility>

#include "tenuon/core/config.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"

namespace tenuon::core {

class ScratchArena;

/// RAII handle for a temporary stream-ordered scratch allocation.
template <typename T>
class ScratchAllocation {
    static_assert(std::is_trivially_copyable_v<T>, "ScratchAllocation requires trivially copyable T");

public:
    ScratchAllocation() noexcept = default;

    ScratchAllocation(
        void* ptr, std::size_t count, Backend backend, Stream::NativeHandle stream_handle) noexcept
        : ptr_(static_cast<T*>(ptr)),
          count_(count),
          backend_(backend),
          stream_handle_(stream_handle) {}

    ~ScratchAllocation() noexcept {
        release();
    }

    ScratchAllocation(const ScratchAllocation&) = delete;
    ScratchAllocation& operator=(const ScratchAllocation&) = delete;

    ScratchAllocation(ScratchAllocation&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          count_(std::exchange(other.count_, 0U)),
          backend_(other.backend_),
          stream_handle_(std::exchange(other.stream_handle_, nullptr)) {}

    ScratchAllocation& operator=(ScratchAllocation&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = std::exchange(other.ptr_, nullptr);
            count_ = std::exchange(other.count_, 0U);
            backend_ = other.backend_;
            stream_handle_ = std::exchange(other.stream_handle_, nullptr);
        }
        return *this;
    }

    [[nodiscard]] T* data() noexcept { return ptr_; }
    [[nodiscard]] const T* data() const noexcept { return ptr_; }
    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] bool empty() const noexcept { return count_ == 0U; }

    [[nodiscard]] Span<T> view() noexcept {
        return {ptr_, static_cast<Index>(count_)};
    }

    [[nodiscard]] Span<const T> view() const noexcept {
        return {ptr_, static_cast<Index>(count_)};
    }

private:
    void release() noexcept;

    T* ptr_ = nullptr;
    std::size_t count_ = 0U;
    Backend backend_ = Backend::Cpu;
    Stream::NativeHandle stream_handle_ = nullptr;
};

/// Stream-ordered temporary scratch memory pool.
/// Uses the GPU allocator of gpu_pool.hpp (Tenuon pool or cudaMallocAsync/hipMallocAsync)
/// on GPU and 128-byte-aligned allocation on CPU.
class ScratchArena {
public:
    explicit ScratchArena(Backend backend = Backend::Auto) noexcept
        : backend_(resolve_backend(backend)) {}

    [[nodiscard]] Backend backend() const noexcept { return backend_; }

    [[nodiscard]] static void* allocate_raw(
        std::size_t bytes, Backend backend, Stream::NativeHandle stream_handle);

    static void free_raw(
        void* ptr, Backend backend, Stream::NativeHandle stream_handle) noexcept;

    template <typename T>
    [[nodiscard]] ScratchAllocation<T> allocate(std::size_t count, const Stream& stream) const {
        if (count == 0U) {
            return {};
        }
        if (is_gpu_backend(backend_)) {
            require_gpu_stream(stream, "ScratchArena::allocate");
        }
        const std::size_t raw_bytes = checked_byte_size(count, sizeof(T));
        const std::size_t bytes = align_up(raw_bytes, kAlignmentBytes);
        void* raw = allocate_raw(bytes, backend_, stream.native_handle());
        return ScratchAllocation<T>(raw, count, backend_, stream.native_handle());
    }

private:
    Backend backend_ = Backend::Cpu;
};

template <typename T>
void ScratchAllocation<T>::release() noexcept {
    if (ptr_ != nullptr) {
        ScratchArena::free_raw(ptr_, backend_, stream_handle_);
        ptr_ = nullptr;
        count_ = 0U;
        stream_handle_ = nullptr;
    }
}

}  // namespace tenuon::core
