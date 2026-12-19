#pragma once

#include <cstdint>
#include <utility>

#include "tenuon/core/config.hpp"

namespace tenuon::core {

/// RAII wrapper around an explicit execution stream.
/// Owns a non-blocking CUDA stream when constructed on CUDA, or wraps an external
/// stream handle without taking ownership. Acts as a lightweight no-op on CPU-only builds.
class Stream {
public:
#if TENUON_CUDA_ENABLED
    using NativeHandle = cudaStream_t;
#else
    using NativeHandle = void*;
#endif

    /// Create a new owned execution stream.
    explicit Stream(Backend backend = Backend::Auto);

    /// Wrap an existing external stream handle without taking ownership.
    [[nodiscard]] static Stream from_external(NativeHandle handle, Backend backend = Backend::Cuda) noexcept;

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
    [[nodiscard]] NativeHandle native_handle() const noexcept { return handle_; }
    [[nodiscard]] std::uintptr_t raw_handle() const noexcept {
        return reinterpret_cast<std::uintptr_t>(handle_);
    }

private:
    Stream(NativeHandle handle, Backend backend, bool owned) noexcept
        : handle_(handle), backend_(backend), owned_(owned) {}

    void release() noexcept;

    NativeHandle handle_ = nullptr;
    Backend backend_ = Backend::Cpu;
    bool owned_ = false;
};

}  // namespace tenuon::core
