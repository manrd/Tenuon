// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include "tenuon/core/config.hpp"

namespace tenuon::core {

/// RAII wrapper around an explicit execution stream.
/// Owns a CUDA stream when constructed on CUDA, or wraps an external stream
/// handle without taking ownership. Acts as a lightweight no-op on CPU builds.
class Stream {
public:
#if TENUON_CUDA_ENABLED
    using NativeHandle = cudaStream_t;
#else
    using NativeHandle = void*;
#endif

    /// Create a new owned execution stream.
    /// When blocking is false (default), CUDA streams use cudaStreamNonBlocking.
    /// When blocking is true, CUDA streams synchronize with the legacy default stream.
    explicit Stream(Backend backend = Backend::Auto, bool blocking = false);

    /// Wrap an existing external stream handle without taking ownership.
    /// For Backend::Cuda, handle must be non-null to prevent accidental legacy stream 0 launches.
    [[nodiscard]] static Stream from_external(NativeHandle handle, Backend backend = Backend::Cuda);

    /// Return a per-thread cached blocking CUDA stream for safe Python default interop
    /// with producers (PyTorch, CuPy) operating on the legacy default stream.
    [[nodiscard]] static const Stream& thread_blocking_cuda();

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
    [[nodiscard]] bool is_valid_cuda() const noexcept {
        return backend_ == Backend::Cuda && handle_ != nullptr;
    }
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

/// Verify that stream is a valid non-null CUDA stream before any CUDA operation.
inline void require_cuda_stream(const Stream& stream, const char* caller) {
    if (!stream.is_valid_cuda()) {
        throw std::invalid_argument(
            std::string(caller) +
            " requires a valid non-null CUDA stream (CPU or moved-from streams are not allowed)");
    }
}

}  // namespace tenuon::core
