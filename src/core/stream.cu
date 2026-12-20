// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/core/stream.hpp"

#include <stdexcept>
#include <utility>

namespace tenuon::core {

Stream::Stream(Backend backend, bool blocking)
    : handle_(nullptr), backend_(resolve_backend(backend)), owned_(false) {
    if (backend_ == Backend::Cuda) {
#if TENUON_CUDA_ENABLED
        const unsigned int flags = blocking ? cudaStreamDefault : cudaStreamNonBlocking;
        TENUON_GPU_CHECK(cudaStreamCreateWithFlags(&handle_, flags));
        owned_ = true;
#else
        (void)blocking;
        throw std::runtime_error("Cannot create a CUDA stream when TENUON_ENABLE_CUDA is OFF");
#endif
    } else if (backend_ == Backend::Rocm) {
#if TENUON_ROCM_ENABLED
        const unsigned int flags = blocking ? hipStreamDefault : hipStreamNonBlocking;
        TENUON_GPU_CHECK(hipStreamCreateWithFlags(&handle_, flags));
        owned_ = true;
#else
        (void)blocking;
        throw std::runtime_error("Cannot create a ROCm stream when TENUON_ENABLE_ROCM is OFF");
#endif
    }
}

Stream Stream::from_external(NativeHandle handle, Backend backend) {
    if (backend == Backend::Auto) {
        throw std::invalid_argument(
            "Stream::from_external requires concrete Backend (Cpu, Cuda, or Rocm)");
    }
    if (is_gpu_backend(backend) && handle == nullptr) {
        throw std::invalid_argument(
            "Stream::from_external requires a non-null GPU stream handle (legacy stream 0 is disallowed)");
    }
    return Stream(handle, backend, false);
}

const Stream& Stream::thread_blocking_cuda() {
#if TENUON_CUDA_ENABLED
    thread_local Stream cached(Backend::Cuda, /*blocking=*/true);
    return cached;
#else
    throw std::runtime_error("CUDA backend is not enabled in this build");
#endif
}

const Stream& Stream::thread_blocking_rocm() {
#if TENUON_ROCM_ENABLED
    thread_local Stream cached(Backend::Rocm, /*blocking=*/true);
    return cached;
#else
    throw std::runtime_error("ROCm backend is not enabled in this build");
#endif
}

const Stream& Stream::thread_blocking_gpu(Backend backend) {
    if (backend == Backend::Cuda) {
        return thread_blocking_cuda();
    }
    if (backend == Backend::Rocm) {
        return thread_blocking_rocm();
    }
    throw std::invalid_argument("Stream::thread_blocking_gpu requires Backend::Cuda or Backend::Rocm");
}

Stream::~Stream() noexcept {
    release();
}

Stream::Stream(Stream&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)),
      backend_(std::exchange(other.backend_, Backend::Cpu)),
      owned_(std::exchange(other.owned_, false)) {}

Stream& Stream::operator=(Stream&& other) noexcept {
    if (this != &other) {
        release();
        handle_ = std::exchange(other.handle_, nullptr);
        backend_ = std::exchange(other.backend_, Backend::Cpu);
        owned_ = std::exchange(other.owned_, false);
    }
    return *this;
}

void Stream::synchronize() const {
    if (backend_ == Backend::Cuda) {
#if TENUON_CUDA_ENABLED
        require_cuda_stream(*this, "Stream::synchronize");
        TENUON_GPU_CHECK(cudaStreamSynchronize(handle_));
#else
        throw std::runtime_error("Cannot synchronize a CUDA stream when TENUON_ENABLE_CUDA is OFF");
#endif
    } else if (backend_ == Backend::Rocm) {
#if TENUON_ROCM_ENABLED
        require_rocm_stream(*this, "Stream::synchronize");
        TENUON_GPU_CHECK(hipStreamSynchronize(handle_));
#else
        throw std::runtime_error("Cannot synchronize a ROCm stream when TENUON_ENABLE_ROCM is OFF");
#endif
    }
}

void Stream::release() noexcept {
    if (owned_ && is_gpu_backend(backend_) && handle_ != nullptr) {
#if TENUON_GPU_ENABLED
        (void)cudaStreamDestroy(handle_);
#endif
    }
    handle_ = nullptr;
    backend_ = Backend::Cpu;
    owned_ = false;
}

}  // namespace tenuon::core
