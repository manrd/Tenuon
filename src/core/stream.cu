#include "tenuon/core/stream.hpp"

#include <stdexcept>
#include <utility>

namespace tenuon::core {

Stream::Stream(Backend backend)
    : handle_(nullptr), backend_(resolve_backend(backend)), owned_(false) {
    if (backend_ == Backend::Cuda) {
#if TENUON_CUDA_ENABLED
        TENUON_CUDA_CHECK(cudaStreamCreateWithFlags(&handle_, cudaStreamNonBlocking));
        owned_ = true;
#else
        throw std::runtime_error("Cannot create a CUDA stream when TENUON_ENABLE_CUDA is OFF");
#endif
    }
}

Stream Stream::from_external(NativeHandle handle, Backend backend) noexcept {
    return Stream(handle, backend, false);
}

Stream::~Stream() noexcept {
    release();
}

Stream::Stream(Stream&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)),
      backend_(other.backend_),
      owned_(std::exchange(other.owned_, false)) {}

Stream& Stream::operator=(Stream&& other) noexcept {
    if (this != &other) {
        release();
        handle_ = std::exchange(other.handle_, nullptr);
        backend_ = other.backend_;
        owned_ = std::exchange(other.owned_, false);
    }
    return *this;
}

void Stream::synchronize() const {
    if (backend_ == Backend::Cuda) {
#if TENUON_CUDA_ENABLED
        TENUON_CUDA_CHECK(cudaStreamSynchronize(handle_));
#else
        throw std::runtime_error("Cannot synchronize a CUDA stream when TENUON_ENABLE_CUDA is OFF");
#endif
    }
}

void Stream::release() noexcept {
    if (owned_ && backend_ == Backend::Cuda && handle_ != nullptr) {
#if TENUON_CUDA_ENABLED
        (void)cudaStreamDestroy(handle_);
#endif
    }
    handle_ = nullptr;
    owned_ = false;
}

}  // namespace tenuon::core
