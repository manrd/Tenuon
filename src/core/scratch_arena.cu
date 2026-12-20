// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/core/scratch_arena.hpp"

#include <cstdlib>
#include <new>
#include <stdexcept>

#if defined(_WIN32)
    #include <malloc.h>
#endif

namespace tenuon::core {

void* ScratchArena::allocate_raw(
    std::size_t bytes, Backend backend, Stream::NativeHandle stream_handle) {
    if (bytes == 0U) {
        return nullptr;
    }
    const std::size_t padded = align_up(bytes, kAlignmentBytes);
    if (backend == Backend::Cpu) {
#if defined(_WIN32)
        void* ptr = _aligned_malloc(padded, kAlignmentBytes);
#else
        void* ptr = std::aligned_alloc(kAlignmentBytes, padded);
#endif
        if (ptr == nullptr) {
            throw std::bad_alloc();
        }
        return ptr;
    }
#if TENUON_GPU_ENABLED
    void* ptr = nullptr;
    TENUON_GPU_CHECK(cudaMallocAsync(&ptr, padded, stream_handle));
    return ptr;
#else
    (void)stream_handle;
    throw std::runtime_error(
        backend == Backend::Rocm
            ? "ROCm backend is not enabled in this build"
            : "CUDA backend is not enabled in this build");
#endif
}

void ScratchArena::free_raw(
    void* ptr, Backend backend, Stream::NativeHandle stream_handle) noexcept {
    if (ptr == nullptr) {
        return;
    }
    if (backend == Backend::Cpu) {
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
        return;
    }
#if TENUON_GPU_ENABLED
    (void)cudaFreeAsync(ptr, stream_handle);
#else
    (void)stream_handle;
#endif
}

}  // namespace tenuon::core
