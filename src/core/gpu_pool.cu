// Author: Manuel Alejandro Rodriguez Diaz, PhD
// Stream-ordered caching pool for GPU device memory (see tenuon/core/gpu_pool.hpp).

#include "tenuon/core/gpu_pool.hpp"

#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace tenuon::core {

namespace {

/// Return 1 for "async", 2 for "pool" and 0 for an unset or other TENUON_GPU_ALLOCATOR.
int read_allocator_env() noexcept {
    int choice = 0;
#ifdef _MSC_VER
    // MSVC deprecates std::getenv (C4996); _dupenv_s returns an owned copy.
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, "TENUON_GPU_ALLOCATOR") == 0 && buf != nullptr) {
        choice = (std::strcmp(buf, "async") == 0) ? 1 : ((std::strcmp(buf, "pool") == 0) ? 2 : 0);
        std::free(buf);
    }
#else
    if (const char* env = std::getenv("TENUON_GPU_ALLOCATOR")) {
        choice = (std::strcmp(env, "async") == 0) ? 1 : ((std::strcmp(env, "pool") == 0) ? 2 : 0);
    }
#endif
    return choice;
}

GpuAllocator read_allocator_choice() noexcept {
    const int env = read_allocator_env();
    if (env == 1) {
        return GpuAllocator::Async;
    }
    if (env == 2) {
        return GpuAllocator::Pool;
    }
#if TENUON_ROCM_ENABLED
    return GpuAllocator::Pool;
#else
    return GpuAllocator::Async;
#endif
}

}  // namespace

GpuAllocator gpu_allocator() noexcept {
    static const GpuAllocator choice = read_allocator_choice();
    return choice;
}

std::string gpu_allocator_name() {
    return gpu_allocator() == GpuAllocator::Pool ? "pool" : "async";
}

#if TENUON_GPU_ENABLED

namespace {

// Size classes: 512-byte steps up to 1 MiB, then 2 MiB steps. The smallest cached block that
// is large enough serves a request, when it is not larger than twice the size class or 2 MiB.
// This limit bounds the unused memory of a block. A small request can use an idle block of
// another size, because the driver is slow: with ROCm 7.2 under WSL2 the first allocation of
// a process and each allocation of 2 MiB or more need about 0.5 ms.
constexpr std::size_t kSmallStep = 512U;
constexpr std::size_t kSmallLimit = std::size_t{1} << 20U;
constexpr std::size_t kLargeStep = std::size_t{2} << 20U;

std::size_t size_class(std::size_t bytes) noexcept {
    if (bytes <= kSmallLimit) {
        return ((bytes + kSmallStep - 1U) / kSmallStep) * kSmallStep;
    }
    return ((bytes + kLargeStep - 1U) / kLargeStep) * kLargeStep;
}

// The release events only order the reuse of a block between streams of the same
// device, so a device-scope release is enough. On ROCm under WSL2, a system-scope
// release (the default) left later synchronizations of the stream about 8 ms slow.
#if TENUON_ROCM_ENABLED
constexpr unsigned int kPoolEventFlags = hipEventDisableTiming | hipEventDisableSystemFence;
#else
constexpr unsigned int kPoolEventFlags = cudaEventDisableTiming;
#endif

struct CachedBlock {
    void* ptr = nullptr;
    Stream::NativeHandle stream = nullptr;  // stream of the last free
    cudaEvent_t event = nullptr;            // recorded on that stream at free time
};

class DevicePool {
public:
    void* allocate(std::size_t bytes, Stream::NativeHandle stream) {
        const std::size_t cls = size_class(bytes);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const std::size_t limit = (2U * cls > kLargeStep) ? 2U * cls : kLargeStep;
            for (auto it = free_.lower_bound(cls); it != free_.end() && it->first <= limit; ++it) {
                CachedBlock& blk = it->second;
                bool ready = (blk.stream == stream);
                if (!ready && blk.event != nullptr) {
                    ready = (cudaEventQuery(blk.event) == cudaSuccess);
                }
                if (!ready) {
                    continue;
                }
                void* ptr = blk.ptr;
                const std::size_t blk_bytes = it->first;
                events_[ptr] = blk.event;
                free_.erase(it);
                live_[ptr] = blk_bytes;
                cached_bytes_ -= blk_bytes;
                live_bytes_ += blk_bytes;
                ++reused_;
                return ptr;
            }
        }
        void* ptr = nullptr;
        cudaError_t err = cudaMalloc(&ptr, cls);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            release_cached(/*wait=*/true);
            err = cudaMalloc(&ptr, cls);
        }
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            throw std::bad_alloc();
        }
        std::lock_guard<std::mutex> lock(mutex_);
        live_[ptr] = cls;
        live_bytes_ += cls;
        ++driver_allocations_;
        return ptr;
    }

    void release(void* ptr, Stream::NativeHandle stream) noexcept {
        std::size_t bytes = 0U;
        cudaEvent_t event = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto it = live_.find(ptr);
            if (it == live_.end()) {
                return;  // not a pool block
            }
            bytes = it->second;
            live_.erase(it);
            live_bytes_ -= bytes;
            const auto ev = events_.find(ptr);
            if (ev != events_.end()) {
                event = ev->second;
                events_.erase(ev);
            }
        }
        if (stream == nullptr) {
            // No stream: cudaFree semantics (the runtime waits for pending work).
            if (event != nullptr) {
                (void)cudaEventDestroy(event);
            }
            (void)cudaFree(ptr);
            return;
        }
        if (event == nullptr &&
            cudaEventCreateWithFlags(&event, kPoolEventFlags) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaStreamSynchronize(stream);
            (void)cudaFree(ptr);
            return;
        }
        if (detail::gpu_record_event(event, stream) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaStreamSynchronize(stream);
            (void)cudaEventDestroy(event);
            (void)cudaFree(ptr);
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        free_.emplace(bytes, CachedBlock{ptr, stream, event});
        cached_bytes_ += bytes;
    }

    void release_cached(bool wait) noexcept {
        std::vector<CachedBlock> drop;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto it = free_.begin(); it != free_.end();) {
                const bool done = (it->second.event == nullptr) ||
                                  (cudaEventQuery(it->second.event) == cudaSuccess);
                if (wait || done) {
                    cached_bytes_ -= it->first;
                    drop.push_back(it->second);
                    it = free_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (const CachedBlock& blk : drop) {
            if (blk.event != nullptr) {
                (void)cudaEventSynchronize(blk.event);
                (void)cudaEventDestroy(blk.event);
            }
            (void)cudaFree(blk.ptr);
        }
        (void)cudaGetLastError();
    }

    GpuPoolStats stats() {
        std::lock_guard<std::mutex> lock(mutex_);
        return GpuPoolStats{driver_allocations_, reused_, cached_bytes_, live_bytes_};
    }

private:
    std::mutex mutex_;
    std::multimap<std::size_t, CachedBlock> free_;
    std::unordered_map<void*, std::size_t> live_;
    std::unordered_map<void*, cudaEvent_t> events_;  // events of blocks handed out again
    std::size_t driver_allocations_ = 0U;
    std::size_t reused_ = 0U;
    std::size_t cached_bytes_ = 0U;
    std::size_t live_bytes_ = 0U;
};

DevicePool& pool_for_current_device() {
    // The pools live until process exit and are never destroyed: a destructor that
    // ran after the GPU runtime shut down would call into a dead runtime.
    static std::mutex map_mutex;
    static auto* pools = new std::unordered_map<int, DevicePool*>();
    int device = 0;
    (void)cudaGetDevice(&device);
    std::lock_guard<std::mutex> lock(map_mutex);
    DevicePool*& p = (*pools)[device];
    if (p == nullptr) {
        p = new DevicePool();
    }
    return *p;
}

}  // namespace

GpuPoolStats gpu_pool_stats() {
    if (gpu_allocator() != GpuAllocator::Pool) {
        return {};
    }
    return pool_for_current_device().stats();
}

void gpu_pool_trim() {
    if (gpu_allocator() == GpuAllocator::Pool) {
        pool_for_current_device().release_cached(/*wait=*/false);
    }
}

#if TENUON_ROCM_ENABLED && defined(_WIN32)
namespace {

// HIP on native Windows has this fault (measured with ROCm 7.13 on a Radeon RX 6600):
// when the last command of a stream is an event record, a following copy to pageable
// host memory on that stream can read old device data instead of the results of the
// kernels before the event. The fault occurs when those kernels get their device
// pointers inside by-value structs, as all Tenuon views do, and the event flags do not
// change it. Any other command after the event, for example an empty kernel, removes
// the fault.
__global__ void event_visibility_kernel() {}

}  // namespace
#endif

namespace detail {

cudaError_t gpu_record_event(cudaEvent_t event, Stream::NativeHandle stream) noexcept {
    const cudaError_t err = cudaEventRecord(event, stream);
#if TENUON_ROCM_ENABLED && defined(_WIN32)
    if (err == cudaSuccess) {
        event_visibility_kernel<<<1, 1, 0, stream>>>();
        return cudaGetLastError();
    }
#endif
    return err;
}

void* gpu_allocate(std::size_t bytes, Stream::NativeHandle stream) {
    if (bytes == 0U) {
        return nullptr;
    }
    if (gpu_allocator() == GpuAllocator::Pool) {
        return pool_for_current_device().allocate(bytes, stream);
    }
    void* ptr = nullptr;
    gpu_malloc_async(&ptr, bytes, stream);
    return ptr;
}

void gpu_free(void* ptr, Stream::NativeHandle stream) noexcept {
    if (ptr == nullptr) {
        return;
    }
    if (gpu_allocator() == GpuAllocator::Pool) {
        pool_for_current_device().release(ptr, stream);
        return;
    }
    // Free on the default stream when no stream is known. A plain cudaFree on memory of
    // the stream-ordered allocator is undefined behavior.
    (void)cudaFreeAsync(ptr, stream);
}

}  // namespace detail

#else  // !TENUON_GPU_ENABLED

GpuPoolStats gpu_pool_stats() {
    return {};
}

void gpu_pool_trim() {}

namespace detail {

void* gpu_allocate(std::size_t bytes, Stream::NativeHandle stream) {
    (void)bytes;
    (void)stream;
    throw std::runtime_error("GPU backend is not enabled in this build");
}

void gpu_free(void* ptr, Stream::NativeHandle stream) noexcept {
    (void)ptr;
    (void)stream;
}

}  // namespace detail

#endif  // TENUON_GPU_ENABLED

}  // namespace tenuon::core
