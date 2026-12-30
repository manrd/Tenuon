// Author: Manuel Alejandro Rodriguez Diaz, PhD
// Stream-ordered caching pool for GPU device memory (see tenuon/core/gpu_pool.hpp).

#include "tenuon/core/gpu_pool.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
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

// How the pool orders the reuse of a block:
//   - The stream that freed the block can use it again at once, because of the stream order.
//   - CUDA: each free records an event. Another stream can use the block when the event is
//     complete.
//   - HIP: a free puts no command on the stream. Another stream can use the block when the
//     stream that freed it is idle or does not exist any more. An event record is a separate
//     submission to the GPU. With ROCm 7.2.1 under WSL2 it makes the next wait 20 to 35 us
//     longer, which is more than the run time of a small kernel.
//   - The per-thread handle names another stream in each thread, so it does not identify a
//     stream. A free on it records an event, and the next user waits for it on the device.
//
// HIP faults with the events of a destroyed stream (measured with ROCm 7.2.1 on Linux and
// ROCm 7.13 on Windows): hipEventQuery and hipEventSynchronize read the stream object of the
// event after its end, so they can hang or stop the process. hipStreamWaitEvent and
// hipEventDestroy do not read it. So the pool does not query an event on HIP.

struct CachedBlock {
    void* ptr = nullptr;
    Stream::NativeHandle stream = nullptr;  // stream of the last free, null when not known
    cudaEvent_t event = nullptr;            // follows the last work on the block, can be null
    bool own_stream = false;                // a Tenuon Stream object owns that stream
    std::uint64_t ending = 0U;              // not zero while Tenuon destroys that stream
};

/// Return true when a free on stream must record an event.
bool free_needs_event(Stream::NativeHandle stream) noexcept {
#if TENUON_ROCM_ENABLED
    return stream == hipStreamPerThread;
#else
    (void)stream;
    return true;
#endif
}

// The events only order the reuse of a block between streams of the same device, so a
// device-scope release is enough.
#if TENUON_ROCM_ENABLED
constexpr unsigned int kPoolEventFlags = hipEventDisableTiming | hipEventDisableSystemFence;
#else
constexpr unsigned int kPoolEventFlags = cudaEventDisableTiming;
#endif

/// Return true for success. Remove the error "not ready" of a query from the runtime.
bool query_succeeds(cudaError_t result) noexcept {
    if (result != cudaSuccess) {
        (void)cudaGetLastError();
    }
    return result == cudaSuccess;
}

#if TENUON_ROCM_ENABLED
/// Return true when the owner of stream destroyed it. hipStreamGetDevice is the stream query
/// that compares the handle with the list of the existing streams.
bool stream_ended(Stream::NativeHandle stream) noexcept {
    hipDevice_t device = 0;
    return !query_succeeds(hipStreamGetDevice(stream, &device));
}
#endif

/// Return true when no work uses blk any more. False also means "not known". The caller holds
/// the mutex of the pool, so Tenuon does not destroy blk.stream during the call.
bool is_idle(const CachedBlock& blk) noexcept {
    if (blk.ending != 0U) {
        return false;
    }
#if TENUON_ROCM_ENABLED
    if (blk.event != nullptr) {
        return false;
    }
    if (blk.stream == nullptr) {
        return true;
    }
    // Another thread can destroy an external stream at any time, so a query of it is not safe.
    // Its owner waits for its work before the destroy (see gpu_pool.hpp).
    return blk.own_stream ? query_succeeds(hipStreamQuery(blk.stream)) : stream_ended(blk.stream);
#else
    return query_succeeds(cudaEventQuery(blk.event));
#endif
}

/// Return true when work on stream can use blk from now on. The stream of the last free is
/// another one.
bool make_ready(const CachedBlock& blk, Stream::NativeHandle stream) noexcept {
#if TENUON_ROCM_ENABLED
    if (blk.event != nullptr && blk.ending == 0U) {
        return query_succeeds(hipStreamWaitEvent(stream, blk.event, 0));
    }
#else
    (void)stream;
#endif
    return is_idle(blk);
}

/// Return true when gpu_pool_trim() can give blk back to the driver. HIP has no safe query for
/// the blocks of external streams, so the driver waits for the work of the device there.
bool can_trim(const CachedBlock& blk) noexcept {
#if TENUON_ROCM_ENABLED
    if (blk.event != nullptr || (blk.stream != nullptr && !blk.own_stream)) {
        return blk.ending == 0U;
    }
#endif
    return is_idle(blk);
}

class DevicePool {
    using FreeList = std::multimap<std::size_t, CachedBlock>;

public:
    explicit DevicePool(int device_id) noexcept : device_id_(device_id) {}

    [[nodiscard]] int device_id() const noexcept { return device_id_; }

    [[nodiscard]] bool owns_live(void* ptr) noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return live_.count(ptr) != 0U;
    }

    void* allocate(std::size_t bytes, Stream::NativeHandle stream) {
        const std::size_t cls = size_class(bytes);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto first = free_.lower_bound(cls);
            const auto last = free_.upper_bound((2U * cls > kLargeStep) ? 2U * cls : kLargeStep);
            // A block of the same stream needs no query of the runtime, so look for it first.
            auto it = std::find_if(first, last, [stream](const FreeList::value_type& entry) {
                return stream != nullptr && entry.second.stream == stream;
            });
            if (it == last) {
                it = std::find_if(first, last, [stream](const FreeList::value_type& entry) {
                    return make_ready(entry.second, stream);
                });
            }
            if (it != last) {
                void* ptr = it->second.ptr;
                const std::size_t blk_bytes = it->first;
                if (it->second.event != nullptr) {
                    events_[ptr] = it->second.event;
                }
                live_[ptr] = blk_bytes;
                free_.erase(it);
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

    /// Free ptr, ordered on stream. Return false when ptr is not a block of this pool.
    bool release(void* ptr, Stream::NativeHandle stream, bool own_stream) noexcept {
        std::size_t bytes = 0U;
        cudaEvent_t event = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto it = live_.find(ptr);
            if (it == live_.end()) {
                return false;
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
            return true;
        }
        if (!free_needs_event(stream)) {
            if (event != nullptr) {
                (void)cudaEventDestroy(event);
                event = nullptr;
            }
        } else if ((event == nullptr &&
                    cudaEventCreateWithFlags(&event, kPoolEventFlags) != cudaSuccess) ||
                   detail::gpu_record_event(event, stream) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaStreamSynchronize(stream);
            if (event != nullptr) {
                (void)cudaEventDestroy(event);
            }
            (void)cudaFree(ptr);
            return true;
        }
        const Stream::NativeHandle key = (stream == cudaStreamPerThread) ? nullptr : stream;
        std::lock_guard<std::mutex> lock(mutex_);
        free_.emplace(bytes, CachedBlock{ptr, key, event, own_stream, 0U});
        cached_bytes_ += bytes;
        return true;
    }

    /// Take the blocks of a stream out of use while Tenuon destroys the stream.
    void begin_stream_end(Stream::NativeHandle stream, std::uint64_t ticket) noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& entry : free_) {
            CachedBlock& blk = entry.second;
            if (blk.stream == stream && blk.ending == 0U) {
                blk.stream = nullptr;
                blk.ending = ticket;
            }
        }
    }

    /// Give the blocks of begin_stream_end() back to all streams.
    void finish_stream_end(std::uint64_t ticket) noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& entry : free_) {
            if (entry.second.ending == ticket) {
                entry.second.ending = 0U;
            }
        }
    }

    /// Give the idle blocks back to the driver. With wait, also give back the blocks with
    /// pending work.
    void release_cached(bool wait) noexcept {
        std::vector<CachedBlock> drop;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto it = free_.begin(); it != free_.end();) {
                if (it->second.ending != 0U || (!wait && !can_trim(it->second))) {
                    ++it;
                } else {
                    cached_bytes_ -= it->first;
                    drop.push_back(it->second);
                    it = free_.erase(it);
                }
            }
        }
        for (const CachedBlock& blk : drop) {
            if (blk.event != nullptr) {
                (void)cudaEventDestroy(blk.event);
            }
            (void)cudaFree(blk.ptr);  // the runtime waits for pending work
        }
        (void)cudaGetLastError();
    }

    GpuPoolStats stats() {
        std::lock_guard<std::mutex> lock(mutex_);
        return GpuPoolStats{driver_allocations_, reused_, cached_bytes_, live_bytes_};
    }

private:
    int device_id_ = 0;
    std::mutex mutex_;
    FreeList free_;
    std::unordered_map<void*, std::size_t> live_;
    std::unordered_map<void*, cudaEvent_t> events_;  // events of blocks handed out again
    std::size_t driver_allocations_ = 0U;
    std::size_t reused_ = 0U;
    std::size_t cached_bytes_ = 0U;
    std::size_t live_bytes_ = 0U;
};

// The pools of all devices and the streams that Tenuon Stream objects own. The object lives
// until process exit and is never destroyed: a destructor that ran after the GPU runtime
// shut down would call into a dead runtime, and the stream of a thread can end late.
struct PoolRegistry {
    std::mutex mutex;
    std::condition_variable cv;
    std::unordered_map<int, DevicePool*> pools;
    std::unordered_set<Stream::NativeHandle> own_streams;
    std::unordered_set<Stream::NativeHandle> ending_streams;
    std::unordered_map<Stream::NativeHandle, std::size_t> active_frees;
    std::uint64_t tickets = 0U;  // number of streams that Tenuon destroyed
};

struct ScopedDeviceGuard {
    int prev = 0;
    bool switched = false;

    explicit ScopedDeviceGuard(int target) noexcept {
        if (cudaGetDevice(&prev) == cudaSuccess && prev != target) {
            if (cudaSetDevice(target) == cudaSuccess) {
                switched = true;
            }
        }
    }

    ~ScopedDeviceGuard() noexcept {
        if (switched) {
            (void)cudaSetDevice(prev);
        }
    }

    ScopedDeviceGuard(const ScopedDeviceGuard&) = delete;
    ScopedDeviceGuard& operator=(const ScopedDeviceGuard&) = delete;
};

PoolRegistry& registry() {
    static auto* r = new PoolRegistry();
    return *r;
}

DevicePool& pool_for_device(int device) {
    PoolRegistry& reg = registry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    DevicePool*& p = reg.pools[device];
    if (p == nullptr) {
        p = new DevicePool(device);
    }
    return *p;
}

DevicePool& pool_for_current_device() {
    int device = 0;
    (void)cudaGetDevice(&device);
    return pool_for_device(device);
}

std::vector<DevicePool*> all_pools() {
    PoolRegistry& reg = registry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    std::vector<DevicePool*> pools;
    for (const auto& entry : reg.pools) {
        pools.push_back(entry.second);
    }
    return pools;
}

DevicePool* find_owner_pool(void* ptr, int current_device) noexcept {
    DevicePool& current = pool_for_device(current_device);
    if (current.owns_live(ptr)) {
        return &current;
    }
    for (DevicePool* pool : all_pools()) {
        if (pool != &current && pool->owns_live(ptr)) {
            return pool;
        }
    }
    return nullptr;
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
        int caller_device = 0;
        (void)cudaGetDevice(&caller_device);
        DevicePool* owner_pool = find_owner_pool(ptr, caller_device);
        if (owner_pool == nullptr) {
            return;
        }
        const int owner_device = owner_pool->device_id();
        // Never record an event on a foreign device's stream.
        if (caller_device != owner_device) {
            stream = nullptr;
        }
        ScopedDeviceGuard guard(owner_device);

        PoolRegistry& reg = registry();
        bool own_stream = false;
        bool tracked = false;
        Stream::NativeHandle tracked_stream = stream;
        if (stream != nullptr) {
            std::lock_guard<std::mutex> lock(reg.mutex);
            if (reg.ending_streams.count(stream) != 0U) {
                stream = nullptr;
            } else if (reg.own_streams.count(stream) != 0U) {
                own_stream = true;
                tracked = true;
                ++reg.active_frees[stream];
            }
        }
#if TENUON_ROCM_ENABLED
        // An event record on a destroyed stream stops the process. This can occur when a
        // buffer lives longer than its stream. Such a block goes back to the driver.
        if (stream != nullptr && !own_stream && stream_ended(stream)) {
            stream = nullptr;
        }
#endif
        owner_pool->release(ptr, stream, own_stream);
        if (tracked) {
            std::lock_guard<std::mutex> lock(reg.mutex);
            const auto it = reg.active_frees.find(tracked_stream);
            if (it != reg.active_frees.end()) {
                if (it->second <= 1U) {
                    reg.active_frees.erase(it);
                    reg.cv.notify_all();
                } else {
                    --it->second;
                }
            }
        }
        return;
    }
    // Free on the default stream when no stream is known. A plain cudaFree on memory of
    // the stream-ordered allocator is undefined behavior.
    (void)cudaFreeAsync(ptr, stream);
}

void gpu_free_after_event(void* ptr, int device_id, cudaEvent_t event) noexcept {
    if (ptr == nullptr) {
        return;
    }
    ScopedDeviceGuard guard(device_id);
    if (gpu_allocator() == GpuAllocator::Pool || event == nullptr) {
        gpu_free(ptr, nullptr);
        return;
    }
#if TENUON_CUDA_ENABLED
    (void)cudaStreamWaitEvent(nullptr, event, 0);
    (void)cudaFreeAsync(ptr, nullptr);
    (void)cudaGetLastError();
#else
    (void)event;
    (void)cudaFreeAsync(ptr, nullptr);
#endif
}

void gpu_pool_add_stream(Stream::NativeHandle stream) noexcept {
    if (gpu_allocator() != GpuAllocator::Pool) {
        return;
    }
    try {
        PoolRegistry& reg = registry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        reg.own_streams.insert(stream);
    } catch (const std::bad_alloc&) {
        // The pool then uses the rules of an external stream, which are also safe.
    }
}

void gpu_destroy_stream(Stream::NativeHandle stream) noexcept {
    if (gpu_allocator() != GpuAllocator::Pool) {
        (void)cudaStreamDestroy(stream);
        return;
    }
    // The runtime can give the handle to a new stream directly after the destroy, so the ticket
    // and not the handle identifies the blocks of the old stream. No mutex is held during the
    // destroy, because HIP waits there for the work of the stream.
    PoolRegistry& reg = registry();
    std::uint64_t ticket = 0U;
    {
        std::unique_lock<std::mutex> lock(reg.mutex);
        reg.own_streams.erase(stream);
        reg.ending_streams.insert(stream);
        reg.cv.wait(lock, [&reg, stream] {
            return reg.active_frees.count(stream) == 0U;
        });
        ticket = ++reg.tickets;
        for (const auto& entry : reg.pools) {
            entry.second->begin_stream_end(stream, ticket);
        }
    }
#if TENUON_ROCM_ENABLED
    // The blocks have no events. hipStreamDestroy waits for the work of the stream (measured with
    // the versions above), but its documentation does not promise this, so wait here.
    (void)hipStreamSynchronize(stream);
#endif
    (void)cudaStreamDestroy(stream);
    std::lock_guard<std::mutex> lock(reg.mutex);
    reg.ending_streams.erase(stream);
    for (const auto& entry : reg.pools) {
        entry.second->finish_stream_end(ticket);
    }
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

void gpu_pool_add_stream(Stream::NativeHandle stream) noexcept {
    (void)stream;
}

void gpu_destroy_stream(Stream::NativeHandle stream) noexcept {
    (void)stream;
}

}  // namespace detail

#endif  // TENUON_GPU_ENABLED

}  // namespace tenuon::core
