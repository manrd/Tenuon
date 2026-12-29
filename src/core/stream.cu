// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/core/stream.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tenuon/core/gpu_pool.hpp"

namespace tenuon::core {

#if TENUON_CUDA_ENABLED
namespace {

// Pool of retired per-thread blocking CUDA streams, keyed by device ID.
// Never call cudaStreamDestroy() inside a thread_local destructor on Windows:
// the MSVC CRT runs thread_local destructors under the loader lock during
// thread exit, which deadlocks with concurrent CUDA stream-ordered memory pool
// operations on other threads (reproduced on CUDA 12.6.3 / WDDM).
// Retired streams are kept alive and reused by later threads on the same device.
struct CudaBlockingFreelist {
    std::mutex mutex;
    std::unordered_map<int, std::vector<Stream::NativeHandle>> streams;
};

CudaBlockingFreelist& cuda_blocking_freelist() {
    static auto* fl = new CudaBlockingFreelist();
    return *fl;
}

}  // namespace
#endif

Stream::Stream(Backend backend, bool blocking)
    : handle_(nullptr), backend_(resolve_backend(backend)), owned_(false) {
    if (backend_ == Backend::Cuda) {
#if TENUON_CUDA_ENABLED
        const unsigned int flags = blocking ? cudaStreamDefault : cudaStreamNonBlocking;
        TENUON_GPU_CHECK(cudaStreamCreateWithFlags(&handle_, flags));
        owned_ = true;
        alive_ = std::make_shared<std::atomic<bool>>(true);
        detail::gpu_pool_add_stream(handle_);
#else
        (void)blocking;
        throw std::runtime_error("Cannot create a CUDA stream when TENUON_ENABLE_CUDA is OFF");
#endif
    } else if (backend_ == Backend::Rocm) {
#if TENUON_ROCM_ENABLED
        const unsigned int flags = blocking ? hipStreamDefault : hipStreamNonBlocking;
        TENUON_GPU_CHECK(hipStreamCreateWithFlags(&handle_, flags));
        owned_ = true;
        alive_ = std::make_shared<std::atomic<bool>>(true);
        detail::gpu_pool_add_stream(handle_);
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
    struct CachedCudaBlockingStream {
        int device_id = 0;
        std::shared_ptr<std::atomic<bool>> alive;
        Stream stream;

        CachedCudaBlockingStream()
            : alive(std::make_shared<std::atomic<bool>>(true)),
              stream(Backend::Cpu) {
            TENUON_GPU_CHECK(cudaGetDevice(&device_id));
            NativeHandle handle = nullptr;
            {
                CudaBlockingFreelist& fl = cuda_blocking_freelist();
                std::lock_guard<std::mutex> lock(fl.mutex);
                const auto it = fl.streams.find(device_id);
                if (it != fl.streams.end() && !it->second.empty()) {
                    handle = it->second.back();
                    it->second.pop_back();
                }
            }
            if (handle == nullptr) {
                TENUON_GPU_CHECK(cudaStreamCreateWithFlags(&handle, cudaStreamDefault));
                detail::gpu_pool_add_stream(handle);
            }
            stream = Stream(handle, Backend::Cuda, /*owned=*/false, alive);
        }

        ~CachedCudaBlockingStream() noexcept {
            if (alive != nullptr) {
                alive->store(false, std::memory_order_release);
            }
            const NativeHandle handle = stream.native_handle();
            if (handle == nullptr) {
                return;
            }
            try {
                CudaBlockingFreelist& fl = cuda_blocking_freelist();
                std::lock_guard<std::mutex> lock(fl.mutex);
                fl.streams[device_id].push_back(handle);
            } catch (const std::bad_alloc&) {
                // Keep the handle alive instead of destroying it during thread teardown.
            }
        }
    };

    thread_local CachedCudaBlockingStream cached;
    return cached.stream;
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
      owned_(std::exchange(other.owned_, false)),
      alive_(std::move(other.alive_)) {}

Stream& Stream::operator=(Stream&& other) noexcept {
    if (this != &other) {
        release();
        handle_ = std::exchange(other.handle_, nullptr);
        backend_ = std::exchange(other.backend_, Backend::Cpu);
        owned_ = std::exchange(other.owned_, false);
        alive_ = std::move(other.alive_);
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
    if (alive_ != nullptr) {
        alive_->store(false, std::memory_order_release);
        alive_.reset();
    }
    if (owned_ && is_gpu_backend(backend_) && handle_ != nullptr) {
#if TENUON_GPU_ENABLED
        detail::gpu_destroy_stream(handle_);
#endif
    }
    handle_ = nullptr;
    backend_ = Backend::Cpu;
    owned_ = false;
}

#if TENUON_GPU_ENABLED
#if TENUON_CUDA_ENABLED
namespace {

// One stream-ordered memory pool per device, owned by Tenuon.
// The CUDA default pool has a release threshold of zero: it gives its free
// memory back to the operating system at every synchronization, so the next
// allocation must map new pages. On some drivers that costs milliseconds per
// call. The Tenuon pool keeps up to one quarter of the device memory cached
// (CUDA C++ Programming Guide, "Stream Ordered Memory Allocator", physical
// page caching behavior). The pool does not change the default pool that
// other libraries in the same process use.
constexpr int kMaxPoolDevices = 64;
std::atomic<cudaMemPool_t> g_pools[kMaxPoolDevices] = {};
std::mutex g_pool_mutex;

cudaMemPool_t tenuon_device_pool(int dev) {
    if (dev < 0 || dev >= kMaxPoolDevices) {
        return nullptr;
    }
    cudaMemPool_t pool = g_pools[dev].load(std::memory_order_acquire);
    if (pool != nullptr) {
        return pool;
    }
    const std::lock_guard<std::mutex> lock(g_pool_mutex);
    pool = g_pools[dev].load(std::memory_order_acquire);
    if (pool != nullptr) {
        return pool;
    }
    int supported = 0;
    if (cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, dev) != cudaSuccess ||
        supported == 0) {
        (void)cudaGetLastError();
        return nullptr;
    }
    cudaMemPoolProps props{};
    props.allocType = cudaMemAllocationTypePinned;
    props.handleTypes = cudaMemHandleTypeNone;
    props.location.type = cudaMemLocationTypeDevice;
    props.location.id = dev;
    cudaMemPool_t created = nullptr;
    if (cudaMemPoolCreate(&created, &props) != cudaSuccess || created == nullptr) {
        (void)cudaGetLastError();
        return nullptr;
    }
    std::size_t free_bytes = 0U;
    std::size_t total_bytes = 0U;
    std::uint64_t threshold = 256ULL << 20U;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && total_bytes > 0U) {
        threshold = static_cast<std::uint64_t>(total_bytes / 4U);
    } else {
        (void)cudaGetLastError();
    }
    (void)cudaMemPoolSetAttribute(created, cudaMemPoolAttrReleaseThreshold, &threshold);
    g_pools[dev].store(created, std::memory_order_release);
    return created;
}

}  // namespace
#endif

void gpu_malloc_async(void** ptr, std::size_t bytes, Stream::NativeHandle stream_handle) {
#if TENUON_CUDA_ENABLED
    int dev = 0;
    TENUON_GPU_CHECK(cudaGetDevice(&dev));
    cudaMemPool_t pool = tenuon_device_pool(dev);
    if (pool != nullptr) {
        TENUON_GPU_CHECK(cudaMallocFromPoolAsync(ptr, bytes, pool, stream_handle));
        return;
    }
#endif
    TENUON_GPU_CHECK(cudaMallocAsync(ptr, bytes, stream_handle));
}
#endif

}  // namespace tenuon::core
