// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Stream-ordered GPU memory for DeviceBuffer and ScratchArena.
//
// Two allocators are available. TENUON_GPU_ALLOCATOR selects one at run time:
//   - "pool":  a Tenuon caching pool on top of cudaMalloc / hipMalloc. A freed block
//              is reused at once by later allocations on the same stream (stream
//              order makes this safe). Another stream reuses it only when the work
//              before the free is complete. On CUDA an event, recorded at free time,
//              tells this. On ROCm the freeing stream must be idle or must not exist
//              any more: a free puts no command on the stream, because under WSL2 each
//              event record adds 20 to 35 us to the next wait.
//   - "async": the runtime stream-ordered allocator (cudaMallocAsync / hipMallocAsync).
// Default: "pool" on ROCm and "async" on CUDA. On ROCm 7.2 under WSL2, one
// hipMallocAsync + hipFreeAsync + stream synchronization cycle costs about 6 ms, so
// the runtime pool is not usable for small per-call workspaces there.
//
// Streams that Tenuon did not create ("external" streams): on ROCm the pool keeps their
// freed blocks for the same stream while it exists, because HIP has no safe query for a
// stream that another thread can destroy. The owner of an external stream must wait for
// the work of the stream before the owner destroys it, because the pool then gives the
// blocks to other streams, and because the runtime can give the same handle to a new
// stream.
//
// Method: size-class free lists with stream-ordered reuse, the scheme of caching
// device allocators (see N. Bell and J. Hoberock, "Thrust: A productivity-oriented
// library for CUDA", GPU Computing Gems Jade Edition, 2011, chapter 26, on cached
// temporary allocation).

#include <cstddef>
#include <cstdint>
#include <string>

#include "tenuon/core/config.hpp"
#include "tenuon/core/stream.hpp"

namespace tenuon::core {

/// GPU allocator kinds for DeviceBuffer and ScratchArena.
enum class GpuAllocator : std::uint8_t {
    Pool = 0,
    Async = 1,
};

/// Return the allocator in use (read once from TENUON_GPU_ALLOCATOR, or the default).
[[nodiscard]] GpuAllocator gpu_allocator() noexcept;

/// Return "pool" or "async".
[[nodiscard]] std::string gpu_allocator_name();

/// Statistics of the caching pool (all zero for the async allocator).
struct GpuPoolStats {
    std::size_t driver_allocations = 0;   // cudaMalloc / hipMalloc calls
    std::size_t reused_allocations = 0;   // allocations served from the free lists
    std::size_t cached_bytes = 0;         // bytes on the free lists
    std::size_t live_bytes = 0;           // bytes handed out and not freed
};

/// Return the statistics of the caching pool of the current device.
[[nodiscard]] GpuPoolStats gpu_pool_stats();

/// Return all idle cached blocks of the current device to the driver.
/// Blocks with pending work stay in the pool. On ROCm the call also returns the blocks of
/// external streams, and the driver waits for the work of the device.
void gpu_pool_trim();

namespace detail {

/// Allocate bytes of device memory, ordered on stream. Throws on failure.
[[nodiscard]] void* gpu_allocate(std::size_t bytes, Stream::NativeHandle stream);

/// Free ptr, ordered on stream. A null stream frees synchronously (cudaFree semantics).
void gpu_free(void* ptr, Stream::NativeHandle stream) noexcept;

#if TENUON_GPU_ENABLED
/// Free ptr after event completes, without synchronizing the host thread.
/// Under the async allocator, enqueues a wait on legacy stream 0 followed by
/// cudaFreeAsync on stream 0. Under the pool allocator, falls back to gpu_free(ptr, nullptr).
void gpu_free_after_event(void* ptr, int device_id, cudaEvent_t event) noexcept;
#endif

/// Tell the pool that Tenuon created stream. Stream calls this function.
void gpu_pool_add_stream(Stream::NativeHandle stream) noexcept;

/// Destroy a stream that Tenuon created. Its cached blocks stay in the pool, and other
/// streams can use them after the work of the stream.
void gpu_destroy_stream(Stream::NativeHandle stream) noexcept;

#if TENUON_GPU_ENABLED
/// Record event on stream and return the runtime error code. Use this function for all
/// event records of the library. On native Windows with ROCm, an empty kernel follows
/// the record: without it, a later copy to pageable host memory on stream can read old
/// device data (a HIP fault, see gpu_pool.cu).
[[nodiscard]] cudaError_t gpu_record_event(cudaEvent_t event, Stream::NativeHandle stream) noexcept;
#endif

}  // namespace detail
}  // namespace tenuon::core
