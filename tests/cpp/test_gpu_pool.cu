// Author: Manuel Alejandro Rodriguez Diaz, PhD
// Regression tests for the stream-ordered GPU caching pool (tenuon/core/gpu_pool.hpp).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

#include "gpu_test_backend.hpp"
#include "tenuon/core/config.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/gpu_pool.hpp"
#include "tenuon/core/scratch_arena.hpp"
#include "tenuon/core/stream.hpp"

#define TENUON_TEST_CHECK(cond)                                                 \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__      \
                      << ": " << #cond << "\n";                                 \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

#if TENUON_GPU_DEVICE_COMPILATION
namespace {

// Busy kernel: one thread runs a dependent float64 chain of `iters` steps (a bounded
// run time of a few hundred milliseconds), then writes a flag.
__global__ void spin_then_write_kernel(int iters, int* flag) {
    double x = 1.0;
    for (int i = 0; i < iters; ++i) {
        x = x * 1.0000000001 + 1.0e-12;
    }
    *flag = (x > 0.0) ? 7 : 8;
}

__global__ void write_value_kernel(int value, int* out) {
    *out = value;
}

// Output view with the device pointer inside a by-value struct, as Tenuon views pass it.
struct ChainView {
    double* data;
    long long size;
};

// Each thread runs a dependent float64 chain of `iters` steps, then writes the result.
__global__ void chain_fill_kernel(ChainView out, int iters) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < out.size) {
        double x = 1.0 + 1.0e-9 * static_cast<double>(i);
        for (int k = 0; k < iters; ++k) {
            x = x * 0.999999999 + 1.0e-12;
        }
        out.data[i] = x;
    }
}

// Regression test: a kernel, then a command of the library (a scratch release, an event record,
// or a query of the pool for another stream), then a copy to pageable host memory on the same
// stream. The copy must return the kernel results. HIP on native Windows returned old device
// data after an event record (see gpu_record_event in gpu_pool.cu).
void test_library_commands_keep_results_visible() {
    using namespace tenuon::core;
    const Backend gpu = tenuon::test::gpu_backend();
    Stream st(gpu);
    const Stream other(gpu);
    constexpr long long kN = 288;
    constexpr int kIters = 200000;
    const std::vector<double> sentinel(static_cast<std::size_t>(kN), -7.0);
    DeviceBuffer<double> out(static_cast<std::size_t>(kN), st, gpu);
    cudaEvent_t ev = nullptr;
    TENUON_TEST_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess);
    for (int variant = 0; variant < 6; ++variant) {
        out.copy_from_host(sentinel.data(), sentinel.size(), st);
        st.synchronize();
        chain_fill_kernel<<<static_cast<unsigned int>((kN + 127) / 128), 128, 0, st.native_handle()>>>(
            ChainView{out.data(), kN}, kIters);
        TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
        if (variant % 3 == 0) {
            // Scratch memory that is freed on the busy stream.
            ScratchArena arena(gpu);
            auto tmp = arena.allocate<double>(64U, st);
            TENUON_TEST_CHECK(tmp.data() != nullptr);
        } else if (variant % 3 == 1) {
            TENUON_TEST_CHECK(detail::gpu_record_event(ev, st.native_handle()) == cudaSuccess);
        } else {
            // The pool looks for an idle block for another stream. It finds the block of the
            // busy stream and asks the runtime for the state of this stream.
            constexpr std::size_t kBytes = std::size_t{5} << 20U;
            detail::gpu_free(detail::gpu_allocate(kBytes, st.native_handle()), st.native_handle());
            void* block = detail::gpu_allocate(kBytes, other.native_handle());
            TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
            detail::gpu_free(block, other.native_handle());
        }
        std::vector<double> first(static_cast<std::size_t>(kN), -1.0);
        out.copy_to_host(first.data(), first.size(), st);
        st.synchronize();
        std::vector<double> second(static_cast<std::size_t>(kN), -1.0);
        out.copy_to_host(second.data(), second.size(), st);
        st.synchronize();
        for (std::size_t i = 0; i < first.size(); ++i) {
            TENUON_TEST_CHECK(second[i] > 0.0);
            TENUON_TEST_CHECK(first[i] == second[i]);
        }
    }
    TENUON_TEST_CHECK(cudaEventDestroy(ev) == cudaSuccess);
}

#if TENUON_ROCM_ENABLED
// Regression test: each free recorded an event. Under WSL2 one event record adds 20 to 35 us
// to the next wait. So a free must not put a command on the stream.
void test_free_adds_no_command() {
    using namespace tenuon::core;
    const Backend gpu = tenuon::test::gpu_backend();
    const Stream stream(gpu);
    const ScratchArena arena(gpu);
    {
        auto tmp = arena.allocate<float>(1000U, stream);
        write_value_kernel<<<1, 1, 0, stream.native_handle()>>>(1, reinterpret_cast<int*>(tmp.data()));
        TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
    }
    stream.synchronize();
    for (int it = 0; it < 50; ++it) {
        {
            auto first = arena.allocate<float>(1000U, stream);
            auto second = arena.allocate<double>(3000U, stream);
            TENUON_TEST_CHECK(first.data() != nullptr && second.data() != nullptr);
        }
        // A stream without new commands is still idle.
        TENUON_TEST_CHECK(hipStreamQuery(stream.native_handle()) == hipSuccess);
    }
}
#endif

void test_pool_reuse_and_stream_order() {
    using namespace tenuon::core;
    const Backend gpu = tenuon::test::gpu_backend();
    Stream s1(gpu);
    Stream s2(gpu);

    // 1. Same stream: free then allocate gives the same block, no new driver allocation.
    void* a = detail::gpu_allocate(4096U, s1.native_handle());
    const GpuPoolStats st0 = gpu_pool_stats();
    detail::gpu_free(a, s1.native_handle());
    void* b = detail::gpu_allocate(4000U, s1.native_handle());
    const GpuPoolStats st1 = gpu_pool_stats();
    TENUON_TEST_CHECK(b == a);
    TENUON_TEST_CHECK(st1.driver_allocations == st0.driver_allocations);
    TENUON_TEST_CHECK(st1.reused_allocations == st0.reused_allocations + 1U);

    // 2. Other stream: while work that uses the block is still running on s1, s2 must
    //    not receive it. After that work completes, s2 may reuse it.
    int* flag = static_cast<int*>(b);
    spin_then_write_kernel<<<1, 1, 0, s1.native_handle()>>>(20000000, flag);
    TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
    detail::gpu_free(b, s1.native_handle());
    void* c = detail::gpu_allocate(4096U, s2.native_handle());
    TENUON_TEST_CHECK(c != b);
    // The query of the busy block leaves no error for the next launch check.
    TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
    s1.synchronize();
    void* d = detail::gpu_allocate(4096U, s2.native_handle());
    TENUON_TEST_CHECK(d == b);
    detail::gpu_free(c, s2.native_handle());
    detail::gpu_free(d, s2.native_handle());
    s2.synchronize();

    // A stream gets its own block before an idle block of another stream.
    void* own = detail::gpu_allocate(4096U, s1.native_handle());
    void* idle = detail::gpu_allocate(4096U, s2.native_handle());
    detail::gpu_free(idle, s2.native_handle());
    detail::gpu_free(own, s1.native_handle());
    s1.synchronize();
    s2.synchronize();
    void* again = detail::gpu_allocate(4096U, s1.native_handle());
    TENUON_TEST_CHECK(again == own);
    detail::gpu_free(again, s1.native_handle());

    // 3. DeviceBuffer reserve/resize in a steady loop keeps its pointer (no reallocation).
    DeviceBuffer<double> buf(gpu);
    buf.reserve(1024U, s1);
    const double* p0 = buf.data();
    for (int it = 0; it < 100; ++it) {
        buf.resize(static_cast<std::size_t>(1 + (it * 37) % 1024), s1);
        TENUON_TEST_CHECK(buf.data() == p0);
    }

    // 4. ScratchArena in a loop: the pool serves every allocation after the first.
    ScratchArena arena(gpu);
    const GpuPoolStats st2 = gpu_pool_stats();
    for (int it = 0; it < 50; ++it) {
        auto tmp = arena.allocate<float>(10000U, s1);
        TENUON_TEST_CHECK(tmp.data() != nullptr);
    }
    s1.synchronize();
    const GpuPoolStats st3 = gpu_pool_stats();
    TENUON_TEST_CHECK(st3.driver_allocations <= st2.driver_allocations + 1U);

    // 5. Null-stream free returns the block to the driver (cudaFree semantics).
    void* e = detail::gpu_allocate(1U << 20U, s1.native_handle());
    const GpuPoolStats st4 = gpu_pool_stats();
    detail::gpu_free(e, nullptr);
    const GpuPoolStats st5 = gpu_pool_stats();
    TENUON_TEST_CHECK(st5.cached_bytes == st4.cached_bytes);
    TENUON_TEST_CHECK(st5.live_bytes + (1U << 20U) == st4.live_bytes);

    // 6. A small request uses an idle block of another small size, but not a large block.
    s1.synchronize();
    gpu_pool_trim();
    void* f = detail::gpu_allocate(std::size_t{100000}, s1.native_handle());
    detail::gpu_free(f, s1.native_handle());
    const GpuPoolStats st6 = gpu_pool_stats();
    void* g = detail::gpu_allocate(512U, s1.native_handle());
    TENUON_TEST_CHECK(g == f);
    TENUON_TEST_CHECK(gpu_pool_stats().driver_allocations == st6.driver_allocations);
    void* h = detail::gpu_allocate(std::size_t{8} << 20U, s1.native_handle());
    detail::gpu_free(h, s1.native_handle());
    void* k = detail::gpu_allocate(512U, s1.native_handle());
    TENUON_TEST_CHECK(k != h);
    detail::gpu_free(g, s1.native_handle());
    detail::gpu_free(k, s1.native_handle());
    s1.synchronize();
    TENUON_TEST_CHECK(gpu_pool_stats().live_bytes == st5.live_bytes);

    gpu_pool_trim();
}

// Fill the free memory of the host heap with the value 1. A runtime call that reads a
// destroyed stream object then reads this value: HIP takes it for a stream that captures a
// graph and stops. Without the fill, such a call fails only once in some thousand calls.
std::vector<std::unique_ptr<int[]>> fill_free_host_memory() {
    std::vector<std::unique_ptr<int[]>> blocks;
    for (std::size_t bytes = 0x2E0U; bytes <= 0xC00U; bytes += 16U) {
        const std::size_t n = bytes / sizeof(int);
        for (int k = 0; k < 40; ++k) {
            blocks.emplace_back(new int[n]);
            std::fill_n(blocks.back().get(), n, 1);
        }
    }
    return blocks;
}

int read_int(const void* ptr, const tenuon::core::Stream& stream) {
    int value = 0;
    TENUON_TEST_CHECK(cudaMemcpyAsync(&value, ptr, sizeof(int), cudaMemcpyDeviceToHost,
                                      stream.native_handle()) == cudaSuccess);
    stream.synchronize();
    return value;
}

// Wait for all work of the device. This includes the work of streams that do not exist any more:
// CUDA does not wait for it when a stream is destroyed.
void wait_for_device() {
#if TENUON_ROCM_ENABLED
    TENUON_TEST_CHECK(hipDeviceSynchronize() == hipSuccess);
#else
    TENUON_TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);
#endif
}

// Use one block on a stream that ends, then allocate the same size on `next`. The stream is a
// Tenuon stream, or an external stream that its owner destroys.
void use_block_after_stream_end(bool external, bool wait, const tenuon::core::Stream& next) {
    using namespace tenuon::core;
    constexpr std::size_t kBytes = std::size_t{3} << 20U;
    constexpr int kIters = 1000000;
    const Backend gpu = tenuon::test::gpu_backend();
    wait_for_device();
    gpu_pool_trim();
    const std::size_t idle_bytes = gpu_pool_stats().cached_bytes;
    void* first = nullptr;
    const auto work = [&](const Stream& stream) {
        first = detail::gpu_allocate(kBytes, stream.native_handle());
        void* second = detail::gpu_allocate(kBytes, stream.native_handle());
        spin_then_write_kernel<<<1, 1, 0, stream.native_handle()>>>(kIters, static_cast<int*>(first));
        spin_then_write_kernel<<<1, 1, 0, stream.native_handle()>>>(kIters, static_cast<int*>(second));
        TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
        detail::gpu_free(first, stream.native_handle());
        detail::gpu_free(second, stream.native_handle());
        if (wait) {
            stream.synchronize();
        }
    };
    if (external) {
        cudaStream_t raw = nullptr;
        TENUON_TEST_CHECK(cudaStreamCreateWithFlags(&raw, cudaStreamNonBlocking) == cudaSuccess);
        work(Stream::from_external(raw, gpu));
        TENUON_TEST_CHECK(cudaStreamDestroy(raw) == cudaSuccess);
    } else {
        const Stream ended(gpu);
        work(ended);
    }
    const auto fill = fill_free_host_memory();
    TENUON_TEST_CHECK(!fill.empty());

    // The work of `next` on the block must run after the work of the ended stream.
    const GpuPoolStats before = gpu_pool_stats();
    void* again = detail::gpu_allocate(kBytes, next.native_handle());
    if (wait) {
        TENUON_TEST_CHECK(gpu_pool_stats().driver_allocations == before.driver_allocations);
        TENUON_TEST_CHECK(gpu_pool_stats().reused_allocations == before.reused_allocations + 1U);
    }
    write_value_kernel<<<1, 1, 0, next.native_handle()>>>(3, static_cast<int*>(again));
    TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
    TENUON_TEST_CHECK(read_int(again, next) == 3);
    detail::gpu_free(again, next.native_handle());
    next.synchronize();

    // The trim gives both blocks back to the driver.
    if (wait) {
        gpu_pool_trim();
        TENUON_TEST_CHECK(gpu_pool_stats().cached_bytes == idle_bytes);
    }
}

// Regression test: the pool holds blocks of streams that do not exist any more. It used the
// events of such streams, and HIP then read the destroyed stream object.
void test_blocks_of_ended_streams() {
    using namespace tenuon::core;
    const Backend gpu = tenuon::test::gpu_backend();
    const Stream next(gpu);
    for (int round = 0; round < 3; ++round) {
        for (const bool external : {false, true}) {
            use_block_after_stream_end(external, /*wait=*/true, next);
        }
        // An owner must wait for an external stream before the destroy. Without this wait only
        // HIP is safe, because hipStreamDestroy waits for the work of the stream (measured with
        // ROCm 7.2.1 and 7.13).
        use_block_after_stream_end(/*external=*/false, /*wait=*/false, next);
#if TENUON_ROCM_ENABLED
        use_block_after_stream_end(/*external=*/true, /*wait=*/false, next);
#endif
    }

#if TENUON_ROCM_ENABLED
    // A buffer that lives longer than its stream frees its block without the stream.
    {
        DeviceBuffer<double> late(gpu);
        {
            const Stream ended(gpu);
            late.resize(4096U, ended);
        }
        const auto fill = fill_free_host_memory();
        TENUON_TEST_CHECK(!fill.empty());
        const std::size_t live = gpu_pool_stats().live_bytes;
        late = DeviceBuffer<double>(gpu);
        TENUON_TEST_CHECK(gpu_pool_stats().live_bytes < live);
    }

    // The blocks of an external stream stay with this stream while it exists.
    cudaStream_t raw = nullptr;
    TENUON_TEST_CHECK(cudaStreamCreateWithFlags(&raw, cudaStreamNonBlocking) == cudaSuccess);
    gpu_pool_trim();
    void* a = detail::gpu_allocate(4096U, raw);
    detail::gpu_free(a, raw);
    TENUON_TEST_CHECK(cudaStreamSynchronize(raw) == cudaSuccess);
    void* b = detail::gpu_allocate(4096U, next.native_handle());
    TENUON_TEST_CHECK(b != a);
    TENUON_TEST_CHECK(detail::gpu_allocate(4096U, raw) == a);
    detail::gpu_free(a, raw);
    detail::gpu_free(b, next.native_handle());
    TENUON_TEST_CHECK(cudaStreamSynchronize(raw) == cudaSuccess);
    TENUON_TEST_CHECK(cudaStreamDestroy(raw) == cudaSuccess);
#endif
    next.synchronize();
    gpu_pool_trim();
}

// The pool gives blocks back to the driver without a wait of its own, because the free of the
// runtime waits for the pending work.
void test_free_without_stream_waits() {
    using namespace tenuon::core;
    const Stream stream(tenuon::test::gpu_backend());
    void* ptr = detail::gpu_allocate(4096U, stream.native_handle());
    cudaEvent_t ev = nullptr;
    TENUON_TEST_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess);
    spin_then_write_kernel<<<1, 1, 0, stream.native_handle()>>>(5000000, static_cast<int*>(ptr));
    TENUON_TEST_CHECK(detail::gpu_record_event(ev, stream.native_handle()) == cudaSuccess);
    TENUON_TEST_CHECK(cudaEventQuery(ev) == cudaErrorNotReady);
    (void)cudaGetLastError();
    detail::gpu_free(ptr, nullptr);
    TENUON_TEST_CHECK(cudaEventQuery(ev) == cudaSuccess);
    TENUON_TEST_CHECK(cudaEventDestroy(ev) == cudaSuccess);
}

// Two threads use the handle of the per-thread stream. It names two different streams, so the
// second thread must not get the block of the first thread before the work of the first ends.
void test_per_thread_stream_handle() {
    using namespace tenuon::core;
    const Backend gpu = tenuon::test::gpu_backend();
    const Stream stream = Stream::from_external(cudaStreamPerThread, gpu);
    void* first = detail::gpu_allocate(4096U, stream.native_handle());
    spin_then_write_kernel<<<1, 1, 0, stream.native_handle()>>>(20000000, static_cast<int*>(first));
    TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
    detail::gpu_free(first, stream.native_handle());
    void* second = nullptr;
    std::thread other([&stream, &second] {
        second = detail::gpu_allocate(4096U, stream.native_handle());
        write_value_kernel<<<1, 1, 0, stream.native_handle()>>>(3, static_cast<int*>(second));
        TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
        stream.synchronize();
    });
    other.join();
    // Wait for the long kernel. It writes 7 to the first block.
    stream.synchronize();
    TENUON_TEST_CHECK(read_int(second, stream) == 3);
    detail::gpu_free(second, stream.native_handle());
    stream.synchronize();
    gpu_pool_trim();
}

// Threads use their own cached stream, which ends with the thread, while this thread also
// uses the pool.
void test_threads_with_own_streams() {
    using namespace tenuon::core;
    const Backend gpu = tenuon::test::gpu_backend();
    const Stream stream(gpu);
    const ScratchArena arena(gpu);
    const auto use_scratch = [&arena](const Stream& on, int value) {
        for (int it = 0; it < 20; ++it) {
            const std::size_t count = static_cast<std::size_t>(500 + 137 * ((value + it) % 11));
            auto tmp = arena.allocate<int>(count, on);
            write_value_kernel<<<1, 1, 0, on.native_handle()>>>(value, tmp.data());
            TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
            TENUON_TEST_CHECK(read_int(tmp.data(), on) == value);
        }
    };
    for (int round = 0; round < 4; ++round) {
        std::vector<std::thread> threads;
        for (int k = 0; k < 4; ++k) {
            threads.emplace_back([&use_scratch, gpu, round, k] {
                use_scratch(Stream::thread_blocking_gpu(gpu), 10 * round + k);
            });
        }
        use_scratch(stream, 100 + round);
        for (std::thread& t : threads) {
            t.join();
        }
        const auto fill = fill_free_host_memory();
        TENUON_TEST_CHECK(!fill.empty());
        use_scratch(stream, 200 + round);
        gpu_pool_trim();
    }
}

// Stress concurrent gpu_free() and Stream destruction on the same stream handle.
void test_concurrent_free_and_stream_destroy() {
    using namespace tenuon::core;
    const Backend gpu = tenuon::test::gpu_backend();
    constexpr std::size_t kBytes = 4096U;
    for (int round = 0; round < 200; ++round) {
        auto stream = std::make_unique<Stream>(gpu, /*blocking=*/false);
        const Stream::NativeHandle raw = stream->native_handle();
        void* p1 = detail::gpu_allocate(kBytes, raw);
        void* p2 = detail::gpu_allocate(kBytes, raw);
        write_value_kernel<<<1, 1, 0, raw>>>(round, static_cast<int*>(p1));
        write_value_kernel<<<1, 1, 0, raw>>>(round + 1, static_cast<int*>(p2));
        TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);

        std::thread freer([p1, p2, raw] {
            detail::gpu_free(p1, raw);
            detail::gpu_free(p2, raw);
        });
        std::thread destroyer([&stream] {
            stream.reset();
        });
        freer.join();
        destroyer.join();
        TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
    }
    wait_for_device();
    gpu_pool_trim();
}

}  // namespace
#endif

int main() {
#if TENUON_GPU_DEVICE_COMPILATION
    if (tenuon::test::has_gpu()) {
        test_library_commands_keep_results_visible();
        if (tenuon::core::gpu_allocator() == tenuon::core::GpuAllocator::Pool) {
#if TENUON_ROCM_ENABLED
            test_free_adds_no_command();
#endif
            test_pool_reuse_and_stream_order();
            test_free_without_stream_waits();
            test_blocks_of_ended_streams();
            test_per_thread_stream_handle();
            test_concurrent_free_and_stream_destroy();
        }
        test_threads_with_own_streams();
        std::cout << "test_gpu_pool: " << tenuon::test::gpu_label() << " "
                  << tenuon::core::gpu_allocator_name() << " passed\n";
        return 0;
    }
#endif
    std::cout << "test_gpu_pool: skipped (no GPU)\n";
    return 0;
}
