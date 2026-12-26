// Author: Manuel Alejandro Rodriguez Diaz, PhD
// Regression tests for the stream-ordered GPU caching pool (tenuon/core/gpu_pool.hpp).

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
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

// Regression test: a kernel, then an event record of the library (a scratch release or
// gpu_record_event), then a copy to pageable host memory on the same stream. The copy
// must return the kernel results. HIP on native Windows returned old device data here
// (see gpu_record_event in gpu_pool.cu).
void test_event_record_keeps_results_visible() {
    using namespace tenuon::core;
    const Backend gpu = tenuon::test::gpu_backend();
    Stream st(gpu);
    constexpr long long kN = 288;
    constexpr int kIters = 200000;
    const std::vector<double> sentinel(static_cast<std::size_t>(kN), -7.0);
    DeviceBuffer<double> out(static_cast<std::size_t>(kN), st, gpu);
    cudaEvent_t ev = nullptr;
    TENUON_TEST_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess);
    for (int variant = 0; variant < 2; ++variant) {
        out.copy_from_host(sentinel.data(), sentinel.size(), st);
        st.synchronize();
        chain_fill_kernel<<<static_cast<unsigned int>((kN + 127) / 128), 128, 0, st.native_handle()>>>(
            ChainView{out.data(), kN}, kIters);
        TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
        if (variant == 0) {
            // Scratch freed on the stream: the pool records its release event here.
            ScratchArena arena(gpu);
            auto tmp = arena.allocate<double>(64U, st);
            TENUON_TEST_CHECK(tmp.data() != nullptr);
        } else {
            TENUON_TEST_CHECK(detail::gpu_record_event(ev, st.native_handle()) == cudaSuccess);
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
    s1.synchronize();
    void* d = detail::gpu_allocate(4096U, s2.native_handle());
    TENUON_TEST_CHECK(d == b);
    detail::gpu_free(c, s2.native_handle());
    detail::gpu_free(d, s2.native_handle());
    s2.synchronize();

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

}  // namespace
#endif

int main() {
#if TENUON_GPU_DEVICE_COMPILATION
    if (tenuon::test::has_gpu()) {
        test_event_record_keeps_results_visible();
        if (tenuon::core::gpu_allocator() == tenuon::core::GpuAllocator::Pool) {
            test_pool_reuse_and_stream_order();
        }
        std::cout << "test_gpu_pool: " << tenuon::test::gpu_label() << " "
                  << tenuon::core::gpu_allocator_name() << " passed\n";
        return 0;
    }
#endif
    std::cout << "test_gpu_pool: skipped (no GPU)\n";
    return 0;
}
