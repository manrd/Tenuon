// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "tenuon/core/config.hpp"
#include "gpu_test_backend.hpp"
#include "tenuon/core/cpu_pool.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/precision.hpp"
#include "tenuon/core/scratch_arena.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"

#define TENUON_TEST_CHECK(cond)                                                 \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__      \
                      << ": " << #cond << "\n";                                 \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

namespace {

template <typename Real>
void test_buffer_invariants(tenuon::core::Backend backend) {
    using namespace tenuon::core;

    Stream stream(backend);
    DeviceBuffer<Real> buf(backend);
    TENUON_TEST_CHECK(buf.empty());
    TENUON_TEST_CHECK(buf.size() == 0U);
    TENUON_TEST_CHECK(buf.capacity() == 0U);

    constexpr std::size_t kCap = 2048U;
    buf.reserve(kCap, stream);
    TENUON_TEST_CHECK(buf.capacity() >= kCap);
    TENUON_TEST_CHECK(buf.size() == 0U);

    const Real* const base_ptr = buf.data();
    TENUON_TEST_CHECK(base_ptr != nullptr);
    const auto addr = reinterpret_cast<std::uintptr_t>(base_ptr);
    TENUON_TEST_CHECK((addr % kAlignmentBytes) == 0U);

    for (std::size_t step = 1U; step <= 100U; ++step) {
        const std::size_t n = (step * 17U) % kCap + 1U;
        buf.resize(n, stream);
        TENUON_TEST_CHECK(buf.size() == n);
        TENUON_TEST_CHECK(buf.data() == base_ptr);
    }

    constexpr std::size_t kCount = 512U;
    std::vector<Real> h_in(kCount);
    std::vector<Real> h_out(kCount, Real(0));
    for (std::size_t i = 0; i < kCount; ++i) {
        h_in[i] = static_cast<Real>(i) * Real(0.25) - Real(10.0);
    }

    buf.copy_from_host(h_in.data(), kCount, stream);
    TENUON_TEST_CHECK(buf.data() == base_ptr);
    buf.copy_to_host(h_out.data(), kCount, stream);
    stream.synchronize();

    for (std::size_t i = 0; i < kCount; ++i) {
        TENUON_TEST_CHECK(std::abs(h_out[i] - h_in[i]) == Real(0));
    }

    buf.reserve(kCap * 2U, stream);
    TENUON_TEST_CHECK(buf.capacity() >= kCap * 2U);
    TENUON_TEST_CHECK((reinterpret_cast<std::uintptr_t>(buf.data()) % kAlignmentBytes) == 0U);

    std::vector<Real> h_after_grow(kCount, Real(0));
    buf.copy_to_host(h_after_grow.data(), kCount, stream);
    stream.synchronize();
    for (std::size_t i = 0; i < kCount; ++i) {
        TENUON_TEST_CHECK(std::abs(h_after_grow[i] - h_in[i]) == Real(0));
    }

    ScratchArena arena(backend);
    {
        auto scratch = arena.allocate<Real>(1024U, stream);
        TENUON_TEST_CHECK(scratch.size() == 1024U);
        TENUON_TEST_CHECK(scratch.data() != nullptr);
        TENUON_TEST_CHECK((reinterpret_cast<std::uintptr_t>(scratch.data()) % kAlignmentBytes) == 0U);
    }
    stream.synchronize();
}

template <typename Real>
void test_async_buffer_release(tenuon::core::Backend backend) {
    using namespace tenuon::core;

    Stream stream(backend);
    constexpr std::size_t kCount = 4096U;
    std::vector<Real> h_in(kCount);
    std::vector<Real> h_out(kCount, Real(0));
    for (std::size_t i = 0; i < kCount; ++i) {
        h_in[i] = static_cast<Real>(i) * Real(0.5) - Real(7.0);
    }

    // Release each buffer while the stream still holds its queued copy. A
    // synchronous cudaFree on pool memory corrupts the CUDA memory pool
    // bookkeeping, which later shows up as an illegal memory access in an
    // unrelated kernel. This loop is the lifetime pattern the gate exercised.
    for (int it = 0; it < 32; ++it) {
        DeviceBuffer<Real> buf(kCount, stream, backend);
        buf.copy_from_host(h_in.data(), kCount, stream);
    }
    stream.synchronize();

    // The pool must still serve a correct allocation after the releases.
    DeviceBuffer<Real> check(kCount, stream, backend);
    check.copy_from_host(h_in.data(), kCount, stream);
    check.copy_to_host(h_out.data(), kCount, stream);
    stream.synchronize();
    for (std::size_t i = 0; i < kCount; ++i) {
        TENUON_TEST_CHECK(h_out[i] == h_in[i]);
    }

    // An explicit release on a stream must also leave the pool usable.
    DeviceBuffer<Real> explicit_buf(kCount, stream, backend);
    explicit_buf.copy_from_host(h_in.data(), kCount, stream);
    explicit_buf.clear_and_free(stream);
    TENUON_TEST_CHECK(explicit_buf.empty());
    stream.synchronize();
}

template <typename Real>
void test_math_and_views() {
    using namespace tenuon::core;

    const Vec3<Real> a{Real(1), Real(2), Real(3)};
    const Vec3<Real> b{Real(-4), Real(5), Real(6)};
    const Real d = dot(a, b);
    TENUON_TEST_CHECK(std::abs(d - Real(24)) < Real(1e-5));

    const Vec3<Real> c = cross(a, b);
    TENUON_TEST_CHECK(std::abs(c.x - Real(-3)) < Real(1e-5));
    TENUON_TEST_CHECK(std::abs(c.y - Real(-18)) < Real(1e-5));
    TENUON_TEST_CHECK(std::abs(c.z - Real(13)) < Real(1e-5));

    const Vec4<Real> v4 = Vec4<Real>::from_xyz(a, Real(7));
    TENUON_TEST_CHECK(v4.w == Real(7));
    TENUON_TEST_CHECK(v4.xyz().y == Real(2));

    std::vector<Real> mat_data(12U, Real(0));
    auto row_view = MatrixView<Real>::make(mat_data.data(), 3, 4, Layout::RowMajor);
    row_view.at(2, 1) = Real(42);
    TENUON_TEST_CHECK(mat_data[2U * 4U + 1U] == Real(42));

    auto col_view = MatrixView<Real>::make(mat_data.data(), 3, 4, Layout::ColMajor);
    col_view.at(2, 1) = Real(99);
    TENUON_TEST_CHECK(mat_data[1U * 3U + 2U] == Real(99));
}

void test_safety_and_stream_invariants() {
    using namespace tenuon::core;

    TENUON_TEST_CHECK(checked_index(0U, "zero") == 0);
    TENUON_TEST_CHECK(checked_index(12345U, "valid") == 12345);

    bool threw_index_overflow = false;
    try {
        const std::size_t too_big =
            static_cast<std::size_t>(std::numeric_limits<Index>::max()) + 1U;
        (void)checked_index(too_big, "overflow");
    } catch (const std::overflow_error&) {
        threw_index_overflow = true;
    }
    TENUON_TEST_CHECK(threw_index_overflow);

    bool threw_align_overflow = false;
    try {
        (void)align_up(std::numeric_limits<std::size_t>::max(), kAlignmentBytes);
    } catch (const std::overflow_error&) {
        threw_align_overflow = true;
    }
    TENUON_TEST_CHECK(threw_align_overflow);

    bool threw_auto_backend = false;
    try {
        (void)require_concrete_backend(Backend::Auto, "test_op");
    } catch (const std::invalid_argument&) {
        threw_auto_backend = true;
    }
    TENUON_TEST_CHECK(threw_auto_backend);

    bool threw_null_cuda = false;
    try {
        (void)Stream::from_external(nullptr, Backend::Cuda);
    } catch (const std::invalid_argument&) {
        threw_null_cuda = true;
    }
    TENUON_TEST_CHECK(threw_null_cuda);

    Stream moved_src(Backend::Cpu);
    Stream moved_dst(std::move(moved_src));
    TENUON_TEST_CHECK(moved_dst.backend() == Backend::Cpu);
    TENUON_TEST_CHECK(moved_src.backend() == Backend::Cpu);
    TENUON_TEST_CHECK(moved_src.raw_handle() == 0U);
}

void test_cpu_pool() {
    using namespace tenuon::core;

    TENUON_TEST_CHECK(default_cpu_threads() >= 1);

    constexpr Index kCount = 257;
    for (CpuSchedule sched : {CpuSchedule::Static, CpuSchedule::Dynamic}) {
        for (int nt : {0, 1, 2, 4}) {
            std::vector<int> values(static_cast<std::size_t>(kCount), 0);
            parallel_for(
                kCount,
                nt,
                [&](Index i) {
                    int inner = 0;
                    // Nested call must run serially on the worker without deadlocking.
                    parallel_for(4, nt, [&](Index k) { inner += static_cast<int>(k) + 1; }, sched);
                    values[static_cast<std::size_t>(i)] = static_cast<int>(i) * 2 + inner;
                },
                sched);
            for (Index i = 0; i < kCount; ++i) {
                TENUON_TEST_CHECK(values[static_cast<std::size_t>(i)] == static_cast<int>(i) * 2 + 10);
            }
        }
    }

    bool threw = false;
    try {
        parallel_for(32, 4, [](Index i) {
            if (i == 17) {
                throw std::runtime_error("pool test error");
            }
        });
    } catch (const std::runtime_error&) {
        threw = true;
    }
    TENUON_TEST_CHECK(threw);

    // Shutdown must be idempotent and allow lazy restart afterward.
    shutdown_cpu_pool();
    shutdown_cpu_pool();
    std::vector<int> after(64U, 0);
    parallel_for(64, 4, [&](Index i) { after[static_cast<std::size_t>(i)] = static_cast<int>(i) + 1; });
    for (std::size_t i = 0; i < after.size(); ++i) {
        TENUON_TEST_CHECK(after[i] == static_cast<int>(i) + 1);
    }
    shutdown_cpu_pool();
}

#if TENUON_GPU_DEVICE_COMPILATION
__global__ void buffer_lifetime_delay_kernel(int iters, float* out, std::size_t n) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && n > 0U) {
        double x = 1.0;
        for (int i = 0; i < iters; ++i) {
            x = x * 1.0000000001 + 1.0e-12;
        }
        out[0] = static_cast<float>(x);
    }
}

void test_buffer_outlives_nonblocking_stream() {
    using namespace tenuon::core;
    const Backend gpu = tenuon::test::gpu_backend();
    constexpr std::size_t kCount = 4096U;
    std::vector<float> h_out(kCount, 0.0f);
    for (int it = 0; it < 16; ++it) {
        DeviceBuffer<float> buf(gpu);
        {
            Stream stream(gpu, /*blocking=*/false);
            buf.resize(kCount, stream);
            buf.zero(stream);
            buffer_lifetime_delay_kernel<<<1, 1, 0, stream.native_handle()>>>(
                200000, buf.data(), buf.size());
            TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
            // stream goes out of scope while the kernel is still queued.
        }
        // buf goes out of scope after its allocating non-blocking stream ended.
    }
    Stream check_stream(gpu, /*blocking=*/false);
    DeviceBuffer<float> verify(kCount, check_stream, gpu);
    verify.zero(check_stream);
    verify.copy_to_host(h_out.data(), kCount, check_stream);
    check_stream.synchronize();
    TENUON_TEST_CHECK(cudaGetLastError() == cudaSuccess);
    TENUON_TEST_CHECK(h_out[0] == 0.0f);
}
#endif

}  // namespace

int main() {
    test_math_and_views<float>();
    test_math_and_views<double>();
    test_safety_and_stream_invariants();
    test_cpu_pool();

    test_buffer_invariants<float>(tenuon::core::Backend::Cpu);
    test_buffer_invariants<double>(tenuon::core::Backend::Cpu);
    test_async_buffer_release<float>(tenuon::core::Backend::Cpu);
    test_async_buffer_release<double>(tenuon::core::Backend::Cpu);

    if (tenuon::test::has_gpu()) {
        test_buffer_invariants<float>(tenuon::test::gpu_backend());
        test_buffer_invariants<double>(tenuon::test::gpu_backend());
        test_async_buffer_release<float>(tenuon::test::gpu_backend());
        test_async_buffer_release<double>(tenuon::test::gpu_backend());
#if TENUON_GPU_DEVICE_COMPILATION
        test_buffer_outlives_nonblocking_stream();
#endif
        std::cout << "test_core_buffers: CPU + " << tenuon::test::gpu_label() << " passed\n";
    } else {
        std::cout << "test_core_buffers: CPU passed (GPU unavailable)\n";
    }
    return 0;
}
