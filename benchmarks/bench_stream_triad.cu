// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "tenuon/core/config.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/stream.hpp"

#if TENUON_GPU_ENABLED
namespace {

/// Print the device properties that scripts/rocm_roofline.py reads.
void print_gpu_properties() {
    int device = 0;
    TENUON_CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    TENUON_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    // CUDA 13 has the clock rates only as device attributes, not in the property structure.
#if TENUON_ROCM_ENABLED
    const std::string arch = prop.gcnArchName;
    constexpr auto kClockRate = hipDeviceAttributeClockRate;
    constexpr auto kMemoryClockRate = hipDeviceAttributeMemoryClockRate;
#else
    const std::string arch = "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
    constexpr auto kClockRate = cudaDevAttrClockRate;
    constexpr auto kMemoryClockRate = cudaDevAttrMemoryClockRate;
#endif
    int clock_khz = 0;
    int memory_clock_khz = 0;
    TENUON_CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, kClockRate, device));
    TENUON_CUDA_CHECK(cudaDeviceGetAttribute(&memory_clock_khz, kMemoryClockRate, device));
    std::cout << "[GPU properties] name=\"" << prop.name << "\" arch=" << arch
              << " compute_units=" << prop.multiProcessorCount << " clock_khz=" << clock_khz
              << " memory_clock_khz=" << memory_clock_khz
              << " memory_bus_bits=" << prop.memoryBusWidth << " wave_size=" << prop.warpSize
              << " l2_bytes=" << prop.l2CacheSize << " total_memory_bytes=" << prop.totalGlobalMem
              << "\n";
}

template <typename Real>
__global__ void stream_triad_kernel(
    Real* TENUON_RESTRICT a,
    const Real* TENUON_RESTRICT b,
    const Real* TENUON_RESTRICT c,
    Real scalar,
    tenuon::core::Index n) {
    const tenuon::core::Index idx =
        static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) {
        a[idx] = b[idx] + scalar * c[idx];
    }
}

template <typename Real>
void run_gpu_triad(std::size_t n, int iters, tenuon::core::Backend backend, const char* label) {
    using namespace tenuon::core;
    Stream stream(backend);
    DeviceBuffer<Real> a(n, stream, backend);
    DeviceBuffer<Real> b(n, stream, backend);
    DeviceBuffer<Real> c(n, stream, backend);

    std::vector<Real> h_b(n, Real(1.5));
    std::vector<Real> h_c(n, Real(2.5));
    b.copy_from_host(h_b.data(), n, stream);
    c.copy_from_host(h_c.data(), n, stream);
    stream.synchronize();

    constexpr int kBlock = 256;
    const int grid = static_cast<int>((n + kBlock - 1U) / kBlock);
    const Real scalar = Real(3.0);

    // Warmup.
    stream_triad_kernel<Real><<<grid, kBlock, 0, stream.native_handle()>>>(
        a.data(), b.data(), c.data(), scalar, static_cast<Index>(n));
    stream.synchronize();

    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    TENUON_CUDA_CHECK(cudaEventCreate(&ev_start));
    TENUON_CUDA_CHECK(cudaEventCreate(&ev_stop));

    TENUON_CUDA_CHECK(cudaEventRecord(ev_start, stream.native_handle()));
    for (int it = 0; it < iters; ++it) {
        stream_triad_kernel<Real><<<grid, kBlock, 0, stream.native_handle()>>>(
            a.data(), b.data(), c.data(), scalar, static_cast<Index>(n));
    }
    TENUON_CUDA_CHECK(cudaEventRecord(ev_stop, stream.native_handle()));
    TENUON_CUDA_CHECK(cudaEventSynchronize(ev_stop));

    float elapsed_ms = 0.0f;
    TENUON_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop));
    TENUON_CUDA_CHECK(cudaEventDestroy(ev_start));
    TENUON_CUDA_CHECK(cudaEventDestroy(ev_stop));

    const double seconds = static_cast<double>(elapsed_ms) * 1.0e-3 / static_cast<double>(iters);
    const double bytes = 3.0 * static_cast<double>(n) * static_cast<double>(sizeof(Real));
    const double gbps = (bytes / seconds) * 1.0e-9;

    std::cout << std::fixed << std::setprecision(2)
              << "[" << label << "] N=" << n
              << " time=" << (seconds * 1.0e3) << " ms"
              << " bandwidth=" << gbps << " GB/s\n";
}

}  // namespace
#endif

namespace {

template <typename Real>
void run_cpu_triad(std::size_t n, int iters, const char* label) {
    using namespace tenuon::core;
    Stream stream(Backend::Cpu);
    DeviceBuffer<Real> a(n, stream, Backend::Cpu);
    DeviceBuffer<Real> b(n, stream, Backend::Cpu);
    DeviceBuffer<Real> c(n, stream, Backend::Cpu);

    Real* pa = a.data();
    Real* pb = b.data();
    Real* pc = c.data();
    const auto ni = static_cast<std::ptrdiff_t>(n);

    #pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < ni; ++i) {
        pb[i] = Real(1.5);
        pc[i] = Real(2.5);
        pa[i] = Real(0.0);
    }

    const Real scalar = Real(3.0);
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        #pragma omp parallel for schedule(static)
        for (std::ptrdiff_t i = 0; i < ni; ++i) {
            pa[i] = pb[i] + scalar * pc[i];
        }
    }
    const auto t1 = std::chrono::steady_clock::now();

    const double seconds = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    const double bytes = 3.0 * static_cast<double>(n) * static_cast<double>(sizeof(Real));
    const double gbps = (bytes / seconds) * 1.0e-9;

    std::cout << std::fixed << std::setprecision(2)
              << "[CPU  STREAM Triad " << label << "] N=" << n
              << " time=" << (seconds * 1.0e3) << " ms"
              << " bandwidth=" << gbps << " GB/s\n";
}

}  // namespace

int main() {
    constexpr std::size_t kElements = 16U * 1024U * 1024U;
    constexpr int kIters = 20;

    run_cpu_triad<float>(kElements, kIters, "FP32");
    run_cpu_triad<double>(kElements, kIters, "FP64");

#if TENUON_GPU_ENABLED
    // The GPU backend of this build (CUDA or ROCm), when it detects a device.
    const tenuon::core::Backend gpu = tenuon::core::resolve_backend(tenuon::core::Backend::Auto);
    if (tenuon::core::is_gpu_backend(gpu)) {
        const bool rocm = gpu == tenuon::core::Backend::Rocm;
        print_gpu_properties();
        run_gpu_triad<float>(
            kElements, kIters, gpu, rocm ? "ROCm STREAM Triad FP32" : "CUDA STREAM Triad FP32");
        run_gpu_triad<double>(
            kElements, kIters, gpu, rocm ? "ROCm STREAM Triad FP64" : "CUDA STREAM Triad FP64");
    }
#endif
    return 0;
}
