// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "tenuon/core/config.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/ops/biot_savart.cuh"

namespace {

template <typename Real, int BLOCK_SIZE, int TPT>
void bench_config(
    tenuon::core::Index nt,
    tenuon::core::Index ns,
    int iters,
    tenuon::core::Backend backend,
    const char* label) {
    using namespace tenuon::core;
    using namespace tenuon::ops;

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(-5.0, 5.0);

    std::vector<Real> h_t(static_cast<std::size_t>(nt) * 3U);
    std::vector<Real> h_a(static_cast<std::size_t>(ns) * 3U);
    std::vector<Real> h_b(static_cast<std::size_t>(ns) * 3U);
    std::vector<Real> h_g(static_cast<std::size_t>(ns));
    std::vector<Real> h_rc(static_cast<std::size_t>(ns), Real(0.05));
    for (std::size_t i = 0; i < h_t.size(); ++i) h_t[i] = static_cast<Real>(dist(rng));
    for (std::size_t i = 0; i < h_a.size(); ++i) {
        h_a[i] = static_cast<Real>(dist(rng));
        h_b[i] = h_a[i] + Real(0.25);
    }
    for (std::size_t i = 0; i < h_g.size(); ++i) h_g[i] = static_cast<Real>(dist(rng));

    Stream st(backend);
    DeviceBuffer<Real> d_t(h_t.size(), st, backend);
    DeviceBuffer<Real> d_a(h_a.size(), st, backend);
    DeviceBuffer<Real> d_b(h_b.size(), st, backend);
    DeviceBuffer<Real> d_g(h_g.size(), st, backend);
    DeviceBuffer<Real> d_rc(h_rc.size(), st, backend);
    DeviceBuffer<Real> d_out(h_t.size(), st, backend);

    d_t.copy_from_host(h_t.data(), h_t.size(), st);
    d_a.copy_from_host(h_a.data(), h_a.size(), st);
    d_b.copy_from_host(h_b.data(), h_b.size(), st);
    d_g.copy_from_host(h_g.data(), h_g.size(), st);
    d_rc.copy_from_host(h_rc.data(), h_rc.size(), st);
    st.synchronize();

    const ConstVec3AoS<Real> t_view{d_t.data(), nt};
    const SegmentSourceView<Real> s_view{d_a.data(), d_b.data(), d_g.data(), d_rc.data(), Real(0), ns};
    const Vec3AoS<Real> o_view{d_out.data(), nt};

    // Warmup.
    biot_savart_segment_eval<Real, BLOCK_SIZE, TPT>(
        t_view, s_view, o_view, Regularization::FiniteScully, backend, st);
    st.synchronize();

    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        biot_savart_segment_eval<Real, BLOCK_SIZE, TPT>(
            t_view, s_view, o_view, Regularization::FiniteScully, backend, st);
    }
    st.synchronize();
    const auto t1 = std::chrono::steady_clock::now();

    const double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    const double interactions = static_cast<double>(nt) * static_cast<double>(ns);
    const double gips = (interactions / sec) * 1.0e-9;

    std::cout << std::fixed << std::setprecision(3)
              << "[" << label << " BS=" << BLOCK_SIZE << " TPT=" << TPT << "] "
              << nt << "x" << ns << " time=" << (sec * 1.0e3) << " ms"
              << " throughput=" << gips << " GInteractions/s\n";
}

}  // namespace

int main() {
    // CPU benchmark (sized for quick turnaround).
    bench_config<double, 128, 1>(4096, 4096, 3, tenuon::core::Backend::Cpu, "CPU FP64");
    bench_config<float, 128, 1>(4096, 4096, 3, tenuon::core::Backend::Cpu, "CPU FP32");

    // The GPU backend of this build (CUDA or ROCm), when it detects a device.
    const tenuon::core::Backend gpu = tenuon::core::resolve_backend(tenuon::core::Backend::Auto);
    if (tenuon::core::is_gpu_backend(gpu)) {
        constexpr tenuon::core::Index kGpuN = 65536;
        const bool rocm = gpu == tenuon::core::Backend::Rocm;
        const char* const fp32 = rocm ? "ROCm FP32" : "CUDA FP32";
        const char* const fp64 = rocm ? "ROCm FP64" : "CUDA FP64";
        bench_config<float, 128, 1>(kGpuN, kGpuN, 5, gpu, fp32);
        bench_config<float, 128, 2>(kGpuN, kGpuN, 5, gpu, fp32);
        bench_config<float, 128, 4>(kGpuN, kGpuN, 5, gpu, fp32);
        bench_config<float, 256, 1>(kGpuN, kGpuN, 5, gpu, fp32);
        bench_config<float, 256, 2>(kGpuN, kGpuN, 5, gpu, fp32);
        bench_config<double, 128, 1>(kGpuN, kGpuN, 3, gpu, fp64);
        bench_config<double, 256, 1>(kGpuN, kGpuN, 3, gpu, fp64);
    }
    return 0;
}
