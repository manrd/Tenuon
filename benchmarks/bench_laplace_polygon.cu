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
#include "tenuon/ops/laplace_polygon.cuh"

namespace {

template <typename OutReal>
void bench_laplace(
    tenuon::core::Index n,
    int iters,
    tenuon::core::Backend backend,
    const char* label) {
    using namespace tenuon::core;
    using namespace tenuon::ops;

    std::mt19937 rng(99);
    std::uniform_real_distribution<double> dist(-4.0, 4.0);

    std::vector<double> h_corners(static_cast<std::size_t>(n) * 12U);
    std::vector<double> h_targets(static_cast<std::size_t>(n) * 3U);
    for (Index k = 0; k < n; ++k) {
        const double cx = dist(rng);
        const double cy = dist(rng);
        const double cz = dist(rng);
        const double s = 0.05;
        const std::size_t b = static_cast<std::size_t>(k) * 12U;
        h_corners[b + 0] = cx - s; h_corners[b + 1] = cy - s; h_corners[b + 2] = cz;
        h_corners[b + 3] = cx + s; h_corners[b + 4] = cy - s; h_corners[b + 5] = cz;
        h_corners[b + 6] = cx + s; h_corners[b + 7] = cy + s; h_corners[b + 8] = cz;
        h_corners[b + 9] = cx - s; h_corners[b + 10] = cy + s; h_corners[b + 11] = cz;
        h_targets[static_cast<std::size_t>(k) * 3U + 0U] = cx;
        h_targets[static_cast<std::size_t>(k) * 3U + 1U] = cy;
        h_targets[static_cast<std::size_t>(k) * 3U + 2U] = cz;
    }

    Stream st(backend);
    DeviceBuffer<double> d_corners(h_corners.size(), st, backend);
    DeviceBuffer<double> d_targets(h_targets.size(), st, backend);
    DeviceBuffer<Polygon3DElement<double>> d_elems(static_cast<std::size_t>(n), st, backend);
    DeviceBuffer<OutReal> d_double(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), st, backend);
    DeviceBuffer<OutReal> d_single(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), st, backend);

    d_corners.copy_from_host(h_corners.data(), h_corners.size(), st);
    d_targets.copy_from_host(h_targets.data(), h_targets.size(), st);
    if (backend == Backend::Cpu) {
        precompute_polygons_3d_from_corners_cpu<double>(d_corners.data(), n, d_elems.data());
    } else {
#if TENUON_GPU_ENABLED
        precompute_polygons_3d_from_corners_cuda<double>(d_corners.data(), n, d_elems.data(), st);
#endif
    }
    st.synchronize();

    const ConstVec3AoS<double> t_view{d_targets.data(), n};
    const Polygon3DView<double> p_view{d_elems.data(), n};
    const auto m_d = MatrixView<OutReal>::make(d_double.data(), n, n, Layout::RowMajor);
    const auto m_s = MatrixView<OutReal>::make(d_single.data(), n, n, Layout::RowMajor);

    laplace_polygon_matrices<OutReal>(
        t_view, p_view, PlaneLimit::MinusNormal, 5.0, FarFieldMode::Quadrupole,
        m_d, m_s, backend, st);
    st.synchronize();

    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        laplace_polygon_matrices<OutReal>(
            t_view, p_view, PlaneLimit::MinusNormal, 5.0, FarFieldMode::Quadrupole,
            m_d, m_s, backend, st);
    }
    st.synchronize();
    const auto t1 = std::chrono::steady_clock::now();

    const double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    const double pairs = static_cast<double>(n) * static_cast<double>(n);
    const double gpps = (pairs / sec) * 1.0e-9;

    std::cout << std::fixed << std::setprecision(3)
              << "[" << label << "] " << n << "x" << n
              << " fused(D+S) time=" << (sec * 1.0e3) << " ms"
              << " throughput=" << gpps << " GPairs/s\n";
}

}  // namespace

int main() {
    bench_laplace<double>(1024, 3, tenuon::core::Backend::Cpu, "CPU FP64->FP64");
    bench_laplace<float>(1024, 3, tenuon::core::Backend::Cpu, "CPU FP64->FP32");
    // The GPU backend of this build (CUDA or ROCm), when it detects a device.
    const tenuon::core::Backend gpu = tenuon::core::resolve_backend(tenuon::core::Backend::Auto);
    if (tenuon::core::is_gpu_backend(gpu)) {
        const bool rocm = gpu == tenuon::core::Backend::Rocm;
        bench_laplace<double>(8192, 3, gpu, rocm ? "ROCm FP64->FP64" : "CUDA FP64->FP64");
        bench_laplace<float>(16384, 3, gpu, rocm ? "ROCm FP64->FP32" : "CUDA FP64->FP32");
    }
    return 0;
}
