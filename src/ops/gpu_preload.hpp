// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Preload support for the ROCm backend.
//
// The HIP runtime loads the code object of a translation unit when one of its kernels
// starts for the first time. That load costs several milliseconds, and each dispatch
// source file is a translation unit with its own code object. Each file defines one empty
// kernel with TENUON_DEFINE_GPU_PRELOAD. gpu_preload() starts all of them, so the first
// call of an operator does not pay for the load. CUDA builds do not use this function.

#include "tenuon/core/config.hpp"
#include "tenuon/core/stream.hpp"

#if TENUON_ROCM_ENABLED && TENUON_GPU_DEVICE_COMPILATION
#define TENUON_DEFINE_GPU_PRELOAD(unit)                                     \
    namespace {                                                             \
    __global__ void unit##_preload_kernel() {}                              \
    }                                                                       \
    void gpu_preload_##unit(const tenuon::core::Stream& stream) {           \
        unit##_preload_kernel<<<1, 1, 0, stream.native_handle()>>>();       \
        TENUON_GPU_CHECK(cudaGetLastError());                               \
    }
#else
#define TENUON_DEFINE_GPU_PRELOAD(unit)
#endif

// The dispatch translation units (src/ops/dispatch_cuda_<unit>.cu) and src/ops/dense_lu.cu.
#define TENUON_FOR_EACH_GPU_UNIT(X) \
    X(biot_savart_segment_eval) \
    X(biot_savart_segment_matrix) \
    X(biot_savart_ray_eval) \
    X(biot_savart_ray_matrix) \
    X(biot_savart_polyline) \
    X(biot_savart_vjp) \
    X(biot_savart_loop) \
    X(laplace_polygon) \
    X(laplace_2d) \
    X(block_elim) \
    X(vec_ops) \
    X(matrix_layout) \
    X(line_singularity) \
    X(dense_lu)

namespace tenuon::ops {

#define TENUON_DECLARE_GPU_PRELOAD(unit) void gpu_preload_##unit(const tenuon::core::Stream& stream);
TENUON_FOR_EACH_GPU_UNIT(TENUON_DECLARE_GPU_PRELOAD)
#undef TENUON_DECLARE_GPU_PRELOAD

}  // namespace tenuon::ops
