// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Runtime-dispatched AVX2+FMA3 kernels for FP64 closed-loop Biot-Savart operators.

#include "tenuon/core/config.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/ops/biot_savart.cuh"
#include "tenuon/ops/biot_savart_loop.cuh"

namespace tenuon::ops::detail {

/// AVX2+FMA3 double-precision closed-loop strength-weighted velocity evaluation.
void biot_savart_closed_loop_eval_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    ClosedLoopView<double> loops,
    tenuon::core::Vec3AoS<double> out,
    int num_threads = 0);

/// AVX2+FMA3 double-precision closed-loop normal-velocity influence matrix.
void biot_savart_closed_loop_matrix_cpu_avx2(
    OrientedTargetView<double> targets,
    ClosedLoopView<double> loops,
    tenuon::core::MatrixView<double> out,
    int num_threads = 0);

/// AVX2+FMA3 double-precision closed-loop unit-weight velocity tensor (N_t, N_s, 3).
void biot_savart_closed_loop_tensor_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    ClosedLoopView<double> loops,
    double* TENUON_RESTRICT out,
    int num_threads = 0);

/// AVX2+FMA3 double-precision curved polyline minus outgoing ray velocity sum.
void biot_savart_polyline_diff_eval_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    PolylineDiffView<double> src,
    TargetCoreView<double> target_core,
    tenuon::core::Vec3AoS<double> out,
    int num_threads = 0);

/// AVX2+FMA3 double-precision curved polyline minus outgoing ray velocity tensor (N_t, N_e, 3).
void biot_savart_polyline_diff_tensor_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    PolylineDiffView<double> src,
    TargetCoreView<double> target_core,
    double* TENUON_RESTRICT out,
    int num_threads = 0);

}  // namespace tenuon::ops::detail
