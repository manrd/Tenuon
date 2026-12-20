// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Runtime-dispatched 8-wide AVX-512F/DQ + FMA3 kernels for double-precision
// Biot-Savart open-polyline and 2D projected operators.

#include "tenuon/core/config.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/ops/biot_savart.cuh"

namespace tenuon::ops::detail {

void biot_savart_2d_proj_cpu_avx512(
    OrientedTargetView<double> targets,
    Line2DSourceView<double> sources,
    tenuon::core::Vec3<double> axis,
    TargetCoreView<double> target_core,
    double* TENUON_RESTRICT out,
    int num_threads = 0);

void biot_savart_open_polyline_eval_cpu_avx512(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::Vec3AoS<double> out,
    bool include_segments,
    bool include_rays,
    int num_threads = 0);

void biot_savart_open_polyline_matrix_cpu_avx512(
    OrientedTargetView<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::MatrixView<double> out,
    bool include_segments,
    bool include_rays,
    int num_threads = 0);

void biot_savart_open_polyline_tensor_cpu_avx512(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    double* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays,
    int num_threads = 0);

}  // namespace tenuon::ops::detail
