// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Runtime-dispatched 8-wide AVX-512F/DQ + FMA3 kernels for FP64 planar polygon
// Laplace layer potentials (dual matrix assembly and fused pair system).

#include "tenuon/core/config.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/ops/laplace_polygon.cuh"

namespace tenuon::ops::detail {

template <typename OutReal>
void laplace_polygon_matrices_cpu_avx512(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    tenuon::core::MatrixView<OutReal> out_single,
    int num_threads = 0);

template <typename OutReal>
void laplace_polygon_pair_system_cpu_avx512(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys_a,
    Polygon3DView<double> polys_b,
    double pair_scale,
    const double* sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    double* out_rhs,
    int num_threads = 0);

}  // namespace tenuon::ops::detail
