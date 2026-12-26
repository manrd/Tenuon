// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Runtime-dispatched AVX2+FMA3 kernels for FP64 planar polygon Laplace potentials.
// Near-field evaluation falls back to the exact scalar routines in laplace_polygon.cuh.

#include "tenuon/core/config.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/ops/laplace_polygon.cuh"

namespace tenuon::ops::detail {

/// AVX2+FMA3 far-field dual-matrix assembly (FP64 compute, OutReal storage).
template <typename OutReal>
void laplace_polygon_matrices_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    tenuon::core::MatrixView<OutReal> out_single,
    int num_threads = 0);

/// AVX2+FMA3 far-field matrix-free single-layer product R = B @ sigma (shape N_t x K).
void laplace_polygon_single_matvec_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const double* sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* out,
    int num_threads = 0);

/// AVX2+FMA3 far-field matrix-free double-layer product R = C @ double_density (shape N_t x K).
void laplace_polygon_double_matvec_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const double* double_density,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* out,
    int num_threads = 0);

/// AVX2+FMA3 far-field matrix-free paired double-layer product R = (C_a + s * C_b) @ double_density.
void laplace_polygon_pair_matvec_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys_a,
    Polygon3DView<double> polys_b,
    double pair_scale,
    const double* double_density,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* out,
    int num_threads = 0);

/// AVX2+FMA3 far-field fused paired double-layer matrix and single-layer RHS evaluation.
template <typename OutReal>
void laplace_polygon_pair_system_cpu_avx2(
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

/// AVX2+FMA3 weighted sum of double-layer matrices across polygon sets (left to right).
template <typename OutReal>
void laplace_polygon_double_sets_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    const Polygon3DView<double>* sets,
    const double* weights,
    tenuon::core::Index n_sets,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    int num_threads = 0);

/// AVX2+FMA3 single-layer velocity tensor +grad(Phi_S), shape (N_t, M, 3).
template <typename OutReal>
void laplace_polygon_velocity_single_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* out,
    int num_threads = 0);

/// AVX2+FMA3 double-layer velocity tensor +grad(Phi_D), shape (N_t, M, 3).
template <typename OutReal>
void laplace_polygon_velocity_double_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    double reg_radius,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* out,
    int num_threads = 0);

}  // namespace tenuon::ops::detail
