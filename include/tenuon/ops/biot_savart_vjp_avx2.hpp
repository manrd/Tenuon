// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

#include "tenuon/ops/biot_savart_vjp.cuh"

namespace tenuon::ops::detail {

void biot_savart_open_polyline_masked_forward_cpu_avx2(
    MaskedTargetView<double> targets,
    MaskedPolylineView<double> sources,
    tenuon::core::Index n_cols,
    bool matrix_mode,
    double* TENUON_RESTRICT out_matrix,
    double* TENUON_RESTRICT out_eval,
    int num_threads);

void biot_savart_open_polyline_vjp_cpu_avx2(
    MaskedTargetView<double> targets,
    MaskedPolylineView<double> sources,
    const double* TENUON_RESTRICT adj_matrix,
    tenuon::core::Index n_cols,
    bool has_adj_matrix,
    PolylineVjpOut<double> out,
    int num_threads);

void biot_savart_2d_proj_vjp_cpu_avx2(
    OrientedTargetView<double> targets,
    Line2DSourceView<double> sources,
    tenuon::core::Vec3<double> axis,
    TargetCoreView<double> target_core,
    const double* TENUON_RESTRICT adj_out,
    Proj2DVjpOut<double> out,
    int num_threads);

}  // namespace tenuon::ops::detail
