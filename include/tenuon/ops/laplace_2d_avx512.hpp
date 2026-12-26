// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Runtime-dispatched 8-wide AVX-512F/DQ + FMA3 kernels for double-precision
// 2D straight-segment Laplace layer potentials.

#include "tenuon/core/config.hpp"
#include "tenuon/ops/laplace_2d.cuh"

namespace tenuon::ops::detail {

void laplace_2d_segment_stream_linear_cpu_avx512(
    const double* targets,
    tenuon::core::Index n_t,
    const double* seg_start,
    const double* seg_end,
    tenuon::core::Index n_s,
    double mirror_y_sign,
    double clean_eta_tol,
    double* out_1,
    double* out_2,
    int num_threads);

void laplace_2d_segment_stream_const_cpu_avx512(
    const double* targets,
    tenuon::core::Index n_t,
    const double* seg_start,
    const double* seg_end,
    tenuon::core::Index n_s,
    StreamBranch2D branch,
    bool include_theta,
    double mirror_y_sign,
    double clean_eta_tol,
    double* out,
    int num_threads);

void laplace_2d_segment_velocity_linear_cpu_avx512(
    const double* targets,
    tenuon::core::Index n_t,
    const double* seg_start,
    const double* seg_end,
    tenuon::core::Index n_s,
    double mirror_y_sign,
    double* out_1,
    double* out_2,
    int num_threads,
    double clean_eta_tol = 1.0e-12);

void laplace_2d_segment_velocity_const_cpu_avx512(
    const double* targets,
    tenuon::core::Index n_t,
    const double* seg_start,
    const double* seg_end,
    tenuon::core::Index n_s,
    double mirror_y_sign,
    double clean_eta_tol,
    double* out,
    int num_threads);

void laplace_2d_segment_velocity_eval_cpu_avx512(
    const double* targets,
    tenuon::core::Index n_t,
    const double* seg_start,
    const double* seg_end,
    tenuon::core::Index n_s,
    const double* strength_1,
    const double* strength_2,
    const double* const_strength,
    double mirror_y_linear_sign,
    double mirror_y_const_sign,
    double clean_eta_tol,
    double* out,
    int num_threads);

}  // namespace tenuon::ops::detail
