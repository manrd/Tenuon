// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Runtime-dispatched 4-wide AVX2 + FMA3 kernel for double-precision
// 3D line-singularity Laplace evaluation.

#include "tenuon/core/config.hpp"

namespace tenuon::ops::detail {

void laplace_line_singularity_eval_cpu_avx2(
    const double* targets,
    tenuon::core::Index n_t,
    const double* sources,
    const double* monopole,
    const double* dipole,
    tenuon::core::Index n_s,
    double* out,
    int num_threads);

}  // namespace tenuon::ops::detail
