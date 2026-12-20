// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Runtime-dispatched AVX2 cache-tiled matrix layout copy and addition kernels.

#include "tenuon/core/views.hpp"

namespace tenuon::ops::detail {

/// AVX2 cache-tiled 4x4 in-register transpose copy for double matrices.
void matrix_copy_layout_cpu_avx2(
    tenuon::core::MatrixView<const double> src,
    tenuon::core::MatrixView<double> dst,
    int num_threads = 0);

/// AVX2 cache-tiled matrix addition for double matrices across layouts.
void matrix_add_layout_cpu_avx2(
    tenuon::core::MatrixView<const double> a,
    tenuon::core::MatrixView<const double> b,
    tenuon::core::MatrixView<double> dst,
    int num_threads = 0);

}  // namespace tenuon::ops::detail
