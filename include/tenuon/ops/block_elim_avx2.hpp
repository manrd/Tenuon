// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

#include <cstdint>

#include "tenuon/core/config.hpp"

namespace tenuon::ops::detail {

void block3_schur_reduce_cpu_avx2(
    const double* jac,
    const double* rhs,
    const std::int64_t* order,
    const std::int64_t* parents,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    double* a,
    double* b,
    bool* bad,
    std::int64_t* pivots,
    double* scale,
    int num_threads);

void block3_schur_rhs_reduce_cpu_avx2(
    const double* jac,
    const double* rhs,
    const std::int64_t* order,
    const std::int64_t* parents,
    const double* b0,
    const bool* bad,
    const std::int64_t* pivots,
    const double* scale,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    double* b,
    int num_threads);

void block3_schur_recover_cpu_avx2(
    const double* a,
    const double* b,
    const double* x1,
    const bool* bad,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    double* out,
    int num_threads);

void sparse_dense_chain_update_cpu_avx2(
    double* jac,
    const double* ju,
    const double* dd_dx,
    const double* dd_du,
    const double* mat_m,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    int num_threads);

void linear_residual_check_cpu_avx2(
    const double* jac,
    const double* rhs,
    const double* step,
    tenuon::core::Index batch,
    tenuon::core::Index n3,
    bool* ok,
    int num_threads);

}  // namespace tenuon::ops::detail
