// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/dispatch.hpp"

#include "gpu_preload.hpp"

namespace tenuon::ops {

#if TENUON_GPU_ENABLED

TENUON_DEFINE_GPU_PRELOAD(block_elim)

template <typename Real>
void launch_block3_schur_reduce_cuda(
    const Real* jac,
    const Real* rhs,
    const std::int64_t* order,
    const std::int64_t* parents,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    Real* a,
    Real* b,
    bool* bad,
    std::int64_t* pivots,
    Real* scale,
    const tenuon::core::Stream& stream) {
    block3_schur_reduce_cuda<Real>(
        jac, rhs, order, parents, batch, n, a, b, bad, pivots, scale, stream);
}

template <typename Real>
void launch_block3_schur_rhs_reduce_cuda(
    const Real* jac,
    const Real* rhs,
    const std::int64_t* order,
    const std::int64_t* parents,
    const Real* b0,
    const bool* bad,
    const std::int64_t* pivots,
    const Real* scale,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    Real* b,
    const tenuon::core::Stream& stream) {
    block3_schur_rhs_reduce_cuda<Real>(
        jac, rhs, order, parents, b0, bad, pivots, scale, batch, n, b, stream);
}

template <typename Real>
void launch_block3_schur_recover_cuda(
    const Real* a,
    const Real* b,
    const Real* x1,
    const bool* bad,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    Real* out,
    const tenuon::core::Stream& stream) {
    block3_schur_recover_cuda<Real>(a, b, x1, bad, batch, n, out, stream);
}

template <typename Real>
void launch_sparse_dense_chain_update_cuda(
    Real* jac,
    const Real* ju,
    const Real* dd_dx,
    const Real* dd_du,
    const Real* mat_m,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    const tenuon::core::Stream& stream) {
    sparse_dense_chain_update_cuda<Real>(jac, ju, dd_dx, dd_du, mat_m, batch, n, stream);
}

template <typename Real>
void launch_linear_residual_check_cuda(
    const Real* jac,
    const Real* rhs,
    const Real* step,
    tenuon::core::Index batch,
    tenuon::core::Index n3,
    bool* ok,
    const tenuon::core::Stream& stream) {
    linear_residual_check_cuda<Real>(jac, rhs, step, batch, n3, ok, stream);
}

template void launch_block3_schur_reduce_cuda<float>(
    const float*, const float*, const std::int64_t*, const std::int64_t*,
    tenuon::core::Index, tenuon::core::Index, float*, float*, bool*, std::int64_t*, float*,
    const tenuon::core::Stream&);
template void launch_block3_schur_reduce_cuda<double>(
    const double*, const double*, const std::int64_t*, const std::int64_t*,
    tenuon::core::Index, tenuon::core::Index, double*, double*, bool*, std::int64_t*, double*,
    const tenuon::core::Stream&);

template void launch_block3_schur_rhs_reduce_cuda<float>(
    const float*, const float*, const std::int64_t*, const std::int64_t*,
    const float*, const bool*, const std::int64_t*, const float*,
    tenuon::core::Index, tenuon::core::Index, float*, const tenuon::core::Stream&);
template void launch_block3_schur_rhs_reduce_cuda<double>(
    const double*, const double*, const std::int64_t*, const std::int64_t*,
    const double*, const bool*, const std::int64_t*, const double*,
    tenuon::core::Index, tenuon::core::Index, double*, const tenuon::core::Stream&);

template void launch_block3_schur_recover_cuda<float>(
    const float*, const float*, const float*, const bool*,
    tenuon::core::Index, tenuon::core::Index, float*, const tenuon::core::Stream&);
template void launch_block3_schur_recover_cuda<double>(
    const double*, const double*, const double*, const bool*,
    tenuon::core::Index, tenuon::core::Index, double*, const tenuon::core::Stream&);

template void launch_sparse_dense_chain_update_cuda<float>(
    float*, const float*, const float*, const float*, const float*,
    tenuon::core::Index, tenuon::core::Index, const tenuon::core::Stream&);
template void launch_sparse_dense_chain_update_cuda<double>(
    double*, const double*, const double*, const double*, const double*,
    tenuon::core::Index, tenuon::core::Index, const tenuon::core::Stream&);

template void launch_linear_residual_check_cuda<float>(
    const float*, const float*, const float*, tenuon::core::Index, tenuon::core::Index, bool*,
    const tenuon::core::Stream&);
template void launch_linear_residual_check_cuda<double>(
    const double*, const double*, const double*, tenuon::core::Index, tenuon::core::Index, bool*,
    const tenuon::core::Stream&);

#endif

}  // namespace tenuon::ops
