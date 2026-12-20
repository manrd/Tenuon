// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/dispatch.hpp"

namespace tenuon::ops {

#if TENUON_GPU_ENABLED

template <typename Real>
void launch_matrix_copy_layout_cuda(
    tenuon::core::MatrixView<const Real> src,
    tenuon::core::MatrixView<Real> dst,
    const tenuon::core::Stream& stream) {
    matrix_copy_layout_cuda<Real>(src, dst, stream);
}

template <typename Real>
void launch_matrix_add_layout_cuda(
    tenuon::core::MatrixView<const Real> a,
    tenuon::core::MatrixView<const Real> b,
    tenuon::core::MatrixView<Real> dst,
    const tenuon::core::Stream& stream) {
    matrix_add_layout_cuda<Real>(a, b, dst, stream);
}

template void launch_matrix_copy_layout_cuda<float>(
    tenuon::core::MatrixView<const float>, tenuon::core::MatrixView<float>,
    const tenuon::core::Stream&);
template void launch_matrix_copy_layout_cuda<double>(
    tenuon::core::MatrixView<const double>, tenuon::core::MatrixView<double>,
    const tenuon::core::Stream&);

template void launch_matrix_add_layout_cuda<float>(
    tenuon::core::MatrixView<const float>, tenuon::core::MatrixView<const float>,
    tenuon::core::MatrixView<float>, const tenuon::core::Stream&);
template void launch_matrix_add_layout_cuda<double>(
    tenuon::core::MatrixView<const double>, tenuon::core::MatrixView<const double>,
    tenuon::core::MatrixView<double>, const tenuon::core::Stream&);

#endif

}  // namespace tenuon::ops
