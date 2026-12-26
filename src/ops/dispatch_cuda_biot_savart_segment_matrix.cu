// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/dispatch.hpp"

#include "gpu_preload.hpp"

namespace tenuon::ops {

#if TENUON_GPU_ENABLED

TENUON_DEFINE_GPU_PRELOAD(biot_savart_segment_matrix)

template <typename Real>
void launch_biot_savart_segment_matrix_cuda(
    OrientedTargetView<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::MatrixView<Real> out,
    Regularization reg,
    const tenuon::core::Stream& stream) {
    biot_savart_segment_matrix<Real>(targets, sources, out, reg, stream.backend(), stream);
}

template void launch_biot_savart_segment_matrix_cuda<float>(
    OrientedTargetView<float>, SegmentSourceView<float>, tenuon::core::MatrixView<float>,
    Regularization, const tenuon::core::Stream&);
template void launch_biot_savart_segment_matrix_cuda<double>(
    OrientedTargetView<double>, SegmentSourceView<double>, tenuon::core::MatrixView<double>,
    Regularization, const tenuon::core::Stream&);

#endif

}  // namespace tenuon::ops
