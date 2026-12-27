// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/dispatch.hpp"

#include "gpu_preload.hpp"

namespace tenuon::ops {

#if TENUON_GPU_ENABLED

TENUON_DEFINE_GPU_PRELOAD(biot_savart_segment_eval)

template <typename Real>
void launch_biot_savart_segment_eval_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::Vec3AoS<Real> out,
    Regularization reg,
    const tenuon::core::Stream& stream,
    AccumulateMode acc_mode) {
    biot_savart_segment_eval<Real>(targets, sources, out, reg, stream.backend(), stream, acc_mode);
}

template void launch_biot_savart_segment_eval_cuda<float>(
    tenuon::core::ConstVec3AoS<float>, SegmentSourceView<float>, tenuon::core::Vec3AoS<float>,
    Regularization, const tenuon::core::Stream&, AccumulateMode);
template void launch_biot_savart_segment_eval_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, SegmentSourceView<double>, tenuon::core::Vec3AoS<double>,
    Regularization, const tenuon::core::Stream&, AccumulateMode);

#endif

}  // namespace tenuon::ops
