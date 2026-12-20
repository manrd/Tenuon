// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/dispatch.hpp"

namespace tenuon::ops {

#if TENUON_GPU_ENABLED

template <typename Real>
void launch_biot_savart_open_polyline_eval_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::Vec3AoS<Real> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream,
    AccumulateMode acc_mode) {
    biot_savart_open_polyline_eval_cuda<Real>(
        targets, sources, target_core, out, include_segments, include_rays, reg, stream, acc_mode);
}

template <typename Real>
void launch_biot_savart_open_polyline_matrix_cuda(
    OrientedTargetView<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::MatrixView<Real> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream) {
    biot_savart_open_polyline_matrix_cuda<Real>(
        targets, sources, target_core, out, include_segments, include_rays, reg, stream);
}

template <typename Real>
void launch_biot_savart_open_polyline_tensor_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    Real* out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream) {
    biot_savart_open_polyline_tensor_cuda<Real>(
        targets, sources, target_core, out, include_segments, include_rays, reg, stream);
}

template void launch_biot_savart_open_polyline_eval_cuda<float>(
    tenuon::core::ConstVec3AoS<float>, OpenPolylineView<float>, TargetCoreView<float>,
    tenuon::core::Vec3AoS<float>, bool, bool, Regularization, const tenuon::core::Stream&, AccumulateMode);
template void launch_biot_savart_open_polyline_eval_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, OpenPolylineView<double>, TargetCoreView<double>,
    tenuon::core::Vec3AoS<double>, bool, bool, Regularization, const tenuon::core::Stream&, AccumulateMode);

template void launch_biot_savart_open_polyline_matrix_cuda<float>(
    OrientedTargetView<float>, OpenPolylineView<float>, TargetCoreView<float>,
    tenuon::core::MatrixView<float>, bool, bool, Regularization, const tenuon::core::Stream&);
template void launch_biot_savart_open_polyline_matrix_cuda<double>(
    OrientedTargetView<double>, OpenPolylineView<double>, TargetCoreView<double>,
    tenuon::core::MatrixView<double>, bool, bool, Regularization, const tenuon::core::Stream&);

template void launch_biot_savart_open_polyline_tensor_cuda<float>(
    tenuon::core::ConstVec3AoS<float>, OpenPolylineView<float>, TargetCoreView<float>,
    float*, bool, bool, Regularization, const tenuon::core::Stream&);
template void launch_biot_savart_open_polyline_tensor_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, OpenPolylineView<double>, TargetCoreView<double>,
    double*, bool, bool, Regularization, const tenuon::core::Stream&);

#endif

}  // namespace tenuon::ops
