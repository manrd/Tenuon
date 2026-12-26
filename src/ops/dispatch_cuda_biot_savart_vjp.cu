// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/dispatch.hpp"

#include "gpu_preload.hpp"

namespace tenuon::ops {

#if TENUON_GPU_ENABLED

TENUON_DEFINE_GPU_PRELOAD(biot_savart_vjp)

template <typename Real>
void launch_biot_savart_polyline_diff_eval_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    PolylineDiffView<Real> src,
    TargetCoreView<Real> target_core,
    tenuon::core::Vec3AoS<Real> out,
    const tenuon::core::Stream& stream) {
    biot_savart_polyline_diff_eval_cuda<Real>(targets, src, target_core, out, stream);
}

template <typename Real>
void launch_biot_savart_polyline_diff_tensor_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    PolylineDiffView<Real> src,
    TargetCoreView<Real> target_core,
    Real* out,
    const tenuon::core::Stream& stream) {
    biot_savart_polyline_diff_tensor_cuda<Real>(targets, src, target_core, out, stream);
}

template <typename Real>
void launch_biot_savart_2d_proj_cuda(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    Real* out,
    const tenuon::core::Stream& stream,
    AccumulateMode acc_mode) {
    biot_savart_2d_proj_cuda<Real>(targets, sources, axis, target_core, out, stream, acc_mode);
}

void launch_biot_savart_2d_proj_mixed_f64_f32_cuda(
    OrientedTargetView<double> targets,
    Line2DSourceView<double> sources,
    tenuon::core::Vec3<double> axis,
    TargetCoreView<double> target_core,
    float* out,
    const tenuon::core::Stream& stream) {
    biot_savart_2d_proj_mixed_f64_f32_cuda(targets, sources, axis, target_core, out, stream);
}

template <typename Real>
void launch_biot_savart_2d_proj_vjp_cuda(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    const Real* adj_out,
    Proj2DVjpOut<Real> out,
    const tenuon::core::Stream& stream) {
    biot_savart_2d_proj_vjp_cuda<Real>(
        targets, sources, axis, target_core, adj_out, out, stream);
}

template <typename Real>
void launch_biot_savart_open_polyline_masked_forward_cuda(
    MaskedTargetView<Real> targets,
    MaskedPolylineView<Real> sources,
    tenuon::core::Index n_cols,
    bool matrix_mode,
    Real* out_matrix,
    Real* out_eval,
    const tenuon::core::Stream& stream) {
    biot_savart_open_polyline_masked_forward_cuda<Real>(
        targets, sources, n_cols, matrix_mode, out_matrix, out_eval, stream);
}

template <typename Real>
void launch_biot_savart_open_polyline_vjp_cuda(
    MaskedTargetView<Real> targets,
    MaskedPolylineView<Real> sources,
    const Real* adj_matrix,
    tenuon::core::Index n_cols,
    bool has_adj_matrix,
    PolylineVjpOut<Real> out,
    const tenuon::core::Stream& stream) {
    biot_savart_open_polyline_vjp_cuda<Real>(
        targets, sources, adj_matrix, n_cols, has_adj_matrix, out, stream);
}

template void launch_biot_savart_polyline_diff_eval_cuda<float>(
    tenuon::core::ConstVec3AoS<float>, PolylineDiffView<float>, TargetCoreView<float>,
    tenuon::core::Vec3AoS<float>, const tenuon::core::Stream&);
template void launch_biot_savart_polyline_diff_eval_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, PolylineDiffView<double>, TargetCoreView<double>,
    tenuon::core::Vec3AoS<double>, const tenuon::core::Stream&);

template void launch_biot_savart_polyline_diff_tensor_cuda<float>(
    tenuon::core::ConstVec3AoS<float>, PolylineDiffView<float>, TargetCoreView<float>,
    float*, const tenuon::core::Stream&);
template void launch_biot_savart_polyline_diff_tensor_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, PolylineDiffView<double>, TargetCoreView<double>,
    double*, const tenuon::core::Stream&);

template void launch_biot_savart_2d_proj_cuda<float>(
    OrientedTargetView<float>, Line2DSourceView<float>, tenuon::core::Vec3<float>,
    TargetCoreView<float>, float*, const tenuon::core::Stream&, AccumulateMode);
template void launch_biot_savart_2d_proj_cuda<double>(
    OrientedTargetView<double>, Line2DSourceView<double>, tenuon::core::Vec3<double>,
    TargetCoreView<double>, double*, const tenuon::core::Stream&, AccumulateMode);

template void launch_biot_savart_2d_proj_vjp_cuda<float>(
    OrientedTargetView<float>, Line2DSourceView<float>, tenuon::core::Vec3<float>,
    TargetCoreView<float>, const float*, Proj2DVjpOut<float>, const tenuon::core::Stream&);
template void launch_biot_savart_2d_proj_vjp_cuda<double>(
    OrientedTargetView<double>, Line2DSourceView<double>, tenuon::core::Vec3<double>,
    TargetCoreView<double>, const double*, Proj2DVjpOut<double>, const tenuon::core::Stream&);

template void launch_biot_savart_open_polyline_masked_forward_cuda<float>(
    MaskedTargetView<float>, MaskedPolylineView<float>, tenuon::core::Index, bool, float*, float*,
    const tenuon::core::Stream&);
template void launch_biot_savart_open_polyline_masked_forward_cuda<double>(
    MaskedTargetView<double>, MaskedPolylineView<double>, tenuon::core::Index, bool, double*, double*,
    const tenuon::core::Stream&);

template void launch_biot_savart_open_polyline_vjp_cuda<float>(
    MaskedTargetView<float>, MaskedPolylineView<float>, const float*, tenuon::core::Index, bool,
    PolylineVjpOut<float>, const tenuon::core::Stream&);
template void launch_biot_savart_open_polyline_vjp_cuda<double>(
    MaskedTargetView<double>, MaskedPolylineView<double>, const double*, tenuon::core::Index, bool,
    PolylineVjpOut<double>, const tenuon::core::Stream&);

#endif

}  // namespace tenuon::ops
