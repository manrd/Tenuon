// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/dispatch.hpp"

#include "gpu_preload.hpp"

namespace tenuon::ops {

#if TENUON_GPU_ENABLED

TENUON_DEFINE_GPU_PRELOAD(biot_savart_polyline)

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
    const tenuon::core::Stream& stream,
    tenuon::core::Index n_cols) {
    biot_savart_open_polyline_tensor_cuda<Real>(
        targets, sources, target_core, out, include_segments, include_rays, reg, stream, n_cols);
}

void launch_biot_savart_open_polyline_eval_mixed_f64_f32_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::Vec3AoS<float> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream) {
    biot_savart_open_polyline_eval_mixed_f64_f32_cuda(
        targets, sources, target_core, out, include_segments, include_rays, reg, stream);
}

void launch_biot_savart_open_polyline_matrix_mixed_f64_f32_cuda(
    OrientedTargetView<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::MatrixView<float> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream) {
    biot_savart_open_polyline_matrix_mixed_f64_f32_cuda(
        targets, sources, target_core, out, include_segments, include_rays, reg, stream);
}

void launch_biot_savart_open_polyline_tensor_mixed_f64_f32_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    float* out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream,
    tenuon::core::Index n_cols) {
    biot_savart_open_polyline_tensor_mixed_f64_f32_cuda(
        targets, sources, target_core, out, include_segments, include_rays, reg, stream, n_cols);
}

template <typename Real>
void launch_biot_savart_open_polyline_eval_batch_cuda(
    tenuon::core::Index n_batch,
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    const Real* ray_dir,
    bool ray_dir_per_source,
    const Real* strength,
    Real* out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream,
    AccumulateMode acc_mode) {
    biot_savart_open_polyline_eval_batch_cuda<Real>(
        n_batch, targets, sources, ray_dir, ray_dir_per_source, strength, out,
        include_segments, include_rays, reg, stream, acc_mode);
}

template <typename Real>
void launch_biot_savart_open_polyline_matrix_batch_cuda(
    tenuon::core::Index n_batch,
    OrientedTargetView<Real> targets,
    OpenPolylineView<Real> sources,
    const Real* ray_dir,
    bool ray_dir_per_source,
    tenuon::core::Index n_cols,
    Real* out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream) {
    biot_savart_open_polyline_matrix_batch_cuda<Real>(
        n_batch, targets, sources, ray_dir, ray_dir_per_source, n_cols, out,
        include_segments, include_rays, reg, stream);
}

template <typename Real>
void launch_biot_savart_open_polyline_tensor_batch_cuda(
    tenuon::core::Index n_batch,
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    const Real* ray_dir,
    bool ray_dir_per_source,
    Real* out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream) {
    biot_savart_open_polyline_tensor_batch_cuda<Real>(
        n_batch, targets, sources, ray_dir, ray_dir_per_source, out,
        include_segments, include_rays, reg, stream);
}

template <typename Real>
void launch_biot_savart_2d_proj_batch_cuda(
    tenuon::core::Index n_batch,
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    const Real* strength_batch,
    const Real* axis_batch,
    Real* out,
    const tenuon::core::Stream& stream) {
    biot_savart_2d_proj_batch_cuda<Real>(
        n_batch, targets, sources, strength_batch, axis_batch, out, stream);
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
    float*, bool, bool, Regularization, const tenuon::core::Stream&, tenuon::core::Index);
template void launch_biot_savart_open_polyline_tensor_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, OpenPolylineView<double>, TargetCoreView<double>,
    double*, bool, bool, Regularization, const tenuon::core::Stream&, tenuon::core::Index);

template void launch_biot_savart_open_polyline_eval_batch_cuda<float>(
    tenuon::core::Index, tenuon::core::ConstVec3AoS<float>, OpenPolylineView<float>,
    const float*, bool, const float*, float*, bool, bool, Regularization,
    const tenuon::core::Stream&, AccumulateMode);
template void launch_biot_savart_open_polyline_eval_batch_cuda<double>(
    tenuon::core::Index, tenuon::core::ConstVec3AoS<double>, OpenPolylineView<double>,
    const double*, bool, const double*, double*, bool, bool, Regularization,
    const tenuon::core::Stream&, AccumulateMode);

template void launch_biot_savart_open_polyline_matrix_batch_cuda<float>(
    tenuon::core::Index, OrientedTargetView<float>, OpenPolylineView<float>,
    const float*, bool, tenuon::core::Index, float*, bool, bool, Regularization,
    const tenuon::core::Stream&);
template void launch_biot_savart_open_polyline_matrix_batch_cuda<double>(
    tenuon::core::Index, OrientedTargetView<double>, OpenPolylineView<double>,
    const double*, bool, tenuon::core::Index, double*, bool, bool, Regularization,
    const tenuon::core::Stream&);

template void launch_biot_savart_open_polyline_tensor_batch_cuda<float>(
    tenuon::core::Index, tenuon::core::ConstVec3AoS<float>, OpenPolylineView<float>,
    const float*, bool, float*, bool, bool, Regularization, const tenuon::core::Stream&);
template void launch_biot_savart_open_polyline_tensor_batch_cuda<double>(
    tenuon::core::Index, tenuon::core::ConstVec3AoS<double>, OpenPolylineView<double>,
    const double*, bool, double*, bool, bool, Regularization, const tenuon::core::Stream&);

template void launch_biot_savart_2d_proj_batch_cuda<float>(
    tenuon::core::Index, OrientedTargetView<float>, Line2DSourceView<float>,
    const float*, const float*, float*, const tenuon::core::Stream&);
template void launch_biot_savart_2d_proj_batch_cuda<double>(
    tenuon::core::Index, OrientedTargetView<double>, Line2DSourceView<double>,
    const double*, const double*, double*, const tenuon::core::Stream&);

#endif

}  // namespace tenuon::ops
