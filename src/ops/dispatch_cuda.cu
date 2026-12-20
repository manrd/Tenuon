// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/dispatch.hpp"

#include "tenuon/interact/vec_ops.cuh"

namespace tenuon::ops {

#if TENUON_CUDA_ENABLED

template <typename Real>
void launch_biot_savart_segment_eval_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::Vec3AoS<Real> out,
    Regularization reg,
    const tenuon::core::Stream& stream,
    AccumulateMode acc_mode) {
    biot_savart_segment_eval<Real>(targets, sources, out, reg, tenuon::core::Backend::Cuda, stream, acc_mode);
}

template <typename Real>
void launch_biot_savart_segment_matrix_cuda(
    OrientedTargetView<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::MatrixView<Real> out,
    Regularization reg,
    const tenuon::core::Stream& stream) {
    biot_savart_segment_matrix<Real>(targets, sources, out, reg, tenuon::core::Backend::Cuda, stream);
}

template <typename Real>
void launch_biot_savart_ray_eval_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    RaySourceView<Real> sources,
    tenuon::core::Vec3AoS<Real> out,
    Regularization reg,
    const tenuon::core::Stream& stream,
    AccumulateMode acc_mode) {
    biot_savart_ray_eval<Real>(targets, sources, out, reg, tenuon::core::Backend::Cuda, stream, acc_mode);
}

template <typename Real>
void launch_biot_savart_ray_matrix_cuda(
    OrientedTargetView<Real> targets,
    RaySourceView<Real> sources,
    tenuon::core::MatrixView<Real> out,
    Regularization reg,
    const tenuon::core::Stream& stream) {
    biot_savart_ray_matrix<Real>(targets, sources, out, reg, tenuon::core::Backend::Cuda, stream);
}

template <typename Real>
void launch_biot_savart_2d_proj_cuda(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    Real* out,
    const tenuon::core::Stream& stream) {
    biot_savart_2d_proj_cuda<Real>(targets, sources, axis, target_core, out, stream);
}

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

template <typename Real>
void launch_axpby_cuda(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<Real> y,
    const tenuon::core::Stream& stream) {
    tenuon::interact::axpby<Real>(alpha, x, beta, y, tenuon::core::Backend::Cuda, stream);
}

template <typename Real>
void launch_axpbypcz_cuda(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<const Real> y,
    Real gamma,
    tenuon::core::Span<const Real> z,
    Real delta,
    tenuon::core::Span<Real> w,
    const tenuon::core::Stream& stream) {
    tenuon::interact::axpbypcz<Real>(
        alpha, x, beta, y, gamma, z, delta, w, tenuon::core::Backend::Cuda, stream);
}

template <typename Real>
void launch_fused_update_vec3_cuda(
    tenuon::core::Vec3AoS<Real> x,
    Real c1,
    tenuon::core::ConstVec3AoS<Real> v1,
    Real c2,
    tenuon::core::ConstVec3AoS<Real> v2,
    tenuon::core::Vec3<Real> c0,
    const tenuon::core::Stream& stream) {
    tenuon::interact::fused_update_vec3<Real>(
        x, c1, v1, c2, v2, c0, tenuon::core::Backend::Cuda, stream);
}

void launch_precompute_polygons_3d_cuda(
    const double* corners,
    tenuon::core::Index n_polys,
    Polygon3DElement<double>* out,
    const tenuon::core::Stream& stream) {
    precompute_polygons_3d_from_corners_cuda<double>(corners, n_polys, out, stream);
}

template <typename OutReal>
void launch_laplace_polygon_matrices_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    tenuon::core::MatrixView<OutReal> out_single,
    const tenuon::core::Stream& stream) {
    laplace_polygon_matrices<OutReal>(
        targets, polys, plane_limit, far_field_ratio, far_mode,
        out_double, out_single, tenuon::core::Backend::Cuda, stream);
}

void launch_laplace_polygon_eval_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    WeightedPolygon3DView<double> polys,
    double reg_radius,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    PotentialAndGradOutputView<double> out,
    const tenuon::core::Stream& stream) {
    laplace_polygon_eval(
        targets, polys, reg_radius, plane_limit, far_field_ratio, far_mode,
        out, tenuon::core::Backend::Cuda, stream);
}

void launch_laplace_polygon_single_matvec_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const double* sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* out,
    const tenuon::core::Stream& stream) {
    laplace_polygon_single_matvec_cuda(
        targets, polys, sigma, n_cols, plane_limit, far_field_ratio, far_mode, out, stream);
}

template <typename OutReal>
void launch_laplace_polygon_pair_system_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys_a,
    Polygon3DView<double> polys_b,
    double pair_scale,
    const double* sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    double* out_rhs,
    const tenuon::core::Stream& stream) {
    laplace_polygon_pair_system_cuda<OutReal>(
        targets, polys_a, polys_b, pair_scale, sigma, n_cols,
        plane_limit, far_field_ratio, far_mode, out_double, out_rhs, stream);
}

// Explicit instantiations.
template void launch_biot_savart_segment_eval_cuda<float>(
    tenuon::core::ConstVec3AoS<float>, SegmentSourceView<float>, tenuon::core::Vec3AoS<float>,
    Regularization, const tenuon::core::Stream&, AccumulateMode);
template void launch_biot_savart_segment_eval_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, SegmentSourceView<double>, tenuon::core::Vec3AoS<double>,
    Regularization, const tenuon::core::Stream&, AccumulateMode);

template void launch_biot_savart_segment_matrix_cuda<float>(
    OrientedTargetView<float>, SegmentSourceView<float>, tenuon::core::MatrixView<float>,
    Regularization, const tenuon::core::Stream&);
template void launch_biot_savart_segment_matrix_cuda<double>(
    OrientedTargetView<double>, SegmentSourceView<double>, tenuon::core::MatrixView<double>,
    Regularization, const tenuon::core::Stream&);

template void launch_biot_savart_ray_eval_cuda<float>(
    tenuon::core::ConstVec3AoS<float>, RaySourceView<float>, tenuon::core::Vec3AoS<float>,
    Regularization, const tenuon::core::Stream&, AccumulateMode);
template void launch_biot_savart_ray_eval_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, RaySourceView<double>, tenuon::core::Vec3AoS<double>,
    Regularization, const tenuon::core::Stream&, AccumulateMode);

template void launch_biot_savart_ray_matrix_cuda<float>(
    OrientedTargetView<float>, RaySourceView<float>, tenuon::core::MatrixView<float>,
    Regularization, const tenuon::core::Stream&);
template void launch_biot_savart_ray_matrix_cuda<double>(
    OrientedTargetView<double>, RaySourceView<double>, tenuon::core::MatrixView<double>,
    Regularization, const tenuon::core::Stream&);

template void launch_biot_savart_2d_proj_cuda<float>(
    OrientedTargetView<float>, Line2DSourceView<float>, tenuon::core::Vec3<float>,
    TargetCoreView<float>, float*, const tenuon::core::Stream&);
template void launch_biot_savart_2d_proj_cuda<double>(
    OrientedTargetView<double>, Line2DSourceView<double>, tenuon::core::Vec3<double>,
    TargetCoreView<double>, double*, const tenuon::core::Stream&);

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

template void launch_axpby_cuda<float>(
    float, tenuon::core::Span<const float>, float, tenuon::core::Span<float>,
    const tenuon::core::Stream&);
template void launch_axpby_cuda<double>(
    double, tenuon::core::Span<const double>, double, tenuon::core::Span<double>,
    const tenuon::core::Stream&);

template void launch_axpbypcz_cuda<float>(
    float, tenuon::core::Span<const float>, float, tenuon::core::Span<const float>,
    float, tenuon::core::Span<const float>, float, tenuon::core::Span<float>,
    const tenuon::core::Stream&);
template void launch_axpbypcz_cuda<double>(
    double, tenuon::core::Span<const double>, double, tenuon::core::Span<const double>,
    double, tenuon::core::Span<const double>, double, tenuon::core::Span<double>,
    const tenuon::core::Stream&);

template void launch_fused_update_vec3_cuda<float>(
    tenuon::core::Vec3AoS<float>, float, tenuon::core::ConstVec3AoS<float>,
    float, tenuon::core::ConstVec3AoS<float>, tenuon::core::Vec3<float>,
    const tenuon::core::Stream&);
template void launch_fused_update_vec3_cuda<double>(
    tenuon::core::Vec3AoS<double>, double, tenuon::core::ConstVec3AoS<double>,
    double, tenuon::core::ConstVec3AoS<double>, tenuon::core::Vec3<double>,
    const tenuon::core::Stream&);

template void launch_laplace_polygon_matrices_cuda<float>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<float>, tenuon::core::MatrixView<float>,
    const tenuon::core::Stream&);
template void launch_laplace_polygon_matrices_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<double>, tenuon::core::MatrixView<double>,
    const tenuon::core::Stream&);

template void launch_laplace_polygon_pair_system_cuda<float>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, Polygon3DView<double>, double,
    const double*, tenuon::core::Index, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<float>, double*, const tenuon::core::Stream&);
template void launch_laplace_polygon_pair_system_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, Polygon3DView<double>, double,
    const double*, tenuon::core::Index, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<double>, double*, const tenuon::core::Stream&);

template <typename OutReal>
void launch_laplace_polygon_double_sets_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    const Polygon3DView<double>* sets,
    const double* weights,
    tenuon::core::Index n_sets,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    const tenuon::core::Stream& stream) {
    laplace_polygon_double_sets_cuda<OutReal>(
        targets, sets, weights, n_sets, plane_limit, far_field_ratio, far_mode, out_double, stream);
}

template <typename OutReal>
void launch_laplace_polygon_velocity_single_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* out,
    const tenuon::core::Stream& stream) {
    laplace_polygon_velocity_single_cuda<OutReal>(
        targets, polys, plane_limit, far_field_ratio, far_mode, out, stream);
}

template <typename OutReal>
void launch_laplace_polygon_velocity_double_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    double reg_radius,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* out,
    const tenuon::core::Stream& stream) {
    laplace_polygon_velocity_double_cuda<OutReal>(
        targets, polys, reg_radius, far_field_ratio, far_mode, out, stream);
}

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

template void launch_laplace_polygon_double_sets_cuda<float>(
    tenuon::core::ConstVec3AoS<double>, const Polygon3DView<double>*, const double*,
    tenuon::core::Index, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<float>, const tenuon::core::Stream&);
template void launch_laplace_polygon_double_sets_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, const Polygon3DView<double>*, const double*,
    tenuon::core::Index, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<double>, const tenuon::core::Stream&);

template void launch_laplace_polygon_velocity_single_cuda<float>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, PlaneLimit, double, FarFieldMode,
    float*, const tenuon::core::Stream&);
template void launch_laplace_polygon_velocity_single_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, PlaneLimit, double, FarFieldMode,
    double*, const tenuon::core::Stream&);

template void launch_laplace_polygon_velocity_double_cuda<float>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, double, double, FarFieldMode,
    float*, const tenuon::core::Stream&);
template void launch_laplace_polygon_velocity_double_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, double, double, FarFieldMode,
    double*, const tenuon::core::Stream&);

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

template <typename Real>
void launch_biot_savart_closed_loop_eval_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    ClosedLoopView<Real> loops,
    tenuon::core::Vec3AoS<Real> out,
    const tenuon::core::Stream& stream) {
    biot_savart_closed_loop_eval_cuda<Real>(targets, loops, out, stream);
}

template <typename Real>
void launch_biot_savart_closed_loop_matrix_cuda(
    OrientedTargetView<Real> targets,
    ClosedLoopView<Real> loops,
    tenuon::core::MatrixView<Real> out,
    const tenuon::core::Stream& stream) {
    biot_savart_closed_loop_matrix_cuda<Real>(targets, loops, out, stream);
}

template <typename Real>
void launch_biot_savart_closed_loop_tensor_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    ClosedLoopView<Real> loops,
    Real* out,
    const tenuon::core::Stream& stream) {
    biot_savart_closed_loop_tensor_cuda<Real>(targets, loops, out, stream);
}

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

template void launch_biot_savart_closed_loop_eval_cuda<float>(
    tenuon::core::ConstVec3AoS<float>, ClosedLoopView<float>, tenuon::core::Vec3AoS<float>,
    const tenuon::core::Stream&);
template void launch_biot_savart_closed_loop_eval_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, ClosedLoopView<double>, tenuon::core::Vec3AoS<double>,
    const tenuon::core::Stream&);

template void launch_biot_savart_closed_loop_matrix_cuda<float>(
    OrientedTargetView<float>, ClosedLoopView<float>, tenuon::core::MatrixView<float>,
    const tenuon::core::Stream&);
template void launch_biot_savart_closed_loop_matrix_cuda<double>(
    OrientedTargetView<double>, ClosedLoopView<double>, tenuon::core::MatrixView<double>,
    const tenuon::core::Stream&);

template void launch_biot_savart_closed_loop_tensor_cuda<float>(
    tenuon::core::ConstVec3AoS<float>, ClosedLoopView<float>, float*, const tenuon::core::Stream&);
template void launch_biot_savart_closed_loop_tensor_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, ClosedLoopView<double>, double*, const tenuon::core::Stream&);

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

template void launch_biot_savart_2d_proj_vjp_cuda<float>(
    OrientedTargetView<float>, Line2DSourceView<float>, tenuon::core::Vec3<float>,
    TargetCoreView<float>, const float*, Proj2DVjpOut<float>, const tenuon::core::Stream&);
template void launch_biot_savart_2d_proj_vjp_cuda<double>(
    OrientedTargetView<double>, Line2DSourceView<double>, tenuon::core::Vec3<double>,
    TargetCoreView<double>, const double*, Proj2DVjpOut<double>, const tenuon::core::Stream&);

// ---------------------------------------------------------------------------
// 2D segment Laplace and 3-DOF block-DAG Schur elimination CUDA launchers
// ---------------------------------------------------------------------------
template <typename Real>
void launch_laplace_2d_segment_stream_linear_cuda(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    Real mirror_y_sign,
    Real clean_eta_tol,
    Real* out_1,
    Real* out_2,
    const tenuon::core::Stream& stream) {
    laplace_2d_segment_stream_linear_cuda<Real>(
        targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, clean_eta_tol, out_1, out_2, stream);
}

template <typename Real>
void launch_laplace_2d_segment_stream_const_cuda(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    StreamBranch2D branch,
    bool include_theta,
    Real mirror_y_sign,
    Real clean_eta_tol,
    Real* out,
    const tenuon::core::Stream& stream) {
    laplace_2d_segment_stream_const_cuda<Real>(
        targets, n_t, seg_start, seg_end, n_s, branch, include_theta,
        mirror_y_sign, clean_eta_tol, out, stream);
}

template <typename Real>
void launch_laplace_2d_segment_velocity_linear_cuda(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    Real mirror_y_sign,
    Real* out_1,
    Real* out_2,
    const tenuon::core::Stream& stream) {
    laplace_2d_segment_velocity_linear_cuda<Real>(
        targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, out_1, out_2, stream);
}

template <typename Real>
void launch_laplace_2d_segment_velocity_const_cuda(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    Real mirror_y_sign,
    Real clean_eta_tol,
    Real* out,
    const tenuon::core::Stream& stream) {
    laplace_2d_segment_velocity_const_cuda<Real>(
        targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, clean_eta_tol, out, stream);
}

template <typename Real>
void launch_laplace_2d_segment_velocity_eval_cuda(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    const Real* strength_1,
    const Real* strength_2,
    const Real* const_strength,
    Real mirror_y_linear_sign,
    Real mirror_y_const_sign,
    Real clean_eta_tol,
    Real* out,
    const tenuon::core::Stream& stream) {
    laplace_2d_segment_velocity_eval_cuda<Real>(
        targets, n_t, seg_start, seg_end, n_s, strength_1, strength_2, const_strength,
        mirror_y_linear_sign, mirror_y_const_sign, clean_eta_tol, out, stream);
}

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

template void launch_laplace_2d_segment_stream_linear_cuda<float>(
    const float*, tenuon::core::Index, const float*, const float*, tenuon::core::Index,
    float, float, float*, float*, const tenuon::core::Stream&);
template void launch_laplace_2d_segment_stream_linear_cuda<double>(
    const double*, tenuon::core::Index, const double*, const double*, tenuon::core::Index,
    double, double, double*, double*, const tenuon::core::Stream&);

template void launch_laplace_2d_segment_stream_const_cuda<float>(
    const float*, tenuon::core::Index, const float*, const float*, tenuon::core::Index,
    StreamBranch2D, bool, float, float, float*, const tenuon::core::Stream&);
template void launch_laplace_2d_segment_stream_const_cuda<double>(
    const double*, tenuon::core::Index, const double*, const double*, tenuon::core::Index,
    StreamBranch2D, bool, double, double, double*, const tenuon::core::Stream&);

template void launch_laplace_2d_segment_velocity_linear_cuda<float>(
    const float*, tenuon::core::Index, const float*, const float*, tenuon::core::Index,
    float, float*, float*, const tenuon::core::Stream&);
template void launch_laplace_2d_segment_velocity_linear_cuda<double>(
    const double*, tenuon::core::Index, const double*, const double*, tenuon::core::Index,
    double, double*, double*, const tenuon::core::Stream&);

template void launch_laplace_2d_segment_velocity_const_cuda<float>(
    const float*, tenuon::core::Index, const float*, const float*, tenuon::core::Index,
    float, float, float*, const tenuon::core::Stream&);
template void launch_laplace_2d_segment_velocity_const_cuda<double>(
    const double*, tenuon::core::Index, const double*, const double*, tenuon::core::Index,
    double, double, double*, const tenuon::core::Stream&);

template void launch_laplace_2d_segment_velocity_eval_cuda<float>(
    const float*, tenuon::core::Index, const float*, const float*, tenuon::core::Index,
    const float*, const float*, const float*, float, float, float, float*, const tenuon::core::Stream&);
template void launch_laplace_2d_segment_velocity_eval_cuda<double>(
    const double*, tenuon::core::Index, const double*, const double*, tenuon::core::Index,
    const double*, const double*, const double*, double, double, double, double*, const tenuon::core::Stream&);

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

template <typename Real>
void launch_laplace_line_singularity_eval_cuda(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* sources,
    const Real* monopole,
    const Real* dipole,
    tenuon::core::Index n_s,
    Real* out,
    const tenuon::core::Stream& stream) {
    laplace_line_singularity_eval_cuda<Real>(
        targets, n_t, sources, monopole, dipole, n_s, out, stream);
}

template void launch_laplace_line_singularity_eval_cuda<float>(
    const float*, tenuon::core::Index, const float*, const float*, const float*,
    tenuon::core::Index, float*, const tenuon::core::Stream&);
template void launch_laplace_line_singularity_eval_cuda<double>(
    const double*, tenuon::core::Index, const double*, const double*, const double*,
    tenuon::core::Index, double*, const tenuon::core::Stream&);

#endif

}  // namespace tenuon::ops
