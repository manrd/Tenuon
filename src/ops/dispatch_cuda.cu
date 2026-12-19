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
    const tenuon::core::Stream& stream) {
    biot_savart_segment_eval<Real>(targets, sources, out, reg, tenuon::core::Backend::Cuda, stream);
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
    const tenuon::core::Stream& stream) {
    biot_savart_ray_eval<Real>(targets, sources, out, reg, tenuon::core::Backend::Cuda, stream);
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

template <typename Real>
void launch_laplace_polygon_matrices_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    Polygon3DView<Real> polys,
    PlaneLimit plane_limit,
    Real far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<Real> out_double,
    tenuon::core::MatrixView<Real> out_single,
    const tenuon::core::Stream& stream) {
    laplace_polygon_matrices<Real>(
        targets, polys, plane_limit, far_field_ratio, far_mode,
        out_double, out_single, tenuon::core::Backend::Cuda, stream);
}

template <typename Real>
void launch_laplace_polygon_eval_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    WeightedPolygon3DView<Real> polys,
    Real reg_radius,
    PlaneLimit plane_limit,
    Real far_field_ratio,
    FarFieldMode far_mode,
    PotentialAndGradOutputView<Real> out,
    const tenuon::core::Stream& stream) {
    laplace_polygon_eval<Real>(
        targets, polys, reg_radius, plane_limit, far_field_ratio, far_mode,
        out, tenuon::core::Backend::Cuda, stream);
}

template <typename Real>
void launch_laplace_polygon_single_matvec_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    Polygon3DView<Real> polys,
    const Real* sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    Real far_field_ratio,
    FarFieldMode far_mode,
    Real* out,
    const tenuon::core::Stream& stream) {
    laplace_polygon_single_matvec_cuda<Real>(
        targets, polys, sigma, n_cols, plane_limit, far_field_ratio, far_mode, out, stream);
}

template void launch_biot_savart_segment_eval_cuda<float>(
    tenuon::core::ConstVec3AoS<float>, SegmentSourceView<float>, tenuon::core::Vec3AoS<float>,
    Regularization, const tenuon::core::Stream&);
template void launch_biot_savart_segment_eval_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, SegmentSourceView<double>, tenuon::core::Vec3AoS<double>,
    Regularization, const tenuon::core::Stream&);

template void launch_biot_savart_segment_matrix_cuda<float>(
    OrientedTargetView<float>, SegmentSourceView<float>, tenuon::core::MatrixView<float>,
    Regularization, const tenuon::core::Stream&);
template void launch_biot_savart_segment_matrix_cuda<double>(
    OrientedTargetView<double>, SegmentSourceView<double>, tenuon::core::MatrixView<double>,
    Regularization, const tenuon::core::Stream&);

template void launch_biot_savart_ray_eval_cuda<float>(
    tenuon::core::ConstVec3AoS<float>, RaySourceView<float>, tenuon::core::Vec3AoS<float>,
    Regularization, const tenuon::core::Stream&);
template void launch_biot_savart_ray_eval_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, RaySourceView<double>, tenuon::core::Vec3AoS<double>,
    Regularization, const tenuon::core::Stream&);

template void launch_biot_savart_ray_matrix_cuda<float>(
    OrientedTargetView<float>, RaySourceView<float>, tenuon::core::MatrixView<float>,
    Regularization, const tenuon::core::Stream&);
template void launch_biot_savart_ray_matrix_cuda<double>(
    OrientedTargetView<double>, RaySourceView<double>, tenuon::core::MatrixView<double>,
    Regularization, const tenuon::core::Stream&);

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
    tenuon::core::ConstVec3AoS<float>, Polygon3DView<float>, PlaneLimit, float, FarFieldMode,
    tenuon::core::MatrixView<float>, tenuon::core::MatrixView<float>,
    const tenuon::core::Stream&);
template void launch_laplace_polygon_matrices_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<double>, tenuon::core::MatrixView<double>,
    const tenuon::core::Stream&);

template void launch_laplace_polygon_eval_cuda<float>(
    tenuon::core::ConstVec3AoS<float>, WeightedPolygon3DView<float>, float, PlaneLimit, float,
    FarFieldMode, PotentialAndGradOutputView<float>, const tenuon::core::Stream&);
template void launch_laplace_polygon_eval_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, WeightedPolygon3DView<double>, double, PlaneLimit, double,
    FarFieldMode, PotentialAndGradOutputView<double>, const tenuon::core::Stream&);

template void launch_laplace_polygon_single_matvec_cuda<float>(
    tenuon::core::ConstVec3AoS<float>, Polygon3DView<float>, const float*, tenuon::core::Index,
    PlaneLimit, float, FarFieldMode, float*, const tenuon::core::Stream&);
template void launch_laplace_polygon_single_matvec_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, const double*, tenuon::core::Index,
    PlaneLimit, double, FarFieldMode, double*, const tenuon::core::Stream&);

#endif

}  // namespace tenuon::ops
