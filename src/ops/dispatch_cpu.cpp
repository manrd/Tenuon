#include "tenuon/ops/dispatch.hpp"

#include "tenuon/interact/vec_ops.cuh"

namespace tenuon::ops {

template <typename Real>
void launch_biot_savart_segment_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::Vec3AoS<Real> out,
    Regularization reg) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    biot_savart_segment_eval<Real>(targets, sources, out, reg, tenuon::core::Backend::Cpu, st);
}

template <typename Real>
void launch_biot_savart_segment_matrix_cpu(
    OrientedTargetView<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::MatrixView<Real> out,
    Regularization reg) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    biot_savart_segment_matrix<Real>(targets, sources, out, reg, tenuon::core::Backend::Cpu, st);
}

template <typename Real>
void launch_biot_savart_ray_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    RaySourceView<Real> sources,
    tenuon::core::Vec3AoS<Real> out,
    Regularization reg) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    biot_savart_ray_eval<Real>(targets, sources, out, reg, tenuon::core::Backend::Cpu, st);
}

template <typename Real>
void launch_biot_savart_ray_matrix_cpu(
    OrientedTargetView<Real> targets,
    RaySourceView<Real> sources,
    tenuon::core::MatrixView<Real> out,
    Regularization reg) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    biot_savart_ray_matrix<Real>(targets, sources, out, reg, tenuon::core::Backend::Cpu, st);
}

template <typename Real>
void launch_axpby_cpu(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<Real> y) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    tenuon::interact::axpby<Real>(alpha, x, beta, y, tenuon::core::Backend::Cpu, st);
}

template <typename Real>
void launch_axpbypcz_cpu(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<const Real> y,
    Real gamma,
    tenuon::core::Span<const Real> z,
    Real delta,
    tenuon::core::Span<Real> w) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    tenuon::interact::axpbypcz<Real>(alpha, x, beta, y, gamma, z, delta, w, tenuon::core::Backend::Cpu, st);
}

template <typename Real>
void launch_fused_update_vec3_cpu(
    tenuon::core::Vec3AoS<Real> x,
    Real c1,
    tenuon::core::ConstVec3AoS<Real> v1,
    Real c2,
    tenuon::core::ConstVec3AoS<Real> v2,
    tenuon::core::Vec3<Real> c0) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    tenuon::interact::fused_update_vec3<Real>(x, c1, v1, c2, v2, c0, tenuon::core::Backend::Cpu, st);
}

template <typename Real>
void launch_laplace_polygon_matrices_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    Polygon3DView<Real> polys,
    PlaneLimit plane_limit,
    Real far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<Real> out_double,
    tenuon::core::MatrixView<Real> out_single) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    laplace_polygon_matrices<Real>(
        targets, polys, plane_limit, far_field_ratio, far_mode,
        out_double, out_single, tenuon::core::Backend::Cpu, st);
}

template <typename Real>
void launch_laplace_polygon_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    WeightedPolygon3DView<Real> polys,
    Real reg_radius,
    PlaneLimit plane_limit,
    Real far_field_ratio,
    FarFieldMode far_mode,
    PotentialAndGradOutputView<Real> out) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    laplace_polygon_eval<Real>(
        targets, polys, reg_radius, plane_limit, far_field_ratio, far_mode,
        out, tenuon::core::Backend::Cpu, st);
}

template <typename Real>
void launch_laplace_polygon_single_matvec_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    Polygon3DView<Real> polys,
    const Real* sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    Real far_field_ratio,
    FarFieldMode far_mode,
    Real* out) {
    laplace_polygon_single_matvec_cpu<Real>(
        targets, polys, sigma, n_cols, plane_limit, far_field_ratio, far_mode, out);
}

// Explicit instantiations for float and double.
template void launch_biot_savart_segment_eval_cpu<float>(
    tenuon::core::ConstVec3AoS<float>, SegmentSourceView<float>, tenuon::core::Vec3AoS<float>, Regularization);
template void launch_biot_savart_segment_eval_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, SegmentSourceView<double>, tenuon::core::Vec3AoS<double>, Regularization);

template void launch_biot_savart_segment_matrix_cpu<float>(
    OrientedTargetView<float>, SegmentSourceView<float>, tenuon::core::MatrixView<float>, Regularization);
template void launch_biot_savart_segment_matrix_cpu<double>(
    OrientedTargetView<double>, SegmentSourceView<double>, tenuon::core::MatrixView<double>, Regularization);

template void launch_biot_savart_ray_eval_cpu<float>(
    tenuon::core::ConstVec3AoS<float>, RaySourceView<float>, tenuon::core::Vec3AoS<float>, Regularization);
template void launch_biot_savart_ray_eval_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, RaySourceView<double>, tenuon::core::Vec3AoS<double>, Regularization);

template void launch_biot_savart_ray_matrix_cpu<float>(
    OrientedTargetView<float>, RaySourceView<float>, tenuon::core::MatrixView<float>, Regularization);
template void launch_biot_savart_ray_matrix_cpu<double>(
    OrientedTargetView<double>, RaySourceView<double>, tenuon::core::MatrixView<double>, Regularization);

template void launch_axpby_cpu<float>(float, tenuon::core::Span<const float>, float, tenuon::core::Span<float>);
template void launch_axpby_cpu<double>(double, tenuon::core::Span<const double>, double, tenuon::core::Span<double>);

template void launch_axpbypcz_cpu<float>(
    float, tenuon::core::Span<const float>, float, tenuon::core::Span<const float>,
    float, tenuon::core::Span<const float>, float, tenuon::core::Span<float>);
template void launch_axpbypcz_cpu<double>(
    double, tenuon::core::Span<const double>, double, tenuon::core::Span<const double>,
    double, tenuon::core::Span<const double>, double, tenuon::core::Span<double>);

template void launch_fused_update_vec3_cpu<float>(
    tenuon::core::Vec3AoS<float>, float, tenuon::core::ConstVec3AoS<float>,
    float, tenuon::core::ConstVec3AoS<float>, tenuon::core::Vec3<float>);
template void launch_fused_update_vec3_cpu<double>(
    tenuon::core::Vec3AoS<double>, double, tenuon::core::ConstVec3AoS<double>,
    double, tenuon::core::ConstVec3AoS<double>, tenuon::core::Vec3<double>);

template void launch_laplace_polygon_matrices_cpu<float>(
    tenuon::core::ConstVec3AoS<float>, Polygon3DView<float>, PlaneLimit, float, FarFieldMode,
    tenuon::core::MatrixView<float>, tenuon::core::MatrixView<float>);
template void launch_laplace_polygon_matrices_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<double>, tenuon::core::MatrixView<double>);

template void launch_laplace_polygon_eval_cpu<float>(
    tenuon::core::ConstVec3AoS<float>, WeightedPolygon3DView<float>, float, PlaneLimit, float,
    FarFieldMode, PotentialAndGradOutputView<float>);
template void launch_laplace_polygon_eval_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, WeightedPolygon3DView<double>, double, PlaneLimit, double,
    FarFieldMode, PotentialAndGradOutputView<double>);

template void launch_laplace_polygon_single_matvec_cpu<float>(
    tenuon::core::ConstVec3AoS<float>, Polygon3DView<float>, const float*, tenuon::core::Index,
    PlaneLimit, float, FarFieldMode, float*);
template void launch_laplace_polygon_single_matvec_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, const double*, tenuon::core::Index,
    PlaneLimit, double, FarFieldMode, double*);

}  // namespace tenuon::ops
