// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/dispatch.hpp"

#include "tenuon/interact/vec_ops.cuh"

namespace tenuon::ops {

template <typename Real>
void launch_biot_savart_segment_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::Vec3AoS<Real> out,
    Regularization reg,
    AccumulateMode acc_mode,
    int num_threads) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    biot_savart_segment_eval<Real>(
        targets, sources, out, reg, tenuon::core::Backend::Cpu, st, acc_mode, num_threads);
}

template <typename Real>
void launch_biot_savart_segment_matrix_cpu(
    OrientedTargetView<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::MatrixView<Real> out,
    Regularization reg,
    int num_threads) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    biot_savart_segment_matrix<Real>(
        targets, sources, out, reg, tenuon::core::Backend::Cpu, st, num_threads);
}

template <typename Real>
void launch_biot_savart_ray_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    RaySourceView<Real> sources,
    tenuon::core::Vec3AoS<Real> out,
    Regularization reg,
    AccumulateMode acc_mode,
    int num_threads) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    biot_savart_ray_eval<Real>(
        targets, sources, out, reg, tenuon::core::Backend::Cpu, st, acc_mode, num_threads);
}

template <typename Real>
void launch_biot_savart_ray_matrix_cpu(
    OrientedTargetView<Real> targets,
    RaySourceView<Real> sources,
    tenuon::core::MatrixView<Real> out,
    Regularization reg,
    int num_threads) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    biot_savart_ray_matrix<Real>(
        targets, sources, out, reg, tenuon::core::Backend::Cpu, st, num_threads);
}

template <typename Real>
void launch_axpby_cpu(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<Real> y,
    int num_threads) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    tenuon::interact::axpby<Real>(alpha, x, beta, y, tenuon::core::Backend::Cpu, st, num_threads);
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
    tenuon::core::Span<Real> w,
    int num_threads) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    tenuon::interact::axpbypcz<Real>(
        alpha, x, beta, y, gamma, z, delta, w, tenuon::core::Backend::Cpu, st, num_threads);
}

template <typename Real>
void launch_fused_update_vec3_cpu(
    tenuon::core::Vec3AoS<Real> x,
    Real c1,
    tenuon::core::ConstVec3AoS<Real> v1,
    Real c2,
    tenuon::core::ConstVec3AoS<Real> v2,
    tenuon::core::Vec3<Real> c0,
    int num_threads) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    tenuon::interact::fused_update_vec3<Real>(
        x, c1, v1, c2, v2, c0, tenuon::core::Backend::Cpu, st, num_threads);
}

template <typename OutReal>
void launch_laplace_polygon_matrices_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    tenuon::core::MatrixView<OutReal> out_single,
    int num_threads) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    laplace_polygon_matrices<OutReal>(
        targets, polys, plane_limit, far_field_ratio, far_mode,
        out_double, out_single, tenuon::core::Backend::Cpu, st, num_threads);
}

void launch_laplace_polygon_eval_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    WeightedPolygon3DView<double> polys,
    double reg_radius,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    PotentialAndGradOutputView<double> out,
    int num_threads) {
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    laplace_polygon_eval(
        targets, polys, reg_radius, plane_limit, far_field_ratio, far_mode,
        out, tenuon::core::Backend::Cpu, st, num_threads);
}

void launch_laplace_polygon_single_matvec_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const double* sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* out,
    int num_threads) {
    laplace_polygon_single_matvec_cpu(
        targets, polys, sigma, n_cols, plane_limit, far_field_ratio, far_mode, out, num_threads);
}

template <typename OutReal>
void launch_laplace_polygon_pair_system_cpu(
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
    int num_threads) {
    laplace_polygon_pair_system_cpu<OutReal>(
        targets, polys_a, polys_b, pair_scale, sigma, n_cols,
        plane_limit, far_field_ratio, far_mode, out_double, out_rhs, num_threads);
}

// Explicit instantiations.
template void launch_biot_savart_segment_eval_cpu<float>(
    tenuon::core::ConstVec3AoS<float>, SegmentSourceView<float>, tenuon::core::Vec3AoS<float>,
    Regularization, AccumulateMode, int);
template void launch_biot_savart_segment_eval_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, SegmentSourceView<double>, tenuon::core::Vec3AoS<double>,
    Regularization, AccumulateMode, int);

template void launch_biot_savart_segment_matrix_cpu<float>(
    OrientedTargetView<float>, SegmentSourceView<float>, tenuon::core::MatrixView<float>,
    Regularization, int);
template void launch_biot_savart_segment_matrix_cpu<double>(
    OrientedTargetView<double>, SegmentSourceView<double>, tenuon::core::MatrixView<double>,
    Regularization, int);

template void launch_biot_savart_ray_eval_cpu<float>(
    tenuon::core::ConstVec3AoS<float>, RaySourceView<float>, tenuon::core::Vec3AoS<float>,
    Regularization, AccumulateMode, int);
template void launch_biot_savart_ray_eval_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, RaySourceView<double>, tenuon::core::Vec3AoS<double>,
    Regularization, AccumulateMode, int);

template void launch_biot_savart_ray_matrix_cpu<float>(
    OrientedTargetView<float>, RaySourceView<float>, tenuon::core::MatrixView<float>,
    Regularization, int);
template void launch_biot_savart_ray_matrix_cpu<double>(
    OrientedTargetView<double>, RaySourceView<double>, tenuon::core::MatrixView<double>,
    Regularization, int);

template void launch_axpby_cpu<float>(
    float, tenuon::core::Span<const float>, float, tenuon::core::Span<float>, int);
template void launch_axpby_cpu<double>(
    double, tenuon::core::Span<const double>, double, tenuon::core::Span<double>, int);

template void launch_axpbypcz_cpu<float>(
    float, tenuon::core::Span<const float>, float, tenuon::core::Span<const float>,
    float, tenuon::core::Span<const float>, float, tenuon::core::Span<float>, int);
template void launch_axpbypcz_cpu<double>(
    double, tenuon::core::Span<const double>, double, tenuon::core::Span<const double>,
    double, tenuon::core::Span<const double>, double, tenuon::core::Span<double>, int);

template void launch_fused_update_vec3_cpu<float>(
    tenuon::core::Vec3AoS<float>, float, tenuon::core::ConstVec3AoS<float>,
    float, tenuon::core::ConstVec3AoS<float>, tenuon::core::Vec3<float>, int);
template void launch_fused_update_vec3_cpu<double>(
    tenuon::core::Vec3AoS<double>, double, tenuon::core::ConstVec3AoS<double>,
    double, tenuon::core::ConstVec3AoS<double>, tenuon::core::Vec3<double>, int);

template void launch_laplace_polygon_matrices_cpu<float>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<float>, tenuon::core::MatrixView<float>, int);
template void launch_laplace_polygon_matrices_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<double>, tenuon::core::MatrixView<double>, int);

template void launch_laplace_polygon_pair_system_cpu<float>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, Polygon3DView<double>, double,
    const double*, tenuon::core::Index, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<float>, double*, int);
template void launch_laplace_polygon_pair_system_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, Polygon3DView<double>, double,
    const double*, tenuon::core::Index, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<double>, double*, int);

}  // namespace tenuon::ops
