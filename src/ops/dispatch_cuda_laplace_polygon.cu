// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/dispatch.hpp"

#include "gpu_preload.hpp"

namespace tenuon::ops {

#if TENUON_GPU_ENABLED

TENUON_DEFINE_GPU_PRELOAD(laplace_polygon)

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
        out_double, out_single, stream.backend(), stream);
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
        out, stream.backend(), stream);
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

void launch_laplace_polygon_double_matvec_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const double* double_density,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* out,
    const tenuon::core::Stream& stream) {
    laplace_polygon_double_matvec_cuda(
        targets, polys, double_density, n_cols, plane_limit, far_field_ratio, far_mode, out, stream);
}

void launch_laplace_polygon_pair_matvec_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys_a,
    Polygon3DView<double> polys_b,
    double pair_scale,
    const double* double_density,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* out,
    const tenuon::core::Stream& stream) {
    laplace_polygon_pair_matvec_cuda(
        targets, polys_a, polys_b, pair_scale, double_density, n_cols,
        plane_limit, far_field_ratio, far_mode, out, stream);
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

#endif

}  // namespace tenuon::ops
