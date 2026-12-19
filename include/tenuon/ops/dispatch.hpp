#pragma once

#include "tenuon/core/config.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/ops/biot_savart.cuh"
#include "tenuon/ops/laplace_polygon.cuh"

namespace tenuon::ops {

// ---------------------------------------------------------------------------
// Biot-Savart CPU and CUDA entry points (instantiated for float and double)
// ---------------------------------------------------------------------------
template <typename Real>
void launch_biot_savart_segment_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::Vec3AoS<Real> out,
    Regularization reg);

template <typename Real>
void launch_biot_savart_segment_matrix_cpu(
    OrientedTargetView<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::MatrixView<Real> out,
    Regularization reg);

template <typename Real>
void launch_biot_savart_ray_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    RaySourceView<Real> sources,
    tenuon::core::Vec3AoS<Real> out,
    Regularization reg);

template <typename Real>
void launch_biot_savart_ray_matrix_cpu(
    OrientedTargetView<Real> targets,
    RaySourceView<Real> sources,
    tenuon::core::MatrixView<Real> out,
    Regularization reg);

template <typename Real>
void launch_axpby_cpu(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<Real> y);

template <typename Real>
void launch_axpbypcz_cpu(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<const Real> y,
    Real gamma,
    tenuon::core::Span<const Real> z,
    Real delta,
    tenuon::core::Span<Real> w);

template <typename Real>
void launch_fused_update_vec3_cpu(
    tenuon::core::Vec3AoS<Real> x,
    Real c1,
    tenuon::core::ConstVec3AoS<Real> v1,
    Real c2,
    tenuon::core::ConstVec3AoS<Real> v2,
    tenuon::core::Vec3<Real> c0);

template <typename Real>
void launch_laplace_polygon_matrices_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    Polygon3DView<Real> polys,
    PlaneLimit plane_limit,
    Real far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<Real> out_double,
    tenuon::core::MatrixView<Real> out_single);

template <typename Real>
void launch_laplace_polygon_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    WeightedPolygon3DView<Real> polys,
    Real reg_radius,
    PlaneLimit plane_limit,
    Real far_field_ratio,
    FarFieldMode far_mode,
    PotentialAndGradOutputView<Real> out);

template <typename Real>
void launch_laplace_polygon_single_matvec_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    Polygon3DView<Real> polys,
    const Real* sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    Real far_field_ratio,
    FarFieldMode far_mode,
    Real* out);

#if TENUON_CUDA_ENABLED
template <typename Real>
void launch_biot_savart_segment_eval_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::Vec3AoS<Real> out,
    Regularization reg,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_biot_savart_segment_matrix_cuda(
    OrientedTargetView<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::MatrixView<Real> out,
    Regularization reg,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_biot_savart_ray_eval_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    RaySourceView<Real> sources,
    tenuon::core::Vec3AoS<Real> out,
    Regularization reg,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_biot_savart_ray_matrix_cuda(
    OrientedTargetView<Real> targets,
    RaySourceView<Real> sources,
    tenuon::core::MatrixView<Real> out,
    Regularization reg,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_axpby_cuda(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<Real> y,
    const tenuon::core::Stream& stream);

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
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_fused_update_vec3_cuda(
    tenuon::core::Vec3AoS<Real> x,
    Real c1,
    tenuon::core::ConstVec3AoS<Real> v1,
    Real c2,
    tenuon::core::ConstVec3AoS<Real> v2,
    tenuon::core::Vec3<Real> c0,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_laplace_polygon_matrices_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    Polygon3DView<Real> polys,
    PlaneLimit plane_limit,
    Real far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<Real> out_double,
    tenuon::core::MatrixView<Real> out_single,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_laplace_polygon_eval_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    WeightedPolygon3DView<Real> polys,
    Real reg_radius,
    PlaneLimit plane_limit,
    Real far_field_ratio,
    FarFieldMode far_mode,
    PotentialAndGradOutputView<Real> out,
    const tenuon::core::Stream& stream);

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
    const tenuon::core::Stream& stream);
#endif

}  // namespace tenuon::ops
