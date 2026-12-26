// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

#include "tenuon/core/config.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/ops/biot_savart.cuh"
#include "tenuon/ops/biot_savart_batch.cuh"
#include "tenuon/ops/biot_savart_loop.cuh"
#include "tenuon/ops/biot_savart_vjp.cuh"
#include "tenuon/ops/block_elim.cuh"
#include "tenuon/ops/laplace_2d.cuh"
#include "tenuon/ops/laplace_polygon.cuh"
#include "tenuon/ops/laplace_singularity.cuh"
#include "tenuon/ops/matrix_layout.cuh"

namespace tenuon::ops {

/// Return true if the current CPU supports runtime-dispatched AVX2 kernels.
[[nodiscard]] bool cpu_avx2_enabled() noexcept;

/// Return true if the current CPU supports runtime-dispatched AVX-512F/DQ kernels.
[[nodiscard]] bool cpu_avx512_enabled() noexcept;

// ---------------------------------------------------------------------------
// Biot-Savart and vec_ops CPU entry points
// ---------------------------------------------------------------------------
template <typename Real>
void launch_biot_savart_segment_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::Vec3AoS<Real> out,
    Regularization reg,
    AccumulateMode acc_mode = AccumulateMode::Auto,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_segment_matrix_cpu(
    OrientedTargetView<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::MatrixView<Real> out,
    Regularization reg,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_ray_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    RaySourceView<Real> sources,
    tenuon::core::Vec3AoS<Real> out,
    Regularization reg,
    AccumulateMode acc_mode = AccumulateMode::Auto,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_ray_matrix_cpu(
    OrientedTargetView<Real> targets,
    RaySourceView<Real> sources,
    tenuon::core::MatrixView<Real> out,
    Regularization reg,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_2d_proj_cpu(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    Real* out,
    int num_threads = 0,
    AccumulateMode acc_mode = AccumulateMode::Float64);

void launch_biot_savart_2d_proj_mixed_f64_f32_cpu(
    OrientedTargetView<double> targets,
    Line2DSourceView<double> sources,
    tenuon::core::Vec3<double> axis,
    TargetCoreView<double> target_core,
    float* out,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_open_polyline_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::Vec3AoS<Real> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    AccumulateMode acc_mode = AccumulateMode::Auto,
    int num_threads = 0);

void launch_biot_savart_open_polyline_eval_mixed_f64_f32_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::Vec3AoS<float> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_open_polyline_matrix_cpu(
    OrientedTargetView<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::MatrixView<Real> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads = 0);

void launch_biot_savart_open_polyline_matrix_mixed_f64_f32_cpu(
    OrientedTargetView<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::MatrixView<float> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_open_polyline_tensor_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    Real* out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads = 0,
    tenuon::core::Index n_cols = -1);

void launch_biot_savart_open_polyline_tensor_mixed_f64_f32_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    float* out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads = 0,
    tenuon::core::Index n_cols = -1);

template <typename Real>
void launch_biot_savart_open_polyline_eval_batch_cpu(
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
    AccumulateMode acc_mode = AccumulateMode::Auto,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_open_polyline_matrix_batch_cpu(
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
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_open_polyline_tensor_batch_cpu(
    tenuon::core::Index n_batch,
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    const Real* ray_dir,
    bool ray_dir_per_source,
    Real* out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_2d_proj_batch_cpu(
    tenuon::core::Index n_batch,
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    const Real* strength_batch,
    const Real* axis_batch,
    Real* out,
    int num_threads = 0);

template <typename Real>
void launch_axpby_cpu(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<Real> y,
    int num_threads = 0);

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
    int num_threads = 0);

template <typename Real>
void launch_fused_update_vec3_cpu(
    tenuon::core::Vec3AoS<Real> x,
    Real c1,
    tenuon::core::ConstVec3AoS<Real> v1,
    Real c2,
    tenuon::core::ConstVec3AoS<Real> v2,
    tenuon::core::Vec3<Real> c0,
    int num_threads = 0);

// ---------------------------------------------------------------------------
// Planar Laplace CPU entry points (FP64 compute; float or double matrix out)
// ---------------------------------------------------------------------------
template <typename OutReal>
void launch_laplace_polygon_matrices_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    tenuon::core::MatrixView<OutReal> out_single,
    int num_threads = 0);

void launch_laplace_polygon_eval_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    WeightedPolygon3DView<double> polys,
    double reg_radius,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    PotentialAndGradOutputView<double> out,
    int num_threads = 0);

void launch_laplace_polygon_single_matvec_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const double* sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* out,
    int num_threads = 0);

void launch_laplace_polygon_double_matvec_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const double* double_density,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* out,
    int num_threads = 0);

void launch_laplace_polygon_pair_matvec_cpu(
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
    int num_threads = 0);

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
    int num_threads = 0);

template <typename OutReal>
void launch_laplace_polygon_double_sets_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    const Polygon3DView<double>* sets,
    const double* weights,
    tenuon::core::Index n_sets,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    int num_threads = 0);

template <typename OutReal>
void launch_laplace_polygon_velocity_single_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* out,
    int num_threads = 0);

template <typename OutReal>
void launch_laplace_polygon_velocity_double_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    double reg_radius,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* out,
    int num_threads = 0);

template <typename Real>
void launch_matrix_copy_layout_cpu(
    tenuon::core::MatrixView<const Real> src,
    tenuon::core::MatrixView<Real> dst,
    int num_threads = 0);

template <typename Real>
void launch_matrix_add_layout_cpu(
    tenuon::core::MatrixView<const Real> a,
    tenuon::core::MatrixView<const Real> b,
    tenuon::core::MatrixView<Real> dst,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_closed_loop_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    ClosedLoopView<Real> loops,
    tenuon::core::Vec3AoS<Real> out,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_closed_loop_normal_eval_cpu(
    OrientedTargetView<Real> targets,
    ClosedLoopView<Real> loops,
    Real* out,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_closed_loop_matrix_cpu(
    OrientedTargetView<Real> targets,
    ClosedLoopView<Real> loops,
    tenuon::core::MatrixView<Real> out,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_closed_loop_tensor_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    ClosedLoopView<Real> loops,
    Real* out,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_polyline_diff_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    PolylineDiffView<Real> src,
    TargetCoreView<Real> target_core,
    tenuon::core::Vec3AoS<Real> out,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_polyline_diff_tensor_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    PolylineDiffView<Real> src,
    TargetCoreView<Real> target_core,
    Real* out,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_open_polyline_masked_forward_cpu(
    MaskedTargetView<Real> targets,
    MaskedPolylineView<Real> sources,
    tenuon::core::Index n_cols,
    bool matrix_mode,
    Real* out_matrix,
    Real* out_eval,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_open_polyline_vjp_cpu(
    MaskedTargetView<Real> targets,
    MaskedPolylineView<Real> sources,
    const Real* adj_matrix,
    tenuon::core::Index n_cols,
    bool has_adj_matrix,
    PolylineVjpOut<Real> out,
    int num_threads = 0);

template <typename Real>
void launch_biot_savart_2d_proj_vjp_cpu(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    const Real* adj_out,
    Proj2DVjpOut<Real> out,
    int num_threads = 0);

// ---------------------------------------------------------------------------
// 2D segment Laplace and 3-DOF block-DAG Schur elimination CPU entry points
// ---------------------------------------------------------------------------
template <typename Real>
void launch_laplace_2d_segment_stream_linear_cpu(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    Real mirror_y_sign,
    Real clean_eta_tol,
    Real* out_1,
    Real* out_2,
    int num_threads = 0);

template <typename Real>
void launch_laplace_2d_segment_stream_const_cpu(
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
    int num_threads = 0);

template <typename Real>
void launch_laplace_2d_segment_velocity_linear_cpu(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    Real mirror_y_sign,
    Real* out_1,
    Real* out_2,
    int num_threads = 0,
    Real clean_eta_tol = Real(1.0e-12));

template <typename Real>
void launch_laplace_2d_segment_velocity_const_cpu(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* seg_start,
    const Real* seg_end,
    tenuon::core::Index n_s,
    Real mirror_y_sign,
    Real clean_eta_tol,
    Real* out,
    int num_threads = 0);

template <typename Real>
void launch_laplace_2d_segment_velocity_eval_cpu(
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
    int num_threads = 0);

template <typename Real>
void launch_block3_schur_reduce_cpu(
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
    int num_threads = 0);

template <typename Real>
void launch_block3_schur_rhs_reduce_cpu(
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
    int num_threads = 0);

template <typename Real>
void launch_block3_schur_recover_cpu(
    const Real* a,
    const Real* b,
    const Real* x1,
    const bool* bad,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    Real* out,
    int num_threads = 0);

template <typename Real>
void launch_sparse_dense_chain_update_cpu(
    Real* jac,
    const Real* ju,
    const Real* dd_dx,
    const Real* dd_du,
    const Real* mat_m,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    int num_threads = 0);

template <typename Real>
void launch_linear_residual_check_cpu(
    const Real* jac,
    const Real* rhs,
    const Real* step,
    tenuon::core::Index batch,
    tenuon::core::Index n3,
    bool* ok,
    int num_threads = 0);

template <typename Real>
void launch_laplace_line_singularity_eval_cpu(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* sources,
    const Real* monopole,
    const Real* dipole,
    tenuon::core::Index n_s,
    Real* out,
    int num_threads = 0);

#if TENUON_ROCM_ENABLED
/// Load the GPU code objects of all operator kernels on stream and wait for them.
/// The HIP runtime loads a code object at the first launch of one of its kernels. One call
/// (for example at module import) moves that cost out of the first operator calls.
void gpu_preload(const tenuon::core::Stream& stream);
#endif

#if TENUON_GPU_ENABLED
// ---------------------------------------------------------------------------
// Biot-Savart and vec_ops CUDA entry points
// ---------------------------------------------------------------------------
template <typename Real>
void launch_biot_savart_segment_eval_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::Vec3AoS<Real> out,
    Regularization reg,
    const tenuon::core::Stream& stream,
    AccumulateMode acc_mode = AccumulateMode::Auto);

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
    const tenuon::core::Stream& stream,
    AccumulateMode acc_mode = AccumulateMode::Auto);

template <typename Real>
void launch_biot_savart_ray_matrix_cuda(
    OrientedTargetView<Real> targets,
    RaySourceView<Real> sources,
    tenuon::core::MatrixView<Real> out,
    Regularization reg,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_biot_savart_2d_proj_cuda(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    Real* out,
    const tenuon::core::Stream& stream,
    AccumulateMode acc_mode = AccumulateMode::Float64);

void launch_biot_savart_2d_proj_mixed_f64_f32_cuda(
    OrientedTargetView<double> targets,
    Line2DSourceView<double> sources,
    tenuon::core::Vec3<double> axis,
    TargetCoreView<double> target_core,
    float* out,
    const tenuon::core::Stream& stream);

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
    AccumulateMode acc_mode = AccumulateMode::Auto);

void launch_biot_savart_open_polyline_eval_mixed_f64_f32_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::Vec3AoS<float> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_biot_savart_open_polyline_matrix_cuda(
    OrientedTargetView<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::MatrixView<Real> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream);

void launch_biot_savart_open_polyline_matrix_mixed_f64_f32_cuda(
    OrientedTargetView<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::MatrixView<float> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream);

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
    tenuon::core::Index n_cols = -1);

void launch_biot_savart_open_polyline_tensor_mixed_f64_f32_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    float* out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream,
    tenuon::core::Index n_cols = -1);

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
    AccumulateMode acc_mode = AccumulateMode::Auto);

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
    const tenuon::core::Stream& stream);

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
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_biot_savart_2d_proj_batch_cuda(
    tenuon::core::Index n_batch,
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    const Real* strength_batch,
    const Real* axis_batch,
    Real* out,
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

// ---------------------------------------------------------------------------
// Planar Laplace CUDA entry points (FP64 compute; float or double matrix out)
// ---------------------------------------------------------------------------
void launch_precompute_polygons_3d_cuda(
    const double* corners,
    tenuon::core::Index n_polys,
    Polygon3DElement<double>* out,
    const tenuon::core::Stream& stream);

template <typename OutReal>
void launch_laplace_polygon_matrices_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    tenuon::core::MatrixView<OutReal> out_single,
    const tenuon::core::Stream& stream);

void launch_laplace_polygon_eval_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    WeightedPolygon3DView<double> polys,
    double reg_radius,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    PotentialAndGradOutputView<double> out,
    const tenuon::core::Stream& stream);

void launch_laplace_polygon_single_matvec_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const double* sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* out,
    const tenuon::core::Stream& stream);

void launch_laplace_polygon_double_matvec_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const double* double_density,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* out,
    const tenuon::core::Stream& stream);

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
    const tenuon::core::Stream& stream);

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
    const tenuon::core::Stream& stream);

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
    const tenuon::core::Stream& stream);

template <typename OutReal>
void launch_laplace_polygon_velocity_single_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* out,
    const tenuon::core::Stream& stream);

template <typename OutReal>
void launch_laplace_polygon_velocity_double_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    double reg_radius,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* out,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_matrix_copy_layout_cuda(
    tenuon::core::MatrixView<const Real> src,
    tenuon::core::MatrixView<Real> dst,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_matrix_add_layout_cuda(
    tenuon::core::MatrixView<const Real> a,
    tenuon::core::MatrixView<const Real> b,
    tenuon::core::MatrixView<Real> dst,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_biot_savart_closed_loop_eval_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    ClosedLoopView<Real> loops,
    tenuon::core::Vec3AoS<Real> out,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_biot_savart_closed_loop_normal_eval_cuda(
    OrientedTargetView<Real> targets,
    ClosedLoopView<Real> loops,
    Real* out,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_biot_savart_closed_loop_matrix_cuda(
    OrientedTargetView<Real> targets,
    ClosedLoopView<Real> loops,
    tenuon::core::MatrixView<Real> out,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_biot_savart_closed_loop_tensor_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    ClosedLoopView<Real> loops,
    Real* out,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_biot_savart_polyline_diff_eval_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    PolylineDiffView<Real> src,
    TargetCoreView<Real> target_core,
    tenuon::core::Vec3AoS<Real> out,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_biot_savart_polyline_diff_tensor_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    PolylineDiffView<Real> src,
    TargetCoreView<Real> target_core,
    Real* out,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_biot_savart_open_polyline_masked_forward_cuda(
    MaskedTargetView<Real> targets,
    MaskedPolylineView<Real> sources,
    tenuon::core::Index n_cols,
    bool matrix_mode,
    Real* out_matrix,
    Real* out_eval,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_biot_savart_open_polyline_vjp_cuda(
    MaskedTargetView<Real> targets,
    MaskedPolylineView<Real> sources,
    const Real* adj_matrix,
    tenuon::core::Index n_cols,
    bool has_adj_matrix,
    PolylineVjpOut<Real> out,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_biot_savart_2d_proj_vjp_cuda(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    const Real* adj_out,
    Proj2DVjpOut<Real> out,
    const tenuon::core::Stream& stream);

// ---------------------------------------------------------------------------
// 2D segment Laplace and 3-DOF block-DAG Schur elimination CUDA entry points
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
    const tenuon::core::Stream& stream);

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
    const tenuon::core::Stream& stream);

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
    const tenuon::core::Stream& stream,
    Real clean_eta_tol = Real(1.0e-12));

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
    const tenuon::core::Stream& stream);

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
    const tenuon::core::Stream& stream);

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
    const tenuon::core::Stream& stream);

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
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_block3_schur_recover_cuda(
    const Real* a,
    const Real* b,
    const Real* x1,
    const bool* bad,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    Real* out,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_sparse_dense_chain_update_cuda(
    Real* jac,
    const Real* ju,
    const Real* dd_dx,
    const Real* dd_du,
    const Real* mat_m,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_linear_residual_check_cuda(
    const Real* jac,
    const Real* rhs,
    const Real* step,
    tenuon::core::Index batch,
    tenuon::core::Index n3,
    bool* ok,
    const tenuon::core::Stream& stream);

template <typename Real>
void launch_laplace_line_singularity_eval_cuda(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* sources,
    const Real* monopole,
    const Real* dipole,
    tenuon::core::Index n_s,
    Real* out,
    const tenuon::core::Stream& stream);
#endif

}  // namespace tenuon::ops
