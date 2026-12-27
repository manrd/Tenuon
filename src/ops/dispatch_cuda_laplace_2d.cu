// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/dispatch.hpp"

#include "gpu_preload.hpp"

namespace tenuon::ops {

#if TENUON_GPU_ENABLED

TENUON_DEFINE_GPU_PRELOAD(laplace_2d)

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
    const tenuon::core::Stream& stream,
    Real clean_eta_tol) {
    laplace_2d_segment_velocity_linear_cuda<Real>(
        targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, out_1, out_2, stream, clean_eta_tol);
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
    float, float*, float*, const tenuon::core::Stream&, float);
template void launch_laplace_2d_segment_velocity_linear_cuda<double>(
    const double*, tenuon::core::Index, const double*, const double*, tenuon::core::Index,
    double, double*, double*, const tenuon::core::Stream&, double);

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

#endif

}  // namespace tenuon::ops
