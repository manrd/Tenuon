// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/dispatch.hpp"

#include "gpu_preload.hpp"

namespace tenuon::ops {

#if TENUON_GPU_ENABLED

TENUON_DEFINE_GPU_PRELOAD(biot_savart_loop)

template <typename Real>
void launch_biot_savart_closed_loop_eval_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    ClosedLoopView<Real> loops,
    tenuon::core::Vec3AoS<Real> out,
    const tenuon::core::Stream& stream) {
    biot_savart_closed_loop_eval_cuda<Real>(targets, loops, out, stream);
}

template <typename Real>
void launch_biot_savart_closed_loop_normal_eval_cuda(
    OrientedTargetView<Real> targets,
    ClosedLoopView<Real> loops,
    Real* out,
    const tenuon::core::Stream& stream) {
    biot_savart_closed_loop_normal_eval_cuda<Real>(targets, loops, out, stream);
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

template void launch_biot_savart_closed_loop_eval_cuda<float>(
    tenuon::core::ConstVec3AoS<float>, ClosedLoopView<float>, tenuon::core::Vec3AoS<float>,
    const tenuon::core::Stream&);
template void launch_biot_savart_closed_loop_eval_cuda<double>(
    tenuon::core::ConstVec3AoS<double>, ClosedLoopView<double>, tenuon::core::Vec3AoS<double>,
    const tenuon::core::Stream&);

template void launch_biot_savart_closed_loop_normal_eval_cuda<float>(
    OrientedTargetView<float>, ClosedLoopView<float>, float*, const tenuon::core::Stream&);
template void launch_biot_savart_closed_loop_normal_eval_cuda<double>(
    OrientedTargetView<double>, ClosedLoopView<double>, double*, const tenuon::core::Stream&);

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

#endif

}  // namespace tenuon::ops
