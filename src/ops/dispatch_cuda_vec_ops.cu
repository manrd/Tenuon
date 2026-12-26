// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/interact/vec_ops.cuh"
#include "tenuon/ops/dispatch.hpp"

#include "gpu_preload.hpp"

namespace tenuon::ops {

#if TENUON_GPU_ENABLED

TENUON_DEFINE_GPU_PRELOAD(vec_ops)

template <typename Real>
void launch_axpby_cuda(
    Real alpha,
    tenuon::core::Span<const Real> x,
    Real beta,
    tenuon::core::Span<Real> y,
    const tenuon::core::Stream& stream) {
    tenuon::interact::axpby<Real>(alpha, x, beta, y, stream.backend(), stream);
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
        alpha, x, beta, y, gamma, z, delta, w, stream.backend(), stream);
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
        x, c1, v1, c2, v2, c0, stream.backend(), stream);
}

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

#endif

}  // namespace tenuon::ops
