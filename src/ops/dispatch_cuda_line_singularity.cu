// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/dispatch.hpp"

#include "gpu_preload.hpp"

namespace tenuon::ops {

#if TENUON_GPU_ENABLED

TENUON_DEFINE_GPU_PRELOAD(line_singularity)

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
