// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/dispatch.hpp"

#include "tenuon/interact/vec_ops.cuh"
#include "tenuon/ops/biot_savart_avx2.hpp"
#include "tenuon/ops/biot_savart_avx512.hpp"
#include "tenuon/ops/biot_savart_loop_avx2.hpp"
#include "tenuon/ops/biot_savart_vjp_avx2.hpp"
#include "tenuon/ops/block_elim_avx2.hpp"
#include "tenuon/ops/laplace_2d_avx2.hpp"
#include "tenuon/ops/laplace_2d_avx512.hpp"
#include "tenuon/ops/laplace_polygon_avx2.hpp"
#include "tenuon/ops/laplace_polygon_avx512.hpp"
#include "tenuon/ops/laplace_singularity_avx2.hpp"
#include "tenuon/ops/laplace_singularity_avx512.hpp"
#include "tenuon/ops/matrix_layout_avx2.hpp"

#ifndef TENUON_HAVE_AVX2_DISPATCH
#define TENUON_HAVE_AVX2_DISPATCH 0
#endif

#ifndef TENUON_HAVE_AVX512_DISPATCH
#define TENUON_HAVE_AVX512_DISPATCH 0
#endif

#if TENUON_HAVE_AVX2_DISPATCH || TENUON_HAVE_AVX512_DISPATCH
#include <cstdlib>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

namespace tenuon::ops {

namespace {

#if TENUON_HAVE_AVX2_DISPATCH
bool env_disables_avx2() noexcept {
#if defined(_MSC_VER)
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, "TENUON_DISABLE_AVX2") == 0 && buf != nullptr) {
        const bool disabled = (buf[0] == '1' && buf[1] == '\0');
        std::free(buf);
        return disabled;
    }
    return false;
#else
    const char* val = std::getenv("TENUON_DISABLE_AVX2");
    return val != nullptr && val[0] == '1' && val[1] == '\0';
#endif
}

bool probe_cpu_avx2() noexcept {
    if (env_disables_avx2()) {
        return false;
    }
#if defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuidex(info, 0, 0);
    if (info[0] < 7) {
        return false;
    }
    __cpuidex(info, 1, 0);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    const bool fma = (info[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !fma) {
        return false;
    }
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) {
        return false;
    }
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    return (__builtin_cpu_supports("avx2") != 0) && (__builtin_cpu_supports("fma") != 0);
#else
    return false;
#endif
}
#endif

#if TENUON_HAVE_AVX512_DISPATCH
bool env_disables_avx512() noexcept {
#if defined(_MSC_VER)
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, "TENUON_DISABLE_AVX512") == 0 && buf != nullptr) {
        const bool disabled = (buf[0] == '1' && buf[1] == '\0');
        std::free(buf);
        return disabled;
    }
    return false;
#else
    const char* val = std::getenv("TENUON_DISABLE_AVX512");
    return val != nullptr && val[0] == '1' && val[1] == '\0';
#endif
}

bool probe_cpu_avx512() noexcept {
#if TENUON_HAVE_AVX2_DISPATCH
    if (env_disables_avx2() || env_disables_avx512()) {
        return false;
    }
#else
    if (env_disables_avx512()) {
        return false;
    }
#endif
#if defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuidex(info, 0, 0);
    if (info[0] < 7) {
        return false;
    }
    __cpuidex(info, 1, 0);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    const bool fma = (info[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !fma) {
        return false;
    }
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) {
        return false;
    }
    __cpuidex(info, 7, 0);
    const bool avx512f = (info[1] & (1 << 16)) != 0;
    const bool avx512dq = (info[1] & (1 << 17)) != 0;
    return avx512f && avx512dq;
#elif defined(__GNUC__) || defined(__clang__)
    return (__builtin_cpu_supports("avx512f") != 0) &&
           (__builtin_cpu_supports("avx512dq") != 0) &&
           (__builtin_cpu_supports("fma") != 0);
#else
    return false;
#endif
}
#endif

}  // namespace

bool cpu_avx2_enabled() noexcept {
#if TENUON_HAVE_AVX2_DISPATCH
    static const bool supported = probe_cpu_avx2();
    return supported;
#else
    return false;
#endif
}

bool cpu_avx512_enabled() noexcept {
#if TENUON_HAVE_AVX512_DISPATCH
    static const bool supported = probe_cpu_avx512();
    return supported;
#else
    return false;
#endif
}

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
void launch_biot_savart_2d_proj_cpu(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    Real* out,
    int num_threads,
    AccumulateMode acc_mode) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX512_DISPATCH && cpu_avx512_enabled()) {
            detail::biot_savart_2d_proj_cpu_avx512(targets, sources, axis, target_core, out, num_threads);
            return;
        }
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::biot_savart_2d_proj_cpu_avx2(targets, sources, axis, target_core, out, num_threads);
            return;
        }
    }
    biot_savart_2d_proj_cpu<Real>(targets, sources, axis, target_core, out, num_threads, acc_mode);
}

void launch_biot_savart_2d_proj_mixed_f64_f32_cpu(
    OrientedTargetView<double> targets,
    Line2DSourceView<double> sources,
    tenuon::core::Vec3<double> axis,
    TargetCoreView<double> target_core,
    float* out,
    int num_threads) {
    biot_savart_2d_proj_mixed_f64_f32_cpu(targets, sources, axis, target_core, out, num_threads);
}

void launch_biot_savart_open_polyline_eval_mixed_f64_f32_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::Vec3AoS<float> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads) {
    biot_savart_open_polyline_eval_mixed_f64_f32_cpu(
        targets, sources, target_core, out, include_segments, include_rays, reg, num_threads);
}

void launch_biot_savart_open_polyline_matrix_mixed_f64_f32_cpu(
    OrientedTargetView<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::MatrixView<float> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads) {
    biot_savart_open_polyline_matrix_mixed_f64_f32_cpu(
        targets, sources, target_core, out, include_segments, include_rays, reg, num_threads);
}

void launch_biot_savart_open_polyline_tensor_mixed_f64_f32_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    float* out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads,
    tenuon::core::Index n_cols) {
    biot_savart_open_polyline_tensor_mixed_f64_f32_cpu(
        targets, sources, target_core, out, include_segments, include_rays, reg, num_threads, n_cols);
}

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
    AccumulateMode acc_mode,
    int num_threads) {
    biot_savart_open_polyline_eval_batch_cpu<Real>(
        n_batch, targets, sources, ray_dir, ray_dir_per_source, strength, out,
        include_segments, include_rays, reg, acc_mode, num_threads);
}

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
    int num_threads) {
    biot_savart_open_polyline_matrix_batch_cpu<Real>(
        n_batch, targets, sources, ray_dir, ray_dir_per_source, n_cols, out,
        include_segments, include_rays, reg, num_threads);
}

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
    int num_threads) {
    biot_savart_open_polyline_tensor_batch_cpu<Real>(
        n_batch, targets, sources, ray_dir, ray_dir_per_source, out,
        include_segments, include_rays, reg, num_threads);
}

template <typename Real>
void launch_biot_savart_2d_proj_batch_cpu(
    tenuon::core::Index n_batch,
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    const Real* strength_batch,
    const Real* axis_batch,
    Real* out,
    int num_threads) {
    biot_savart_2d_proj_batch_cpu<Real>(
        n_batch, targets, sources, strength_batch, axis_batch, out, num_threads);
}

template <typename Real>
void launch_biot_savart_open_polyline_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::Vec3AoS<Real> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    AccumulateMode acc_mode,
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (reg == Regularization::FiniteScully && TENUON_HAVE_AVX512_DISPATCH && cpu_avx512_enabled()) {
            detail::biot_savart_open_polyline_eval_cpu_avx512(
                targets, sources, target_core, out, include_segments, include_rays, num_threads);
            return;
        }
        if (reg == Regularization::FiniteScully && TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::biot_savart_open_polyline_eval_cpu_avx2(
                targets, sources, target_core, out, include_segments, include_rays, num_threads);
            return;
        }
    }
    biot_savart_open_polyline_eval_cpu<Real>(
        targets, sources, target_core, out, include_segments, include_rays, reg, acc_mode, num_threads);
}

template <typename Real>
void launch_biot_savart_open_polyline_matrix_cpu(
    OrientedTargetView<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::MatrixView<Real> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (reg == Regularization::FiniteScully && TENUON_HAVE_AVX512_DISPATCH && cpu_avx512_enabled()) {
            detail::biot_savart_open_polyline_matrix_cpu_avx512(
                targets, sources, target_core, out, include_segments, include_rays, num_threads);
            return;
        }
        if (reg == Regularization::FiniteScully && TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::biot_savart_open_polyline_matrix_cpu_avx2(
                targets, sources, target_core, out, include_segments, include_rays, num_threads);
            return;
        }
    }
    biot_savart_open_polyline_matrix_cpu<Real>(
        targets, sources, target_core, out, include_segments, include_rays, reg, num_threads);
}

template <typename Real>
void launch_biot_savart_open_polyline_tensor_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    Real* out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads,
    tenuon::core::Index n_cols) {
    if constexpr (std::is_same_v<Real, double>) {
        if (!sources.has_col_index() && reg == Regularization::FiniteScully &&
            TENUON_HAVE_AVX512_DISPATCH && cpu_avx512_enabled()) {
            detail::biot_savart_open_polyline_tensor_cpu_avx512(
                targets, sources, target_core, out, include_segments, include_rays, num_threads);
            return;
        }
        if (!sources.has_col_index() && reg == Regularization::FiniteScully &&
            TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::biot_savart_open_polyline_tensor_cpu_avx2(
                targets, sources, target_core, out, include_segments, include_rays, num_threads);
            return;
        }
    }
    biot_savart_open_polyline_tensor_cpu<Real>(
        targets, sources, target_core, out, include_segments, include_rays, reg, num_threads, n_cols);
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
    if (TENUON_HAVE_AVX512_DISPATCH && cpu_avx512_enabled()) {
        detail::laplace_polygon_matrices_cpu_avx512<OutReal>(
            targets, polys, plane_limit, far_field_ratio, far_mode,
            out_double, out_single, num_threads);
        return;
    }
    if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
        detail::laplace_polygon_matrices_cpu_avx2<OutReal>(
            targets, polys, plane_limit, far_field_ratio, far_mode,
            out_double, out_single, num_threads);
        return;
    }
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
    if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
        detail::laplace_polygon_single_matvec_cpu_avx2(
            targets, polys, sigma, n_cols, plane_limit, far_field_ratio, far_mode, out, num_threads);
        return;
    }
    laplace_polygon_single_matvec_cpu(
        targets, polys, sigma, n_cols, plane_limit, far_field_ratio, far_mode, out, num_threads);
}

void launch_laplace_polygon_double_matvec_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const double* double_density,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* out,
    int num_threads) {
    if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
        detail::laplace_polygon_double_matvec_cpu_avx2(
            targets, polys, double_density, n_cols, plane_limit, far_field_ratio, far_mode,
            out, num_threads);
        return;
    }
    laplace_polygon_double_matvec_cpu(
        targets, polys, double_density, n_cols, plane_limit, far_field_ratio, far_mode,
        out, num_threads);
}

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
    int num_threads) {
    if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
        detail::laplace_polygon_pair_matvec_cpu_avx2(
            targets, polys_a, polys_b, pair_scale, double_density, n_cols,
            plane_limit, far_field_ratio, far_mode, out, num_threads);
        return;
    }
    laplace_polygon_pair_matvec_cpu(
        targets, polys_a, polys_b, pair_scale, double_density, n_cols,
        plane_limit, far_field_ratio, far_mode, out, num_threads);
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
    if (TENUON_HAVE_AVX512_DISPATCH && cpu_avx512_enabled()) {
        detail::laplace_polygon_pair_system_cpu_avx512<OutReal>(
            targets, polys_a, polys_b, pair_scale, sigma, n_cols,
            plane_limit, far_field_ratio, far_mode, out_double, out_rhs, num_threads);
        return;
    }
    if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
        detail::laplace_polygon_pair_system_cpu_avx2<OutReal>(
            targets, polys_a, polys_b, pair_scale, sigma, n_cols,
            plane_limit, far_field_ratio, far_mode, out_double, out_rhs, num_threads);
        return;
    }
    laplace_polygon_pair_system_cpu<OutReal>(
        targets, polys_a, polys_b, pair_scale, sigma, n_cols,
        plane_limit, far_field_ratio, far_mode, out_double, out_rhs, num_threads);
}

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
    int num_threads) {
    if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
        detail::laplace_polygon_double_sets_cpu_avx2<OutReal>(
            targets, sets, weights, n_sets, plane_limit, far_field_ratio, far_mode,
            out_double, num_threads);
        return;
    }
    laplace_polygon_double_sets_cpu<OutReal>(
        targets, sets, weights, n_sets, plane_limit, far_field_ratio, far_mode,
        out_double, num_threads);
}

template <typename OutReal>
void launch_laplace_polygon_velocity_single_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* out,
    int num_threads) {
    if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
        detail::laplace_polygon_velocity_single_cpu_avx2<OutReal>(
            targets, polys, plane_limit, far_field_ratio, far_mode, out, num_threads);
        return;
    }
    laplace_polygon_velocity_single_cpu<OutReal>(
        targets, polys, plane_limit, far_field_ratio, far_mode, out, num_threads);
}

template <typename OutReal>
void launch_laplace_polygon_velocity_double_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    double reg_radius,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* out,
    int num_threads) {
    if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
        detail::laplace_polygon_velocity_double_cpu_avx2<OutReal>(
            targets, polys, reg_radius, far_field_ratio, far_mode, out, num_threads);
        return;
    }
    laplace_polygon_velocity_double_cpu<OutReal>(
        targets, polys, reg_radius, far_field_ratio, far_mode, out, num_threads);
}

template <typename Real>
void launch_matrix_copy_layout_cpu(
    tenuon::core::MatrixView<const Real> src,
    tenuon::core::MatrixView<Real> dst,
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::matrix_copy_layout_cpu_avx2(src, dst, num_threads);
            return;
        }
    }
    matrix_copy_layout_cpu<Real>(src, dst, num_threads);
}

template <typename Real>
void launch_matrix_add_layout_cpu(
    tenuon::core::MatrixView<const Real> a,
    tenuon::core::MatrixView<const Real> b,
    tenuon::core::MatrixView<Real> dst,
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::matrix_add_layout_cpu_avx2(a, b, dst, num_threads);
            return;
        }
    }
    matrix_add_layout_cpu<Real>(a, b, dst, num_threads);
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

template void launch_biot_savart_2d_proj_cpu<float>(
    OrientedTargetView<float>, Line2DSourceView<float>, tenuon::core::Vec3<float>,
    TargetCoreView<float>, float*, int, AccumulateMode);
template void launch_biot_savart_2d_proj_cpu<double>(
    OrientedTargetView<double>, Line2DSourceView<double>, tenuon::core::Vec3<double>,
    TargetCoreView<double>, double*, int, AccumulateMode);

template void launch_biot_savart_open_polyline_eval_cpu<float>(
    tenuon::core::ConstVec3AoS<float>, OpenPolylineView<float>, TargetCoreView<float>,
    tenuon::core::Vec3AoS<float>, bool, bool, Regularization, AccumulateMode, int);
template void launch_biot_savart_open_polyline_eval_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, OpenPolylineView<double>, TargetCoreView<double>,
    tenuon::core::Vec3AoS<double>, bool, bool, Regularization, AccumulateMode, int);

template void launch_biot_savart_open_polyline_matrix_cpu<float>(
    OrientedTargetView<float>, OpenPolylineView<float>, TargetCoreView<float>,
    tenuon::core::MatrixView<float>, bool, bool, Regularization, int);
template void launch_biot_savart_open_polyline_matrix_cpu<double>(
    OrientedTargetView<double>, OpenPolylineView<double>, TargetCoreView<double>,
    tenuon::core::MatrixView<double>, bool, bool, Regularization, int);

template void launch_biot_savart_open_polyline_tensor_cpu<float>(
    tenuon::core::ConstVec3AoS<float>, OpenPolylineView<float>, TargetCoreView<float>,
    float*, bool, bool, Regularization, int, tenuon::core::Index);
template void launch_biot_savart_open_polyline_tensor_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, OpenPolylineView<double>, TargetCoreView<double>,
    double*, bool, bool, Regularization, int, tenuon::core::Index);

template void launch_biot_savart_open_polyline_eval_batch_cpu<float>(
    tenuon::core::Index, tenuon::core::ConstVec3AoS<float>, OpenPolylineView<float>,
    const float*, bool, const float*, float*, bool, bool, Regularization, AccumulateMode, int);
template void launch_biot_savart_open_polyline_eval_batch_cpu<double>(
    tenuon::core::Index, tenuon::core::ConstVec3AoS<double>, OpenPolylineView<double>,
    const double*, bool, const double*, double*, bool, bool, Regularization, AccumulateMode, int);

template void launch_biot_savart_open_polyline_matrix_batch_cpu<float>(
    tenuon::core::Index, OrientedTargetView<float>, OpenPolylineView<float>,
    const float*, bool, tenuon::core::Index, float*, bool, bool, Regularization, int);
template void launch_biot_savart_open_polyline_matrix_batch_cpu<double>(
    tenuon::core::Index, OrientedTargetView<double>, OpenPolylineView<double>,
    const double*, bool, tenuon::core::Index, double*, bool, bool, Regularization, int);

template void launch_biot_savart_open_polyline_tensor_batch_cpu<float>(
    tenuon::core::Index, tenuon::core::ConstVec3AoS<float>, OpenPolylineView<float>,
    const float*, bool, float*, bool, bool, Regularization, int);
template void launch_biot_savart_open_polyline_tensor_batch_cpu<double>(
    tenuon::core::Index, tenuon::core::ConstVec3AoS<double>, OpenPolylineView<double>,
    const double*, bool, double*, bool, bool, Regularization, int);

template void launch_biot_savart_2d_proj_batch_cpu<float>(
    tenuon::core::Index, OrientedTargetView<float>, Line2DSourceView<float>,
    const float*, const float*, float*, int);
template void launch_biot_savart_2d_proj_batch_cpu<double>(
    tenuon::core::Index, OrientedTargetView<double>, Line2DSourceView<double>,
    const double*, const double*, double*, int);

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

template void launch_laplace_polygon_double_sets_cpu<float>(
    tenuon::core::ConstVec3AoS<double>, const Polygon3DView<double>*, const double*,
    tenuon::core::Index, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<float>, int);
template void launch_laplace_polygon_double_sets_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, const Polygon3DView<double>*, const double*,
    tenuon::core::Index, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<double>, int);

template void launch_laplace_polygon_velocity_single_cpu<float>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, PlaneLimit, double, FarFieldMode,
    float*, int);
template void launch_laplace_polygon_velocity_single_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, PlaneLimit, double, FarFieldMode,
    double*, int);

template void launch_laplace_polygon_velocity_double_cpu<float>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, double, double, FarFieldMode,
    float*, int);
template void launch_laplace_polygon_velocity_double_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, double, double, FarFieldMode,
    double*, int);

template void launch_matrix_copy_layout_cpu<float>(
    tenuon::core::MatrixView<const float>, tenuon::core::MatrixView<float>, int);
template void launch_matrix_copy_layout_cpu<double>(
    tenuon::core::MatrixView<const double>, tenuon::core::MatrixView<double>, int);

template void launch_matrix_add_layout_cpu<float>(
    tenuon::core::MatrixView<const float>, tenuon::core::MatrixView<const float>,
    tenuon::core::MatrixView<float>, int);
template void launch_matrix_add_layout_cpu<double>(
    tenuon::core::MatrixView<const double>, tenuon::core::MatrixView<const double>,
    tenuon::core::MatrixView<double>, int);

template <typename Real>
void launch_biot_savart_closed_loop_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    ClosedLoopView<Real> loops,
    tenuon::core::Vec3AoS<Real> out,
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::biot_savart_closed_loop_eval_cpu_avx2(targets, loops, out, num_threads);
            return;
        }
    }
    biot_savart_closed_loop_eval_cpu<Real>(targets, loops, out, num_threads);
}

template <typename Real>
void launch_biot_savart_closed_loop_normal_eval_cpu(
    OrientedTargetView<Real> targets,
    ClosedLoopView<Real> loops,
    Real* out,
    int num_threads) {
    biot_savart_closed_loop_normal_eval_cpu<Real>(targets, loops, out, num_threads);
}

template <typename Real>
void launch_biot_savart_closed_loop_matrix_cpu(
    OrientedTargetView<Real> targets,
    ClosedLoopView<Real> loops,
    tenuon::core::MatrixView<Real> out,
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::biot_savart_closed_loop_matrix_cpu_avx2(targets, loops, out, num_threads);
            return;
        }
    }
    biot_savart_closed_loop_matrix_cpu<Real>(targets, loops, out, num_threads);
}

template <typename Real>
void launch_biot_savart_closed_loop_tensor_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    ClosedLoopView<Real> loops,
    Real* out,
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::biot_savart_closed_loop_tensor_cpu_avx2(targets, loops, out, num_threads);
            return;
        }
    }
    biot_savart_closed_loop_tensor_cpu<Real>(targets, loops, out, num_threads);
}

template <typename Real>
void launch_biot_savart_polyline_diff_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    PolylineDiffView<Real> src,
    TargetCoreView<Real> target_core,
    tenuon::core::Vec3AoS<Real> out,
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::biot_savart_polyline_diff_eval_cpu_avx2(targets, src, target_core, out, num_threads);
            return;
        }
    }
    biot_savart_polyline_diff_eval_cpu<Real>(targets, src, target_core, out, num_threads);
}

template <typename Real>
void launch_biot_savart_polyline_diff_tensor_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    PolylineDiffView<Real> src,
    TargetCoreView<Real> target_core,
    Real* out,
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::biot_savart_polyline_diff_tensor_cpu_avx2(targets, src, target_core, out, num_threads);
            return;
        }
    }
    biot_savart_polyline_diff_tensor_cpu<Real>(targets, src, target_core, out, num_threads);
}

template void launch_biot_savart_closed_loop_eval_cpu<float>(
    tenuon::core::ConstVec3AoS<float>, ClosedLoopView<float>, tenuon::core::Vec3AoS<float>, int);
template void launch_biot_savart_closed_loop_eval_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, ClosedLoopView<double>, tenuon::core::Vec3AoS<double>, int);

template void launch_biot_savart_closed_loop_normal_eval_cpu<float>(
    OrientedTargetView<float>, ClosedLoopView<float>, float*, int);
template void launch_biot_savart_closed_loop_normal_eval_cpu<double>(
    OrientedTargetView<double>, ClosedLoopView<double>, double*, int);

template void launch_biot_savart_closed_loop_matrix_cpu<float>(
    OrientedTargetView<float>, ClosedLoopView<float>, tenuon::core::MatrixView<float>, int);
template void launch_biot_savart_closed_loop_matrix_cpu<double>(
    OrientedTargetView<double>, ClosedLoopView<double>, tenuon::core::MatrixView<double>, int);

template void launch_biot_savart_closed_loop_tensor_cpu<float>(
    tenuon::core::ConstVec3AoS<float>, ClosedLoopView<float>, float*, int);
template void launch_biot_savart_closed_loop_tensor_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, ClosedLoopView<double>, double*, int);

template void launch_biot_savart_polyline_diff_eval_cpu<float>(
    tenuon::core::ConstVec3AoS<float>, PolylineDiffView<float>, TargetCoreView<float>,
    tenuon::core::Vec3AoS<float>, int);
template void launch_biot_savart_polyline_diff_eval_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, PolylineDiffView<double>, TargetCoreView<double>,
    tenuon::core::Vec3AoS<double>, int);

template void launch_biot_savart_polyline_diff_tensor_cpu<float>(
    tenuon::core::ConstVec3AoS<float>, PolylineDiffView<float>, TargetCoreView<float>, float*, int);
template void launch_biot_savart_polyline_diff_tensor_cpu<double>(
    tenuon::core::ConstVec3AoS<double>, PolylineDiffView<double>, TargetCoreView<double>, double*, int);

template <typename Real>
void launch_biot_savart_open_polyline_masked_forward_cpu(
    MaskedTargetView<Real> targets,
    MaskedPolylineView<Real> sources,
    tenuon::core::Index n_cols,
    bool matrix_mode,
    Real* out_matrix,
    Real* out_eval,
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::biot_savart_open_polyline_masked_forward_cpu_avx2(
                targets, sources, n_cols, matrix_mode, out_matrix, out_eval, num_threads);
            return;
        }
    }
    biot_savart_open_polyline_masked_forward_cpu<Real>(
        targets, sources, n_cols, matrix_mode, out_matrix, out_eval, num_threads);
}

template <typename Real>
void launch_biot_savart_open_polyline_vjp_cpu(
    MaskedTargetView<Real> targets,
    MaskedPolylineView<Real> sources,
    const Real* adj_matrix,
    tenuon::core::Index n_cols,
    bool has_adj_matrix,
    PolylineVjpOut<Real> out,
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::biot_savart_open_polyline_vjp_cpu_avx2(
                targets, sources, adj_matrix, n_cols, has_adj_matrix, out, num_threads);
            return;
        }
    }
    biot_savart_open_polyline_vjp_cpu<Real>(
        targets, sources, adj_matrix, n_cols, has_adj_matrix, out, num_threads);
}

template <typename Real>
void launch_biot_savart_2d_proj_vjp_cpu(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    const Real* adj_out,
    Proj2DVjpOut<Real> out,
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::biot_savart_2d_proj_vjp_cpu_avx2(
                targets, sources, axis, target_core, adj_out, out, num_threads);
            return;
        }
    }
    biot_savart_2d_proj_vjp_cpu<Real>(
        targets, sources, axis, target_core, adj_out, out, num_threads);
}

template void launch_biot_savart_open_polyline_masked_forward_cpu<float>(
    MaskedTargetView<float>, MaskedPolylineView<float>, tenuon::core::Index, bool, float*, float*, int);
template void launch_biot_savart_open_polyline_masked_forward_cpu<double>(
    MaskedTargetView<double>, MaskedPolylineView<double>, tenuon::core::Index, bool, double*, double*, int);

template void launch_biot_savart_open_polyline_vjp_cpu<float>(
    MaskedTargetView<float>, MaskedPolylineView<float>, const float*, tenuon::core::Index, bool,
    PolylineVjpOut<float>, int);
template void launch_biot_savart_open_polyline_vjp_cpu<double>(
    MaskedTargetView<double>, MaskedPolylineView<double>, const double*, tenuon::core::Index, bool,
    PolylineVjpOut<double>, int);

template void launch_biot_savart_2d_proj_vjp_cpu<float>(
    OrientedTargetView<float>, Line2DSourceView<float>, tenuon::core::Vec3<float>,
    TargetCoreView<float>, const float*, Proj2DVjpOut<float>, int);
template void launch_biot_savart_2d_proj_vjp_cpu<double>(
    OrientedTargetView<double>, Line2DSourceView<double>, tenuon::core::Vec3<double>,
    TargetCoreView<double>, const double*, Proj2DVjpOut<double>, int);

// ---------------------------------------------------------------------------
// 2D segment Laplace and 3-DOF block-DAG Schur elimination CPU launchers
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
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX512_DISPATCH && cpu_avx512_enabled()) {
            detail::laplace_2d_segment_stream_linear_cpu_avx512(
                targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, clean_eta_tol, out_1, out_2, num_threads);
            return;
        }
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::laplace_2d_segment_stream_linear_cpu_avx2(
                targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, clean_eta_tol, out_1, out_2, num_threads);
            return;
        }
    }
    laplace_2d_segment_stream_linear_cpu<Real>(
        targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, clean_eta_tol, out_1, out_2, num_threads);
}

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
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX512_DISPATCH && cpu_avx512_enabled()) {
            detail::laplace_2d_segment_stream_const_cpu_avx512(
                targets, n_t, seg_start, seg_end, n_s, branch, include_theta,
                mirror_y_sign, clean_eta_tol, out, num_threads);
            return;
        }
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::laplace_2d_segment_stream_const_cpu_avx2(
                targets, n_t, seg_start, seg_end, n_s, branch, include_theta,
                mirror_y_sign, clean_eta_tol, out, num_threads);
            return;
        }
    }
    laplace_2d_segment_stream_const_cpu<Real>(
        targets, n_t, seg_start, seg_end, n_s, branch, include_theta,
        mirror_y_sign, clean_eta_tol, out, num_threads);
}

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
    int num_threads,
    Real clean_eta_tol) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX512_DISPATCH && cpu_avx512_enabled()) {
            detail::laplace_2d_segment_velocity_linear_cpu_avx512(
                targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, out_1, out_2, num_threads, clean_eta_tol);
            return;
        }
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::laplace_2d_segment_velocity_linear_cpu_avx2(
                targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, out_1, out_2, num_threads, clean_eta_tol);
            return;
        }
    }
    laplace_2d_segment_velocity_linear_cpu<Real>(
        targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, out_1, out_2, num_threads, clean_eta_tol);
}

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
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX512_DISPATCH && cpu_avx512_enabled()) {
            detail::laplace_2d_segment_velocity_const_cpu_avx512(
                targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, clean_eta_tol, out, num_threads);
            return;
        }
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::laplace_2d_segment_velocity_const_cpu_avx2(
                targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, clean_eta_tol, out, num_threads);
            return;
        }
    }
    laplace_2d_segment_velocity_const_cpu<Real>(
        targets, n_t, seg_start, seg_end, n_s, mirror_y_sign, clean_eta_tol, out, num_threads);
}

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
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX512_DISPATCH && cpu_avx512_enabled()) {
            detail::laplace_2d_segment_velocity_eval_cpu_avx512(
                targets, n_t, seg_start, seg_end, n_s, strength_1, strength_2, const_strength,
                mirror_y_linear_sign, mirror_y_const_sign, clean_eta_tol, out, num_threads);
            return;
        }
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::laplace_2d_segment_velocity_eval_cpu_avx2(
                targets, n_t, seg_start, seg_end, n_s, strength_1, strength_2, const_strength,
                mirror_y_linear_sign, mirror_y_const_sign, clean_eta_tol, out, num_threads);
            return;
        }
    }
    laplace_2d_segment_velocity_eval_cpu<Real>(
        targets, n_t, seg_start, seg_end, n_s, strength_1, strength_2, const_strength,
        mirror_y_linear_sign, mirror_y_const_sign, clean_eta_tol, out, num_threads);
}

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
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::block3_schur_reduce_cpu_avx2(
                jac, rhs, order, parents, batch, n, a, b, bad, pivots, scale, num_threads);
            return;
        }
    }
    block3_schur_reduce_cpu<Real>(
        jac, rhs, order, parents, batch, n, a, b, bad, pivots, scale, num_threads);
}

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
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::block3_schur_rhs_reduce_cpu_avx2(
                jac, rhs, order, parents, b0, bad, pivots, scale, batch, n, b, num_threads);
            return;
        }
    }
    block3_schur_rhs_reduce_cpu<Real>(
        jac, rhs, order, parents, b0, bad, pivots, scale, batch, n, b, num_threads);
}

template <typename Real>
void launch_block3_schur_recover_cpu(
    const Real* a,
    const Real* b,
    const Real* x1,
    const bool* bad,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    Real* out,
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::block3_schur_recover_cpu_avx2(a, b, x1, bad, batch, n, out, num_threads);
            return;
        }
    }
    block3_schur_recover_cpu<Real>(a, b, x1, bad, batch, n, out, num_threads);
}

template <typename Real>
void launch_sparse_dense_chain_update_cpu(
    Real* jac,
    const Real* ju,
    const Real* dd_dx,
    const Real* dd_du,
    const Real* mat_m,
    tenuon::core::Index batch,
    tenuon::core::Index n,
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::sparse_dense_chain_update_cpu_avx2(
                jac, ju, dd_dx, dd_du, mat_m, batch, n, num_threads);
            return;
        }
    }
    sparse_dense_chain_update_cpu<Real>(jac, ju, dd_dx, dd_du, mat_m, batch, n, num_threads);
}

template <typename Real>
void launch_linear_residual_check_cpu(
    const Real* jac,
    const Real* rhs,
    const Real* step,
    tenuon::core::Index batch,
    tenuon::core::Index n3,
    bool* ok,
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::linear_residual_check_cpu_avx2(jac, rhs, step, batch, n3, ok, num_threads);
            return;
        }
    }
    linear_residual_check_cpu<Real>(jac, rhs, step, batch, n3, ok, num_threads);
}

template void launch_laplace_2d_segment_stream_linear_cpu<float>(
    const float*, tenuon::core::Index, const float*, const float*, tenuon::core::Index,
    float, float, float*, float*, int);
template void launch_laplace_2d_segment_stream_linear_cpu<double>(
    const double*, tenuon::core::Index, const double*, const double*, tenuon::core::Index,
    double, double, double*, double*, int);

template void launch_laplace_2d_segment_stream_const_cpu<float>(
    const float*, tenuon::core::Index, const float*, const float*, tenuon::core::Index,
    StreamBranch2D, bool, float, float, float*, int);
template void launch_laplace_2d_segment_stream_const_cpu<double>(
    const double*, tenuon::core::Index, const double*, const double*, tenuon::core::Index,
    StreamBranch2D, bool, double, double, double*, int);

template void launch_laplace_2d_segment_velocity_linear_cpu<float>(
    const float*, tenuon::core::Index, const float*, const float*, tenuon::core::Index,
    float, float*, float*, int, float);
template void launch_laplace_2d_segment_velocity_linear_cpu<double>(
    const double*, tenuon::core::Index, const double*, const double*, tenuon::core::Index,
    double, double*, double*, int, double);

template void launch_laplace_2d_segment_velocity_const_cpu<float>(
    const float*, tenuon::core::Index, const float*, const float*, tenuon::core::Index,
    float, float, float*, int);
template void launch_laplace_2d_segment_velocity_const_cpu<double>(
    const double*, tenuon::core::Index, const double*, const double*, tenuon::core::Index,
    double, double, double*, int);

template void launch_laplace_2d_segment_velocity_eval_cpu<float>(
    const float*, tenuon::core::Index, const float*, const float*, tenuon::core::Index,
    const float*, const float*, const float*, float, float, float, float*, int);
template void launch_laplace_2d_segment_velocity_eval_cpu<double>(
    const double*, tenuon::core::Index, const double*, const double*, tenuon::core::Index,
    const double*, const double*, const double*, double, double, double, double*, int);

template void launch_block3_schur_reduce_cpu<float>(
    const float*, const float*, const std::int64_t*, const std::int64_t*,
    tenuon::core::Index, tenuon::core::Index, float*, float*, bool*, std::int64_t*, float*, int);
template void launch_block3_schur_reduce_cpu<double>(
    const double*, const double*, const std::int64_t*, const std::int64_t*,
    tenuon::core::Index, tenuon::core::Index, double*, double*, bool*, std::int64_t*, double*, int);

template void launch_block3_schur_rhs_reduce_cpu<float>(
    const float*, const float*, const std::int64_t*, const std::int64_t*,
    const float*, const bool*, const std::int64_t*, const float*,
    tenuon::core::Index, tenuon::core::Index, float*, int);
template void launch_block3_schur_rhs_reduce_cpu<double>(
    const double*, const double*, const std::int64_t*, const std::int64_t*,
    const double*, const bool*, const std::int64_t*, const double*,
    tenuon::core::Index, tenuon::core::Index, double*, int);

template void launch_block3_schur_recover_cpu<float>(
    const float*, const float*, const float*, const bool*,
    tenuon::core::Index, tenuon::core::Index, float*, int);
template void launch_block3_schur_recover_cpu<double>(
    const double*, const double*, const double*, const bool*,
    tenuon::core::Index, tenuon::core::Index, double*, int);

template void launch_sparse_dense_chain_update_cpu<float>(
    float*, const float*, const float*, const float*, const float*,
    tenuon::core::Index, tenuon::core::Index, int);
template void launch_sparse_dense_chain_update_cpu<double>(
    double*, const double*, const double*, const double*, const double*,
    tenuon::core::Index, tenuon::core::Index, int);

template void launch_linear_residual_check_cpu<float>(
    const float*, const float*, const float*, tenuon::core::Index, tenuon::core::Index, bool*, int);
template void launch_linear_residual_check_cpu<double>(
    const double*, const double*, const double*, tenuon::core::Index, tenuon::core::Index, bool*, int);

template <typename Real>
void launch_laplace_line_singularity_eval_cpu(
    const Real* targets,
    tenuon::core::Index n_t,
    const Real* sources,
    const Real* monopole,
    const Real* dipole,
    tenuon::core::Index n_s,
    Real* out,
    int num_threads) {
    if constexpr (std::is_same_v<Real, double>) {
        if (TENUON_HAVE_AVX512_DISPATCH && cpu_avx512_enabled()) {
            detail::laplace_line_singularity_eval_cpu_avx512(
                targets, n_t, sources, monopole, dipole, n_s, out, num_threads);
            return;
        }
        if (TENUON_HAVE_AVX2_DISPATCH && cpu_avx2_enabled()) {
            detail::laplace_line_singularity_eval_cpu_avx2(
                targets, n_t, sources, monopole, dipole, n_s, out, num_threads);
            return;
        }
    }
    laplace_line_singularity_eval_cpu<Real>(
        targets, n_t, sources, monopole, dipole, n_s, out, num_threads);
}

template void launch_laplace_line_singularity_eval_cpu<float>(
    const float*, tenuon::core::Index, const float*, const float*, const float*,
    tenuon::core::Index, float*, int);
template void launch_laplace_line_singularity_eval_cpu<double>(
    const double*, tenuon::core::Index, const double*, const double*, const double*,
    tenuon::core::Index, double*, int);

}  // namespace tenuon::ops
