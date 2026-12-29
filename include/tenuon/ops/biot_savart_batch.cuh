// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Batched Biot-Savart lattice operators sharing target and source geometry
// across K cases with a leading batch axis.
//
// CPU path parallelizes over flattened (K, N_t) rows via tenuon::core::CpuPool.
// GPU path uses blockIdx.z for the batch axis (chunked at 65535 when K > 65535,
// so all practical batches execute in a single kernel launch) with zero spills
// and explicit stream execution.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "tenuon/core/config.hpp"
#include "tenuon/core/cpu_pool.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/scratch_arena.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/ops/biot_savart.cuh"

namespace tenuon::ops {

namespace detail {

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> load_batch_ray_dir(
    const Real* ray_dir,
    bool ray_dir_per_source,
    tenuon::core::Index n_sources,
    tenuon::core::Index k,
    tenuon::core::Index j,
    bool include_rays) noexcept {
    if (!include_rays || ray_dir == nullptr) {
        return tenuon::core::Vec3<Real>::zero();
    }
    const std::size_t off = ray_dir_per_source
        ? ((static_cast<std::size_t>(k) * static_cast<std::size_t>(n_sources) +
            static_cast<std::size_t>(j)) * 3U)
        : (static_cast<std::size_t>(k) * 3U);
    return {ray_dir[off], ray_dir[off + 1U], ray_dir[off + 2U]};
}

template <typename Real, Regularization Reg>
void biot_savart_open_polyline_eval_batch_cpu_reg(
    tenuon::core::Index n_batch,
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    const Real* TENUON_RESTRICT ray_dir,
    bool ray_dir_per_source,
    const Real* TENUON_RESTRICT strength,
    Real* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays,
    bool use_fp64,
    int num_threads) {
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const std::int64_t total_rows = static_cast<std::int64_t>(n_batch) * static_cast<std::int64_t>(nt);
    if (total_rows <= 0) {
        return;
    }
    tenuon::core::parallel_for(
        tenuon::core::checked_index(total_rows, "eval_batch total_rows"),
        num_threads,
        [&](tenuon::core::Index row) {
            const tenuon::core::Index k = row / nt;
            const tenuon::core::Index i = row - k * nt;
            const auto xp = targets.load(i);
            const Real* str_k = strength + static_cast<std::size_t>(k) * static_cast<std::size_t>(ns);
            const std::size_t out_off = static_cast<std::size_t>(row) * 3U;
            if (use_fp64) {
                tenuon::core::Vec3<double> acc = tenuon::core::Vec3<double>::zero();
                for (tenuon::core::Index j = 0; j < ns; ++j) {
                    const Real rc2_eff = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
                    const auto rd = load_batch_ray_dir(ray_dir, ray_dir_per_source, ns, k, j, include_rays);
                    const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
                        xp, sources, j, rd, rc2_eff, include_segments, include_rays) * str_k[j];
                    acc.x += static_cast<double>(v.x);
                    acc.y += static_cast<double>(v.y);
                    acc.z += static_cast<double>(v.z);
                }
                out[out_off] = static_cast<Real>(acc.x);
                out[out_off + 1U] = static_cast<Real>(acc.y);
                out[out_off + 2U] = static_cast<Real>(acc.z);
            } else {
                NeumaierVec3<Real> acc = NeumaierVec3<Real>::zero();
                for (tenuon::core::Index j = 0; j < ns; ++j) {
                    const Real rc2_eff = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
                    const auto rd = load_batch_ray_dir(ray_dir, ray_dir_per_source, ns, k, j, include_rays);
                    const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
                        xp, sources, j, rd, rc2_eff, include_segments, include_rays) * str_k[j];
                    acc.add(v);
                }
                const auto r = acc.result();
                out[out_off] = r.x;
                out[out_off + 1U] = r.y;
                out[out_off + 2U] = r.z;
            }
        },
        tenuon::core::CpuSchedule::Dynamic);
}

template <typename Real, Regularization Reg>
void biot_savart_open_polyline_matrix_batch_cpu_reg(
    tenuon::core::Index n_batch,
    OrientedTargetView<Real> targets,
    OpenPolylineView<Real> sources,
    const Real* TENUON_RESTRICT ray_dir,
    bool ray_dir_per_source,
    tenuon::core::Index n_cols,
    bool scatter,
    Real* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays,
    int num_threads) {
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index out_cols = scatter ? n_cols : ns;
    const std::int64_t total_rows = static_cast<std::int64_t>(n_batch) * static_cast<std::int64_t>(nt);
    if (total_rows <= 0 || out_cols <= 0) {
        return;
    }
    tenuon::core::parallel_for(
        tenuon::core::checked_index(total_rows, "matrix_batch total_rows"),
        num_threads,
        [&](tenuon::core::Index row) {
            const tenuon::core::Index k = row / nt;
            const tenuon::core::Index i = row - k * nt;
            const auto tgt = targets.load(i);
            Real* row_out = out + static_cast<std::size_t>(row) * static_cast<std::size_t>(out_cols);
            if (scatter) {
                for (tenuon::core::Index c = 0; c < out_cols; ++c) {
                    row_out[c] = Real(0);
                }
            }
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                const Real rc2_eff = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
                const auto rd = load_batch_ray_dir(ray_dir, ray_dir_per_source, ns, k, j, include_rays);
                const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
                    tgt.pos, sources, j, rd, rc2_eff, include_segments, include_rays);
                const Real val = tenuon::core::dot(v, tgt.normal);
                if (scatter) {
                    row_out[sources.load_col_index(j)] += val;
                } else {
                    row_out[j] = val;
                }
            }
        },
        tenuon::core::CpuSchedule::Dynamic);
}

template <typename Real, Regularization Reg>
void biot_savart_open_polyline_tensor_batch_cpu_reg(
    tenuon::core::Index n_batch,
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    const Real* TENUON_RESTRICT ray_dir,
    bool ray_dir_per_source,
    Real* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays,
    int num_threads) {
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const std::int64_t total_rows = static_cast<std::int64_t>(n_batch) * static_cast<std::int64_t>(nt);
    if (total_rows <= 0 || ns <= 0) {
        return;
    }
    tenuon::core::parallel_for(
        tenuon::core::checked_index(total_rows, "tensor_batch total_rows"),
        num_threads,
        [&](tenuon::core::Index row) {
            const tenuon::core::Index k = row / nt;
            const tenuon::core::Index i = row - k * nt;
            const auto xp = targets.load(i);
            Real* row_out = out + static_cast<std::size_t>(row) * static_cast<std::size_t>(ns) * 3U;
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                const Real rc2_eff = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
                const auto rd = load_batch_ray_dir(ray_dir, ray_dir_per_source, ns, k, j, include_rays);
                const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
                    xp, sources, j, rd, rc2_eff, include_segments, include_rays);
                const std::size_t off = static_cast<std::size_t>(j) * 3U;
                row_out[off] = v.x;
                row_out[off + 1U] = v.y;
                row_out[off + 2U] = v.z;
            }
        },
        tenuon::core::CpuSchedule::Dynamic);
}

}  // namespace detail

template <typename Real>
void biot_savart_open_polyline_eval_batch_cpu(
    tenuon::core::Index n_batch,
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    const Real* TENUON_RESTRICT ray_dir,
    bool ray_dir_per_source,
    const Real* TENUON_RESTRICT strength,
    Real* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    AccumulateMode acc_mode = AccumulateMode::Auto,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    if (sources.size > 0 && sources.n_verts < 2) {
        throw std::invalid_argument("open polyline sources require n_verts >= 2");
    }
    if (n_batch <= 0 || targets.size <= 0) {
        return;
    }
    if (sources.size > 0 && include_rays && ray_dir == nullptr) {
        throw std::invalid_argument("ray_dir must be provided when include_rays is true");
    }
    const bool use_fp64 = (acc_mode == AccumulateMode::Float64) || std::is_same_v<Real, double>;
    switch (reg) {
        case Regularization::FiniteScully:
            detail::biot_savart_open_polyline_eval_batch_cpu_reg<Real, Regularization::FiniteScully>(
                n_batch, targets, sources, ray_dir, ray_dir_per_source, strength, out,
                include_segments, include_rays, use_fp64, num_threads);
            return;
        case Regularization::Algebraic:
            detail::biot_savart_open_polyline_eval_batch_cpu_reg<Real, Regularization::Algebraic>(
                n_batch, targets, sources, ray_dir, ray_dir_per_source, strength, out,
                include_segments, include_rays, use_fp64, num_threads);
            return;
        case Regularization::Cutoff:
            detail::biot_savart_open_polyline_eval_batch_cpu_reg<Real, Regularization::Cutoff>(
                n_batch, targets, sources, ray_dir, ray_dir_per_source, strength, out,
                include_segments, include_rays, use_fp64, num_threads);
            return;
    }
}

template <typename Real>
void biot_savart_open_polyline_matrix_batch_cpu(
    tenuon::core::Index n_batch,
    OrientedTargetView<Real> targets,
    OpenPolylineView<Real> sources,
    const Real* TENUON_RESTRICT ray_dir,
    bool ray_dir_per_source,
    tenuon::core::Index n_cols,
    Real* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    if (sources.size > 0 && sources.n_verts < 2) {
        throw std::invalid_argument("open polyline sources require n_verts >= 2");
    }
    const bool scatter = sources.has_col_index();
    const tenuon::core::Index out_cols = scatter ? n_cols : sources.size;
    if (scatter) {
        for (tenuon::core::Index j = 0; j < sources.size; ++j) {
            const auto c = sources.load_col_index(j);
            if (c < 0 || c >= out_cols) {
                throw std::invalid_argument("col_index entry is out of range for n_cols");
            }
        }
    }
    if (n_batch <= 0 || targets.size <= 0 || out_cols <= 0) {
        return;
    }
    if (sources.size > 0 && include_rays && ray_dir == nullptr) {
        throw std::invalid_argument("ray_dir must be provided when include_rays is true");
    }
    switch (reg) {
        case Regularization::FiniteScully:
            detail::biot_savart_open_polyline_matrix_batch_cpu_reg<Real, Regularization::FiniteScully>(
                n_batch, targets, sources, ray_dir, ray_dir_per_source, out_cols, scatter, out,
                include_segments, include_rays, num_threads);
            return;
        case Regularization::Algebraic:
            detail::biot_savart_open_polyline_matrix_batch_cpu_reg<Real, Regularization::Algebraic>(
                n_batch, targets, sources, ray_dir, ray_dir_per_source, out_cols, scatter, out,
                include_segments, include_rays, num_threads);
            return;
        case Regularization::Cutoff:
            detail::biot_savart_open_polyline_matrix_batch_cpu_reg<Real, Regularization::Cutoff>(
                n_batch, targets, sources, ray_dir, ray_dir_per_source, out_cols, scatter, out,
                include_segments, include_rays, num_threads);
            return;
    }
}

template <typename Real>
void biot_savart_open_polyline_tensor_batch_cpu(
    tenuon::core::Index n_batch,
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    const Real* TENUON_RESTRICT ray_dir,
    bool ray_dir_per_source,
    Real* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    if (sources.size > 0 && sources.n_verts < 2) {
        throw std::invalid_argument("open polyline sources require n_verts >= 2");
    }
    if (n_batch <= 0 || targets.size <= 0 || sources.size <= 0) {
        return;
    }
    if (include_rays && ray_dir == nullptr) {
        throw std::invalid_argument("ray_dir must be provided when include_rays is true");
    }
    switch (reg) {
        case Regularization::FiniteScully:
            detail::biot_savart_open_polyline_tensor_batch_cpu_reg<Real, Regularization::FiniteScully>(
                n_batch, targets, sources, ray_dir, ray_dir_per_source, out,
                include_segments, include_rays, num_threads);
            return;
        case Regularization::Algebraic:
            detail::biot_savart_open_polyline_tensor_batch_cpu_reg<Real, Regularization::Algebraic>(
                n_batch, targets, sources, ray_dir, ray_dir_per_source, out,
                include_segments, include_rays, num_threads);
            return;
        case Regularization::Cutoff:
            detail::biot_savart_open_polyline_tensor_batch_cpu_reg<Real, Regularization::Cutoff>(
                n_batch, targets, sources, ray_dir, ray_dir_per_source, out,
                include_segments, include_rays, num_threads);
            return;
    }
}

template <typename Real>
void biot_savart_2d_proj_batch_cpu(
    tenuon::core::Index n_batch,
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    const Real* TENUON_RESTRICT strength_batch,
    const Real* TENUON_RESTRICT axis_batch,
    Real* TENUON_RESTRICT out,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const std::int64_t total_rows = static_cast<std::int64_t>(n_batch) * static_cast<std::int64_t>(nt);
    if (total_rows <= 0) {
        return;
    }
    const Real inv_2pi = Real(2) * tenuon::core::Math<Real>::inv_4pi();
    tenuon::core::parallel_for(
        tenuon::core::checked_index(total_rows, "2d_proj_batch total_rows"),
        num_threads,
        [&](tenuon::core::Index row) {
            const tenuon::core::Index k = row / nt;
            const tenuon::core::Index i = row - k * nt;
            using M = tenuon::core::Math<Real>;
            const auto tgt = targets.load(i);
            if (ns > 0 && (M::isnan(tgt.pos.x) || M::isnan(tgt.pos.y) || M::isnan(tgt.pos.z))) {
                out[row] = std::numeric_limits<Real>::quiet_NaN();
                return;
            }
            const std::size_t ax_off = static_cast<std::size_t>(k) * 3U;
            const tenuon::core::Vec3<Real> axis{
                axis_batch[ax_off], axis_batch[ax_off + 1U], axis_batch[ax_off + 2U]};
            const Real* str_k = strength_batch + static_cast<std::size_t>(k) * static_cast<std::size_t>(ns);
            double acc = 0.0;
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                const std::size_t off = static_cast<std::size_t>(j) * 3U;
                const tenuon::core::Vec3<Real> p{
                    sources.sources[off], sources.sources[off + 1U], sources.sources[off + 2U]};
                const tenuon::core::Vec3<Real> r = tgt.pos - p;
                const tenuon::core::Vec3<Real> v = tenuon::core::cross(axis, r);
                const Real rc2_eff = detail::load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
                const Real denom = tenuon::core::dot(r, r) + rc2_eff;
                if (denom > Real(0)) {
                    const Real fac = inv_2pi * str_k[j] / denom;
                    acc += static_cast<double>(tenuon::core::dot(v, tgt.normal) * fac);
                }
            }
            out[row] = static_cast<Real>(acc);
        },
        tenuon::core::CpuSchedule::Dynamic);
}

#if TENUON_GPU_DEVICE_COMPILATION
namespace detail {

inline constexpr tenuon::core::Index kMaxBatchZ = 65535;

template <typename Real, Regularization Reg, bool UseCompensated, bool UseFp64>
__global__ void biot_savart_open_polyline_eval_batch_kernel(
    tenuon::core::Index k_base,
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    const Real* TENUON_RESTRICT ray_dir,
    bool ray_dir_per_source,
    const Real* TENUON_RESTRICT strength,
    Real* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays) {
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= targets.size) {
        return;
    }
    const tenuon::core::Index k = k_base + static_cast<tenuon::core::Index>(blockIdx.z);
    const tenuon::core::Index ns = sources.size;
    const auto xp = targets.load(i);
    const Real* str_k = strength + static_cast<std::size_t>(k) * static_cast<std::size_t>(ns);
    const std::size_t out_off =
        (static_cast<std::size_t>(k) * static_cast<std::size_t>(targets.size) +
         static_cast<std::size_t>(i)) * 3U;

    if constexpr (UseCompensated) {
        NeumaierVec3<Real> acc = NeumaierVec3<Real>::zero();
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const Real rc2_eff = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
            const auto rd = load_batch_ray_dir(ray_dir, ray_dir_per_source, ns, k, j, include_rays);
            const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
                xp, sources, j, rd, rc2_eff, include_segments, include_rays) * str_k[j];
            acc.add(v);
        }
        const auto r = acc.result();
        out[out_off] = r.x;
        out[out_off + 1U] = r.y;
        out[out_off + 2U] = r.z;
    } else {
        using AccT = std::conditional_t<UseFp64, double, Real>;
        tenuon::core::Vec3<AccT> acc = tenuon::core::Vec3<AccT>::zero();
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const Real rc2_eff = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
            const auto rd = load_batch_ray_dir(ray_dir, ray_dir_per_source, ns, k, j, include_rays);
            const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
                xp, sources, j, rd, rc2_eff, include_segments, include_rays) * str_k[j];
            acc.x += static_cast<AccT>(v.x);
            acc.y += static_cast<AccT>(v.y);
            acc.z += static_cast<AccT>(v.z);
        }
        out[out_off] = static_cast<Real>(acc.x);
        out[out_off + 1U] = static_cast<Real>(acc.y);
        out[out_off + 2U] = static_cast<Real>(acc.z);
    }
}

template <typename Real, Regularization Reg, int BLOCK_SIZE>
__global__ void __launch_bounds__(BLOCK_SIZE) biot_savart_open_polyline_matrix_batch_flat_kernel(
    tenuon::core::Index k_base,
    OrientedTargetView<Real> targets,
    OpenPolylineView<Real> sources,
    const Real* TENUON_RESTRICT ray_dir,
    bool ray_dir_per_source,
    Real* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays) {
    const tenuon::core::Index k = k_base + static_cast<tenuon::core::Index>(blockIdx.z);
    const std::int64_t nt = targets.size;
    const std::int64_t ns = sources.size;
    const std::int64_t total = nt * ns;
    Real* out_k = out + static_cast<std::size_t>(k) * static_cast<std::size_t>(total);
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * BLOCK_SIZE + static_cast<std::int64_t>(threadIdx.x);
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * BLOCK_SIZE) {
        const auto i = static_cast<tenuon::core::Index>(idx / ns);
        const auto j = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(i) * ns);
        const auto tgt = targets.load(i);
        const Real rc2_eff = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
        const auto rd = load_batch_ray_dir(ray_dir, ray_dir_per_source, sources.size, k, j, include_rays);
        const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
            tgt.pos, sources, j, rd, rc2_eff, include_segments, include_rays);
        out_k[idx] = tenuon::core::dot(v, tgt.normal);
    }
}

template <typename Real, Regularization Reg, int BLOCK_SIZE>
__global__ void biot_savart_open_polyline_matrix_batch_scatter_kernel(
    tenuon::core::Index k_base,
    OrientedTargetView<Real> targets,
    OpenPolylineView<Real> sources,
    const Real* TENUON_RESTRICT ray_dir,
    bool ray_dir_per_source,
    tenuon::core::Index n_cols,
    Real* TENUON_RESTRICT out,
    const std::int32_t* TENUON_RESTRICT col_ptr,
    const std::int32_t* TENUON_RESTRICT col_src,
    bool include_segments,
    bool include_rays) {
    const tenuon::core::Index k = k_base + static_cast<tenuon::core::Index>(blockIdx.z);
    const std::int64_t nt = targets.size;
    const std::int64_t nc = n_cols;
    const std::int64_t total = nt * nc;
    Real* out_k = out + static_cast<std::size_t>(k) * static_cast<std::size_t>(total);
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * BLOCK_SIZE + static_cast<std::int64_t>(threadIdx.x);
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * BLOCK_SIZE) {
        const auto i = static_cast<tenuon::core::Index>(idx / nc);
        const auto c = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(i) * nc);
        const auto tgt = targets.load(i);
        Real acc = Real(0);
        const std::int32_t k_end = col_ptr[c + 1];
        for (std::int32_t pos = col_ptr[c]; pos < k_end; ++pos) {
            const auto j = static_cast<tenuon::core::Index>(col_src[pos]);
            const Real rc2_eff = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
            const auto rd = load_batch_ray_dir(ray_dir, ray_dir_per_source, sources.size, k, j, include_rays);
            const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
                tgt.pos, sources, j, rd, rc2_eff, include_segments, include_rays);
            acc += tenuon::core::dot(v, tgt.normal);
        }
        out_k[idx] = acc;
    }
}

template <typename Real, Regularization Reg, int BLOCK_SIZE>
__global__ void biot_savart_open_polyline_tensor_batch_flat_kernel(
    tenuon::core::Index k_base,
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    const Real* TENUON_RESTRICT ray_dir,
    bool ray_dir_per_source,
    Real* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays) {
    const tenuon::core::Index k = k_base + static_cast<tenuon::core::Index>(blockIdx.z);
    const std::int64_t ns = sources.size;
    const std::int64_t total = static_cast<std::int64_t>(targets.size) * ns;
    Real* out_k = out + static_cast<std::size_t>(k) * static_cast<std::size_t>(total) * 3U;
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * BLOCK_SIZE + static_cast<std::int64_t>(threadIdx.x);
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * BLOCK_SIZE) {
        const auto i = static_cast<tenuon::core::Index>(idx / ns);
        const auto j = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(i) * ns);
        const Real rc2_eff = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
        const auto rd = load_batch_ray_dir(ray_dir, ray_dir_per_source, sources.size, k, j, include_rays);
        const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
            targets.load(i), sources, j, rd, rc2_eff, include_segments, include_rays);
        const std::size_t off = static_cast<std::size_t>(idx) * 3U;
        out_k[off] = v.x;
        out_k[off + 1U] = v.y;
        out_k[off + 2U] = v.z;
    }
}

template <typename Real, int BLOCK_SIZE>
__global__ void biot_savart_2d_proj_batch_kernel(
    tenuon::core::Index k_base,
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    const Real* TENUON_RESTRICT strength_batch,
    const Real* TENUON_RESTRICT axis_batch,
    Real* TENUON_RESTRICT out) {
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * BLOCK_SIZE + threadIdx.x);
    if (i >= targets.size) {
        return;
    }
    const tenuon::core::Index k = k_base + static_cast<tenuon::core::Index>(blockIdx.z);
    const tenuon::core::Index ns = sources.size;
    using M = tenuon::core::Math<Real>;
    const auto tgt = targets.load(i);
    if (ns > 0 && (M::isnan(tgt.pos.x) || M::isnan(tgt.pos.y) || M::isnan(tgt.pos.z))) {
        out[static_cast<std::size_t>(k) * static_cast<std::size_t>(targets.size) +
            static_cast<std::size_t>(i)] = std::numeric_limits<Real>::quiet_NaN();
        return;
    }
    const std::size_t ax_off = static_cast<std::size_t>(k) * 3U;
    const tenuon::core::Vec3<Real> axis{
        axis_batch[ax_off], axis_batch[ax_off + 1U], axis_batch[ax_off + 2U]};
    const Real* str_k = strength_batch + static_cast<std::size_t>(k) * static_cast<std::size_t>(ns);
    const Real inv_2pi = Real(2) * tenuon::core::Math<Real>::inv_4pi();

    double acc = 0.0;
    for (tenuon::core::Index j = 0; j < ns; ++j) {
        const std::size_t off = static_cast<std::size_t>(j) * 3U;
        const tenuon::core::Vec3<Real> r{
            tgt.pos.x - sources.sources[off],
            tgt.pos.y - sources.sources[off + 1U],
            tgt.pos.z - sources.sources[off + 2U]};
        const tenuon::core::Vec3<Real> v = tenuon::core::cross(axis, r);
        const Real rc2_eff = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
        const Real denom = tenuon::core::dot(r, r) + rc2_eff;
        if (denom > Real(0)) {
            const Real fac = inv_2pi * str_k[j] / denom;
            acc += static_cast<double>(tenuon::core::dot(v, tgt.normal) * fac);
        }
    }
    out[static_cast<std::size_t>(k) * static_cast<std::size_t>(targets.size) +
        static_cast<std::size_t>(i)] = static_cast<Real>(acc);
}

}  // namespace detail
#endif

}  // namespace tenuon::ops

#include "tenuon/ops/biot_savart_batch_compact.cuh"
#include "tenuon/ops/biot_savart_batch_rocm.cuh"

namespace tenuon::ops {

#if TENUON_GPU_DEVICE_COMPILATION
template <typename Real>
void biot_savart_open_polyline_eval_batch_cuda(
    tenuon::core::Index n_batch,
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    const Real* TENUON_RESTRICT ray_dir,
    bool ray_dir_per_source,
    const Real* TENUON_RESTRICT strength,
    Real* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream,
    AccumulateMode acc_mode = AccumulateMode::Auto) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_open_polyline_eval_batch_cuda");
    if (sources.size > 0 && sources.n_verts < 2) {
        throw std::invalid_argument("open polyline sources require n_verts >= 2");
    }
    if (n_batch <= 0 || targets.size <= 0) {
        return;
    }
    if (sources.size > 0 && include_rays && ray_dir == nullptr) {
        throw std::invalid_argument("ray_dir must be provided when include_rays is true");
    }
#if TENUON_ROCM_DEVICE_COMPILATION
    if (reg == Regularization::FiniteScully && sources.size > 0 && tenuon::core::current_device_is_rdna()) {
        if constexpr (std::is_same_v<Real, double>) {
            detail::launch_batch_path_sums<Real>(
                {targets, nullptr, sources, ray_dir, strength, out, n_batch, 0, ray_dir_per_source, include_segments,
                 include_rays},
                stream);
        } else {
            const compact::BatchPathArguments args = {
                targets, nullptr, sources, ray_dir, strength, out, nullptr, n_batch, 0, ray_dir_per_source,
                include_segments, include_rays};
            if (acc_mode == AccumulateMode::Float64) {
                compact::batch_path_sum_compact_rocm<1>(args, stream);
            } else {
                compact::batch_path_sum_compact_rocm<>(args, stream);
            }
        }
        return;
    }
#endif
    constexpr int kBlock = 128;
    const unsigned int gx = static_cast<unsigned int>((targets.size + kBlock - 1) / kBlock);
    const bool use_fp64 = (acc_mode == AccumulateMode::Float64) || std::is_same_v<Real, double>;
    auto run = [&](auto reg_tag) {
        constexpr Regularization R = decltype(reg_tag)::value;
        for (tenuon::core::Index k_base = 0; k_base < n_batch; k_base += detail::kMaxBatchZ) {
            const tenuon::core::Index k_chunk =
                (n_batch - k_base < detail::kMaxBatchZ) ? (n_batch - k_base) : detail::kMaxBatchZ;
            const dim3 grid(gx, 1U, static_cast<unsigned int>(k_chunk));
            if (use_fp64) {
                detail::biot_savart_open_polyline_eval_batch_kernel<Real, R, false, true>
                    <<<grid, kBlock, 0, stream.native_handle()>>>(
                        k_base, targets, sources, ray_dir, ray_dir_per_source, strength, out,
                        include_segments, include_rays);
            } else {
                detail::biot_savart_open_polyline_eval_batch_kernel<Real, R, true, false>
                    <<<grid, kBlock, 0, stream.native_handle()>>>(
                        k_base, targets, sources, ray_dir, ray_dir_per_source, strength, out,
                        include_segments, include_rays);
            }
        }
    };
    switch (reg) {
        case Regularization::FiniteScully:
            run(std::integral_constant<Regularization, Regularization::FiniteScully>{});
            break;
        case Regularization::Algebraic:
            run(std::integral_constant<Regularization, Regularization::Algebraic>{});
            break;
        case Regularization::Cutoff:
            run(std::integral_constant<Regularization, Regularization::Cutoff>{});
            break;
    }
    TENUON_GPU_CHECK(cudaGetLastError());
}

template <typename Real>
void biot_savart_open_polyline_matrix_batch_cuda(
    tenuon::core::Index n_batch,
    OrientedTargetView<Real> targets,
    OpenPolylineView<Real> sources,
    const Real* TENUON_RESTRICT ray_dir,
    bool ray_dir_per_source,
    tenuon::core::Index n_cols,
    Real* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_open_polyline_matrix_batch_cuda");
    if (sources.size > 0 && sources.n_verts < 2) {
        throw std::invalid_argument("open polyline sources require n_verts >= 2");
    }
    const bool scatter = sources.has_col_index();
    const tenuon::core::Index out_cols = scatter ? n_cols : sources.size;
    if (n_batch <= 0 || targets.size <= 0 || out_cols <= 0) {
        return;
    }
    if (sources.size > 0 && include_rays && ray_dir == nullptr) {
        throw std::invalid_argument("ray_dir must be provided when include_rays is true");
    }
#if TENUON_ROCM_DEVICE_COMPILATION
    if (!scatter && reg == Regularization::FiniteScully && tenuon::core::current_device_is_rdna()) {
        if constexpr (std::is_same_v<Real, double>) {
            detail::launch_batch_path_entries<Real>(
                {{targets.targets, targets.size}, targets.normals, sources, ray_dir, nullptr, out, n_batch, 0,
                 ray_dir_per_source, include_segments, include_rays},
                stream);
        } else {
            compact::batch_path_entries_compact_rocm<>(
                {{targets.targets, targets.size}, targets.normals, sources, ray_dir, nullptr, out, nullptr, n_batch, 0,
                 ray_dir_per_source, include_segments, include_rays},
                stream);
        }
        return;
    }
#endif
    constexpr int kBlock = 128;
    if (!scatter) {
        const unsigned int gx = static_cast<unsigned int>(detail::open_polyline_flat_grid(
            static_cast<std::int64_t>(targets.size) * sources.size, kBlock));
        auto run_flat = [&](auto reg_tag) {
            constexpr Regularization R = decltype(reg_tag)::value;
            for (tenuon::core::Index k_base = 0; k_base < n_batch; k_base += detail::kMaxBatchZ) {
                const tenuon::core::Index k_chunk =
                    (n_batch - k_base < detail::kMaxBatchZ) ? (n_batch - k_base) : detail::kMaxBatchZ;
                const dim3 grid(gx, 1U, static_cast<unsigned int>(k_chunk));
                detail::biot_savart_open_polyline_matrix_batch_flat_kernel<Real, R, kBlock>
                    <<<grid, kBlock, 0, stream.native_handle()>>>(
                        k_base, targets, sources, ray_dir, ray_dir_per_source, out,
                        include_segments, include_rays);
            }
        };
        switch (reg) {
            case Regularization::FiniteScully:
                run_flat(std::integral_constant<Regularization, Regularization::FiniteScully>{});
                break;
            case Regularization::Algebraic:
                run_flat(std::integral_constant<Regularization, Regularization::Algebraic>{});
                break;
            case Regularization::Cutoff:
                run_flat(std::integral_constant<Regularization, Regularization::Cutoff>{});
                break;
        }
        TENUON_GPU_CHECK(cudaGetLastError());
        return;
    }
    const tenuon::core::ScratchArena arena(stream.backend());
    tenuon::core::ScratchAllocation<std::int32_t> lists;
    tenuon::core::ScratchAllocation<std::int32_t> cursor;
    std::int32_t* col_ptr = nullptr;
    std::int32_t* col_src = nullptr;
    detail::build_open_polyline_column_lists_cuda(
        sources, out_cols, arena, stream, lists, cursor, col_ptr, col_src);
    const unsigned int gx = static_cast<unsigned int>(detail::open_polyline_flat_grid(
        static_cast<std::int64_t>(targets.size) * out_cols, kBlock));
    auto run_scatter = [&](auto reg_tag) {
        constexpr Regularization R = decltype(reg_tag)::value;
        for (tenuon::core::Index k_base = 0; k_base < n_batch; k_base += detail::kMaxBatchZ) {
            const tenuon::core::Index k_chunk =
                (n_batch - k_base < detail::kMaxBatchZ) ? (n_batch - k_base) : detail::kMaxBatchZ;
            const dim3 grid(gx, 1U, static_cast<unsigned int>(k_chunk));
            detail::biot_savart_open_polyline_matrix_batch_scatter_kernel<Real, R, kBlock>
                <<<grid, kBlock, 0, stream.native_handle()>>>(
                    k_base, targets, sources, ray_dir, ray_dir_per_source, out_cols, out,
                    col_ptr, col_src, include_segments, include_rays);
        }
    };
    switch (reg) {
        case Regularization::FiniteScully:
            run_scatter(std::integral_constant<Regularization, Regularization::FiniteScully>{});
            break;
        case Regularization::Algebraic:
            run_scatter(std::integral_constant<Regularization, Regularization::Algebraic>{});
            break;
        case Regularization::Cutoff:
            run_scatter(std::integral_constant<Regularization, Regularization::Cutoff>{});
            break;
    }
    TENUON_GPU_CHECK(cudaGetLastError());
}

template <typename Real>
void biot_savart_open_polyline_tensor_batch_cuda(
    tenuon::core::Index n_batch,
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    const Real* TENUON_RESTRICT ray_dir,
    bool ray_dir_per_source,
    Real* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_open_polyline_tensor_batch_cuda");
    if (sources.size > 0 && sources.n_verts < 2) {
        throw std::invalid_argument("open polyline sources require n_verts >= 2");
    }
    if (n_batch <= 0 || targets.size <= 0 || sources.size <= 0) {
        return;
    }
    if (include_rays && ray_dir == nullptr) {
        throw std::invalid_argument("ray_dir must be provided when include_rays is true");
    }
#if TENUON_ROCM_DEVICE_COMPILATION
    if (reg == Regularization::FiniteScully && tenuon::core::current_device_is_rdna()) {
        if constexpr (std::is_same_v<Real, double>) {
            detail::launch_batch_path_entries<Real>(
                {targets, nullptr, sources, ray_dir, nullptr, out, n_batch, 0, ray_dir_per_source, include_segments,
                 include_rays},
                stream);
        } else {
            compact::batch_path_entries_compact_rocm<>(
                {targets, nullptr, sources, ray_dir, nullptr, out, nullptr, n_batch, 0, ray_dir_per_source,
                 include_segments, include_rays},
                stream);
        }
        return;
    }
#endif
    constexpr int kBlock = 128;
    const unsigned int gx = static_cast<unsigned int>(detail::open_polyline_flat_grid(
        static_cast<std::int64_t>(targets.size) * sources.size, kBlock));
    auto run_flat = [&](auto reg_tag) {
        constexpr Regularization R = decltype(reg_tag)::value;
        for (tenuon::core::Index k_base = 0; k_base < n_batch; k_base += detail::kMaxBatchZ) {
            const tenuon::core::Index k_chunk =
                (n_batch - k_base < detail::kMaxBatchZ) ? (n_batch - k_base) : detail::kMaxBatchZ;
            const dim3 grid(gx, 1U, static_cast<unsigned int>(k_chunk));
            detail::biot_savart_open_polyline_tensor_batch_flat_kernel<Real, R, kBlock>
                <<<grid, kBlock, 0, stream.native_handle()>>>(
                    k_base, targets, sources, ray_dir, ray_dir_per_source, out,
                    include_segments, include_rays);
        }
    };
    switch (reg) {
        case Regularization::FiniteScully:
            run_flat(std::integral_constant<Regularization, Regularization::FiniteScully>{});
            break;
        case Regularization::Algebraic:
            run_flat(std::integral_constant<Regularization, Regularization::Algebraic>{});
            break;
        case Regularization::Cutoff:
            run_flat(std::integral_constant<Regularization, Regularization::Cutoff>{});
            break;
    }
    TENUON_GPU_CHECK(cudaGetLastError());
}

template <typename Real>
void biot_savart_2d_proj_batch_cuda(
    tenuon::core::Index n_batch,
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    const Real* TENUON_RESTRICT strength_batch,
    const Real* TENUON_RESTRICT axis_batch,
    Real* TENUON_RESTRICT out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_2d_proj_batch_cuda");
    if (n_batch <= 0 || targets.size <= 0) {
        return;
    }
#if TENUON_ROCM_DEVICE_COMPILATION
    if (sources.size > 0 && tenuon::core::current_device_is_rdna()) {
        if constexpr (std::is_same_v<Real, double>) {
            detail::launch_batch_line_sums<Real>({targets, sources, strength_batch, axis_batch, out, n_batch, 0}, stream);
        } else {
            compact::batch_line_sum_compact_rocm<>(
                {targets, sources, strength_batch, axis_batch, out, nullptr, n_batch, 0}, stream);
        }
        return;
    }
#endif
    constexpr int kBlock = 128;
    const unsigned int gx = static_cast<unsigned int>((targets.size + kBlock - 1) / kBlock);
    for (tenuon::core::Index k_base = 0; k_base < n_batch; k_base += detail::kMaxBatchZ) {
        const tenuon::core::Index k_chunk =
            (n_batch - k_base < detail::kMaxBatchZ) ? (n_batch - k_base) : detail::kMaxBatchZ;
        const dim3 grid(gx, 1U, static_cast<unsigned int>(k_chunk));
        detail::biot_savart_2d_proj_batch_kernel<Real, kBlock>
            <<<grid, kBlock, 0, stream.native_handle()>>>(
                k_base, targets, sources, strength_batch, axis_batch, out);
    }
    TENUON_GPU_CHECK(cudaGetLastError());
}
#endif

}  // namespace tenuon::ops
