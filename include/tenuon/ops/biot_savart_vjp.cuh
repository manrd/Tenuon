// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Domain-neutral deterministic reverse-mode vector-Jacobian product (VJP)
// operators for masked multi-segment open-polyline and 2-D projected
// Biot-Savart kernels.
//
// References:
// - J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge
//   University Press, 2001, sections 2.11 and 10.4.
// - M. P. Scully, ASRL TR 178-1, MIT, 1975 (finite-filament regularization).
// - A. Griewank and A. Walther, "Evaluating Derivatives: Principles and
//   Techniques of Algorithmic Differentiation", 2nd ed., SIAM, 2008.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <vector>

#include "tenuon/core/config.hpp"
#include "tenuon/core/cpu_pool.hpp"
#include "tenuon/core/kernel_args.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/scratch_arena.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/ops/biot_savart.cuh"

namespace tenuon::ops {

/// Number of deterministic row blocks for VJP reductions.
/// Depends only on target count `nt` so results are bitwise invariant across thread counts.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Index vjp_row_block_count(
    tenuon::core::Index nt) noexcept {
    if (nt <= 0) {
        return 1;
    }
    const tenuon::core::Index blocks = (nt + 31) / 32;
    return (blocks < 1) ? 1 : ((blocks > 128) ? 128 : blocks);
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Index vjp_block_edge(
    tenuon::core::Index b, tenuon::core::Index nt, tenuon::core::Index nb) noexcept {
    return static_cast<tenuon::core::Index>(
        (static_cast<std::int64_t>(b) * static_cast<std::int64_t>(nt)) /
        static_cast<std::int64_t>(nb));
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real vjp_floor() noexcept {
    if constexpr (sizeof(Real) == 4) {
        return static_cast<Real>(1.0e-30);
    } else {
        return static_cast<Real>(1.0e-300);
    }
}

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool load_flag_any(
    const std::int8_t* f8, const std::int64_t* f64, tenuon::core::Index idx) noexcept {
    if (f8 != nullptr) {
        return f8[idx] != 0;
    }
    if (f64 != nullptr) {
        return f64[idx] != 0;
    }
    return false;
}

/// Target arrays for masked multi-segment open-polyline forward and VJP operators.
template <typename Real>
struct MaskedTargetView {
    const Real* TENUON_RESTRICT pos = nullptr;               // (N_t, 3)
    const Real* TENUON_RESTRICT vec = nullptr;               // (N_t, 3)
    const Real* TENUON_RESTRICT target_rc2 = nullptr;        // (N_t,) or nullptr
    const std::int32_t* TENUON_RESTRICT target_group = nullptr;
    const std::int64_t* TENUON_RESTRICT target_group_i64 = nullptr;
    const std::int32_t* TENUON_RESTRICT target_id = nullptr;
    const std::int64_t* TENUON_RESTRICT target_id_i64 = nullptr;
    const std::int32_t* TENUON_RESTRICT target_edge = nullptr;
    const std::int64_t* TENUON_RESTRICT target_edge_i64 = nullptr;
    bool use_cross_group = false;
    tenuon::core::Index size = 0;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> load_pos(
        tenuon::core::Index i) const noexcept {
        const std::size_t off = static_cast<std::size_t>(i) * 3U;
        return {pos[off + 0U], pos[off + 1U], pos[off + 2U]};
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> load_vec(
        tenuon::core::Index i) const noexcept {
        if (vec == nullptr) {
            return tenuon::core::Vec3<Real>::zero();
        }
        const std::size_t off = static_cast<std::size_t>(i) * 3U;
        return {vec[off + 0U], vec[off + 1U], vec[off + 2U]};
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t load_group(
        tenuon::core::Index i) const noexcept {
        return detail::load_group_id(target_group, target_group_i64, i);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t load_id(
        tenuon::core::Index i) const noexcept {
        return (target_id != nullptr || target_id_i64 != nullptr)
            ? detail::load_group_id(target_id, target_id_i64, i)
            : std::int64_t(-1);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t load_edge(
        tenuon::core::Index i) const noexcept {
        return (target_edge != nullptr || target_edge_i64 != nullptr)
            ? detail::load_group_id(target_edge, target_edge_i64, i)
            : std::int64_t(-1);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool has_group() const noexcept {
        return target_group != nullptr || target_group_i64 != nullptr;
    }
};

/// Source arrays for masked 5-part open-polyline operators (with optional split nodes & chains).
template <typename Real>
struct MaskedPolylineView {
    const Real* TENUON_RESTRICT seg_a = nullptr;             // (N_s, 3)
    const Real* TENUON_RESTRICT seg_b = nullptr;             // (N_s, 3)
    const Real* TENUON_RESTRICT end_a = nullptr;             // (N_s, 3)
    const Real* TENUON_RESTRICT end_b = nullptr;             // (N_s, 3)
    const Real* TENUON_RESTRICT ray_dir = nullptr;           // (N_s, 3)
    const Real* TENUON_RESTRICT src_rc2 = nullptr;           // (N_s,)
    const Real* TENUON_RESTRICT weight = nullptr;            // (N_s,)
    const std::int32_t* TENUON_RESTRICT src_group = nullptr;
    const std::int64_t* TENUON_RESTRICT src_group_i64 = nullptr;
    const std::int32_t* TENUON_RESTRICT src_id = nullptr;
    const std::int64_t* TENUON_RESTRICT src_id_i64 = nullptr;
    const std::int32_t* TENUON_RESTRICT edge_a = nullptr;
    const std::int64_t* TENUON_RESTRICT edge_a_i64 = nullptr;
    const std::int32_t* TENUON_RESTRICT edge_b = nullptr;
    const std::int64_t* TENUON_RESTRICT edge_b_i64 = nullptr;
    const std::int32_t* TENUON_RESTRICT col_index = nullptr;
    const std::int64_t* TENUON_RESTRICT col_index_i64 = nullptr;

    // Optional intermediate split nodes along side segments.
    const Real* TENUON_RESTRICT node_a = nullptr;            // (N_s, 3) or nullptr
    const Real* TENUON_RESTRICT node_b = nullptr;            // (N_s, 3) or nullptr
    const std::int8_t* TENUON_RESTRICT node_flags = nullptr;
    const std::int64_t* TENUON_RESTRICT node_flags_i64 = nullptr;
    const std::int32_t* TENUON_RESTRICT edge_ka = nullptr;
    const std::int64_t* TENUON_RESTRICT edge_ka_i64 = nullptr;
    const std::int32_t* TENUON_RESTRICT edge_kb = nullptr;
    const std::int64_t* TENUON_RESTRICT edge_kb_i64 = nullptr;

    // Optional chain continuation descriptors (side segment continues onto j+1).
    const Real* TENUON_RESTRICT chain_end_a = nullptr;       // (N_s, 3) or nullptr
    const Real* TENUON_RESTRICT chain_end_b = nullptr;       // (N_s, 3) or nullptr
    const std::int8_t* TENUON_RESTRICT chain_next = nullptr;
    const std::int64_t* TENUON_RESTRICT chain_next_i64 = nullptr;

    tenuon::core::Index size = 0;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool has_nodes() const noexcept {
        return node_a != nullptr && node_b != nullptr;
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool has_chain() const noexcept {
        return has_nodes() && chain_end_a != nullptr && chain_end_b != nullptr &&
               (chain_next != nullptr || chain_next_i64 != nullptr);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool has_group() const noexcept {
        return src_group != nullptr || src_group_i64 != nullptr;
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> load_vec3(
        const Real* arr, tenuon::core::Index j) const noexcept {
        const std::size_t off = static_cast<std::size_t>(j) * 3U;
        return {arr[off + 0U], arr[off + 1U], arr[off + 2U]};
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t load_group(
        tenuon::core::Index j) const noexcept {
        return detail::load_group_id(src_group, src_group_i64, j);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t load_id(
        tenuon::core::Index j) const noexcept {
        return (src_id != nullptr || src_id_i64 != nullptr)
            ? detail::load_group_id(src_id, src_id_i64, j)
            : std::int64_t(-2);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t load_edge_a(
        tenuon::core::Index j) const noexcept {
        return (edge_a != nullptr || edge_a_i64 != nullptr)
            ? detail::load_group_id(edge_a, edge_a_i64, j)
            : std::int64_t(-2);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t load_edge_b(
        tenuon::core::Index j) const noexcept {
        return (edge_b != nullptr || edge_b_i64 != nullptr)
            ? detail::load_group_id(edge_b, edge_b_i64, j)
            : std::int64_t(-2);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t load_edge_ka(
        tenuon::core::Index j) const noexcept {
        return (edge_ka != nullptr || edge_ka_i64 != nullptr)
            ? detail::load_group_id(edge_ka, edge_ka_i64, j)
            : std::int64_t(-2);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t load_edge_kb(
        tenuon::core::Index j) const noexcept {
        return (edge_kb != nullptr || edge_kb_i64 != nullptr)
            ? detail::load_group_id(edge_kb, edge_kb_i64, j)
            : std::int64_t(-2);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Index load_col(
        tenuon::core::Index j) const noexcept {
        if (col_index != nullptr) {
            return static_cast<tenuon::core::Index>(col_index[j]);
        }
        if (col_index_i64 != nullptr) {
            return static_cast<tenuon::core::Index>(col_index_i64[j]);
        }
        return j;
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool load_has_node(
        tenuon::core::Index j) const noexcept {
        if (!has_nodes()) {
            return false;
        }
        if (node_flags != nullptr || node_flags_i64 != nullptr) {
            return load_flag_any(node_flags, node_flags_i64, j);
        }
        const auto nk_a = load_vec3(node_a, j);
        const auto ea = load_vec3(end_a, j);
        const auto nk_b = load_vec3(node_b, j);
        const auto eb = load_vec3(end_b, j);
        return (nk_a.x != ea.x || nk_a.y != ea.y || nk_a.z != ea.z ||
                nk_b.x != eb.x || nk_b.y != eb.y || nk_b.z != eb.z);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool load_chain_next(
        tenuon::core::Index j) const noexcept {
        return has_chain() && load_flag_any(chain_next, chain_next_i64, j);
    }
};

/// Output gradient buffers for biot_savart_open_polyline_vjp.
template <typename Real>
struct PolylineVjpOut {
    Real* TENUON_RESTRICT g_targets = nullptr;      // (N_t, 3)
    Real* TENUON_RESTRICT g_vec = nullptr;          // (N_t, 3)
    Real* TENUON_RESTRICT g_target_rc2 = nullptr;   // (N_t,)
    Real* TENUON_RESTRICT g_seg_a = nullptr;        // (N_s, 3)
    Real* TENUON_RESTRICT g_seg_b = nullptr;        // (N_s, 3)
    Real* TENUON_RESTRICT g_end_a = nullptr;        // (N_s, 3)
    Real* TENUON_RESTRICT g_end_b = nullptr;        // (N_s, 3)
    Real* TENUON_RESTRICT g_ray_dir = nullptr;      // (N_s, 3)
    Real* TENUON_RESTRICT g_src_rc2 = nullptr;      // (N_s,)
    Real* TENUON_RESTRICT g_weight = nullptr;       // (N_s,)
    Real* TENUON_RESTRICT g_node_a = nullptr;       // (N_s, 3) or nullptr
    Real* TENUON_RESTRICT g_node_b = nullptr;       // (N_s, 3) or nullptr
    Real* TENUON_RESTRICT g_chain_end_a = nullptr;  // (N_s, 3) or nullptr
    Real* TENUON_RESTRICT g_chain_end_b = nullptr;  // (N_s, 3) or nullptr
};

/// Output gradient buffers for biot_savart_2d_proj_vjp.
template <typename Real>
struct Proj2DVjpOut {
    Real* TENUON_RESTRICT g_targets = nullptr;      // (N_t, 3)
    Real* TENUON_RESTRICT g_normals = nullptr;      // (N_t, 3)
    Real* TENUON_RESTRICT g_target_rc2 = nullptr;   // (N_t,)
    Real* TENUON_RESTRICT g_sources = nullptr;      // (N_s, 3)
    Real* TENUON_RESTRICT g_weight = nullptr;       // (N_s,)
    Real* TENUON_RESTRICT g_src_rc2 = nullptr;      // (N_s,)
    Real* TENUON_RESTRICT g_axis = nullptr;         // (3,)
};

/// FiniteScully segment velocity (with exact interior projection and exterior Scully factor).
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> eval_seg_scully_fwd(
    const tenuon::core::Vec3<Real>& p,
    const tenuon::core::Vec3<Real>& a,
    const tenuon::core::Vec3<Real>& b,
    Real rc2,
    Real floor) noexcept {
    using tenuon::core::cross;
    using tenuon::core::dot;
    using tenuon::core::Math;

    const auto r1 = p - a;
    const auto r2 = p - b;
    const auto r0 = b - a;
    const Real r0sq = dot(r0, r0);
    const Real d1 = dot(r1, r1) + floor;
    const Real d2 = dot(r2, r2) + floor;
    const auto c = segment_cross(r0, r1, d1, r2, d2);
    const Real cr2 = dot(c, c);
    const Real n1 = std::sqrt(d1);
    const Real n2 = std::sqrt(d2);
    const Real dot12 = dot(r1, r2);
    const Real n12 = n1 * n2;
    const Real e = n12 + dot12;
    const Real d01 = dot(r0, r1);
    const Real d02 = dot(r0, r2);
    const bool before = d01 < Real(0);
    const bool after = d02 > Real(0);
    const Real inv_4pi = Math<Real>::inv_4pi();

    Real k = Real(0);
    if (before || after) {
        if (e > floor) {
            const Real dd = before ? d1 : d2;
            k = inv_4pi * ((n1 + n2) / (n12 * e)) * (dd / (dd + rc2));
        }
    } else {
        const Real denom = cr2 + rc2 * r0sq;
        if (denom > floor) {
            Real proj = Real(0);
            if (dot12 > Real(0)) {
                proj = cr2 * (n1 + n2) / (n12 * e);
            } else {
                const auto t1 = r1 / n1;
                const auto t2 = r2 / n2;
                proj = dot(r0, t1 - t2);
            }
            k = inv_4pi * proj / denom;
        }
    }
    return c * k;
}

/// FiniteScully segment forward + reverse-mode VJP in one register-clean pass.
template <typename Real>
TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> eval_seg_scully_vjp(
    tenuon::core::Vec3<Real> p,
    tenuon::core::Vec3<Real> a,
    tenuon::core::Vec3<Real> b,
    Real rc2,
    Real floor,
    tenuon::core::Vec3<Real> u,
    tenuon::core::Vec3<Real>& gP,
    tenuon::core::Vec3<Real>& gA,
    tenuon::core::Vec3<Real>& gB,
    Real& grc2) noexcept {
    using tenuon::core::cross;
    using tenuon::core::dot;
    using tenuon::core::Math;

    const auto r1 = p - a;
    const auto r2 = p - b;
    const auto r0 = b - a;
    const Real r0sq = dot(r0, r0);
    const Real d1 = dot(r1, r1) + floor;
    const Real d2 = dot(r2, r2) + floor;
    const bool use_r1 = (d1 <= d2);
    const auto r_s = use_r1 ? r1 : r2;
    const auto c = cross(r0, r_s);
    const Real cr2 = dot(c, c);
    const Real n1 = std::sqrt(d1);
    const Real n2 = std::sqrt(d2);
    const Real inv_n1 = Real(1) / n1;
    const Real inv_n2 = Real(1) / n2;
    const Real dot12 = dot(r1, r2);
    const Real n12 = n1 * n2;
    const Real e = n12 + dot12;
    const Real sum_n = n1 + n2;
    const bool before = dot(r0, r1) < Real(0);
    const bool after = dot(r0, r2) > Real(0);
    const bool outside = before || after;
    const Real inv_4pi = Math<Real>::inv_4pi();

    Real k = Real(0);
    Real gcr2 = Real(0);
    Real gn1 = Real(0);
    Real gn2 = Real(0);
    Real gdot12 = Real(0);
    Real gD2 = Real(0);
    auto gr0 = tenuon::core::Vec3<Real>::zero();
    auto gr1 = tenuon::core::Vec3<Real>::zero();
    auto gr2 = tenuon::core::Vec3<Real>::zero();

    if (outside) {
        if (e > floor) {
            const Real dd = before ? d1 : d2;
            const Real q = Real(1) / (dd + rc2);
            const Real F = dd * q;
            const Real inv_den = Real(1) / (n12 * e);
            k = inv_4pi * sum_n * inv_den * F;
            const Real gk = dot(u, c);
            const Real gsum = gk * inv_4pi * F * inv_den;
            const Real gG = -gk * k * inv_den;
            const Real gn12 = gG * e + gG * n12;
            gdot12 = gG * n12;
            gn1 = gsum + gn12 * n2;
            gn2 = gsum + gn12 * n1;
            const Real gF = gk * inv_4pi * sum_n * inv_den;
            gD2 = gF * (rc2 * q) * q;
            grc2 -= gF * F * q;
        }
    } else {
        const Real denom = cr2 + rc2 * r0sq;
        if (denom > floor) {
            const Real inv_denom = Real(1) / denom;
            const Real gk = dot(u, c);
            if (dot12 > Real(0)) {
                const Real inv_G = Real(1) / (n12 * e);
                const Real proj = cr2 * sum_n * inv_G;
                k = inv_4pi * proj * inv_denom;
                const Real gproj = gk * inv_4pi * inv_denom;
                const Real gden = -gk * k * inv_denom;
                gcr2 = gden + gproj * sum_n * inv_G;
                grc2 += gden * r0sq;
                const Real gr0sq = gden * rc2;
                const Real gsum = gproj * cr2 * inv_G;
                const Real gG = -gproj * proj * inv_G;
                const Real gn12 = gG * e + gG * n12;
                gdot12 = gG * n12;
                gn1 = gsum + gn12 * n2;
                gn2 = gsum + gn12 * n1;
                gr0 = r0 * (Real(2) * gr0sq);
            } else {
                const auto t1 = r1 * inv_n1;
                const auto t2 = r2 * inv_n2;
                const Real proj = dot(r0, t1 - t2);
                k = inv_4pi * proj * inv_denom;
                const Real gproj = gk * inv_4pi * inv_denom;
                const Real gden = -gk * k * inv_denom;
                gcr2 = gden;
                grc2 += gden * r0sq;
                const Real gr0sq = gden * rc2;
                gr0 = (t1 - t2) * gproj + r0 * (Real(2) * gr0sq);
                const auto gt1 = r0 * gproj;
                gr1 = gt1 * inv_n1;
                gr2 = gt1 * (-inv_n2);
                gn1 = -dot(gt1, t1) * inv_n1;
                gn2 = dot(gt1, t2) * inv_n2;
            }
        }
    }

    const Real s1 = gn1 * inv_n1 + (before ? Real(2) * gD2 : Real(0));
    const Real s2 = gn2 * inv_n2 + ((outside && !before) ? Real(2) * gD2 : Real(0));
    gr1 = gr1 + r2 * gdot12 + r1 * s1;
    gr2 = gr2 + r1 * gdot12 + r2 * s2;
    const auto gc = u * k + c * (Real(2) * gcr2);
    gr0 = gr0 + cross(r_s, gc);
    const auto grs = cross(gc, r0);
    if (use_r1) {
        gr1 = gr1 + grs;
    } else {
        gr2 = gr2 + grs;
    }
    gP = gP + gr1 + gr2;
    gA = gA - gr1 - gr0;
    gB = gB + gr0 - gr2;
    return c * k;
}

/// FiniteScully semi-infinite ray velocity.
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> eval_ray_scully_fwd(
    const tenuon::core::Vec3<Real>& p,
    const tenuon::core::Vec3<Real>& a,
    const tenuon::core::Vec3<Real>& d,
    Real rc2,
    Real floor) noexcept {
    using tenuon::core::cross;
    using tenuon::core::dot;
    using tenuon::core::Math;

    const auto r = p - a;
    const auto c = cross(d, r);
    const Real cr2 = dot(c, c);
    const Real d2 = dot(r, r) + floor;
    const Real rn = std::sqrt(d2);
    const Real dr = dot(d, r);
    const Real inv_4pi = Math<Real>::inv_4pi();

    Real k = Real(0);
    if (dr < Real(0)) {
        const Real e = rn * (rn - dr);
        if (e > floor) {
            k = (inv_4pi / e) * (d2 / (d2 + rc2));
        }
    } else {
        const Real denom = cr2 + rc2;
        if (denom > floor) {
            k = inv_4pi * (Real(1) + dr / rn) / denom;
        }
    }
    return c * k;
}

/// FiniteScully semi-infinite ray forward + reverse-mode VJP.
template <typename Real>
TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> eval_ray_scully_vjp(
    tenuon::core::Vec3<Real> p,
    tenuon::core::Vec3<Real> a,
    tenuon::core::Vec3<Real> d,
    Real rc2,
    Real floor,
    tenuon::core::Vec3<Real> u,
    tenuon::core::Vec3<Real>& gP,
    tenuon::core::Vec3<Real>& gA,
    tenuon::core::Vec3<Real>& gD,
    Real& grc2) noexcept {
    using tenuon::core::cross;
    using tenuon::core::dot;
    using tenuon::core::Math;

    const auto r = p - a;
    const auto c = cross(d, r);
    const Real cr2 = dot(c, c);
    const Real d2 = dot(r, r) + floor;
    const Real rn = std::sqrt(d2);
    const Real inv_rn = Real(1) / rn;
    const Real dr = dot(d, r);
    const Real inv_4pi = Math<Real>::inv_4pi();

    Real k = Real(0);
    Real gcr2 = Real(0);
    Real gdr = Real(0);
    Real grn = Real(0);
    Real gD2 = Real(0);

    if (dr < Real(0)) {
        const Real e = rn * (rn - dr);
        if (e > floor) {
            const Real inv_e = Real(1) / e;
            const Real q = Real(1) / (d2 + rc2);
            const Real F = d2 * q;
            k = inv_4pi * inv_e * F;
            const Real gk = dot(u, c);
            const Real gE = -gk * k * inv_e;
            grn = gE * (Real(2) * rn - dr);
            gdr = -gE * rn;
            const Real gF = gk * inv_4pi * inv_e;
            gD2 = gF * (rc2 * q) * q;
            grc2 -= gF * F * q;
        }
    } else {
        const Real denom = cr2 + rc2;
        if (denom > floor) {
            const Real inv_denom = Real(1) / denom;
            k = inv_4pi * (Real(1) + dr * inv_rn) * inv_denom;
            const Real gk = dot(u, c);
            const Real goc = gk * inv_4pi * inv_denom;
            const Real gden = -gk * k * inv_denom;
            gcr2 = gden;
            grc2 += gden;
            gdr = goc * inv_rn;
            grn = -goc * dr * inv_rn * inv_rn;
        }
    }

    const auto gc = u * k + c * (Real(2) * gcr2);
    const auto gr = r * (grn * inv_rn + Real(2) * gD2) + d * gdr + cross(gc, d);
    const auto gd = r * gdr + cross(r, gc);
    gP = gP + gr;
    gA = gA - gr;
    gD = gD + gd;
    return c * k;
}

/// Helper to add a Vec3<Real> into a raw 3-element source block slot.
template <typename Real>
TENUON_HD TENUON_FORCEINLINE void add_vec3_slot(
    Real* dst, const tenuon::core::Vec3<Real>& v) noexcept {
    dst[0] += v.x;
    dst[1] += v.y;
    dst[2] += v.z;
}

/// Stride (in Real scalars) per source in the deterministic VJP row-block buffer.
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::size_t vjp_src_block_stride(
    bool has_nodes, bool has_chain) noexcept {
    if (has_chain) {
        return 29U;
    }
    if (has_nodes) {
        return 23U;
    }
    return 17U;
}

/// Compute one target row i of the masked open-polyline forward operator.
template <typename Real>
TENUON_HD void eval_masked_forward_row(
    tenuon::core::Index i,
    const MaskedTargetView<Real>& targets,
    const MaskedPolylineView<Real>& source_args,
    bool matrix_mode,
    tenuon::core::Index n_cols,
    Real* TENUON_RESTRICT out_row) noexcept {
    using tenuon::core::dot;
    using tenuon::core::Vec3;

    const Real floor = vjp_floor<Real>();
    const auto p = targets.load_pos(i);
    const auto x_vec = targets.load_vec(i);
    const bool use_cross = targets.use_cross_group && targets.has_group() &&
                           source_args.has_group() && targets.target_rc2 != nullptr;
    const std::int64_t tg = use_cross ? targets.load_group(i) : 0;
    const Real tg_rc2 = use_cross ? targets.target_rc2[i] : Real(0);
    const std::int64_t own = targets.load_id(i);
    const std::int64_t edge = targets.load_edge(i);
    const bool has_nodes = source_args.has_nodes();
    const bool has_chain = source_args.has_chain();

    if (matrix_mode) {
        for (tenuon::core::Index c = 0; c < n_cols; ++c) {
            out_row[c] = Real(0);
        }
    }
    auto v_acc = Vec3<Real>::zero();
    auto next_side = Vec3<Real>::zero();

    const tenuon::core::Index ns = source_args.size;
    for (tenuon::core::Index step = 0; step < ns; ++step) {
        // The view holds more pointers than the scalar registers of a HIP kernel can keep.
        const MaskedPolylineView<Real>& sources = tenuon::core::reload_kernel_argument(source_args);
        const tenuon::core::Index j = has_chain ? (ns - 1 - step) : step;
        const Real rc2 = sources.src_rc2[j] +
                         ((use_cross && tg != sources.load_group(j)) ? tg_rc2 : Real(0));
        const auto a = sources.load_vec3(sources.seg_a, j);
        const auto b = sources.load_vec3(sources.seg_b, j);
        const auto at = sources.load_vec3(sources.end_a, j);
        const auto bt = sources.load_vec3(sources.end_b, j);
        const auto d = sources.load_vec3(sources.ray_dir, j);
        const bool is_node = has_nodes && sources.load_has_node(j);
        const auto ak = is_node ? sources.load_vec3(sources.node_a, j) : at;
        const auto bk = is_node ? sources.load_vec3(sources.node_b, j) : bt;

        auto v_side = Vec3<Real>::zero();
        if (edge != sources.load_edge_a(j)) {
            v_side = v_side + eval_seg_scully_fwd(p, ak, a, rc2, floor);
        }
        if (edge != sources.load_edge_b(j)) {
            v_side = v_side + eval_seg_scully_fwd(p, b, bk, rc2, floor);
        }
        if (is_node) {
            const auto ae = has_chain ? sources.load_vec3(sources.chain_end_a, j) : at;
            const auto be = has_chain ? sources.load_vec3(sources.chain_end_b, j) : bt;
            if (edge != sources.load_edge_ka(j)) {
                v_side = v_side + eval_seg_scully_fwd(p, ae, ak, rc2, floor);
            }
            if (edge != sources.load_edge_kb(j)) {
                v_side = v_side + eval_seg_scully_fwd(p, bk, be, rc2, floor);
            }
        }
        if (has_chain) {
            if (sources.load_chain_next(j)) {
                v_side = v_side + next_side;
            }
            next_side = v_side;
        }

        auto v = v_side;
        if (own != sources.load_id(j)) {
            v = v + eval_seg_scully_fwd(p, a, b, rc2, floor);
        }
        v = v + eval_ray_scully_fwd(p, bt, d, rc2, floor);
        v = v - eval_ray_scully_fwd(p, at, d, rc2, floor);

        const Real w = (sources.weight != nullptr) ? sources.weight[j] : Real(1);
        if (matrix_mode) {
            out_row[sources.load_col(j)] += dot(v, x_vec) * w;
        } else {
            v_acc = v_acc + v * w;
        }
    }
    if (!matrix_mode) {
        out_row[0] = v_acc.x;
        out_row[1] = v_acc.y;
        out_row[2] = v_acc.z;
    }
}

/// Compute one target row i of the masked open-polyline VJP into block buffer `blk`.
/// Uses O(1) registers (two passes when `has_chain` is true) so CUDA has 0 bytes lmem.
template <typename Real>
TENUON_HD void eval_masked_vjp_row(
    tenuon::core::Index i,
    const MaskedTargetView<Real>& targets,
    const MaskedPolylineView<Real>& sources,
    const Real* TENUON_RESTRICT adj_matrix,
    tenuon::core::Index n_cols,
    bool has_adj_matrix,
    Real* TENUON_RESTRICT g_targets,
    Real* TENUON_RESTRICT g_vec,
    Real* TENUON_RESTRICT g_target_rc2,
    Real* TENUON_RESTRICT blk) noexcept {
    using tenuon::core::dot;
    using tenuon::core::Vec3;

    const Real floor = vjp_floor<Real>();
    const auto p = targets.load_pos(i);
    const auto x_vec = targets.load_vec(i);
    const bool use_cross = targets.use_cross_group && targets.has_group() &&
                           sources.has_group() && targets.target_rc2 != nullptr;
    const std::int64_t tg = use_cross ? targets.load_group(i) : 0;
    const Real tg_rc2 = use_cross ? targets.target_rc2[i] : Real(0);
    const std::int64_t own = targets.load_id(i);
    const std::int64_t edge = targets.load_edge(i);
    const bool has_nodes = sources.has_nodes();
    const bool has_chain = sources.has_chain();
    const std::size_t s_stride = vjp_src_block_stride(has_nodes, has_chain);
    const tenuon::core::Index ns = sources.size;
    const Real* adj_row = has_adj_matrix
        ? (adj_matrix + static_cast<std::size_t>(i) * static_cast<std::size_t>(n_cols))
        : nullptr;

    auto gP = Vec3<Real>::zero();
    auto gX = Vec3<Real>::zero();
    Real gtg = Real(0);

    if (!has_chain) {
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const bool other = use_cross && (tg != sources.load_group(j));
            const Real rc2 = sources.src_rc2[j] + (other ? tg_rc2 : Real(0));
            const Real w = (sources.weight != nullptr) ? sources.weight[j] : Real(1);
            const Real wf = has_adj_matrix ? adj_row[sources.load_col(j)] : Real(1);
            const Real cij = wf * w;
            const auto u = x_vec * cij;

            const auto a = sources.load_vec3(sources.seg_a, j);
            const auto b = sources.load_vec3(sources.seg_b, j);
            const auto at = sources.load_vec3(sources.end_a, j);
            const auto bt = sources.load_vec3(sources.end_b, j);
            const auto d = sources.load_vec3(sources.ray_dir, j);
            const bool is_node = has_nodes && sources.load_has_node(j);
            const auto ak = is_node ? sources.load_vec3(sources.node_a, j) : at;
            const auto bk = is_node ? sources.load_vec3(sources.node_b, j) : bt;

            auto ga = Vec3<Real>::zero();
            auto gb = Vec3<Real>::zero();
            auto gat = Vec3<Real>::zero();
            auto gbt = Vec3<Real>::zero();
            auto gd = Vec3<Real>::zero();
            auto gak = Vec3<Real>::zero();
            auto gbk = Vec3<Real>::zero();
            Real grc2 = Real(0);
            auto v = Vec3<Real>::zero();

            if (own != sources.load_id(j)) {
                v = v + eval_seg_scully_vjp(p, a, b, rc2, floor, u, gP, ga, gb, grc2);
            }
            if (edge != sources.load_edge_a(j)) {
                auto g_la_a = Vec3<Real>::zero();
                v = v + eval_seg_scully_vjp(p, ak, a, rc2, floor, u, gP, g_la_a, ga, grc2);
                if (is_node) {
                    gak = gak + g_la_a;
                } else {
                    gat = gat + g_la_a;
                }
            }
            if (edge != sources.load_edge_b(j)) {
                auto g_lb_b = Vec3<Real>::zero();
                v = v + eval_seg_scully_vjp(p, b, bk, rc2, floor, u, gP, gb, g_lb_b, grc2);
                if (is_node) {
                    gbk = gbk + g_lb_b;
                } else {
                    gbt = gbt + g_lb_b;
                }
            }
            if (is_node) {
                if (edge != sources.load_edge_ka(j)) {
                    v = v + eval_seg_scully_vjp(p, at, ak, rc2, floor, u, gP, gat, gak, grc2);
                }
                if (edge != sources.load_edge_kb(j)) {
                    v = v + eval_seg_scully_vjp(p, bk, bt, rc2, floor, u, gP, gbk, gbt, grc2);
                }
            }
            v = v + eval_ray_scully_vjp(p, bt, d, rc2, floor, u, gP, gbt, gd, grc2);
            v = v - eval_ray_scully_vjp(p, at, d, rc2, floor, u * Real(-1), gP, gat, gd, grc2);

            gX = gX + v * cij;
            if (other) {
                gtg += grc2;
            }
            Real* slot = blk + static_cast<std::size_t>(j) * s_stride;
            add_vec3_slot(slot + 0U, ga);
            add_vec3_slot(slot + 3U, gb);
            add_vec3_slot(slot + 6U, gat);
            add_vec3_slot(slot + 9U, gbt);
            add_vec3_slot(slot + 12U, gd);
            slot[15U] += grc2;
            slot[16U] += wf * dot(x_vec, v);
            if (has_nodes) {
                add_vec3_slot(slot + 17U, gak);
                add_vec3_slot(slot + 20U, gbk);
            }
        }
    } else {
        // Chained pass 1 (backward): O(1)-register suffix sum for gX and g_weight.
        auto next_side = Vec3<Real>::zero();
        for (tenuon::core::Index step = 0; step < ns; ++step) {
            const tenuon::core::Index j = ns - 1 - step;
            const bool other = use_cross && (tg != sources.load_group(j));
            const Real rc2 = sources.src_rc2[j] + (other ? tg_rc2 : Real(0));
            const Real w = (sources.weight != nullptr) ? sources.weight[j] : Real(1);
            const Real wf = has_adj_matrix ? adj_row[sources.load_col(j)] : Real(1);
            const Real cij = wf * w;

            const auto a = sources.load_vec3(sources.seg_a, j);
            const auto b = sources.load_vec3(sources.seg_b, j);
            const auto at = sources.load_vec3(sources.end_a, j);
            const auto bt = sources.load_vec3(sources.end_b, j);
            const auto d = sources.load_vec3(sources.ray_dir, j);
            const bool is_node = sources.load_has_node(j);
            const auto ak = is_node ? sources.load_vec3(sources.node_a, j) : at;
            const auto bk = is_node ? sources.load_vec3(sources.node_b, j) : bt;

            auto v_side = Vec3<Real>::zero();
            if (edge != sources.load_edge_a(j)) {
                v_side = v_side + eval_seg_scully_fwd(p, ak, a, rc2, floor);
            }
            if (edge != sources.load_edge_b(j)) {
                v_side = v_side + eval_seg_scully_fwd(p, b, bk, rc2, floor);
            }
            if (is_node) {
                const auto ae = sources.load_vec3(sources.chain_end_a, j);
                const auto be = sources.load_vec3(sources.chain_end_b, j);
                if (edge != sources.load_edge_ka(j)) {
                    v_side = v_side + eval_seg_scully_fwd(p, ae, ak, rc2, floor);
                }
                if (edge != sources.load_edge_kb(j)) {
                    v_side = v_side + eval_seg_scully_fwd(p, bk, be, rc2, floor);
                }
            }
            if (sources.load_chain_next(j)) {
                v_side = v_side + next_side;
            }
            next_side = v_side;

            auto v = v_side;
            if (own != sources.load_id(j)) {
                v = v + eval_seg_scully_fwd(p, a, b, rc2, floor);
            }
            v = v + eval_ray_scully_fwd(p, bt, d, rc2, floor);
            v = v - eval_ray_scully_fwd(p, at, d, rc2, floor);

            gX = gX + v * cij;
            blk[static_cast<std::size_t>(j) * s_stride + 16U] += wf * dot(x_vec, v);
        }

        // Chained pass 2 (forward): O(1)-register prefix sum for adjoint u_side.
        auto prev_u_side = Vec3<Real>::zero();
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const bool other = use_cross && (tg != sources.load_group(j));
            const Real rc2 = sources.src_rc2[j] + (other ? tg_rc2 : Real(0));
            const Real w = (sources.weight != nullptr) ? sources.weight[j] : Real(1);
            const Real wf = has_adj_matrix ? adj_row[sources.load_col(j)] : Real(1);
            const auto u = x_vec * (wf * w);
            const bool cont_from_prev = (j > 0) && sources.load_chain_next(j - 1);
            const auto u_side = cont_from_prev ? (u + prev_u_side) : u;
            prev_u_side = u_side;

            const auto a = sources.load_vec3(sources.seg_a, j);
            const auto b = sources.load_vec3(sources.seg_b, j);
            const auto at = sources.load_vec3(sources.end_a, j);
            const auto bt = sources.load_vec3(sources.end_b, j);
            const auto d = sources.load_vec3(sources.ray_dir, j);
            const bool is_node = sources.load_has_node(j);
            const auto ak = is_node ? sources.load_vec3(sources.node_a, j) : at;
            const auto bk = is_node ? sources.load_vec3(sources.node_b, j) : bt;

            auto ga = Vec3<Real>::zero();
            auto gb = Vec3<Real>::zero();
            auto gat = Vec3<Real>::zero();
            auto gbt = Vec3<Real>::zero();
            auto gd = Vec3<Real>::zero();
            auto gak = Vec3<Real>::zero();
            auto gbk = Vec3<Real>::zero();
            auto gae = Vec3<Real>::zero();
            auto gbe = Vec3<Real>::zero();
            Real grc2 = Real(0);

            if (own != sources.load_id(j)) {
                eval_seg_scully_vjp(p, a, b, rc2, floor, u, gP, ga, gb, grc2);
            }
            if (edge != sources.load_edge_a(j)) {
                auto g_la_a = Vec3<Real>::zero();
                eval_seg_scully_vjp(p, ak, a, rc2, floor, u_side, gP, g_la_a, ga, grc2);
                if (is_node) {
                    gak = gak + g_la_a;
                } else {
                    gat = gat + g_la_a;
                }
            }
            if (edge != sources.load_edge_b(j)) {
                auto g_lb_b = Vec3<Real>::zero();
                eval_seg_scully_vjp(p, b, bk, rc2, floor, u_side, gP, gb, g_lb_b, grc2);
                if (is_node) {
                    gbk = gbk + g_lb_b;
                } else {
                    gbt = gbt + g_lb_b;
                }
            }
            if (is_node) {
                const auto ae = sources.load_vec3(sources.chain_end_a, j);
                const auto be = sources.load_vec3(sources.chain_end_b, j);
                if (edge != sources.load_edge_ka(j)) {
                    eval_seg_scully_vjp(p, ae, ak, rc2, floor, u_side, gP, gae, gak, grc2);
                }
                if (edge != sources.load_edge_kb(j)) {
                    eval_seg_scully_vjp(p, bk, be, rc2, floor, u_side, gP, gbk, gbe, grc2);
                }
            }
            eval_ray_scully_vjp(p, bt, d, rc2, floor, u, gP, gbt, gd, grc2);
            eval_ray_scully_vjp(p, at, d, rc2, floor, u * Real(-1), gP, gat, gd, grc2);

            if (other) {
                gtg += grc2;
            }
            Real* slot = blk + static_cast<std::size_t>(j) * s_stride;
            add_vec3_slot(slot + 0U, ga);
            add_vec3_slot(slot + 3U, gb);
            add_vec3_slot(slot + 6U, gat);
            add_vec3_slot(slot + 9U, gbt);
            add_vec3_slot(slot + 12U, gd);
            slot[15U] += grc2;
            add_vec3_slot(slot + 17U, gak);
            add_vec3_slot(slot + 20U, gbk);
            add_vec3_slot(slot + 23U, gae);
            add_vec3_slot(slot + 26U, gbe);
        }
    }

    const std::size_t t3 = static_cast<std::size_t>(i) * 3U;
    g_targets[t3 + 0U] = gP.x;
    g_targets[t3 + 1U] = gP.y;
    g_targets[t3 + 2U] = gP.z;
    g_vec[t3 + 0U] = gX.x;
    g_vec[t3 + 1U] = gX.y;
    g_vec[t3 + 2U] = gX.z;
    g_target_rc2[i] = gtg;
}

/// Reduce deterministic row-block partial sums for one source j in ascending order 0..nb-1.
template <typename Real>
TENUON_HD void reduce_polyline_vjp_source(
    tenuon::core::Index j,
    tenuon::core::Index ns,
    tenuon::core::Index nb,
    bool has_nodes,
    bool has_chain,
    const Real* TENUON_RESTRICT block_buf,
    PolylineVjpOut<Real>& out) noexcept {
    const std::size_t s_stride = vjp_src_block_stride(has_nodes, has_chain);
    const std::size_t b_stride = static_cast<std::size_t>(ns) * s_stride;
    const std::size_t j_off = static_cast<std::size_t>(j) * s_stride;

    Real a0 = Real(0), a1 = Real(0), a2 = Real(0);
    Real a3 = Real(0), a4 = Real(0), a5 = Real(0);
    Real a6 = Real(0), a7 = Real(0), a8 = Real(0);
    Real a9 = Real(0), a10 = Real(0), a11 = Real(0);
    Real a12 = Real(0), a13 = Real(0), a14 = Real(0);
    Real a15 = Real(0), a16 = Real(0);
    Real a17 = Real(0), a18 = Real(0), a19 = Real(0);
    Real a20 = Real(0), a21 = Real(0), a22 = Real(0);
    Real a23 = Real(0), a24 = Real(0), a25 = Real(0);
    Real a26 = Real(0), a27 = Real(0), a28 = Real(0);

    for (tenuon::core::Index b = 0; b < nb; ++b) {
        const Real* slot = block_buf + static_cast<std::size_t>(b) * b_stride + j_off;
        a0 += slot[0];   a1 += slot[1];   a2 += slot[2];
        a3 += slot[3];   a4 += slot[4];   a5 += slot[5];
        a6 += slot[6];   a7 += slot[7];   a8 += slot[8];
        a9 += slot[9];   a10 += slot[10]; a11 += slot[11];
        a12 += slot[12]; a13 += slot[13]; a14 += slot[14];
        a15 += slot[15]; a16 += slot[16];
        if (has_nodes) {
            a17 += slot[17]; a18 += slot[18]; a19 += slot[19];
            a20 += slot[20]; a21 += slot[21]; a22 += slot[22];
        }
        if (has_chain) {
            a23 += slot[23]; a24 += slot[24]; a25 += slot[25];
            a26 += slot[26]; a27 += slot[27]; a28 += slot[28];
        }
    }

    const std::size_t j3 = static_cast<std::size_t>(j) * 3U;
    out.g_seg_a[j3 + 0U] = a0;    out.g_seg_a[j3 + 1U] = a1;    out.g_seg_a[j3 + 2U] = a2;
    out.g_seg_b[j3 + 0U] = a3;    out.g_seg_b[j3 + 1U] = a4;    out.g_seg_b[j3 + 2U] = a5;
    out.g_end_a[j3 + 0U] = a6;    out.g_end_a[j3 + 1U] = a7;    out.g_end_a[j3 + 2U] = a8;
    out.g_end_b[j3 + 0U] = a9;    out.g_end_b[j3 + 1U] = a10;   out.g_end_b[j3 + 2U] = a11;
    out.g_ray_dir[j3 + 0U] = a12; out.g_ray_dir[j3 + 1U] = a13; out.g_ray_dir[j3 + 2U] = a14;
    out.g_src_rc2[j] = a15;
    out.g_weight[j] = a16;
    if (has_nodes && out.g_node_a != nullptr && out.g_node_b != nullptr) {
        out.g_node_a[j3 + 0U] = a17; out.g_node_a[j3 + 1U] = a18; out.g_node_a[j3 + 2U] = a19;
        out.g_node_b[j3 + 0U] = a20; out.g_node_b[j3 + 1U] = a21; out.g_node_b[j3 + 2U] = a22;
    }
    if (has_chain && out.g_chain_end_a != nullptr && out.g_chain_end_b != nullptr) {
        out.g_chain_end_a[j3 + 0U] = a23; out.g_chain_end_a[j3 + 1U] = a24; out.g_chain_end_a[j3 + 2U] = a25;
        out.g_chain_end_b[j3 + 0U] = a26; out.g_chain_end_b[j3 + 1U] = a27; out.g_chain_end_b[j3 + 2U] = a28;
    }
}

/// Reduce partial sums laid out with 29 slots per source (all gradient kinds),
/// in ascending partial order 0..nb-1.
template <typename Real>
TENUON_HD void reduce_polyline_vjp_source_strided(
    tenuon::core::Index j,
    tenuon::core::Index ns,
    tenuon::core::Index nb,
    bool has_nodes,
    bool has_chain,
    const Real* TENUON_RESTRICT part,
    PolylineVjpOut<Real>& out) noexcept {
    constexpr std::size_t kSlots = 29U;
    Real a[kSlots];
    for (std::size_t q = 0; q < kSlots; ++q) {
        a[q] = Real(0);
    }
    for (tenuon::core::Index b = 0; b < nb; ++b) {
        const Real* slot = part + (static_cast<std::size_t>(b) * static_cast<std::size_t>(ns) +
                                   static_cast<std::size_t>(j)) * kSlots;
        TENUON_UNROLL
        for (std::size_t q = 0; q < kSlots; ++q) {
            a[q] += slot[q];
        }
    }
    const std::size_t j3 = static_cast<std::size_t>(j) * 3U;
    TENUON_UNROLL
    for (std::size_t c = 0; c < 3U; ++c) {
        out.g_seg_a[j3 + c] = a[0U + c];
        out.g_seg_b[j3 + c] = a[3U + c];
        out.g_end_a[j3 + c] = a[6U + c];
        out.g_end_b[j3 + c] = a[9U + c];
        out.g_ray_dir[j3 + c] = a[12U + c];
    }
    out.g_src_rc2[j] = a[15];
    out.g_weight[j] = a[16];
    if (has_nodes && out.g_node_a != nullptr && out.g_node_b != nullptr) {
        TENUON_UNROLL
        for (std::size_t c = 0; c < 3U; ++c) {
            out.g_node_a[j3 + c] = a[17U + c];
            out.g_node_b[j3 + c] = a[20U + c];
        }
    }
    if (has_chain && out.g_chain_end_a != nullptr && out.g_chain_end_b != nullptr) {
        TENUON_UNROLL
        for (std::size_t c = 0; c < 3U; ++c) {
            out.g_chain_end_a[j3 + c] = a[23U + c];
            out.g_chain_end_b[j3 + c] = a[26U + c];
        }
    }
}

/// CPU scalar implementation of masked open-polyline forward evaluation.
template <typename Real>
void biot_savart_open_polyline_masked_forward_cpu(
    MaskedTargetView<Real> targets,
    MaskedPolylineView<Real> sources,
    tenuon::core::Index n_cols,
    bool matrix_mode,
    Real* TENUON_RESTRICT out_matrix,
    Real* TENUON_RESTRICT out_eval,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    if (nt <= 0) {
        return;
    }
    const std::size_t row_stride = matrix_mode ? static_cast<std::size_t>(n_cols) : 3U;
    Real* dst = matrix_mode ? out_matrix : out_eval;
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(sources.size);
    const bool run_par = (num_threads != 1) && (total_pairs >= 512) && (nt >= 2);
    if (run_par) {
        tenuon::core::parallel_for(
            nt,
            num_threads,
            [&](tenuon::core::Index i) {
                eval_masked_forward_row<Real>(
                    i, targets, sources, matrix_mode, n_cols,
                    dst + static_cast<std::size_t>(i) * row_stride);
            },
            tenuon::core::CpuSchedule::Static);
    } else {
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            eval_masked_forward_row<Real>(
                i, targets, sources, matrix_mode, n_cols,
                dst + static_cast<std::size_t>(i) * row_stride);
        }
    }
}

/// CPU scalar implementation of deterministic masked open-polyline VJP.
template <typename Real>
void biot_savart_open_polyline_vjp_cpu(
    MaskedTargetView<Real> targets,
    MaskedPolylineView<Real> sources,
    const Real* TENUON_RESTRICT adj_matrix,
    tenuon::core::Index n_cols,
    bool has_adj_matrix,
    PolylineVjpOut<Real> out,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const bool has_nodes = sources.has_nodes();
    const bool has_chain = sources.has_chain();
    if (nt <= 0 || ns <= 0) {
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            const std::size_t i3 = static_cast<std::size_t>(i) * 3U;
            out.g_targets[i3 + 0U] = Real(0); out.g_targets[i3 + 1U] = Real(0); out.g_targets[i3 + 2U] = Real(0);
            out.g_vec[i3 + 0U] = Real(0);     out.g_vec[i3 + 1U] = Real(0);     out.g_vec[i3 + 2U] = Real(0);
            out.g_target_rc2[i] = Real(0);
        }
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const std::size_t j3 = static_cast<std::size_t>(j) * 3U;
            out.g_seg_a[j3 + 0U] = Real(0); out.g_seg_a[j3 + 1U] = Real(0); out.g_seg_a[j3 + 2U] = Real(0);
            out.g_seg_b[j3 + 0U] = Real(0); out.g_seg_b[j3 + 1U] = Real(0); out.g_seg_b[j3 + 2U] = Real(0);
            out.g_end_a[j3 + 0U] = Real(0); out.g_end_a[j3 + 1U] = Real(0); out.g_end_a[j3 + 2U] = Real(0);
            out.g_end_b[j3 + 0U] = Real(0); out.g_end_b[j3 + 1U] = Real(0); out.g_end_b[j3 + 2U] = Real(0);
            out.g_ray_dir[j3 + 0U] = Real(0); out.g_ray_dir[j3 + 1U] = Real(0); out.g_ray_dir[j3 + 2U] = Real(0);
            out.g_src_rc2[j] = Real(0);
            out.g_weight[j] = Real(0);
            if (has_nodes && out.g_node_a != nullptr && out.g_node_b != nullptr) {
                out.g_node_a[j3 + 0U] = Real(0); out.g_node_a[j3 + 1U] = Real(0); out.g_node_a[j3 + 2U] = Real(0);
                out.g_node_b[j3 + 0U] = Real(0); out.g_node_b[j3 + 1U] = Real(0); out.g_node_b[j3 + 2U] = Real(0);
            }
            if (has_chain && out.g_chain_end_a != nullptr && out.g_chain_end_b != nullptr) {
                out.g_chain_end_a[j3 + 0U] = Real(0); out.g_chain_end_a[j3 + 1U] = Real(0); out.g_chain_end_a[j3 + 2U] = Real(0);
                out.g_chain_end_b[j3 + 0U] = Real(0); out.g_chain_end_b[j3 + 1U] = Real(0); out.g_chain_end_b[j3 + 2U] = Real(0);
            }
        }
        return;
    }

    const tenuon::core::Index nb = vjp_row_block_count(nt);
    const std::size_t s_stride = vjp_src_block_stride(has_nodes, has_chain);
    const std::size_t b_stride = static_cast<std::size_t>(ns) * s_stride;
    std::vector<Real> block_buf(static_cast<std::size_t>(nb) * b_stride, Real(0));

    auto run_block = [&](tenuon::core::Index b) {
        const tenuon::core::Index r0 = vjp_block_edge(b, nt, nb);
        const tenuon::core::Index r1 = vjp_block_edge(b + 1, nt, nb);
        Real* blk = block_buf.data() + static_cast<std::size_t>(b) * b_stride;
        for (tenuon::core::Index i = r0; i < r1; ++i) {
            eval_masked_vjp_row<Real>(
                i, targets, sources, adj_matrix, n_cols, has_adj_matrix,
                out.g_targets, out.g_vec, out.g_target_rc2, blk);
        }
    };

    const std::int64_t total_pairs = static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ns);
    if (num_threads != 1 && total_pairs >= 512 && nb >= 2) {
        tenuon::core::parallel_for(
            nb, num_threads, run_block, tenuon::core::CpuSchedule::Dynamic);
    } else {
        for (tenuon::core::Index b = 0; b < nb; ++b) {
            run_block(b);
        }
    }

    for (tenuon::core::Index j = 0; j < ns; ++j) {
        reduce_polyline_vjp_source<Real>(j, ns, nb, has_nodes, has_chain, block_buf.data(), out);
    }
}

/// CPU scalar implementation of deterministic 2-D projected Biot-Savart VJP.
template <typename Real>
void biot_savart_2d_proj_vjp_cpu(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    const Real* TENUON_RESTRICT adj_out,
    Proj2DVjpOut<Real> out,
    int num_threads = 0) {
    using tenuon::core::cross;
    using tenuon::core::dot;
    using tenuon::core::Math;
    using tenuon::core::Vec3;

    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0 || ns <= 0) {
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            const std::size_t i3 = static_cast<std::size_t>(i) * 3U;
            out.g_targets[i3 + 0U] = Real(0); out.g_targets[i3 + 1U] = Real(0); out.g_targets[i3 + 2U] = Real(0);
            out.g_normals[i3 + 0U] = Real(0); out.g_normals[i3 + 1U] = Real(0); out.g_normals[i3 + 2U] = Real(0);
            out.g_target_rc2[i] = Real(0);
        }
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const std::size_t j3 = static_cast<std::size_t>(j) * 3U;
            out.g_sources[j3 + 0U] = Real(0); out.g_sources[j3 + 1U] = Real(0); out.g_sources[j3 + 2U] = Real(0);
            out.g_weight[j] = Real(0);
            out.g_src_rc2[j] = Real(0);
        }
        out.g_axis[0] = Real(0); out.g_axis[1] = Real(0); out.g_axis[2] = Real(0);
        return;
    }

    const Real inv_2pi = Real(2) * Math<Real>::inv_4pi();
    const bool use_cross = target_core.use_cross_group &&
                           (target_core.target_group != nullptr || target_core.target_group_i64 != nullptr) &&
                           (target_core.target_rc2 != nullptr) &&
                           (sources.src_group != nullptr || sources.src_group_i64 != nullptr);
    const tenuon::core::Index nb = vjp_row_block_count(nt);
    constexpr std::size_t kSrcStride = 5U;  // gp(3), g_weight(1), g_src_rc2(1)
    const std::size_t b_stride = static_cast<std::size_t>(ns) * kSrcStride;
    std::vector<Real> block_buf(static_cast<std::size_t>(nb) * b_stride, Real(0));
    std::vector<Real> block_axis(static_cast<std::size_t>(nb) * 3U, Real(0));

    auto run_block = [&](tenuon::core::Index b) {
        const tenuon::core::Index r0 = vjp_block_edge(b, nt, nb);
        const tenuon::core::Index r1 = vjp_block_edge(b + 1, nt, nb);
        Real* blk = block_buf.data() + static_cast<std::size_t>(b) * b_stride;
        auto gd_blk = Vec3<Real>::zero();
        for (tenuon::core::Index i = r0; i < r1; ++i) {
            const auto t = targets.load(i);
            const std::int64_t tg = use_cross
                ? detail::load_group_id(target_core.target_group, target_core.target_group_i64, i)
                : 0;
            const Real tg_rc2 = use_cross ? target_core.target_rc2[i] : Real(0);
            const Real gw = adj_out[i];
            auto gq = Vec3<Real>::zero();
            auto gqn = Vec3<Real>::zero();
            Real gtg = Real(0);

            for (tenuon::core::Index j = 0; j < ns; ++j) {
                const std::size_t j3 = static_cast<std::size_t>(j) * 3U;
                const Vec3<Real> p = {sources.sources[j3 + 0U], sources.sources[j3 + 1U], sources.sources[j3 + 2U]};
                const Real gamma = sources.strength[j];
                const Real rc2_s = (sources.rc2_src != nullptr) ? sources.rc2_src[j] : sources.scalar_rc2;
                const bool other = use_cross &&
                                   (tg != detail::load_group_id(sources.src_group, sources.src_group_i64, j));
                const Real c2 = rc2_s + (other ? tg_rc2 : Real(0));
                const auto r = t.pos - p;
                const auto v = cross(axis, r);
                const Real denom = dot(r, r) + c2;
                if (!(denom > Real(0))) {
                    continue;
                }
                const Real inv_d = Real(1) / denom;
                const Real k = inv_2pi * gamma * inv_d;
                const Real e = dot(v, t.normal);
                const Real ge = gw * k;
                const Real gk = gw * e;
                const Real gD = -gk * k * inv_d;
                if (other) {
                    gtg += gD;
                }
                gqn = gqn + v * ge;
                const auto gv = t.normal * ge;
                const auto gr = r * (Real(2) * gD) + cross(gv, axis);
                gd_blk = gd_blk + cross(r, gv);
                gq = gq + gr;
                Real* slot = blk + static_cast<std::size_t>(j) * kSrcStride;
                slot[0] -= gr.x;
                slot[1] -= gr.y;
                slot[2] -= gr.z;
                slot[3] += gk * inv_2pi * inv_d;
                slot[4] += gD;
            }
            const std::size_t i3 = static_cast<std::size_t>(i) * 3U;
            out.g_targets[i3 + 0U] = gq.x; out.g_targets[i3 + 1U] = gq.y; out.g_targets[i3 + 2U] = gq.z;
            out.g_normals[i3 + 0U] = gqn.x; out.g_normals[i3 + 1U] = gqn.y; out.g_normals[i3 + 2U] = gqn.z;
            out.g_target_rc2[i] = gtg;
        }
        const std::size_t ba = static_cast<std::size_t>(b) * 3U;
        block_axis[ba + 0U] = gd_blk.x;
        block_axis[ba + 1U] = gd_blk.y;
        block_axis[ba + 2U] = gd_blk.z;
    };

    const std::int64_t total_pairs = static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ns);
    if (num_threads != 1 && total_pairs >= 512 && nb >= 2) {
        tenuon::core::parallel_for(
            nb, num_threads, run_block, tenuon::core::CpuSchedule::Dynamic);
    } else {
        for (tenuon::core::Index b = 0; b < nb; ++b) {
            run_block(b);
        }
    }

    for (tenuon::core::Index j = 0; j < ns; ++j) {
        Real a0 = Real(0), a1 = Real(0), a2 = Real(0), a3 = Real(0), a4 = Real(0);
        const std::size_t j_off = static_cast<std::size_t>(j) * kSrcStride;
        for (tenuon::core::Index b = 0; b < nb; ++b) {
            const Real* slot = block_buf.data() + static_cast<std::size_t>(b) * b_stride + j_off;
            a0 += slot[0]; a1 += slot[1]; a2 += slot[2]; a3 += slot[3]; a4 += slot[4];
        }
        const std::size_t j3 = static_cast<std::size_t>(j) * 3U;
        out.g_sources[j3 + 0U] = a0; out.g_sources[j3 + 1U] = a1; out.g_sources[j3 + 2U] = a2;
        out.g_weight[j] = a3;
        out.g_src_rc2[j] = a4;
    }
    Real d0 = Real(0), d1 = Real(0), d2 = Real(0);
    for (tenuon::core::Index b = 0; b < nb; ++b) {
        const std::size_t ba = static_cast<std::size_t>(b) * 3U;
        d0 += block_axis[ba + 0U];
        d1 += block_axis[ba + 1U];
        d2 += block_axis[ba + 2U];
    }
    out.g_axis[0] = d0;
    out.g_axis[1] = d1;
    out.g_axis[2] = d2;
}

/// Per-target data shared by all pairs of one target in the pair-parallel VJP.
template <typename Real>
struct VjpTargetCtx {
    tenuon::core::Vec3<Real> p;
    tenuon::core::Vec3<Real> x;
    Real tg_rc2;
    std::int64_t tg;
    std::int64_t own;
    std::int64_t edge;
    bool use_cross;
    const Real* adj_row;
};

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE VjpTargetCtx<Real> make_vjp_target_ctx(
    tenuon::core::Index i,
    const MaskedTargetView<Real>& targets,
    const MaskedPolylineView<Real>& sources,
    const Real* TENUON_RESTRICT adj_matrix,
    tenuon::core::Index n_cols,
    bool has_adj_matrix) noexcept {
    VjpTargetCtx<Real> t{};
    t.p = targets.load_pos(i);
    t.x = targets.load_vec(i);
    t.use_cross = targets.use_cross_group && targets.has_group() &&
                  sources.has_group() && targets.target_rc2 != nullptr;
    t.tg = t.use_cross ? targets.load_group(i) : 0;
    t.tg_rc2 = t.use_cross ? targets.target_rc2[i] : Real(0);
    t.own = targets.load_id(i);
    t.edge = targets.load_edge(i);
    t.adj_row = has_adj_matrix
        ? (adj_matrix + static_cast<std::size_t>(i) * static_cast<std::size_t>(n_cols))
        : nullptr;
    return t;
}

/// References to the source-side gradient accumulators of one source. The pair
/// function adds its contribution to them, so the caller can keep them in
/// shared memory (registers stay free for the pair arithmetic).
template <typename Real>
struct VjpSrcGradRef {
    tenuon::core::Vec3<Real>& ga;
    tenuon::core::Vec3<Real>& gb;
    tenuon::core::Vec3<Real>& gat;
    tenuon::core::Vec3<Real>& gbt;
    tenuon::core::Vec3<Real>& gd;
    tenuon::core::Vec3<Real>& gak;
    tenuon::core::Vec3<Real>& gbk;
    tenuon::core::Vec3<Real>& gae;
    tenuon::core::Vec3<Real>& gbe;
    Real& grc2;
    Real& gw;
};

/// Accumulator slots of one source in the order of vjp_src_block_stride:
/// ga, gb, gat, gbt, gd (0..14), grc2 (15), gw (16), gak, gbk (17..22), gae, gbe (23..28).
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE VjpSrcGradRef<Real> vjp_slot_refs(Real* slot) noexcept {
    using V3 = tenuon::core::Vec3<Real>;
    return {*reinterpret_cast<V3*>(slot + 0), *reinterpret_cast<V3*>(slot + 3),
            *reinterpret_cast<V3*>(slot + 6), *reinterpret_cast<V3*>(slot + 9),
            *reinterpret_cast<V3*>(slot + 12), *reinterpret_cast<V3*>(slot + 17),
            *reinterpret_cast<V3*>(slot + 20), *reinterpret_cast<V3*>(slot + 23),
            *reinterpret_cast<V3*>(slot + 26), slot[15], slot[16]};
}

/// Forward velocity of the side legs of source k (no chain continuation).
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> vjp_side_legs_fwd(
    const VjpTargetCtx<Real>& t,
    const MaskedPolylineView<Real>& s,
    tenuon::core::Index k,
    Real floor) noexcept {
    const bool other = t.use_cross && (t.tg != s.load_group(k));
    const Real rc2 = s.src_rc2[k] + (other ? t.tg_rc2 : Real(0));
    const auto a = s.load_vec3(s.seg_a, k);
    const auto b = s.load_vec3(s.seg_b, k);
    const auto at = s.load_vec3(s.end_a, k);
    const auto bt = s.load_vec3(s.end_b, k);
    const bool is_node = s.has_nodes() && s.load_has_node(k);
    const auto ak = is_node ? s.load_vec3(s.node_a, k) : at;
    const auto bk = is_node ? s.load_vec3(s.node_b, k) : bt;
    auto v = tenuon::core::Vec3<Real>::zero();
    if (t.edge != s.load_edge_a(k)) {
        v = v + eval_seg_scully_fwd(t.p, ak, a, rc2, floor);
    }
    if (t.edge != s.load_edge_b(k)) {
        v = v + eval_seg_scully_fwd(t.p, b, bk, rc2, floor);
    }
    if (is_node) {
        const auto ae = s.has_chain() ? s.load_vec3(s.chain_end_a, k) : at;
        const auto be = s.has_chain() ? s.load_vec3(s.chain_end_b, k) : bt;
        if (t.edge != s.load_edge_ka(k)) {
            v = v + eval_seg_scully_fwd(t.p, ae, ak, rc2, floor);
        }
        if (t.edge != s.load_edge_kb(k)) {
            v = v + eval_seg_scully_fwd(t.p, bk, be, rc2, floor);
        }
    }
    return v;
}

/// Forward value and reverse-mode gradients of one (target, source) pair.
/// The arithmetic follows eval_masked_vjp_row. With leg chains, the adjoint of
/// the side legs is the prefix sum of the chain predecessors (walked backward)
/// and the side-leg velocity includes the chain successors (walked forward).
template <typename Real>
TENUON_HD TENUON_FORCEINLINE void vjp_pair(
    const VjpTargetCtx<Real>& t,
    const MaskedPolylineView<Real>& source_args,
    tenuon::core::Index j,
    Real floor,
    tenuon::core::Vec3<Real>& gP,
    tenuon::core::Vec3<Real>& gX,
    Real& gtg,
    VjpSrcGradRef<Real> g) noexcept {
    using tenuon::core::dot;
    using V3 = tenuon::core::Vec3<Real>;
    // The view holds more pointers than the scalar registers of a HIP kernel can keep.
    const MaskedPolylineView<Real>& s = tenuon::core::reload_kernel_argument(source_args);
    const bool has_chain = s.has_chain();
    const bool other = t.use_cross && (t.tg != s.load_group(j));
    const Real rc2 = s.src_rc2[j] + (other ? t.tg_rc2 : Real(0));
    const Real w = (s.weight != nullptr) ? s.weight[j] : Real(1);
    const Real wf = (t.adj_row != nullptr) ? t.adj_row[s.load_col(j)] : Real(1);
    const Real cij = wf * w;
    const V3 u = t.x * cij;
    const auto a = s.load_vec3(s.seg_a, j);
    const auto b = s.load_vec3(s.seg_b, j);
    const auto at = s.load_vec3(s.end_a, j);
    const auto bt = s.load_vec3(s.end_b, j);
    const auto d = s.load_vec3(s.ray_dir, j);
    const bool is_node = s.has_nodes() && s.load_has_node(j);
    const auto ak = is_node ? s.load_vec3(s.node_a, j) : at;
    const auto bk = is_node ? s.load_vec3(s.node_b, j) : bt;

    Real grc2 = Real(0);
    V3 v = V3::zero();
    if (!has_chain) {
        if (t.own != s.load_id(j)) {
            v = v + eval_seg_scully_vjp(t.p, a, b, rc2, floor, u, gP, g.ga, g.gb, grc2);
        }
        if (t.edge != s.load_edge_a(j)) {
            auto g_la_a = V3::zero();
            v = v + eval_seg_scully_vjp(t.p, ak, a, rc2, floor, u, gP, g_la_a, g.ga, grc2);
            if (is_node) {
                g.gak = g.gak + g_la_a;
            } else {
                g.gat = g.gat + g_la_a;
            }
        }
        if (t.edge != s.load_edge_b(j)) {
            auto g_lb_b = V3::zero();
            v = v + eval_seg_scully_vjp(t.p, b, bk, rc2, floor, u, gP, g.gb, g_lb_b, grc2);
            if (is_node) {
                g.gbk = g.gbk + g_lb_b;
            } else {
                g.gbt = g.gbt + g_lb_b;
            }
        }
        if (is_node) {
            if (t.edge != s.load_edge_ka(j)) {
                v = v + eval_seg_scully_vjp(t.p, at, ak, rc2, floor, u, gP, g.gat, g.gak, grc2);
            }
            if (t.edge != s.load_edge_kb(j)) {
                v = v + eval_seg_scully_vjp(t.p, bk, bt, rc2, floor, u, gP, g.gbk, g.gbt, grc2);
            }
        }
        v = v + eval_ray_scully_vjp(t.p, bt, d, rc2, floor, u, gP, g.gbt, g.gd, grc2);
        v = v - eval_ray_scully_vjp(t.p, at, d, rc2, floor, u * Real(-1), gP, g.gat, g.gd, grc2);
    } else {
        V3 u_side = u;
        for (tenuon::core::Index k = j; k > 0 && s.load_chain_next(k - 1);) {
            --k;
            const Real wk = (s.weight != nullptr) ? s.weight[k] : Real(1);
            const Real wfk = (t.adj_row != nullptr) ? t.adj_row[s.load_col(k)] : Real(1);
            u_side = u_side + t.x * (wfk * wk);
        }
        if (t.own != s.load_id(j)) {
            v = v + eval_seg_scully_vjp(t.p, a, b, rc2, floor, u, gP, g.ga, g.gb, grc2);
        }
        V3 v_side = V3::zero();
        if (t.edge != s.load_edge_a(j)) {
            auto g_la_a = V3::zero();
            v_side = v_side + eval_seg_scully_vjp(t.p, ak, a, rc2, floor, u_side, gP, g_la_a, g.ga, grc2);
            if (is_node) {
                g.gak = g.gak + g_la_a;
            } else {
                g.gat = g.gat + g_la_a;
            }
        }
        if (t.edge != s.load_edge_b(j)) {
            auto g_lb_b = V3::zero();
            v_side = v_side + eval_seg_scully_vjp(t.p, b, bk, rc2, floor, u_side, gP, g.gb, g_lb_b, grc2);
            if (is_node) {
                g.gbk = g.gbk + g_lb_b;
            } else {
                g.gbt = g.gbt + g_lb_b;
            }
        }
        if (is_node) {
            const auto ae = s.load_vec3(s.chain_end_a, j);
            const auto be = s.load_vec3(s.chain_end_b, j);
            if (t.edge != s.load_edge_ka(j)) {
                v_side = v_side + eval_seg_scully_vjp(t.p, ae, ak, rc2, floor, u_side, gP, g.gae, g.gak, grc2);
            }
            if (t.edge != s.load_edge_kb(j)) {
                v_side = v_side + eval_seg_scully_vjp(t.p, bk, be, rc2, floor, u_side, gP, g.gbk, g.gbe, grc2);
            }
        }
        for (tenuon::core::Index k = j; s.load_chain_next(k) && k + 1 < s.size;) {
            ++k;
            v_side = v_side + vjp_side_legs_fwd(t, s, k, floor);
        }
        v = v + v_side;
        v = v + eval_ray_scully_vjp(t.p, bt, d, rc2, floor, u, gP, g.gbt, g.gd, grc2);
        v = v - eval_ray_scully_vjp(t.p, at, d, rc2, floor, u * Real(-1), gP, g.gat, g.gd, grc2);
    }
    gX = gX + v * cij;
    if (other) {
        gtg += grc2;
    }
    g.grc2 += grc2;
    g.gw += wf * dot(t.x, v);
}

#if TENUON_GPU_DEVICE_COMPILATION

namespace detail {

/// Arguments of the masked forward kernel (see kernel_args.hpp).
template <typename Real>
struct MaskedForwardArgs {
    MaskedTargetView<Real> targets;
    MaskedPolylineView<Real> sources;
    tenuon::core::Index n_cols;
    bool matrix_mode;
    Real* out_row_base;
};

template <typename Real>
__global__ void biot_savart_masked_forward_kernel(MaskedForwardArgs<Real> by_value) {
    const MaskedForwardArgs<Real>& args = tenuon::core::kernel_argument_block(by_value);
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= args.targets.size) {
        return;
    }
    const std::size_t row_stride = args.matrix_mode ? static_cast<std::size_t>(args.n_cols) : 3U;
    eval_masked_forward_row<Real>(
        i, args.targets, args.sources, args.matrix_mode, args.n_cols,
        args.out_row_base + static_cast<std::size_t>(i) * row_stride);
}

template <typename Real>
__global__ void zero_buffer_kernel(Real* TENUON_RESTRICT buf, std::size_t count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        buf[idx] = Real(0);
    }
}

template <typename Real>
__global__ void biot_savart_masked_vjp_blocks_kernel(
    MaskedTargetView<Real> targets,
    MaskedPolylineView<Real> sources,
    const Real* TENUON_RESTRICT adj_matrix,
    tenuon::core::Index n_cols,
    bool has_adj_matrix,
    tenuon::core::Index nb,
    Real* TENUON_RESTRICT g_targets,
    Real* TENUON_RESTRICT g_vec,
    Real* TENUON_RESTRICT g_target_rc2,
    Real* TENUON_RESTRICT block_buf) {
    const tenuon::core::Index b = static_cast<tenuon::core::Index>(blockIdx.x);
    if (b >= nb) {
        return;
    }
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index r0 = vjp_block_edge(b, nt, nb);
    const tenuon::core::Index r1 = vjp_block_edge(b + 1, nt, nb);
    const std::size_t s_stride = vjp_src_block_stride(sources.has_nodes(), sources.has_chain());
    Real* blk = block_buf + static_cast<std::size_t>(b) * static_cast<std::size_t>(ns) * s_stride;
    for (tenuon::core::Index i = r0; i < r1; ++i) {
        eval_masked_vjp_row<Real>(
            i, targets, sources, adj_matrix, n_cols, has_adj_matrix,
            g_targets, g_vec, g_target_rc2, blk);
    }
}

/// Pair-parallel VJP, target side: LANES threads share the sources of one
/// target and combine their partial sums in lane order (deterministic).
template <typename Real, int BLOCK, int LANES>
__global__ void __launch_bounds__(BLOCK) vjp_target_pass_kernel(
    MaskedTargetView<Real> targets,
    MaskedPolylineView<Real> sources,
    const Real* TENUON_RESTRICT adj_matrix,
    tenuon::core::Index n_cols,
    bool has_adj_matrix,
    Real* TENUON_RESTRICT g_targets,
    Real* TENUON_RESTRICT g_vec,
    Real* TENUON_RESTRICT g_target_rc2) {
    constexpr int kGroups = BLOCK / LANES;
    __shared__ Real sh[kGroups][LANES][7];
    const int group = static_cast<int>(threadIdx.x) / LANES;
    const int lane = static_cast<int>(threadIdx.x) % LANES;
    const tenuon::core::Index i = static_cast<tenuon::core::Index>(blockIdx.x) * kGroups + group;
    const bool valid = (i < targets.size);
    auto gP = tenuon::core::Vec3<Real>::zero();
    auto gX = tenuon::core::Vec3<Real>::zero();
    Real gtg = Real(0);
    if (valid) {
        const auto t = make_vjp_target_ctx(i, targets, sources, adj_matrix, n_cols, has_adj_matrix);
        const Real floor = vjp_floor<Real>();
        Real dummy[29];
        for (tenuon::core::Index j = lane; j < sources.size; j += LANES) {
            vjp_pair(t, sources, j, floor, gP, gX, gtg, vjp_slot_refs(dummy));
        }
    }
    sh[group][lane][0] = gP.x;
    sh[group][lane][1] = gP.y;
    sh[group][lane][2] = gP.z;
    sh[group][lane][3] = gX.x;
    sh[group][lane][4] = gX.y;
    sh[group][lane][5] = gX.z;
    sh[group][lane][6] = gtg;
    __syncthreads();
    if (valid && lane < 7) {
        Real acc = sh[group][0][lane];
        for (int q = 1; q < LANES; ++q) {
            acc += sh[group][q][lane];
        }
        const std::size_t i3 = static_cast<std::size_t>(i) * 3U;
        if (lane < 3) {
            g_targets[i3 + static_cast<std::size_t>(lane)] = acc;
        } else if (lane < 6) {
            g_vec[i3 + static_cast<std::size_t>(lane - 3)] = acc;
        } else {
            g_target_rc2[i] = acc;
        }
    }
}

/// Pair-parallel VJP, source side: LANES threads share the targets of one
/// source. Each lane accumulates its partial gradient in shared memory; the
/// lane partials are combined in lane order (deterministic).
template <typename Real, int BLOCK, int LANES>
__global__ void __launch_bounds__(BLOCK, 1) vjp_source_pass_kernel(
    MaskedTargetView<Real> targets,
    MaskedPolylineView<Real> sources,
    const Real* TENUON_RESTRICT adj_matrix,
    tenuon::core::Index n_cols,
    bool has_adj_matrix,
    PolylineVjpOut<Real> out) {
    constexpr int kGroups = BLOCK / LANES;
    constexpr int kSlots = 29;
    __shared__ Real sh[kGroups][LANES][kSlots];
    const int group = static_cast<int>(threadIdx.x) / LANES;
    const int lane = static_cast<int>(threadIdx.x) % LANES;
    const tenuon::core::Index j = static_cast<tenuon::core::Index>(blockIdx.x) * kGroups + group;
    const bool valid = (j < sources.size);
    Real* acc = sh[group][lane];
    for (int q = 0; q < kSlots; ++q) {
        acc[q] = Real(0);
    }
    if (valid) {
        const Real floor = vjp_floor<Real>();
        for (tenuon::core::Index i = lane; i < targets.size; i += LANES) {
            const auto t = make_vjp_target_ctx(i, targets, sources, adj_matrix, n_cols, has_adj_matrix);
            auto gP = tenuon::core::Vec3<Real>::zero();
            auto gX = tenuon::core::Vec3<Real>::zero();
            Real gtg = Real(0);
            vjp_pair(t, sources, j, floor, gP, gX, gtg, vjp_slot_refs(acc));
        }
    }
    __syncthreads();
    if (valid && lane < kSlots) {
        Real total = sh[group][0][lane];
        for (int q = 1; q < LANES; ++q) {
            total += sh[group][q][lane];
        }
        const std::size_t j3 = static_cast<std::size_t>(j) * 3U;
        const int c = lane;
        Real* dst = nullptr;
        std::size_t off = 0U;
        if (c < 15) {
            switch (c / 3) {
                case 0: dst = out.g_seg_a; break;
                case 1: dst = out.g_seg_b; break;
                case 2: dst = out.g_end_a; break;
                case 3: dst = out.g_end_b; break;
                default: dst = out.g_ray_dir; break;
            }
            off = j3 + static_cast<std::size_t>(c % 3);
        } else if (c == 15) {
            dst = out.g_src_rc2;
            off = static_cast<std::size_t>(j);
        } else if (c == 16) {
            dst = out.g_weight;
            off = static_cast<std::size_t>(j);
        } else if (c < 23) {
            dst = (c < 20) ? out.g_node_a : out.g_node_b;
            off = j3 + static_cast<std::size_t>((c - 17) % 3);
            if (!sources.has_nodes()) {
                dst = nullptr;
            }
        } else {
            dst = (c < 26) ? out.g_chain_end_a : out.g_chain_end_b;
            off = j3 + static_cast<std::size_t>((c - 23) % 3);
            if (!sources.has_chain()) {
                dst = nullptr;
            }
        }
        if (dst != nullptr) {
            dst[off] = total;
        }
    }
}

/// Deterministic block sum of NV values per thread: warp shuffle trees in a
/// fixed order, then the warp results in warp order. Thread 0 receives totals.
template <typename Real, int BLOCK, int NV>
__device__ __forceinline__ void vjp_block_sum(Real (&v)[NV], Real (*sh)[NV]) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    TENUON_UNROLL
    for (int q = 0; q < NV; ++q) {
        Real x = v[q];
        for (int off = 16; off > 0; off >>= 1) {
            x += tenuon_shfl_down(x, off);
        }
        v[q] = x;
    }
    if (lane == 0) {
        TENUON_UNROLL
        for (int q = 0; q < NV; ++q) {
            sh[warp][q] = v[q];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        TENUON_UNROLL
        for (int q = 0; q < NV; ++q) {
            Real x = sh[0][q];
            for (int w = 1; w < BLOCK / 32; ++w) {
                x += sh[w][q];
            }
            v[q] = x;
        }
    }
    __syncthreads();
}

/// Arguments of the tiled VJP kernel (see kernel_args.hpp).
template <typename Real>
struct TiledVjpArgs {
    MaskedTargetView<Real> targets;
    MaskedPolylineView<Real> sources;
    const Real* adj_matrix;
    tenuon::core::Index n_cols;
    bool has_adj_matrix;
    tenuon::core::Index slice;
    Real* tgt_part;
    Real* src_part;
};

/// Single-pass tiled VJP: block (sx, ty) evaluates every pair of source tile sx
/// (one source per thread) and target slice ty (targets in ascending order).
/// Source gradients accumulate per thread in shared memory and go to
/// src_part[ty][j]; target gradients are block-summed per target and go to
/// tgt_part[sx][i]. Each partial slot is written by exactly one block.
template <typename Real, int BLOCK>
__global__ void __launch_bounds__(BLOCK, 1) vjp_tiled_kernel(TiledVjpArgs<Real> by_value) {
    const TiledVjpArgs<Real>& args = tenuon::core::kernel_argument_block(by_value);
    const tenuon::core::Index slice = args.slice;
    constexpr int kSlots = 29;
    __shared__ Real sh_acc[BLOCK][kSlots];
    __shared__ Real sh_red[BLOCK / 32][7];
    const tenuon::core::Index nt = args.targets.size;
    const tenuon::core::Index ns = args.sources.size;
    const tenuon::core::Index sx = blockIdx.x;
    const tenuon::core::Index ty = blockIdx.y;
    const tenuon::core::Index j = sx * BLOCK + static_cast<tenuon::core::Index>(threadIdx.x);
    const bool valid_j = (j < ns);
    Real* acc = sh_acc[threadIdx.x];
    for (int q = 0; q < kSlots; ++q) {
        acc[q] = Real(0);
    }
    const tenuon::core::Index i0 = ty * slice;
    const tenuon::core::Index i1 = (i0 + slice < nt) ? (i0 + slice) : nt;
    const Real floor = vjp_floor<Real>();
    for (tenuon::core::Index i = i0; i < i1; ++i) {
        const MaskedTargetView<Real>& targets = tenuon::core::reload_on_wide_waves(args.targets);
        const MaskedPolylineView<Real>& sources = tenuon::core::reload_on_wide_waves(args.sources);
        const auto t = make_vjp_target_ctx(
            i, targets, sources, args.adj_matrix, args.n_cols, args.has_adj_matrix);
        auto gP = tenuon::core::Vec3<Real>::zero();
        auto gX = tenuon::core::Vec3<Real>::zero();
        Real gtg = Real(0);
        if (valid_j) {
            vjp_pair(t, sources, j, floor, gP, gX, gtg, vjp_slot_refs(acc));
        }
        Real v[7] = {gP.x, gP.y, gP.z, gX.x, gX.y, gX.z, gtg};
        vjp_block_sum<Real, BLOCK, 7>(v, sh_red);
        if (threadIdx.x == 0) {
            Real* dst = args.tgt_part + (static_cast<std::size_t>(sx) * static_cast<std::size_t>(nt) +
                                    static_cast<std::size_t>(i)) * 7U;
            TENUON_UNROLL
            for (int q = 0; q < 7; ++q) {
                dst[q] = v[q];
            }
        }
    }
    if (valid_j) {
        Real* dst = args.src_part + (static_cast<std::size_t>(ty) * static_cast<std::size_t>(ns) +
                                static_cast<std::size_t>(j)) * kSlots;
        for (int q = 0; q < kSlots; ++q) {
            dst[q] = acc[q];
        }
    }
}

/// Sum the target partials of every source tile in tile order.
template <typename Real>
__global__ void vjp_target_finish_kernel(
    tenuon::core::Index nt, tenuon::core::Index n_tiles, const Real* TENUON_RESTRICT tgt_part,
    Real* TENUON_RESTRICT g_targets, Real* TENUON_RESTRICT g_vec, Real* TENUON_RESTRICT g_target_rc2) {
    const tenuon::core::Index i = static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= nt) {
        return;
    }
    Real a[7] = {Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0)};
    for (tenuon::core::Index b = 0; b < n_tiles; ++b) {
        const Real* src = tgt_part + (static_cast<std::size_t>(b) * static_cast<std::size_t>(nt) +
                                      static_cast<std::size_t>(i)) * 7U;
        TENUON_UNROLL
        for (int q = 0; q < 7; ++q) {
            a[q] += src[q];
        }
    }
    const std::size_t i3 = static_cast<std::size_t>(i) * 3U;
    g_targets[i3 + 0U] = a[0]; g_targets[i3 + 1U] = a[1]; g_targets[i3 + 2U] = a[2];
    g_vec[i3 + 0U] = a[3]; g_vec[i3 + 1U] = a[4]; g_vec[i3 + 2U] = a[5];
    g_target_rc2[i] = a[6];
}

/// Sum the source partials of every target slice in slice order (reuses the
/// row-block reduction of the CPU reference layout).
template <typename Real>
__global__ void vjp_source_finish_kernel(
    tenuon::core::Index ns, tenuon::core::Index n_slices, bool has_nodes, bool has_chain,
    const Real* TENUON_RESTRICT src_part, PolylineVjpOut<Real> out) {
    const tenuon::core::Index j = static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= ns) {
        return;
    }
    reduce_polyline_vjp_source_strided<Real>(j, ns, n_slices, has_nodes, has_chain, src_part, out);
}

template <typename Real>
__global__ void biot_savart_masked_vjp_reduce_kernel(
    tenuon::core::Index ns,
    tenuon::core::Index nb,
    bool has_nodes,
    bool has_chain,
    const Real* TENUON_RESTRICT block_buf,
    PolylineVjpOut<Real> out) {
    const tenuon::core::Index j =
        static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= ns) {
        return;
    }
    reduce_polyline_vjp_source<Real>(j, ns, nb, has_nodes, has_chain, block_buf, out);
}

template <typename Real>
__global__ void biot_savart_2d_proj_vjp_blocks_kernel(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    const Real* TENUON_RESTRICT adj_out,
    tenuon::core::Index nb,
    Real* TENUON_RESTRICT g_targets,
    Real* TENUON_RESTRICT g_normals,
    Real* TENUON_RESTRICT g_target_rc2,
    Real* TENUON_RESTRICT block_buf,
    Real* TENUON_RESTRICT block_axis) {
    using tenuon::core::cross;
    using tenuon::core::dot;
    using tenuon::core::Math;
    using tenuon::core::Vec3;

    const tenuon::core::Index b = static_cast<tenuon::core::Index>(blockIdx.x);
    if (b >= nb) {
        return;
    }
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index r0 = vjp_block_edge(b, nt, nb);
    const tenuon::core::Index r1 = vjp_block_edge(b + 1, nt, nb);
    const Real inv_2pi = Real(2) * Math<Real>::inv_4pi();
    const bool use_cross = target_core.use_cross_group &&
                           (target_core.target_group != nullptr || target_core.target_group_i64 != nullptr) &&
                           (target_core.target_rc2 != nullptr) &&
                           (sources.src_group != nullptr || sources.src_group_i64 != nullptr);
    constexpr std::size_t kSrcStride = 5U;
    Real* blk = block_buf + static_cast<std::size_t>(b) * static_cast<std::size_t>(ns) * kSrcStride;
    auto gd_blk = Vec3<Real>::zero();

    for (tenuon::core::Index i = r0; i < r1; ++i) {
        const auto t = targets.load(i);
        const std::int64_t tg = use_cross
            ? load_group_id(target_core.target_group, target_core.target_group_i64, i)
            : 0;
        const Real tg_rc2 = use_cross ? target_core.target_rc2[i] : Real(0);
        const Real gw = adj_out[i];
        auto gq = Vec3<Real>::zero();
        auto gqn = Vec3<Real>::zero();
        Real gtg = Real(0);

        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const std::size_t j3 = static_cast<std::size_t>(j) * 3U;
            const Vec3<Real> p = {sources.sources[j3 + 0U], sources.sources[j3 + 1U], sources.sources[j3 + 2U]};
            const Real gamma = sources.strength[j];
            const Real rc2_s = (sources.rc2_src != nullptr) ? sources.rc2_src[j] : sources.scalar_rc2;
            const bool other = use_cross &&
                               (tg != load_group_id(sources.src_group, sources.src_group_i64, j));
            const Real c2 = rc2_s + (other ? tg_rc2 : Real(0));
            const auto r = t.pos - p;
            const auto v = cross(axis, r);
            const Real denom = dot(r, r) + c2;
            if (!(denom > Real(0))) {
                continue;
            }
            const Real inv_d = Real(1) / denom;
            const Real k = inv_2pi * gamma * inv_d;
            const Real e = dot(v, t.normal);
            const Real ge = gw * k;
            const Real gk = gw * e;
            const Real gD = -gk * k * inv_d;
            if (other) {
                gtg += gD;
            }
            gqn = gqn + v * ge;
            const auto gv = t.normal * ge;
            const auto gr = r * (Real(2) * gD) + cross(gv, axis);
            gd_blk = gd_blk + cross(r, gv);
            gq = gq + gr;
            Real* slot = blk + static_cast<std::size_t>(j) * kSrcStride;
            slot[0] -= gr.x;
            slot[1] -= gr.y;
            slot[2] -= gr.z;
            slot[3] += gk * inv_2pi * inv_d;
            slot[4] += gD;
        }
        const std::size_t i3 = static_cast<std::size_t>(i) * 3U;
        g_targets[i3 + 0U] = gq.x; g_targets[i3 + 1U] = gq.y; g_targets[i3 + 2U] = gq.z;
        g_normals[i3 + 0U] = gqn.x; g_normals[i3 + 1U] = gqn.y; g_normals[i3 + 2U] = gqn.z;
        g_target_rc2[i] = gtg;
    }
    const std::size_t ba = static_cast<std::size_t>(b) * 3U;
    block_axis[ba + 0U] = gd_blk.x;
    block_axis[ba + 1U] = gd_blk.y;
    block_axis[ba + 2U] = gd_blk.z;
}

/// One (target, source) pair of the projected 2D VJP. Returns the gradient
/// parts of the pair; the arithmetic follows biot_savart_2d_proj_vjp_blocks_kernel.
template <typename Real>
struct Proj2DPairGrad {
    tenuon::core::Vec3<Real> gr;   // d/d target (minus d/d source)
    tenuon::core::Vec3<Real> gqn;  // d/d normal
    tenuon::core::Vec3<Real> gd;   // d/d axis
    Real gD;                       // d/d core (target or source)
    Real gw;                       // d/d strength
};

template <typename Real>
[[nodiscard]] __device__ __forceinline__ Proj2DPairGrad<Real> proj2d_vjp_pair(
    const OrientedTarget<Real>& t, Real tg_rc2, std::int64_t tg, bool use_cross,
    const Line2DSourceView<Real>& sources, tenuon::core::Index j,
    tenuon::core::Vec3<Real> axis, Real gw_in, bool& other) {
    using tenuon::core::cross;
    using tenuon::core::dot;
    const Real inv_2pi = Real(2) * tenuon::core::Math<Real>::inv_4pi();
    const std::size_t j3 = static_cast<std::size_t>(j) * 3U;
    const tenuon::core::Vec3<Real> p = {sources.sources[j3 + 0U], sources.sources[j3 + 1U], sources.sources[j3 + 2U]};
    const Real gamma = sources.strength[j];
    const Real rc2_s = (sources.rc2_src != nullptr) ? sources.rc2_src[j] : sources.scalar_rc2;
    other = use_cross && (tg != load_group_id(sources.src_group, sources.src_group_i64, j));
    const Real c2 = rc2_s + (other ? tg_rc2 : Real(0));
    const auto r = t.pos - p;
    const auto v = cross(axis, r);
    const Real denom = dot(r, r) + c2;
    Proj2DPairGrad<Real> g{};
    if (!(denom > Real(0))) {
        return g;
    }
    const Real inv_d = Real(1) / denom;
    const Real k = inv_2pi * gamma * inv_d;
    const Real e = dot(v, t.normal);
    const Real ge = gw_in * k;
    const Real gk = gw_in * e;
    g.gD = -gk * k * inv_d;
    g.gqn = v * ge;
    const auto gv = t.normal * ge;
    g.gr = r * (Real(2) * g.gD) + cross(gv, axis);
    g.gd = cross(r, gv);
    g.gw = gk * inv_2pi * inv_d;
    return g;
}

/// Projected 2D VJP, target side: LANES threads share the sources of one
/// target. Writes the target gradients and one axis partial per target.
template <typename Real, int BLOCK, int LANES>
__global__ void __launch_bounds__(BLOCK) proj2d_vjp_target_kernel(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    const Real* TENUON_RESTRICT adj_out,
    Real* TENUON_RESTRICT g_targets,
    Real* TENUON_RESTRICT g_normals,
    Real* TENUON_RESTRICT g_target_rc2,
    Real* TENUON_RESTRICT axis_part) {
    constexpr int kGroups = BLOCK / LANES;
    __shared__ Real sh[kGroups][LANES][10];
    const int group = static_cast<int>(threadIdx.x) / LANES;
    const int lane = static_cast<int>(threadIdx.x) % LANES;
    const tenuon::core::Index i = static_cast<tenuon::core::Index>(blockIdx.x) * kGroups + group;
    const bool valid = (i < targets.size);
    const bool use_cross = target_core.use_cross_group &&
                           (target_core.target_group != nullptr || target_core.target_group_i64 != nullptr) &&
                           (target_core.target_rc2 != nullptr) &&
                           (sources.src_group != nullptr || sources.src_group_i64 != nullptr);
    Real acc[10] = {Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0)};
    if (valid) {
        const auto t = targets.load(i);
        const std::int64_t tg = use_cross
            ? load_group_id(target_core.target_group, target_core.target_group_i64, i) : 0;
        const Real tg_rc2 = use_cross ? target_core.target_rc2[i] : Real(0);
        const Real gw = adj_out[i];
        for (tenuon::core::Index j = lane; j < sources.size; j += LANES) {
            bool other = false;
            const auto g = proj2d_vjp_pair(t, tg_rc2, tg, use_cross, sources, j, axis, gw, other);
            acc[0] += g.gr.x; acc[1] += g.gr.y; acc[2] += g.gr.z;
            acc[3] += g.gqn.x; acc[4] += g.gqn.y; acc[5] += g.gqn.z;
            if (other) {
                acc[6] += g.gD;
            }
            acc[7] += g.gd.x; acc[8] += g.gd.y; acc[9] += g.gd.z;
        }
    }
    TENUON_UNROLL
    for (int q = 0; q < 10; ++q) {
        sh[group][lane][q] = acc[q];
    }
    __syncthreads();
    if (valid && lane < 10) {
        Real total = sh[group][0][lane];
        for (int q = 1; q < LANES; ++q) {
            total += sh[group][q][lane];
        }
        const std::size_t i3 = static_cast<std::size_t>(i) * 3U;
        if (lane < 3) {
            g_targets[i3 + static_cast<std::size_t>(lane)] = total;
        } else if (lane < 6) {
            g_normals[i3 + static_cast<std::size_t>(lane - 3)] = total;
        } else if (lane == 6) {
            g_target_rc2[i] = total;
        } else {
            axis_part[i3 + static_cast<std::size_t>(lane - 7)] = total;
        }
    }
}

/// Projected 2D VJP, source side: LANES threads share the targets of one source.
template <typename Real, int BLOCK, int LANES>
__global__ void __launch_bounds__(BLOCK) proj2d_vjp_source_kernel(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    const Real* TENUON_RESTRICT adj_out,
    Proj2DVjpOut<Real> out) {
    constexpr int kGroups = BLOCK / LANES;
    __shared__ Real sh[kGroups][LANES][5];
    const int group = static_cast<int>(threadIdx.x) / LANES;
    const int lane = static_cast<int>(threadIdx.x) % LANES;
    const tenuon::core::Index j = static_cast<tenuon::core::Index>(blockIdx.x) * kGroups + group;
    const bool valid = (j < sources.size);
    const bool use_cross = target_core.use_cross_group &&
                           (target_core.target_group != nullptr || target_core.target_group_i64 != nullptr) &&
                           (target_core.target_rc2 != nullptr) &&
                           (sources.src_group != nullptr || sources.src_group_i64 != nullptr);
    Real acc[5] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
    if (valid) {
        for (tenuon::core::Index i = lane; i < targets.size; i += LANES) {
            const auto t = targets.load(i);
            const std::int64_t tg = use_cross
                ? load_group_id(target_core.target_group, target_core.target_group_i64, i) : 0;
            const Real tg_rc2 = use_cross ? target_core.target_rc2[i] : Real(0);
            bool other = false;
            const auto g = proj2d_vjp_pair(t, tg_rc2, tg, use_cross, sources, j, axis, adj_out[i], other);
            acc[0] -= g.gr.x; acc[1] -= g.gr.y; acc[2] -= g.gr.z;
            acc[3] += g.gw;
            acc[4] += g.gD;
        }
    }
    TENUON_UNROLL
    for (int q = 0; q < 5; ++q) {
        sh[group][lane][q] = acc[q];
    }
    __syncthreads();
    if (valid && lane < 5) {
        Real total = sh[group][0][lane];
        for (int q = 1; q < LANES; ++q) {
            total += sh[group][q][lane];
        }
        const std::size_t j3 = static_cast<std::size_t>(j) * 3U;
        if (lane < 3) {
            out.g_sources[j3 + static_cast<std::size_t>(lane)] = total;
        } else if (lane == 3) {
            out.g_weight[j] = total;
        } else {
            out.g_src_rc2[j] = total;
        }
    }
}

/// Single-pass tiled projected 2D VJP: block (sx, ty) evaluates every pair of
/// source tile sx and target slice ty. Target values (10: target, normal, core,
/// axis parts) go to tgt_part[sx][i]; source values (5) go to src_part[ty][j].
template <typename Real, int BLOCK, int SPT>
__global__ void __launch_bounds__(BLOCK) proj2d_vjp_tiled_kernel(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    const Real* TENUON_RESTRICT adj_out,
    tenuon::core::Index slice,
    Real* TENUON_RESTRICT tgt_part,
    Real* TENUON_RESTRICT src_part) {
    __shared__ Real sh_red[BLOCK / 32][10];
    __shared__ Real sh_src[BLOCK * SPT][5];
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index sx = blockIdx.x;
    const tenuon::core::Index ty = blockIdx.y;
    const tenuon::core::Index j0 = sx * (BLOCK * SPT);
    const bool use_cross = target_core.use_cross_group &&
                           (target_core.target_group != nullptr || target_core.target_group_i64 != nullptr) &&
                           (target_core.target_rc2 != nullptr) &&
                           (sources.src_group != nullptr || sources.src_group_i64 != nullptr);
    for (int q = static_cast<int>(threadIdx.x); q < BLOCK * SPT; q += BLOCK) {
        TENUON_UNROLL
        for (int c = 0; c < 5; ++c) {
            sh_src[q][c] = Real(0);
        }
    }
    const tenuon::core::Index i0 = ty * slice;
    const tenuon::core::Index i1 = (i0 + slice < nt) ? (i0 + slice) : nt;
    for (tenuon::core::Index i = i0; i < i1; ++i) {
        const auto t = targets.load(i);
        const std::int64_t tg = use_cross
            ? load_group_id(target_core.target_group, target_core.target_group_i64, i) : 0;
        const Real tg_rc2 = use_cross ? target_core.target_rc2[i] : Real(0);
        const Real gw_i = adj_out[i];
        Real v[10] = {Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0)};
        for (int r = 0; r < SPT; ++r) {
            const int local = r * BLOCK + static_cast<int>(threadIdx.x);
            const tenuon::core::Index j = j0 + local;
            if (j < ns) {
                bool other = false;
                const auto g = proj2d_vjp_pair(t, tg_rc2, tg, use_cross, sources, j, axis, gw_i, other);
                v[0] += g.gr.x; v[1] += g.gr.y; v[2] += g.gr.z;
                v[3] += g.gqn.x; v[4] += g.gqn.y; v[5] += g.gqn.z;
                v[6] += other ? g.gD : Real(0);
                v[7] += g.gd.x; v[8] += g.gd.y; v[9] += g.gd.z;
                Real* acc = sh_src[local];
                acc[0] -= g.gr.x; acc[1] -= g.gr.y; acc[2] -= g.gr.z;
                acc[3] += g.gw;
                acc[4] += g.gD;
            }
        }
        vjp_block_sum<Real, BLOCK, 10>(v, sh_red);
        if (threadIdx.x == 0) {
            Real* dst = tgt_part + (static_cast<std::size_t>(sx) * static_cast<std::size_t>(nt) +
                                    static_cast<std::size_t>(i)) * 10U;
            TENUON_UNROLL
            for (int q = 0; q < 10; ++q) {
                dst[q] = v[q];
            }
        }
    }
    for (int q = static_cast<int>(threadIdx.x); q < BLOCK * SPT; q += BLOCK) {
        const tenuon::core::Index j = j0 + q;
        if (j < ns) {
            Real* dst = src_part + (static_cast<std::size_t>(ty) * static_cast<std::size_t>(ns) +
                                    static_cast<std::size_t>(j)) * 5U;
            TENUON_UNROLL
            for (int c = 0; c < 5; ++c) {
                dst[c] = sh_src[q][c];
            }
        }
    }
}

/// Finish the projected 2D VJP: target sums over tiles, source sums over slices,
/// and the axis partial of each target (summed later in a fixed order).
template <typename Real>
__global__ void proj2d_vjp_finish_kernel(
    tenuon::core::Index nt, tenuon::core::Index ns, tenuon::core::Index n_tiles, tenuon::core::Index n_slices,
    const Real* TENUON_RESTRICT tgt_part, const Real* TENUON_RESTRICT src_part,
    Proj2DVjpOut<Real> out, Real* TENUON_RESTRICT axis_part) {
    const tenuon::core::Index k = static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (k < nt) {
        Real a[10] = {Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0)};
        for (tenuon::core::Index b = 0; b < n_tiles; ++b) {
            const Real* src = tgt_part + (static_cast<std::size_t>(b) * static_cast<std::size_t>(nt) +
                                          static_cast<std::size_t>(k)) * 10U;
            TENUON_UNROLL
            for (int q = 0; q < 10; ++q) {
                a[q] += src[q];
            }
        }
        const std::size_t k3 = static_cast<std::size_t>(k) * 3U;
        out.g_targets[k3 + 0U] = a[0]; out.g_targets[k3 + 1U] = a[1]; out.g_targets[k3 + 2U] = a[2];
        out.g_normals[k3 + 0U] = a[3]; out.g_normals[k3 + 1U] = a[4]; out.g_normals[k3 + 2U] = a[5];
        out.g_target_rc2[k] = a[6];
        axis_part[k3 + 0U] = a[7]; axis_part[k3 + 1U] = a[8]; axis_part[k3 + 2U] = a[9];
    }
    if (k < ns) {
        Real a[5] = {Real(0), Real(0), Real(0), Real(0), Real(0)};
        for (tenuon::core::Index b = 0; b < n_slices; ++b) {
            const Real* src = src_part + (static_cast<std::size_t>(b) * static_cast<std::size_t>(ns) +
                                          static_cast<std::size_t>(k)) * 5U;
            TENUON_UNROLL
            for (int q = 0; q < 5; ++q) {
                a[q] += src[q];
            }
        }
        const std::size_t k3 = static_cast<std::size_t>(k) * 3U;
        out.g_sources[k3 + 0U] = a[0]; out.g_sources[k3 + 1U] = a[1]; out.g_sources[k3 + 2U] = a[2];
        out.g_weight[k] = a[3];
        out.g_src_rc2[k] = a[4];
    }
}

/// Sum the per-target axis partials in a fixed order (one block, fixed tree).
template <typename Real, int BLOCK>
__global__ void __launch_bounds__(BLOCK) proj2d_axis_sum_kernel(
    tenuon::core::Index nt, const Real* TENUON_RESTRICT axis_part, Real* TENUON_RESTRICT g_axis) {
    __shared__ Real sh[3][BLOCK];
    Real a0 = Real(0), a1 = Real(0), a2 = Real(0);
    for (tenuon::core::Index i = threadIdx.x; i < nt; i += BLOCK) {
        const std::size_t i3 = static_cast<std::size_t>(i) * 3U;
        a0 += axis_part[i3 + 0U];
        a1 += axis_part[i3 + 1U];
        a2 += axis_part[i3 + 2U];
    }
    sh[0][threadIdx.x] = a0;
    sh[1][threadIdx.x] = a1;
    sh[2][threadIdx.x] = a2;
    __syncthreads();
    for (int off = BLOCK / 2; off > 0; off >>= 1) {
        if (static_cast<int>(threadIdx.x) < off) {
            sh[0][threadIdx.x] += sh[0][threadIdx.x + off];
            sh[1][threadIdx.x] += sh[1][threadIdx.x + off];
            sh[2][threadIdx.x] += sh[2][threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x < 3) {
        g_axis[threadIdx.x] = sh[threadIdx.x][0];
    }
}

template <typename Real>
__global__ void biot_savart_2d_proj_vjp_reduce_kernel(
    tenuon::core::Index ns,
    tenuon::core::Index nb,
    const Real* TENUON_RESTRICT block_buf,
    const Real* TENUON_RESTRICT block_axis,
    Proj2DVjpOut<Real> out) {
    constexpr std::size_t kSrcStride = 5U;
    const tenuon::core::Index j =
        static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j < ns) {
        const std::size_t b_stride = static_cast<std::size_t>(ns) * kSrcStride;
        const std::size_t j_off = static_cast<std::size_t>(j) * kSrcStride;
        Real a0 = Real(0), a1 = Real(0), a2 = Real(0), a3 = Real(0), a4 = Real(0);
        for (tenuon::core::Index b = 0; b < nb; ++b) {
            const Real* slot = block_buf + static_cast<std::size_t>(b) * b_stride + j_off;
            a0 += slot[0]; a1 += slot[1]; a2 += slot[2]; a3 += slot[3]; a4 += slot[4];
        }
        const std::size_t j3 = static_cast<std::size_t>(j) * 3U;
        out.g_sources[j3 + 0U] = a0; out.g_sources[j3 + 1U] = a1; out.g_sources[j3 + 2U] = a2;
        out.g_weight[j] = a3;
        out.g_src_rc2[j] = a4;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        Real d0 = Real(0), d1 = Real(0), d2 = Real(0);
        for (tenuon::core::Index b = 0; b < nb; ++b) {
            const std::size_t ba = static_cast<std::size_t>(b) * 3U;
            d0 += block_axis[ba + 0U];
            d1 += block_axis[ba + 1U];
            d2 += block_axis[ba + 2U];
        }
        out.g_axis[0] = d0;
        out.g_axis[1] = d1;
        out.g_axis[2] = d2;
    }
}

}  // namespace detail
}  // namespace tenuon::ops

#include "tenuon/ops/biot_savart_2d_vjp_rocm.cuh"
#include "tenuon/ops/biot_savart_vjp_rocm.cuh"

namespace tenuon::ops {
namespace detail {

/// Write zeros to gradients with `count` rows of `width` values. The sums have no term when there
/// is no target or no source.
template <typename Real>
void clear_gradients(
    std::initializer_list<Real*> gradients,
    tenuon::core::Index count,
    int width,
    const tenuon::core::Stream& stream) {
    const std::size_t bytes = count > 0 ? static_cast<std::size_t>(count) * static_cast<std::size_t>(width) * sizeof(Real) : 0U;
    for (Real* g : gradients) {
        if (g != nullptr && bytes != 0U) {
            TENUON_GPU_CHECK(cudaMemsetAsync(g, 0, bytes, stream.native_handle()));
        }
    }
}

}  // namespace detail

template <typename Real>
void biot_savart_open_polyline_masked_forward_cuda(
    MaskedTargetView<Real> targets,
    MaskedPolylineView<Real> sources,
    tenuon::core::Index n_cols,
    bool matrix_mode,
    Real* TENUON_RESTRICT out_matrix,
    Real* TENUON_RESTRICT out_eval,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_open_polyline_masked_forward_cuda");
    if (targets.size <= 0) {
        return;
    }
    const auto cs = stream.native_handle();
    constexpr int kBlock = 128;
    const int grid = static_cast<int>((targets.size + kBlock - 1) / kBlock);
    detail::biot_savart_masked_forward_kernel<Real><<<grid, kBlock, 0, cs>>>(
        detail::MaskedForwardArgs<Real>{targets, sources, n_cols, matrix_mode, matrix_mode ? out_matrix : out_eval});
    TENUON_GPU_CHECK(cudaGetLastError());
}

template <typename Real>
void biot_savart_open_polyline_vjp_cuda(
    MaskedTargetView<Real> targets,
    MaskedPolylineView<Real> sources,
    const Real* TENUON_RESTRICT adj_matrix,
    tenuon::core::Index n_cols,
    bool has_adj_matrix,
    PolylineVjpOut<Real> out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_open_polyline_vjp_cuda");
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0 || ns <= 0) {
        detail::clear_gradients<Real>({out.g_targets, out.g_vec}, nt, 3, stream);
        detail::clear_gradients<Real>({out.g_target_rc2}, nt, 1, stream);
        detail::clear_gradients<Real>({out.g_seg_a, out.g_seg_b, out.g_end_a, out.g_end_b, out.g_ray_dir,
                                       out.g_node_a, out.g_node_b, out.g_chain_end_a, out.g_chain_end_b}, ns, 3, stream);
        detail::clear_gradients<Real>({out.g_src_rc2, out.g_weight}, ns, 1, stream);
        return;
    }
#if TENUON_ROCM_DEVICE_COMPILATION
    if (tenuon::core::current_device_is_rdna()) {
        detail::launch_vjp_compact<Real>(targets, sources, adj_matrix, n_cols, has_adj_matrix, out, stream);
        return;
    }
#endif
    const auto cs = stream.native_handle();
    // Single pass over source tiles (one source per thread) and target slices.
    // The slice count fills the device and stays bounded, so the partial
    // buffers are O(N). All sums run in a fixed order (deterministic).
    constexpr int kBlock = 128;
    const std::int64_t sm_count = tenuon::core::current_device_sm_count();
    const std::int64_t n_tiles = (static_cast<std::int64_t>(ns) + kBlock - 1) / kBlock;
    std::int64_t n_slices = (4 * sm_count + n_tiles - 1) / n_tiles;
    n_slices = n_slices < 1 ? 1 : (n_slices > nt ? static_cast<std::int64_t>(nt) : n_slices);
    n_slices = n_slices > 65535 ? 65535 : n_slices;
    const std::int64_t slice = (static_cast<std::int64_t>(nt) + n_slices - 1) / n_slices;
    n_slices = (static_cast<std::int64_t>(nt) + slice - 1) / slice;
    tenuon::core::ScratchArena arena(stream.backend());
    auto tgt_part = arena.allocate<Real>(static_cast<std::size_t>(n_tiles) * static_cast<std::size_t>(nt) * 7U, stream);
    auto src_part = arena.allocate<Real>(static_cast<std::size_t>(n_slices) * static_cast<std::size_t>(ns) * 29U, stream);
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(n_slices));
    const detail::TiledVjpArgs<Real> args{targets, sources, adj_matrix, n_cols, has_adj_matrix,
                                          static_cast<tenuon::core::Index>(slice), tgt_part.data(), src_part.data()};
    detail::vjp_tiled_kernel<Real, kBlock><<<grid, kBlock, 0, cs>>>(args);
    TENUON_GPU_CHECK(cudaGetLastError());
    detail::vjp_target_finish_kernel<Real><<<static_cast<int>((nt + 127) / 128), 128, 0, cs>>>(
        nt, static_cast<tenuon::core::Index>(n_tiles), tgt_part.data(), out.g_targets, out.g_vec, out.g_target_rc2);
    TENUON_GPU_CHECK(cudaGetLastError());
    detail::vjp_source_finish_kernel<Real><<<static_cast<int>((ns + 127) / 128), 128, 0, cs>>>(
        ns, static_cast<tenuon::core::Index>(n_slices), sources.has_nodes(), sources.has_chain(),
        src_part.data(), out);
    TENUON_GPU_CHECK(cudaGetLastError());
}

template <typename Real>
void biot_savart_2d_proj_vjp_cuda(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    const Real* TENUON_RESTRICT adj_out,
    Proj2DVjpOut<Real> out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_2d_proj_vjp_cuda");
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0 || ns <= 0) {
        detail::clear_gradients<Real>({out.g_targets, out.g_normals}, nt, 3, stream);
        detail::clear_gradients<Real>({out.g_target_rc2}, nt, 1, stream);
        detail::clear_gradients<Real>({out.g_sources}, ns, 3, stream);
        detail::clear_gradients<Real>({out.g_weight, out.g_src_rc2}, ns, 1, stream);
        detail::clear_gradients<Real>({out.g_axis}, 1, 3, stream);
        return;
    }
#if TENUON_ROCM_DEVICE_COMPILATION
    if (tenuon::core::current_device_is_rdna()) {
        detail::launch_proj2d_vjp_ring<Real>(targets, sources, axis, target_core, adj_out, out, stream);
        return;
    }
#endif
    const auto cs = stream.native_handle();
    // Single pass over source tiles and target slices, then fixed-order sums.
    constexpr int kBlock = 128;
    constexpr int kSpt = 8;
    const std::int64_t sm_count = tenuon::core::current_device_sm_count();
    const std::int64_t n_tiles = (static_cast<std::int64_t>(ns) + kBlock * kSpt - 1) / (kBlock * kSpt);
    std::int64_t n_slices = (4 * sm_count + n_tiles - 1) / n_tiles;
    n_slices = n_slices < 1 ? 1 : (n_slices > nt ? static_cast<std::int64_t>(nt) : n_slices);
    n_slices = n_slices > 65535 ? 65535 : n_slices;
    const std::int64_t slice = (static_cast<std::int64_t>(nt) + n_slices - 1) / n_slices;
    n_slices = (static_cast<std::int64_t>(nt) + slice - 1) / slice;
    tenuon::core::ScratchArena arena(stream.backend());
    auto axis_part = arena.allocate<Real>(static_cast<std::size_t>(nt) * 3U, stream);
    auto tgt_part = arena.allocate<Real>(static_cast<std::size_t>(n_tiles) * static_cast<std::size_t>(nt) * 10U, stream);
    auto src_part = arena.allocate<Real>(static_cast<std::size_t>(n_slices) * static_cast<std::size_t>(ns) * 5U, stream);
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(n_slices));
    detail::proj2d_vjp_tiled_kernel<Real, kBlock, kSpt><<<grid, kBlock, 0, cs>>>(
        targets, sources, axis, target_core, adj_out, static_cast<tenuon::core::Index>(slice),
        tgt_part.data(), src_part.data());
    TENUON_GPU_CHECK(cudaGetLastError());
    const tenuon::core::Index nmax = nt > ns ? nt : ns;
    detail::proj2d_vjp_finish_kernel<Real><<<static_cast<int>((nmax + 127) / 128), 128, 0, cs>>>(
        nt, ns, static_cast<tenuon::core::Index>(n_tiles), static_cast<tenuon::core::Index>(n_slices),
        tgt_part.data(), src_part.data(), out, axis_part.data());
    TENUON_GPU_CHECK(cudaGetLastError());
    detail::proj2d_axis_sum_kernel<Real, 256><<<1, 256, 0, cs>>>(nt, axis_part.data(), out.g_axis);
    TENUON_GPU_CHECK(cudaGetLastError());
}

#endif  // TENUON_GPU_DEVICE_COMPILATION

}  // namespace tenuon::ops
