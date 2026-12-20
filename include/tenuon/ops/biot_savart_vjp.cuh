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
#include <stdexcept>
#include <vector>

#include "tenuon/core/config.hpp"
#include "tenuon/core/cpu_pool.hpp"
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
    const auto c = cross(r1, r2);
    const Real cr2 = dot(c, c);
    const Real r0sq = dot(r0, r0);
    const Real d1 = dot(r1, r1) + floor;
    const Real d2 = dot(r2, r2) + floor;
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
    const tenuon::core::Vec3<Real>& p,
    const tenuon::core::Vec3<Real>& a,
    const tenuon::core::Vec3<Real>& b,
    Real rc2,
    Real floor,
    const tenuon::core::Vec3<Real>& u,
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
    const auto c = cross(r1, r2);
    const Real cr2 = dot(c, c);
    const Real r0sq = dot(r0, r0);
    const Real d1 = dot(r1, r1) + floor;
    const Real d2 = dot(r2, r2) + floor;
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
    gr1 = gr1 + cross(r2, gc);
    gr2 = gr2 + cross(gc, r1);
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
    const tenuon::core::Vec3<Real>& p,
    const tenuon::core::Vec3<Real>& a,
    const tenuon::core::Vec3<Real>& d,
    Real rc2,
    Real floor,
    const tenuon::core::Vec3<Real>& u,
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
    const MaskedPolylineView<Real>& sources,
    bool matrix_mode,
    tenuon::core::Index n_cols,
    Real* TENUON_RESTRICT out_row) noexcept {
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

    if (matrix_mode) {
        for (tenuon::core::Index c = 0; c < n_cols; ++c) {
            out_row[c] = Real(0);
        }
    }
    auto v_acc = Vec3<Real>::zero();
    auto next_side = Vec3<Real>::zero();

    const tenuon::core::Index ns = sources.size;
    for (tenuon::core::Index step = 0; step < ns; ++step) {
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

            const auto zero3 = Vec3<Real>::zero();
            eval_seg_scully_vjp(
                p, a, b, rc2, floor, (own != sources.load_id(j)) ? u : zero3,
                gP, ga, gb, grc2);
            {
                auto g_la_a = Vec3<Real>::zero();
                eval_seg_scully_vjp(
                    p, ak, a, rc2, floor, (edge != sources.load_edge_a(j)) ? u_side : zero3,
                    gP, g_la_a, ga, grc2);
                if (is_node) {
                    gak = gak + g_la_a;
                } else {
                    gat = gat + g_la_a;
                }
            }
            {
                auto g_lb_b = Vec3<Real>::zero();
                eval_seg_scully_vjp(
                    p, b, bk, rc2, floor, (edge != sources.load_edge_b(j)) ? u_side : zero3,
                    gP, gb, g_lb_b, grc2);
                if (is_node) {
                    gbk = gbk + g_lb_b;
                } else {
                    gbt = gbt + g_lb_b;
                }
            }
            if (is_node) {
                const auto ae = sources.load_vec3(sources.chain_end_a, j);
                const auto be = sources.load_vec3(sources.chain_end_b, j);
                eval_seg_scully_vjp(
                    p, ae, ak, rc2, floor, (edge != sources.load_edge_ka(j)) ? u_side : zero3,
                    gP, gae, gak, grc2);
                eval_seg_scully_vjp(
                    p, bk, be, rc2, floor, (edge != sources.load_edge_kb(j)) ? u_side : zero3,
                    gP, gbk, gbe, grc2);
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

#if TENUON_CUDA_DEVICE_COMPILATION

namespace detail {

template <typename Real>
__global__ void biot_savart_masked_forward_kernel(
    MaskedTargetView<Real> targets,
    MaskedPolylineView<Real> sources,
    tenuon::core::Index n_cols,
    bool matrix_mode,
    Real* TENUON_RESTRICT out_row_base) {
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= targets.size) {
        return;
    }
    const std::size_t row_stride = matrix_mode ? static_cast<std::size_t>(n_cols) : 3U;
    eval_masked_forward_row<Real>(
        i, targets, sources, matrix_mode, n_cols,
        out_row_base + static_cast<std::size_t>(i) * row_stride);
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

template <typename Real>
void biot_savart_open_polyline_masked_forward_cuda(
    MaskedTargetView<Real> targets,
    MaskedPolylineView<Real> sources,
    tenuon::core::Index n_cols,
    bool matrix_mode,
    Real* TENUON_RESTRICT out_matrix,
    Real* TENUON_RESTRICT out_eval,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_cuda_stream(stream, "biot_savart_open_polyline_masked_forward_cuda");
    if (targets.size <= 0) {
        return;
    }
    const auto cs = stream.native_handle();
    constexpr int kBlock = 128;
    const int grid = static_cast<int>((targets.size + kBlock - 1) / kBlock);
    detail::biot_savart_masked_forward_kernel<Real><<<grid, kBlock, 0, cs>>>(
        targets, sources, n_cols, matrix_mode, matrix_mode ? out_matrix : out_eval);
    TENUON_CUDA_CHECK(cudaGetLastError());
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
    tenuon::core::require_cuda_stream(stream, "biot_savart_open_polyline_vjp_cuda");
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0 || ns <= 0) {
        return;
    }
    const auto cs = stream.native_handle();
    const tenuon::core::Index nb = vjp_row_block_count(nt);
    const bool has_nodes = sources.has_nodes();
    const bool has_chain = sources.has_chain();
    const std::size_t s_stride = vjp_src_block_stride(has_nodes, has_chain);
    const std::size_t buf_count =
        static_cast<std::size_t>(nb) * static_cast<std::size_t>(ns) * s_stride;
    tenuon::core::ScratchArena arena(tenuon::core::Backend::Cuda);
    auto block_buf = arena.allocate<Real>(buf_count, stream);

    constexpr int kZeroBlock = 256;
    const int zgrid = static_cast<int>((buf_count + kZeroBlock - 1) / kZeroBlock);
    detail::zero_buffer_kernel<Real><<<zgrid, kZeroBlock, 0, cs>>>(block_buf.data(), buf_count);
    TENUON_CUDA_CHECK(cudaGetLastError());

    detail::biot_savart_masked_vjp_blocks_kernel<Real><<<static_cast<int>(nb), 1, 0, cs>>>(
        targets, sources, adj_matrix, n_cols, has_adj_matrix, nb,
        out.g_targets, out.g_vec, out.g_target_rc2, block_buf.data());
    TENUON_CUDA_CHECK(cudaGetLastError());

    constexpr int kRedBlock = 128;
    const int rgrid = static_cast<int>((ns + kRedBlock - 1) / kRedBlock);
    detail::biot_savart_masked_vjp_reduce_kernel<Real><<<rgrid, kRedBlock, 0, cs>>>(
        ns, nb, has_nodes, has_chain, block_buf.data(), out);
    TENUON_CUDA_CHECK(cudaGetLastError());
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
    tenuon::core::require_cuda_stream(stream, "biot_savart_2d_proj_vjp_cuda");
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0 || ns <= 0) {
        return;
    }
    const auto cs = stream.native_handle();
    const tenuon::core::Index nb = vjp_row_block_count(nt);
    constexpr std::size_t kSrcStride = 5U;
    const std::size_t buf_count =
        static_cast<std::size_t>(nb) * static_cast<std::size_t>(ns) * kSrcStride;
    const std::size_t axis_count = static_cast<std::size_t>(nb) * 3U;
    tenuon::core::ScratchArena arena(tenuon::core::Backend::Cuda);
    auto block_buf = arena.allocate<Real>(buf_count, stream);
    auto block_axis = arena.allocate<Real>(axis_count, stream);

    constexpr int kZeroBlock = 256;
    const int zgrid = static_cast<int>((buf_count + kZeroBlock - 1) / kZeroBlock);
    detail::zero_buffer_kernel<Real><<<zgrid, kZeroBlock, 0, cs>>>(block_buf.data(), buf_count);
    TENUON_CUDA_CHECK(cudaGetLastError());

    detail::biot_savart_2d_proj_vjp_blocks_kernel<Real><<<static_cast<int>(nb), 1, 0, cs>>>(
        targets, sources, axis, target_core, adj_out, nb,
        out.g_targets, out.g_normals, out.g_target_rc2, block_buf.data(), block_axis.data());
    TENUON_CUDA_CHECK(cudaGetLastError());

    constexpr int kRedBlock = 128;
    const int rgrid = static_cast<int>((ns + kRedBlock - 1) / kRedBlock);
    detail::biot_savart_2d_proj_vjp_reduce_kernel<Real><<<rgrid, kRedBlock, 0, cs>>>(
        ns, nb, block_buf.data(), block_axis.data(), out);
    TENUON_CUDA_CHECK(cudaGetLastError());
}

#endif  // TENUON_CUDA_DEVICE_COMPILATION

}  // namespace tenuon::ops
