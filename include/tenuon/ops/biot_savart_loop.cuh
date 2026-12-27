// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Domain-neutral Biot-Savart operators for closed 4-corner piecewise-linear loops
// (with optional intermediate side-edge polyline nodes) and curved polyline minus
// semi-infinite ray difference paths.
//
// References:
// - J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge University
//   Press, 2001, chapters 10 and 12 (Biot-Savart law for closed segment loops).
// - M. P. Scully, ASRL TR 178-1, MIT, 1975 (finite-filament core regularization).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "tenuon/core/config.hpp"
#include "tenuon/core/cpu_pool.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/ops/biot_savart.cuh"

namespace tenuon::ops {

/// View over closed 4-corner piecewise-linear loops with optional bent side polylines.
/// Each loop j has corners (c0, c1, c2, c3) ordered cyclically:
/// c0 -> c1 -> (optional side_nodes[j, 0, 0..cnt_r-1]) -> c2 -> c3
///     -> (optional side_nodes[j, 1, 0..cnt_l-1]) -> c0.
template <typename Real>
struct ClosedLoopView {
    const Real* TENUON_RESTRICT corners = nullptr;            // (N_s, 4, 3)
    const Real* TENUON_RESTRICT side_nodes = nullptr;         // (N_s, 2, K, 3) or nullptr
    const std::int64_t* TENUON_RESTRICT side_counts = nullptr;  // (N_s, 2) or nullptr
    tenuon::core::Index max_side_nodes = 0;
    const Real* TENUON_RESTRICT weight = nullptr;             // (N_s,) or nullptr
    const Real* TENUON_RESTRICT rc2 = nullptr;                // (N_s,), (rc2_cols,), or (N_t, stride)
    Real scalar_rc2 = Real(0);
    bool rc2_is_2d = false;
    tenuon::core::Index size = 0;
    tenuon::core::Index rc2_cols = 0;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool has_side_nodes() const noexcept {
        return (side_nodes != nullptr) && (side_counts != nullptr) && (max_side_nodes > 0);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real load_rc2(
        tenuon::core::Index i, tenuon::core::Index j) const noexcept {
        if (rc2 == nullptr) {
            return scalar_rc2;
        }
        const tenuon::core::Index stride = (rc2_cols > 0) ? rc2_cols : size;
        const tenuon::core::Index jc = (rc2_cols > 0) ? (j % rc2_cols) : j;
        if (rc2_is_2d) {
            return rc2[static_cast<std::size_t>(i) * static_cast<std::size_t>(stride) +
                       static_cast<std::size_t>(jc)];
        }
        return rc2[jc];
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real load_weight(
        tenuon::core::Index j) const noexcept {
        return (weight != nullptr) ? weight[j] : Real(1);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> load_corner(
        tenuon::core::Index j, int c) const noexcept {
        const std::size_t off =
            (static_cast<std::size_t>(j) * 4U + static_cast<std::size_t>(c)) * 3U;
        return {corners[off], corners[off + 1U], corners[off + 2U]};
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> load_side_node(
        tenuon::core::Index j, int side, tenuon::core::Index k) const noexcept {
        const std::size_t off =
            ((static_cast<std::size_t>(j) * 2U + static_cast<std::size_t>(side)) *
                 static_cast<std::size_t>(max_side_nodes) +
             static_cast<std::size_t>(k)) *
            3U;
        return {side_nodes[off], side_nodes[off + 1U], side_nodes[off + 2U]};
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Index load_side_count(
        tenuon::core::Index j, int side) const noexcept {
        return static_cast<tenuon::core::Index>(
            side_counts[static_cast<std::size_t>(j) * 2U + static_cast<std::size_t>(side)]);
    }
};

#if TENUON_ROCM_DEVICE_COMPILATION
namespace fixed {

/// Legs of closed loops without side nodes and with a core radius per loop, for the sums in
/// biot_savart_fixed_sums.cuh.
struct ClosedLoopForm : SegmentSteps {
    using Sources = ClosedLoopView<double>;

    /// Largest number of loops, so that the number of a leg is a 32-bit integer.
    static constexpr std::int64_t kMaxLoops = std::int64_t{1} << 28;

    TENUON_HD static TENUON_FORCEINLINE bool supports(const Sources& s) noexcept {
        return s.size > 0 && s.size <= kMaxLoops && !s.has_side_nodes() && !s.rc2_is_2d;
    }

    TENUON_HD static TENUON_FORCEINLINE tenuon::core::Index count(const Sources& s) noexcept {
        return 4 * s.size;
    }

    __device__ static TENUON_FORCEINLINE Group load(const Sources& s, tenuon::core::Index first, int lane) noexcept {
        const tenuon::core::Index i = first + lane;
        const bool valid = i < 4 * s.size;
        const tenuon::core::Index j = valid ? i / 4 : s.size - 1;
        const int leg = static_cast<int>(static_cast<U32>(i) % 4U);
        return make_group(s.load_corner(j, leg), s.load_corner(j, (leg + 1) % 4),
                          {s.load_weight(j), s.load_rc2(0, j), valid, true});
    }
};

/// Columns of closed loops, for the matrices in biot_savart_fixed_matrix.cuh.
struct ClosedLoopColumns {
    using Sources = ClosedLoopView<double>;

    TENUON_HD static TENUON_FORCEINLINE tenuon::core::Index count(const Sources& s) noexcept { return s.size; }

    template <typename Function>
    __device__ static TENUON_FORCEINLINE void for_each_part(
        const Sources& s, tenuon::core::Index first, int lane, const Function& f) noexcept {
        const bool valid = first + lane < s.size;
        const tenuon::core::Index j = valid ? first + lane : s.size - 1;
        const SourceScalars scalars = {s.load_weight(j), s.load_rc2(0, j), valid, true};
        #pragma unroll 1
        for (int leg = 0; leg < 4; ++leg) {
            f(SegmentSteps{}, SegmentSteps::make_group(s.load_corner(j, leg), s.load_corner(j, (leg + 1) % 4), scalars));
        }
    }
};

}  // namespace fixed

namespace compact {

/// Legs of closed loops without side nodes and with a core radius per loop, for the sums in
/// biot_savart_compact_sums.cuh.
template <typename Real>
struct ClosedLoopForm : SegmentSteps<Real> {
    using Sources = ClosedLoopView<Real>;
    using Group = SegmentGroup<Real>;

    TENUON_HD static TENUON_FORCEINLINE bool supports(const Sources& s) noexcept {
        return s.size > 0 && s.size <= fixed::ClosedLoopForm::kMaxLoops && !s.has_side_nodes() && !s.rc2_is_2d;
    }

    TENUON_HD static TENUON_FORCEINLINE tenuon::core::Index count(const Sources& s) noexcept {
        return 4 * s.size;
    }

    __device__ static TENUON_FORCEINLINE Group load(const Sources& s, tenuon::core::Index first, int lane) noexcept {
        const tenuon::core::Index i = first + lane;
        const bool valid = i < 4 * s.size;
        const tenuon::core::Index j = valid ? i / 4 : s.size - 1;
        const int leg = static_cast<int>(static_cast<U32>(i) % 4U);
        return {s.load_corner(j, leg), s.load_corner(j, (leg + 1) % 4),
                {to_float(s.load_weight(j)), to_float(s.load_rc2(0, j)), valid}, 0};
    }
};

/// Columns of closed loops, for the matrices in biot_savart_compact_matrix.cuh.
template <typename Real>
struct ClosedLoopColumns {
    using Sources = ClosedLoopView<Real>;

    TENUON_HD static TENUON_FORCEINLINE tenuon::core::Index count(const Sources& s) noexcept { return s.size; }

    template <typename Function>
    __device__ static TENUON_FORCEINLINE void for_each_part(
        const Sources& s, tenuon::core::Index first, int lane, const Function& f) noexcept {
        const bool valid = in_range(first + lane, s.size);
        const tenuon::core::Index j = valid ? first + lane : s.size - 1;
        const SourceScalars scalars = {to_float(s.load_weight(j)), to_float(s.load_rc2(0, j)), valid};
        #pragma unroll 1
        for (int leg = 0; leg < 4; ++leg) {
            f(SegmentSteps<Real>{},
              SegmentGroup<Real>{s.load_corner(j, leg), s.load_corner(j, (leg + 1) % 4), scalars, 0});
        }
    }
};

}  // namespace compact
#endif

/// View over indexed curved polylines minus reference outgoing semi-infinite rays.
/// Entry j evaluates: -ray(w[0], direction) + sum seg(w[k], w[k+1]) + ray(w[L-1], direction).
template <typename Real>
struct PolylineDiffView {
    const Real* TENUON_RESTRICT paths = nullptr;                  // (N_p, L, 3)
    tenuon::core::Index n_paths = 0;
    tenuon::core::Index n_nodes = 0;
    const std::int32_t* TENUON_RESTRICT path_index = nullptr;     // (N_e,) int32 or nullptr
    const std::int64_t* TENUON_RESTRICT path_index_i64 = nullptr;  // (N_e,) int64 or nullptr
    tenuon::core::Vec3<Real> direction{};
    const Real* TENUON_RESTRICT weight = nullptr;                 // (N_e,) or nullptr
    const Real* TENUON_RESTRICT rc2 = nullptr;                    // (N_e,) or nullptr
    Real scalar_rc2 = Real(0);
    const std::int32_t* TENUON_RESTRICT src_group = nullptr;      // (N_e,) int32 or nullptr
    const std::int64_t* TENUON_RESTRICT src_group_i64 = nullptr;  // (N_e,) int64 or nullptr
    tenuon::core::Index size = 0;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Index load_path_index(
        tenuon::core::Index j) const noexcept {
        return (path_index != nullptr)
            ? static_cast<tenuon::core::Index>(path_index[j])
            : static_cast<tenuon::core::Index>(path_index_i64[j]);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool has_src_group() const noexcept {
        return (src_group != nullptr) || (src_group_i64 != nullptr);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t load_src_group(
        tenuon::core::Index j) const noexcept {
        return (src_group != nullptr)
            ? static_cast<std::int64_t>(src_group[j])
            : src_group_i64[j];
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real load_rc2(
        tenuon::core::Index j) const noexcept {
        return (rc2 != nullptr) ? rc2[j] : scalar_rc2;
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real load_weight(
        tenuon::core::Index j) const noexcept {
        return (weight != nullptr) ? weight[j] : Real(1);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> load_node(
        tenuon::core::Index p, tenuon::core::Index k) const noexcept {
        const std::size_t off =
            (static_cast<std::size_t>(p) * static_cast<std::size_t>(n_nodes) +
             static_cast<std::size_t>(k)) *
            3U;
        return {paths[off], paths[off + 1U], paths[off + 2U]};
    }
};

namespace detail {

/// Evaluate one FiniteScully finite segment given precomputed displacements and norms.
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> eval_seg_scully_precomp(
    const tenuon::core::Vec3<Real>& r1,
    const tenuon::core::Vec3<Real>& r2,
    const tenuon::core::Vec3<Real>& r0,
    Real n1,
    Real n2,
    Real rc2) noexcept {
    using M = tenuon::core::Math<Real>;
    using V3 = tenuon::core::Vec3<Real>;
    if (r0.x == Real(0) && r0.y == Real(0) && r0.z == Real(0)) {
        return V3::zero();
    }
    const Real eps = M::eps_floor();
    const V3 c = segment_cross(r0, r1, n1, r2, n2);
    const Real d01 = tenuon::core::dot(r0, r1);
    const Real d02 = tenuon::core::dot(r0, r2);
    // Each branch forms one numerator and one denominator, so a segment needs
    // one division instead of two. The two-division form is kept for the rare
    // case where the combined denominator is not a normal number.
    Real k = Real(0);
    if (d01 < Real(0) || d02 > Real(0)) {
        const Real d1 = tenuon::core::dot(r1, r1) + eps;
        const Real d2 = tenuon::core::dot(r2, r2) + eps;
        const Real dd = (d01 < Real(0)) ? d1 : d2;
        const Real nn = n1 * n2;
        const Real e = nn + tenuon::core::dot(r1, r2);
        if (e > eps) {
            const Real den = nn * e * (dd + rc2);
            if (den > eps && M::isfinite(den)) {
                k = M::inv_4pi() * (((n1 + n2) * dd) / den);
            } else {
                k = M::inv_4pi() * ((n1 + n2) / (nn * e)) * (dd / (dd + rc2));
            }
        }
    } else {
        const Real cr2 = tenuon::core::dot(c, c);
        const Real r0_sq = tenuon::core::dot(r0, r0);
        const Real denom = cr2 + rc2 * r0_sq;
        const Real nn = n1 * n2;
        if (denom > eps && nn > eps) {
            const Real dt = tenuon::core::dot(r1, r2);
            const bool pos = (dt >= Real(0));
            const Real num = pos ? ((n1 + n2) * cr2) : ((n1 + n2) * (nn - dt));
            const Real den = pos ? (nn * M::max(nn + dt, eps) * denom) : (nn * denom);
            if (den > eps && M::isfinite(den)) {
                k = M::inv_4pi() * (num / den);
            } else {
                const Real proj = pos
                    ? ((n1 + n2) * cr2 / (nn * M::max(nn + dt, eps)))
                    : ((n1 + n2) * (nn - dt) / nn);
                k = M::inv_4pi() * (proj / denom);
            }
        }
    }
    return c * k;
}

/// Evaluate one FiniteScully semi-infinite ray given precomputed displacement and norm.
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> eval_ray_scully_precomp(
    const tenuon::core::Vec3<Real>& r,
    Real rn,
    const tenuon::core::Vec3<Real>& d,
    Real rc2) noexcept {
    using M = tenuon::core::Math<Real>;
    using V3 = tenuon::core::Vec3<Real>;
    const Real eps = M::eps_floor();
    const V3 c = tenuon::core::cross(d, r);
    const Real dr = tenuon::core::dot(d, r);
    if (dr < Real(0)) {
        const Real r2 = tenuon::core::dot(r, r) + eps;
        const Real denom = rn * M::max(rn - dr, eps);
        const Real k = (denom > eps) ? (M::inv_4pi() * (r2 / (r2 + rc2)) / denom) : Real(0);
        return c * k;
    }
    const Real cr2 = tenuon::core::dot(c, c);
    const Real denom = cr2 + rc2;
    if (denom <= eps) {
        return V3::zero();
    }
    const Real k = M::inv_4pi() * (Real(1) + dr / rn) / denom;
    return c * k;
}

/// Evaluate unit-weight Biot-Savart velocity of one closed loop j at target xp.
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> eval_closed_loop_unit(
    const tenuon::core::Vec3<Real>& xp,
    const ClosedLoopView<Real>& loops,
    tenuon::core::Index j,
    Real rc2) noexcept {
    using M = tenuon::core::Math<Real>;
    using V3 = tenuon::core::Vec3<Real>;
    const Real eps = M::eps_floor();

#if TENUON_FIXED_POINT_F64
    if constexpr (std::is_same_v<Real, double>) {
        // Nodes in order: c0, c1, right side nodes, c2, c3, left side nodes, c0.
        const bool sides = loops.has_side_nodes();
        const tenuon::core::Index right = sides ? loops.load_side_count(j, 0) : 0;
        const tenuon::core::Index left = sides ? loops.load_side_count(j, 1) : 0;
        const V3 first = loops.load_corner(j, 0);
        V3 v = first;
        fixed::Path path(xp - v, rc2);
        #pragma unroll 1
        for (tenuon::core::Index m = 1; m <= 4 + right + left; ++m) {
            V3 next = first;
            if (m == 1) {
                next = loops.load_corner(j, 1);
            } else if (m <= 1 + right) {
                next = loops.load_side_node(j, 0, m - 2);
            } else if (m <= 3 + right) {
                next = loops.load_corner(j, m - right);
            } else if (m <= 3 + right + left) {
                next = loops.load_side_node(j, 1, m - right - 4);
            }
            path.segment(xp - next, next - v);
            v = next;
            if ((m & 63) == 0) {
                path.settle();
            }
        }
        return path.result(M::inv_4pi());
    }
#endif

    const V3 c0 = loops.load_corner(j, 0);
    const V3 c1 = loops.load_corner(j, 1);
    const V3 c2 = loops.load_corner(j, 2);
    const V3 c3 = loops.load_corner(j, 3);

    const V3 r0 = xp - c0;
    const V3 r1 = xp - c1;
    const V3 r2 = xp - c2;
    const V3 r3 = xp - c3;

    const Real n0 = M::sqrt(tenuon::core::dot(r0, r0) + eps);
    const Real n1 = M::sqrt(tenuon::core::dot(r1, r1) + eps);
    const Real n2 = M::sqrt(tenuon::core::dot(r2, r2) + eps);
    const Real n3 = M::sqrt(tenuon::core::dot(r3, r3) + eps);

    // Leading edge: c0 -> c1.
    V3 v = eval_seg_scully_precomp(r0, r1, c1 - c0, n0, n1, rc2);

    const bool has_sides = loops.has_side_nodes();
    const tenuon::core::Index cnt_r = has_sides ? loops.load_side_count(j, 0) : 0;
    const tenuon::core::Index cnt_l = has_sides ? loops.load_side_count(j, 1) : 0;

    // Right side edge: c1 -> side_nodes[0, 0..cnt_r-1] -> c2.
    if (cnt_r == 0) {
        v += eval_seg_scully_precomp(r1, r2, c2 - c1, n1, n2, rc2);
    } else {
        V3 a = c1;
        V3 ra = r1;
        Real na = n1;
        for (tenuon::core::Index k = 0; k < cnt_r; ++k) {
            const V3 b = loops.load_side_node(j, 0, k);
            const V3 rb = xp - b;
            const Real nb = M::sqrt(tenuon::core::dot(rb, rb) + eps);
            v += eval_seg_scully_precomp(ra, rb, b - a, na, nb, rc2);
            a = b;
            ra = rb;
            na = nb;
        }
        v += eval_seg_scully_precomp(ra, r2, c2 - a, na, n2, rc2);
    }

    // Trailing edge: c2 -> c3.
    v += eval_seg_scully_precomp(r2, r3, c3 - c2, n2, n3, rc2);

    // Left side edge: c3 -> side_nodes[1, 0..cnt_l-1] -> c0.
    if (cnt_l == 0) {
        v += eval_seg_scully_precomp(r3, r0, c0 - c3, n3, n0, rc2);
    } else {
        V3 a = c3;
        V3 ra = r3;
        Real na = n3;
        for (tenuon::core::Index k = 0; k < cnt_l; ++k) {
            const V3 b = loops.load_side_node(j, 1, k);
            const V3 rb = xp - b;
            const Real nb = M::sqrt(tenuon::core::dot(rb, rb) + eps);
            v += eval_seg_scully_precomp(ra, rb, b - a, na, nb, rc2);
            a = b;
            ra = rb;
            na = nb;
        }
        v += eval_seg_scully_precomp(ra, r0, c0 - a, na, n0, rc2);
    }
    return v;
}

/// Evaluate unit-weight polyline-minus-ray difference for entry j at target xp.
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> eval_polyline_diff_unit(
    const tenuon::core::Vec3<Real>& xp,
    const PolylineDiffView<Real>& src,
    tenuon::core::Index j,
    Real rc2) noexcept {
    using M = tenuon::core::Math<Real>;
    using V3 = tenuon::core::Vec3<Real>;
    const Real eps = M::eps_floor();
    const tenuon::core::Index p = src.load_path_index(j);
    const tenuon::core::Index nn = src.n_nodes;
    if (nn <= 0) {
        return V3::zero();
    }
#if TENUON_FIXED_POINT_F64
    if constexpr (std::is_same_v<Real, double>) {
        auto load_v = [&](tenuon::core::Index m) -> V3 { return src.load_node(p, m); };
        return eval_open_path_fixed(xp, load_v, nn, src.direction, rc2, true, true);
    }
#endif
    V3 a = src.load_node(p, 0);
    V3 ra = xp - a;
    Real na = M::sqrt(tenuon::core::dot(ra, ra) + eps);
    V3 v = eval_ray_scully_precomp(ra, na, src.direction, rc2) * Real(-1);
    for (tenuon::core::Index k = 1; k < nn; ++k) {
        const V3 b = src.load_node(p, k);
        const V3 rb = xp - b;
        const Real nb = M::sqrt(tenuon::core::dot(rb, rb) + eps);
        v += eval_seg_scully_precomp(ra, rb, b - a, na, nb, rc2);
        a = b;
        ra = rb;
        na = nb;
    }
    v += eval_ray_scully_precomp(ra, na, src.direction, rc2);
    return v;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// CPU reference implementations (scalar)
// ---------------------------------------------------------------------------

template <typename Real>
void biot_savart_closed_loop_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    ClosedLoopView<Real> loops,
    tenuon::core::Vec3AoS<Real> out,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = loops.size;
    if (nt <= 0) {
        return;
    }
    if (ns <= 0) {
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            out.store(i, tenuon::core::Vec3<Real>::zero());
        }
        return;
    }
    const bool run_par =
        (num_threads != 1) && (static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ns) >= 1024);
    auto run_row = [&](tenuon::core::Index i) {
        const auto xp = targets.load(i);
        tenuon::core::Vec3<Real> acc = tenuon::core::Vec3<Real>::zero();
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const Real rc2 = loops.load_rc2(i, j);
            const Real w = loops.load_weight(j);
            acc += detail::eval_closed_loop_unit(xp, loops, j, rc2) * w;
        }
        out.store(i, acc);
    };
    if (!run_par) {
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            run_row(i);
        }
    } else {
        tenuon::core::parallel_for(nt, num_threads, run_row, tenuon::core::CpuSchedule::Dynamic);
    }
}

template <typename Real>
void biot_savart_closed_loop_normal_eval_cpu(
    OrientedTargetView<Real> targets,
    ClosedLoopView<Real> loops,
    Real* TENUON_RESTRICT out,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = loops.size;
    if (nt <= 0) {
        return;
    }
    if (ns <= 0) {
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            out[i] = Real(0);
        }
        return;
    }
    const bool run_par =
        (num_threads != 1) && (static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ns) >= 1024);
    auto run_row = [&](tenuon::core::Index i) {
        const auto tgt = targets.load(i);
        tenuon::core::Vec3<Real> acc = tenuon::core::Vec3<Real>::zero();
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const Real rc2 = loops.load_rc2(i, j);
            const Real w = loops.load_weight(j);
            acc += detail::eval_closed_loop_unit(tgt.pos, loops, j, rc2) * w;
        }
        out[i] = tenuon::core::dot(acc, tgt.normal);
    };
    if (!run_par) {
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            run_row(i);
        }
    } else {
        tenuon::core::parallel_for(nt, num_threads, run_row, tenuon::core::CpuSchedule::Dynamic);
    }
}

template <typename Real>
void biot_savart_closed_loop_matrix_cpu(
    OrientedTargetView<Real> targets,
    ClosedLoopView<Real> loops,
    tenuon::core::MatrixView<Real> out,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = loops.size;
    if (nt <= 0 || ns <= 0) {
        return;
    }
    const bool run_par =
        (num_threads != 1) && (static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ns) >= 1024);
    auto run_row = [&](tenuon::core::Index i) {
        const auto tgt = targets.load(i);
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const Real rc2 = loops.load_rc2(i, j);
            const auto v = detail::eval_closed_loop_unit(tgt.pos, loops, j, rc2);
            out.at(i, j) = tenuon::core::dot(v, tgt.normal);
        }
    };
    if (!run_par) {
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            run_row(i);
        }
    } else {
        tenuon::core::parallel_for(nt, num_threads, run_row, tenuon::core::CpuSchedule::Dynamic);
    }
}

template <typename Real>
void biot_savart_closed_loop_tensor_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    ClosedLoopView<Real> loops,
    Real* TENUON_RESTRICT out,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = loops.size;
    if (nt <= 0 || ns <= 0) {
        return;
    }
    const std::size_t row_stride = static_cast<std::size_t>(ns) * 3U;
    const bool run_par =
        (num_threads != 1) && (static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ns) >= 1024);
    auto run_row = [&](tenuon::core::Index i) {
        const auto xp = targets.load(i);
        Real* row = out + static_cast<std::size_t>(i) * row_stride;
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const Real rc2 = loops.load_rc2(i, j);
            const auto v = detail::eval_closed_loop_unit(xp, loops, j, rc2);
            const std::size_t off = static_cast<std::size_t>(j) * 3U;
            row[off + 0U] = v.x;
            row[off + 1U] = v.y;
            row[off + 2U] = v.z;
        }
    };
    if (!run_par) {
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            run_row(i);
        }
    } else {
        tenuon::core::parallel_for(nt, num_threads, run_row, tenuon::core::CpuSchedule::Dynamic);
    }
}

template <typename Real>
void biot_savart_polyline_diff_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    PolylineDiffView<Real> src,
    TargetCoreView<Real> target_core,
    tenuon::core::Vec3AoS<Real> out,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ne = src.size;
    if (nt <= 0) {
        return;
    }
    if (ne <= 0 || src.n_nodes <= 0) {
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            out.store(i, tenuon::core::Vec3<Real>::zero());
        }
        return;
    }
    const bool use_cross = target_core.use_cross_group && src.has_src_group() &&
                           (target_core.target_group != nullptr || target_core.target_group_i64 != nullptr) &&
                           (target_core.target_rc2 != nullptr);
    const bool run_par =
        (num_threads != 1) && (static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ne) >= 256);
    auto run_row = [&](tenuon::core::Index i) {
        const auto xp = targets.load(i);
        const std::int64_t tg = use_cross
            ? ((target_core.target_group != nullptr)
                   ? static_cast<std::int64_t>(target_core.target_group[i])
                   : target_core.target_group_i64[i])
            : 0;
        const Real extra = use_cross ? target_core.target_rc2[i] : Real(0);
        tenuon::core::Vec3<Real> acc = tenuon::core::Vec3<Real>::zero();
        for (tenuon::core::Index j = 0; j < ne; ++j) {
            Real rc2 = src.load_rc2(j);
            if (use_cross && tg != src.load_src_group(j)) {
                rc2 += extra;
            }
            acc += detail::eval_polyline_diff_unit(xp, src, j, rc2) * src.load_weight(j);
        }
        out.store(i, acc);
    };
    if (!run_par) {
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            run_row(i);
        }
    } else {
        tenuon::core::parallel_for(nt, num_threads, run_row, tenuon::core::CpuSchedule::Dynamic);
    }
}

template <typename Real>
void biot_savart_polyline_diff_tensor_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    PolylineDiffView<Real> src,
    TargetCoreView<Real> target_core,
    Real* TENUON_RESTRICT out,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ne = src.size;
    if (nt <= 0 || ne <= 0) {
        return;
    }
    const bool use_cross = target_core.use_cross_group && src.has_src_group() &&
                           (target_core.target_group != nullptr || target_core.target_group_i64 != nullptr) &&
                           (target_core.target_rc2 != nullptr);
    const std::size_t row_stride = static_cast<std::size_t>(ne) * 3U;
    const bool run_par =
        (num_threads != 1) && (static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ne) >= 256);
    auto run_row = [&](tenuon::core::Index i) {
        const auto xp = targets.load(i);
        const std::int64_t tg = use_cross
            ? ((target_core.target_group != nullptr)
                   ? static_cast<std::int64_t>(target_core.target_group[i])
                   : target_core.target_group_i64[i])
            : 0;
        const Real extra = use_cross ? target_core.target_rc2[i] : Real(0);
        Real* row = out + static_cast<std::size_t>(i) * row_stride;
        for (tenuon::core::Index j = 0; j < ne; ++j) {
            Real rc2 = src.load_rc2(j);
            if (use_cross && tg != src.load_src_group(j)) {
                rc2 += extra;
            }
            const auto v = detail::eval_polyline_diff_unit(xp, src, j, rc2);
            const std::size_t off = static_cast<std::size_t>(j) * 3U;
            row[off + 0U] = v.x;
            row[off + 1U] = v.y;
            row[off + 2U] = v.z;
        }
    };
    if (!run_par) {
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            run_row(i);
        }
    } else {
        tenuon::core::parallel_for(nt, num_threads, run_row, tenuon::core::CpuSchedule::Dynamic);
    }
}

#if TENUON_GPU_DEVICE_COMPILATION
namespace detail {

template <typename Real, int BLOCK = 128>
__global__ void biot_savart_closed_loop_eval_kernel(
    tenuon::core::ConstVec3AoS<Real> targets,
    ClosedLoopView<Real> loops,
    tenuon::core::Vec3AoS<Real> out) {
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i >= targets.size) {
        return;
    }
    const auto xp = targets.load(i);
    tenuon::core::Vec3<Real> acc = tenuon::core::Vec3<Real>::zero();
    for (tenuon::core::Index j = 0; j < loops.size; ++j) {
        const Real rc2 = loops.load_rc2(i, j);
        const Real w = loops.load_weight(j);
        acc += eval_closed_loop_unit(xp, loops, j, rc2) * w;
    }
    out.store(i, acc);
}

template <typename Real, int BLOCK = 128>
__global__ void biot_savart_closed_loop_matrix_kernel(
    OrientedTargetView<Real> targets,
    ClosedLoopView<Real> loops,
    tenuon::core::MatrixView<Real> out) {
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i >= targets.size) {
        return;
    }
    const auto tgt = targets.load(i);
    for (tenuon::core::Index j = 0; j < loops.size; ++j) {
        const Real rc2 = loops.load_rc2(i, j);
        const auto v = eval_closed_loop_unit(tgt.pos, loops, j, rc2);
        out.at(i, j) = tenuon::core::dot(v, tgt.normal);
    }
}

template <typename Real, int BLOCK = 128>
__global__ void biot_savart_closed_loop_tensor_kernel(
    tenuon::core::ConstVec3AoS<Real> targets,
    ClosedLoopView<Real> loops,
    Real* TENUON_RESTRICT out) {
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i >= targets.size) {
        return;
    }
    const auto xp = targets.load(i);
    Real* row = out + static_cast<std::size_t>(i) * static_cast<std::size_t>(loops.size) * 3U;
    for (tenuon::core::Index j = 0; j < loops.size; ++j) {
        const Real rc2 = loops.load_rc2(i, j);
        const auto v = eval_closed_loop_unit(xp, loops, j, rc2);
        const std::size_t off = static_cast<std::size_t>(j) * 3U;
        row[off + 0U] = v.x;
        row[off + 1U] = v.y;
        row[off + 2U] = v.z;
    }
}

template <typename Real, int BLOCK = 128>
__global__ void biot_savart_polyline_diff_eval_kernel(
    tenuon::core::ConstVec3AoS<Real> targets,
    PolylineDiffView<Real> src,
    TargetCoreView<Real> target_core,
    tenuon::core::Vec3AoS<Real> out) {
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i >= targets.size) {
        return;
    }
    const auto xp = targets.load(i);
    const bool use_cross = target_core.use_cross_group && src.has_src_group() &&
                           (target_core.target_group != nullptr || target_core.target_group_i64 != nullptr) &&
                           (target_core.target_rc2 != nullptr);
    const std::int64_t tg = use_cross
        ? ((target_core.target_group != nullptr)
               ? static_cast<std::int64_t>(target_core.target_group[i])
               : target_core.target_group_i64[i])
        : 0;
    const Real extra = use_cross ? target_core.target_rc2[i] : Real(0);
    tenuon::core::Vec3<Real> acc = tenuon::core::Vec3<Real>::zero();
    for (tenuon::core::Index j = 0; j < src.size; ++j) {
        Real rc2 = src.load_rc2(j);
        if (use_cross && tg != src.load_src_group(j)) {
            rc2 += extra;
        }
        acc += eval_polyline_diff_unit(xp, src, j, rc2) * src.load_weight(j);
    }
    out.store(i, acc);
}

template <typename Real, int BLOCK = 128>
__global__ void biot_savart_polyline_diff_tensor_kernel(
    tenuon::core::ConstVec3AoS<Real> targets,
    PolylineDiffView<Real> src,
    TargetCoreView<Real> target_core,
    Real* TENUON_RESTRICT out) {
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i >= targets.size) {
        return;
    }
    const auto xp = targets.load(i);
    const bool use_cross = target_core.use_cross_group && src.has_src_group() &&
                           (target_core.target_group != nullptr || target_core.target_group_i64 != nullptr) &&
                           (target_core.target_rc2 != nullptr);
    const std::int64_t tg = use_cross
        ? ((target_core.target_group != nullptr)
               ? static_cast<std::int64_t>(target_core.target_group[i])
               : target_core.target_group_i64[i])
        : 0;
    const Real extra = use_cross ? target_core.target_rc2[i] : Real(0);
    Real* row = out + static_cast<std::size_t>(i) * static_cast<std::size_t>(src.size) * 3U;
    for (tenuon::core::Index j = 0; j < src.size; ++j) {
        Real rc2 = src.load_rc2(j);
        if (use_cross && tg != src.load_src_group(j)) {
            rc2 += extra;
        }
        const auto v = eval_polyline_diff_unit(xp, src, j, rc2);
        const std::size_t off = static_cast<std::size_t>(j) * 3U;
        row[off + 0U] = v.x;
        row[off + 1U] = v.y;
        row[off + 2U] = v.z;
    }
}

/// Grid size of a flat pair kernel, capped at a few waves of resident blocks.
inline int closed_loop_flat_grid(std::int64_t total, int block_size) {
    const std::int64_t want = (total + block_size - 1) / block_size;
    const std::int64_t cap =
        static_cast<std::int64_t>(tenuon::core::current_device_sm_count()) * 32;
    return static_cast<int>(want < cap ? want : cap);
}

/// Flat tensor kernel: one thread per (target, loop) pair, loop index fastest.
template <typename Real, int BLOCK>
__global__ void __launch_bounds__(BLOCK) biot_savart_closed_loop_tensor_flat_kernel(
    tenuon::core::ConstVec3AoS<Real> targets,
    ClosedLoopView<Real> loops,
    Real* TENUON_RESTRICT out) {
    const std::int64_t ns = loops.size;
    const std::int64_t total = static_cast<std::int64_t>(targets.size) * ns;
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * BLOCK + static_cast<std::int64_t>(threadIdx.x);
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * BLOCK) {
        const auto i = static_cast<tenuon::core::Index>(idx / ns);
        const auto j = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(i) * ns);
        const auto v = eval_closed_loop_unit(targets.load(i), loops, j, loops.load_rc2(i, j));
        const std::size_t off = static_cast<std::size_t>(idx) * 3U;
        out[off + 0U] = v.x;
        out[off + 1U] = v.y;
        out[off + 2U] = v.z;
    }
}

/// Flat matrix kernel: one thread per entry, coalesced in the destination layout.
template <typename Real, int BLOCK>
__global__ void __launch_bounds__(BLOCK) biot_savart_closed_loop_matrix_flat_kernel(
    OrientedTargetView<Real> targets,
    ClosedLoopView<Real> loops,
    tenuon::core::MatrixView<Real> out) {
    const std::int64_t nt = targets.size;
    const std::int64_t ns = loops.size;
    const std::int64_t total = nt * ns;
    const bool col_major = (out.layout == tenuon::core::Layout::ColMajor);
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * BLOCK + static_cast<std::int64_t>(threadIdx.x);
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * BLOCK) {
        tenuon::core::Index i = 0;
        tenuon::core::Index j = 0;
        if (col_major) {
            j = static_cast<tenuon::core::Index>(idx / nt);
            i = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(j) * nt);
        } else {
            i = static_cast<tenuon::core::Index>(idx / ns);
            j = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(i) * ns);
        }
        const auto tgt = targets.load(i);
        const auto v = eval_closed_loop_unit(tgt.pos, loops, j, loops.load_rc2(i, j));
        out.at(i, j) = tenuon::core::dot(v, tgt.normal);
    }
}

/// Source-split eval kernel: one warp per target, the 32 lanes share the loop
/// range. Lane partial sums are combined in lane order (deterministic). The
/// float path uses Neumaier compensation (A. Neumaier, 1974) for each lane sum
/// and for the combination.
template <typename Real, int BLOCK, int LANES = 32>
__global__ void __launch_bounds__(BLOCK) biot_savart_closed_loop_eval_split_kernel(
    tenuon::core::ConstVec3AoS<Real> targets,
    ClosedLoopView<Real> loops,
    tenuon::core::Vec3AoS<Real> out) {
    static_assert(BLOCK % LANES == 0 && LANES % 32 == 0, "LANES must divide BLOCK");
    constexpr bool kCompensated = std::is_same_v<Real, float>;
    constexpr int kGroups = BLOCK / LANES;
    __shared__ Real sh_sum[kGroups][LANES][3];
    __shared__ Real sh_comp[kGroups][LANES][3];
    const int warp = static_cast<int>(threadIdx.x) / LANES;
    const int lane = static_cast<int>(threadIdx.x) % LANES;
    const tenuon::core::Index i = static_cast<tenuon::core::Index>(blockIdx.x) * kGroups + warp;
    const bool valid = (i < targets.size);
    tenuon::core::Vec3<Real> sum = tenuon::core::Vec3<Real>::zero();
    tenuon::core::Vec3<Real> comp = tenuon::core::Vec3<Real>::zero();
    if (valid) {
        const auto xp = targets.load(i);
        for (tenuon::core::Index j = lane; j < loops.size; j += LANES) {
            const auto v = eval_closed_loop_unit(xp, loops, j, loops.load_rc2(i, j)) * loops.load_weight(j);
            if constexpr (kCompensated) {
                NeumaierVec3<Real>::add_scalar(sum.x, comp.x, v.x);
                NeumaierVec3<Real>::add_scalar(sum.y, comp.y, v.y);
                NeumaierVec3<Real>::add_scalar(sum.z, comp.z, v.z);
            } else {
                sum += v;
            }
        }
    }
    sh_sum[warp][lane][0] = sum.x;
    sh_sum[warp][lane][1] = sum.y;
    sh_sum[warp][lane][2] = sum.z;
    sh_comp[warp][lane][0] = comp.x;
    sh_comp[warp][lane][1] = comp.y;
    sh_comp[warp][lane][2] = comp.z;
    if constexpr (LANES == 32) {
        TENUON_SYNCWARP();
    } else {
        __syncthreads();
    }
    if (valid && lane < 3) {
        Real s = sh_sum[warp][0][lane];
        Real c = sh_comp[warp][0][lane];
        for (int q = 1; q < LANES; ++q) {
            if constexpr (kCompensated) {
                NeumaierVec3<Real>::add_scalar(s, c, sh_sum[warp][q][lane]);
                c += sh_comp[warp][q][lane];
            } else {
                s += sh_sum[warp][q][lane];
            }
        }
        out.ptr[static_cast<std::size_t>(i) * 3U + static_cast<std::size_t>(lane)] =
            kCompensated ? (s + c) : s;
    }
}

template <typename Real, int BLOCK = 128>
__global__ void biot_savart_closed_loop_normal_eval_kernel(
    OrientedTargetView<Real> targets,
    ClosedLoopView<Real> loops,
    Real* TENUON_RESTRICT out) {
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i >= targets.size) {
        return;
    }
    const auto tgt = targets.load(i);
    tenuon::core::Vec3<Real> acc = tenuon::core::Vec3<Real>::zero();
    for (tenuon::core::Index j = 0; j < loops.size; ++j) {
        const Real rc2 = loops.load_rc2(i, j);
        const Real w = loops.load_weight(j);
        acc += eval_closed_loop_unit(tgt.pos, loops, j, rc2) * w;
    }
    out[i] = tenuon::core::dot(acc, tgt.normal);
}

template <typename Real, int BLOCK, int LANES = 32>
__global__ void __launch_bounds__(BLOCK) biot_savart_closed_loop_normal_eval_split_kernel(
    OrientedTargetView<Real> targets,
    ClosedLoopView<Real> loops,
    Real* TENUON_RESTRICT out) {
    static_assert(BLOCK % LANES == 0 && LANES % 32 == 0, "LANES must divide BLOCK");
    constexpr bool kCompensated = std::is_same_v<Real, float>;
    constexpr int kGroups = BLOCK / LANES;
    __shared__ Real sh_sum[kGroups][LANES][3];
    __shared__ Real sh_comp[kGroups][LANES][3];
    const int warp = static_cast<int>(threadIdx.x) / LANES;
    const int lane = static_cast<int>(threadIdx.x) % LANES;
    const tenuon::core::Index i = static_cast<tenuon::core::Index>(blockIdx.x) * kGroups + warp;
    const bool valid = (i < targets.size);
    tenuon::core::Vec3<Real> sum = tenuon::core::Vec3<Real>::zero();
    tenuon::core::Vec3<Real> comp = tenuon::core::Vec3<Real>::zero();
    if (valid) {
        const auto tgt = targets.load(i);
        for (tenuon::core::Index j = lane; j < loops.size; j += LANES) {
            const auto v = eval_closed_loop_unit(tgt.pos, loops, j, loops.load_rc2(i, j)) * loops.load_weight(j);
            if constexpr (kCompensated) {
                NeumaierVec3<Real>::add_scalar(sum.x, comp.x, v.x);
                NeumaierVec3<Real>::add_scalar(sum.y, comp.y, v.y);
                NeumaierVec3<Real>::add_scalar(sum.z, comp.z, v.z);
            } else {
                sum += v;
            }
        }
    }
    sh_sum[warp][lane][0] = sum.x;
    sh_sum[warp][lane][1] = sum.y;
    sh_sum[warp][lane][2] = sum.z;
    sh_comp[warp][lane][0] = comp.x;
    sh_comp[warp][lane][1] = comp.y;
    sh_comp[warp][lane][2] = comp.z;
    if constexpr (LANES == 32) {
        TENUON_SYNCWARP();
    } else {
        __syncthreads();
    }
    if (valid && lane == 0) {
        Real sx = sh_sum[warp][0][0], cx = sh_comp[warp][0][0];
        Real sy = sh_sum[warp][0][1], cy = sh_comp[warp][0][1];
        Real sz = sh_sum[warp][0][2], cz = sh_comp[warp][0][2];
        for (int q = 1; q < LANES; ++q) {
            if constexpr (kCompensated) {
                NeumaierVec3<Real>::add_scalar(sx, cx, sh_sum[warp][q][0]);
                NeumaierVec3<Real>::add_scalar(sy, cy, sh_sum[warp][q][1]);
                NeumaierVec3<Real>::add_scalar(sz, cz, sh_sum[warp][q][2]);
                cx += sh_comp[warp][q][0];
                cy += sh_comp[warp][q][1];
                cz += sh_comp[warp][q][2];
            } else {
                sx += sh_sum[warp][q][0];
                sy += sh_sum[warp][q][1];
                sz += sh_sum[warp][q][2];
            }
        }
        const tenuon::core::Vec3<Real> vel{
            kCompensated ? (sx + cx) : sx,
            kCompensated ? (sy + cy) : sy,
            kCompensated ? (sz + cz) : sz};
        const std::size_t off = static_cast<std::size_t>(i) * 3U;
        const tenuon::core::Vec3<Real> n{
            targets.normals[off], targets.normals[off + 1U], targets.normals[off + 2U]};
        out[i] = tenuon::core::dot(vel, n);
    }
}

/// Target count below which the source-split eval kernel is used, per multiprocessor.
inline constexpr std::int64_t kClosedLoopSplitTargetsPerSm = 512;

}  // namespace detail

template <typename Real>
void biot_savart_closed_loop_eval_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    ClosedLoopView<Real> loops,
    tenuon::core::Vec3AoS<Real> out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_closed_loop_eval_cuda");
    if (targets.size <= 0) {
        return;
    }
#if TENUON_ROCM_DEVICE_COMPILATION
    if constexpr (std::is_same_v<Real, double>) {
        if (fixed::ClosedLoopForm::supports(loops) && tenuon::core::current_device_is_rdna()) {
            fixed::velocity_sum_fixed_rocm<fixed::ClosedLoopForm>(fixed::VelocityOutput{{}, targets, out}, loops, stream);
            return;
        }
    } else if (compact::ClosedLoopForm<Real>::supports(loops) && tenuon::core::current_device_is_rdna()) {
        compact::velocity_sum_compact_rocm<compact::ClosedLoopForm<Real>>(
            compact::VelocityOutput<Real>{{}, targets, out}, loops, stream);
        return;
    }
#endif
    constexpr int kBlock = 128;
    if (static_cast<std::int64_t>(targets.size) <
        detail::kClosedLoopSplitTargetsPerSm * tenuon::core::current_device_sm_count()) {
        constexpr int kWarps = kBlock / 32;
        if (static_cast<std::int64_t>(targets.size) <
                detail::kBlockPerTargetMaxTargetsPerSm * tenuon::core::current_device_sm_count() &&
            loops.size >= kBlock) {
            detail::biot_savart_closed_loop_eval_split_kernel<Real, kBlock, kBlock>
                <<<static_cast<int>(targets.size), kBlock, 0, stream.native_handle()>>>(targets, loops, out);
            TENUON_GPU_CHECK(cudaGetLastError());
            return;
        }
        const int split_grid = static_cast<int>((targets.size + kWarps - 1) / kWarps);
        detail::biot_savart_closed_loop_eval_split_kernel<Real, kBlock>
            <<<split_grid, kBlock, 0, stream.native_handle()>>>(targets, loops, out);
        TENUON_GPU_CHECK(cudaGetLastError());
        return;
    }
    const int grid = static_cast<int>((targets.size + kBlock - 1) / kBlock);
    detail::biot_savart_closed_loop_eval_kernel<Real, kBlock>
        <<<grid, kBlock, 0, stream.native_handle()>>>(targets, loops, out);
    TENUON_GPU_CHECK(cudaGetLastError());
}

template <typename Real>
void biot_savart_closed_loop_normal_eval_cuda(
    OrientedTargetView<Real> targets,
    ClosedLoopView<Real> loops,
    Real* TENUON_RESTRICT out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_closed_loop_normal_eval_cuda");
    if (targets.size <= 0) {
        return;
    }
#if TENUON_ROCM_DEVICE_COMPILATION
    if constexpr (std::is_same_v<Real, double>) {
        if (fixed::ClosedLoopForm::supports(loops) && tenuon::core::current_device_is_rdna()) {
            fixed::velocity_sum_fixed_rocm<fixed::ClosedLoopForm>(fixed::NormalVelocityOutput{{}, targets, out}, loops, stream);
            return;
        }
    } else if (compact::ClosedLoopForm<Real>::supports(loops) && tenuon::core::current_device_is_rdna()) {
        compact::velocity_sum_compact_rocm<compact::ClosedLoopForm<Real>>(
            compact::NormalVelocityOutput<Real>{{}, targets, out}, loops, stream);
        return;
    }
#endif
    constexpr int kBlock = 128;
    const std::int64_t sm_count = tenuon::core::current_device_sm_count();
    if (static_cast<std::int64_t>(targets.size) <
        detail::kClosedLoopSplitTargetsPerSm * sm_count) {
        constexpr int kWarps = kBlock / 32;
        if (static_cast<std::int64_t>(targets.size) <
                detail::kBlockPerTargetMaxTargetsPerSm * sm_count &&
            loops.size >= kBlock) {
            detail::biot_savart_closed_loop_normal_eval_split_kernel<Real, kBlock, kBlock>
                <<<static_cast<int>(targets.size), kBlock, 0, stream.native_handle()>>>(
                    targets, loops, out);
            TENUON_GPU_CHECK(cudaGetLastError());
            return;
        }
        const int split_grid = static_cast<int>((targets.size + kWarps - 1) / kWarps);
        detail::biot_savart_closed_loop_normal_eval_split_kernel<Real, kBlock, 32>
            <<<split_grid, kBlock, 0, stream.native_handle()>>>(targets, loops, out);
        TENUON_GPU_CHECK(cudaGetLastError());
        return;
    }
    const int grid = static_cast<int>((targets.size + kBlock - 1) / kBlock);
    detail::biot_savart_closed_loop_normal_eval_kernel<Real, kBlock>
        <<<grid, kBlock, 0, stream.native_handle()>>>(targets, loops, out);
    TENUON_GPU_CHECK(cudaGetLastError());
}

template <typename Real>
void biot_savart_closed_loop_matrix_cuda(
    OrientedTargetView<Real> targets,
    ClosedLoopView<Real> loops,
    tenuon::core::MatrixView<Real> out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_closed_loop_matrix_cuda");
    if (targets.size <= 0 || loops.size <= 0) {
        return;
    }
#if TENUON_ROCM_DEVICE_COMPILATION
    if constexpr (std::is_same_v<Real, double>) {
        if (fixed::ClosedLoopForm::supports(loops) && tenuon::core::current_device_is_rdna() &&
            fixed::matrix_kernel_is_better(targets.size, loops.size, loops.size)) {
            fixed::velocity_matrix_fixed_rocm<fixed::ClosedLoopColumns>(fixed::MatrixOutput{{}, targets, out}, loops, stream);
            return;
        }
    } else if (compact::ClosedLoopForm<Real>::supports(loops) && tenuon::core::current_device_is_rdna()) {
        const compact::MatrixOutput<Real> output{{}, targets, out};
        if (compact::matrix_kernel_is_better(output, loops.size, loops.size)) {
            compact::velocity_matrix_compact_rocm<compact::ClosedLoopColumns<Real>>(output, loops, stream);
            return;
        }
    }
#endif
    constexpr int kBlock = 128;
    const int grid = detail::closed_loop_flat_grid(
        static_cast<std::int64_t>(targets.size) * loops.size, kBlock);
    detail::biot_savart_closed_loop_matrix_flat_kernel<Real, kBlock>
        <<<grid, kBlock, 0, stream.native_handle()>>>(targets, loops, out);
    TENUON_GPU_CHECK(cudaGetLastError());
}

template <typename Real>
void biot_savart_closed_loop_tensor_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    ClosedLoopView<Real> loops,
    Real* TENUON_RESTRICT out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_closed_loop_tensor_cuda");
    if (targets.size <= 0 || loops.size <= 0) {
        return;
    }
#if TENUON_ROCM_DEVICE_COMPILATION
    if constexpr (std::is_same_v<Real, double>) {
        if (fixed::ClosedLoopForm::supports(loops) && tenuon::core::current_device_is_rdna() &&
            fixed::matrix_kernel_is_better(targets.size, loops.size, loops.size)) {
            fixed::velocity_matrix_fixed_rocm<fixed::ClosedLoopColumns>(fixed::TensorOutput{{}, targets, out, loops.size}, loops, stream);
            return;
        }
    } else if (compact::ClosedLoopForm<Real>::supports(loops) && tenuon::core::current_device_is_rdna()) {
        const compact::TensorOutput<Real> output{{}, targets, out, loops.size};
        if (compact::matrix_kernel_is_better(output, loops.size, loops.size)) {
            compact::velocity_matrix_compact_rocm<compact::ClosedLoopColumns<Real>>(output, loops, stream);
            return;
        }
    }
#endif
    constexpr int kBlock = 128;
    const int grid = detail::closed_loop_flat_grid(
        static_cast<std::int64_t>(targets.size) * loops.size, kBlock);
    detail::biot_savart_closed_loop_tensor_flat_kernel<Real, kBlock>
        <<<grid, kBlock, 0, stream.native_handle()>>>(targets, loops, out);
    TENUON_GPU_CHECK(cudaGetLastError());
}

template <typename Real>
void biot_savart_polyline_diff_eval_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    PolylineDiffView<Real> src,
    TargetCoreView<Real> target_core,
    tenuon::core::Vec3AoS<Real> out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_polyline_diff_eval_cuda");
    if (targets.size <= 0) {
        return;
    }
    constexpr int kBlock = 128;
    const int grid = static_cast<int>((targets.size + kBlock - 1) / kBlock);
    detail::biot_savart_polyline_diff_eval_kernel<Real, kBlock>
        <<<grid, kBlock, 0, stream.native_handle()>>>(targets, src, target_core, out);
    TENUON_GPU_CHECK(cudaGetLastError());
}

template <typename Real>
void biot_savart_polyline_diff_tensor_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    PolylineDiffView<Real> src,
    TargetCoreView<Real> target_core,
    Real* TENUON_RESTRICT out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_polyline_diff_tensor_cuda");
    if (targets.size <= 0 || src.size <= 0) {
        return;
    }
    constexpr int kBlock = 128;
    const int grid = static_cast<int>((targets.size + kBlock - 1) / kBlock);
    detail::biot_savart_polyline_diff_tensor_kernel<Real, kBlock>
        <<<grid, kBlock, 0, stream.native_handle()>>>(targets, src, target_core, out);
    TENUON_GPU_CHECK(cudaGetLastError());
}
#endif

}  // namespace tenuon::ops
