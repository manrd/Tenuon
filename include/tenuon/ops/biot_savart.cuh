// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Domain-neutral regularized Biot-Savart line-integral operators.
//
// Mathematical Sign Conventions (verified against consumer contract):
//   - Finite segment from x_a to x_b: r_1 = x_p - x_a, r_2 = x_p - x_b, r_0 = x_b - x_a.
//     Cross product follows the right-hand rule: c = r_1 x r_2 = r_0 x r_1.
//   - Semi-infinite ray from x_a along unit vector d_hat: r = x_p - x_a, c = d_hat x r.
//
// Regularization Policies:
//   - FiniteScully (default): exact Biot-Savart multiplied by D^2 / (D^2 + r_c^2),
//     where D is the distance from x_p to the finite segment or ray (Scully 1975;
//     Vatistas et al. 1991, n = 1). Both interior and exterior branches use
//     cancellation-free algebraic forms.
//   - Algebraic: branchless global algebraic core with 0.5 * r_c^2 * |r_0|^2 (segment)
//     and R_sigma = sqrt(|r|^2 + r_c^2) (ray).
//   - Cutoff: cancellation-free exact kernel with singular core cutoff (returns zero
//     within tolerance tol = sqrt(r_c^2) of the filament or its endpoints).
//
// Accumulation Policy:
//   - Auto (default): compensated Neumaier FP32 sum for float (avoids 1/64 GeForce FP64
//     throughput penalty), native FP64 sum for double.
//   - Float64: explicit FP64 accumulator for both float and double storage.

#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "tenuon/core/config.hpp"
#include "tenuon/core/cpu_pool.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/scratch_arena.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/interact/tiled_assemble.cuh"
#include "tenuon/interact/tiled_reduce.cuh"
#include "tenuon/ops/biot_savart_fixed.hpp"

namespace tenuon::ops {

/// Regularization model for singular line integrals.
enum class Regularization : std::uint8_t {
    FiniteScully = 0,
    Algebraic = 1,
    Cutoff = 2,
};

/// Reduction accumulation precision mode.
enum class AccumulateMode : std::uint8_t {
    Auto = 0,     // Compensated FP32 (Neumaier) for float, native FP64 for double
    Float64 = 1,  // Explicit FP64 accumulator
};

/// Compensated Neumaier 3-vector accumulator (A. Neumaier, 1974).
/// Avoids FP64 instructions on consumer GPUs while eliminating summation drift.
template <typename Real>
struct NeumaierVec3 {
    tenuon::core::Vec3<Real> sum;
    tenuon::core::Vec3<Real> comp;

    [[nodiscard]] static TENUON_HD TENUON_FORCEINLINE NeumaierVec3 zero() noexcept {
        return {tenuon::core::Vec3<Real>::zero(), tenuon::core::Vec3<Real>::zero()};
    }

    static TENUON_HD TENUON_FORCEINLINE void add_scalar(Real& s, Real& c, Real v) noexcept {
        using M = tenuon::core::Math<Real>;
        const Real t = s + v;
        if (M::isfinite(t)) {
            if (M::abs(s) >= M::abs(v)) {
                c += (s - t) + v;
            } else {
                c += (v - t) + s;
            }
        }
        s = t;
    }

    TENUON_HD TENUON_FORCEINLINE void add(const tenuon::core::Vec3<Real>& v) noexcept {
        add_scalar(sum.x, comp.x, v.x);
        add_scalar(sum.y, comp.y, v.y);
        add_scalar(sum.z, comp.z, v.z);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> result() const noexcept {
        return {sum.x + comp.x, sum.y + comp.y, sum.z + comp.z};
    }
};

/// Packed finite-segment source with zero wasted lanes:
///   a_w   = {xa, ya, za, strength / (4 * pi)}
///   b_reg = {xb, yb, zb, rc_sq}
template <typename Real>
struct SegmentSource {
    tenuon::core::Vec4<Real> a_w;
    tenuon::core::Vec4<Real> b_reg;
};

/// Packed semi-infinite ray source with zero wasted lanes:
///   a_w   = {xa, ya, za, strength / (4 * pi)}
///   d_reg = {dx, dy, dz, rc_sq}  (|d| = 1)
template <typename Real>
struct RaySource {
    tenuon::core::Vec4<Real> a_w;
    tenuon::core::Vec4<Real> d_reg;
};

/// Target point paired with a unit projection vector for matrix assembly.
template <typename Real>
struct OrientedTarget {
    tenuon::core::Vec3<Real> pos;
    tenuon::core::Vec3<Real> normal;
};

/// Optional cross-group target regularization core metadata.
/// When use_cross_group is true and target_group[i] != src_group[j],
/// the effective core radius squared is rc2_src[j] + target_rc2[i].
template <typename Real>
struct TargetCoreView {
    const std::int32_t* TENUON_RESTRICT target_group = nullptr;      // (N_t,) int32 or nullptr
    const Real* TENUON_RESTRICT target_rc2 = nullptr;                // (N_t,) or nullptr
    bool use_cross_group = false;
    const std::int64_t* TENUON_RESTRICT target_group_i64 = nullptr;  // (N_t,) int64 or nullptr
};

/// View over 2D line-integral source points (projected along a shared unit axis).
template <typename Real>
struct Line2DSourceView {
    const Real* TENUON_RESTRICT sources = nullptr;                // (N_s, 3)
    const Real* TENUON_RESTRICT strength = nullptr;               // (N_s,)
    const Real* TENUON_RESTRICT rc2_src = nullptr;                // (N_s,) or nullptr
    Real scalar_rc2 = Real(0);
    const std::int32_t* TENUON_RESTRICT src_group = nullptr;      // (N_s,) int32 or nullptr
    tenuon::core::Index size = 0;
    const std::int64_t* TENUON_RESTRICT src_group_i64 = nullptr;  // (N_s,) int64 or nullptr
};

/// View over open piecewise-linear paths with optional semi-infinite end rays.
/// Vertices may be supplied either packed as (N_s, n_verts, 3) in `vertices`,
/// or as separate (N_s, 3) arrays in `vert_ptrs[0..n_verts-1]` (when `vertices == nullptr`).
template <typename Real>
struct OpenPolylineView {
    static constexpr int kMaxInlineVertArrays = 8;

    const Real* TENUON_RESTRICT vertices = nullptr;               // (N_s, n_verts, 3) or nullptr
    tenuon::core::Index n_verts = 0;
    const Real* TENUON_RESTRICT ray_dir = nullptr;                // (N_s, 3) or nullptr
    const Real* TENUON_RESTRICT weight = nullptr;                 // (N_s,) or nullptr
    const Real* TENUON_RESTRICT rc2_src = nullptr;                // (N_s,) or nullptr
    Real scalar_rc2 = Real(0);
    const std::int32_t* TENUON_RESTRICT src_group = nullptr;      // (N_s,) int32 or nullptr
    const std::int32_t* TENUON_RESTRICT col_index = nullptr;      // (N_s,) int32 or nullptr
    tenuon::core::Index size = 0;
    const std::int64_t* TENUON_RESTRICT src_group_i64 = nullptr;  // (N_s,) int64 or nullptr
    const std::int64_t* TENUON_RESTRICT col_index_i64 = nullptr;  // (N_s,) int64 or nullptr
    const Real* vert_ptrs[kMaxInlineVertArrays] = {};             // SoA (N_s, 3) arrays or empty

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE bool has_col_index() const noexcept {
        return (col_index != nullptr) || (col_index_i64 != nullptr);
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

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Index load_col_index(
        tenuon::core::Index j) const noexcept {
        return (col_index != nullptr)
            ? static_cast<tenuon::core::Index>(col_index[j])
            : static_cast<tenuon::core::Index>(col_index_i64[j]);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> load_vertex(
        tenuon::core::Index j, tenuon::core::Index m) const noexcept {
        if (vertices != nullptr) {
            const std::size_t off =
                (static_cast<std::size_t>(j) * static_cast<std::size_t>(n_verts) +
                 static_cast<std::size_t>(m)) * 3U;
            return {vertices[off], vertices[off + 1U], vertices[off + 2U]};
        }
        const Real* arr = vert_ptrs[m];
        const std::size_t off = static_cast<std::size_t>(j) * 3U;
        return {arr[off], arr[off + 1U], arr[off + 2U]};
    }
};

/// Minimum target-source pair count before num_threads=0 spawns an OpenMP team.
inline constexpr std::int64_t kOmpMinPairs = 4096;

/// View adapting separate contiguous arrays into SegmentSource<Real> on the fly.
template <typename Real>
struct SegmentSourceView {
    const Real* TENUON_RESTRICT seg_a = nullptr;       // (N_s, 3)
    const Real* TENUON_RESTRICT seg_b = nullptr;       // (N_s, 3)
    const Real* TENUON_RESTRICT strength = nullptr;    // (N_s,) or nullptr for unit strength
    const Real* TENUON_RESTRICT reg_radius = nullptr;  // (N_s,) or nullptr for scalar rc_sq
    Real scalar_rc_sq = Real(0);
    tenuon::core::Index size = 0;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE SegmentSource<Real> load(
        tenuon::core::Index j) const noexcept {
        const std::size_t base = static_cast<std::size_t>(j) * 3U;
        const Real w = (strength != nullptr)
            ? (strength[j] * tenuon::core::Math<Real>::inv_4pi())
            : tenuon::core::Math<Real>::inv_4pi();
        const Real rc = (reg_radius != nullptr) ? reg_radius[j] : Real(0);
        const Real rc2 = (reg_radius != nullptr) ? (rc * rc) : scalar_rc_sq;
        return {
            {seg_a[base], seg_a[base + 1U], seg_a[base + 2U], w},
            {seg_b[base], seg_b[base + 1U], seg_b[base + 2U], rc2},
        };
    }
};

/// View adapting separate contiguous arrays into RaySource<Real> on the fly.
template <typename Real>
struct RaySourceView {
    const Real* TENUON_RESTRICT origin = nullptr;      // (N_s, 3)
    const Real* TENUON_RESTRICT direction = nullptr;   // (N_s, 3) unit vectors
    const Real* TENUON_RESTRICT strength = nullptr;    // (N_s,) or nullptr for unit strength
    const Real* TENUON_RESTRICT reg_radius = nullptr;  // (N_s,) or nullptr for scalar rc_sq
    Real scalar_rc_sq = Real(0);
    tenuon::core::Index size = 0;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE RaySource<Real> load(
        tenuon::core::Index j) const noexcept {
        const std::size_t base = static_cast<std::size_t>(j) * 3U;
        const Real w = (strength != nullptr)
            ? (strength[j] * tenuon::core::Math<Real>::inv_4pi())
            : tenuon::core::Math<Real>::inv_4pi();
        const Real rc = (reg_radius != nullptr) ? reg_radius[j] : Real(0);
        const Real rc2 = (reg_radius != nullptr) ? (rc * rc) : scalar_rc_sq;
        return {
            {origin[base], origin[base + 1U], origin[base + 2U], w},
            {direction[base], direction[base + 1U], direction[base + 2U], rc2},
        };
    }
};

/// View adapting contiguous (N_t, 3) targets and normals into OrientedTarget<Real>.
template <typename Real>
struct OrientedTargetView {
    const Real* TENUON_RESTRICT targets = nullptr;
    const Real* TENUON_RESTRICT normals = nullptr;
    tenuon::core::Index size = 0;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE OrientedTarget<Real> load(
        tenuon::core::Index i) const noexcept {
        const std::size_t base = static_cast<std::size_t>(i) * 3U;
        return {
            {targets[base], targets[base + 1U], targets[base + 2U]},
            {normals[base], normals[base + 1U], normals[base + 2U]},
        };
    }
};

}  // namespace tenuon::ops

#if TENUON_ROCM_DEVICE_COMPILATION
#include "tenuon/ops/biot_savart_fixed_matrix.cuh"
#endif

namespace tenuon::ops {

/// Cross product r1 x r2 of the displacements from the two ends of a segment to the target.
/// With the segment vector r0 = r1 - r2, it is equal to r0 x r1 and to r0 x r2. The product with
/// the shorter displacement has a rounding error of eps |r0| min(|r1|, |r2|). The product
/// r1 x r2 has an error of eps |r1| |r2|. For a short segment far from the target, this error is
/// larger than the result. size1 and size2 are |r1| and |r2|, or their squares.
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> segment_cross(
    const tenuon::core::Vec3<Real>& r0,
    const tenuon::core::Vec3<Real>& r1, Real size1,
    const tenuon::core::Vec3<Real>& r2, Real size2) noexcept {
    return tenuon::core::cross(r0, (size1 <= size2) ? r1 : r2);
}

/// Evaluate a single finite-segment Biot-Savart kernel at point xp.
template <typename Real, Regularization Reg = Regularization::FiniteScully>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> eval_biot_savart_segment(
    const tenuon::core::Vec3<Real>& xp,
    const SegmentSource<Real>& src) noexcept {
    using M = tenuon::core::Math<Real>;
    using V3 = tenuon::core::Vec3<Real>;

    const V3 xa = src.a_w.xyz();
    const V3 xb = src.b_reg.xyz();
    const Real w = src.a_w.w;
    const Real rc2 = src.b_reg.w;

#if TENUON_FIXED_POINT_F64
    if constexpr (std::is_same_v<Real, double> && Reg == Regularization::FiniteScully) {
        fixed::Path path(xp - xa, rc2);
        path.segment(xp - xb, xb - xa);
        return path.result(w);
    }
#endif

    const V3 r1 = xp - xa;
    const V3 r2 = xp - xb;
    const V3 r0 = xb - xa;

    const V3 c = segment_cross(r0, r1, tenuon::core::dot(r1, r1), r2, tenuon::core::dot(r2, r2));
    const Real cr2 = tenuon::core::dot(c, c);
    const Real r0_sq = tenuon::core::dot(r0, r0);

    if constexpr (Reg == Regularization::FiniteScully) {
        const Real eps = M::eps_floor();
        const Real d1 = tenuon::core::dot(r1, r1) + eps;
        const Real d2 = tenuon::core::dot(r2, r2) + eps;
        const Real n1 = M::sqrt(d1);
        const Real n2 = M::sqrt(d2);
        const Real nn = n1 * n2;
        const Real dt = tenuon::core::dot(r1, r2);
        const Real d01 = tenuon::core::dot(r0, r1);
        const Real d02 = tenuon::core::dot(r0, r2);

        Real k = Real(0);
        if (d01 < Real(0) || d02 > Real(0)) {
            const Real e = nn + dt;
            if (e > eps) {
                const Real big_d2 = (d01 < Real(0)) ? d1 : d2;
                const Real scully = big_d2 / (big_d2 + rc2);
                k = w * ((n1 + n2) / (nn * e)) * scully;
            }
        } else {
            // Cancellation-free form of r0 . (r1/n1 - r2/n2) = (n1 + n2) * (nn - dt) / nn.
            const Real denom = cr2 + rc2 * r0_sq;
            if (denom > eps && nn > eps) {
                const Real proj = (dt >= Real(0))
                    ? ((n1 + n2) * cr2 / (nn * M::max(nn + dt, eps)))
                    : ((n1 + n2) * (nn - dt) / nn);
                k = w * (proj / denom);
            }
        }
        return c * k;
    } else if constexpr (Reg == Regularization::Algebraic) {
        const Real r1_n = tenuon::core::norm(r1);
        const Real r2_n = tenuon::core::norm(r2);
        const Real rr = r1_n * r2_n;
        const Real dt = tenuon::core::dot(r1, r2);
        const Real sum_rr_dot = (dt >= Real(0))
            ? (rr + dt)
            : (cr2 / M::max(rr - dt, M::eps_floor()));
        const Real denom =
            rr * sum_rr_dot + Real(0.5) * rc2 * r0_sq + M::algebraic_eps();
        const Real k = w * (r1_n + r2_n) / denom;
        return c * k;
    } else {
        // Regularization::Cutoff (exact cancellation-free finite part with cutoff tol = sqrt(rc2)).
        const Real eps = M::eps_floor();
        const Real n1 = tenuon::core::norm(r1);
        const Real n2 = tenuon::core::norm(r2);
        const Real dt = tenuon::core::dot(r1, r2);
        const Real nn = n1 * n2;
        const Real tol = M::sqrt(rc2);
        if (n1 <= tol || n2 <= tol || (dt < Real(0) && cr2 <= rc2 * r0_sq)) {
            return V3::zero();
        }
        const Real den = (dt >= Real(0))
            ? (nn + dt)
            : (cr2 / M::max(nn - dt, eps));
        const Real denom = nn * den;
        if (denom <= eps) {
            return V3::zero();
        }
        const Real k = w * (n1 + n2) / denom;
        if (M::isinf(k)) {
            return V3::zero();
        }
        return c * k;
    }
}

/// Evaluate a single semi-infinite ray Biot-Savart kernel at point xp.
template <typename Real, Regularization Reg = Regularization::FiniteScully>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> eval_biot_savart_ray(
    const tenuon::core::Vec3<Real>& xp,
    const RaySource<Real>& src) noexcept {
    using M = tenuon::core::Math<Real>;
    using V3 = tenuon::core::Vec3<Real>;

    const V3 xa = src.a_w.xyz();
    const V3 d = src.d_reg.xyz();
    const Real w = src.a_w.w;
    const Real rc2 = src.d_reg.w;

#if TENUON_FIXED_POINT_F64
    if constexpr (std::is_same_v<Real, double> && Reg == Regularization::FiniteScully) {
        fixed::Path path(xp - xa, rc2);
        path.template ray<false>(d);
        return path.result(w);
    }
#endif

    const V3 r = xp - xa;
    const V3 c = tenuon::core::cross(d, r);
    const Real cr2 = tenuon::core::dot(c, c);
    const Real a = tenuon::core::dot(d, r);

    if constexpr (Reg == Regularization::Algebraic) {
        const Real eps = M::algebraic_eps();
        const Real r_sig = M::sqrt(tenuon::core::dot(r, r) + rc2);
        Real k = Real(0);
        if (a >= Real(0)) {
            k = w * (r_sig + a) / (r_sig * (cr2 + rc2 + eps));
        } else {
            k = w / (r_sig * (r_sig - a + eps));
        }
        return c * k;
    } else if constexpr (Reg == Regularization::Cutoff) {
        // True singular cutoff consistent with segment Cutoff:
        // drop targets within tol = sqrt(rc2) of the ray origin or the ray line (a >= 0).
        const Real eps = M::eps_floor();
        const Real r2 = tenuon::core::dot(r, r);
        const Real rn = M::sqrt(r2);
        if (M::isnan(rn) || M::isnan(a)) {
            const Real qnan = std::numeric_limits<Real>::quiet_NaN();
            return {qnan, qnan, qnan};
        }
        const Real tol = M::sqrt(rc2);
        if (rn <= tol || (a >= Real(0) && cr2 <= rc2)) {
            return V3::zero();
        }
        Real k = Real(0);
        if (a >= Real(0)) {
            if (cr2 > eps && rn > eps) {
                k = w * (Real(1) + a / rn) / cr2;
            }
        } else {
            const Real e = rn * (rn - a);
            if (e > eps) {
                k = w / e;
            }
        }
        if (M::isinf(k)) {
            return V3::zero();
        }
        return c * k;
    } else {
        // Regularization::FiniteScully
        const Real eps = M::eps_floor();
        const Real d2 = tenuon::core::dot(r, r) + eps;
        const Real rn = M::sqrt(d2);
        Real k = Real(0);
        if (a < Real(0)) {
            const Real e = rn * (rn - a);
            if (e > eps) {
                k = (w / e) * (d2 / (d2 + rc2));
            }
        } else {
            const Real denom = cr2 + rc2;
            if (denom > eps) {
                k = w * (Real(1) + a / rn) / denom;
            }
        }
        return c * k;
    }
}

/// Pairwise reduction functor for finite-segment Biot-Savart evaluation (native FP64 or FP32 acc).
template <typename Real, Regularization Reg = Regularization::FiniteScully,
          bool UseCompensated = std::is_same_v<Real, float>,
          typename AccReal = double>
struct SegmentReduceFunctor {
    using target_type = tenuon::core::Vec3<Real>;
    using source_type = SegmentSource<Real>;
    using acc_type = std::conditional_t<UseCompensated, NeumaierVec3<Real>, tenuon::core::Vec3<AccReal>>;
    using output_type = tenuon::core::Vec3<Real>;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE acc_type zero() const noexcept {
        return acc_type::zero();
    }

    TENUON_HD TENUON_FORCEINLINE void accumulate(
        acc_type& acc, const target_type& t, const source_type& s) const noexcept {
        const auto v = eval_biot_savart_segment<Real, Reg>(t, s);
        if constexpr (UseCompensated) {
            acc.add(v);
        } else {
            acc.x += static_cast<AccReal>(v.x);
            acc.y += static_cast<AccReal>(v.y);
            acc.z += static_cast<AccReal>(v.z);
        }
    }

    /// Combine two partial accumulators (source-split reduction).
    TENUON_HD TENUON_FORCEINLINE void combine(acc_type& dst, const acc_type& src) const noexcept {
        if constexpr (UseCompensated) {
            dst.sum += src.sum;
            dst.comp += src.comp;
        } else {
            dst.x += src.x;
            dst.y += src.y;
            dst.z += src.z;
        }
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE output_type finalize(
        const target_type& /*t*/, const acc_type& acc) const noexcept {
        if constexpr (UseCompensated) {
            return acc.result();
        } else {
            return {
                static_cast<Real>(acc.x),
                static_cast<Real>(acc.y),
                static_cast<Real>(acc.z),
            };
        }
    }
};

/// Pairwise matrix-assembly functor for finite-segment normal projection.
template <typename Real, Regularization Reg = Regularization::FiniteScully>
struct SegmentMatrixFunctor {
    using target_type = OrientedTarget<Real>;
    using source_type = SegmentSource<Real>;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real entry(
        const target_type& t, const source_type& s) const noexcept {
        const auto v = eval_biot_savart_segment<Real, Reg>(t.pos, s);
        return tenuon::core::dot(v, t.normal);
    }
};

/// Pairwise reduction functor for semi-infinite ray Biot-Savart evaluation.
template <typename Real, Regularization Reg = Regularization::FiniteScully,
          bool UseCompensated = std::is_same_v<Real, float>,
          typename AccReal = double>
struct RayReduceFunctor {
    using target_type = tenuon::core::Vec3<Real>;
    using source_type = RaySource<Real>;
    using acc_type = std::conditional_t<UseCompensated, NeumaierVec3<Real>, tenuon::core::Vec3<AccReal>>;
    using output_type = tenuon::core::Vec3<Real>;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE acc_type zero() const noexcept {
        return acc_type::zero();
    }

    TENUON_HD TENUON_FORCEINLINE void accumulate(
        acc_type& acc, const target_type& t, const source_type& s) const noexcept {
        const auto v = eval_biot_savart_ray<Real, Reg>(t, s);
        if constexpr (UseCompensated) {
            acc.add(v);
        } else {
            acc.x += static_cast<AccReal>(v.x);
            acc.y += static_cast<AccReal>(v.y);
            acc.z += static_cast<AccReal>(v.z);
        }
    }

    /// Combine two partial accumulators (source-split reduction).
    TENUON_HD TENUON_FORCEINLINE void combine(acc_type& dst, const acc_type& src) const noexcept {
        if constexpr (UseCompensated) {
            dst.sum += src.sum;
            dst.comp += src.comp;
        } else {
            dst.x += src.x;
            dst.y += src.y;
            dst.z += src.z;
        }
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE output_type finalize(
        const target_type& /*t*/, const acc_type& acc) const noexcept {
        if constexpr (UseCompensated) {
            return acc.result();
        } else {
            return {
                static_cast<Real>(acc.x),
                static_cast<Real>(acc.y),
                static_cast<Real>(acc.z),
            };
        }
    }
};

/// Pairwise matrix-assembly functor for semi-infinite ray normal projection.
template <typename Real, Regularization Reg = Regularization::FiniteScully>
struct RayMatrixFunctor {
    using target_type = OrientedTarget<Real>;
    using source_type = RaySource<Real>;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real entry(
        const target_type& t, const source_type& s) const noexcept {
        const auto v = eval_biot_savart_ray<Real, Reg>(t.pos, s);
        return tenuon::core::dot(v, t.normal);
    }
};

/// Dispatch finite-segment Biot-Savart reduction over Regularization and AccumulateMode.
template <typename Real, int BLOCK_SIZE = 128, int TARGETS_PER_THREAD = 1>
void biot_savart_segment_eval(
    tenuon::core::ConstVec3AoS<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::Vec3AoS<Real> out,
    Regularization reg,
    tenuon::core::Backend backend,
    const tenuon::core::Stream& stream,
    AccumulateMode acc_mode = AccumulateMode::Auto,
    int num_threads = 0) {
    const bool use_fp64 = (acc_mode == AccumulateMode::Float64) || std::is_same_v<Real, double>;
    auto run = [&](auto reg_tag) {
        constexpr Regularization R = decltype(reg_tag)::value;
        if (use_fp64) {
            tenuon::interact::tiled_reduce<BLOCK_SIZE, TARGETS_PER_THREAD>(
                targets, sources, out,
                SegmentReduceFunctor<Real, R, false, double>{},
                backend, stream, num_threads);
        } else {
            tenuon::interact::tiled_reduce<BLOCK_SIZE, TARGETS_PER_THREAD>(
                targets, sources, out,
                SegmentReduceFunctor<Real, R, true, float>{},
                backend, stream, num_threads);
        }
    };
    switch (reg) {
        case Regularization::FiniteScully:
            run(std::integral_constant<Regularization, Regularization::FiniteScully>{});
            return;
        case Regularization::Algebraic:
            run(std::integral_constant<Regularization, Regularization::Algebraic>{});
            return;
        case Regularization::Cutoff:
            run(std::integral_constant<Regularization, Regularization::Cutoff>{});
            return;
    }
}

/// Dispatch finite-segment Biot-Savart normal-projection matrix assembly.
template <typename Real, int BLOCK_SIZE = 128>
void biot_savart_segment_matrix(
    OrientedTargetView<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::MatrixView<Real> out,
    Regularization reg,
    tenuon::core::Backend backend,
    const tenuon::core::Stream& stream,
    int num_threads = 0) {
    switch (reg) {
        case Regularization::FiniteScully:
            tenuon::interact::tiled_assemble<BLOCK_SIZE>(
                targets, sources, out,
                SegmentMatrixFunctor<Real, Regularization::FiniteScully>{},
                backend, stream, num_threads);
            return;
        case Regularization::Algebraic:
            tenuon::interact::tiled_assemble<BLOCK_SIZE>(
                targets, sources, out,
                SegmentMatrixFunctor<Real, Regularization::Algebraic>{},
                backend, stream, num_threads);
            return;
        case Regularization::Cutoff:
            tenuon::interact::tiled_assemble<BLOCK_SIZE>(
                targets, sources, out,
                SegmentMatrixFunctor<Real, Regularization::Cutoff>{},
                backend, stream, num_threads);
            return;
    }
}

/// Dispatch semi-infinite ray Biot-Savart reduction.
template <typename Real, int BLOCK_SIZE = 128, int TARGETS_PER_THREAD = 1>
void biot_savart_ray_eval(
    tenuon::core::ConstVec3AoS<Real> targets,
    RaySourceView<Real> sources,
    tenuon::core::Vec3AoS<Real> out,
    Regularization reg,
    tenuon::core::Backend backend,
    const tenuon::core::Stream& stream,
    AccumulateMode acc_mode = AccumulateMode::Auto,
    int num_threads = 0) {
    const bool use_fp64 = (acc_mode == AccumulateMode::Float64) || std::is_same_v<Real, double>;
    auto run = [&](auto reg_tag) {
        constexpr Regularization R = decltype(reg_tag)::value;
        if (use_fp64) {
            tenuon::interact::tiled_reduce<BLOCK_SIZE, TARGETS_PER_THREAD>(
                targets, sources, out,
                RayReduceFunctor<Real, R, false, double>{},
                backend, stream, num_threads);
        } else {
            tenuon::interact::tiled_reduce<BLOCK_SIZE, TARGETS_PER_THREAD>(
                targets, sources, out,
                RayReduceFunctor<Real, R, true, float>{},
                backend, stream, num_threads);
        }
    };
    switch (reg) {
        case Regularization::FiniteScully:
            run(std::integral_constant<Regularization, Regularization::FiniteScully>{});
            return;
        case Regularization::Algebraic:
            run(std::integral_constant<Regularization, Regularization::Algebraic>{});
            return;
        case Regularization::Cutoff:
            run(std::integral_constant<Regularization, Regularization::Cutoff>{});
            return;
    }
}

/// Dispatch semi-infinite ray Biot-Savart normal-projection matrix assembly.
template <typename Real, int BLOCK_SIZE = 128>
void biot_savart_ray_matrix(
    OrientedTargetView<Real> targets,
    RaySourceView<Real> sources,
    tenuon::core::MatrixView<Real> out,
    Regularization reg,
    tenuon::core::Backend backend,
    const tenuon::core::Stream& stream,
    int num_threads = 0) {
    switch (reg) {
        case Regularization::FiniteScully:
            tenuon::interact::tiled_assemble<BLOCK_SIZE>(
                targets, sources, out,
                RayMatrixFunctor<Real, Regularization::FiniteScully>{},
                backend, stream, num_threads);
            return;
        case Regularization::Algebraic:
            tenuon::interact::tiled_assemble<BLOCK_SIZE>(
                targets, sources, out,
                RayMatrixFunctor<Real, Regularization::Algebraic>{},
                backend, stream, num_threads);
            return;
        case Regularization::Cutoff:
            tenuon::interact::tiled_assemble<BLOCK_SIZE>(
                targets, sources, out,
                RayMatrixFunctor<Real, Regularization::Cutoff>{},
                backend, stream, num_threads);
            return;
    }
}

// ---------------------------------------------------------------------------
// Shared-vertex open polyline and 2D projected Biot-Savart operators
// ---------------------------------------------------------------------------

/// Evaluate unscaled finite-segment Biot-Savart factor (omits 1/(4*pi)) from
/// precomputed vertex displacements r1 = xp - xa, r2 = xp - xb and squared norms
/// d1_raw = |r1|^2, d2_raw = |r2|^2.
template <typename Real, Regularization Reg = Regularization::FiniteScully>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> eval_biot_savart_segment_from_r(
    const tenuon::core::Vec3<Real>& r1,
    Real d1_raw,
    Real n1,
    const tenuon::core::Vec3<Real>& r2,
    Real d2_raw,
    Real n2,
    const tenuon::core::Vec3<Real>& r0,
    Real r0_sq,
    Real rc2) noexcept {
    using M = tenuon::core::Math<Real>;
    using Vec3T = tenuon::core::Vec3<Real>;

    // The cutoff test at the vertices comes before the products, and the products use n1 and n2
    // but not d1_raw and d2_raw. Thus fewer values are alive at the same time. With a different
    // sequence, nvcc 12.6 spills registers in kernels that call this function.
    if constexpr (Reg == Regularization::Cutoff) {
        const Real tol = M::sqrt(rc2);
        if (n1 <= tol || n2 <= tol) {
            return Vec3T::zero();
        }
    }

    const Vec3T c = segment_cross(r0, r1, n1, r2, n2);
    const Real cr2 = tenuon::core::dot(c, c);

    if constexpr (Reg == Regularization::FiniteScully) {
        const Real eps = M::eps_floor();
        const Real d1 = d1_raw + eps;
        const Real d2 = d2_raw + eps;
        const Real nn = n1 * n2;
        const Real dt = tenuon::core::dot(r1, r2);
        const Real d01 = tenuon::core::dot(r0, r1);
        const Real d02 = tenuon::core::dot(r0, r2);

        // Each branch forms one numerator and one denominator, so a pair needs
        // one division instead of two. The two-division form is kept for the
        // rare case where the combined denominator is not a normal number.
        Real k = Real(0);
        if (d01 < Real(0) || d02 > Real(0)) {
            const Real e = nn + dt;
            if (e > eps) {
                const Real big_d2 = (d01 < Real(0)) ? d1 : d2;
                const Real den = nn * e * (big_d2 + rc2);
                if (den > eps && M::isfinite(den)) {
                    k = ((n1 + n2) * big_d2) / den;
                } else {
                    k = ((n1 + n2) / (nn * e)) * (big_d2 / (big_d2 + rc2));
                }
            }
        } else {
            const Real denom = cr2 + rc2 * r0_sq;
            if (denom > eps && nn > eps) {
                const bool pos = (dt >= Real(0));
                const Real num = pos ? ((n1 + n2) * cr2) : ((n1 + n2) * (nn - dt));
                const Real den = pos ? (nn * M::max(nn + dt, eps) * denom) : (nn * denom);
                if (den > eps && M::isfinite(den)) {
                    k = num / den;
                } else {
                    const Real proj = pos
                        ? ((n1 + n2) * cr2 / (nn * M::max(nn + dt, eps)))
                        : ((n1 + n2) * (nn - dt) / nn);
                    k = proj / denom;
                }
            }
        }
        return c * k;
    } else if constexpr (Reg == Regularization::Algebraic) {
        const Real rr = n1 * n2;
        const Real dt = tenuon::core::dot(r1, r2);
        const Real sum_rr_dot = (dt >= Real(0))
            ? (rr + dt)
            : (cr2 / M::max(rr - dt, M::eps_floor()));
        const Real denom = rr * sum_rr_dot + Real(0.5) * rc2 * r0_sq + M::algebraic_eps();
        return c * ((n1 + n2) / denom);
    } else {
        const Real eps = M::eps_floor();
        const Real dt = tenuon::core::dot(r1, r2);
        const Real nn = n1 * n2;
        if (dt < Real(0) && cr2 <= rc2 * r0_sq) {
            return Vec3T::zero();
        }
        const Real den = (dt >= Real(0)) ? (nn + dt) : (cr2 / M::max(nn - dt, eps));
        const Real denom = nn * den;
        if (denom <= eps) {
            return Vec3T::zero();
        }
        const Real k = (n1 + n2) / denom;
        if (M::isinf(k)) {
            return Vec3T::zero();
        }
        return c * k;
    }
}

/// Evaluate unscaled semi-infinite ray Biot-Savart factor (omits 1/(4*pi)) from
/// precomputed displacement r = xp - xa and squared norm d2_raw = |r|^2.
template <typename Real, Regularization Reg = Regularization::FiniteScully>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> eval_biot_savart_ray_from_r(
    const tenuon::core::Vec3<Real>& r,
    Real d2_raw,
    Real rn,
    const tenuon::core::Vec3<Real>& d,
    Real rc2) noexcept {
    using M = tenuon::core::Math<Real>;
    using Vec3T = tenuon::core::Vec3<Real>;

    const Vec3T c = tenuon::core::cross(d, r);
    const Real cr2 = tenuon::core::dot(c, c);
    const Real a = tenuon::core::dot(d, r);

    if constexpr (Reg == Regularization::Algebraic) {
        const Real eps = M::algebraic_eps();
        const Real r_sig = M::sqrt(d2_raw + rc2);
        const Real k = (a >= Real(0))
            ? ((r_sig + a) / (r_sig * (cr2 + rc2 + eps)))
            : (Real(1) / (r_sig * (r_sig - a + eps)));
        return c * k;
    } else if constexpr (Reg == Regularization::Cutoff) {
        const Real eps = M::eps_floor();
        if (M::isnan(rn) || M::isnan(a)) {
            const Real qnan = std::numeric_limits<Real>::quiet_NaN();
            return {qnan, qnan, qnan};
        }
        const Real tol = M::sqrt(rc2);
        if (rn <= tol || (a >= Real(0) && cr2 <= rc2)) {
            return Vec3T::zero();
        }
        Real k = Real(0);
        if (a >= Real(0)) {
            if (cr2 > eps && rn > eps) {
                k = (Real(1) + a / rn) / cr2;
            }
        } else {
            const Real e = rn * (rn - a);
            if (e > eps) {
                k = Real(1) / e;
            }
        }
        if (M::isinf(k)) {
            return Vec3T::zero();
        }
        return c * k;
    } else {
        // One division per branch; the two-division form is the fallback when
        // the combined denominator is not a normal number.
        const Real eps = M::eps_floor();
        const Real d2 = d2_raw + eps;
        Real k = Real(0);
        if (a < Real(0)) {
            const Real e = rn * (rn - a);
            if (e > eps) {
                const Real den = e * (d2 + rc2);
                if (den > eps && M::isfinite(den)) {
                    k = d2 / den;
                } else {
                    k = (Real(1) / e) * (d2 / (d2 + rc2));
                }
            }
        } else {
            const Real denom = cr2 + rc2;
            if (denom > eps) {
                const Real den = rn * denom;
                if (den > eps && M::isfinite(den)) {
                    k = (rn + a) / den;
                } else {
                    k = (Real(1) + a / rn) / denom;
                }
            }
        }
        return c * k;
    }
}

}  // namespace tenuon::ops

#if TENUON_ROCM_DEVICE_COMPILATION
#include "tenuon/ops/biot_savart_compact_matrix.cuh"
#endif

namespace tenuon::ops {

#if TENUON_ROCM_DEVICE_COMPILATION
// Kernels for RDNA GPUs. These GPUs have a slow float64 unit, so the float64 operators use
// fixed-point arithmetic. The float32 operators use the compact forms, and a sum with an error
// term replaces the compensated sum and the float64 sum of the functors. The functions
// tiled_reduce() and tiled_assemble() call the overloads of launch_own_kernel().

namespace fixed {

/// The sources of the policy Form, where the core radius is a cutoff distance.
template <typename Form>
struct WithCutoff : Form {
    template <typename Extra>
    __device__ static TENUON_FORCEINLINE bool add(
        CrossSum& sum, const Triple& r, I32 unit, const typename Form::Record& s, const Extra& extra) noexcept {
        return Form::add(sum, r, unit, s, Cutoff<Extra>{extra});
    }

    /// Velocity of one source from the float64 form.
    __device__ static TENUON_FORCEINLINE Vec3d single(
        const Vec3d& p, const typename Form::Group& g, double extra_rc2) noexcept {
        return velocity(p, g, g.s.factor(), g.s.rc2() + extra_rc2);
    }

private:
    __device__ static TENUON_FORCEINLINE Vec3d velocity(
        const Vec3d& p, const SegmentGroup& g, double w, double rc2) noexcept {
        return eval_biot_savart_segment<double, Regularization::Cutoff>(
            p, {{g.a.x, g.a.y, g.a.z, w}, {g.b.x, g.b.y, g.b.z, rc2}});
    }

    __device__ static TENUON_FORCEINLINE Vec3d velocity(
        const Vec3d& p, const RayGroup& g, double w, double rc2) noexcept {
        return eval_biot_savart_ray<double, Regularization::Cutoff>(
            p, {{g.o.x, g.o.y, g.o.z, w}, {g.d.x, g.d.y, g.d.z, rc2}});
    }
};

}  // namespace fixed

namespace detail {

template <typename Form, Regularization Reg>
using FixedForm = std::conditional_t<Reg == Regularization::Cutoff, fixed::WithCutoff<Form>, Form>;
template <typename Form, Regularization Reg>
using CompactForm = std::conditional_t<Reg == Regularization::Cutoff, compact::WithCutoff<Form>, Form>;

/// Launch the sum over independent sources. Fixed and Compact are the policies of the source type
/// for the two numbers of bits, and Acc is the type of the sum. Return false without a launch
/// when the general kernel must evaluate the sum.
template <Regularization Reg, typename Acc, typename Fixed, typename Compact, typename Real, typename Sources>
[[nodiscard]] bool launch_velocity_sum(
    const tenuon::core::ConstVec3AoS<Real>& targets, const Sources& sources,
    const tenuon::core::Vec3AoS<Real>& out, const tenuon::core::Stream& stream) {
    if (sources.size <= 0 || !tenuon::core::current_device_is_rdna()) {
        return false;
    }
    if constexpr (std::is_same_v<Real, double>) {
        fixed::velocity_sum_fixed_rocm<FixedForm<Fixed, Reg>>(
            fixed::VelocityOutput{{}, targets, out}, sources, stream);
    } else {
        constexpr int kPart = std::is_same_v<Acc, double> ? 1 : compact::kPartTerms;
        compact::velocity_sum_compact_rocm<CompactForm<Compact, Reg>, compact::NoForm, kPart>(
            compact::VelocityOutput<Real>{{}, targets, out}, sources, stream);
    }
    return true;
}

/// Launch the kernel for a matrix with one source for each column (see launch_velocity_sum()).
template <Regularization Reg, typename Fixed, typename Compact, typename Real, typename Sources>
[[nodiscard]] bool launch_velocity_matrix(
    const OrientedTargetView<Real>& targets, const Sources& sources,
    const tenuon::core::MatrixView<Real>& out, const tenuon::core::Stream& stream) {
    if (sources.size <= 0 || !tenuon::core::current_device_is_rdna()) {
        return false;
    }
    if constexpr (std::is_same_v<Real, double>) {
        if (!fixed::matrix_kernel_is_better(targets.size, sources.size, sources.size)) {
            return false;
        }
        fixed::velocity_matrix_fixed_rocm<fixed::SourceColumns<FixedForm<Fixed, Reg>>>(
            fixed::MatrixOutput{{}, targets, out}, sources, stream);
    } else {
        const compact::MatrixOutput<Real> output{{}, targets, out};
        if (!compact::matrix_kernel_is_better(output, sources.size, sources.size)) {
            return false;
        }
        compact::velocity_matrix_compact_rocm<compact::SourceColumns<CompactForm<Compact, Reg>>>(
            output, sources, stream);
    }
    return true;
}

}  // namespace detail

template <typename Real, Regularization Reg, bool UseCompensated, typename Acc>
    requires(Reg != Regularization::Algebraic)
[[nodiscard]] bool launch_own_kernel(
    const SegmentReduceFunctor<Real, Reg, UseCompensated, Acc>&,
    const tenuon::core::ConstVec3AoS<Real>& targets, const SegmentSourceView<Real>& sources,
    const tenuon::core::Vec3AoS<Real>& out, const tenuon::core::Stream& stream) {
    return detail::launch_velocity_sum<Reg, Acc, fixed::SegmentForm, compact::SegmentForm<Real>>(
        targets, sources, out, stream);
}

template <typename Real, Regularization Reg, bool UseCompensated, typename Acc>
    requires(Reg != Regularization::Algebraic)
[[nodiscard]] bool launch_own_kernel(
    const RayReduceFunctor<Real, Reg, UseCompensated, Acc>&,
    const tenuon::core::ConstVec3AoS<Real>& targets, const RaySourceView<Real>& sources,
    const tenuon::core::Vec3AoS<Real>& out, const tenuon::core::Stream& stream) {
    return detail::launch_velocity_sum<Reg, Acc, fixed::RayForm, compact::RayForm<Real>>(
        targets, sources, out, stream);
}

template <typename Real, Regularization Reg>
    requires(Reg != Regularization::Algebraic)
[[nodiscard]] bool launch_own_kernel(
    const SegmentMatrixFunctor<Real, Reg>&,
    const OrientedTargetView<Real>& targets, const SegmentSourceView<Real>& sources,
    const tenuon::core::MatrixView<Real>& out, const tenuon::core::Stream& stream) {
    return detail::launch_velocity_matrix<Reg, fixed::SegmentForm, compact::SegmentForm<Real>>(
        targets, sources, out, stream);
}

template <typename Real, Regularization Reg>
    requires(Reg != Regularization::Algebraic)
[[nodiscard]] bool launch_own_kernel(
    const RayMatrixFunctor<Real, Reg>&,
    const OrientedTargetView<Real>& targets, const RaySourceView<Real>& sources,
    const tenuon::core::MatrixView<Real>& out, const tenuon::core::Stream& stream) {
    return detail::launch_velocity_matrix<Reg, fixed::RayForm, compact::RayForm<Real>>(
        targets, sources, out, stream);
}
#endif

#if TENUON_FIXED_POINT_F64
/// Unit-weight velocity of one open polyline in fixed-point arithmetic. The function object
/// load(m) returns vertex m. The rays start at the first vertex (-) and the last vertex (+).
template <typename Load>
[[nodiscard]] TENUON_DEVICE TENUON_FORCEINLINE tenuon::core::Vec3<double> eval_open_path_fixed(
    const tenuon::core::Vec3<double>& xp,
    const Load& load,
    tenuon::core::Index n_verts,
    const tenuon::core::Vec3<double>& ray_dir,
    double rc2,
    bool include_segments,
    bool include_rays) noexcept {
    using V3 = tenuon::core::Vec3<double>;
    V3 v = load(tenuon::core::Index{0});
    fixed::Path path(xp - v, rc2);
    if (include_rays) {
        path.template ray<true>(ray_dir);
    }
    if (include_segments) {
        #pragma unroll 1
        for (tenuon::core::Index m = 1; m < n_verts; ++m) {
            const V3 next = load(m);
            path.segment(xp - next, next - v);
            v = next;
            if ((m & 63) == 0) {
                path.settle();
            }
        }
    } else {
        path.move(xp - load(n_verts - 1));
    }
    if (include_rays) {
        path.template ray<false>(ray_dir);
    }
    return path.result(tenuon::core::Math<double>::inv_4pi());
}
#endif

/// Evaluate unit-weight Biot-Savart velocity of one open polyline with optional
/// semi-infinite end rays (-ray at v[0], +ray at v[n_verts - 1]).
/// Reuses vertex displacements and norms across adjacent legs via a sliding window.
template <typename Real, Regularization Reg = Regularization::FiniteScully>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> eval_biot_savart_open_polyline(
    const tenuon::core::Vec3<Real>& xp,
    const Real* TENUON_RESTRICT verts_j,
    tenuon::core::Index n_verts,
    const tenuon::core::Vec3<Real>& ray_dir_j,
    Real rc2_eff,
    bool include_segments,
    bool include_rays) noexcept {
    using M = tenuon::core::Math<Real>;
    using V3 = tenuon::core::Vec3<Real>;

    if ((!include_segments && !include_rays) || n_verts < 2) {
        return V3::zero();
    }

    auto load_v = [&](tenuon::core::Index m) -> V3 {
        const std::size_t off = static_cast<std::size_t>(m) * 3U;
        return {verts_j[off], verts_j[off + 1U], verts_j[off + 2U]};
    };
#if TENUON_FIXED_POINT_F64
    if constexpr (std::is_same_v<Real, double> && Reg == Regularization::FiniteScully) {
        return eval_open_path_fixed(xp, load_v, n_verts, ray_dir_j, rc2_eff, include_segments, include_rays);
    }
#endif
    auto vertex_norm = [](Real d2_raw) -> Real {
        if constexpr (Reg == Regularization::FiniteScully) {
            return M::sqrt(d2_raw + M::eps_floor());
        } else {
            return M::sqrt(d2_raw);
        }
    };

    V3 acc = V3::zero();
    if (!include_segments && include_rays) {
        const V3 v0 = load_v(0);
        const V3 r0 = xp - v0;
        const Real d0 = tenuon::core::dot(r0, r0);
        acc -= eval_biot_savart_ray_from_r<Real, Reg>(r0, d0, vertex_norm(d0), ray_dir_j, rc2_eff);

        const V3 vl = load_v(n_verts - 1);
        const V3 rl = xp - vl;
        const Real dl = tenuon::core::dot(rl, rl);
        acc += eval_biot_savart_ray_from_r<Real, Reg>(rl, dl, vertex_norm(dl), ray_dir_j, rc2_eff);
        return acc * M::inv_4pi();
    }

    V3 v_prev = load_v(0);
    V3 r_prev = xp - v_prev;
    Real d_prev = tenuon::core::dot(r_prev, r_prev);
    Real n_prev = vertex_norm(d_prev);
    if (include_rays) {
        acc -= eval_biot_savart_ray_from_r<Real, Reg>(r_prev, d_prev, n_prev, ray_dir_j, rc2_eff);
    }

    #if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    #pragma unroll 1
    #endif
    for (tenuon::core::Index m = 1; m < n_verts; ++m) {
        const V3 v_cur = load_v(m);
        const V3 r_cur = xp - v_cur;
        const Real d_cur = tenuon::core::dot(r_cur, r_cur);
        const Real n_cur = vertex_norm(d_cur);
        const V3 seg_r0 = v_cur - v_prev;
        const Real r0_sq = tenuon::core::dot(seg_r0, seg_r0);
        if (r0_sq > Real(0)) {
            acc += eval_biot_savart_segment_from_r<Real, Reg>(
                r_prev, d_prev, n_prev, r_cur, d_cur, n_cur, seg_r0, r0_sq, rc2_eff);
        }
        v_prev = v_cur;
        r_prev = r_cur;
        d_prev = d_cur;
        n_prev = n_cur;
    }

    if (include_rays) {
        acc += eval_biot_savart_ray_from_r<Real, Reg>(r_prev, d_prev, n_prev, ray_dir_j, rc2_eff);
    }
    return acc * M::inv_4pi();
}

template <typename Real, Regularization Reg = Regularization::FiniteScully>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> eval_biot_savart_open_polyline_view(
    const tenuon::core::Vec3<Real>& xp,
    const OpenPolylineView<Real>& sources,
    tenuon::core::Index j,
    const tenuon::core::Vec3<Real>& ray_dir_j,
    Real rc2_eff,
    bool include_segments,
    bool include_rays) noexcept {
    using M = tenuon::core::Math<Real>;
    using V3 = tenuon::core::Vec3<Real>;

    const tenuon::core::Index n_verts = sources.n_verts;
    if ((!include_segments && !include_rays) || n_verts < 2) {
        return V3::zero();
    }
#if TENUON_FIXED_POINT_F64
    if constexpr (std::is_same_v<Real, double> && Reg == Regularization::FiniteScully) {
        auto load_v = [&](tenuon::core::Index m) -> V3 { return sources.load_vertex(j, m); };
        return eval_open_path_fixed(xp, load_v, n_verts, ray_dir_j, rc2_eff, include_segments, include_rays);
    }
#endif

    auto vertex_norm = [](Real d2_raw) -> Real {
        if constexpr (Reg == Regularization::FiniteScully) {
            return M::sqrt(d2_raw + M::eps_floor());
        } else {
            return M::sqrt(d2_raw);
        }
    };

    V3 acc = V3::zero();
    if (!include_segments && include_rays) {
        const V3 v0 = sources.load_vertex(j, 0);
        const V3 r0 = xp - v0;
        const Real d0 = tenuon::core::dot(r0, r0);
        acc -= eval_biot_savart_ray_from_r<Real, Reg>(r0, d0, vertex_norm(d0), ray_dir_j, rc2_eff);

        const V3 vl = sources.load_vertex(j, n_verts - 1);
        const V3 rl = xp - vl;
        const Real dl = tenuon::core::dot(rl, rl);
        acc += eval_biot_savart_ray_from_r<Real, Reg>(rl, dl, vertex_norm(dl), ray_dir_j, rc2_eff);
        return acc * M::inv_4pi();
    }

    V3 v_prev = sources.load_vertex(j, 0);
    V3 r_prev = xp - v_prev;
    Real d_prev = tenuon::core::dot(r_prev, r_prev);
    Real n_prev = vertex_norm(d_prev);
    if (include_rays) {
        acc -= eval_biot_savart_ray_from_r<Real, Reg>(r_prev, d_prev, n_prev, ray_dir_j, rc2_eff);
    }

    #if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    #pragma unroll 1
    #endif
    for (tenuon::core::Index m = 1; m < n_verts; ++m) {
        const V3 v_cur = sources.load_vertex(j, m);
        const V3 r_cur = xp - v_cur;
        const Real d_cur = tenuon::core::dot(r_cur, r_cur);
        const Real n_cur = vertex_norm(d_cur);
        const V3 seg_r0 = v_cur - v_prev;
        const Real r0_sq = tenuon::core::dot(seg_r0, seg_r0);
        if (r0_sq > Real(0)) {
            acc += eval_biot_savart_segment_from_r<Real, Reg>(
                r_prev, d_prev, n_prev, r_cur, d_cur, n_cur, seg_r0, r0_sq, rc2_eff);
        }
        v_prev = v_cur;
        r_prev = r_cur;
        d_prev = d_cur;
        n_prev = n_cur;
    }

    if (include_rays) {
        acc += eval_biot_savart_ray_from_r<Real, Reg>(r_prev, d_prev, n_prev, ray_dir_j, rc2_eff);
    }
    return acc * M::inv_4pi();
}

namespace detail {

[[nodiscard]] TENUON_HD TENUON_FORCEINLINE std::int64_t load_group_id(
    const std::int32_t* g32,
    const std::int64_t* g64,
    tenuon::core::Index idx) noexcept {
    return (g32 != nullptr) ? static_cast<std::int64_t>(g32[idx]) : g64[idx];
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real effective_rc2_any(
    Real rc2_j,
    tenuon::core::Index i,
    tenuon::core::Index j,
    const std::int32_t* sg32,
    const std::int64_t* sg64,
    const TargetCoreView<Real>& target_core) noexcept {
    const bool has_tg = (target_core.target_group != nullptr) || (target_core.target_group_i64 != nullptr);
    const bool has_sg = (sg32 != nullptr) || (sg64 != nullptr);
    if (target_core.use_cross_group && has_tg && target_core.target_rc2 != nullptr && has_sg) {
        const std::int64_t tg = load_group_id(target_core.target_group, target_core.target_group_i64, i);
        const std::int64_t sg = load_group_id(sg32, sg64, j);
        if (tg != sg) {
            return rc2_j + target_core.target_rc2[i];
        }
    }
    return rc2_j;
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real effective_rc2(
    Real rc2_j,
    tenuon::core::Index i,
    tenuon::core::Index j,
    const std::int32_t* src_group,
    const TargetCoreView<Real>& target_core) noexcept {
    return effective_rc2_any(rc2_j, i, j, src_group, nullptr, target_core);
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real load_source_rc2(
    const Real* rc2_src, Real scalar_rc2, tenuon::core::Index j) noexcept {
    return (rc2_src != nullptr) ? rc2_src[j] : scalar_rc2;
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real load_source_weight(
    const Real* weight, tenuon::core::Index j) noexcept {
    return (weight != nullptr) ? weight[j] : Real(1);
}

template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> load_ray_dir(
    const Real* ray_dir, tenuon::core::Index j, bool include_rays) noexcept {
    if (!include_rays || ray_dir == nullptr) {
        return tenuon::core::Vec3<Real>::zero();
    }
    const std::size_t off = static_cast<std::size_t>(j) * 3U;
    return {ray_dir[off], ray_dir[off + 1U], ray_dir[off + 2U]};
}

template <typename Func>
void run_parallel_rows(
    tenuon::core::Index n_rows,
    tenuon::core::Index n_sources,
    int num_threads,
    Func&& fn) {
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(n_rows) * static_cast<std::int64_t>(n_sources);
    if (num_threads == 1 || (num_threads == 0 && total_pairs < kOmpMinPairs)) {
        for (tenuon::core::Index i = 0; i < n_rows; ++i) {
            fn(i);
        }
    } else if (num_threads > 1) {
        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (tenuon::core::Index i = 0; i < n_rows; ++i) {
            fn(i);
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (tenuon::core::Index i = 0; i < n_rows; ++i) {
            fn(i);
        }
    }
}

template <typename Real>
void validate_open_polyline_args(
    const OpenPolylineView<Real>& sources,
    bool include_rays) {
    if (sources.size > 0 && sources.n_verts < 2) {
        throw std::invalid_argument("open polyline sources require n_verts >= 2");
    }
    if (sources.size > 0 && sources.vertices == nullptr) {
        if (sources.n_verts > OpenPolylineView<Real>::kMaxInlineVertArrays) {
            throw std::invalid_argument("vertex array list exceeds kMaxInlineVertArrays (8)");
        }
        for (tenuon::core::Index m = 0; m < sources.n_verts; ++m) {
            if (sources.vert_ptrs[m] == nullptr) {
                throw std::invalid_argument("open polyline requires packed vertices or non-null vertex array list");
            }
        }
    }
    if (sources.size > 0 && include_rays && sources.ray_dir == nullptr) {
        throw std::invalid_argument("ray_dir must be provided when include_rays is true");
    }
}

}  // namespace detail

/// CPU scalar 2D projected Biot-Savart reduction:
///   out[i] = sum_j dot(cross(axis, q[i] - p[j]), n[i]) * (gamma[j] / (2*pi)) / (|r|^2 + rc2_eff)
template <typename Real>
void biot_savart_2d_proj_cpu(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    Real* TENUON_RESTRICT out,
    int num_threads = 0,
    AccumulateMode acc_mode = AccumulateMode::Float64) {
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0) {
        return;
    }
    const Real inv_2pi = Real(2) * tenuon::core::Math<Real>::inv_4pi();
    const bool use_fp64 = (acc_mode == AccumulateMode::Float64) || std::is_same_v<Real, double>;

    detail::run_parallel_rows(nt, ns, num_threads, [&](tenuon::core::Index i) {
        using M = tenuon::core::Math<Real>;
        const auto tgt = targets.load(i);
        if (ns > 0 && (M::isnan(tgt.pos.x) || M::isnan(tgt.pos.y) || M::isnan(tgt.pos.z))) {
            out[i] = std::numeric_limits<Real>::quiet_NaN();
            return;
        }
        if (use_fp64) {
            double acc = 0.0;
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                const std::size_t off = static_cast<std::size_t>(j) * 3U;
                const tenuon::core::Vec3<Real> p{
                    sources.sources[off], sources.sources[off + 1U], sources.sources[off + 2U]};
                const tenuon::core::Vec3<Real> r = tgt.pos - p;
                const tenuon::core::Vec3<Real> v = tenuon::core::cross(axis, r);
                const Real rc2_eff = detail::effective_rc2_any(
                    detail::load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                    i, j, sources.src_group, sources.src_group_i64, target_core);
                const Real denom = tenuon::core::dot(r, r) + rc2_eff;
                if (denom > Real(0)) {
                    const Real k = inv_2pi * sources.strength[j] / denom;
                    acc += static_cast<double>(tenuon::core::dot(v, tgt.normal) * k);
                }
            }
            out[i] = static_cast<Real>(acc);
        } else {
            Real sum = Real(0);
            Real comp = Real(0);
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                const std::size_t off = static_cast<std::size_t>(j) * 3U;
                const tenuon::core::Vec3<Real> p{
                    sources.sources[off], sources.sources[off + 1U], sources.sources[off + 2U]};
                const tenuon::core::Vec3<Real> r = tgt.pos - p;
                const tenuon::core::Vec3<Real> v = tenuon::core::cross(axis, r);
                const Real rc2_eff = detail::effective_rc2_any(
                    detail::load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                    i, j, sources.src_group, sources.src_group_i64, target_core);
                const Real denom = tenuon::core::dot(r, r) + rc2_eff;
                if (denom > Real(0)) {
                    const Real k = inv_2pi * sources.strength[j] / denom;
                    NeumaierVec3<Real>::add_scalar(sum, comp, tenuon::core::dot(v, tgt.normal) * k);
                }
            }
            out[i] = sum + comp;
        }
    });
}

/// CPU mixed FP64-geometry / FP32-compute 2D projected Biot-Savart reduction:
/// relative position subtraction runs in double, kernel body runs in float,
/// accumulation runs in double, and output is stored as float.
inline void biot_savart_2d_proj_mixed_f64_f32_cpu(
    OrientedTargetView<double> targets,
    Line2DSourceView<double> sources,
    tenuon::core::Vec3<double> axis,
    TargetCoreView<double> target_core,
    float* TENUON_RESTRICT out,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0) {
        return;
    }
    const float inv_2pi = 2.0f * tenuon::core::Math<float>::inv_4pi();
    const tenuon::core::Vec3<float> axis_f{
        static_cast<float>(axis.x), static_cast<float>(axis.y), static_cast<float>(axis.z)};

    tenuon::core::parallel_for(
        nt, num_threads,
        [&](tenuon::core::Index i) {
            using M = tenuon::core::Math<double>;
            const auto tgt = targets.load(i);
            if (ns > 0 && (M::isnan(tgt.pos.x) || M::isnan(tgt.pos.y) || M::isnan(tgt.pos.z))) {
                out[i] = std::numeric_limits<float>::quiet_NaN();
                return;
            }
            const tenuon::core::Vec3<float> n_f{
                static_cast<float>(tgt.normal.x),
                static_cast<float>(tgt.normal.y),
                static_cast<float>(tgt.normal.z)};
            double acc = 0.0;
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                const std::size_t off = static_cast<std::size_t>(j) * 3U;
                const tenuon::core::Vec3<float> r{
                    static_cast<float>(tgt.pos.x - sources.sources[off]),
                    static_cast<float>(tgt.pos.y - sources.sources[off + 1U]),
                    static_cast<float>(tgt.pos.z - sources.sources[off + 2U])};
                const tenuon::core::Vec3<float> v = tenuon::core::cross(axis_f, r);
                const double rc2_eff_d = detail::effective_rc2_any(
                    detail::load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                    i, j, sources.src_group, sources.src_group_i64, target_core);
                const float rc2_eff = static_cast<float>(rc2_eff_d);
                const float denom = tenuon::core::dot(r, r) + rc2_eff;
                if (denom > 0.0f) {
                    const float fac = inv_2pi * static_cast<float>(sources.strength[j]) / denom;
                    acc += static_cast<double>(tenuon::core::dot(v, n_f) * fac);
                }
            }
            out[i] = static_cast<float>(acc);
        },
        tenuon::core::CpuSchedule::Dynamic);
}

/// Evaluate unit-weight Biot-Savart velocity of one open polyline using FP64
/// relative coordinate subtraction, FP32 segment/ray arithmetic, and FP64
/// segment accumulation, returning a float3 vector.
template <Regularization Reg = Regularization::FiniteScully>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<float>
eval_biot_savart_open_polyline_view_mixed_f64_f32(
    const tenuon::core::Vec3<double>& xp,
    const OpenPolylineView<double>& sources,
    tenuon::core::Index j,
    const tenuon::core::Vec3<double>& ray_dir_d,
    double rc2_eff_d,
    bool include_segments,
    bool include_rays) noexcept {
    using Mf = tenuon::core::Math<float>;
    using V3d = tenuon::core::Vec3<double>;
    using V3f = tenuon::core::Vec3<float>;

    const tenuon::core::Index n_verts = sources.n_verts;
    if ((!include_segments && !include_rays) || n_verts < 2) {
        return V3f::zero();
    }

    const V3f ray_d{
        static_cast<float>(ray_dir_d.x),
        static_cast<float>(ray_dir_d.y),
        static_cast<float>(ray_dir_d.z)};
    const float rc2_eff = static_cast<float>(rc2_eff_d);

    auto to_f32 = [](const V3d& a) -> V3f {
        return {static_cast<float>(a.x), static_cast<float>(a.y), static_cast<float>(a.z)};
    };
    auto vertex_norm = [](float d2_raw) -> float {
        if constexpr (Reg == Regularization::FiniteScully) {
            return Mf::sqrt(d2_raw + Mf::eps_floor());
        } else {
            return Mf::sqrt(d2_raw);
        }
    };

    V3d acc = V3d::zero();
    if (!include_segments && include_rays) {
        const V3d v0 = sources.load_vertex(j, 0);
        const V3f r0 = to_f32(xp - v0);
        const float d0 = tenuon::core::dot(r0, r0);
        const V3f vr0 = eval_biot_savart_ray_from_r<float, Reg>(
            r0, d0, vertex_norm(d0), ray_d, rc2_eff);
        acc.x -= static_cast<double>(vr0.x);
        acc.y -= static_cast<double>(vr0.y);
        acc.z -= static_cast<double>(vr0.z);

        const V3d vl = sources.load_vertex(j, n_verts - 1);
        const V3f rl = to_f32(xp - vl);
        const float dl = tenuon::core::dot(rl, rl);
        const V3f vrl = eval_biot_savart_ray_from_r<float, Reg>(
            rl, dl, vertex_norm(dl), ray_d, rc2_eff);
        acc.x += static_cast<double>(vrl.x);
        acc.y += static_cast<double>(vrl.y);
        acc.z += static_cast<double>(vrl.z);

        const double inv_4pi = tenuon::core::Math<double>::inv_4pi();
        return {
            static_cast<float>(acc.x * inv_4pi),
            static_cast<float>(acc.y * inv_4pi),
            static_cast<float>(acc.z * inv_4pi)};
    }

    V3d v_prev = sources.load_vertex(j, 0);
    V3f r_prev = to_f32(xp - v_prev);
    float d_prev = tenuon::core::dot(r_prev, r_prev);
    float n_prev = vertex_norm(d_prev);
    if (include_rays) {
        const V3f vr = eval_biot_savart_ray_from_r<float, Reg>(
            r_prev, d_prev, n_prev, ray_d, rc2_eff);
        acc.x -= static_cast<double>(vr.x);
        acc.y -= static_cast<double>(vr.y);
        acc.z -= static_cast<double>(vr.z);
    }

    #if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    #pragma unroll 1
    #endif
    for (tenuon::core::Index m = 1; m < n_verts; ++m) {
        const V3d v_cur = sources.load_vertex(j, m);
        const V3f r_cur = to_f32(xp - v_cur);
        const float d_cur = tenuon::core::dot(r_cur, r_cur);
        const float n_cur = vertex_norm(d_cur);
        const V3f seg_r0 = to_f32(v_cur - v_prev);
        const float r0_sq = tenuon::core::dot(seg_r0, seg_r0);
        if (r0_sq > 0.0f) {
            const V3f vs = eval_biot_savart_segment_from_r<float, Reg>(
                r_prev, d_prev, n_prev, r_cur, d_cur, n_cur, seg_r0, r0_sq, rc2_eff);
            acc.x += static_cast<double>(vs.x);
            acc.y += static_cast<double>(vs.y);
            acc.z += static_cast<double>(vs.z);
        }
        v_prev = v_cur;
        r_prev = r_cur;
        d_prev = d_cur;
        n_prev = n_cur;
    }

    if (include_rays) {
        const V3f vr = eval_biot_savart_ray_from_r<float, Reg>(
            r_prev, d_prev, n_prev, ray_d, rc2_eff);
        acc.x += static_cast<double>(vr.x);
        acc.y += static_cast<double>(vr.y);
        acc.z += static_cast<double>(vr.z);
    }
    const double inv_4pi = tenuon::core::Math<double>::inv_4pi();
    return {
        static_cast<float>(acc.x * inv_4pi),
        static_cast<float>(acc.y * inv_4pi),
        static_cast<float>(acc.z * inv_4pi)};
}

namespace detail {

template <typename Real, Regularization Reg>
void biot_savart_open_polyline_eval_cpu_reg(
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::Vec3AoS<Real> out,
    bool include_segments,
    bool include_rays,
    bool use_fp64,
    int num_threads) {
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    run_parallel_rows(nt, ns, num_threads, [&](tenuon::core::Index i) {
        const auto xp = targets.load(i);
        if (use_fp64) {
            tenuon::core::Vec3<double> acc = tenuon::core::Vec3<double>::zero();
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                const Real rc2_eff = effective_rc2_any(
                    load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                    i, j, sources.src_group, sources.src_group_i64, target_core);
                const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
                const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
                    xp, sources, j, ray_d, rc2_eff, include_segments, include_rays) *
                    load_source_weight(sources.weight, j);
                acc.x += static_cast<double>(v.x);
                acc.y += static_cast<double>(v.y);
                acc.z += static_cast<double>(v.z);
            }
            out.store(i, {static_cast<Real>(acc.x), static_cast<Real>(acc.y), static_cast<Real>(acc.z)});
        } else {
            NeumaierVec3<Real> acc = NeumaierVec3<Real>::zero();
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                const Real rc2_eff = effective_rc2_any(
                    load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                    i, j, sources.src_group, sources.src_group_i64, target_core);
                const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
                const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
                    xp, sources, j, ray_d, rc2_eff, include_segments, include_rays) *
                    load_source_weight(sources.weight, j);
                acc.add(v);
            }
            out.store(i, acc.result());
        }
    });
}

template <typename Real, Regularization Reg>
void biot_savart_open_polyline_matrix_cpu_reg(
    OrientedTargetView<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::MatrixView<Real> out,
    bool include_segments,
    bool include_rays,
    bool scatter,
    int num_threads) {
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    run_parallel_rows(nt, ns, num_threads, [&](tenuon::core::Index i) {
        const auto tgt = targets.load(i);
        if (scatter) {
            for (tenuon::core::Index c = 0; c < out.cols; ++c) {
                out.at(i, c) = Real(0);
            }
        }
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const Real rc2_eff = effective_rc2_any(
                load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                i, j, sources.src_group, sources.src_group_i64, target_core);
            const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
            const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
                tgt.pos, sources, j, ray_d, rc2_eff, include_segments, include_rays);
            const Real val = load_source_weight(sources.weight, j) *
                tenuon::core::dot(v, tgt.normal);
            if (scatter) {
                out.at(i, sources.load_col_index(j)) += val;
            } else {
                out.at(i, j) = val;
            }
        }
    });
}

template <typename Real, Regularization Reg>
void biot_savart_open_polyline_tensor_cpu_reg(
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    Real* TENUON_RESTRICT out,
    tenuon::core::Index n_cols,
    bool scatter,
    bool include_segments,
    bool include_rays,
    int num_threads) {
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index out_cols = scatter ? n_cols : ns;
    run_parallel_rows(nt, ns, num_threads, [&](tenuon::core::Index i) {
        const auto xp = targets.load(i);
        Real* row_out = out + static_cast<std::size_t>(i) * static_cast<std::size_t>(out_cols) * 3U;
        if (scatter) {
            for (tenuon::core::Index c = 0; c < out_cols; ++c) {
                const std::size_t off = static_cast<std::size_t>(c) * 3U;
                row_out[off] = Real(0);
                row_out[off + 1U] = Real(0);
                row_out[off + 2U] = Real(0);
            }
        }
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const Real rc2_eff = effective_rc2_any(
                load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                i, j, sources.src_group, sources.src_group_i64, target_core);
            const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
            const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
                xp, sources, j, ray_d, rc2_eff, include_segments, include_rays) *
                load_source_weight(sources.weight, j);
            if (scatter) {
                const std::size_t off = static_cast<std::size_t>(sources.load_col_index(j)) * 3U;
                row_out[off] += v.x;
                row_out[off + 1U] += v.y;
                row_out[off + 2U] += v.z;
            } else {
                const std::size_t off = static_cast<std::size_t>(j) * 3U;
                row_out[off] = v.x;
                row_out[off + 1U] = v.y;
                row_out[off + 2U] = v.z;
            }
        }
    });
}

template <Regularization Reg>
void biot_savart_open_polyline_eval_mixed_f64_f32_cpu_reg(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::Vec3AoS<float> out,
    bool include_segments,
    bool include_rays,
    int num_threads) {
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    tenuon::core::parallel_for(
        nt, num_threads,
        [&](tenuon::core::Index i) {
            const auto xp = targets.load(i);
            tenuon::core::Vec3<double> acc = tenuon::core::Vec3<double>::zero();
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                const double rc2_eff = effective_rc2_any(
                    load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                    i, j, sources.src_group, sources.src_group_i64, target_core);
                const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
                const auto v = eval_biot_savart_open_polyline_view_mixed_f64_f32<Reg>(
                    xp, sources, j, ray_d, rc2_eff, include_segments, include_rays);
                const double w = load_source_weight(sources.weight, j);
                acc.x += static_cast<double>(v.x) * w;
                acc.y += static_cast<double>(v.y) * w;
                acc.z += static_cast<double>(v.z) * w;
            }
            out.store(i, {
                static_cast<float>(acc.x),
                static_cast<float>(acc.y),
                static_cast<float>(acc.z)});
        },
        tenuon::core::CpuSchedule::Dynamic);
}

template <Regularization Reg>
void biot_savart_open_polyline_matrix_mixed_f64_f32_cpu_reg(
    OrientedTargetView<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::MatrixView<float> out,
    bool include_segments,
    bool include_rays,
    bool scatter,
    int num_threads) {
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    tenuon::core::parallel_for(
        nt, num_threads,
        [&](tenuon::core::Index i) {
            const auto tgt = targets.load(i);
            if (scatter) {
                for (tenuon::core::Index c = 0; c < out.cols; ++c) {
                    out.at(i, c) = 0.0f;
                }
            }
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                const double rc2_eff = effective_rc2_any(
                    load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                    i, j, sources.src_group, sources.src_group_i64, target_core);
                const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
                const auto v = eval_biot_savart_open_polyline_view_mixed_f64_f32<Reg>(
                    tgt.pos, sources, j, ray_d, rc2_eff, include_segments, include_rays);
                const double w = load_source_weight(sources.weight, j);
                const double val = w * (static_cast<double>(v.x) * tgt.normal.x +
                                        static_cast<double>(v.y) * tgt.normal.y +
                                        static_cast<double>(v.z) * tgt.normal.z);
                if (scatter) {
                    const tenuon::core::Index c = sources.load_col_index(j);
                    out.at(i, c) = static_cast<float>(static_cast<double>(out.at(i, c)) + val);
                } else {
                    out.at(i, j) = static_cast<float>(val);
                }
            }
        },
        tenuon::core::CpuSchedule::Dynamic);
}

template <Regularization Reg>
void biot_savart_open_polyline_tensor_mixed_f64_f32_cpu_reg(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    float* TENUON_RESTRICT out,
    tenuon::core::Index n_cols,
    bool scatter,
    bool include_segments,
    bool include_rays,
    int num_threads) {
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index out_cols = scatter ? n_cols : ns;
    tenuon::core::parallel_for(
        nt, num_threads,
        [&](tenuon::core::Index i) {
            const auto xp = targets.load(i);
            float* row_out = out + static_cast<std::size_t>(i) * static_cast<std::size_t>(out_cols) * 3U;
            if (scatter) {
                for (tenuon::core::Index c = 0; c < out_cols; ++c) {
                    const std::size_t off = static_cast<std::size_t>(c) * 3U;
                    row_out[off] = 0.0f;
                    row_out[off + 1U] = 0.0f;
                    row_out[off + 2U] = 0.0f;
                }
            }
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                const double rc2_eff = effective_rc2_any(
                    load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                    i, j, sources.src_group, sources.src_group_i64, target_core);
                const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
                const auto v = eval_biot_savart_open_polyline_view_mixed_f64_f32<Reg>(
                    xp, sources, j, ray_d, rc2_eff, include_segments, include_rays);
                const double w = load_source_weight(sources.weight, j);
                if (scatter) {
                    const std::size_t off = static_cast<std::size_t>(sources.load_col_index(j)) * 3U;
                    row_out[off] = static_cast<float>(static_cast<double>(row_out[off]) + static_cast<double>(v.x) * w);
                    row_out[off + 1U] = static_cast<float>(static_cast<double>(row_out[off + 1U]) + static_cast<double>(v.y) * w);
                    row_out[off + 2U] = static_cast<float>(static_cast<double>(row_out[off + 2U]) + static_cast<double>(v.z) * w);
                } else {
                    const std::size_t off = static_cast<std::size_t>(j) * 3U;
                    row_out[off] = static_cast<float>(static_cast<double>(v.x) * w);
                    row_out[off + 1U] = static_cast<float>(static_cast<double>(v.y) * w);
                    row_out[off + 2U] = static_cast<float>(static_cast<double>(v.z) * w);
                }
            }
        },
        tenuon::core::CpuSchedule::Dynamic);
}

}  // namespace detail

/// CPU scalar open-polyline Biot-Savart velocity sum.
template <typename Real>
void biot_savart_open_polyline_eval_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::Vec3AoS<Real> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    AccumulateMode acc_mode = AccumulateMode::Auto,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    detail::validate_open_polyline_args(sources, include_rays);
    if (targets.size <= 0) {
        return;
    }
    const bool use_fp64 = (acc_mode == AccumulateMode::Float64) || std::is_same_v<Real, double>;
    switch (reg) {
        case Regularization::FiniteScully:
            detail::biot_savart_open_polyline_eval_cpu_reg<Real, Regularization::FiniteScully>(
                targets, sources, target_core, out, include_segments, include_rays, use_fp64, num_threads);
            return;
        case Regularization::Algebraic:
            detail::biot_savart_open_polyline_eval_cpu_reg<Real, Regularization::Algebraic>(
                targets, sources, target_core, out, include_segments, include_rays, use_fp64, num_threads);
            return;
        case Regularization::Cutoff:
            detail::biot_savart_open_polyline_eval_cpu_reg<Real, Regularization::Cutoff>(
                targets, sources, target_core, out, include_segments, include_rays, use_fp64, num_threads);
            return;
    }
}

/// CPU scalar open-polyline normal-projected influence matrix with optional column scatter.
template <typename Real>
void biot_savart_open_polyline_matrix_cpu(
    OrientedTargetView<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::MatrixView<Real> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    detail::validate_open_polyline_args(sources, include_rays);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (out.rows != nt) {
        throw std::invalid_argument("out.rows must match targets.size");
    }
    const bool scatter = sources.has_col_index();
    if (!scatter && out.cols != ns) {
        throw std::invalid_argument("out.cols must match sources.size when col_index is null");
    }
    if (scatter) {
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const auto c = sources.load_col_index(j);
            if (c < 0 || c >= out.cols) {
                throw std::invalid_argument("col_index entry is out of range for out.cols");
            }
        }
    }
    if (nt <= 0) {
        return;
    }
    switch (reg) {
        case Regularization::FiniteScully:
            detail::biot_savart_open_polyline_matrix_cpu_reg<Real, Regularization::FiniteScully>(
                targets, sources, target_core, out, include_segments, include_rays, scatter, num_threads);
            return;
        case Regularization::Algebraic:
            detail::biot_savart_open_polyline_matrix_cpu_reg<Real, Regularization::Algebraic>(
                targets, sources, target_core, out, include_segments, include_rays, scatter, num_threads);
            return;
        case Regularization::Cutoff:
            detail::biot_savart_open_polyline_matrix_cpu_reg<Real, Regularization::Cutoff>(
                targets, sources, target_core, out, include_segments, include_rays, scatter, num_threads);
            return;
    }
}

/// CPU scalar open-polyline full velocity tensor of shape (N_t, N_s, 3)
/// or column-scattered tensor of shape (N_t, n_cols, 3) when col_index is set.
template <typename Real>
void biot_savart_open_polyline_tensor_cpu(
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    Real* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads = 0,
    tenuon::core::Index n_cols = -1) {
    tenuon::core::validate_num_threads(num_threads);
    detail::validate_open_polyline_args(sources, include_rays);
    const bool scatter = sources.has_col_index();
    const tenuon::core::Index out_cols = scatter ? n_cols : sources.size;
    if (scatter && out_cols < 0) {
        throw std::invalid_argument("n_cols must be non-negative when col_index is provided");
    }
    if (scatter) {
        for (tenuon::core::Index j = 0; j < sources.size; ++j) {
            const auto c = sources.load_col_index(j);
            if (c < 0 || c >= out_cols) {
                throw std::invalid_argument("col_index entry is out of range for n_cols");
            }
        }
    }
    if (targets.size <= 0 || out_cols <= 0) {
        return;
    }
    switch (reg) {
        case Regularization::FiniteScully:
            detail::biot_savart_open_polyline_tensor_cpu_reg<Real, Regularization::FiniteScully>(
                targets, sources, target_core, out, out_cols, scatter,
                include_segments, include_rays, num_threads);
            return;
        case Regularization::Algebraic:
            detail::biot_savart_open_polyline_tensor_cpu_reg<Real, Regularization::Algebraic>(
                targets, sources, target_core, out, out_cols, scatter,
                include_segments, include_rays, num_threads);
            return;
        case Regularization::Cutoff:
            detail::biot_savart_open_polyline_tensor_cpu_reg<Real, Regularization::Cutoff>(
                targets, sources, target_core, out, out_cols, scatter,
                include_segments, include_rays, num_threads);
            return;
    }
}

/// CPU mixed FP64-geometry / FP32-compute open-polyline velocity sum.
inline void biot_savart_open_polyline_eval_mixed_f64_f32_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::Vec3AoS<float> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    detail::validate_open_polyline_args(sources, include_rays);
    if (targets.size <= 0) {
        return;
    }
    switch (reg) {
        case Regularization::FiniteScully:
            detail::biot_savart_open_polyline_eval_mixed_f64_f32_cpu_reg<Regularization::FiniteScully>(
                targets, sources, target_core, out, include_segments, include_rays, num_threads);
            return;
        case Regularization::Algebraic:
            detail::biot_savart_open_polyline_eval_mixed_f64_f32_cpu_reg<Regularization::Algebraic>(
                targets, sources, target_core, out, include_segments, include_rays, num_threads);
            return;
        case Regularization::Cutoff:
            detail::biot_savart_open_polyline_eval_mixed_f64_f32_cpu_reg<Regularization::Cutoff>(
                targets, sources, target_core, out, include_segments, include_rays, num_threads);
            return;
    }
}

/// CPU mixed FP64-geometry / FP32-compute open-polyline influence matrix.
inline void biot_savart_open_polyline_matrix_mixed_f64_f32_cpu(
    OrientedTargetView<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::MatrixView<float> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    detail::validate_open_polyline_args(sources, include_rays);
    if (out.rows != targets.size) {
        throw std::invalid_argument("out.rows must match targets.size");
    }
    const bool scatter = sources.has_col_index();
    if (!scatter && out.cols != sources.size) {
        throw std::invalid_argument("out.cols must match sources.size when col_index is null");
    }
    if (scatter) {
        for (tenuon::core::Index j = 0; j < sources.size; ++j) {
            const auto c = sources.load_col_index(j);
            if (c < 0 || c >= out.cols) {
                throw std::invalid_argument("col_index entry is out of range for out.cols");
            }
        }
    }
    if (targets.size <= 0) {
        return;
    }
    switch (reg) {
        case Regularization::FiniteScully:
            detail::biot_savart_open_polyline_matrix_mixed_f64_f32_cpu_reg<Regularization::FiniteScully>(
                targets, sources, target_core, out, include_segments, include_rays, scatter, num_threads);
            return;
        case Regularization::Algebraic:
            detail::biot_savart_open_polyline_matrix_mixed_f64_f32_cpu_reg<Regularization::Algebraic>(
                targets, sources, target_core, out, include_segments, include_rays, scatter, num_threads);
            return;
        case Regularization::Cutoff:
            detail::biot_savart_open_polyline_matrix_mixed_f64_f32_cpu_reg<Regularization::Cutoff>(
                targets, sources, target_core, out, include_segments, include_rays, scatter, num_threads);
            return;
    }
}

/// CPU mixed FP64-geometry / FP32-compute open-polyline velocity tensor.
inline void biot_savart_open_polyline_tensor_mixed_f64_f32_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    float* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    int num_threads = 0,
    tenuon::core::Index n_cols = -1) {
    tenuon::core::validate_num_threads(num_threads);
    detail::validate_open_polyline_args(sources, include_rays);
    const bool scatter = sources.has_col_index();
    const tenuon::core::Index out_cols = scatter ? n_cols : sources.size;
    if (scatter && out_cols < 0) {
        throw std::invalid_argument("n_cols must be non-negative when col_index is provided");
    }
    if (scatter) {
        for (tenuon::core::Index j = 0; j < sources.size; ++j) {
            const auto c = sources.load_col_index(j);
            if (c < 0 || c >= out_cols) {
                throw std::invalid_argument("col_index entry is out of range for n_cols");
            }
        }
    }
    if (targets.size <= 0 || out_cols <= 0) {
        return;
    }
    switch (reg) {
        case Regularization::FiniteScully:
            detail::biot_savart_open_polyline_tensor_mixed_f64_f32_cpu_reg<Regularization::FiniteScully>(
                targets, sources, target_core, out, out_cols, scatter,
                include_segments, include_rays, num_threads);
            return;
        case Regularization::Algebraic:
            detail::biot_savart_open_polyline_tensor_mixed_f64_f32_cpu_reg<Regularization::Algebraic>(
                targets, sources, target_core, out, out_cols, scatter,
                include_segments, include_rays, num_threads);
            return;
        case Regularization::Cutoff:
            detail::biot_savart_open_polyline_tensor_mixed_f64_f32_cpu_reg<Regularization::Cutoff>(
                targets, sources, target_core, out, out_cols, scatter,
                include_segments, include_rays, num_threads);
            return;
    }
}

#if TENUON_GPU_DEVICE_COMPILATION
namespace detail {

template <typename Real>
struct Line2DPacked {
    Real px;
    Real py;
    Real pz;
    Real gamma;
    Real rc2;
    std::int64_t group;
};

template <typename Real, int BLOCK_SIZE, int TILE_SIZE, bool UseFp64 = true>
__global__ void biot_savart_2d_proj_tiled_kernel(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    Real* TENUON_RESTRICT out) {
    __shared__ Line2DPacked<Real> sh_src[TILE_SIZE];

    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * BLOCK_SIZE + threadIdx.x);
    const bool valid_i = (i < nt);
    const Real inv_2pi = Real(2) * tenuon::core::Math<Real>::inv_4pi();
    const bool has_tg = (target_core.target_group != nullptr) || (target_core.target_group_i64 != nullptr);
    const bool has_sg = (sources.src_group != nullptr) || (sources.src_group_i64 != nullptr);

    tenuon::core::Vec3<Real> q = tenuon::core::Vec3<Real>::zero();
    tenuon::core::Vec3<Real> n = tenuon::core::Vec3<Real>::zero();
    std::int64_t t_grp = 0;
    Real t_rc2 = Real(0);
    if (valid_i) {
        const auto tgt = targets.load(i);
        q = tgt.pos;
        n = tgt.normal;
        if (target_core.use_cross_group && has_tg && target_core.target_rc2 != nullptr) {
            t_grp = load_group_id(target_core.target_group, target_core.target_group_i64, i);
            t_rc2 = target_core.target_rc2[i];
        }
    }

    using AccT = std::conditional_t<UseFp64, double, Real>;
    AccT acc = AccT(0);
    AccT comp = AccT(0);
    for (tenuon::core::Index tile = 0; tile < ns; tile += TILE_SIZE) {
        for (int idx = static_cast<int>(threadIdx.x); idx < TILE_SIZE; idx += BLOCK_SIZE) {
            const tenuon::core::Index j = tile + static_cast<tenuon::core::Index>(idx);
            if (j < ns) {
                const std::size_t off = static_cast<std::size_t>(j) * 3U;
                sh_src[idx] = {
                    sources.sources[off],
                    sources.sources[off + 1U],
                    sources.sources[off + 2U],
                    sources.strength[j],
                    load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                    has_sg ? load_group_id(sources.src_group, sources.src_group_i64, j) : 0,
                };
            }
        }
        __syncthreads();

        const tenuon::core::Index tile_len =
            (tile + TILE_SIZE <= ns) ? TILE_SIZE : (ns - tile);
        if (valid_i) {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                const Line2DPacked<Real>& s = sh_src[k];
                const tenuon::core::Vec3<Real> r{q.x - s.px, q.y - s.py, q.z - s.pz};
                const tenuon::core::Vec3<Real> v = tenuon::core::cross(axis, r);
                Real rc2_eff = s.rc2;
                if (target_core.use_cross_group &&
                    has_tg &&
                    target_core.target_rc2 != nullptr &&
                    has_sg &&
                    t_grp != s.group) {
                    rc2_eff += t_rc2;
                }
                const Real denom = tenuon::core::dot(r, r) + rc2_eff;
                if (denom > Real(0)) {
                    const Real fac = inv_2pi * s.gamma / denom;
                    const Real term = tenuon::core::dot(v, n) * fac;
                    if constexpr (UseFp64) {
                        acc += static_cast<double>(term);
                    } else {
                        NeumaierVec3<Real>::add_scalar(acc, comp, term);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_i) {
        using M = tenuon::core::Math<Real>;
        const bool nan_q = (ns > 0) && (M::isnan(q.x) || M::isnan(q.y) || M::isnan(q.z));
        out[i] = nan_q
            ? std::numeric_limits<Real>::quiet_NaN()
            : (UseFp64 ? static_cast<Real>(acc) : static_cast<Real>(acc + comp));
    }
}

template <typename Real, Regularization Reg, bool UseCompensated, bool UseFp64>
__global__ void biot_savart_open_polyline_eval_kernel(
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::Vec3AoS<Real> out,
    bool include_segments,
    bool include_rays) {
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= targets.size) {
        return;
    }
    const auto xp = targets.load(i);

    if constexpr (UseCompensated) {
        NeumaierVec3<Real> acc = NeumaierVec3<Real>::zero();
        for (tenuon::core::Index j = 0; j < sources.size; ++j) {
            const Real rc2_eff = effective_rc2_any(
                load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                i, j, sources.src_group, sources.src_group_i64, target_core);
            const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
            const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
                xp, sources, j, ray_d, rc2_eff, include_segments, include_rays) *
                load_source_weight(sources.weight, j);
            acc.add(v);
        }
        out.store(i, acc.result());
    } else {
        using AccT = std::conditional_t<UseFp64, double, Real>;
        tenuon::core::Vec3<AccT> acc = tenuon::core::Vec3<AccT>::zero();
        for (tenuon::core::Index j = 0; j < sources.size; ++j) {
            const Real rc2_eff = effective_rc2_any(
                load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                i, j, sources.src_group, sources.src_group_i64, target_core);
            const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
            const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
                xp, sources, j, ray_d, rc2_eff, include_segments, include_rays) *
                load_source_weight(sources.weight, j);
            acc.x += static_cast<AccT>(v.x);
            acc.y += static_cast<AccT>(v.y);
            acc.z += static_cast<AccT>(v.z);
        }
        out.store(i, {static_cast<Real>(acc.x), static_cast<Real>(acc.y), static_cast<Real>(acc.z)});
    }
}

template <typename Real, Regularization Reg>
__global__ void biot_savart_open_polyline_matrix_kernel(
    OrientedTargetView<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::MatrixView<Real> out,
    bool include_segments,
    bool include_rays) {
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= targets.size) {
        return;
    }
    const auto tgt = targets.load(i);
    const bool scatter = sources.has_col_index();
    if (scatter) {
        for (tenuon::core::Index c = 0; c < out.cols; ++c) {
            out.at(i, c) = Real(0);
        }
    }
    for (tenuon::core::Index j = 0; j < sources.size; ++j) {
        const Real rc2_eff = effective_rc2_any(
            load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
            i, j, sources.src_group, sources.src_group_i64, target_core);
        const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
        const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
            tgt.pos, sources, j, ray_d, rc2_eff, include_segments, include_rays);
        const Real val = load_source_weight(sources.weight, j) * tenuon::core::dot(v, tgt.normal);
        if (scatter) {
            const tenuon::core::Index c = sources.load_col_index(j);
            if (c >= 0 && c < out.cols) {
                out.at(i, c) += val;
            }
        } else {
            out.at(i, j) = val;
        }
    }
}

template <typename Real, Regularization Reg>
__global__ void biot_savart_open_polyline_tensor_kernel(
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    Real* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays) {
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= targets.size) {
        return;
    }
    const auto xp = targets.load(i);
    Real* row_out = out + static_cast<std::size_t>(i) * static_cast<std::size_t>(sources.size) * 3U;
    for (tenuon::core::Index j = 0; j < sources.size; ++j) {
        const Real rc2_eff = effective_rc2_any(
            load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
            i, j, sources.src_group, sources.src_group_i64, target_core);
        const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
        const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
            xp, sources, j, ray_d, rc2_eff, include_segments, include_rays) *
            load_source_weight(sources.weight, j);
        const std::size_t off = static_cast<std::size_t>(j) * 3U;
        row_out[off] = v.x;
        row_out[off + 1U] = v.y;
        row_out[off + 2U] = v.z;
    }
}

/// Source-split kernel for the projected 2D sums: one warp per target, the
/// lanes share the source range, and the lane sums are combined in lane order
/// (deterministic). Uses FP64 accumulation when UseFp64 is true, or Neumaier
/// compensated FP32 accumulation otherwise.
template <typename Real, int BLOCK_SIZE, int LANES = 32, bool UseFp64 = true>
__global__ void __launch_bounds__(BLOCK_SIZE) biot_savart_2d_proj_split_kernel(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    Real* TENUON_RESTRICT out) {
    static_assert(BLOCK_SIZE % LANES == 0 && LANES % 32 == 0, "LANES must divide BLOCK_SIZE");
    using AccT = std::conditional_t<UseFp64, double, Real>;
    constexpr int kGroups = BLOCK_SIZE / LANES;
    __shared__ AccT sh_acc[kGroups][LANES];
    __shared__ AccT sh_comp[UseFp64 ? 1 : kGroups][UseFp64 ? 1 : LANES];
    const int warp = static_cast<int>(threadIdx.x) / LANES;
    const int lane = static_cast<int>(threadIdx.x) % LANES;
    const tenuon::core::Index i = static_cast<tenuon::core::Index>(blockIdx.x) * kGroups + warp;
    const bool valid = (i < targets.size);
    const Real inv_2pi = Real(2) * tenuon::core::Math<Real>::inv_4pi();
    const bool has_tg = (target_core.target_group != nullptr) || (target_core.target_group_i64 != nullptr);
    const bool has_sg = (sources.src_group != nullptr) || (sources.src_group_i64 != nullptr);
    const bool cross = target_core.use_cross_group && has_tg && target_core.target_rc2 != nullptr && has_sg;
    AccT acc = AccT(0);
    AccT comp = AccT(0);
    if (valid) {
        const auto tgt = targets.load(i);
        const std::int64_t t_grp =
            cross ? load_group_id(target_core.target_group, target_core.target_group_i64, i) : 0;
        const Real t_rc2 = cross ? target_core.target_rc2[i] : Real(0);
        for (tenuon::core::Index j = lane; j < sources.size; j += LANES) {
            const std::size_t off = static_cast<std::size_t>(j) * 3U;
            const tenuon::core::Vec3<Real> r{
                tgt.pos.x - sources.sources[off],
                tgt.pos.y - sources.sources[off + 1U],
                tgt.pos.z - sources.sources[off + 2U]};
            const tenuon::core::Vec3<Real> v = tenuon::core::cross(axis, r);
            Real rc2_eff = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
            if (cross && t_grp != load_group_id(sources.src_group, sources.src_group_i64, j)) {
                rc2_eff += t_rc2;
            }
            const Real denom = tenuon::core::dot(r, r) + rc2_eff;
            if (denom > Real(0)) {
                const Real fac = inv_2pi * sources.strength[j] / denom;
                const Real term = tenuon::core::dot(v, tgt.normal) * fac;
                if constexpr (UseFp64) {
                    acc += static_cast<double>(term);
                } else {
                    NeumaierVec3<Real>::add_scalar(acc, comp, term);
                }
            }
        }
    }
    sh_acc[warp][lane] = acc;
    if constexpr (!UseFp64) {
        sh_comp[warp][lane] = comp;
    }
    if constexpr (LANES == 32) {
        TENUON_SYNCWARP();
    } else {
        __syncthreads();
    }
    if (valid && lane == 0) {
        using M = tenuon::core::Math<Real>;
        const auto tgt = targets.load(i);
        const bool nan_q = (sources.size > 0) &&
            (M::isnan(tgt.pos.x) || M::isnan(tgt.pos.y) || M::isnan(tgt.pos.z));
        if (nan_q) {
            out[i] = std::numeric_limits<Real>::quiet_NaN();
            return;
        }
        AccT total = sh_acc[warp][0];
        AccT total_c = UseFp64 ? AccT(0) : sh_comp[warp][0];
        for (int q = 1; q < LANES; ++q) {
            if constexpr (UseFp64) {
                total += sh_acc[warp][q];
            } else {
                NeumaierVec3<Real>::add_scalar(total, total_c, sh_acc[warp][q]);
                total_c += sh_comp[warp][q];
            }
        }
        out[i] = UseFp64 ? static_cast<Real>(total) : static_cast<Real>(total + total_c);
    }
}

/// Mixed FP64-geometry / FP32-compute tiled kernel for 2D projected Biot-Savart.
template <int BLOCK_SIZE, int TILE_SIZE>
__global__ void __launch_bounds__(BLOCK_SIZE) biot_savart_2d_proj_mixed_f64_f32_tiled_kernel(
    OrientedTargetView<double> targets,
    Line2DSourceView<double> sources,
    tenuon::core::Vec3<double> axis,
    TargetCoreView<double> target_core,
    float* TENUON_RESTRICT out) {
    __shared__ Line2DPacked<double> sh_src[TILE_SIZE];

    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * BLOCK_SIZE + threadIdx.x);
    const bool valid_i = (i < nt);
    const float inv_2pi = 2.0f * tenuon::core::Math<float>::inv_4pi();
    const tenuon::core::Vec3<float> axis_f{
        static_cast<float>(axis.x), static_cast<float>(axis.y), static_cast<float>(axis.z)};
    const bool has_tg = (target_core.target_group != nullptr) || (target_core.target_group_i64 != nullptr);
    const bool has_sg = (sources.src_group != nullptr) || (sources.src_group_i64 != nullptr);

    tenuon::core::Vec3<double> q = tenuon::core::Vec3<double>::zero();
    tenuon::core::Vec3<float> n_f = tenuon::core::Vec3<float>::zero();
    std::int64_t t_grp = 0;
    double t_rc2 = 0.0;
    if (valid_i) {
        const auto tgt = targets.load(i);
        q = tgt.pos;
        n_f = {
            static_cast<float>(tgt.normal.x),
            static_cast<float>(tgt.normal.y),
            static_cast<float>(tgt.normal.z)};
        if (target_core.use_cross_group && has_tg && target_core.target_rc2 != nullptr) {
            t_grp = load_group_id(target_core.target_group, target_core.target_group_i64, i);
            t_rc2 = target_core.target_rc2[i];
        }
    }

    double acc = 0.0;
    for (tenuon::core::Index tile = 0; tile < ns; tile += TILE_SIZE) {
        for (int idx = static_cast<int>(threadIdx.x); idx < TILE_SIZE; idx += BLOCK_SIZE) {
            const tenuon::core::Index j = tile + static_cast<tenuon::core::Index>(idx);
            if (j < ns) {
                const std::size_t off = static_cast<std::size_t>(j) * 3U;
                sh_src[idx] = {
                    sources.sources[off],
                    sources.sources[off + 1U],
                    sources.sources[off + 2U],
                    sources.strength[j],
                    load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                    has_sg ? load_group_id(sources.src_group, sources.src_group_i64, j) : 0,
                };
            }
        }
        __syncthreads();

        const tenuon::core::Index tile_len =
            (tile + TILE_SIZE <= ns) ? TILE_SIZE : (ns - tile);
        if (valid_i) {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                const Line2DPacked<double>& s = sh_src[k];
                const tenuon::core::Vec3<float> r{
                    static_cast<float>(q.x - s.px),
                    static_cast<float>(q.y - s.py),
                    static_cast<float>(q.z - s.pz)};
                const tenuon::core::Vec3<float> v = tenuon::core::cross(axis_f, r);
                double rc2_eff_d = s.rc2;
                if (target_core.use_cross_group &&
                    has_tg &&
                    target_core.target_rc2 != nullptr &&
                    has_sg &&
                    t_grp != s.group) {
                    rc2_eff_d += t_rc2;
                }
                const float denom = tenuon::core::dot(r, r) + static_cast<float>(rc2_eff_d);
                if (denom > 0.0f) {
                    const float fac = inv_2pi * static_cast<float>(s.gamma) / denom;
                    acc += static_cast<double>(tenuon::core::dot(v, n_f) * fac);
                }
            }
        }
        __syncthreads();
    }

    if (valid_i) {
        using M = tenuon::core::Math<double>;
        const bool nan_q = (ns > 0) && (M::isnan(q.x) || M::isnan(q.y) || M::isnan(q.z));
        out[i] = nan_q ? std::numeric_limits<float>::quiet_NaN() : static_cast<float>(acc);
    }
}

/// Source-split kernel for mixed FP64-geometry / FP32-compute 2D projected sums.
template <int BLOCK_SIZE, int LANES = 32>
__global__ void __launch_bounds__(BLOCK_SIZE) biot_savart_2d_proj_mixed_f64_f32_split_kernel(
    OrientedTargetView<double> targets,
    Line2DSourceView<double> sources,
    tenuon::core::Vec3<double> axis,
    TargetCoreView<double> target_core,
    float* TENUON_RESTRICT out) {
    static_assert(BLOCK_SIZE % LANES == 0 && LANES % 32 == 0, "LANES must divide BLOCK_SIZE");
    constexpr int kGroups = BLOCK_SIZE / LANES;
    __shared__ double sh_acc[kGroups][LANES];
    const int warp = static_cast<int>(threadIdx.x) / LANES;
    const int lane = static_cast<int>(threadIdx.x) % LANES;
    const tenuon::core::Index i = static_cast<tenuon::core::Index>(blockIdx.x) * kGroups + warp;
    const bool valid = (i < targets.size);
    const float inv_2pi = 2.0f * tenuon::core::Math<float>::inv_4pi();
    const tenuon::core::Vec3<float> axis_f{
        static_cast<float>(axis.x), static_cast<float>(axis.y), static_cast<float>(axis.z)};
    const bool has_tg = (target_core.target_group != nullptr) || (target_core.target_group_i64 != nullptr);
    const bool has_sg = (sources.src_group != nullptr) || (sources.src_group_i64 != nullptr);
    const bool cross = target_core.use_cross_group && has_tg && target_core.target_rc2 != nullptr && has_sg;
    double acc = 0.0;
    if (valid) {
        const auto tgt = targets.load(i);
        const tenuon::core::Vec3<float> n_f{
            static_cast<float>(tgt.normal.x),
            static_cast<float>(tgt.normal.y),
            static_cast<float>(tgt.normal.z)};
        const std::int64_t t_grp =
            cross ? load_group_id(target_core.target_group, target_core.target_group_i64, i) : 0;
        const double t_rc2 = cross ? target_core.target_rc2[i] : 0.0;
        for (tenuon::core::Index j = lane; j < sources.size; j += LANES) {
            const std::size_t off = static_cast<std::size_t>(j) * 3U;
            const tenuon::core::Vec3<float> r{
                static_cast<float>(tgt.pos.x - sources.sources[off]),
                static_cast<float>(tgt.pos.y - sources.sources[off + 1U]),
                static_cast<float>(tgt.pos.z - sources.sources[off + 2U])};
            const tenuon::core::Vec3<float> v = tenuon::core::cross(axis_f, r);
            double rc2_eff_d = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
            if (cross && t_grp != load_group_id(sources.src_group, sources.src_group_i64, j)) {
                rc2_eff_d += t_rc2;
            }
            const float denom = tenuon::core::dot(r, r) + static_cast<float>(rc2_eff_d);
            if (denom > 0.0f) {
                const float fac = inv_2pi * static_cast<float>(sources.strength[j]) / denom;
                acc += static_cast<double>(tenuon::core::dot(v, n_f) * fac);
            }
        }
    }
    sh_acc[warp][lane] = acc;
    if constexpr (LANES == 32) {
        TENUON_SYNCWARP();
    } else {
        __syncthreads();
    }
    if (valid && lane == 0) {
        using M = tenuon::core::Math<double>;
        const auto tgt = targets.load(i);
        const bool nan_q = (sources.size > 0) &&
            (M::isnan(tgt.pos.x) || M::isnan(tgt.pos.y) || M::isnan(tgt.pos.z));
        if (nan_q) {
            out[i] = std::numeric_limits<float>::quiet_NaN();
            return;
        }
        double total = sh_acc[warp][0];
        for (int q = 1; q < LANES; ++q) {
            total += sh_acc[warp][q];
        }
        out[i] = static_cast<float>(total);
    }
}

/// Grid size of a flat pair kernel: enough blocks for every pair, capped at a
/// few waves of resident blocks (the kernels use a grid-stride loop).
inline int open_polyline_flat_grid(std::int64_t total, int block_size) {
    const std::int64_t want = (total + block_size - 1) / block_size;
    const std::int64_t cap =
        static_cast<std::int64_t>(tenuon::core::current_device_sm_count()) * 32;
    return static_cast<int>(want < cap ? want : cap);
}

/// Flat tensor kernel: one thread per (target, polyline) pair. The polyline
/// index runs fastest, so a warp writes 96 contiguous output values.
template <typename Real, Regularization Reg, int BLOCK_SIZE>
__global__ void biot_savart_open_polyline_tensor_flat_kernel(
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    Real* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays) {
    const std::int64_t ns = sources.size;
    const std::int64_t total = static_cast<std::int64_t>(targets.size) * ns;
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * BLOCK_SIZE + static_cast<std::int64_t>(threadIdx.x);
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * BLOCK_SIZE) {
        const auto i = static_cast<tenuon::core::Index>(idx / ns);
        const auto j = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(i) * ns);
        const Real rc2_eff = effective_rc2_any(
            load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
            i, j, sources.src_group, sources.src_group_i64, target_core);
        const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
        const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
            targets.load(i), sources, j, ray_d, rc2_eff, include_segments, include_rays) *
            load_source_weight(sources.weight, j);
        const std::size_t off = static_cast<std::size_t>(idx) * 3U;
        out[off] = v.x;
        out[off + 1U] = v.y;
        out[off + 2U] = v.z;
    }
}

/// Flat matrix kernel without column scatter: one thread per entry, with the
/// index order chosen so that neighbouring threads write neighbouring memory.
template <typename Real, Regularization Reg, int BLOCK_SIZE>
__global__ void __launch_bounds__(BLOCK_SIZE) biot_savart_open_polyline_matrix_flat_kernel(
    OrientedTargetView<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::MatrixView<Real> out,
    bool include_segments,
    bool include_rays) {
    const std::int64_t nt = targets.size;
    const std::int64_t ns = sources.size;
    const std::int64_t total = nt * ns;
    const bool col_major = (out.layout == tenuon::core::Layout::ColMajor);
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * BLOCK_SIZE + static_cast<std::int64_t>(threadIdx.x);
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * BLOCK_SIZE) {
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
        const Real rc2_eff = effective_rc2_any(
            load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
            i, j, sources.src_group, sources.src_group_i64, target_core);
        const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
        const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
            tgt.pos, sources, j, ray_d, rc2_eff, include_segments, include_rays);
        out.at(i, j) = load_source_weight(sources.weight, j) * tenuon::core::dot(v, tgt.normal);
    }
}

/// Count the sources of every output column (integer counts, so the result
/// does not depend on the order of the atomic operations).
template <typename Real>
__global__ void open_polyline_column_count_kernel(
    OpenPolylineView<Real> sources,
    tenuon::core::Index n_cols,
    std::int32_t* TENUON_RESTRICT counts) {
    for (tenuon::core::Index j = static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
         j < sources.size;
         j += static_cast<tenuon::core::Index>(gridDim.x * blockDim.x)) {
        const tenuon::core::Index c = sources.load_col_index(j);
        if (c >= 0 && c < n_cols) {
            atomicAdd(&counts[c], 1);
        }
    }
}

#if TENUON_ROCM_DEVICE_COMPILATION
/// Place the sources in the column lists in ascending source order, 32 sources at a time. Only
/// the first 32 lanes of a block call this function. cursor[c] is the next free entry of the
/// list of column c. One ballot for each bit of the column numbers gives the mask of the lanes
/// with the same column. The lower lanes in this mask give the position after the cursor. The
/// lanes of one wave use the same cache and their memory operations keep the program order. So
/// the next group reads the new cursors without a fence.
template <typename Real>
__device__ TENUON_FORCEINLINE void place_sources_by_column(
    const OpenPolylineView<Real>& sources,
    tenuon::core::Index n_cols,
    std::int32_t* cursor,
    std::int32_t* col_src) {
    using tenuon::core::Index;
    const unsigned lane = static_cast<unsigned>(threadIdx.x) % 32U;
    const std::uint32_t lower_lanes = (1U << lane) - 1U;
    const std::uint32_t last_col = static_cast<std::uint32_t>(n_cols - 1);
    const auto load = [&](Index j) {
        const Index c = sources.load_col_index(j < sources.size ? j : 0);
        return (j < sources.size && c >= 0 && c < n_cols) ? static_cast<std::int32_t>(c) : -1;
    };
    if (sources.size <= 0) {
        return;
    }
    std::int32_t c = load(static_cast<Index>(lane));
    for (Index base = 0; base < sources.size; base += 32) {
        // The load of the next group overlaps with the work on this group.
        const std::int32_t c_next = load(base + 32 + static_cast<Index>(lane));
        const bool valid = c >= 0;
        std::uint32_t peers = static_cast<std::uint32_t>(__ballot(valid));
        #pragma unroll 1
        for (int b = 0; b < 32 && (last_col >> b) != 0U; ++b) {
            const bool bit = ((c >> b) & 1) != 0;
            const std::uint32_t with_bit = static_cast<std::uint32_t>(__ballot(bit));
            peers &= bit ? with_bit : ~with_bit;
        }
        if (valid) {
            const std::uint32_t before = peers & lower_lanes;
            const std::int32_t start = cursor[c];
            col_src[start + __popc(before)] = static_cast<std::int32_t>(base) + static_cast<std::int32_t>(lane);
            if (before == 0U) {
                cursor[c] = start + __popc(peers);
            }
        }
        c = c_next;
    }
}
#endif

/// Build the column-to-source lists (compressed sparse columns) in one block.
/// First an exclusive scan of the counts gives the list offsets. Then one
/// warp places the sources in ascending source order inside every list, so
/// the later sums run in the same order as the CPU reference.
/// Reference: G. E. Blelloch, "Prefix sums and their applications", CMU-CS-90-190, 1990.
template <typename Real, int BLOCK_SIZE>
__global__ void __launch_bounds__(BLOCK_SIZE) open_polyline_column_lists_kernel(
    OpenPolylineView<Real> sources,
    tenuon::core::Index n_cols,
    std::int32_t* TENUON_RESTRICT counts_then_cursor,
    std::int32_t* TENUON_RESTRICT col_ptr,
    std::int32_t* TENUON_RESTRICT col_src) {
    __shared__ std::int32_t sh_scan[BLOCK_SIZE];
    __shared__ std::int32_t sh_carry;
    const int t = static_cast<int>(threadIdx.x);
    if (t == 0) {
        sh_carry = 0;
    }
    __syncthreads();
    for (tenuon::core::Index base = 0; base < n_cols; base += BLOCK_SIZE) {
        const tenuon::core::Index c = base + t;
        const std::int32_t v = (c < n_cols) ? counts_then_cursor[c] : 0;
        sh_scan[t] = v;
        __syncthreads();
        for (int off = 1; off < BLOCK_SIZE; off <<= 1) {
            const std::int32_t add = (t >= off) ? sh_scan[t - off] : 0;
            __syncthreads();
            sh_scan[t] += add;
            __syncthreads();
        }
        const std::int32_t excl = sh_carry + sh_scan[t] - v;
        if (c < n_cols) {
            col_ptr[c] = excl;
            counts_then_cursor[c] = excl;
        }
        __syncthreads();
        if (t == BLOCK_SIZE - 1) {
            sh_carry += sh_scan[t];
        }
        __syncthreads();
    }
    if (t == 0) {
        col_ptr[n_cols] = sh_carry;
    }
    __syncthreads();
#if defined(__CUDA_ARCH__)
    if (t < 32) {
        const unsigned lane = static_cast<unsigned>(t);
        const unsigned lt_mask = (1U << lane) - 1U;
        for (tenuon::core::Index base = 0; base < sources.size; base += 32) {
            const tenuon::core::Index j = base + static_cast<tenuon::core::Index>(lane);
            tenuon::core::Index c = -1;
            if (j < sources.size) {
                c = sources.load_col_index(j);
                if (c < 0 || c >= n_cols) {
                    c = -1;
                }
            }
            const unsigned peers = __match_any_sync(0xffffffffU, static_cast<long long>(c));
            const int leader = __ffs(static_cast<int>(peers)) - 1;
            std::int32_t start = 0;
            if (c >= 0 && static_cast<int>(lane) == leader) {
                start = counts_then_cursor[c];
                counts_then_cursor[c] = start + __popc(peers);
            }
            start = tenuon_shfl(start, leader);
            if (c >= 0) {
                col_src[start + __popc(peers & lt_mask)] = static_cast<std::int32_t>(j);
            }
            TENUON_SYNCWARP();
        }
    }
#else
    if (t < 32) {
        place_sources_by_column(sources, n_cols, counts_then_cursor, col_src);
    }
#endif
}

/// Column lists in one kernel for up to kSharedColumnLists columns: integer
/// counts with shared-memory atomics, a block prefix sum, and a warp that places
/// the sources in ascending order. col_ptr has n_cols + 1 entries.
inline constexpr tenuon::core::Index kSharedColumnLists = 8192;

template <typename Real, int BLOCK_SIZE>
__global__ void __launch_bounds__(BLOCK_SIZE) open_polyline_column_lists_shared_kernel(
    OpenPolylineView<Real> sources,
    tenuon::core::Index n_cols,
    std::int32_t* TENUON_RESTRICT col_ptr,
    std::int32_t* TENUON_RESTRICT col_src) {
    extern __shared__ std::int32_t sh_cursor[];
    __shared__ std::int32_t sh_scan[BLOCK_SIZE];
    __shared__ std::int32_t sh_carry;
    const int t = static_cast<int>(threadIdx.x);
    for (tenuon::core::Index c = t; c < n_cols; c += BLOCK_SIZE) {
        sh_cursor[c] = 0;
    }
    if (t == 0) {
        sh_carry = 0;
    }
    __syncthreads();
    for (tenuon::core::Index j = t; j < sources.size; j += BLOCK_SIZE) {
        const tenuon::core::Index c = sources.load_col_index(j);
        if (c >= 0 && c < n_cols) {
            atomicAdd(&sh_cursor[c], 1);
        }
    }
    __syncthreads();
    for (tenuon::core::Index base = 0; base < n_cols; base += BLOCK_SIZE) {
        const tenuon::core::Index c = base + t;
        const std::int32_t v = (c < n_cols) ? sh_cursor[c] : 0;
        sh_scan[t] = v;
        __syncthreads();
        for (int off = 1; off < BLOCK_SIZE; off <<= 1) {
            const std::int32_t add = (t >= off) ? sh_scan[t - off] : 0;
            __syncthreads();
            sh_scan[t] += add;
            __syncthreads();
        }
        const std::int32_t excl = sh_carry + sh_scan[t] - v;
        if (c < n_cols) {
            col_ptr[c] = excl;
            sh_cursor[c] = excl;
        }
        __syncthreads();
        if (t == BLOCK_SIZE - 1) {
            sh_carry += sh_scan[t];
        }
        __syncthreads();
    }
    if (t == 0) {
        col_ptr[n_cols] = sh_carry;
    }
    __syncthreads();
#if defined(__CUDA_ARCH__)
    if (t < 32) {
        const unsigned lane = static_cast<unsigned>(t);
        const unsigned lt_mask = (1U << lane) - 1U;
        for (tenuon::core::Index base = 0; base < sources.size; base += 32) {
            const tenuon::core::Index j = base + static_cast<tenuon::core::Index>(lane);
            tenuon::core::Index c = -1;
            if (j < sources.size) {
                c = sources.load_col_index(j);
                if (c < 0 || c >= n_cols) {
                    c = -1;
                }
            }
            const unsigned peers = __match_any_sync(0xffffffffU, static_cast<long long>(c));
            const int leader = __ffs(static_cast<int>(peers)) - 1;
            std::int32_t start = 0;
            if (c >= 0 && static_cast<int>(lane) == leader) {
                start = sh_cursor[c];
                sh_cursor[c] = start + __popc(peers);
            }
            start = tenuon_shfl(start, leader);
            if (c >= 0) {
                col_src[start + __popc(peers & lt_mask)] = static_cast<std::int32_t>(j);
            }
            TENUON_SYNCWARP();
        }
    }
#else
    if (t < 32) {
        place_sources_by_column(sources, n_cols, sh_cursor, col_src);
    }
#endif
}

/// Scattered matrix kernel: one thread per output entry (i, c). The thread
/// sums the sources of column c in ascending source order, so the result is
/// deterministic and follows the summation order of the CPU reference.
template <typename Real, Regularization Reg, int BLOCK_SIZE>
__global__ void biot_savart_open_polyline_matrix_scatter_kernel(
    OrientedTargetView<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::MatrixView<Real> out,
    const std::int32_t* TENUON_RESTRICT col_ptr,
    const std::int32_t* TENUON_RESTRICT col_src,
    bool include_segments,
    bool include_rays) {
    std::int64_t nt = targets.size;
    std::int64_t nc = out.cols;
    std::int64_t total = nt * nc;
    // The loop over the sources does not use these values.
    tenuon::core::use_vector_registers(nt, nc, total, col_ptr, col_src, out.ptr, out.ld);
    const bool col_major = (out.layout == tenuon::core::Layout::ColMajor);
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * BLOCK_SIZE + static_cast<std::int64_t>(threadIdx.x);
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * BLOCK_SIZE) {
        tenuon::core::Index i = 0;
        tenuon::core::Index c = 0;
        if (col_major) {
            c = static_cast<tenuon::core::Index>(idx / nt);
            i = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(c) * nt);
        } else {
            i = static_cast<tenuon::core::Index>(idx / nc);
            c = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(i) * nc);
        }
        const auto tgt = targets.load(i);
        Real acc = Real(0);
        const std::int32_t k_end = col_ptr[c + 1];
        for (std::int32_t k = col_ptr[c]; k < k_end; ++k) {
            const auto j = static_cast<tenuon::core::Index>(col_src[k]);
            const Real rc2_eff = effective_rc2_any(
                load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                i, j, sources.src_group, sources.src_group_i64, target_core);
            const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
            const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
                tgt.pos, sources, j, ray_d, rc2_eff, include_segments, include_rays);
            acc += load_source_weight(sources.weight, j) * tenuon::core::dot(v, tgt.normal);
        }
        out.at(i, c) = acc;
    }
}

/// Source-split eval kernel: LANES threads (one or more warps) share the source
/// range of one target. The lane partial sums are combined in lane order, so
/// the result is deterministic and repeatable. LANES = 32 gives one warp per
/// target; LANES = BLOCK_SIZE gives one block per target for small target counts.
template <typename Real, Regularization Reg, bool UseCompensated, bool UseFp64, int BLOCK_SIZE,
          int LANES = 32>
__global__ void __launch_bounds__(BLOCK_SIZE) biot_savart_open_polyline_eval_split_kernel(
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::Vec3AoS<Real> out,
    bool include_segments,
    bool include_rays) {
    static_assert(BLOCK_SIZE % LANES == 0 && LANES % 32 == 0, "LANES must divide BLOCK_SIZE");
    using AccT = std::conditional_t<UseFp64, double, Real>;
    constexpr int kGroups = BLOCK_SIZE / LANES;
    __shared__ AccT sh_sum[kGroups][LANES][3];
    __shared__ AccT sh_comp[kGroups][LANES][3];
    const int group = static_cast<int>(threadIdx.x) / LANES;
    const int lane = static_cast<int>(threadIdx.x) % LANES;
    const tenuon::core::Index i = static_cast<tenuon::core::Index>(blockIdx.x) * kGroups + group;
    const bool valid = (i < targets.size);

    tenuon::core::Vec3<AccT> sum = tenuon::core::Vec3<AccT>::zero();
    tenuon::core::Vec3<AccT> comp = tenuon::core::Vec3<AccT>::zero();
    if (valid) {
        const auto xp = targets.load(i);
        for (tenuon::core::Index j = lane; j < sources.size; j += LANES) {
            const Real rc2_eff = effective_rc2_any(
                load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                i, j, sources.src_group, sources.src_group_i64, target_core);
            const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
            const auto v = eval_biot_savart_open_polyline_view<Real, Reg>(
                xp, sources, j, ray_d, rc2_eff, include_segments, include_rays) *
                load_source_weight(sources.weight, j);
            if constexpr (UseCompensated) {
                NeumaierVec3<AccT>::add_scalar(sum.x, comp.x, static_cast<AccT>(v.x));
                NeumaierVec3<AccT>::add_scalar(sum.y, comp.y, static_cast<AccT>(v.y));
                NeumaierVec3<AccT>::add_scalar(sum.z, comp.z, static_cast<AccT>(v.z));
            } else {
                sum.x += static_cast<AccT>(v.x);
                sum.y += static_cast<AccT>(v.y);
                sum.z += static_cast<AccT>(v.z);
            }
        }
    }
    sh_sum[group][lane][0] = sum.x;
    sh_sum[group][lane][1] = sum.y;
    sh_sum[group][lane][2] = sum.z;
    sh_comp[group][lane][0] = comp.x;
    sh_comp[group][lane][1] = comp.y;
    sh_comp[group][lane][2] = comp.z;
    if constexpr (LANES == 32) {
        TENUON_SYNCWARP();
    } else {
        __syncthreads();
    }
    if (valid && lane < 3) {
        AccT s = sh_sum[group][0][lane];
        AccT c = sh_comp[group][0][lane];
        for (int q = 1; q < LANES; ++q) {
            if constexpr (UseCompensated) {
                NeumaierVec3<AccT>::add_scalar(s, c, sh_sum[group][q][lane]);
                c += sh_comp[group][q][lane];
            } else {
                s += sh_sum[group][q][lane];
            }
        }
        const AccT r = UseCompensated ? (s + c) : s;
        Real* dst = out.ptr + static_cast<std::size_t>(i) * 3U + static_cast<std::size_t>(lane);
        *dst = static_cast<Real>(r);
    }
}

/// Scattered tensor kernel: one thread per output entry (i, c). Sums the
/// sources of column c in ascending source order (zero atomics, deterministic).
template <typename Real, Regularization Reg, int BLOCK_SIZE>
__global__ void biot_savart_open_polyline_tensor_scatter_kernel(
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::Index n_cols,
    Real* TENUON_RESTRICT out,
    const std::int32_t* TENUON_RESTRICT col_ptr,
    const std::int32_t* TENUON_RESTRICT col_src,
    bool include_segments,
    bool include_rays) {
    const std::int64_t nt = targets.size;
    const std::int64_t nc = n_cols;
    const std::int64_t total = nt * nc;
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * BLOCK_SIZE + static_cast<std::int64_t>(threadIdx.x);
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * BLOCK_SIZE) {
        const auto i = static_cast<tenuon::core::Index>(idx / nc);
        const auto c = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(i) * nc);
        const auto xp = targets.load(i);
        tenuon::core::Vec3<Real> acc = tenuon::core::Vec3<Real>::zero();
        const std::int32_t k_end = col_ptr[c + 1];
        for (std::int32_t k = col_ptr[c]; k < k_end; ++k) {
            const auto j = static_cast<tenuon::core::Index>(col_src[k]);
            const Real rc2_eff = effective_rc2_any(
                load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                i, j, sources.src_group, sources.src_group_i64, target_core);
            const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
            acc += eval_biot_savart_open_polyline_view<Real, Reg>(
                xp, sources, j, ray_d, rc2_eff, include_segments, include_rays) *
                load_source_weight(sources.weight, j);
        }
        const std::size_t off = static_cast<std::size_t>(idx) * 3U;
        out[off] = acc.x;
        out[off + 1U] = acc.y;
        out[off + 2U] = acc.z;
    }
}

/// Mixed FP64-geometry / FP32-compute flat tensor kernel.
template <Regularization Reg, int BLOCK_SIZE>
__global__ void biot_savart_open_polyline_tensor_mixed_f64_f32_flat_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    float* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays) {
    const std::int64_t ns = sources.size;
    const std::int64_t total = static_cast<std::int64_t>(targets.size) * ns;
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * BLOCK_SIZE + static_cast<std::int64_t>(threadIdx.x);
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * BLOCK_SIZE) {
        const auto i = static_cast<tenuon::core::Index>(idx / ns);
        const auto j = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(i) * ns);
        const double rc2_eff = effective_rc2_any(
            load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
            i, j, sources.src_group, sources.src_group_i64, target_core);
        const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
        const auto v = eval_biot_savart_open_polyline_view_mixed_f64_f32<Reg>(
            targets.load(i), sources, j, ray_d, rc2_eff, include_segments, include_rays);
        const double w = load_source_weight(sources.weight, j);
        const std::size_t off = static_cast<std::size_t>(idx) * 3U;
        out[off] = static_cast<float>(static_cast<double>(v.x) * w);
        out[off + 1U] = static_cast<float>(static_cast<double>(v.y) * w);
        out[off + 2U] = static_cast<float>(static_cast<double>(v.z) * w);
    }
}

/// Mixed FP64-geometry / FP32-compute scattered tensor kernel.
template <Regularization Reg, int BLOCK_SIZE>
__global__ void biot_savart_open_polyline_tensor_mixed_f64_f32_scatter_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::Index n_cols,
    float* TENUON_RESTRICT out,
    const std::int32_t* TENUON_RESTRICT col_ptr,
    const std::int32_t* TENUON_RESTRICT col_src,
    bool include_segments,
    bool include_rays) {
    const std::int64_t nt = targets.size;
    const std::int64_t nc = n_cols;
    const std::int64_t total = nt * nc;
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * BLOCK_SIZE + static_cast<std::int64_t>(threadIdx.x);
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * BLOCK_SIZE) {
        const auto i = static_cast<tenuon::core::Index>(idx / nc);
        const auto c = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(i) * nc);
        const auto xp = targets.load(i);
        tenuon::core::Vec3<double> acc = tenuon::core::Vec3<double>::zero();
        const std::int32_t k_end = col_ptr[c + 1];
        for (std::int32_t k = col_ptr[c]; k < k_end; ++k) {
            const auto j = static_cast<tenuon::core::Index>(col_src[k]);
            const double rc2_eff = effective_rc2_any(
                load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                i, j, sources.src_group, sources.src_group_i64, target_core);
            const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
            const auto v = eval_biot_savart_open_polyline_view_mixed_f64_f32<Reg>(
                xp, sources, j, ray_d, rc2_eff, include_segments, include_rays);
            const double w = load_source_weight(sources.weight, j);
            acc.x += static_cast<double>(v.x) * w;
            acc.y += static_cast<double>(v.y) * w;
            acc.z += static_cast<double>(v.z) * w;
        }
        const std::size_t off = static_cast<std::size_t>(idx) * 3U;
        out[off] = static_cast<float>(acc.x);
        out[off + 1U] = static_cast<float>(acc.y);
        out[off + 2U] = static_cast<float>(acc.z);
    }
}

/// Mixed FP64-geometry / FP32-compute flat matrix kernel (no column scatter).
template <Regularization Reg, int BLOCK_SIZE>
__global__ void __launch_bounds__(BLOCK_SIZE) biot_savart_open_polyline_matrix_mixed_f64_f32_flat_kernel(
    OrientedTargetView<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::MatrixView<float> out,
    bool include_segments,
    bool include_rays) {
    const std::int64_t nt = targets.size;
    const std::int64_t ns = sources.size;
    const std::int64_t total = nt * ns;
    const bool col_major = (out.layout == tenuon::core::Layout::ColMajor);
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * BLOCK_SIZE + static_cast<std::int64_t>(threadIdx.x);
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * BLOCK_SIZE) {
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
        const double rc2_eff = effective_rc2_any(
            load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
            i, j, sources.src_group, sources.src_group_i64, target_core);
        const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
        const auto v = eval_biot_savart_open_polyline_view_mixed_f64_f32<Reg>(
            tgt.pos, sources, j, ray_d, rc2_eff, include_segments, include_rays);
        const double w = load_source_weight(sources.weight, j);
        const double val = w * (static_cast<double>(v.x) * tgt.normal.x +
                                static_cast<double>(v.y) * tgt.normal.y +
                                static_cast<double>(v.z) * tgt.normal.z);
        out.at(i, j) = static_cast<float>(val);
    }
}

/// Mixed FP64-geometry / FP32-compute scattered matrix kernel.
template <Regularization Reg, int BLOCK_SIZE>
__global__ void biot_savart_open_polyline_matrix_mixed_f64_f32_scatter_kernel(
    OrientedTargetView<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::MatrixView<float> out,
    const std::int32_t* TENUON_RESTRICT col_ptr,
    const std::int32_t* TENUON_RESTRICT col_src,
    bool include_segments,
    bool include_rays) {
    std::int64_t nt = targets.size;
    std::int64_t nc = out.cols;
    std::int64_t total = nt * nc;
    // The loop over the sources does not use these values.
    tenuon::core::use_vector_registers(nt, nc, total, col_ptr, col_src, out.ptr, out.ld);
    const bool col_major = (out.layout == tenuon::core::Layout::ColMajor);
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * BLOCK_SIZE + static_cast<std::int64_t>(threadIdx.x);
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * BLOCK_SIZE) {
        tenuon::core::Index i = 0;
        tenuon::core::Index c = 0;
        if (col_major) {
            c = static_cast<tenuon::core::Index>(idx / nt);
            i = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(c) * nt);
        } else {
            i = static_cast<tenuon::core::Index>(idx / nc);
            c = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(i) * nc);
        }
        const auto tgt = targets.load(i);
        double acc = 0.0;
        const std::int32_t k_end = col_ptr[c + 1];
        for (std::int32_t k = col_ptr[c]; k < k_end; ++k) {
            const auto j = static_cast<tenuon::core::Index>(col_src[k]);
            const double rc2_eff = effective_rc2_any(
                load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                i, j, sources.src_group, sources.src_group_i64, target_core);
            const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
            const auto v = eval_biot_savart_open_polyline_view_mixed_f64_f32<Reg>(
                tgt.pos, sources, j, ray_d, rc2_eff, include_segments, include_rays);
            const double w = load_source_weight(sources.weight, j);
            acc += w * (static_cast<double>(v.x) * tgt.normal.x +
                        static_cast<double>(v.y) * tgt.normal.y +
                        static_cast<double>(v.z) * tgt.normal.z);
        }
        out.at(i, c) = static_cast<float>(acc);
    }
}

/// Mixed FP64-geometry / FP32-compute eval kernel (one thread per target).
template <Regularization Reg>
__global__ void biot_savart_open_polyline_eval_mixed_f64_f32_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::Vec3AoS<float> out,
    bool include_segments,
    bool include_rays) {
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= targets.size) {
        return;
    }
    const auto xp = targets.load(i);
    tenuon::core::Vec3<double> acc = tenuon::core::Vec3<double>::zero();
    for (tenuon::core::Index j = 0; j < sources.size; ++j) {
        const double rc2_eff = effective_rc2_any(
            load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
            i, j, sources.src_group, sources.src_group_i64, target_core);
        const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
        const auto v = eval_biot_savart_open_polyline_view_mixed_f64_f32<Reg>(
            xp, sources, j, ray_d, rc2_eff, include_segments, include_rays);
        const double w = load_source_weight(sources.weight, j);
        acc.x += static_cast<double>(v.x) * w;
        acc.y += static_cast<double>(v.y) * w;
        acc.z += static_cast<double>(v.z) * w;
    }
    out.store(i, {
        static_cast<float>(acc.x),
        static_cast<float>(acc.y),
        static_cast<float>(acc.z)});
}

/// Mixed FP64-geometry / FP32-compute source-split eval kernel.
template <Regularization Reg, int BLOCK_SIZE, int LANES = 32>
__global__ void __launch_bounds__(BLOCK_SIZE) biot_savart_open_polyline_eval_mixed_f64_f32_split_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::Vec3AoS<float> out,
    bool include_segments,
    bool include_rays) {
    static_assert(BLOCK_SIZE % LANES == 0 && LANES % 32 == 0, "LANES must divide BLOCK_SIZE");
    constexpr int kGroups = BLOCK_SIZE / LANES;
    __shared__ double sh_sum[kGroups][LANES][3];
    const int group = static_cast<int>(threadIdx.x) / LANES;
    const int lane = static_cast<int>(threadIdx.x) % LANES;
    const tenuon::core::Index i = static_cast<tenuon::core::Index>(blockIdx.x) * kGroups + group;
    const bool valid = (i < targets.size);

    tenuon::core::Vec3<double> sum = tenuon::core::Vec3<double>::zero();
    if (valid) {
        const auto xp = targets.load(i);
        for (tenuon::core::Index j = lane; j < sources.size; j += LANES) {
            const double rc2_eff = effective_rc2_any(
                load_source_rc2(sources.rc2_src, sources.scalar_rc2, j),
                i, j, sources.src_group, sources.src_group_i64, target_core);
            const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
            const auto v = eval_biot_savart_open_polyline_view_mixed_f64_f32<Reg>(
                xp, sources, j, ray_d, rc2_eff, include_segments, include_rays);
            const double w = load_source_weight(sources.weight, j);
            sum.x += static_cast<double>(v.x) * w;
            sum.y += static_cast<double>(v.y) * w;
            sum.z += static_cast<double>(v.z) * w;
        }
    }
    sh_sum[group][lane][0] = sum.x;
    sh_sum[group][lane][1] = sum.y;
    sh_sum[group][lane][2] = sum.z;
    if constexpr (LANES == 32) {
        TENUON_SYNCWARP();
    } else {
        __syncthreads();
    }
    if (valid && lane < 3) {
        double s = sh_sum[group][0][lane];
        for (int q = 1; q < LANES; ++q) {
            s += sh_sum[group][q][lane];
        }
        out.ptr[static_cast<std::size_t>(i) * 3U + static_cast<std::size_t>(lane)] =
            static_cast<float>(s);
    }
}

/// Below this many targets per multiprocessor the eval kernels give a whole
/// block of threads to one target, so a small problem still fills the device.
inline constexpr std::int64_t kBlockPerTargetMaxTargetsPerSm = 8;

/// Minimum source count before biot_savart_2d_proj_cuda uses one block per target.
/// Below this threshold, warp-per-target (LANES=32) avoids 128-lane reduction overhead.
inline constexpr std::int64_t kProj2dBlockPerTargetMinSources = 512;

/// Target count below which the source-split eval kernel is used, per multiprocessor.
inline constexpr std::int64_t kOpenPolylineSplitTargetsPerSm = 512;

/// Helper: build deterministic CSC column-to-source lists in ScratchArena.
template <typename Real>
inline void build_open_polyline_column_lists_cuda(
    const OpenPolylineView<Real>& sources,
    tenuon::core::Index n_cols,
    const tenuon::core::ScratchArena& arena,
    const tenuon::core::Stream& stream,
    tenuon::core::ScratchAllocation<std::int32_t>& lists,
    tenuon::core::ScratchAllocation<std::int32_t>& cursor,
    std::int32_t*& col_ptr,
    std::int32_t*& col_src) {
    if (sources.size > static_cast<tenuon::core::Index>(INT32_MAX - 1) ||
        n_cols > static_cast<tenuon::core::Index>(INT32_MAX - 1)) {
        throw std::invalid_argument("open polyline: too many sources or columns for column lists");
    }
    constexpr int kBlock = 128;
    constexpr int kListBlock = 1024;
    const std::size_t n_ptr = static_cast<std::size_t>(n_cols) + 1U;
    const std::size_t n_src = static_cast<std::size_t>(sources.size > 0 ? sources.size : 1);
    lists = arena.allocate<std::int32_t>(n_ptr + n_src, stream);
    col_ptr = lists.data();
    col_src = lists.data() + n_ptr;
    if (n_cols <= kSharedColumnLists) {
        open_polyline_column_lists_shared_kernel<Real, kListBlock>
            <<<1, kListBlock, static_cast<std::size_t>(n_cols) * sizeof(std::int32_t),
               stream.native_handle()>>>(sources, n_cols, col_ptr, col_src);
        TENUON_GPU_CHECK(cudaGetLastError());
    } else {
        cursor = arena.allocate<std::int32_t>(static_cast<std::size_t>(n_cols), stream);
        TENUON_GPU_CHECK(cudaMemsetAsync(
            cursor.data(), 0, static_cast<std::size_t>(n_cols) * sizeof(std::int32_t),
            stream.native_handle()));
        if (sources.size > 0) {
            const int count_grid = static_cast<int>(
                (sources.size + kBlock - 1) / kBlock < 1024 ? (sources.size + kBlock - 1) / kBlock : 1024);
            open_polyline_column_count_kernel<Real>
                <<<count_grid, kBlock, 0, stream.native_handle()>>>(sources, n_cols, cursor.data());
            TENUON_GPU_CHECK(cudaGetLastError());
        }
        open_polyline_column_lists_kernel<Real, kListBlock>
            <<<1, kListBlock, 0, stream.native_handle()>>>(
                sources, n_cols, cursor.data(), col_ptr, col_src);
        TENUON_GPU_CHECK(cudaGetLastError());
    }
}

}  // namespace detail

}  // namespace tenuon::ops

#include "tenuon/ops/biot_savart_compact_projected.cuh"
#include "tenuon/ops/biot_savart_fixed.cuh"

namespace tenuon::ops {

template <typename Real>
void biot_savart_2d_proj_cuda(
    OrientedTargetView<Real> targets,
    Line2DSourceView<Real> sources,
    tenuon::core::Vec3<Real> axis,
    TargetCoreView<Real> target_core,
    Real* TENUON_RESTRICT out,
    const tenuon::core::Stream& stream,
    AccumulateMode acc_mode = AccumulateMode::Float64) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_2d_proj_cuda");
    if (targets.size <= 0) {
        return;
    }
#if TENUON_ROCM_DEVICE_COMPILATION
    if constexpr (std::is_same_v<Real, double>) {
        if (tenuon::core::current_device_is_rdna()) {
            fixed::biot_savart_2d_proj_fixed_rocm(targets, sources, axis, target_core, out, stream);
            return;
        }
    } else if (sources.size > 0 && tenuon::core::current_device_is_rdna()) {
        if (acc_mode == AccumulateMode::Float64) {
            compact::projected_sum_compact_rocm<1>(targets, sources, axis, target_core, out, stream);
        } else {
            compact::projected_sum_compact_rocm(targets, sources, axis, target_core, out, stream);
        }
        return;
    }
#endif
    constexpr int kBlock = 128;
    const bool use_fp64 = (acc_mode == AccumulateMode::Float64) || std::is_same_v<Real, double>;
    if (static_cast<std::int64_t>(targets.size) <
        detail::kOpenPolylineSplitTargetsPerSm * tenuon::core::current_device_sm_count()) {
        constexpr int kWarps = kBlock / 32;
        if (static_cast<std::int64_t>(targets.size) <
                detail::kBlockPerTargetMaxTargetsPerSm * tenuon::core::current_device_sm_count() &&
            sources.size >= detail::kProj2dBlockPerTargetMinSources) {
            if (use_fp64) {
                detail::biot_savart_2d_proj_split_kernel<Real, kBlock, kBlock, true>
                    <<<static_cast<int>(targets.size), kBlock, 0, stream.native_handle()>>>(
                        targets, sources, axis, target_core, out);
            } else {
                detail::biot_savart_2d_proj_split_kernel<Real, kBlock, kBlock, false>
                    <<<static_cast<int>(targets.size), kBlock, 0, stream.native_handle()>>>(
                        targets, sources, axis, target_core, out);
            }
            TENUON_GPU_CHECK(cudaGetLastError());
            return;
        }
        const int split_grid = static_cast<int>((targets.size + kWarps - 1) / kWarps);
        if (use_fp64) {
            detail::biot_savart_2d_proj_split_kernel<Real, kBlock, 32, true>
                <<<split_grid, kBlock, 0, stream.native_handle()>>>(
                    targets, sources, axis, target_core, out);
        } else {
            detail::biot_savart_2d_proj_split_kernel<Real, kBlock, 32, false>
                <<<split_grid, kBlock, 0, stream.native_handle()>>>(
                    targets, sources, axis, target_core, out);
        }
        TENUON_GPU_CHECK(cudaGetLastError());
        return;
    }
    const int grid = static_cast<int>((targets.size + kBlock - 1) / kBlock);
    if (use_fp64) {
        detail::biot_savart_2d_proj_tiled_kernel<Real, kBlock, kBlock, true>
            <<<grid, kBlock, 0, stream.native_handle()>>>(
                targets, sources, axis, target_core, out);
    } else {
        detail::biot_savart_2d_proj_tiled_kernel<Real, kBlock, kBlock, false>
            <<<grid, kBlock, 0, stream.native_handle()>>>(
                targets, sources, axis, target_core, out);
    }
    TENUON_GPU_CHECK(cudaGetLastError());
}

template <typename = void>
void biot_savart_2d_proj_mixed_f64_f32_cuda(
    OrientedTargetView<double> targets,
    Line2DSourceView<double> sources,
    tenuon::core::Vec3<double> axis,
    TargetCoreView<double> target_core,
    float* TENUON_RESTRICT out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_2d_proj_mixed_f64_f32_cuda");
    if (targets.size <= 0) {
        return;
    }
#if TENUON_ROCM_DEVICE_COMPILATION
    if (sources.size > 0 && tenuon::core::current_device_is_rdna()) {
        compact::projected_sum_compact_rocm(targets, sources, axis, target_core, out, stream);
        return;
    }
#endif
    constexpr int kBlock = 128;
    constexpr int kTile = 64;
    (void)kTile;
    if (static_cast<std::int64_t>(targets.size) <
        detail::kOpenPolylineSplitTargetsPerSm * tenuon::core::current_device_sm_count()) {
        constexpr int kWarps = kBlock / 32;
        if (static_cast<std::int64_t>(targets.size) <
                detail::kBlockPerTargetMaxTargetsPerSm * tenuon::core::current_device_sm_count() &&
            sources.size >= detail::kProj2dBlockPerTargetMinSources) {
            detail::biot_savart_2d_proj_mixed_f64_f32_split_kernel<kBlock, kBlock>
                <<<static_cast<int>(targets.size), kBlock, 0, stream.native_handle()>>>(
                    targets, sources, axis, target_core, out);
            TENUON_GPU_CHECK(cudaGetLastError());
            return;
        }
        const int split_grid = static_cast<int>((targets.size + kWarps - 1) / kWarps);
        detail::biot_savart_2d_proj_mixed_f64_f32_split_kernel<kBlock, 32>
            <<<split_grid, kBlock, 0, stream.native_handle()>>>(
                targets, sources, axis, target_core, out);
        TENUON_GPU_CHECK(cudaGetLastError());
        return;
    }
    const int grid = static_cast<int>((targets.size + kBlock - 1) / kBlock);
    detail::biot_savart_2d_proj_mixed_f64_f32_tiled_kernel<kBlock, kTile>
        <<<grid, kBlock, 0, stream.native_handle()>>>(
            targets, sources, axis, target_core, out);
    TENUON_GPU_CHECK(cudaGetLastError());
}

template <typename Real>
void biot_savart_open_polyline_eval_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::Vec3AoS<Real> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream,
    AccumulateMode acc_mode = AccumulateMode::Auto) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_open_polyline_eval_cuda");
    detail::validate_open_polyline_args(sources, include_rays);
    if (targets.size <= 0) {
        return;
    }
#if TENUON_ROCM_DEVICE_COMPILATION
    if constexpr (std::is_same_v<Real, double>) {
        if (fixed::supports_polylines(sources, include_segments, include_rays, reg) &&
            static_cast<std::int64_t>(sources.size + 32) * (sources.n_verts + 1) < (std::int64_t{1} << 31)) {
            const fixed::PolylineSources lines{sources, include_segments, include_rays};
            const fixed::VelocityOutput output{{}, targets, out};
            if (fixed::has_target_cores(target_core, sources)) {
                fixed::velocity_sum_fixed_rocm<fixed::PolylineLegForm, fixed::PolylineRayForm>(
                    fixed::WithTargetCores<fixed::VelocityOutput>{output, target_core}, lines, stream);
            } else {
                fixed::velocity_sum_fixed_rocm<fixed::PolylineLegForm, fixed::PolylineRayForm>(output, lines, stream);
            }
            return;
        }
    } else if (compact::supports_polylines(sources, include_segments, include_rays, reg)) {
        const compact::VelocityOutput<Real> output = {{}, targets, out};
        const compact::PolylineSources<Real> lines = {sources, include_segments, include_rays};
        if (acc_mode == AccumulateMode::Float64) {
            compact::polyline_sum_compact_rocm<1>(output, target_core, lines, stream);
        } else {
            compact::polyline_sum_compact_rocm(output, target_core, lines, stream);
        }
        return;
    }
#endif
    constexpr int kBlock = 128;
    const int grid = static_cast<int>((targets.size + kBlock - 1) / kBlock);
    const bool use_fp64 = (acc_mode == AccumulateMode::Float64) || std::is_same_v<Real, double>;
    const std::int64_t sm_count = tenuon::core::current_device_sm_count();
    const bool use_split =
        static_cast<std::int64_t>(targets.size) < detail::kOpenPolylineSplitTargetsPerSm * sm_count;
    const bool use_block_per_target =
        static_cast<std::int64_t>(targets.size) < detail::kBlockPerTargetMaxTargetsPerSm * sm_count &&
        sources.size >= kBlock;
    constexpr int kSplitWarps = kBlock / 32;
    const int split_grid = static_cast<int>((targets.size + kSplitWarps - 1) / kSplitWarps);
    auto run = [&](auto reg_tag) {
        constexpr Regularization R = decltype(reg_tag)::value;
        if (use_split) {
            if (use_block_per_target) {
                const int bgrid = static_cast<int>(targets.size);
                if (use_fp64) {
                    detail::biot_savart_open_polyline_eval_split_kernel<Real, R, false, true, kBlock, kBlock>
                        <<<bgrid, kBlock, 0, stream.native_handle()>>>(
                            targets, sources, target_core, out, include_segments, include_rays);
                } else if constexpr (!std::is_same_v<Real, double>) {
                    detail::biot_savart_open_polyline_eval_split_kernel<Real, R, true, false, kBlock, kBlock>
                        <<<bgrid, kBlock, 0, stream.native_handle()>>>(
                            targets, sources, target_core, out, include_segments, include_rays);
                }
                return;
            }
            if (use_fp64) {
                detail::biot_savart_open_polyline_eval_split_kernel<Real, R, false, true, kBlock>
                    <<<split_grid, kBlock, 0, stream.native_handle()>>>(
                        targets, sources, target_core, out, include_segments, include_rays);
            } else if constexpr (!std::is_same_v<Real, double>) {
                detail::biot_savart_open_polyline_eval_split_kernel<Real, R, true, false, kBlock>
                    <<<split_grid, kBlock, 0, stream.native_handle()>>>(
                        targets, sources, target_core, out, include_segments, include_rays);
            }
            return;
        }
        if (use_fp64) {
            detail::biot_savart_open_polyline_eval_kernel<Real, R, false, true>
                <<<grid, kBlock, 0, stream.native_handle()>>>(
                    targets, sources, target_core, out, include_segments, include_rays);
        } else if constexpr (!std::is_same_v<Real, double>) {
            detail::biot_savart_open_polyline_eval_kernel<Real, R, true, false>
                <<<grid, kBlock, 0, stream.native_handle()>>>(
                    targets, sources, target_core, out, include_segments, include_rays);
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
void biot_savart_open_polyline_matrix_cuda(
    OrientedTargetView<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    tenuon::core::MatrixView<Real> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_open_polyline_matrix_cuda");
    detail::validate_open_polyline_args(sources, include_rays);
    if (out.rows != targets.size) {
        throw std::invalid_argument("out.rows must match targets.size");
    }
    if (!sources.has_col_index() && out.cols != sources.size) {
        throw std::invalid_argument("out.cols must match sources.size when col_index is null");
    }
    if (targets.size <= 0 || out.cols <= 0) {
        return;
    }
    constexpr int kBlock = 128;
    if (!sources.has_col_index()) {
        if (sources.size <= 0) {
            return;
        }
#if TENUON_ROCM_DEVICE_COMPILATION
        if constexpr (std::is_same_v<Real, double>) {
            if (fixed::supports_polylines(sources, include_segments, include_rays, reg) &&
                fixed::matrix_kernel_is_better(targets.size, sources.size, sources.size)) {
                fixed::polyline_matrix_fixed_rocm(
                    fixed::MatrixOutput{{}, targets, out}, target_core,
                    {{sources, include_segments, include_rays}, sources.size, nullptr, nullptr}, stream);
                return;
            }
        } else if (compact::launch_polyline_matrix(
                       compact::MatrixOutput<Real>{{}, targets, out}, target_core,
                       {{sources, include_segments, include_rays}, sources.size, nullptr, nullptr}, reg, stream)) {
            return;
        }
#endif
        const int grid = detail::open_polyline_flat_grid(
            static_cast<std::int64_t>(targets.size) * sources.size, kBlock);
        auto run_flat = [&](auto reg_tag) {
            constexpr Regularization R = decltype(reg_tag)::value;
            detail::biot_savart_open_polyline_matrix_flat_kernel<Real, R, kBlock>
                <<<grid, kBlock, 0, stream.native_handle()>>>(
                    targets, sources, target_core, out, include_segments, include_rays);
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
    // Column scatter: build the column-to-source lists, then give one thread
    // to each output entry. Every column sums its sources in ascending order.
    if (sources.size > static_cast<tenuon::core::Index>(INT32_MAX - 1) ||
        out.cols > static_cast<tenuon::core::Index>(INT32_MAX - 1)) {
        throw std::invalid_argument("open polyline matrix: too many sources or columns for column lists");
    }
    const tenuon::core::ScratchArena arena(stream.backend());
    const std::size_t n_ptr = static_cast<std::size_t>(out.cols) + 1U;
    const std::size_t n_src = static_cast<std::size_t>(sources.size > 0 ? sources.size : 1);
    constexpr int kListBlock = 1024;
    // One scratch block holds col_ptr (n_cols + 1) followed by col_src (n_src).
    auto lists = arena.allocate<std::int32_t>(n_ptr + n_src, stream);
    std::int32_t* col_ptr = lists.data();
    std::int32_t* col_src = lists.data() + n_ptr;
    tenuon::core::ScratchAllocation<std::int32_t> cursor;
    if (out.cols <= detail::kSharedColumnLists) {
        detail::open_polyline_column_lists_shared_kernel<Real, kListBlock>
            <<<1, kListBlock, static_cast<std::size_t>(out.cols) * sizeof(std::int32_t),
               stream.native_handle()>>>(sources, out.cols, col_ptr, col_src);
        TENUON_GPU_CHECK(cudaGetLastError());
    } else {
        cursor = arena.allocate<std::int32_t>(static_cast<std::size_t>(out.cols), stream);
        TENUON_GPU_CHECK(cudaMemsetAsync(
            cursor.data(), 0, static_cast<std::size_t>(out.cols) * sizeof(std::int32_t),
            stream.native_handle()));
        if (sources.size > 0) {
            const int count_grid = static_cast<int>(
                (sources.size + kBlock - 1) / kBlock < 1024 ? (sources.size + kBlock - 1) / kBlock : 1024);
            detail::open_polyline_column_count_kernel<Real>
                <<<count_grid, kBlock, 0, stream.native_handle()>>>(sources, out.cols, cursor.data());
            TENUON_GPU_CHECK(cudaGetLastError());
        }
        detail::open_polyline_column_lists_kernel<Real, kListBlock>
            <<<1, kListBlock, 0, stream.native_handle()>>>(
                sources, out.cols, cursor.data(), col_ptr, col_src);
        TENUON_GPU_CHECK(cudaGetLastError());
    }
#if TENUON_ROCM_DEVICE_COMPILATION
    if constexpr (std::is_same_v<Real, double>) {
        if (fixed::supports_polylines(sources, include_segments, include_rays, reg) &&
            fixed::matrix_kernel_is_better(targets.size, sources.size, out.cols)) {
            fixed::polyline_matrix_fixed_rocm(
                fixed::MatrixOutput{{}, targets, out}, target_core,
                {{sources, include_segments, include_rays}, out.cols, col_ptr, col_src}, stream);
            return;
        }
    } else if (compact::launch_polyline_matrix(
                   compact::MatrixOutput<Real>{{}, targets, out}, target_core,
                   {{sources, include_segments, include_rays}, out.cols, col_ptr, col_src}, reg, stream)) {
        return;
    }
#endif
    const int grid = detail::open_polyline_flat_grid(
        static_cast<std::int64_t>(targets.size) * out.cols, kBlock);
    auto run_scatter = [&](auto reg_tag) {
        constexpr Regularization R = decltype(reg_tag)::value;
        detail::biot_savart_open_polyline_matrix_scatter_kernel<Real, R, kBlock>
            <<<grid, kBlock, 0, stream.native_handle()>>>(
                targets, sources, target_core, out, col_ptr, col_src,
                include_segments, include_rays);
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
void biot_savart_open_polyline_tensor_cuda(
    tenuon::core::ConstVec3AoS<Real> targets,
    OpenPolylineView<Real> sources,
    TargetCoreView<Real> target_core,
    Real* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream,
    tenuon::core::Index n_cols = -1) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_open_polyline_tensor_cuda");
    detail::validate_open_polyline_args(sources, include_rays);
    const bool scatter = sources.has_col_index();
    const tenuon::core::Index out_cols = scatter ? n_cols : sources.size;
    if (scatter && out_cols < 0) {
        throw std::invalid_argument("n_cols must be non-negative when col_index is provided");
    }
    if (targets.size <= 0 || out_cols <= 0) {
        return;
    }
    constexpr int kBlock = 128;
    if (!scatter) {
#if TENUON_ROCM_DEVICE_COMPILATION
        if constexpr (std::is_same_v<Real, double>) {
            if (fixed::supports_polylines(sources, include_segments, include_rays, reg) &&
                fixed::matrix_kernel_is_better(targets.size, sources.size, sources.size)) {
                fixed::polyline_matrix_fixed_rocm(
                    fixed::TensorOutput{{}, targets, out, sources.size}, target_core,
                    {{sources, include_segments, include_rays}, sources.size, nullptr, nullptr}, stream);
                return;
            }
        } else if (compact::launch_polyline_matrix(
                       compact::TensorOutput<Real>{{}, targets, out, sources.size}, target_core,
                       {{sources, include_segments, include_rays}, sources.size, nullptr, nullptr}, reg, stream)) {
            return;
        }
#endif
        const int grid = detail::open_polyline_flat_grid(
            static_cast<std::int64_t>(targets.size) * sources.size, kBlock);
        auto run_flat = [&](auto reg_tag) {
            constexpr Regularization R = decltype(reg_tag)::value;
            detail::biot_savart_open_polyline_tensor_flat_kernel<Real, R, kBlock>
                <<<grid, kBlock, 0, stream.native_handle()>>>(
                    targets, sources, target_core, out, include_segments, include_rays);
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
#if TENUON_ROCM_DEVICE_COMPILATION
    if constexpr (std::is_same_v<Real, double>) {
        if (fixed::supports_polylines(sources, include_segments, include_rays, reg) &&
            fixed::matrix_kernel_is_better(targets.size, sources.size, out_cols)) {
            fixed::polyline_matrix_fixed_rocm(
                fixed::TensorOutput{{}, targets, out, out_cols}, target_core,
                {{sources, include_segments, include_rays}, out_cols, col_ptr, col_src}, stream);
            return;
        }
    } else if (compact::launch_polyline_matrix(
                   compact::TensorOutput<Real>{{}, targets, out, out_cols}, target_core,
                   {{sources, include_segments, include_rays}, out_cols, col_ptr, col_src}, reg, stream)) {
        return;
    }
#endif
    const int grid = detail::open_polyline_flat_grid(
        static_cast<std::int64_t>(targets.size) * out_cols, kBlock);
    auto run_scatter = [&](auto reg_tag) {
        constexpr Regularization R = decltype(reg_tag)::value;
        detail::biot_savart_open_polyline_tensor_scatter_kernel<Real, R, kBlock>
            <<<grid, kBlock, 0, stream.native_handle()>>>(
                targets, sources, target_core, out_cols, out, col_ptr, col_src,
                include_segments, include_rays);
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

template <typename = void>
void biot_savart_open_polyline_eval_mixed_f64_f32_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::Vec3AoS<float> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_open_polyline_eval_mixed_f64_f32_cuda");
    detail::validate_open_polyline_args(sources, include_rays);
    if (targets.size <= 0) {
        return;
    }
#if TENUON_ROCM_DEVICE_COMPILATION
    if (compact::supports_polylines(sources, include_segments, include_rays, reg)) {
        compact::polyline_sum_compact_rocm(
            compact::VelocityOutput<double>{{}, targets, out}, target_core,
            {sources, include_segments, include_rays}, stream);
        return;
    }
#endif
    constexpr int kBlock = 128;
    const int grid = static_cast<int>((targets.size + kBlock - 1) / kBlock);
    const std::int64_t sm_count = tenuon::core::current_device_sm_count();
    const bool use_split =
        static_cast<std::int64_t>(targets.size) < detail::kOpenPolylineSplitTargetsPerSm * sm_count;
    const bool use_block_per_target =
        static_cast<std::int64_t>(targets.size) < detail::kBlockPerTargetMaxTargetsPerSm * sm_count &&
        sources.size >= kBlock;
    constexpr int kSplitWarps = kBlock / 32;
    const int split_grid = static_cast<int>((targets.size + kSplitWarps - 1) / kSplitWarps);
    auto run = [&](auto reg_tag) {
        constexpr Regularization R = decltype(reg_tag)::value;
        if (use_split) {
            if (use_block_per_target) {
                detail::biot_savart_open_polyline_eval_mixed_f64_f32_split_kernel<R, kBlock, kBlock>
                    <<<static_cast<int>(targets.size), kBlock, 0, stream.native_handle()>>>(
                        targets, sources, target_core, out, include_segments, include_rays);
                return;
            }
            detail::biot_savart_open_polyline_eval_mixed_f64_f32_split_kernel<R, kBlock, 32>
                <<<split_grid, kBlock, 0, stream.native_handle()>>>(
                    targets, sources, target_core, out, include_segments, include_rays);
            return;
        }
        detail::biot_savart_open_polyline_eval_mixed_f64_f32_kernel<R>
            <<<grid, kBlock, 0, stream.native_handle()>>>(
                targets, sources, target_core, out, include_segments, include_rays);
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

template <typename = void>
void biot_savart_open_polyline_matrix_mixed_f64_f32_cuda(
    OrientedTargetView<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::MatrixView<float> out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_open_polyline_matrix_mixed_f64_f32_cuda");
    detail::validate_open_polyline_args(sources, include_rays);
    if (out.rows != targets.size) {
        throw std::invalid_argument("out.rows must match targets.size");
    }
    if (!sources.has_col_index() && out.cols != sources.size) {
        throw std::invalid_argument("out.cols must match sources.size when col_index is null");
    }
    if (targets.size <= 0 || out.cols <= 0) {
        return;
    }
    constexpr int kBlock = 128;
    if (!sources.has_col_index()) {
        if (sources.size <= 0) {
            return;
        }
#if TENUON_ROCM_DEVICE_COMPILATION
        if (compact::launch_polyline_matrix(
                compact::MatrixOutput<double>{{}, targets, out}, target_core,
                {{sources, include_segments, include_rays}, sources.size, nullptr, nullptr}, reg, stream)) {
            return;
        }
#endif
        const int grid = detail::open_polyline_flat_grid(
            static_cast<std::int64_t>(targets.size) * sources.size, kBlock);
        auto run_flat = [&](auto reg_tag) {
            constexpr Regularization R = decltype(reg_tag)::value;
            detail::biot_savart_open_polyline_matrix_mixed_f64_f32_flat_kernel<R, kBlock>
                <<<grid, kBlock, 0, stream.native_handle()>>>(
                    targets, sources, target_core, out, include_segments, include_rays);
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
        sources, out.cols, arena, stream, lists, cursor, col_ptr, col_src);
#if TENUON_ROCM_DEVICE_COMPILATION
    if (compact::launch_polyline_matrix(
            compact::MatrixOutput<double>{{}, targets, out}, target_core,
            {{sources, include_segments, include_rays}, out.cols, col_ptr, col_src}, reg, stream)) {
        return;
    }
#endif
    const int grid = detail::open_polyline_flat_grid(
        static_cast<std::int64_t>(targets.size) * out.cols, kBlock);
    auto run_scatter = [&](auto reg_tag) {
        constexpr Regularization R = decltype(reg_tag)::value;
        detail::biot_savart_open_polyline_matrix_mixed_f64_f32_scatter_kernel<R, kBlock>
            <<<grid, kBlock, 0, stream.native_handle()>>>(
                targets, sources, target_core, out, col_ptr, col_src,
                include_segments, include_rays);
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

template <typename = void>
void biot_savart_open_polyline_tensor_mixed_f64_f32_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    float* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays,
    Regularization reg,
    const tenuon::core::Stream& stream,
    tenuon::core::Index n_cols = -1) {
    tenuon::core::require_gpu_stream(stream, "biot_savart_open_polyline_tensor_mixed_f64_f32_cuda");
    detail::validate_open_polyline_args(sources, include_rays);
    const bool scatter = sources.has_col_index();
    const tenuon::core::Index out_cols = scatter ? n_cols : sources.size;
    if (scatter && out_cols < 0) {
        throw std::invalid_argument("n_cols must be non-negative when col_index is provided");
    }
    if (targets.size <= 0 || out_cols <= 0) {
        return;
    }
    constexpr int kBlock = 128;
    if (!scatter) {
#if TENUON_ROCM_DEVICE_COMPILATION
        if (compact::launch_polyline_matrix(
                compact::TensorOutput<double>{{}, targets, out, sources.size}, target_core,
                {{sources, include_segments, include_rays}, sources.size, nullptr, nullptr}, reg, stream)) {
            return;
        }
#endif
        const int grid = detail::open_polyline_flat_grid(
            static_cast<std::int64_t>(targets.size) * sources.size, kBlock);
        auto run_flat = [&](auto reg_tag) {
            constexpr Regularization R = decltype(reg_tag)::value;
            detail::biot_savart_open_polyline_tensor_mixed_f64_f32_flat_kernel<R, kBlock>
                <<<grid, kBlock, 0, stream.native_handle()>>>(
                    targets, sources, target_core, out, include_segments, include_rays);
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
#if TENUON_ROCM_DEVICE_COMPILATION
    if (compact::launch_polyline_matrix(
            compact::TensorOutput<double>{{}, targets, out, out_cols}, target_core,
            {{sources, include_segments, include_rays}, out_cols, col_ptr, col_src}, reg, stream)) {
        return;
    }
#endif
    const int grid = detail::open_polyline_flat_grid(
        static_cast<std::int64_t>(targets.size) * out_cols, kBlock);
    auto run_scatter = [&](auto reg_tag) {
        constexpr Regularization R = decltype(reg_tag)::value;
        detail::biot_savart_open_polyline_tensor_mixed_f64_f32_scatter_kernel<R, kBlock>
            <<<grid, kBlock, 0, stream.native_handle()>>>(
                targets, sources, target_core, out_cols, out, col_ptr, col_src,
                include_segments, include_rays);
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
#endif

}  // namespace tenuon::ops
