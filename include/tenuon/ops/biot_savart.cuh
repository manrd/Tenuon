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
//     Vatistas et al. 1991, n = 1). Both value and first derivative are continuous
//     across endpoints.
//   - Algebraic: branchless global algebraic core with 0.5 * r_c^2 * |r_0|^2 (segment)
//     and R_sigma = sqrt(|r|^2 + r_c^2) (ray).
//   - Cutoff: cancellation-free exact kernel with singular core cutoff (returns zero
//     within tolerance tau of the segment or its endpoints).

#include <cstdint>

#include "tenuon/core/config.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/interact/tiled_assemble.cuh"
#include "tenuon/interact/tiled_reduce.cuh"

namespace tenuon::ops {

/// Regularization model for singular line integrals.
enum class Regularization : std::uint8_t {
    FiniteScully = 0,
    Algebraic = 1,
    Cutoff = 2,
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

/// View adapting separate contiguous arrays into SegmentSource<Real> on the fly.
template <typename Real>
struct SegmentSourceView {
    const Real* TENUON_RESTRICT seg_a = nullptr;   // (N_s, 3)
    const Real* TENUON_RESTRICT seg_b = nullptr;   // (N_s, 3)
    const Real* TENUON_RESTRICT strength = nullptr;  // (N_s,) or nullptr for unit strength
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

    const V3 r1 = xp - xa;
    const V3 r2 = xp - xb;
    const V3 r0 = xb - xa;

    const V3 c = tenuon::core::cross(r1, r2);
    const Real cr2 = tenuon::core::dot(c, c);
    const Real r0_sq = tenuon::core::dot(r0, r0);

    if constexpr (Reg == Regularization::FiniteScully) {
        const Real eps = M::eps_floor();
        const Real d1 = tenuon::core::dot(r1, r1) + eps;
        const Real d2 = tenuon::core::dot(r2, r2) + eps;
        const Real n1 = M::sqrt(d1);
        const Real n2 = M::sqrt(d2);
        const Real d01 = tenuon::core::dot(r0, r1);
        const Real d02 = tenuon::core::dot(r0, r2);

        Real k = Real(0);
        if (d01 < Real(0) || d02 > Real(0)) {
            const Real e = n1 * n2 + tenuon::core::dot(r1, r2);
            if (e > eps) {
                const Real big_d2 = (d01 < Real(0)) ? d1 : d2;
                const Real scully = big_d2 / (big_d2 + rc2);
                k = w * ((n1 + n2) / (n1 * n2 * e)) * scully;
            }
        } else {
            const Real inv1 = Real(1) / n1;
            const Real inv2 = Real(1) / n2;
            const V3 diff{
                r1.x * inv1 - r2.x * inv2,
                r1.y * inv1 - r2.y * inv2,
                r1.z * inv1 - r2.z * inv2,
            };
            const Real proj = tenuon::core::dot(r0, diff);
            const Real denom = cr2 + rc2 * r0_sq;
            if (denom > eps) {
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
        if (!M::isfinite(k)) {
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
    } else {
        // FiniteScully (also used for Cutoff when rc2 == 0).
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

/// Pairwise reduction functor for finite-segment Biot-Savart evaluation.
template <typename Real, Regularization Reg = Regularization::FiniteScully, typename AccReal = double>
struct SegmentReduceFunctor {
    using target_type = tenuon::core::Vec3<Real>;
    using source_type = SegmentSource<Real>;
    using acc_type = tenuon::core::Vec3<AccReal>;
    using output_type = tenuon::core::Vec3<Real>;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE acc_type zero() const noexcept {
        return acc_type::zero();
    }

    TENUON_HD TENUON_FORCEINLINE void accumulate(
        acc_type& acc, const target_type& t, const source_type& s) const noexcept {
        const auto v = eval_biot_savart_segment<Real, Reg>(t, s);
        acc.x += static_cast<AccReal>(v.x);
        acc.y += static_cast<AccReal>(v.y);
        acc.z += static_cast<AccReal>(v.z);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE output_type finalize(
        const target_type& /*t*/, const acc_type& acc) const noexcept {
        return {
            static_cast<Real>(acc.x),
            static_cast<Real>(acc.y),
            static_cast<Real>(acc.z),
        };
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
template <typename Real, Regularization Reg = Regularization::FiniteScully, typename AccReal = double>
struct RayReduceFunctor {
    using target_type = tenuon::core::Vec3<Real>;
    using source_type = RaySource<Real>;
    using acc_type = tenuon::core::Vec3<AccReal>;
    using output_type = tenuon::core::Vec3<Real>;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE acc_type zero() const noexcept {
        return acc_type::zero();
    }

    TENUON_HD TENUON_FORCEINLINE void accumulate(
        acc_type& acc, const target_type& t, const source_type& s) const noexcept {
        const auto v = eval_biot_savart_ray<Real, Reg>(t, s);
        acc.x += static_cast<AccReal>(v.x);
        acc.y += static_cast<AccReal>(v.y);
        acc.z += static_cast<AccReal>(v.z);
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE output_type finalize(
        const target_type& /*t*/, const acc_type& acc) const noexcept {
        return {
            static_cast<Real>(acc.x),
            static_cast<Real>(acc.y),
            static_cast<Real>(acc.z),
        };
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

/// Dispatch finite-segment Biot-Savart reduction over arbitrary Regularization enum.
template <typename Real, int BLOCK_SIZE = 128, int TARGETS_PER_THREAD = 1>
void biot_savart_segment_eval(
    tenuon::core::ConstVec3AoS<Real> targets,
    SegmentSourceView<Real> sources,
    tenuon::core::Vec3AoS<Real> out,
    Regularization reg,
    tenuon::core::Backend backend,
    const tenuon::core::Stream& stream) {
    switch (reg) {
        case Regularization::FiniteScully:
            tenuon::interact::tiled_reduce<BLOCK_SIZE, TARGETS_PER_THREAD>(
                targets, sources, out,
                SegmentReduceFunctor<Real, Regularization::FiniteScully, double>{},
                backend, stream);
            return;
        case Regularization::Algebraic:
            tenuon::interact::tiled_reduce<BLOCK_SIZE, TARGETS_PER_THREAD>(
                targets, sources, out,
                SegmentReduceFunctor<Real, Regularization::Algebraic, double>{},
                backend, stream);
            return;
        case Regularization::Cutoff:
            tenuon::interact::tiled_reduce<BLOCK_SIZE, TARGETS_PER_THREAD>(
                targets, sources, out,
                SegmentReduceFunctor<Real, Regularization::Cutoff, double>{},
                backend, stream);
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
    const tenuon::core::Stream& stream) {
    switch (reg) {
        case Regularization::FiniteScully:
            tenuon::interact::tiled_assemble<BLOCK_SIZE>(
                targets, sources, out,
                SegmentMatrixFunctor<Real, Regularization::FiniteScully>{},
                backend, stream);
            return;
        case Regularization::Algebraic:
            tenuon::interact::tiled_assemble<BLOCK_SIZE>(
                targets, sources, out,
                SegmentMatrixFunctor<Real, Regularization::Algebraic>{},
                backend, stream);
            return;
        case Regularization::Cutoff:
            tenuon::interact::tiled_assemble<BLOCK_SIZE>(
                targets, sources, out,
                SegmentMatrixFunctor<Real, Regularization::Cutoff>{},
                backend, stream);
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
    const tenuon::core::Stream& stream) {
    if (reg == Regularization::Algebraic) {
        tenuon::interact::tiled_reduce<BLOCK_SIZE, TARGETS_PER_THREAD>(
            targets, sources, out,
            RayReduceFunctor<Real, Regularization::Algebraic, double>{},
            backend, stream);
    } else {
        tenuon::interact::tiled_reduce<BLOCK_SIZE, TARGETS_PER_THREAD>(
            targets, sources, out,
            RayReduceFunctor<Real, Regularization::FiniteScully, double>{},
            backend, stream);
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
    const tenuon::core::Stream& stream) {
    if (reg == Regularization::Algebraic) {
        tenuon::interact::tiled_assemble<BLOCK_SIZE>(
            targets, sources, out,
            RayMatrixFunctor<Real, Regularization::Algebraic>{},
            backend, stream);
    } else {
        tenuon::interact::tiled_assemble<BLOCK_SIZE>(
            targets, sources, out,
            RayMatrixFunctor<Real, Regularization::FiniteScully>{},
            backend, stream);
    }
}

}  // namespace tenuon::ops
