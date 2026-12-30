// Author: Manuel Alejandro Rodriguez Diaz, PhD
#pragma once

// Domain-neutral 3D planar polygon Laplace layer-potential operators.
//
// Computes constant-density single-layer (Phi_S, grad Phi_S) and double-layer
// (Phi_D, grad Phi_D) Laplace Green's integrals over planar triangles (N_v = 3)
// and quadrilaterals (N_v = 4) using:
//   - Van Oosterom and Strackee (1983) signed solid angle with regrouped
//     cancellation-free denominator near thin polygons.
//   - Hess and Smith (1964, 1967) / Newman (1986) edge-cosine-sine integrals
//     with cancellation-free edge logarithms (zero slope divisions).
//   - Stokes' theorem equivalence for near-field double-layer gradients via
//     closed boundary Biot-Savart line integrals (eval_biot_savart_segment).
//   - Jackson (1999, section 4.1) Cartesian quadrupole (or monopole) far-field
//     expansion about the area centroid.
//
// Precision Contract (docs/ventorum_contract.md section 3):
//   - Planar geometry precomputation and near-field/far-field evaluation always
//     execute in IEEE-754 float64 to preserve edge and on-plane accuracy.
//   - Dense matrix outputs support both float64 and float32 (OutReal) so GPU
//     solvers can halve matrix VRAM while keeping full FP64 assembly accuracy.
//
// CUDA Shared-Memory & Register Discipline:
//   - Polygon tiles use TILE_SIZE = 32 (<= 15 KB static __shared__ in FP64),
//     well under the 48 KB per-block limit.
//   - Shared elements are consumed by const reference with scalar corner
//     distances so hot kernels compile with 0 bytes local-memory spill.

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "tenuon/core/config.hpp"
#include "tenuon/core/cpu_pool.hpp"
#include "tenuon/core/device_buffer.hpp"
#include "tenuon/core/math_types.hpp"
#include "tenuon/core/stream.hpp"
#include "tenuon/core/views.hpp"
#include "tenuon/interact/tiled_assemble.cuh"
#include "tenuon/interact/tiled_reduce.cuh"
#include "tenuon/ops/biot_savart.cuh"
#include "tenuon/ops/cpu_tile_utils.hpp"

namespace tenuon::ops {

/// On-plane jump limit convention for discontinuous boundary integrals.
enum class PlaneLimit : std::uint8_t {
    MinusNormal = 0,     // Limit from -normal side: Phi_D -> +1/2, dPhi_S/dn -> -1/2
    PlusNormal = 1,      // Limit from +normal side: Phi_D -> -1/2, dPhi_S/dn -> +1/2
    PrincipalValue = 2,  // Cauchy principal value:  Phi_D -> 0,    dPhi_S/dn -> 0
};

/// Far-field multipole expansion order.
enum class FarFieldMode : std::uint8_t {
    Quadrupole = 0,  // Area + second moments of area about area centroid: O((D/r)^3)
    Monopole = 1,    // Leading area monopole/dipole only: O((D/r)^2)
};

/// Shared-memory tile size for Polygon3DElement<double> (~440 B each -> ~14 KB/block).
inline constexpr int kPolygonTileSize = 32;

/// Shared-memory tile size for paired Polygon3DElement<double> arrays (2 x 16 x 440 B -> ~14 KB/block).
inline constexpr int kPolygonPairTileSize = 16;

/// Self-contained precomputed planar polygon geometry element (POD, GPU/CPU friendly).
template <typename Real>
struct Polygon3DElement {
    tenuon::core::Vec3<Real> corners_proj[4];
    tenuon::core::Vec3<Real> origin;
    tenuon::core::Vec3<Real> e1;
    tenuon::core::Vec3<Real> e2;
    tenuon::core::Vec3<Real> normal;
    tenuon::core::Vec3<Real> far_center;
    Real x_loc[4];
    Real y_loc[4];
    Real edge_len[4];
    Real edge_cos[4];
    Real edge_sin[4];
    Real area;
    Real diameter;
    Real q_xx;
    Real q_xy;
    Real q_yy;
    Real plane_tol;
    Real segment_tol;
    std::uint8_t edge_mask;  // bit k set if edge k is active (non-degenerate)
    std::uint8_t pad_[3];
};

/// Non-owning view over precomputed Polygon3DElement arrays.
template <typename Real>
struct Polygon3DView {
    const Polygon3DElement<Real>* TENUON_RESTRICT elems = nullptr;
    tenuon::core::Index size = 0;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE Polygon3DElement<Real> load(
        tenuon::core::Index j) const noexcept {
        return elems[j];
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE const Polygon3DElement<Real>& at_ref(
        tenuon::core::Index j) const noexcept {
        return elems[j];
    }
};

/// Weighted polygon source for matrix-free evaluation of potentials and gradients.
template <typename Real>
struct WeightedPolygon3D {
    Polygon3DElement<Real> poly;
    Real single_density;
    Real double_density;
};

template <typename Real>
struct WeightedPolygon3DView {
    const Polygon3DElement<Real>* TENUON_RESTRICT elems = nullptr;
    const Real* TENUON_RESTRICT single_density = nullptr;
    const Real* TENUON_RESTRICT double_density = nullptr;
    tenuon::core::Index size = 0;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE WeightedPolygon3D<Real> load(
        tenuon::core::Index j) const noexcept {
        return {
            elems[j],
            single_density != nullptr ? single_density[j] : Real(0),
            double_density != nullptr ? double_density[j] : Real(0),
        };
    }
};

/// Dual output (scalar potential + 3D gradient vector) for matrix-free evaluation.
template <typename Real>
struct PotentialAndGrad {
    Real phi;
    tenuon::core::Vec3<Real> grad;
};

template <typename Real>
struct PotentialAndGradOutputView {
    Real* TENUON_RESTRICT phi = nullptr;
    Real* TENUON_RESTRICT grad = nullptr;  // (N_t, 3) AoS or nullptr
    tenuon::core::Index size = 0;

    TENUON_HD TENUON_FORCEINLINE void store(
        tenuon::core::Index i, const PotentialAndGrad<Real>& val) const noexcept {
        if (phi != nullptr) {
            phi[i] = val.phi;
        }
        if (grad != nullptr) {
            const std::size_t base = static_cast<std::size_t>(i) * 3U;
            grad[base] = val.grad.x;
            grad[base + 1U] = val.grad.y;
            grad[base + 2U] = val.grad.z;
        }
    }
};

/// Validate far_field_ratio > 0 (finite positive or +infinity).
inline void validate_far_field_ratio(double far_field_ratio) {
    if (std::isnan(far_field_ratio) || far_field_ratio <= 0.0) {
        throw std::invalid_argument("far_field_ratio must be strictly positive (or +inf)");
    }
}

/// Precompute a single planar polygon element from 4 corner coordinates.
/// Triangles are specified with p3 == p2 (or p3 == p0, normalized to p3 = p2).
template <typename Real>
[[nodiscard]] TENUON_HD Polygon3DElement<Real> build_polygon3d_element(
    tenuon::core::Vec3<Real> p0,
    tenuon::core::Vec3<Real> p1,
    tenuon::core::Vec3<Real> p2,
    tenuon::core::Vec3<Real> p3) noexcept {
    using M = tenuon::core::Math<Real>;
    using V3 = tenuon::core::Vec3<Real>;

    if (p3.x == p0.x && p3.y == p0.y && p3.z == p0.z) {
        p3 = p2;
    }

    const V3 raw_p[4] = {p0, p1, p2, p3};
    Real diam_sq = Real(0);
    Real scale = Real(0);
    TENUON_UNROLL
    for (int i = 0; i < 4; ++i) {
        scale = M::max(scale, M::abs(raw_p[i].x));
        scale = M::max(scale, M::abs(raw_p[i].y));
        scale = M::max(scale, M::abs(raw_p[i].z));
        TENUON_UNROLL
        for (int j = i + 1; j < 4; ++j) {
            const V3 diff = raw_p[i] - raw_p[j];
            diam_sq = M::max(diam_sq, tenuon::core::dot(diff, diff));
        }
    }
    const Real diameter = M::sqrt(diam_sq);
    const Real eps = M::mach_eps();
    const Real tiny = M::max(static_cast<Real>(1.0e-12) * diameter, Real(8) * eps * scale);

    const V3 d02 = p2 - p0;
    const V3 d13 = p3 - p1;
    const V3 n_raw = tenuon::core::cross(d02, d13);
    const Real n_norm = tenuon::core::norm(n_raw);
    const V3 normal = n_raw / M::max(n_norm, M::eps_floor());

    const V3 p_avg = (p0 + p1 + p2 + p3) * Real(0.25);
    V3 proj[4];
    TENUON_UNROLL
    for (int k = 0; k < 4; ++k) {
        const Real dist = tenuon::core::dot(raw_p[k] - p_avg, normal);
        proj[k] = raw_p[k] - normal * dist;
    }

    const bool is_tri = tenuon::core::norm(p3 - p2) <= tiny;
    const V3 origin = is_tri
        ? (proj[0] + proj[1] + proj[2]) * (Real(1) / Real(3))
        : (proj[0] + proj[1] + proj[2] + proj[3]) * Real(0.25);

    const V3 v01 = proj[1] - proj[0];
    const Real len01 = tenuon::core::norm(v01);
    const V3 v02 = proj[2] - proj[0];
    const Real len02 = tenuon::core::norm(v02);
    const bool use_02 = (len01 <= tiny);
    const V3 e1 = (use_02 ? v02 : v01) / M::max(use_02 ? len02 : len01, M::eps_floor());
    const V3 e2 = tenuon::core::cross(normal, e1);

    Polygon3DElement<Real> elem{};
    elem.origin = origin;
    elem.e1 = e1;
    elem.e2 = e2;
    elem.normal = normal;
    elem.area = Real(0.5) * n_norm;
    elem.diameter = diameter;
    elem.edge_mask = 0U;

    TENUON_UNROLL
    for (int k = 0; k < 4; ++k) {
        elem.corners_proj[k] = proj[k];
        const V3 disp = proj[k] - origin;
        elem.x_loc[k] = tenuon::core::dot(disp, e1);
        elem.y_loc[k] = tenuon::core::dot(disp, e2);
    }

    TENUON_UNROLL
    for (int k = 0; k < 4; ++k) {
        const int kn = (k + 1) & 3;
        const Real dx = elem.x_loc[kn] - elem.x_loc[k];
        const Real dy = elem.y_loc[kn] - elem.y_loc[k];
        const Real dk = M::hypot(dx, dy);
        elem.edge_len[k] = dk;
        if (dk > tiny) {
            elem.edge_mask |= static_cast<std::uint8_t>(1U << k);
            const Real inv_dk = Real(1) / dk;
            elem.edge_cos[k] = dx * inv_dk;
            elem.edge_sin[k] = dy * inv_dk;
        } else {
            elem.edge_cos[k] = Real(0);
            elem.edge_sin[k] = Real(0);
        }
    }

    Real a_poly = Real(0);
    Real cx_num = Real(0);
    Real cy_num = Real(0);
    Real i_xx = Real(0);
    Real i_yy = Real(0);
    Real i_xy = Real(0);
    TENUON_UNROLL
    for (int k = 0; k < 4; ++k) {
        const int kn = (k + 1) & 3;
        const Real x0 = elem.x_loc[k];
        const Real y0 = elem.y_loc[k];
        const Real x1 = elem.x_loc[kn];
        const Real y1 = elem.y_loc[kn];
        const Real cr = x0 * y1 - x1 * y0;
        a_poly += Real(0.5) * cr;
        cx_num += (x0 + x1) * cr / Real(6);
        cy_num += (y0 + y1) * cr / Real(6);
        i_xx += (x0 * x0 + x0 * x1 + x1 * x1) * cr / Real(12);
        i_yy += (y0 * y0 + y0 * y1 + y1 * y1) * cr / Real(12);
        i_xy += (x0 * y1 + Real(2) * x0 * y0 + Real(2) * x1 * y1 + x1 * y0) * cr / Real(24);
    }
    const Real inv_a = (M::abs(a_poly) > Real(0)) ? (Real(1) / a_poly) : Real(1);
    const Real cx = cx_num * inv_a;
    const Real cy = cy_num * inv_a;
    const Real sgn = (a_poly > Real(0)) ? Real(1) : ((a_poly < Real(0)) ? Real(-1) : Real(0));
    elem.q_xx = sgn * (i_xx - a_poly * cx * cx);
    elem.q_xy = sgn * (i_xy - a_poly * cx * cy);
    elem.q_yy = sgn * (i_yy - a_poly * cy * cy);
    elem.far_center = origin + e1 * cx + e2 * cy;

    const Real tol = Real(32) * eps * (tenuon::core::norm(origin) + diameter);
    elem.plane_tol = tol;
    elem.segment_tol = tol;
    return elem;
}

/// Precompute Polygon3DElement array on CPU from contiguous (M, 4, 3) corners.
template <typename Real>
void precompute_polygons_3d_from_corners_cpu(
    const Real* TENUON_RESTRICT corners,
    tenuon::core::Index n_polys,
    Polygon3DElement<Real>* TENUON_RESTRICT out,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    auto run_m = [&](tenuon::core::Index m) {
        const std::size_t base = static_cast<std::size_t>(m) * 12U;
        const tenuon::core::Vec3<Real> p0{corners[base + 0U], corners[base + 1U], corners[base + 2U]};
        const tenuon::core::Vec3<Real> p1{corners[base + 3U], corners[base + 4U], corners[base + 5U]};
        const tenuon::core::Vec3<Real> p2{corners[base + 6U], corners[base + 7U], corners[base + 8U]};
        const tenuon::core::Vec3<Real> p3{corners[base + 9U], corners[base + 10U], corners[base + 11U]};
        out[m] = build_polygon3d_element(p0, p1, p2, p3);
    };
    if (num_threads == 1 || n_polys < 512) {
        for (tenuon::core::Index m = 0; m < n_polys; ++m) {
            run_m(m);
        }
    } else {
        tenuon::core::parallel_for(n_polys, num_threads, run_m);
    }
}

#if TENUON_GPU_DEVICE_COMPILATION
namespace detail {

template <typename Real>
__global__ void precompute_polygons_3d_kernel(
    const Real* TENUON_RESTRICT corners,
    tenuon::core::Index n_polys,
    Polygon3DElement<Real>* TENUON_RESTRICT out) {
    const tenuon::core::Index m =
        static_cast<tenuon::core::Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m < n_polys) {
        const std::size_t base = static_cast<std::size_t>(m) * 12U;
        const tenuon::core::Vec3<Real> p0{corners[base + 0U], corners[base + 1U], corners[base + 2U]};
        const tenuon::core::Vec3<Real> p1{corners[base + 3U], corners[base + 4U], corners[base + 5U]};
        const tenuon::core::Vec3<Real> p2{corners[base + 6U], corners[base + 7U], corners[base + 8U]};
        const tenuon::core::Vec3<Real> p3{corners[base + 9U], corners[base + 10U], corners[base + 11U]};
        out[m] = build_polygon3d_element(p0, p1, p2, p3);
    }
}

}  // namespace detail

template <typename Real>
void precompute_polygons_3d_from_corners_cuda(
    const Real* TENUON_RESTRICT corners,
    tenuon::core::Index n_polys,
    Polygon3DElement<Real>* TENUON_RESTRICT out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "precompute_polygons_3d_from_corners_cuda");
    if (n_polys <= 0) {
        return;
    }
    constexpr int kBlock = 128;
    const int grid = static_cast<int>((n_polys + kBlock - 1) / kBlock);
    detail::precompute_polygons_3d_kernel<Real><<<grid, kBlock, 0, stream.native_handle()>>>(
        corners, n_polys, out);
    TENUON_GPU_CHECK(cudaGetLastError());
}

#endif

namespace detail {

/// Regrouped denominator for Van Oosterom-Strackee solid angle (avoids thin-polygon cancellation).
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real opposed_solid_angle(
    Real num_pos,
    Real z,
    Real ax, Real ay,
    Real bx, Real by,
    Real cx, Real cy,
    Real ra, Real rb, Real rc) noexcept {
    using M = tenuon::core::Math<Real>;
    const Real inv = Real(1) / ra;
    const Real ux = ax * inv;
    const Real uy = ay * inv;
    const Real uz = z * inv;
    const Real den =
        (bx + rb * ux) * (cx + rc * ux) +
        (by + rb * uy) * (cy + rc * uy) +
        (z + rb * uz) * (z + rc * uz);
    return Real(2) * M::atan2(num_pos * inv, den);
}

/// Signed solid angle of one triangle (k0, k1, k2) in local coordinates (scalar corner distances).
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real triangle_solid_angle_pos(
    Real x, Real y, Real z,
    Real xk0, Real yk0, Real r0,
    Real xk1, Real yk1, Real r1,
    Real xk2, Real yk2, Real r2) noexcept {
    using M = tenuon::core::Math<Real>;

    const Real dx0 = xk0 - x;
    const Real dy0 = yk0 - y;
    const Real dx1 = xk1 - x;
    const Real dy1 = yk1 - y;
    const Real dx2 = xk2 - x;
    const Real dy2 = yk2 - y;

    const Real area2 = (xk1 - xk0) * (yk2 - yk0) - (yk1 - yk0) * (xk2 - xk0);
    const Real num_pos = area2 * z;

    const Real z2 = z * z;
    const Real dot01 = dx0 * dx1 + dy0 * dy1 + z2;
    const Real dot02 = dx0 * dx2 + dy0 * dy2 + z2;
    const Real dot12 = dx1 * dx2 + dy1 * dy2 + z2;

    const Real r012 = r0 * r1 * r2;
    const Real den = r012 + dot01 * r2 + dot02 * r1 + dot12 * r0;
    const Real ratio = Real(4) * M::mach_eps() / static_cast<Real>(1.0e-12);

    if (M::max(M::abs(num_pos), M::abs(den)) < ratio * r012) {
        if (dot01 < Real(0) && dot02 < Real(0) && dot12 >= Real(0) && r0 > Real(0)) {
            return opposed_solid_angle(num_pos, z, dx0, dy0, dx1, dy1, dx2, dy2, r0, r1, r2);
        }
        if (dot01 < Real(0) && dot12 < Real(0) && dot02 >= Real(0) && r1 > Real(0)) {
            return opposed_solid_angle(num_pos, z, dx1, dy1, dx2, dy2, dx0, dy0, r1, r2, r0);
        }
        if (dot02 < Real(0) && dot12 < Real(0) && dot01 >= Real(0) && r2 > Real(0)) {
            return opposed_solid_angle(num_pos, z, dx2, dy2, dx0, dy0, dx1, dy1, r2, r0, r1);
        }
    }
    return Real(2) * M::atan2(num_pos, den);
}

/// In-plane winding angle in [0, 2*pi]: 2*pi inside, 0 outside, pi on an edge, theta at a corner.
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real plane_winding_angle(
    Real x, Real y, const Polygon3DElement<Real>& poly) noexcept {
    using M = tenuon::core::Math<Real>;
    const Real tol = poly.plane_tol;
    Real total = Real(0);

    TENUON_UNROLL
    for (int k = 0; k < 4; ++k) {
        if ((poly.edge_mask & static_cast<std::uint8_t>(1U << k)) == 0U) {
            continue;
        }
        const int kn = (k + 1) & 3;
        const Real ax = poly.x_loc[k] - x;
        const Real ay = poly.y_loc[k] - y;
        const Real bx = poly.x_loc[kn] - x;
        const Real by = poly.y_loc[kn] - y;
        const Real cr = ax * by - ay * bx;
        const Real dt = ax * bx + ay * by;
        const Real ra = M::hypot(ax, ay);
        const Real rb = M::hypot(bx, by);
        const bool on_edge =
            ((M::abs(cr) <= tol * poly.edge_len[k]) && (dt <= Real(0))) ||
            (ra <= tol) || (rb <= tol);
        if (!on_edge) {
            total += M::atan2(cr, dt);
        }
    }
    return total;
}

/// Total signed solid angle of polygon (positive on +normal side), honoring PlaneLimit on-plane.
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real polygon_solid_angle_pos(
    Real x, Real y, Real z,
    const Polygon3DElement<Real>& poly,
    Real r0, Real r1, Real r2, Real r3,
    PlaneLimit plane_limit) noexcept {
    using M = tenuon::core::Math<Real>;

    if (M::abs(z) <= poly.plane_tol) {
        if (plane_limit == PlaneLimit::PrincipalValue) {
            return Real(0);
        }
        const Real winding = plane_winding_angle(x, y, poly);
        return (plane_limit == PlaneLimit::MinusNormal) ? -winding : winding;
    }

    Real omega = triangle_solid_angle_pos(
        x, y, z,
        poly.x_loc[0], poly.y_loc[0], r0,
        poly.x_loc[1], poly.y_loc[1], r1,
        poly.x_loc[2], poly.y_loc[2], r2);
    const bool quad_second_tri =
        ((poly.edge_mask & static_cast<std::uint8_t>(1U << 2)) != 0U) &&
        ((poly.edge_mask & static_cast<std::uint8_t>(1U << 3)) != 0U);
    if (quad_second_tri) {
        omega += triangle_solid_angle_pos(
            x, y, z,
            poly.x_loc[0], poly.y_loc[0], r0,
            poly.x_loc[2], poly.y_loc[2], r2,
            poly.x_loc[3], poly.y_loc[3], r3);
    }
    return omega;
}

/// Cancellation-free edge logarithm ln((ra + rb + d) / (ra + rb - d)).
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real edge_log_term(
    Real x, Real y, Real z,
    Real xa, Real ya, Real xb, Real yb,
    Real ra, Real rb, Real dk) noexcept {
    using M = tenuon::core::Math<Real>;
    const Real ax = xa - x;
    const Real ay = ya - y;
    const Real bx = xb - x;
    const Real by = yb - y;
    const Real z2 = z * z;
    const Real dt = ax * bx + ay * by + z2;
    const Real cr = ax * by - ay * bx;
    const Real rr = ra * rb;
    const Real cross2 = cr * cr + z2 * dk * dk;
    const Real s = (dt >= Real(0))
        ? (rr + dt)
        : (cross2 / M::max(rr - dt, M::eps_floor()));
    if (s <= Real(0)) {
        return Real(0);
    }
    return Real(2) * M::log(ra + rb + dk) - M::log(Real(2) * s);
}

}  // namespace detail

/// Evaluate unit-density single-layer potential Phi_S only (skips unused Phi_D outputs).
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real eval_laplace_polygon_single_potential(
    const tenuon::core::Vec3<Real>& xp,
    const Polygon3DElement<Real>& poly,
    PlaneLimit plane_limit,
    Real far_field_ratio,
    FarFieldMode far_mode) noexcept {
    using M = tenuon::core::Math<Real>;
    using V3 = tenuon::core::Vec3<Real>;

    const V3 r_far_vec = xp - poly.far_center;
    const Real r_far_sq = tenuon::core::dot(r_far_vec, r_far_vec);
    const Real far_thresh = far_field_ratio * poly.diameter;
    if (M::isfinite(far_field_ratio) && r_far_sq > far_thresh * far_thresh) {
        const Real r = M::max(M::sqrt(r_far_sq), M::eps_floor());
        if (far_mode == FarFieldMode::Quadrupole) {
            const Real inv_r2 = Real(1) / (r * r);
            const Real r3 = r * r * r;
            const Real x_far = tenuon::core::dot(r_far_vec, poly.e1);
            const Real y_far = tenuon::core::dot(r_far_vec, poly.e2);
            const Real a =
                poly.q_xx * x_far * x_far +
                Real(2) * poly.q_xy * x_far * y_far +
                poly.q_yy * y_far * y_far;
            const Real q = poly.q_xx + poly.q_yy;
            const Real t_s = (Real(1.5) * a * inv_r2 - Real(0.5) * q) / r3;
            return -M::inv_4pi() * (poly.area / r + t_s);
        }
        return -M::inv_4pi() * (poly.area / r);
    }

    const V3 rel = xp - poly.origin;
    const Real x_loc = tenuon::core::dot(rel, poly.e1);
    const Real y_loc = tenuon::core::dot(rel, poly.e2);
    const Real z_loc = tenuon::core::dot(rel, poly.normal);
    const Real z2 = z_loc * z_loc;

    const Real dx0 = x_loc - poly.x_loc[0];
    const Real dy0 = y_loc - poly.y_loc[0];
    const Real dx1 = x_loc - poly.x_loc[1];
    const Real dy1 = y_loc - poly.y_loc[1];
    const Real dx2 = x_loc - poly.x_loc[2];
    const Real dy2 = y_loc - poly.y_loc[2];
    const Real dx3 = x_loc - poly.x_loc[3];
    const Real dy3 = y_loc - poly.y_loc[3];
    const Real r0 = M::sqrt(dx0 * dx0 + dy0 * dy0 + z2);
    const Real r1 = M::sqrt(dx1 * dx1 + dy1 * dy1 + z2);
    const Real r2 = M::sqrt(dx2 * dx2 + dy2 * dy2 + z2);
    const Real r3 = M::sqrt(dx3 * dx3 + dy3 * dy3 + z2);

    const Real omega_pos = (M::abs(z_loc) > poly.plane_tol)
        ? detail::polygon_solid_angle_pos(x_loc, y_loc, z_loc, poly, r0, r1, r2, r3, plane_limit)
        : Real(0);

    Real sum_edge = Real(0);
    auto accum_edge = [&](int k, int kn, Real ra, Real rb) {
        if ((poly.edge_mask & static_cast<std::uint8_t>(1U << k)) != 0U) {
            const Real qk = detail::edge_log_term(
                x_loc, y_loc, z_loc,
                poly.x_loc[k], poly.y_loc[k],
                poly.x_loc[kn], poly.y_loc[kn],
                ra, rb, poly.edge_len[k]);
            const Real pk = (x_loc - poly.x_loc[k]) * poly.edge_sin[k] -
                            (y_loc - poly.y_loc[k]) * poly.edge_cos[k];
            sum_edge += pk * qk;
        }
    };
    accum_edge(0, 1, r0, r1);
    accum_edge(1, 2, r1, r2);
    accum_edge(2, 3, r2, r3);
    accum_edge(3, 0, r3, r0);
    return M::inv_4pi() * (sum_edge + z_loc * omega_pos);
}

/// Evaluate unit-density double-layer potential Phi_D only (skips edge logarithms).
template <typename Real>
[[nodiscard]] TENUON_HD TENUON_FORCEINLINE Real eval_laplace_polygon_double_potential(
    const tenuon::core::Vec3<Real>& xp,
    const Polygon3DElement<Real>& poly,
    PlaneLimit plane_limit,
    Real far_field_ratio,
    FarFieldMode far_mode) noexcept {
    using M = tenuon::core::Math<Real>;
    using V3 = tenuon::core::Vec3<Real>;

    const V3 r_far_vec = xp - poly.far_center;
    const Real r_far_sq = tenuon::core::dot(r_far_vec, r_far_vec);
    const Real far_thresh = far_field_ratio * poly.diameter;
    if (M::isfinite(far_field_ratio) && r_far_sq > far_thresh * far_thresh) {
        const Real r = M::max(M::sqrt(r_far_sq), M::eps_floor());
        const Real inv_r2 = Real(1) / (r * r);
        const Real r3 = r * r * r;
        const Real z_far = tenuon::core::dot(r_far_vec, poly.normal);

        if (far_mode == FarFieldMode::Quadrupole) {
            const Real x_far = tenuon::core::dot(r_far_vec, poly.e1);
            const Real y_far = tenuon::core::dot(r_far_vec, poly.e2);
            const Real a =
                poly.q_xx * x_far * x_far +
                Real(2) * poly.q_xy * x_far * y_far +
                poly.q_yy * y_far * y_far;
            const Real q = poly.q_xx + poly.q_yy;
            const Real f_d = (Real(1.5) * q - Real(7.5) * a * inv_r2) * inv_r2 / r3;
            return M::inv_4pi() * z_far * (f_d - poly.area / r3);
        }
        return -M::inv_4pi() * (poly.area * z_far / r3);
    }

    const V3 rel = xp - poly.origin;
    const Real x_loc = tenuon::core::dot(rel, poly.e1);
    const Real y_loc = tenuon::core::dot(rel, poly.e2);
    const Real z_loc = tenuon::core::dot(rel, poly.normal);
    const Real z2 = z_loc * z_loc;

    const Real dx0 = x_loc - poly.x_loc[0];
    const Real dy0 = y_loc - poly.y_loc[0];
    const Real dx1 = x_loc - poly.x_loc[1];
    const Real dy1 = y_loc - poly.y_loc[1];
    const Real dx2 = x_loc - poly.x_loc[2];
    const Real dy2 = y_loc - poly.y_loc[2];
    const Real dx3 = x_loc - poly.x_loc[3];
    const Real dy3 = y_loc - poly.y_loc[3];
    const Real r0 = M::sqrt(dx0 * dx0 + dy0 * dy0 + z2);
    const Real r1 = M::sqrt(dx1 * dx1 + dy1 * dy1 + z2);
    const Real r2 = M::sqrt(dx2 * dx2 + dy2 * dy2 + z2);
    const Real r3 = M::sqrt(dx3 * dx3 + dy3 * dy3 + z2);

    const Real omega_pos = detail::polygon_solid_angle_pos(
        x_loc, y_loc, z_loc, poly, r0, r1, r2, r3, plane_limit);
    return -M::inv_4pi() * omega_pos;
}

/// Evaluate unit-density double-layer and single-layer potentials (Phi_D, Phi_S) in a single pass.
template <typename Real>
TENUON_HD TENUON_FORCEINLINE void eval_laplace_polygon_potentials(
    const tenuon::core::Vec3<Real>& xp,
    const Polygon3DElement<Real>& poly,
    PlaneLimit plane_limit,
    Real far_field_ratio,
    FarFieldMode far_mode,
    Real& phi_d,
    Real& phi_s) noexcept {
    using M = tenuon::core::Math<Real>;
    using V3 = tenuon::core::Vec3<Real>;

    const V3 r_far_vec = xp - poly.far_center;
    const Real r_far_sq = tenuon::core::dot(r_far_vec, r_far_vec);
    const Real far_thresh = far_field_ratio * poly.diameter;
    if (M::isfinite(far_field_ratio) && r_far_sq > far_thresh * far_thresh) {
        const Real r = M::max(M::sqrt(r_far_sq), M::eps_floor());
        const Real inv_r2 = Real(1) / (r * r);
        const Real r3 = r * r * r;
        const Real z_far = tenuon::core::dot(r_far_vec, poly.normal);

        if (far_mode == FarFieldMode::Quadrupole) {
            const Real x_far = tenuon::core::dot(r_far_vec, poly.e1);
            const Real y_far = tenuon::core::dot(r_far_vec, poly.e2);
            const Real a =
                poly.q_xx * x_far * x_far +
                Real(2) * poly.q_xy * x_far * y_far +
                poly.q_yy * y_far * y_far;
            const Real q = poly.q_xx + poly.q_yy;
            const Real t_s = (Real(1.5) * a * inv_r2 - Real(0.5) * q) / r3;
            const Real f_d = (Real(1.5) * q - Real(7.5) * a * inv_r2) * inv_r2 / r3;
            phi_s = -M::inv_4pi() * (poly.area / r + t_s);
            phi_d = M::inv_4pi() * z_far * (f_d - poly.area / r3);
        } else {
            phi_s = -M::inv_4pi() * (poly.area / r);
            phi_d = -M::inv_4pi() * (poly.area * z_far / r3);
        }
        return;
    }

    const V3 rel = xp - poly.origin;
    const Real x_loc = tenuon::core::dot(rel, poly.e1);
    const Real y_loc = tenuon::core::dot(rel, poly.e2);
    const Real z_loc = tenuon::core::dot(rel, poly.normal);
    const Real z2 = z_loc * z_loc;

    const Real dx0 = x_loc - poly.x_loc[0];
    const Real dy0 = y_loc - poly.y_loc[0];
    const Real dx1 = x_loc - poly.x_loc[1];
    const Real dy1 = y_loc - poly.y_loc[1];
    const Real dx2 = x_loc - poly.x_loc[2];
    const Real dy2 = y_loc - poly.y_loc[2];
    const Real dx3 = x_loc - poly.x_loc[3];
    const Real dy3 = y_loc - poly.y_loc[3];
    const Real r0 = M::sqrt(dx0 * dx0 + dy0 * dy0 + z2);
    const Real r1 = M::sqrt(dx1 * dx1 + dy1 * dy1 + z2);
    const Real r2 = M::sqrt(dx2 * dx2 + dy2 * dy2 + z2);
    const Real r3 = M::sqrt(dx3 * dx3 + dy3 * dy3 + z2);

    const Real omega_pos = detail::polygon_solid_angle_pos(
        x_loc, y_loc, z_loc, poly, r0, r1, r2, r3, plane_limit);
    phi_d = -M::inv_4pi() * omega_pos;

    Real sum_edge = Real(0);
    auto accum_edge = [&](int k, int kn, Real ra, Real rb) {
        if ((poly.edge_mask & static_cast<std::uint8_t>(1U << k)) != 0U) {
            const Real qk = detail::edge_log_term(
                x_loc, y_loc, z_loc,
                poly.x_loc[k], poly.y_loc[k],
                poly.x_loc[kn], poly.y_loc[kn],
                ra, rb, poly.edge_len[k]);
            const Real pk = (x_loc - poly.x_loc[k]) * poly.edge_sin[k] -
                            (y_loc - poly.y_loc[k]) * poly.edge_cos[k];
            sum_edge += pk * qk;
        }
    };
    accum_edge(0, 1, r0, r1);
    accum_edge(1, 2, r1, r2);
    accum_edge(2, 3, r2, r3);
    accum_edge(3, 0, r3, r0);
    phi_s = M::inv_4pi() * (sum_edge + z_loc * omega_pos);
}

/// Evaluate unit-density single-layer and double-layer potentials AND gradients in a single pass.
template <typename Real>
TENUON_HD TENUON_FORCEINLINE void eval_laplace_polygon_all(
    const tenuon::core::Vec3<Real>& xp,
    const Polygon3DElement<Real>& poly,
    Real reg_radius,
    PlaneLimit plane_limit,
    Real far_field_ratio,
    FarFieldMode far_mode,
    Real& phi_d,
    Real& phi_s,
    tenuon::core::Vec3<Real>& grad_d,
    tenuon::core::Vec3<Real>& grad_s) noexcept {
    using M = tenuon::core::Math<Real>;
    using V3 = tenuon::core::Vec3<Real>;

    const V3 r_far_vec = xp - poly.far_center;
    const Real r_far_sq = tenuon::core::dot(r_far_vec, r_far_vec);
    const Real far_thresh = far_field_ratio * poly.diameter;
    if (M::isfinite(far_field_ratio) && r_far_sq > far_thresh * far_thresh) {
        const Real r = M::max(M::sqrt(r_far_sq), M::eps_floor());
        const Real inv_r2 = Real(1) / (r * r);
        const Real r3 = r * r * r;
        const Real r5 = r3 * r * r;
        const Real r7 = r5 * r * r;
        const Real z_far = tenuon::core::dot(r_far_vec, poly.normal);

        if (far_mode == FarFieldMode::Quadrupole) {
            const Real x_far = tenuon::core::dot(r_far_vec, poly.e1);
            const Real y_far = tenuon::core::dot(r_far_vec, poly.e2);
            const Real a =
                poly.q_xx * x_far * x_far +
                Real(2) * poly.q_xy * x_far * y_far +
                poly.q_yy * y_far * y_far;
            const Real q = poly.q_xx + poly.q_yy;
            const Real qr_x = poly.q_xx * x_far + poly.q_xy * y_far;
            const Real qr_y = poly.q_xy * x_far + poly.q_yy * y_far;
            const V3 q_vec = poly.e1 * qr_x + poly.e2 * qr_y;

            phi_s = -M::inv_4pi() * (poly.area / r + (Real(1.5) * a * inv_r2 - Real(0.5) * q) / r3);
            phi_d = M::inv_4pi() * z_far * ((Real(1.5) * q - Real(7.5) * a * inv_r2) * inv_r2 / r3 - poly.area / r3);

            const Real radial_s = poly.area / r3 - (Real(1.5) * q - Real(7.5) * a * inv_r2) / r5;
            grad_s = (r_far_vec * radial_s - q_vec * (Real(3) / r5)) * M::inv_4pi();

            const Real c_n = (Real(1.5) * q - Real(7.5) * a * inv_r2) / r5 - poly.area / r3;
            const Real c_r = z_far * ((Real(52.5) * a * inv_r2 - Real(7.5) * q) / r7 + Real(3) * poly.area / r5);
            const Real c_q = -Real(15) * z_far / r7;
            grad_d = (poly.normal * c_n + r_far_vec * c_r + q_vec * c_q) * M::inv_4pi();
        } else {
            phi_s = -M::inv_4pi() * (poly.area / r);
            phi_d = -M::inv_4pi() * (poly.area * z_far / r3);
            grad_s = r_far_vec * (M::inv_4pi() * poly.area / r3);
            grad_d = (poly.normal - r_far_vec * (Real(3) * z_far * inv_r2)) * (-M::inv_4pi() * poly.area / r3);
        }
        return;
    }

    const V3 rel = xp - poly.origin;
    const Real x_loc = tenuon::core::dot(rel, poly.e1);
    const Real y_loc = tenuon::core::dot(rel, poly.e2);
    const Real z_loc = tenuon::core::dot(rel, poly.normal);
    const Real z2 = z_loc * z_loc;

    const Real dx0 = x_loc - poly.x_loc[0];
    const Real dy0 = y_loc - poly.y_loc[0];
    const Real dx1 = x_loc - poly.x_loc[1];
    const Real dy1 = y_loc - poly.y_loc[1];
    const Real dx2 = x_loc - poly.x_loc[2];
    const Real dy2 = y_loc - poly.y_loc[2];
    const Real dx3 = x_loc - poly.x_loc[3];
    const Real dy3 = y_loc - poly.y_loc[3];
    const Real r0 = M::sqrt(dx0 * dx0 + dy0 * dy0 + z2);
    const Real r1 = M::sqrt(dx1 * dx1 + dy1 * dy1 + z2);
    const Real r2 = M::sqrt(dx2 * dx2 + dy2 * dy2 + z2);
    const Real r3 = M::sqrt(dx3 * dx3 + dy3 * dy3 + z2);

    const Real omega_pos = detail::polygon_solid_angle_pos(
        x_loc, y_loc, z_loc, poly, r0, r1, r2, r3, plane_limit);
    phi_d = -M::inv_4pi() * omega_pos;

    Real sum_edge = Real(0);
    Real sum_vx = Real(0);
    Real sum_vy = Real(0);
    V3 v_loop = V3::zero();
    const bool use_cutoff = (reg_radius <= Real(0));
    const Real rc2_eff = use_cutoff ? (poly.segment_tol * poly.segment_tol) : (reg_radius * reg_radius);

    auto accum_edge = [&](int k, int kn, Real ra, Real rb) {
        if ((poly.edge_mask & static_cast<std::uint8_t>(1U << k)) == 0U) {
            return;
        }
        const Real qk = detail::edge_log_term(
            x_loc, y_loc, z_loc,
            poly.x_loc[k], poly.y_loc[k],
            poly.x_loc[kn], poly.y_loc[kn],
            ra, rb, poly.edge_len[k]);
        const Real pk = (x_loc - poly.x_loc[k]) * poly.edge_sin[k] -
                        (y_loc - poly.y_loc[k]) * poly.edge_cos[k];
        sum_edge += pk * qk;
        sum_vx += poly.edge_sin[k] * qk;
        sum_vy -= poly.edge_cos[k] * qk;

        const SegmentSource<Real> edge_src{
            {poly.corners_proj[k].x, poly.corners_proj[k].y, poly.corners_proj[k].z, M::inv_4pi()},
            {poly.corners_proj[kn].x, poly.corners_proj[kn].y, poly.corners_proj[kn].z, rc2_eff},
        };
        if (use_cutoff) {
            v_loop += eval_biot_savart_segment<Real, Regularization::Cutoff>(xp, edge_src);
        } else {
            v_loop += eval_biot_savart_segment<Real, Regularization::FiniteScully>(xp, edge_src);
        }
    };
    accum_edge(0, 1, r0, r1);
    accum_edge(1, 2, r1, r2);
    accum_edge(2, 3, r2, r3);
    accum_edge(3, 0, r3, r0);

    phi_s = M::inv_4pi() * (sum_edge + z_loc * omega_pos);
    const Real gx_loc = M::inv_4pi() * sum_vx;
    const Real gy_loc = M::inv_4pi() * sum_vy;
    const Real gz_loc = M::inv_4pi() * omega_pos;
    grad_s = poly.e1 * gx_loc + poly.e2 * gy_loc + poly.normal * gz_loc;
    grad_d = v_loop;
}

/// Evaluate unit-density single-layer gradient +grad(Phi_S) without double-layer Biot-Savart loops.
template <typename Real>
TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> eval_laplace_polygon_single_grad(
    const tenuon::core::Vec3<Real>& xp,
    const Polygon3DElement<Real>& poly,
    PlaneLimit plane_limit,
    Real far_field_ratio,
    FarFieldMode far_mode) noexcept {
    using M = tenuon::core::Math<Real>;
    using V3 = tenuon::core::Vec3<Real>;

    const V3 r_far_vec = xp - poly.far_center;
    const Real r_far_sq = tenuon::core::dot(r_far_vec, r_far_vec);
    const Real far_thresh = far_field_ratio * poly.diameter;
    if (M::isfinite(far_field_ratio) && r_far_sq > far_thresh * far_thresh) {
        const Real r = M::max(M::sqrt(r_far_sq), M::eps_floor());
        const Real inv_r2 = Real(1) / (r * r);
        const Real r3 = r * r * r;
        if (far_mode == FarFieldMode::Quadrupole) {
            const Real r5 = r3 * r * r;
            const Real x_far = tenuon::core::dot(r_far_vec, poly.e1);
            const Real y_far = tenuon::core::dot(r_far_vec, poly.e2);
            const Real a =
                poly.q_xx * x_far * x_far +
                Real(2) * poly.q_xy * x_far * y_far +
                poly.q_yy * y_far * y_far;
            const Real q = poly.q_xx + poly.q_yy;
            const Real qr_x = poly.q_xx * x_far + poly.q_xy * y_far;
            const Real qr_y = poly.q_xy * x_far + poly.q_yy * y_far;
            const V3 q_vec = poly.e1 * qr_x + poly.e2 * qr_y;
            const Real radial_s = poly.area / r3 - (Real(1.5) * q - Real(7.5) * a * inv_r2) / r5;
            return (r_far_vec * radial_s - q_vec * (Real(3) / r5)) * M::inv_4pi();
        }
        return r_far_vec * (M::inv_4pi() * poly.area / r3);
    }

    const V3 rel = xp - poly.origin;
    const Real x_loc = tenuon::core::dot(rel, poly.e1);
    const Real y_loc = tenuon::core::dot(rel, poly.e2);
    const Real z_loc = tenuon::core::dot(rel, poly.normal);
    const Real z2 = z_loc * z_loc;

    const Real dx0 = x_loc - poly.x_loc[0];
    const Real dy0 = y_loc - poly.y_loc[0];
    const Real dx1 = x_loc - poly.x_loc[1];
    const Real dy1 = y_loc - poly.y_loc[1];
    const Real dx2 = x_loc - poly.x_loc[2];
    const Real dy2 = y_loc - poly.y_loc[2];
    const Real dx3 = x_loc - poly.x_loc[3];
    const Real dy3 = y_loc - poly.y_loc[3];
    const Real r0 = M::sqrt(dx0 * dx0 + dy0 * dy0 + z2);
    const Real r1 = M::sqrt(dx1 * dx1 + dy1 * dy1 + z2);
    const Real r2 = M::sqrt(dx2 * dx2 + dy2 * dy2 + z2);
    const Real r3 = M::sqrt(dx3 * dx3 + dy3 * dy3 + z2);

    const Real omega_pos = detail::polygon_solid_angle_pos(
        x_loc, y_loc, z_loc, poly, r0, r1, r2, r3, plane_limit);

    Real sum_vx = Real(0);
    Real sum_vy = Real(0);
    auto accum_edge = [&](int k, int kn, Real ra, Real rb) {
        if ((poly.edge_mask & static_cast<std::uint8_t>(1U << k)) == 0U) {
            return;
        }
        const Real qk = detail::edge_log_term(
            x_loc, y_loc, z_loc,
            poly.x_loc[k], poly.y_loc[k],
            poly.x_loc[kn], poly.y_loc[kn],
            ra, rb, poly.edge_len[k]);
        sum_vx += poly.edge_sin[k] * qk;
        sum_vy -= poly.edge_cos[k] * qk;
    };
    accum_edge(0, 1, r0, r1);
    accum_edge(1, 2, r1, r2);
    accum_edge(2, 3, r2, r3);
    accum_edge(3, 0, r3, r0);

    const Real gx_loc = M::inv_4pi() * sum_vx;
    const Real gy_loc = M::inv_4pi() * sum_vy;
    const Real gz_loc = M::inv_4pi() * omega_pos;
    return poly.e1 * gx_loc + poly.e2 * gy_loc + poly.normal * gz_loc;
}

/// Evaluate unit-density double-layer gradient +grad(Phi_D) via far-field expansion or closed edge loop.
template <typename Real>
TENUON_HD TENUON_FORCEINLINE tenuon::core::Vec3<Real> eval_laplace_polygon_double_grad(
    const tenuon::core::Vec3<Real>& xp,
    const Polygon3DElement<Real>& poly,
    Real reg_radius,
    Real far_field_ratio,
    FarFieldMode far_mode) noexcept {
    using M = tenuon::core::Math<Real>;
    using V3 = tenuon::core::Vec3<Real>;

    const V3 r_far_vec = xp - poly.far_center;
    const Real r_far_sq = tenuon::core::dot(r_far_vec, r_far_vec);
    const Real far_thresh = far_field_ratio * poly.diameter;
    if (M::isfinite(far_field_ratio) && r_far_sq > far_thresh * far_thresh) {
        const Real r = M::max(M::sqrt(r_far_sq), M::eps_floor());
        const Real inv_r2 = Real(1) / (r * r);
        const Real r3 = r * r * r;
        const Real z_far = tenuon::core::dot(r_far_vec, poly.normal);
        if (far_mode == FarFieldMode::Quadrupole) {
            const Real r5 = r3 * r * r;
            const Real r7 = r5 * r * r;
            const Real x_far = tenuon::core::dot(r_far_vec, poly.e1);
            const Real y_far = tenuon::core::dot(r_far_vec, poly.e2);
            const Real a =
                poly.q_xx * x_far * x_far +
                Real(2) * poly.q_xy * x_far * y_far +
                poly.q_yy * y_far * y_far;
            const Real q = poly.q_xx + poly.q_yy;
            const Real qr_x = poly.q_xx * x_far + poly.q_xy * y_far;
            const Real qr_y = poly.q_xy * x_far + poly.q_yy * y_far;
            const V3 q_vec = poly.e1 * qr_x + poly.e2 * qr_y;
            const Real c_n = (Real(1.5) * q - Real(7.5) * a * inv_r2) / r5 - poly.area / r3;
            const Real c_r = z_far * ((Real(52.5) * a * inv_r2 - Real(7.5) * q) / r7 + Real(3) * poly.area / r5);
            const Real c_q = -Real(15) * z_far / r7;
            return (poly.normal * c_n + r_far_vec * c_r + q_vec * c_q) * M::inv_4pi();
        }
        return (poly.normal - r_far_vec * (Real(3) * z_far * inv_r2)) * (-M::inv_4pi() * poly.area / r3);
    }

    V3 v_loop = V3::zero();
    const bool use_cutoff = (reg_radius <= Real(0));
    const Real rc2_eff = use_cutoff ? (poly.segment_tol * poly.segment_tol) : (reg_radius * reg_radius);
    auto accum_edge = [&](int k, int kn) {
        if ((poly.edge_mask & static_cast<std::uint8_t>(1U << k)) == 0U) {
            return;
        }
        const SegmentSource<Real> edge_src{
            {poly.corners_proj[k].x, poly.corners_proj[k].y, poly.corners_proj[k].z, M::inv_4pi()},
            {poly.corners_proj[kn].x, poly.corners_proj[kn].y, poly.corners_proj[kn].z, rc2_eff},
        };
        if (use_cutoff) {
            v_loop += eval_biot_savart_segment<Real, Regularization::Cutoff>(xp, edge_src);
        } else {
            v_loop += eval_biot_savart_segment<Real, Regularization::FiniteScully>(xp, edge_src);
        }
    };
    accum_edge(0, 1);
    accum_edge(1, 2);
    accum_edge(2, 3);
    accum_edge(3, 0);
    return v_loop;
}

}  // namespace tenuon::ops

#if TENUON_ROCM_ENABLED && TENUON_GPU_DEVICE_COMPILATION
#include "tenuon/ops/laplace_polygon_rocm.cuh"
#endif

namespace tenuon::ops {

/// Fused dual-matrix functor assembling (Phi_D, Phi_S) in FP64 with cast to OutReal (float or double).
template <typename OutReal>
struct LaplaceDualMatrixFunctor {
    using target_type = tenuon::core::Vec3<double>;
    using source_type = Polygon3DElement<double>;

    PlaneLimit plane_limit = PlaneLimit::MinusNormal;
    double far_field_ratio = 5.0;
    FarFieldMode far_mode = FarFieldMode::Quadrupole;

    TENUON_HD TENUON_FORCEINLINE void entries(
        const target_type& t,
        const source_type& s,
        OutReal& out_double,
        OutReal& out_single) const noexcept {
        double phi_d = 0.0;
        double phi_s = 0.0;
        eval_laplace_polygon_potentials<double>(t, s, plane_limit, far_field_ratio, far_mode, phi_d, phi_s);
        out_double = static_cast<OutReal>(phi_d);
        out_single = static_cast<OutReal>(phi_s);
    }
};

/// Matrix-free reduction functor for total potential and gradient over FP64 polygons.
struct LaplaceEvalReduceFunctor {
    using target_type = tenuon::core::Vec3<double>;
    using source_type = WeightedPolygon3D<double>;
    using acc_type = PotentialAndGrad<double>;
    using output_type = PotentialAndGrad<double>;

    double reg_radius = 0.0;
    PlaneLimit plane_limit = PlaneLimit::MinusNormal;
    double far_field_ratio = 5.0;
    FarFieldMode far_mode = FarFieldMode::Quadrupole;
    bool compute_grad = true;

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE acc_type zero() const noexcept {
        return {0.0, tenuon::core::Vec3<double>::zero()};
    }

    TENUON_HD TENUON_FORCEINLINE void accumulate(
        acc_type& acc, const target_type& t, const source_type& s) const noexcept {
        if (compute_grad) {
            double phi_d = 0.0;
            double phi_s = 0.0;
            tenuon::core::Vec3<double> grad_d{};
            tenuon::core::Vec3<double> grad_s{};
            eval_laplace_polygon_all<double>(
                t, s.poly, reg_radius, plane_limit, far_field_ratio, far_mode,
                phi_d, phi_s, grad_d, grad_s);
            acc.phi += s.single_density * phi_s + s.double_density * phi_d;
            acc.grad.x += s.single_density * grad_s.x + s.double_density * grad_d.x;
            acc.grad.y += s.single_density * grad_s.y + s.double_density * grad_d.y;
            acc.grad.z += s.single_density * grad_s.z + s.double_density * grad_d.z;
        } else {
            double phi_d = 0.0;
            double phi_s = 0.0;
            eval_laplace_polygon_potentials<double>(
                t, s.poly, plane_limit, far_field_ratio, far_mode, phi_d, phi_s);
            acc.phi += s.single_density * phi_s + s.double_density * phi_d;
        }
    }

    /// Combine two partial accumulators (source-split reduction).
    TENUON_HD TENUON_FORCEINLINE void combine(acc_type& dst, const acc_type& src) const noexcept {
        dst.phi += src.phi;
        dst.grad.x += src.grad.x;
        dst.grad.y += src.grad.y;
        dst.grad.z += src.grad.z;
    }

    [[nodiscard]] TENUON_HD TENUON_FORCEINLINE output_type finalize(
        const target_type& /*t*/, const acc_type& acc) const noexcept {
        return acc;
    }
};

/// Launch fused (double-layer, single-layer) matrix assembly in FP64 with OutReal (float or double) storage.
template <typename OutReal, int BLOCK_SIZE = 128>
void laplace_polygon_matrices(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    tenuon::core::MatrixView<OutReal> out_single,
    tenuon::core::Backend backend,
    const tenuon::core::Stream& stream,
    int num_threads = 0) {
    validate_far_field_ratio(far_field_ratio);
#if TENUON_ROCM_ENABLED && TENUON_GPU_DEVICE_COMPILATION
    if (backend == tenuon::core::Backend::Rocm) {
        tenuon::core::require_gpu_stream(stream, "laplace_polygon_matrices");
        if (targets.size > 0 && polys.size > 0) {
            detail::launch_panel_matrices(
                targets, polys, {far_field_ratio, 0.0, plane_limit, far_mode}, out_double, out_single, stream);
        }
        return;
    }
#endif
    LaplaceDualMatrixFunctor<OutReal> fn{plane_limit, far_field_ratio, far_mode};
    tenuon::interact::tiled_assemble_dual<BLOCK_SIZE, kPolygonTileSize, /*GuidedOmp=*/true>(
        targets, polys, out_double, out_single, fn, backend, stream, num_threads);
}

/// Launch matrix-free FP64 evaluation of total Laplace potential and/or gradient.
template <int BLOCK_SIZE = 128>
void laplace_polygon_eval(
    tenuon::core::ConstVec3AoS<double> targets,
    WeightedPolygon3DView<double> polys,
    double reg_radius,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    PotentialAndGradOutputView<double> out,
    tenuon::core::Backend backend,
    const tenuon::core::Stream& stream,
    int num_threads = 0) {
    validate_far_field_ratio(far_field_ratio);
#if TENUON_ROCM_ENABLED && TENUON_GPU_DEVICE_COMPILATION
    if (backend == tenuon::core::Backend::Rocm && polys.size > 0) {
        tenuon::core::require_gpu_stream(stream, "laplace_polygon_eval");
        if (targets.size > 0) {
            detail::launch_panel_eval(
                targets, polys, {far_field_ratio, reg_radius, plane_limit, far_mode}, out, stream);
        }
        return;
    }
#endif
    const bool want_grad = (out.grad != nullptr);
    LaplaceEvalReduceFunctor fn{reg_radius, plane_limit, far_field_ratio, far_mode, want_grad};
    tenuon::interact::tiled_reduce<BLOCK_SIZE, 1, kPolygonTileSize, /*GuidedOmp=*/true>(
        targets, polys, out, fn, backend, stream, num_threads);
}

/// Matrix-free single-layer multi-column product R = B @ sigma (shape N_t x K) on CPU.
inline void laplace_polygon_single_matvec_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const double* TENUON_RESTRICT sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* TENUON_RESTRICT out,
    int num_threads = 0) {
    validate_far_field_ratio(far_field_ratio);
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index np = polys.size;
    if (nt <= 0 || np <= 0 || n_cols <= 0) {
        return;
    }

    constexpr tenuon::core::Index kRegCols = 6;
    auto run_row = [&](tenuon::core::Index i) {
        const auto xp = targets.load(i);
        double* row_out = out + static_cast<std::size_t>(i) * static_cast<std::size_t>(n_cols);
        if (n_cols <= kRegCols) {
            double acc[kRegCols] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (tenuon::core::Index j = 0; j < np; ++j) {
                const double phi_s = eval_laplace_polygon_single_potential<double>(
                    xp, polys.at_ref(j), plane_limit, far_field_ratio, far_mode);
                const double* sig_j = sigma + static_cast<std::size_t>(j) * static_cast<std::size_t>(n_cols);
                for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                    acc[c] += phi_s * sig_j[c];
                }
            }
            for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                row_out[c] = acc[c];
            }
        } else {
            for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                row_out[c] = 0.0;
            }
            for (tenuon::core::Index j = 0; j < np; ++j) {
                const double phi_s = eval_laplace_polygon_single_potential<double>(
                    xp, polys.at_ref(j), plane_limit, far_field_ratio, far_mode);
                const double* sig_j = sigma + static_cast<std::size_t>(j) * static_cast<std::size_t>(n_cols);
                for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                    row_out[c] += phi_s * sig_j[c];
                }
            }
        }
    };

    if (num_threads == 1) {
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            run_row(i);
        }
    } else if (num_threads > 1) {
        #pragma omp parallel for num_threads(num_threads) schedule(guided)
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            run_row(i);
        }
    } else {
        #pragma omp parallel for schedule(guided)
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            run_row(i);
        }
    }
}

/// Matrix-free double-layer multi-column product R = C @ double_density (shape N_t x K) on CPU.
/// Sums polygons in ascending index order per target row for bitwise thread-count invariance.
inline void laplace_polygon_double_matvec_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const double* TENUON_RESTRICT double_density,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* TENUON_RESTRICT out,
    int num_threads = 0) {
    validate_far_field_ratio(far_field_ratio);
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index np = polys.size;
    if (nt <= 0 || np <= 0 || n_cols <= 0) {
        return;
    }

    constexpr tenuon::core::Index kRegCols = 6;
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(np);
    const bool run_par = detail::should_run_parallel(num_threads, total_pairs, 1024);

    auto run_row = [&](tenuon::core::Index i) {
        const auto xp = targets.load(i);
        double* row_out = out + static_cast<std::size_t>(i) * static_cast<std::size_t>(n_cols);
        if (n_cols <= kRegCols) {
            double acc[kRegCols] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (tenuon::core::Index j = 0; j < np; ++j) {
                const double phi_d = eval_laplace_polygon_double_potential<double>(
                    xp, polys.at_ref(j), plane_limit, far_field_ratio, far_mode);
                const double* mu_j =
                    double_density + static_cast<std::size_t>(j) * static_cast<std::size_t>(n_cols);
                for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                    acc[c] += phi_d * mu_j[c];
                }
            }
            for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                row_out[c] = acc[c];
            }
        } else {
            for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                row_out[c] = 0.0;
            }
            for (tenuon::core::Index j = 0; j < np; ++j) {
                const double phi_d = eval_laplace_polygon_double_potential<double>(
                    xp, polys.at_ref(j), plane_limit, far_field_ratio, far_mode);
                const double* mu_j =
                    double_density + static_cast<std::size_t>(j) * static_cast<std::size_t>(n_cols);
                for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                    row_out[c] += phi_d * mu_j[c];
                }
            }
        }
    };

    detail::run_parallel_tiles(nt, run_par, num_threads, run_row, tenuon::core::CpuSchedule::Dynamic);
}

namespace detail {

template <bool HAS_B>
void laplace_polygon_pair_matvec_cpu_impl(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys_a,
    Polygon3DView<double> polys_b,
    double pair_scale,
    const double* TENUON_RESTRICT double_density,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* TENUON_RESTRICT out,
    int num_threads) {
    (void)polys_b;
    (void)pair_scale;
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index np = polys_a.size;
    constexpr tenuon::core::Index kRegCols = 6;
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(np) * (HAS_B ? 2 : 1);
    const bool run_par = should_run_parallel(num_threads, total_pairs, 1024);

    auto run_row = [&](tenuon::core::Index i) {
        const auto xp = targets.load(i);
        double* row_out = out + static_cast<std::size_t>(i) * static_cast<std::size_t>(n_cols);
        if (n_cols <= kRegCols) {
            double acc[kRegCols] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (tenuon::core::Index j = 0; j < np; ++j) {
                double phi_d = eval_laplace_polygon_double_potential<double>(
                    xp, polys_a.at_ref(j), plane_limit, far_field_ratio, far_mode);
                if constexpr (HAS_B) {
                    phi_d += pair_scale * eval_laplace_polygon_double_potential<double>(
                        xp, polys_b.at_ref(j), plane_limit, far_field_ratio, far_mode);
                }
                const double* mu_j =
                    double_density + static_cast<std::size_t>(j) * static_cast<std::size_t>(n_cols);
                for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                    acc[c] += phi_d * mu_j[c];
                }
            }
            for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                row_out[c] = acc[c];
            }
        } else {
            for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                row_out[c] = 0.0;
            }
            for (tenuon::core::Index j = 0; j < np; ++j) {
                double phi_d = eval_laplace_polygon_double_potential<double>(
                    xp, polys_a.at_ref(j), plane_limit, far_field_ratio, far_mode);
                if constexpr (HAS_B) {
                    phi_d += pair_scale * eval_laplace_polygon_double_potential<double>(
                        xp, polys_b.at_ref(j), plane_limit, far_field_ratio, far_mode);
                }
                const double* mu_j =
                    double_density + static_cast<std::size_t>(j) * static_cast<std::size_t>(n_cols);
                for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                    row_out[c] += phi_d * mu_j[c];
                }
            }
        }
    };

    run_parallel_tiles(nt, run_par, num_threads, run_row, tenuon::core::CpuSchedule::Dynamic);
}

inline void validate_pair_system_args(
    tenuon::core::Index nt,
    Polygon3DView<double> polys_a,
    Polygon3DView<double> polys_b,
    const double* sigma,
    tenuon::core::Index n_cols,
    double far_field_ratio,
    bool want_double,
    tenuon::core::Index out_d_rows,
    tenuon::core::Index out_d_cols,
    const double* out_rhs,
    bool& has_b,
    bool& want_rhs);

}  // namespace detail

/// Matrix-free paired double-layer product R = (C_a + pair_scale * C_b) @ double_density on CPU.
/// When polys_b is empty, only set A is evaluated.
/// Sums polygons in ascending index order per target row for bitwise thread-count invariance.
inline void laplace_polygon_pair_matvec_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys_a,
    Polygon3DView<double> polys_b,
    double pair_scale,
    const double* TENUON_RESTRICT double_density,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* TENUON_RESTRICT out,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    bool has_b = false;
    bool want_rhs = false;
    detail::validate_pair_system_args(
        targets.size, polys_a, polys_b, double_density, n_cols, far_field_ratio,
        /*want_double=*/false, 0, 0, out, has_b, want_rhs);
    if (targets.size <= 0 || polys_a.size <= 0 || !want_rhs) {
        return;
    }
    if (has_b) {
        detail::laplace_polygon_pair_matvec_cpu_impl<true>(
            targets, polys_a, polys_b, pair_scale, double_density, n_cols,
            plane_limit, far_field_ratio, far_mode, out, num_threads);
    } else {
        detail::laplace_polygon_pair_matvec_cpu_impl<false>(
            targets, polys_a, polys_b, pair_scale, double_density, n_cols,
            plane_limit, far_field_ratio, far_mode, out, num_threads);
    }
}

namespace detail {

template <bool WANT_DOUBLE, bool WANT_RHS>
TENUON_HD TENUON_FORCEINLINE void eval_polygon_pair_entry(
    const tenuon::core::Vec3<double>& xp,
    const Polygon3DElement<double>& poly_a,
    const Polygon3DElement<double>* poly_b,
    double pair_scale,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double& phi_d,
    double& phi_s) noexcept {
    if constexpr (WANT_DOUBLE && WANT_RHS) {
        eval_laplace_polygon_potentials<double>(
            xp, poly_a, plane_limit, far_field_ratio, far_mode, phi_d, phi_s);
        if (poly_b != nullptr) {
            double pd_b = 0.0;
            double ps_b = 0.0;
            eval_laplace_polygon_potentials<double>(
                xp, *poly_b, plane_limit, far_field_ratio, far_mode, pd_b, ps_b);
            phi_d += pair_scale * pd_b;
            phi_s += pair_scale * ps_b;
        }
    } else if constexpr (WANT_DOUBLE) {
        phi_d = eval_laplace_polygon_double_potential<double>(
            xp, poly_a, plane_limit, far_field_ratio, far_mode);
        if (poly_b != nullptr) {
            phi_d += pair_scale * eval_laplace_polygon_double_potential<double>(
                xp, *poly_b, plane_limit, far_field_ratio, far_mode);
        }
        phi_s = 0.0;
    } else if constexpr (WANT_RHS) {
        phi_s = eval_laplace_polygon_single_potential<double>(
            xp, poly_a, plane_limit, far_field_ratio, far_mode);
        if (poly_b != nullptr) {
            phi_s += pair_scale * eval_laplace_polygon_single_potential<double>(
                xp, *poly_b, plane_limit, far_field_ratio, far_mode);
        }
        phi_d = 0.0;
    }
}

inline void validate_pair_system_args(
    tenuon::core::Index nt,
    Polygon3DView<double> polys_a,
    Polygon3DView<double> polys_b,
    const double* sigma,
    tenuon::core::Index n_cols,
    double far_field_ratio,
    bool want_double,
    tenuon::core::Index out_d_rows,
    tenuon::core::Index out_d_cols,
    const double* out_rhs,
    bool& has_b,
    bool& want_rhs) {
    validate_far_field_ratio(far_field_ratio);
    if (polys_b.elems == nullptr && polys_b.size != 0) {
        throw std::invalid_argument("polys_b has null data with non-zero size");
    }
    has_b = (polys_b.elems != nullptr && polys_b.size > 0);
    if (has_b && polys_b.size != polys_a.size) {
        throw std::invalid_argument("polys_b size must match polys_a size");
    }
    if (polys_b.elems != nullptr && polys_b.size == 0 && polys_a.size != 0) {
        throw std::invalid_argument("polys_b size must match polys_a size");
    }
    if (out_rhs != nullptr && (sigma == nullptr || n_cols <= 0)) {
        throw std::invalid_argument("out_rhs requires non-null sigma with n_cols > 0");
    }
    want_rhs = (out_rhs != nullptr && sigma != nullptr && n_cols > 0);
    if (want_double && (out_d_rows != nt || out_d_cols != polys_a.size)) {
        throw std::invalid_argument("out_double shape must be (N_t, N_p)");
    }
}

template <typename OutReal, bool HAS_B, bool WANT_DOUBLE, bool WANT_RHS>
void laplace_polygon_pair_system_cpu_impl(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys_a,
    Polygon3DView<double> polys_b,
    double pair_scale,
    const double* TENUON_RESTRICT sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    double* TENUON_RESTRICT out_rhs,
    int num_threads) {
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index np = polys_a.size;
    (void)polys_b;
    (void)pair_scale;
    (void)sigma;
    (void)out_double;
    (void)out_rhs;
    constexpr tenuon::core::Index kMaxTargetTile = 32;
    constexpr tenuon::core::Index kRegCols = 6;
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(np) * (HAS_B ? 2 : 1);
    const bool run_par = should_run_parallel(num_threads, total_pairs, 1024);
    const int eff_threads = effective_tile_threads(num_threads);
    const tenuon::core::Index target_tile =
        choose_simd_target_tile(nt, eff_threads, 3, 4, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;
    const std::size_t col_stride =
        (out_double.layout == tenuon::core::Layout::ColMajor)
            ? 1U
            : static_cast<std::size_t>(out_double.ld);
    [[maybe_unused]] const bool use_reg_acc = WANT_RHS && (n_cols <= kRegCols);

    auto run_tile = [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * target_tile;
        const tenuon::core::Index tile_len =
            (i_base + target_tile <= nt) ? target_tile : (nt - i_base);

        tenuon::core::Vec3<double> xp_tile[kMaxTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            xp_tile[k] = targets.load(i_base + k);
        }

        [[maybe_unused]] double acc[kMaxTargetTile][kRegCols];
        if constexpr (WANT_RHS) {
            if (use_reg_acc) {
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                        acc[k][c] = 0.0;
                    }
                }
            } else {
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    double* row_out = out_rhs +
                        static_cast<std::size_t>(i_base + k) * static_cast<std::size_t>(n_cols);
                    for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                        row_out[c] = 0.0;
                    }
                }
            }
        }

        for (tenuon::core::Index j = 0; j < np; ++j) {
            const Polygon3DElement<double>& poly_a = polys_a.elems[j];
            const Polygon3DElement<double>* poly_b_ptr = HAS_B ? &polys_b.elems[j] : nullptr;
            [[maybe_unused]] OutReal* out_d_base = WANT_DOUBLE
                ? (out_double.ptr + out_double.offset(i_base, j))
                : nullptr;
            [[maybe_unused]] const double* sig_j = WANT_RHS
                ? (sigma + static_cast<std::size_t>(j) * static_cast<std::size_t>(n_cols))
                : nullptr;

            [[maybe_unused]] double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0;
            if constexpr (WANT_RHS) {
                if (use_reg_acc) {
                    if (n_cols > 0) s0 = sig_j[0];
                    if (n_cols > 1) s1 = sig_j[1];
                    if (n_cols > 2) s2 = sig_j[2];
                    if (n_cols > 3) s3 = sig_j[3];
                    if (n_cols > 4) s4 = sig_j[4];
                    if (n_cols > 5) s5 = sig_j[5];
                }
            }

            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                double phi_d = 0.0;
                double phi_s = 0.0;
                eval_polygon_pair_entry<WANT_DOUBLE, WANT_RHS>(
                    xp_tile[k], poly_a, poly_b_ptr, pair_scale,
                    plane_limit, far_field_ratio, far_mode, phi_d, phi_s);

                if constexpr (WANT_DOUBLE) {
                    out_d_base[static_cast<std::size_t>(k) * col_stride] =
                        static_cast<OutReal>(phi_d);
                }
                if constexpr (WANT_RHS) {
                    if (use_reg_acc) {
                        if (n_cols > 0) acc[k][0] += phi_s * s0;
                        if (n_cols > 1) acc[k][1] += phi_s * s1;
                        if (n_cols > 2) acc[k][2] += phi_s * s2;
                        if (n_cols > 3) acc[k][3] += phi_s * s3;
                        if (n_cols > 4) acc[k][4] += phi_s * s4;
                        if (n_cols > 5) acc[k][5] += phi_s * s5;
                    } else {
                        double* row_out = out_rhs +
                            static_cast<std::size_t>(i_base + k) * static_cast<std::size_t>(n_cols);
                        for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                            row_out[c] += phi_s * sig_j[c];
                        }
                    }
                }
            }
        }

        if constexpr (WANT_RHS) {
            if (use_reg_acc) {
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    double* row_out = out_rhs +
                        static_cast<std::size_t>(i_base + k) * static_cast<std::size_t>(n_cols);
                    for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                        row_out[c] = acc[k][c];
                    }
                }
            }
        }
    };

    if (!run_par || n_tiles <= 1) {
        for (tenuon::core::Index t = 0; t < n_tiles; ++t) {
            run_tile(t);
        }
    } else if (num_threads > 1) {
        #pragma omp parallel for num_threads(num_threads) schedule(guided)
        for (tenuon::core::Index t = 0; t < n_tiles; ++t) {
            run_tile(t);
        }
    } else {
        #pragma omp parallel for schedule(guided)
        for (tenuon::core::Index t = 0; t < n_tiles; ++t) {
            run_tile(t);
        }
    }
}

}  // namespace detail

/// Fused cache-tiled CPU evaluation of paired double-layer matrix and single-layer RHS:
///   out_double = Phi_D(A) + pair_scale * Phi_D(B)
///   out_rhs    = (Phi_S(A) + pair_scale * Phi_S(B)) @ sigma
/// Either output may be omitted (null pointer). When polys_b is empty, only set A is evaluated.
template <typename OutReal>
void laplace_polygon_pair_system_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys_a,
    Polygon3DView<double> polys_b,
    double pair_scale,
    const double* TENUON_RESTRICT sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    double* TENUON_RESTRICT out_rhs,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    const bool want_double = (out_double.ptr != nullptr);
    bool has_b = false;
    bool want_rhs = false;
    detail::validate_pair_system_args(
        targets.size, polys_a, polys_b, sigma, n_cols, far_field_ratio,
        want_double, out_double.rows, out_double.cols, out_rhs, has_b, want_rhs);

    if (targets.size <= 0 || polys_a.size <= 0 || (!want_double && !want_rhs)) {
        return;
    }

    auto dispatch = [&](auto tag_b) {
        constexpr bool kHasB = decltype(tag_b)::value;
        if (want_double && want_rhs) {
            detail::laplace_polygon_pair_system_cpu_impl<OutReal, kHasB, true, true>(
                targets, polys_a, polys_b, pair_scale, sigma, n_cols,
                plane_limit, far_field_ratio, far_mode, out_double, out_rhs, num_threads);
        } else if (want_double) {
            detail::laplace_polygon_pair_system_cpu_impl<OutReal, kHasB, true, false>(
                targets, polys_a, polys_b, pair_scale, sigma, n_cols,
                plane_limit, far_field_ratio, far_mode, out_double, out_rhs, num_threads);
        } else {
            detail::laplace_polygon_pair_system_cpu_impl<OutReal, kHasB, false, true>(
                targets, polys_a, polys_b, pair_scale, sigma, n_cols,
                plane_limit, far_field_ratio, far_mode, out_double, out_rhs, num_threads);
        }
    };

    if (has_b) {
        dispatch(std::true_type{});
    } else {
        dispatch(std::false_type{});
    }
}

namespace detail {

inline void validate_double_sets_args(
    tenuon::core::Index nt,
    const Polygon3DView<double>* sets,
    tenuon::core::Index n_sets,
    double far_field_ratio,
    tenuon::core::Index out_rows,
    tenuon::core::Index out_cols,
    bool out_is_null) {
    validate_far_field_ratio(far_field_ratio);
    if (n_sets <= 0) {
        throw std::invalid_argument("double_sets requires at least one polygon set.");
    }
    if (sets == nullptr) {
        throw std::invalid_argument("double_sets polygon view array must not be null.");
    }
    const tenuon::core::Index np = sets[0].size;
    if (np < 0) {
        throw std::invalid_argument("Polygon count must be non-negative.");
    }
    for (tenuon::core::Index s = 0; s < n_sets; ++s) {
        if (sets[s].size != np) {
            throw std::invalid_argument("All polygon sets must have the same count.");
        }
        if (np > 0 && sets[s].elems == nullptr) {
            throw std::invalid_argument("Polygon set element pointer must not be null.");
        }
    }
    if (out_rows != nt || out_cols != np) {
        throw std::invalid_argument("out_double shape must match (N_t, M).");
    }
    if (nt > 0 && np > 0 && out_is_null) {
        throw std::invalid_argument("out_double pointer must not be null.");
    }
}

}  // namespace detail

/// Evaluate left-to-right weighted sum of double-layer matrices on CPU (scalar reference).
template <typename OutReal>
void laplace_polygon_double_sets_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    const Polygon3DView<double>* sets,
    const double* weights,
    tenuon::core::Index n_sets,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    int num_threads = 0) {
    tenuon::core::validate_num_threads(num_threads);
    detail::validate_double_sets_args(
        targets.size, sets, n_sets, far_field_ratio,
        out_double.rows, out_double.cols, out_double.ptr == nullptr);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index np = sets[0].size;
    if (nt <= 0 || np <= 0) {
        return;
    }

    const bool run_par = (num_threads != 1) &&
                         (static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(np) >= 1024);
    auto run_row = [&](tenuon::core::Index i) {
        const auto xp = targets.load(i);
        for (tenuon::core::Index j = 0; j < np; ++j) {
            double acc = 0.0;
            for (tenuon::core::Index s = 0; s < n_sets; ++s) {
                const double w = (weights != nullptr) ? weights[s] : 1.0;
                acc += w * eval_laplace_polygon_double_potential<double>(
                               xp, sets[s].elems[j], plane_limit, far_field_ratio, far_mode);
            }
            out_double.at(i, j) = static_cast<OutReal>(acc);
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

/// Evaluate single-layer velocity tensor +grad(Phi_S) of shape (N_t, M, 3) on CPU (scalar).
template <typename OutReal>
void laplace_polygon_velocity_single_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* TENUON_RESTRICT out,
    int num_threads = 0) {
    validate_far_field_ratio(far_field_ratio);
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index np = polys.size;
    if (nt <= 0 || np <= 0) {
        return;
    }
    if (out == nullptr) {
        throw std::invalid_argument("velocity_single output pointer must not be null.");
    }
    const bool run_par = (num_threads != 1) &&
                         (static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(np) >= 1024);
    const std::size_t row_stride = static_cast<std::size_t>(np) * 3U;
    auto run_row = [&](tenuon::core::Index i) {
        const auto xp = targets.load(i);
        OutReal* row = out + static_cast<std::size_t>(i) * row_stride;
        for (tenuon::core::Index j = 0; j < np; ++j) {
            const auto v = eval_laplace_polygon_single_grad<double>(
                xp, polys.elems[j], plane_limit, far_field_ratio, far_mode);
            const std::size_t off = static_cast<std::size_t>(j) * 3U;
            row[off + 0U] = static_cast<OutReal>(v.x);
            row[off + 1U] = static_cast<OutReal>(v.y);
            row[off + 2U] = static_cast<OutReal>(v.z);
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

/// Evaluate double-layer velocity tensor +grad(Phi_D) of shape (N_t, M, 3) on CPU (scalar).
template <typename OutReal>
void laplace_polygon_velocity_double_cpu(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    double reg_radius,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* TENUON_RESTRICT out,
    int num_threads = 0) {
    validate_far_field_ratio(far_field_ratio);
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index np = polys.size;
    if (nt <= 0 || np <= 0) {
        return;
    }
    if (out == nullptr) {
        throw std::invalid_argument("velocity_double output pointer must not be null.");
    }
    const bool run_par = (num_threads != 1) &&
                         (static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(np) >= 1024);
    const std::size_t row_stride = static_cast<std::size_t>(np) * 3U;
    auto run_row = [&](tenuon::core::Index i) {
        const auto xp = targets.load(i);
        OutReal* row = out + static_cast<std::size_t>(i) * row_stride;
        for (tenuon::core::Index j = 0; j < np; ++j) {
            const auto v = eval_laplace_polygon_double_grad<double>(
                xp, polys.elems[j], reg_radius, far_field_ratio, far_mode);
            const std::size_t off = static_cast<std::size_t>(j) * 3U;
            row[off + 0U] = static_cast<OutReal>(v.x);
            row[off + 1U] = static_cast<OutReal>(v.y);
            row[off + 2U] = static_cast<OutReal>(v.z);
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

/// Tiled single-layer multi-column matvec kernel (K <= 6 fast path in registers, zero global RMW).
template <int BLOCK_SIZE, int TILE_SIZE, int MAX_REG_COLS>
__global__ void laplace_polygon_single_matvec_tiled_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const double* TENUON_RESTRICT sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* TENUON_RESTRICT out) {
    __shared__ Polygon3DElement<double> sh_poly[TILE_SIZE];

    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index np = polys.size;
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * BLOCK_SIZE + threadIdx.x);
    const bool valid_i = (i < nt);
    tenuon::core::Vec3<double> xp = tenuon::core::Vec3<double>::zero();
    if (valid_i) {
        xp = targets.load(i);
    }

    // Process columns in register-resident chunks of MAX_REG_COLS (zero per-polygon global RMW).
    for (tenuon::core::Index col_base = 0; col_base < n_cols; col_base += MAX_REG_COLS) {
        const tenuon::core::Index col_chunk =
            (col_base + MAX_REG_COLS <= n_cols) ? MAX_REG_COLS : (n_cols - col_base);
        double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0, acc4 = 0.0, acc5 = 0.0;

        for (tenuon::core::Index tile = 0; tile < np; tile += TILE_SIZE) {
            for (int load_idx = static_cast<int>(threadIdx.x); load_idx < TILE_SIZE; load_idx += BLOCK_SIZE) {
                const tenuon::core::Index pj = tile + static_cast<tenuon::core::Index>(load_idx);
                if (pj < np) {
                    sh_poly[load_idx] = polys.elems[pj];
                }
            }
            __syncthreads();

            const tenuon::core::Index tile_len =
                (tile + TILE_SIZE <= np) ? TILE_SIZE : (np - tile);
            if (valid_i) {
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    const Polygon3DElement<double>& poly = sh_poly[k];
                    const double phi_s = eval_laplace_polygon_single_potential<double>(
                        xp, poly, plane_limit, far_field_ratio, far_mode);
                    const double* sig_j = sigma +
                        static_cast<std::size_t>(tile + k) * static_cast<std::size_t>(n_cols) +
                        static_cast<std::size_t>(col_base);
                    if (col_chunk > 0) acc0 += phi_s * sig_j[0];
                    if (col_chunk > 1) acc1 += phi_s * sig_j[1];
                    if (col_chunk > 2) acc2 += phi_s * sig_j[2];
                    if (col_chunk > 3) acc3 += phi_s * sig_j[3];
                    if (col_chunk > 4) acc4 += phi_s * sig_j[4];
                    if (col_chunk > 5) acc5 += phi_s * sig_j[5];
                }
            }
            __syncthreads();
        }

        if (valid_i) {
            double* row_out = out +
                static_cast<std::size_t>(i) * static_cast<std::size_t>(n_cols) +
                static_cast<std::size_t>(col_base);
            if (col_chunk > 0) row_out[0] = acc0;
            if (col_chunk > 1) row_out[1] = acc1;
            if (col_chunk > 2) row_out[2] = acc2;
            if (col_chunk > 3) row_out[3] = acc3;
            if (col_chunk > 4) row_out[4] = acc4;
            if (col_chunk > 5) row_out[5] = acc5;
        }
    }
}

}  // namespace detail

namespace detail {

/// Source-split kernel for the single-layer products and the paired system.
/// One warp serves one target. The lanes share the polygon range in strided
/// order, write the requested matrix entries directly (neighbouring lanes
/// write neighbouring columns) and accumulate up to kSplitRegCols right-hand
/// side columns per pass. The lane sums are combined in lane order, so the
/// result is deterministic and repeatable.
template <typename OutReal, int BLOCK_SIZE, bool HAS_B, bool WANT_DOUBLE, bool WANT_RHS>
__global__ void __launch_bounds__(BLOCK_SIZE) laplace_polygon_pair_split_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys_a,
    Polygon3DView<double> polys_b,
    double pair_scale,
    const double* TENUON_RESTRICT sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    double* TENUON_RESTRICT out_rhs) {
    constexpr int kWarps = BLOCK_SIZE / 32;
    constexpr int kCols = 6;
    __shared__ double sh_acc[WANT_RHS ? kWarps : 1][32][kCols];
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const tenuon::core::Index i = static_cast<tenuon::core::Index>(blockIdx.x) * kWarps + warp;
    const bool valid = (i < targets.size);
    const tenuon::core::Index np = polys_a.size;
    const tenuon::core::Vec3<double> xp =
        valid ? targets.load(i) : tenuon::core::Vec3<double>::zero();
    (void)polys_b;
    (void)pair_scale;
    (void)sigma;
    (void)out_rhs;
    (void)out_double;

    const tenuon::core::Index col_limit = WANT_RHS ? n_cols : 1;
    for (tenuon::core::Index col_base = 0; col_base < col_limit; col_base += kCols) {
        [[maybe_unused]] const tenuon::core::Index chunk =
            WANT_RHS ? ((col_base + kCols <= n_cols) ? kCols : (n_cols - col_base)) : 0;
        const bool write_double = WANT_DOUBLE && (col_base == 0);
        double acc[kCols] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        if (valid) {
            for (tenuon::core::Index j = lane; j < np; j += 32) {
                const Polygon3DElement<double>* pb = nullptr;
                if constexpr (HAS_B) {
                    pb = &polys_b.at_ref(j);
                }
                double phi_d = 0.0;
                double phi_s = 0.0;
                if (write_double) {
                    eval_polygon_pair_entry<WANT_DOUBLE, WANT_RHS>(
                        xp, polys_a.at_ref(j), pb, pair_scale,
                        plane_limit, far_field_ratio, far_mode, phi_d, phi_s);
                    if constexpr (WANT_DOUBLE) {
                        out_double.at(i, j) = static_cast<OutReal>(phi_d);
                    }
                } else if constexpr (WANT_RHS) {
                    eval_polygon_pair_entry<false, true>(
                        xp, polys_a.at_ref(j), pb, pair_scale,
                        plane_limit, far_field_ratio, far_mode, phi_d, phi_s);
                }
                if constexpr (WANT_RHS) {
                    const double* sig_j = sigma +
                        static_cast<std::size_t>(j) * static_cast<std::size_t>(n_cols) +
                        static_cast<std::size_t>(col_base);
                    TENUON_UNROLL
                    for (int c = 0; c < kCols; ++c) {
                        if (c < chunk) {
                            acc[c] += phi_s * sig_j[c];
                        }
                    }
                }
            }
        }
        if constexpr (WANT_RHS) {
            TENUON_UNROLL
            for (int c = 0; c < kCols; ++c) {
                sh_acc[warp][lane][c] = acc[c];
            }
            TENUON_SYNCWARP();
            if (valid && lane < chunk) {
                double sum = sh_acc[warp][0][lane];
                for (int q = 1; q < 32; ++q) {
                    sum += sh_acc[warp][q][lane];
                }
                out_rhs[static_cast<std::size_t>(i) * static_cast<std::size_t>(n_cols) +
                        static_cast<std::size_t>(col_base) + static_cast<std::size_t>(lane)] = sum;
            }
            TENUON_SYNCWARP();
        }
    }
}

}  // namespace detail

inline void laplace_polygon_single_matvec_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const double* TENUON_RESTRICT sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* TENUON_RESTRICT out,
    const tenuon::core::Stream& stream) {
    validate_far_field_ratio(far_field_ratio);
    tenuon::core::require_gpu_stream(stream, "laplace_polygon_single_matvec_cuda");
    if (targets.size <= 0 || polys.size <= 0 || n_cols <= 0) {
        return;
    }
#if TENUON_ROCM_ENABLED
    detail::launch_panel_sum<detail::kPanelSingle, false, double>(
        targets, {{polys.elems}, {1.0}, 1}, polys.size,
        {far_field_ratio, 0.0, plane_limit, far_mode}, sigma, n_cols, {}, out, stream);
#else
    constexpr int kBlock = 128;
    constexpr int kWarps = kBlock / 32;
    const int grid = static_cast<int>((targets.size + kWarps - 1) / kWarps);
    detail::laplace_polygon_pair_split_kernel<double, kBlock, false, false, true>
        <<<grid, kBlock, 0, stream.native_handle()>>>(
            targets, polys, Polygon3DView<double>{}, 0.0, sigma, n_cols, plane_limit,
            far_field_ratio, far_mode, tenuon::core::MatrixView<double>{}, out);
    TENUON_GPU_CHECK(cudaGetLastError());
#endif
}

namespace detail {

/// Source-split kernel for matrix-free double-layer and paired double-layer matvecs.
/// One warp serves one target. Lanes traverse polygons in strided order and reduce
/// up to kCols output columns per pass in fixed lane order for repeatability.
template <int BLOCK_SIZE, bool HAS_B>
__global__ void __launch_bounds__(BLOCK_SIZE) laplace_polygon_double_pair_split_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys_a,
    Polygon3DView<double> polys_b,
    double pair_scale,
    const double* TENUON_RESTRICT double_density,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* TENUON_RESTRICT out) {
    constexpr int kWarps = BLOCK_SIZE / 32;
    constexpr int kCols = 6;
    __shared__ double sh_acc[kWarps][32][kCols];
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const tenuon::core::Index i = static_cast<tenuon::core::Index>(blockIdx.x) * kWarps + warp;
    const bool valid = (i < targets.size);
    const tenuon::core::Index np = polys_a.size;
    const tenuon::core::Vec3<double> xp =
        valid ? targets.load(i) : tenuon::core::Vec3<double>::zero();
    (void)polys_b;
    (void)pair_scale;

    for (tenuon::core::Index col_base = 0; col_base < n_cols; col_base += kCols) {
        const tenuon::core::Index chunk =
            (col_base + kCols <= n_cols) ? kCols : (n_cols - col_base);
        double acc[kCols] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        if (valid) {
            for (tenuon::core::Index j = lane; j < np; j += 32) {
                double phi_d = 0.0;
                if constexpr (HAS_B) {
                    // Use a 2-step non-unrolled loop to keep register pressure low (0 bytes spill).
                    #pragma unroll 1
                    for (int side = 0; side < 2; ++side) {
                        const Polygon3DElement<double>& poly =
                            (side == 0) ? polys_a.at_ref(j) : polys_b.at_ref(j);
                        const double w = (side == 0) ? 1.0 : pair_scale;
                        phi_d += w * eval_laplace_polygon_double_potential<double>(
                            xp, poly, plane_limit, far_field_ratio, far_mode);
                    }
                } else {
                    phi_d = eval_laplace_polygon_double_potential<double>(
                        xp, polys_a.at_ref(j), plane_limit, far_field_ratio, far_mode);
                }
                const double* mu_j = double_density +
                    static_cast<std::size_t>(j) * static_cast<std::size_t>(n_cols) +
                    static_cast<std::size_t>(col_base);
                TENUON_UNROLL
                for (int c = 0; c < kCols; ++c) {
                    if (c < chunk) {
                        acc[c] += phi_d * mu_j[c];
                    }
                }
            }
        }
        TENUON_UNROLL
        for (int c = 0; c < kCols; ++c) {
            sh_acc[warp][lane][c] = acc[c];
        }
        TENUON_SYNCWARP();
        if (valid && lane < chunk) {
            double sum = sh_acc[warp][0][lane];
            for (int q = 1; q < 32; ++q) {
                sum += sh_acc[warp][q][lane];
            }
            out[static_cast<std::size_t>(i) * static_cast<std::size_t>(n_cols) +
                static_cast<std::size_t>(col_base) + static_cast<std::size_t>(lane)] = sum;
        }
        TENUON_SYNCWARP();
    }
}

}  // namespace detail

inline void laplace_polygon_double_matvec_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const double* TENUON_RESTRICT double_density,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* TENUON_RESTRICT out,
    const tenuon::core::Stream& stream) {
    validate_far_field_ratio(far_field_ratio);
    tenuon::core::require_gpu_stream(stream, "laplace_polygon_double_matvec_cuda");
    if (targets.size <= 0 || polys.size <= 0 || n_cols <= 0) {
        return;
    }
#if TENUON_ROCM_ENABLED
    detail::launch_panel_sum<detail::kPanelDouble, false, double>(
        targets, {{polys.elems}, {1.0}, 1}, polys.size,
        {far_field_ratio, 0.0, plane_limit, far_mode}, double_density, n_cols, {}, out, stream);
#else
    constexpr int kBlock = 128;
    constexpr int kWarps = kBlock / 32;
    const int grid = static_cast<int>((targets.size + kWarps - 1) / kWarps);
    detail::laplace_polygon_double_pair_split_kernel<kBlock, false>
        <<<grid, kBlock, 0, stream.native_handle()>>>(
            targets, polys, Polygon3DView<double>{}, 0.0, double_density, n_cols,
            plane_limit, far_field_ratio, far_mode, out);
    TENUON_GPU_CHECK(cudaGetLastError());
#endif
}

inline void laplace_polygon_pair_matvec_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys_a,
    Polygon3DView<double> polys_b,
    double pair_scale,
    const double* TENUON_RESTRICT double_density,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* TENUON_RESTRICT out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "laplace_polygon_pair_matvec_cuda");
    bool has_b = false;
    bool want_rhs = false;
    detail::validate_pair_system_args(
        targets.size, polys_a, polys_b, double_density, n_cols, far_field_ratio,
        /*want_double=*/false, 0, 0, out, has_b, want_rhs);
    if (targets.size <= 0 || polys_a.size <= 0 || !want_rhs) {
        return;
    }
#if TENUON_ROCM_ENABLED
    detail::launch_panel_sum<detail::kPanelDouble, false, double>(
        targets, {{polys_a.elems, polys_b.elems}, {1.0, pair_scale}, has_b ? 2 : 1}, polys_a.size,
        {far_field_ratio, 0.0, plane_limit, far_mode}, double_density, n_cols, {}, out, stream);
#else
    constexpr int kBlock = 128;
    constexpr int kWarps = kBlock / 32;
    const int grid = static_cast<int>((targets.size + kWarps - 1) / kWarps);
    if (has_b) {
        detail::laplace_polygon_double_pair_split_kernel<kBlock, true>
            <<<grid, kBlock, 0, stream.native_handle()>>>(
                targets, polys_a, polys_b, pair_scale, double_density, n_cols,
                plane_limit, far_field_ratio, far_mode, out);
    } else {
        detail::laplace_polygon_double_pair_split_kernel<kBlock, false>
            <<<grid, kBlock, 0, stream.native_handle()>>>(
                targets, polys_a, Polygon3DView<double>{}, 0.0, double_density, n_cols,
                plane_limit, far_field_ratio, far_mode, out);
    }
    TENUON_GPU_CHECK(cudaGetLastError());
#endif
}

namespace detail {

/// Shared-memory tiled pair-system kernel for single set A (no set B).
/// Uses kPolygonTileSize (32) elements (~14 KB smem) and register-resident 6-column chunks.
template <typename OutReal, int BLOCK_SIZE, int TILE_SIZE, int MAX_REG_COLS, bool WANT_DOUBLE, bool WANT_RHS>
__global__ void laplace_polygon_pair_system_single_tiled_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys_a,
    const double* TENUON_RESTRICT sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    double* TENUON_RESTRICT out_rhs) {
    __shared__ Polygon3DElement<double> sh_a[TILE_SIZE];

    (void)sigma;
    (void)out_double;
    (void)out_rhs;

    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index np = polys_a.size;
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * BLOCK_SIZE + threadIdx.x);
    const bool valid_i = (i < nt);
    tenuon::core::Vec3<double> xp = tenuon::core::Vec3<double>::zero();
    if (valid_i) {
        xp = targets.load(i);
    }

    const tenuon::core::Index col_limit = WANT_RHS ? n_cols : 1;
    for (tenuon::core::Index col_base = 0; col_base < col_limit; col_base += MAX_REG_COLS) {
        [[maybe_unused]] const tenuon::core::Index col_chunk =
            WANT_RHS ? ((col_base + MAX_REG_COLS <= n_cols) ? MAX_REG_COLS : (n_cols - col_base)) : 0;
        const bool write_double = WANT_DOUBLE && (col_base == 0);
        [[maybe_unused]] double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0, acc4 = 0.0, acc5 = 0.0;

        for (tenuon::core::Index tile = 0; tile < np; tile += TILE_SIZE) {
            for (int load_idx = static_cast<int>(threadIdx.x); load_idx < TILE_SIZE; load_idx += BLOCK_SIZE) {
                const tenuon::core::Index pj = tile + static_cast<tenuon::core::Index>(load_idx);
                if (pj < np) {
                    sh_a[load_idx] = polys_a.elems[pj];
                }
            }
            __syncthreads();

            const tenuon::core::Index tile_len =
                (tile + TILE_SIZE <= np) ? TILE_SIZE : (np - tile);
            if (valid_i) {
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    const Polygon3DElement<double>& poly_a = sh_a[k];
                    [[maybe_unused]] double phi_d = 0.0;
                    [[maybe_unused]] double phi_s = 0.0;
                    if constexpr (WANT_DOUBLE) {
                        if (write_double) {
                            eval_polygon_pair_entry<WANT_DOUBLE, WANT_RHS>(
                                xp, poly_a, nullptr, 0.0, plane_limit, far_field_ratio, far_mode, phi_d, phi_s);
                            out_double.at(i, tile + k) = static_cast<OutReal>(phi_d);
                        } else if constexpr (WANT_RHS) {
                            phi_s = eval_laplace_polygon_single_potential<double>(
                                xp, poly_a, plane_limit, far_field_ratio, far_mode);
                        }
                    } else if constexpr (WANT_RHS) {
                        (void)write_double;
                        phi_s = eval_laplace_polygon_single_potential<double>(
                            xp, poly_a, plane_limit, far_field_ratio, far_mode);
                    }
                    if constexpr (WANT_RHS) {
                        const double* sig_j = sigma +
                            static_cast<std::size_t>(tile + k) * static_cast<std::size_t>(n_cols) +
                            static_cast<std::size_t>(col_base);
                        if (col_chunk > 0) acc0 += phi_s * sig_j[0];
                        if (col_chunk > 1) acc1 += phi_s * sig_j[1];
                        if (col_chunk > 2) acc2 += phi_s * sig_j[2];
                        if (col_chunk > 3) acc3 += phi_s * sig_j[3];
                        if (col_chunk > 4) acc4 += phi_s * sig_j[4];
                        if (col_chunk > 5) acc5 += phi_s * sig_j[5];
                    }
                }
            }
            __syncthreads();
        }

        if constexpr (WANT_RHS) {
            if (valid_i) {
                double* row_out = out_rhs +
                    static_cast<std::size_t>(i) * static_cast<std::size_t>(n_cols) +
                    static_cast<std::size_t>(col_base);
                if (col_chunk > 0) row_out[0] = acc0;
                if (col_chunk > 1) row_out[1] = acc1;
                if (col_chunk > 2) row_out[2] = acc2;
                if (col_chunk > 3) row_out[3] = acc3;
                if (col_chunk > 4) row_out[4] = acc4;
                if (col_chunk > 5) row_out[5] = acc5;
            }
        }
    }
}

/// Shared-memory tiled pair-system kernel for paired sets (A, B).
/// Uses kPolygonPairTileSize (16) elements per array (~14 KB total smem).
template <typename OutReal, int BLOCK_SIZE, int TILE_SIZE, int MAX_REG_COLS, bool WANT_DOUBLE, bool WANT_RHS>
__global__ void laplace_polygon_pair_system_dual_tiled_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys_a,
    Polygon3DView<double> polys_b,
    double pair_scale,
    const double* TENUON_RESTRICT sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    double* TENUON_RESTRICT out_rhs) {
    __shared__ Polygon3DElement<double> sh_a[TILE_SIZE];
    __shared__ Polygon3DElement<double> sh_b[TILE_SIZE];

    (void)sigma;
    (void)out_double;
    (void)out_rhs;

    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index np = polys_a.size;
    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x * BLOCK_SIZE + threadIdx.x);
    const bool valid_i = (i < nt);
    tenuon::core::Vec3<double> xp = tenuon::core::Vec3<double>::zero();
    if (valid_i) {
        xp = targets.load(i);
    }

    const tenuon::core::Index col_limit = WANT_RHS ? n_cols : 1;
    for (tenuon::core::Index col_base = 0; col_base < col_limit; col_base += MAX_REG_COLS) {
        [[maybe_unused]] const tenuon::core::Index col_chunk =
            WANT_RHS ? ((col_base + MAX_REG_COLS <= n_cols) ? MAX_REG_COLS : (n_cols - col_base)) : 0;
        const bool write_double = WANT_DOUBLE && (col_base == 0);
        [[maybe_unused]] double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0, acc4 = 0.0, acc5 = 0.0;

        for (tenuon::core::Index tile = 0; tile < np; tile += TILE_SIZE) {
            for (int load_idx = static_cast<int>(threadIdx.x); load_idx < TILE_SIZE; load_idx += BLOCK_SIZE) {
                const tenuon::core::Index pj = tile + static_cast<tenuon::core::Index>(load_idx);
                if (pj < np) {
                    sh_a[load_idx] = polys_a.elems[pj];
                    sh_b[load_idx] = polys_b.elems[pj];
                }
            }
            __syncthreads();

            const tenuon::core::Index tile_len =
                (tile + TILE_SIZE <= np) ? TILE_SIZE : (np - tile);
            if (valid_i) {
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    [[maybe_unused]] double phi_d = 0.0;
                    [[maybe_unused]] double phi_s = 0.0;
                    // Evaluate A and B in a 2-step loop to avoid doubling inlined PTX register pressure.
                    #pragma unroll 1
                    for (int side = 0; side < 2; ++side) {
                        const Polygon3DElement<double>& poly = (side == 0) ? sh_a[k] : sh_b[k];
                        const double w = (side == 0) ? 1.0 : pair_scale;
                        if constexpr (WANT_DOUBLE) {
                            if (write_double) {
                                double pd_side = 0.0;
                                double ps_side = 0.0;
                                if constexpr (WANT_RHS) {
                                    eval_laplace_polygon_potentials<double>(
                                        xp, poly, plane_limit, far_field_ratio, far_mode, pd_side, ps_side);
                                    phi_s += w * ps_side;
                                } else {
                                    pd_side = eval_laplace_polygon_double_potential<double>(
                                        xp, poly, plane_limit, far_field_ratio, far_mode);
                                }
                                phi_d += w * pd_side;
                            } else if constexpr (WANT_RHS) {
                                phi_s += w * eval_laplace_polygon_single_potential<double>(
                                    xp, poly, plane_limit, far_field_ratio, far_mode);
                            }
                        } else if constexpr (WANT_RHS) {
                            (void)write_double;
                            phi_s += w * eval_laplace_polygon_single_potential<double>(
                                xp, poly, plane_limit, far_field_ratio, far_mode);
                        }
                    }
                    if constexpr (WANT_DOUBLE) {
                        if (write_double) {
                            out_double.at(i, tile + k) = static_cast<OutReal>(phi_d);
                        }
                    }
                    if constexpr (WANT_RHS) {
                        const double* sig_j = sigma +
                            static_cast<std::size_t>(tile + k) * static_cast<std::size_t>(n_cols) +
                            static_cast<std::size_t>(col_base);
                        if (col_chunk > 0) acc0 += phi_s * sig_j[0];
                        if (col_chunk > 1) acc1 += phi_s * sig_j[1];
                        if (col_chunk > 2) acc2 += phi_s * sig_j[2];
                        if (col_chunk > 3) acc3 += phi_s * sig_j[3];
                        if (col_chunk > 4) acc4 += phi_s * sig_j[4];
                        if (col_chunk > 5) acc5 += phi_s * sig_j[5];
                    }
                }
            }
            __syncthreads();
        }

        if constexpr (WANT_RHS) {
            if (valid_i) {
                double* row_out = out_rhs +
                    static_cast<std::size_t>(i) * static_cast<std::size_t>(n_cols) +
                    static_cast<std::size_t>(col_base);
                if (col_chunk > 0) row_out[0] = acc0;
                if (col_chunk > 1) row_out[1] = acc1;
                if (col_chunk > 2) row_out[2] = acc2;
                if (col_chunk > 3) row_out[3] = acc3;
                if (col_chunk > 4) row_out[4] = acc4;
                if (col_chunk > 5) row_out[5] = acc5;
            }
        }
    }
}

}  // namespace detail

/// Fused shared-memory tiled CUDA evaluation of paired double-layer matrix and single-layer RHS.
template <typename OutReal>
void laplace_polygon_pair_system_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys_a,
    Polygon3DView<double> polys_b,
    double pair_scale,
    const double* TENUON_RESTRICT sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    double* TENUON_RESTRICT out_rhs,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "laplace_polygon_pair_system_cuda");
    const bool want_double = (out_double.ptr != nullptr);
    bool has_b = false;
    bool want_rhs = false;
    detail::validate_pair_system_args(
        targets.size, polys_a, polys_b, sigma, n_cols, far_field_ratio,
        want_double, out_double.rows, out_double.cols, out_rhs, has_b, want_rhs);

    if (targets.size <= 0 || polys_a.size <= 0 || (!want_double && !want_rhs)) {
        return;
    }

#if TENUON_ROCM_ENABLED
    const detail::PanelOptions opt{far_field_ratio, 0.0, plane_limit, far_mode};
    const detail::PanelSets sets{
        {polys_a.elems, polys_b.elems}, {1.0, pair_scale}, has_b ? 2 : 1};
    if (want_double && want_rhs) {
        detail::launch_panel_sum<detail::kPanelSingle, true>(
            targets, sets, polys_a.size, opt, sigma, n_cols, out_double, out_rhs, stream);
    } else if (want_rhs) {
        detail::launch_panel_sum<detail::kPanelSingle, false, double>(
            targets, sets, polys_a.size, opt, sigma, n_cols, {}, out_rhs, stream);
    } else if (has_b) {
        detail::launch_panel_sets(targets, sets, polys_a.size, opt, out_double, false, stream);
    } else {
        detail::launch_panel_matrix<detail::kPanelDouble>(
            targets, polys_a, opt, detail::panel_matrix_out(out_double), stream);
    }
#else
    constexpr int kBlock = 128;
    constexpr int kWarps = kBlock / 32;
    const int grid = static_cast<int>((targets.size + kWarps - 1) / kWarps);

    auto launch_single = [&](auto wd_tag, auto wr_tag) {
        constexpr bool WD = decltype(wd_tag)::value;
        constexpr bool WR = decltype(wr_tag)::value;
        detail::laplace_polygon_pair_split_kernel<OutReal, kBlock, false, WD, WR>
            <<<grid, kBlock, 0, stream.native_handle()>>>(
                targets, polys_a, Polygon3DView<double>{}, 0.0, sigma, n_cols,
                plane_limit, far_field_ratio, far_mode, out_double, out_rhs);
    };
    auto launch_dual = [&](auto wd_tag, auto wr_tag) {
        constexpr bool WD = decltype(wd_tag)::value;
        constexpr bool WR = decltype(wr_tag)::value;
        detail::laplace_polygon_pair_split_kernel<OutReal, kBlock, true, WD, WR>
            <<<grid, kBlock, 0, stream.native_handle()>>>(
                targets, polys_a, polys_b, pair_scale, sigma, n_cols,
                plane_limit, far_field_ratio, far_mode, out_double, out_rhs);
    };

    if (!has_b) {
        if (want_double && want_rhs) {
            launch_single(std::true_type{}, std::true_type{});
        } else if (want_double) {
            launch_single(std::true_type{}, std::false_type{});
        } else {
            launch_single(std::false_type{}, std::true_type{});
        }
    } else {
        if (want_double && want_rhs) {
            launch_dual(std::true_type{}, std::true_type{});
        } else if (want_double) {
            launch_dual(std::true_type{}, std::false_type{});
        } else {
            launch_dual(std::false_type{}, std::true_type{});
        }
    }
    TENUON_GPU_CHECK(cudaGetLastError());
#endif
}

namespace detail {

template <typename OutReal, int BLOCK_SIZE, int TILE_SIZE, bool ACCUMULATE>
__global__ void laplace_polygon_double_set_tiled_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    double weight,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double) {
    __shared__ Polygon3DElement<double> s_polys[TILE_SIZE];

    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x) * BLOCK_SIZE +
        static_cast<tenuon::core::Index>(threadIdx.x);
    const bool valid = (i < targets.size);
    const tenuon::core::Vec3<double> xp =
        valid ? targets.load(i) : tenuon::core::Vec3<double>::zero();

    for (tenuon::core::Index tile_start = 0; tile_start < polys.size; tile_start += TILE_SIZE) {
        const tenuon::core::Index tile_len =
            (tile_start + TILE_SIZE <= polys.size) ? TILE_SIZE : (polys.size - tile_start);
        for (tenuon::core::Index t = threadIdx.x; t < tile_len; t += BLOCK_SIZE) {
            s_polys[t] = polys.elems[tile_start + t];
        }
        __syncthreads();

        if (valid) {
            for (tenuon::core::Index t = 0; t < tile_len; ++t) {
                const double val = weight * eval_laplace_polygon_double_potential<double>(
                    xp, s_polys[t], plane_limit, far_field_ratio, far_mode);
                OutReal& dst = out_double.at(i, tile_start + t);
                if constexpr (ACCUMULATE) {
                    dst = static_cast<OutReal>(static_cast<double>(dst) + val);
                } else {
                    dst = static_cast<OutReal>(val);
                }
            }
        }
        __syncthreads();
    }
}

template <typename OutReal, int BLOCK_SIZE, int TILE_SIZE>
__global__ void laplace_polygon_velocity_single_tiled_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* TENUON_RESTRICT out) {
    __shared__ Polygon3DElement<double> s_polys[TILE_SIZE];

    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x) * BLOCK_SIZE +
        static_cast<tenuon::core::Index>(threadIdx.x);
    const bool valid = (i < targets.size);
    const tenuon::core::Vec3<double> xp =
        valid ? targets.load(i) : tenuon::core::Vec3<double>::zero();
    const std::size_t row_off =
        valid ? (static_cast<std::size_t>(i) * static_cast<std::size_t>(polys.size) * 3U) : 0U;

    for (tenuon::core::Index tile_start = 0; tile_start < polys.size; tile_start += TILE_SIZE) {
        const tenuon::core::Index tile_len =
            (tile_start + TILE_SIZE <= polys.size) ? TILE_SIZE : (polys.size - tile_start);
        for (tenuon::core::Index t = threadIdx.x; t < tile_len; t += BLOCK_SIZE) {
            s_polys[t] = polys.elems[tile_start + t];
        }
        __syncthreads();

        if (valid) {
            for (tenuon::core::Index t = 0; t < tile_len; ++t) {
                const auto v = eval_laplace_polygon_single_grad<double>(
                    xp, s_polys[t], plane_limit, far_field_ratio, far_mode);
                const std::size_t off = row_off + static_cast<std::size_t>(tile_start + t) * 3U;
                out[off + 0U] = static_cast<OutReal>(v.x);
                out[off + 1U] = static_cast<OutReal>(v.y);
                out[off + 2U] = static_cast<OutReal>(v.z);
            }
        }
        __syncthreads();
    }
}

template <typename OutReal, int BLOCK_SIZE, int TILE_SIZE>
__global__ void laplace_polygon_velocity_double_tiled_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    double reg_radius,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* TENUON_RESTRICT out) {
    __shared__ Polygon3DElement<double> s_polys[TILE_SIZE];

    const tenuon::core::Index i =
        static_cast<tenuon::core::Index>(blockIdx.x) * BLOCK_SIZE +
        static_cast<tenuon::core::Index>(threadIdx.x);
    const bool valid = (i < targets.size);
    const tenuon::core::Vec3<double> xp =
        valid ? targets.load(i) : tenuon::core::Vec3<double>::zero();
    const std::size_t row_off =
        valid ? (static_cast<std::size_t>(i) * static_cast<std::size_t>(polys.size) * 3U) : 0U;

    for (tenuon::core::Index tile_start = 0; tile_start < polys.size; tile_start += TILE_SIZE) {
        const tenuon::core::Index tile_len =
            (tile_start + TILE_SIZE <= polys.size) ? TILE_SIZE : (polys.size - tile_start);
        for (tenuon::core::Index t = threadIdx.x; t < tile_len; t += BLOCK_SIZE) {
            s_polys[t] = polys.elems[tile_start + t];
        }
        __syncthreads();

        if (valid) {
            for (tenuon::core::Index t = 0; t < tile_len; ++t) {
                const auto v = eval_laplace_polygon_double_grad<double>(
                    xp, s_polys[t], reg_radius, far_field_ratio, far_mode);
                const std::size_t off = row_off + static_cast<std::size_t>(tile_start + t) * 3U;
                out[off + 0U] = static_cast<OutReal>(v.x);
                out[off + 1U] = static_cast<OutReal>(v.y);
                out[off + 2U] = static_cast<OutReal>(v.z);
            }
        }
        __syncthreads();
    }
}

/// Flat velocity tensor kernel: one thread per (target, polygon) pair.
/// The polygon index runs fastest, so a warp writes 96 contiguous output values.
/// Each pair is independent and costs hundreds of FP64 operations, so this
/// mapping fills every multiprocessor also when the target count is small.
/// The polygon element is read from global memory through the L1 cache.
template <typename OutReal, int BLOCK_SIZE, bool DOUBLE_LAYER>
__global__ void laplace_polygon_velocity_flat_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double reg_radius,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* TENUON_RESTRICT out) {
    const std::int64_t np = polys.size;
    const std::int64_t total = static_cast<std::int64_t>(targets.size) * np;
    for (std::int64_t idx =
             static_cast<std::int64_t>(blockIdx.x) * BLOCK_SIZE + static_cast<std::int64_t>(threadIdx.x);
         idx < total;
         idx += static_cast<std::int64_t>(gridDim.x) * BLOCK_SIZE) {
        const auto i = static_cast<tenuon::core::Index>(idx / np);
        const auto j = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(i) * np);
        const tenuon::core::Vec3<double> xp = targets.load(i);
        tenuon::core::Vec3<double> v{};
        if constexpr (DOUBLE_LAYER) {
            (void)plane_limit;
            v = eval_laplace_polygon_double_grad<double>(
                xp, polys.at_ref(j), reg_radius, far_field_ratio, far_mode);
        } else {
            (void)reg_radius;
            v = eval_laplace_polygon_single_grad<double>(
                xp, polys.at_ref(j), plane_limit, far_field_ratio, far_mode);
        }
        const std::size_t off = static_cast<std::size_t>(idx) * 3U;
        out[off + 0U] = static_cast<OutReal>(v.x);
        out[off + 1U] = static_cast<OutReal>(v.y);
        out[off + 2U] = static_cast<OutReal>(v.z);
    }
}

/// Flat double-layer matrix set kernel: one thread per (target, polygon) pair.
/// The fastest index follows the output matrix layout for coalesced writes.
/// Each pair is independent and compute-bound, so this mapping fills every
/// multiprocessor even when the target count is small.
template <typename OutReal, int BLOCK_SIZE, bool ACCUMULATE>
__global__ void laplace_polygon_double_set_flat_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    double weight,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double) {
    const std::int64_t nt = targets.size;
    const std::int64_t np = polys.size;
    const std::int64_t total = nt * np;
    const bool col_major = (out_double.layout == tenuon::core::Layout::ColMajor);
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
            i = static_cast<tenuon::core::Index>(idx / np);
            j = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(i) * np);
        }
        const double val = weight * eval_laplace_polygon_double_potential<double>(
            targets.load(i), polys.at_ref(j), plane_limit, far_field_ratio, far_mode);
        OutReal& dst = out_double.at(i, j);
        if constexpr (ACCUMULATE) {
            dst = static_cast<OutReal>(static_cast<double>(dst) + val);
        } else {
            dst = static_cast<OutReal>(val);
        }
    }
}

inline constexpr int kInlineDoubleSets = 8;

struct InlineDoubleSetArgs {
    const Polygon3DElement<double>* elems[kInlineDoubleSets];
    double weights[kInlineDoubleSets];
    int count;
};

/// Flat multi-set double-layer kernel: accumulates all weighted sets in FP64
/// registers before a single cast to OutReal. No O(N^2) intermediate buffer.
template <typename OutReal, int BLOCK_SIZE>
__global__ void laplace_polygon_double_sets_inline_flat_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    InlineDoubleSetArgs args,
    tenuon::core::Index n_polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double) {
    const std::int64_t nt = targets.size;
    const std::int64_t np = n_polys;
    const std::int64_t total = nt * np;
    const bool col_major = (out_double.layout == tenuon::core::Layout::ColMajor);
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
            i = static_cast<tenuon::core::Index>(idx / np);
            j = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(i) * np);
        }
        const tenuon::core::Vec3<double> xp = targets.load(i);
        double acc = 0.0;
        for (int s = 0; s < args.count; ++s) {
            acc += args.weights[s] * eval_laplace_polygon_double_potential<double>(
                xp, args.elems[s][j], plane_limit, far_field_ratio, far_mode);
        }
        out_double.at(i, j) = static_cast<OutReal>(acc);
    }
}

/// Flat multi-set double-layer kernel for arbitrary set count (O(n_sets) device
/// metadata). Accumulates in FP64 registers before a single cast to OutReal.
template <typename OutReal, int BLOCK_SIZE>
__global__ void laplace_polygon_double_sets_ptr_flat_kernel(
    tenuon::core::ConstVec3AoS<double> targets,
    const Polygon3DElement<double>* const* elems,
    const double* weights,
    tenuon::core::Index n_sets,
    tenuon::core::Index n_polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double) {
    const std::int64_t nt = targets.size;
    const std::int64_t np = n_polys;
    const std::int64_t total = nt * np;
    const bool col_major = (out_double.layout == tenuon::core::Layout::ColMajor);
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
            i = static_cast<tenuon::core::Index>(idx / np);
            j = static_cast<tenuon::core::Index>(idx - static_cast<std::int64_t>(i) * np);
        }
        const tenuon::core::Vec3<double> xp = targets.load(i);
        double acc = 0.0;
        for (tenuon::core::Index s = 0; s < n_sets; ++s) {
            acc += weights[s] * eval_laplace_polygon_double_potential<double>(
                xp, elems[s][j], plane_limit, far_field_ratio, far_mode);
        }
        out_double.at(i, j) = static_cast<OutReal>(acc);
    }
}

/// Grid size of a flat pair kernel: enough blocks for every pair, capped at
/// a few waves of resident blocks (the kernel uses a grid-stride loop).
inline int flat_pair_grid(std::int64_t total, int block_size) {
    const std::int64_t want = (total + block_size - 1) / block_size;
    const std::int64_t cap =
        static_cast<std::int64_t>(tenuon::core::current_device_sm_count()) * 32;
    return static_cast<int>(want < cap ? want : cap);
}

}  // namespace detail

/// Evaluate left-to-right weighted sum of double-layer matrices on CUDA (zero-spill tiled).
template <typename OutReal>
void laplace_polygon_double_sets_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    const Polygon3DView<double>* sets,
    const double* weights,
    tenuon::core::Index n_sets,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "laplace_polygon_double_sets_cuda");
    detail::validate_double_sets_args(
        targets.size, sets, n_sets, far_field_ratio,
        out_double.rows, out_double.cols, out_double.ptr == nullptr);
    if (targets.size <= 0 || sets[0].size <= 0) {
        return;
    }
#if TENUON_ROCM_ENABLED
    if constexpr (!std::is_same_v<OutReal, double>) {
        if (n_sets > detail::PanelSets::kMax) {
            constexpr int kBlock = 128;
            const std::int64_t total = static_cast<std::int64_t>(targets.size) * sets[0].size;
            const int grid = detail::flat_pair_grid(total, kBlock);
            const tenuon::core::ScratchArena arena(stream.backend());
            auto d_elems = arena.allocate<const Polygon3DElement<double>*>(static_cast<std::size_t>(n_sets), stream);
            auto d_weights = arena.allocate<double>(static_cast<std::size_t>(n_sets), stream);
            std::vector<const Polygon3DElement<double>*> h_elems(static_cast<std::size_t>(n_sets));
            std::vector<double> h_weights(static_cast<std::size_t>(n_sets));
            for (tenuon::core::Index s = 0; s < n_sets; ++s) {
                h_elems[static_cast<std::size_t>(s)] = sets[s].elems;
                h_weights[static_cast<std::size_t>(s)] = (weights != nullptr) ? weights[s] : 1.0;
            }
            TENUON_GPU_CHECK(cudaMemcpyAsync(
                d_elems.data(), h_elems.data(),
                static_cast<std::size_t>(n_sets) * sizeof(const Polygon3DElement<double>*),
                cudaMemcpyHostToDevice, stream.native_handle()));
            TENUON_GPU_CHECK(cudaMemcpyAsync(
                d_weights.data(), h_weights.data(),
                static_cast<std::size_t>(n_sets) * sizeof(double),
                cudaMemcpyHostToDevice, stream.native_handle()));
            detail::laplace_polygon_double_sets_ptr_flat_kernel<OutReal, kBlock>
                <<<grid, kBlock, 0, stream.native_handle()>>>(
                    targets, d_elems.data(), d_weights.data(), n_sets, sets[0].size,
                    plane_limit, far_field_ratio, far_mode, out_double);
            TENUON_GPU_CHECK(cudaGetLastError());
            return;
        }
    }
    // One launch adds up to PanelSets::kMax sets.
    for (tenuon::core::Index s = 0; s < n_sets; s += detail::PanelSets::kMax) {
        detail::PanelSets part{};
        for (tenuon::core::Index k = s; k < n_sets && part.count < detail::PanelSets::kMax; ++k) {
            part.elems[part.count] = sets[k].elems;
            part.weight[part.count] = (weights != nullptr) ? weights[k] : 1.0;
            ++part.count;
        }
        detail::launch_panel_sets(
            targets, part, sets[0].size, {far_field_ratio, 0.0, plane_limit, far_mode}, out_double,
            s > 0, stream);
    }
#else
    constexpr int kBlock = 128;
    const std::int64_t total = static_cast<std::int64_t>(targets.size) * sets[0].size;
    const int grid = detail::flat_pair_grid(total, kBlock);
    if constexpr (std::is_same_v<OutReal, double>) {
        for (tenuon::core::Index s = 0; s < n_sets; ++s) {
            const double w = (weights != nullptr) ? weights[s] : 1.0;
            if (s == 0) {
                detail::laplace_polygon_double_set_flat_kernel<OutReal, kBlock, false>
                    <<<grid, kBlock, 0, stream.native_handle()>>>(
                        targets, sets[s], w, plane_limit, far_field_ratio, far_mode, out_double);
            } else {
                detail::laplace_polygon_double_set_flat_kernel<OutReal, kBlock, true>
                    <<<grid, kBlock, 0, stream.native_handle()>>>(
                        targets, sets[s], w, plane_limit, far_field_ratio, far_mode, out_double);
            }
            TENUON_GPU_CHECK(cudaGetLastError());
        }
    } else if (n_sets <= detail::kInlineDoubleSets) {
        detail::InlineDoubleSetArgs args{};
        args.count = static_cast<int>(n_sets);
        for (tenuon::core::Index s = 0; s < n_sets; ++s) {
            args.elems[s] = sets[s].elems;
            args.weights[s] = (weights != nullptr) ? weights[s] : 1.0;
        }
        detail::laplace_polygon_double_sets_inline_flat_kernel<OutReal, kBlock>
            <<<grid, kBlock, 0, stream.native_handle()>>>(
                targets, args, sets[0].size, plane_limit, far_field_ratio, far_mode, out_double);
        TENUON_GPU_CHECK(cudaGetLastError());
    } else {
        const tenuon::core::ScratchArena arena(stream.backend());
        auto d_elems = arena.allocate<const Polygon3DElement<double>*>(static_cast<std::size_t>(n_sets), stream);
        auto d_weights = arena.allocate<double>(static_cast<std::size_t>(n_sets), stream);
        std::vector<const Polygon3DElement<double>*> h_elems(static_cast<std::size_t>(n_sets));
        std::vector<double> h_weights(static_cast<std::size_t>(n_sets));
        for (tenuon::core::Index s = 0; s < n_sets; ++s) {
            h_elems[static_cast<std::size_t>(s)] = sets[s].elems;
            h_weights[static_cast<std::size_t>(s)] = (weights != nullptr) ? weights[s] : 1.0;
        }
        TENUON_GPU_CHECK(cudaMemcpyAsync(
            d_elems.data(), h_elems.data(),
            static_cast<std::size_t>(n_sets) * sizeof(const Polygon3DElement<double>*),
            cudaMemcpyHostToDevice, stream.native_handle()));
        TENUON_GPU_CHECK(cudaMemcpyAsync(
            d_weights.data(), h_weights.data(),
            static_cast<std::size_t>(n_sets) * sizeof(double),
            cudaMemcpyHostToDevice, stream.native_handle()));
        detail::laplace_polygon_double_sets_ptr_flat_kernel<OutReal, kBlock>
            <<<grid, kBlock, 0, stream.native_handle()>>>(
                targets, d_elems.data(), d_weights.data(), n_sets, sets[0].size,
                plane_limit, far_field_ratio, far_mode, out_double);
        TENUON_GPU_CHECK(cudaGetLastError());
    }
#endif
}

/// Evaluate single-layer velocity tensor +grad(Phi_S) on CUDA (zero-spill tiled).
template <typename OutReal>
void laplace_polygon_velocity_single_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* TENUON_RESTRICT out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "laplace_polygon_velocity_single_cuda");
    validate_far_field_ratio(far_field_ratio);
    if (targets.size <= 0 || polys.size <= 0) {
        return;
    }
    if (out == nullptr) {
        throw std::invalid_argument("velocity_single output pointer must not be null.");
    }
#if TENUON_ROCM_ENABLED
    detail::launch_panel_matrix<detail::kPanelSingleGrad, OutReal>(
        targets, polys, {far_field_ratio, 0.0, plane_limit, far_mode},
        {nullptr, nullptr, out, polys.size, 1}, stream);
#else
    constexpr int kBlock = 128;
    const std::int64_t total = static_cast<std::int64_t>(targets.size) * polys.size;
    detail::laplace_polygon_velocity_flat_kernel<OutReal, kBlock, false>
        <<<detail::flat_pair_grid(total, kBlock), kBlock, 0, stream.native_handle()>>>(
            targets, polys, plane_limit, 0.0, far_field_ratio, far_mode, out);
    TENUON_GPU_CHECK(cudaGetLastError());
#endif
}

/// Evaluate double-layer velocity tensor +grad(Phi_D) on CUDA (zero-spill tiled).
template <typename OutReal>
void laplace_polygon_velocity_double_cuda(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    double reg_radius,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* TENUON_RESTRICT out,
    const tenuon::core::Stream& stream) {
    tenuon::core::require_gpu_stream(stream, "laplace_polygon_velocity_double_cuda");
    validate_far_field_ratio(far_field_ratio);
    if (targets.size <= 0 || polys.size <= 0) {
        return;
    }
    if (out == nullptr) {
        throw std::invalid_argument("velocity_double output pointer must not be null.");
    }
#if TENUON_ROCM_ENABLED
    detail::launch_panel_matrix<detail::kPanelDoubleGrad, OutReal>(
        targets, polys, {far_field_ratio, reg_radius, PlaneLimit::MinusNormal, far_mode},
        {nullptr, nullptr, out, polys.size, 1}, stream);
#else
    constexpr int kBlock = 128;
    const std::int64_t total = static_cast<std::int64_t>(targets.size) * polys.size;
    detail::laplace_polygon_velocity_flat_kernel<OutReal, kBlock, true>
        <<<detail::flat_pair_grid(total, kBlock), kBlock, 0, stream.native_handle()>>>(
            targets, polys, PlaneLimit::MinusNormal, reg_radius, far_field_ratio, far_mode, out);
    TENUON_GPU_CHECK(cudaGetLastError());
#endif
}
#endif

}  // namespace tenuon::ops
