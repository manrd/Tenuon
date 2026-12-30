// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/laplace_polygon_avx2.hpp"
#include "tenuon/ops/cpu_tile_utils.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#ifndef TENUON_HAVE_AVX2_DISPATCH
#define TENUON_HAVE_AVX2_DISPATCH 0
#endif

#if TENUON_HAVE_AVX2_DISPATCH
#include <immintrin.h>
#include "tenuon/ops/simd_math_avx2.hpp"
#endif

namespace tenuon::ops::detail {

namespace {

#if TENUON_HAVE_AVX2_DISPATCH

struct alignas(16) HotFarPoly {
    double fx, fy, fz;
    double nx, ny, nz;
    double e1x, e1y, e1z;
    double e2x, e2y, e2z;
    double area;
    double q_xx, q_xy, q_yy;
    double q_trace;
    double far_thresh_sq;
};

inline std::vector<HotFarPoly> pack_hot_far_polys(
    Polygon3DView<double> polys, double far_field_ratio) {
    std::vector<HotFarPoly> out(static_cast<std::size_t>(polys.size));
    const bool finite_far = std::isfinite(far_field_ratio);
    const double inf = std::numeric_limits<double>::infinity();
    for (tenuon::core::Index j = 0; j < polys.size; ++j) {
        const auto& p = polys.elems[j];
        const double thresh = finite_far ? (far_field_ratio * p.diameter) : 0.0;
        out[static_cast<std::size_t>(j)] = HotFarPoly{
            p.far_center.x, p.far_center.y, p.far_center.z,
            p.normal.x, p.normal.y, p.normal.z,
            p.e1.x, p.e1.y, p.e1.z,
            p.e2.x, p.e2.y, p.e2.z,
            p.area,
            p.q_xx, p.q_xy, p.q_yy,
            p.q_xx + p.q_yy,
            finite_far ? (thresh * thresh) : inf,
        };
    }
    return out;
}

template <bool WANT_DOUBLE, bool WANT_SINGLE>
inline void avx2_eval_far_quadrupole(
    __m256d rx, __m256d ry, __m256d rz, __m256d r2,
    const HotFarPoly& hp,
    __m256d& out_d, __m256d& out_s) noexcept {
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m256d inv_4pi = _mm256_set1_pd(tenuon::core::Math<double>::inv_4pi());
    const __m256d neg_inv_4pi = _mm256_set1_pd(-tenuon::core::Math<double>::inv_4pi());
    const __m256d c_1p5 = _mm256_set1_pd(1.5);
    const __m256d c_0p5 = _mm256_set1_pd(0.5);
    const __m256d c_7p5 = _mm256_set1_pd(7.5);

    const __m256d r = _mm256_max_pd(_mm256_sqrt_pd(r2), eps);
    const __m256d inv_r = _mm256_div_pd(one, r);
    const __m256d inv_r2 = _mm256_mul_pd(inv_r, inv_r);
    const __m256d inv_r3 = _mm256_mul_pd(inv_r2, inv_r);

    const __m256d x = _mm256_fmadd_pd(
        rz, _mm256_set1_pd(hp.e1z),
        _mm256_fmadd_pd(ry, _mm256_set1_pd(hp.e1y), _mm256_mul_pd(rx, _mm256_set1_pd(hp.e1x))));
    const __m256d y = _mm256_fmadd_pd(
        rz, _mm256_set1_pd(hp.e2z),
        _mm256_fmadd_pd(ry, _mm256_set1_pd(hp.e2y), _mm256_mul_pd(rx, _mm256_set1_pd(hp.e2x))));
    const __m256d xx = _mm256_mul_pd(x, x);
    const __m256d yy = _mm256_mul_pd(y, y);
    const __m256d xy2 = _mm256_mul_pd(_mm256_add_pd(x, x), y);
    const __m256d a = _mm256_fmadd_pd(
        _mm256_set1_pd(hp.q_yy), yy,
        _mm256_fmadd_pd(_mm256_set1_pd(hp.q_xy), xy2, _mm256_mul_pd(_mm256_set1_pd(hp.q_xx), xx)));
    const __m256d q = _mm256_set1_pd(hp.q_trace);
    const __m256d area = _mm256_set1_pd(hp.area);
    const __m256d a_inv_r2 = _mm256_mul_pd(a, inv_r2);

    if constexpr (WANT_SINGLE) {
        const __m256d t_s = _mm256_mul_pd(
            _mm256_fmsub_pd(c_1p5, a_inv_r2, _mm256_mul_pd(c_0p5, q)),
            inv_r3);
        out_s = _mm256_mul_pd(neg_inv_4pi, _mm256_fmadd_pd(area, inv_r, t_s));
    }
    if constexpr (WANT_DOUBLE) {
        const __m256d z = _mm256_fmadd_pd(
            rz, _mm256_set1_pd(hp.nz),
            _mm256_fmadd_pd(ry, _mm256_set1_pd(hp.ny), _mm256_mul_pd(rx, _mm256_set1_pd(hp.nx))));
        const __m256d f_d = _mm256_mul_pd(
            _mm256_mul_pd(_mm256_fnmadd_pd(c_7p5, a_inv_r2, _mm256_mul_pd(c_1p5, q)), inv_r2),
            inv_r3);
        out_d = _mm256_mul_pd(inv_4pi, _mm256_mul_pd(z, _mm256_fnmadd_pd(area, inv_r3, f_d)));
    }
}

template <bool WANT_DOUBLE, bool WANT_SINGLE>
inline void avx2_eval_far_monopole(
    __m256d rx, __m256d ry, __m256d rz, __m256d r2,
    const HotFarPoly& hp,
    __m256d& out_d, __m256d& out_s) noexcept {
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m256d neg_inv_4pi = _mm256_set1_pd(-tenuon::core::Math<double>::inv_4pi());
    const __m256d area = _mm256_set1_pd(hp.area);

    const __m256d r = _mm256_max_pd(_mm256_sqrt_pd(r2), eps);
    const __m256d inv_r = _mm256_div_pd(one, r);
    const __m256d neg_a_4pi = _mm256_mul_pd(neg_inv_4pi, area);

    if constexpr (WANT_SINGLE) {
        out_s = _mm256_mul_pd(neg_a_4pi, inv_r);
    }
    if constexpr (WANT_DOUBLE) {
        const __m256d inv_r2 = _mm256_mul_pd(inv_r, inv_r);
        const __m256d inv_r3 = _mm256_mul_pd(inv_r2, inv_r);
        const __m256d z = _mm256_fmadd_pd(
            rz, _mm256_set1_pd(hp.nz),
            _mm256_fmadd_pd(ry, _mm256_set1_pd(hp.ny), _mm256_mul_pd(rx, _mm256_set1_pd(hp.nx))));
        out_d = _mm256_mul_pd(_mm256_mul_pd(neg_a_4pi, z), inv_r3);
    }
}

inline int count_bits4(int mask) noexcept {
    return ((mask >> 0) & 1) + ((mask >> 1) & 1) + ((mask >> 2) & 1) + ((mask >> 3) & 1);
}

inline __m256d avx2_tri_solid_angle_pos(
    __m256d x, __m256d y, __m256d z, __m256d z2,
    double xk0, double yk0, __m256d r0,
    double xk1, double yk1, __m256d r1,
    double xk2, double yk2, __m256d r2,
    int& cancel_mask) noexcept {
    const __m256d dx0 = _mm256_sub_pd(_mm256_set1_pd(xk0), x);
    const __m256d dy0 = _mm256_sub_pd(_mm256_set1_pd(yk0), y);
    const __m256d dx1 = _mm256_sub_pd(_mm256_set1_pd(xk1), x);
    const __m256d dy1 = _mm256_sub_pd(_mm256_set1_pd(yk1), y);
    const __m256d dx2 = _mm256_sub_pd(_mm256_set1_pd(xk2), x);
    const __m256d dy2 = _mm256_sub_pd(_mm256_set1_pd(yk2), y);

    const double area2 = (xk1 - xk0) * (yk2 - yk0) - (yk1 - yk0) * (xk2 - xk0);
    const __m256d num_pos = _mm256_mul_pd(_mm256_set1_pd(area2), z);

    const __m256d dot01 = _mm256_fmadd_pd(dy0, dy1, _mm256_fmadd_pd(dx0, dx1, z2));
    const __m256d dot02 = _mm256_fmadd_pd(dy0, dy2, _mm256_fmadd_pd(dx0, dx2, z2));
    const __m256d dot12 = _mm256_fmadd_pd(dy1, dy2, _mm256_fmadd_pd(dx1, dx2, z2));

    const __m256d r012 = _mm256_mul_pd(_mm256_mul_pd(r0, r1), r2);
    const __m256d den = _mm256_fmadd_pd(
        dot12, r0, _mm256_fmadd_pd(dot02, r1, _mm256_fmadd_pd(dot01, r2, r012)));

    const double ratio = 4.0 * tenuon::core::Math<double>::mach_eps() / 1.0e-12;
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d max_nd = _mm256_max_pd(
        _mm256_andnot_pd(sign_mask, num_pos),
        _mm256_andnot_pd(sign_mask, den));
    const __m256d cancel = _mm256_cmp_pd(max_nd, _mm256_mul_pd(_mm256_set1_pd(ratio), r012), _CMP_LT_OQ);
    cancel_mask |= _mm256_movemask_pd(cancel);

    const __m256d two = _mm256_set1_pd(2.0);
    return _mm256_mul_pd(two, avx2_atan2_pd(num_pos, den));
}

template <bool WANT_DOUBLE, bool WANT_SINGLE>
inline void avx2_eval_near_4(
    const double* tx4, const double* ty4, const double* tz4,
    __m256d tx, __m256d ty, __m256d tz,
    const Polygon3DElement<double>& poly,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    int skip_mask,
    __m256d& phi_d,
    __m256d& phi_s) noexcept {
    const __m256d rel_x = _mm256_sub_pd(tx, _mm256_set1_pd(poly.origin.x));
    const __m256d rel_y = _mm256_sub_pd(ty, _mm256_set1_pd(poly.origin.y));
    const __m256d rel_z = _mm256_sub_pd(tz, _mm256_set1_pd(poly.origin.z));

    const __m256d x_loc = _mm256_fmadd_pd(
        rel_z, _mm256_set1_pd(poly.e1.z),
        _mm256_fmadd_pd(rel_y, _mm256_set1_pd(poly.e1.y), _mm256_mul_pd(rel_x, _mm256_set1_pd(poly.e1.x))));
    const __m256d y_loc = _mm256_fmadd_pd(
        rel_z, _mm256_set1_pd(poly.e2.z),
        _mm256_fmadd_pd(rel_y, _mm256_set1_pd(poly.e2.y), _mm256_mul_pd(rel_x, _mm256_set1_pd(poly.e2.x))));
    const __m256d z_loc = _mm256_fmadd_pd(
        rel_z, _mm256_set1_pd(poly.normal.z),
        _mm256_fmadd_pd(rel_y, _mm256_set1_pd(poly.normal.y), _mm256_mul_pd(rel_x, _mm256_set1_pd(poly.normal.x))));

    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const int plane_mask = _mm256_movemask_pd(
        _mm256_cmp_pd(_mm256_andnot_pd(sign_mask, z_loc), _mm256_set1_pd(poly.plane_tol), _CMP_LE_OQ));
    const int active_mask = (~skip_mask) & 0xF;
    if ((plane_mask & active_mask) == active_mask) {
        alignas(32) double d_arr[4] = {0.0, 0.0, 0.0, 0.0};
        alignas(32) double s_arr[4] = {0.0, 0.0, 0.0, 0.0};
        for (int lane = 0; lane < 4; ++lane) {
            if ((active_mask >> lane) & 1) {
                const tenuon::core::Vec3<double> xp{tx4[lane], ty4[lane], tz4[lane]};
                if constexpr (WANT_DOUBLE && WANT_SINGLE) {
                    eval_laplace_polygon_potentials<double>(
                        xp, poly, plane_limit, far_field_ratio, far_mode, d_arr[lane], s_arr[lane]);
                } else if constexpr (WANT_DOUBLE) {
                    d_arr[lane] = eval_laplace_polygon_double_potential<double>(
                        xp, poly, plane_limit, far_field_ratio, far_mode);
                } else if constexpr (WANT_SINGLE) {
                    s_arr[lane] = eval_laplace_polygon_single_potential<double>(
                        xp, poly, plane_limit, far_field_ratio, far_mode);
                }
            }
        }
        if constexpr (WANT_DOUBLE) phi_d = _mm256_load_pd(d_arr);
        if constexpr (WANT_SINGLE) phi_s = _mm256_load_pd(s_arr);
        return;
    }

    const __m256d z2 = _mm256_mul_pd(z_loc, z_loc);
    const __m256d dx0 = _mm256_sub_pd(x_loc, _mm256_set1_pd(poly.x_loc[0]));
    const __m256d dy0 = _mm256_sub_pd(y_loc, _mm256_set1_pd(poly.y_loc[0]));
    const __m256d dx1 = _mm256_sub_pd(x_loc, _mm256_set1_pd(poly.x_loc[1]));
    const __m256d dy1 = _mm256_sub_pd(y_loc, _mm256_set1_pd(poly.y_loc[1]));
    const __m256d dx2 = _mm256_sub_pd(x_loc, _mm256_set1_pd(poly.x_loc[2]));
    const __m256d dy2 = _mm256_sub_pd(y_loc, _mm256_set1_pd(poly.y_loc[2]));
    const __m256d dx3 = _mm256_sub_pd(x_loc, _mm256_set1_pd(poly.x_loc[3]));
    const __m256d dy3 = _mm256_sub_pd(y_loc, _mm256_set1_pd(poly.y_loc[3]));

    const __m256d r0 = _mm256_sqrt_pd(_mm256_fmadd_pd(dy0, dy0, _mm256_fmadd_pd(dx0, dx0, z2)));
    const __m256d r1 = _mm256_sqrt_pd(_mm256_fmadd_pd(dy1, dy1, _mm256_fmadd_pd(dx1, dx1, z2)));
    const __m256d r2 = _mm256_sqrt_pd(_mm256_fmadd_pd(dy2, dy2, _mm256_fmadd_pd(dx2, dx2, z2)));
    const __m256d r3 = _mm256_sqrt_pd(_mm256_fmadd_pd(dy3, dy3, _mm256_fmadd_pd(dx3, dx3, z2)));

    int cancel_mask = 0;
    __m256d omega_pos = avx2_tri_solid_angle_pos(
        x_loc, y_loc, z_loc, z2,
        poly.x_loc[0], poly.y_loc[0], r0,
        poly.x_loc[1], poly.y_loc[1], r1,
        poly.x_loc[2], poly.y_loc[2], r2,
        cancel_mask);
    const bool quad_second_tri =
        ((poly.edge_mask & static_cast<std::uint8_t>(1U << 2)) != 0U) &&
        ((poly.edge_mask & static_cast<std::uint8_t>(1U << 3)) != 0U);
    if (quad_second_tri) {
        omega_pos = _mm256_add_pd(
            omega_pos,
            avx2_tri_solid_angle_pos(
                x_loc, y_loc, z_loc, z2,
                poly.x_loc[0], poly.y_loc[0], r0,
                poly.x_loc[2], poly.y_loc[2], r2,
                poly.x_loc[3], poly.y_loc[3], r3,
                cancel_mask));
    }

    const __m256d inv_4pi = _mm256_set1_pd(tenuon::core::Math<double>::inv_4pi());
    if constexpr (WANT_DOUBLE) {
        phi_d = _mm256_mul_pd(_mm256_set1_pd(-tenuon::core::Math<double>::inv_4pi()), omega_pos);
    }

    if constexpr (WANT_SINGLE) {
        const __m256d zero = _mm256_setzero_pd();
        const __m256d two = _mm256_set1_pd(2.0);
        const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
        const __m256d rs[4] = {r0, r1, r2, r3};
        const __m256d dxs[4] = {dx0, dx1, dx2, dx3};
        const __m256d dys[4] = {dy0, dy1, dy2, dy3};
        __m256d sum_edge = zero;
        for (int k = 0; k < 4; ++k) {
            if ((poly.edge_mask & static_cast<std::uint8_t>(1U << k)) == 0U) {
                continue;
            }
            const int kn = (k + 1) & 3;
            const __m256d ax = _mm256_sub_pd(zero, dxs[k]);
            const __m256d ay = _mm256_sub_pd(zero, dys[k]);
            const __m256d bx = _mm256_sub_pd(zero, dxs[kn]);
            const __m256d by = _mm256_sub_pd(zero, dys[kn]);
            const __m256d ra = rs[k];
            const __m256d rb = rs[kn];
            const __m256d dk = _mm256_set1_pd(poly.edge_len[k]);
            const __m256d dt = _mm256_fmadd_pd(ay, by, _mm256_fmadd_pd(ax, bx, z2));
            const __m256d cr = _mm256_fmsub_pd(ax, by, _mm256_mul_pd(ay, bx));
            const __m256d rr = _mm256_mul_pd(ra, rb);
            const __m256d cross2 = _mm256_fmadd_pd(cr, cr, _mm256_mul_pd(z2, _mm256_mul_pd(dk, dk)));
            const __m256d s_pos = _mm256_add_pd(rr, dt);
            const __m256d s_neg = _mm256_div_pd(cross2, _mm256_max_pd(_mm256_sub_pd(rr, dt), eps));
            const __m256d s = _mm256_blendv_pd(s_neg, s_pos, _mm256_cmp_pd(dt, zero, _CMP_GE_OQ));
            const __m256d s_ok = _mm256_cmp_pd(s, zero, _CMP_GT_OQ);
            const __m256d s_safe = _mm256_blendv_pd(_mm256_set1_pd(1.0), s, s_ok);
            const __m256d num_log = avx2_log_pd(_mm256_add_pd(_mm256_add_pd(ra, rb), dk));
            const __m256d den_log = avx2_log_pd(_mm256_mul_pd(two, s_safe));
            const __m256d qk = _mm256_blendv_pd(zero, _mm256_fmsub_pd(two, num_log, den_log), s_ok);
            const __m256d pk = _mm256_fmsub_pd(
                dxs[k], _mm256_set1_pd(poly.edge_sin[k]),
                _mm256_mul_pd(dys[k], _mm256_set1_pd(poly.edge_cos[k])));
            sum_edge = _mm256_fmadd_pd(pk, qk, sum_edge);
        }
        phi_s = _mm256_mul_pd(inv_4pi, _mm256_fmadd_pd(z_loc, omega_pos, sum_edge));
    }

    const int fix_mask = (plane_mask | cancel_mask) & active_mask;
    if (fix_mask != 0) {
        alignas(32) double d_arr[4] = {0.0, 0.0, 0.0, 0.0};
        alignas(32) double s_arr[4] = {0.0, 0.0, 0.0, 0.0};
        if constexpr (WANT_DOUBLE) _mm256_store_pd(d_arr, phi_d);
        if constexpr (WANT_SINGLE) _mm256_store_pd(s_arr, phi_s);
        for (int lane = 0; lane < 4; ++lane) {
            if ((fix_mask >> lane) & 1) {
                const tenuon::core::Vec3<double> xp{tx4[lane], ty4[lane], tz4[lane]};
                if constexpr (WANT_DOUBLE && WANT_SINGLE) {
                    eval_laplace_polygon_potentials<double>(
                        xp, poly, plane_limit, far_field_ratio, far_mode, d_arr[lane], s_arr[lane]);
                } else if constexpr (WANT_DOUBLE) {
                    d_arr[lane] = eval_laplace_polygon_double_potential<double>(
                        xp, poly, plane_limit, far_field_ratio, far_mode);
                } else if constexpr (WANT_SINGLE) {
                    s_arr[lane] = eval_laplace_polygon_single_potential<double>(
                        xp, poly, plane_limit, far_field_ratio, far_mode);
                }
            }
        }
        if constexpr (WANT_DOUBLE) phi_d = _mm256_load_pd(d_arr);
        if constexpr (WANT_SINGLE) phi_s = _mm256_load_pd(s_arr);
    }
}

template <bool WANT_DOUBLE, bool WANT_SINGLE>
inline void avx2_eval_poly_4(
    const double* tx4, const double* ty4, const double* tz4,
    const Polygon3DElement<double>& poly,
    const HotFarPoly& hp,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    __m256d& phi_d,
    __m256d& phi_s) noexcept {
    const __m256d tx = _mm256_load_pd(tx4);
    const __m256d ty = _mm256_load_pd(ty4);
    const __m256d tz = _mm256_load_pd(tz4);

    if (std::isfinite(far_field_ratio)) {
        const __m256d rx = _mm256_sub_pd(tx, _mm256_set1_pd(hp.fx));
        const __m256d ry = _mm256_sub_pd(ty, _mm256_set1_pd(hp.fy));
        const __m256d rz = _mm256_sub_pd(tz, _mm256_set1_pd(hp.fz));
        const __m256d r2 = _mm256_fmadd_pd(rz, rz, _mm256_fmadd_pd(ry, ry, _mm256_mul_pd(rx, rx)));
        const __m256d far_cmp = _mm256_cmp_pd(r2, _mm256_set1_pd(hp.far_thresh_sq), _CMP_GT_OQ);
        const int far_mask = _mm256_movemask_pd(far_cmp);

        if (far_mask == 0xF) {
            if (far_mode == FarFieldMode::Quadrupole) {
                avx2_eval_far_quadrupole<WANT_DOUBLE, WANT_SINGLE>(rx, ry, rz, r2, hp, phi_d, phi_s);
            } else {
                avx2_eval_far_monopole<WANT_DOUBLE, WANT_SINGLE>(rx, ry, rz, r2, hp, phi_d, phi_s);
            }
            return;
        }
        if (far_mask != 0x0) {
            if (far_mode == FarFieldMode::Quadrupole) {
                avx2_eval_far_quadrupole<WANT_DOUBLE, WANT_SINGLE>(rx, ry, rz, r2, hp, phi_d, phi_s);
            } else {
                avx2_eval_far_monopole<WANT_DOUBLE, WANT_SINGLE>(rx, ry, rz, r2, hp, phi_d, phi_s);
            }
            const int near_count = 4 - count_bits4(far_mask);
            if (near_count >= 2) {
                __m256d nd = _mm256_setzero_pd();
                __m256d ns_ = _mm256_setzero_pd();
                avx2_eval_near_4<WANT_DOUBLE, WANT_SINGLE>(
                    tx4, ty4, tz4, tx, ty, tz, poly, plane_limit, far_field_ratio, far_mode,
                    far_mask, nd, ns_);
                if constexpr (WANT_DOUBLE) phi_d = _mm256_blendv_pd(nd, phi_d, far_cmp);
                if constexpr (WANT_SINGLE) phi_s = _mm256_blendv_pd(ns_, phi_s, far_cmp);
                return;
            }
            alignas(32) double d_arr[4] = {0.0, 0.0, 0.0, 0.0};
            alignas(32) double s_arr[4] = {0.0, 0.0, 0.0, 0.0};
            if constexpr (WANT_DOUBLE) {
                _mm256_store_pd(d_arr, phi_d);
            }
            if constexpr (WANT_SINGLE) {
                _mm256_store_pd(s_arr, phi_s);
            }
            for (int lane = 0; lane < 4; ++lane) {
                if (((far_mask >> lane) & 1) == 0) {
                    const tenuon::core::Vec3<double> xp{tx4[lane], ty4[lane], tz4[lane]};
                    if constexpr (WANT_DOUBLE && WANT_SINGLE) {
                        eval_laplace_polygon_potentials<double>(
                            xp, poly, plane_limit, far_field_ratio, far_mode, d_arr[lane], s_arr[lane]);
                    } else if constexpr (WANT_DOUBLE) {
                        d_arr[lane] = eval_laplace_polygon_double_potential<double>(
                            xp, poly, plane_limit, far_field_ratio, far_mode);
                    } else if constexpr (WANT_SINGLE) {
                        s_arr[lane] = eval_laplace_polygon_single_potential<double>(
                            xp, poly, plane_limit, far_field_ratio, far_mode);
                    }
                }
            }
            if constexpr (WANT_DOUBLE) {
                phi_d = _mm256_load_pd(d_arr);
            }
            if constexpr (WANT_SINGLE) {
                phi_s = _mm256_load_pd(s_arr);
            }
            return;
        }
    }

    avx2_eval_near_4<WANT_DOUBLE, WANT_SINGLE>(
        tx4, ty4, tz4, tx, ty, tz, poly, plane_limit, far_field_ratio, far_mode,
        0, phi_d, phi_s);
}

template <typename OutReal, bool HAS_B, bool WANT_DOUBLE, bool WANT_RHS>
void laplace_pair_system_avx2_impl(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys_a,
    const std::vector<HotFarPoly>& hot_a,
    Polygon3DView<double> polys_b,
    const std::vector<HotFarPoly>& hot_b,
    double pair_scale,
    const double* TENUON_RESTRICT sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    double* TENUON_RESTRICT out_rhs,
    int num_threads) {
    (void)polys_b;
    (void)hot_b;
    (void)pair_scale;
    (void)sigma;
    (void)out_double;
    (void)out_rhs;

    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index np = polys_a.size;
    constexpr tenuon::core::Index kMaxTargetTile = 32;
    constexpr tenuon::core::Index kSrcTile = 16;
    constexpr tenuon::core::Index kMaxVec = kMaxTargetTile / 4;
    constexpr tenuon::core::Index kRegCols = 6;

    const std::int64_t total_pairs =
        static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(np) * (HAS_B ? 2 : 1);
    const bool run_par = should_run_parallel(num_threads, total_pairs, 1024);
    const tenuon::core::Index target_tile =
        choose_simd_target_tile(nt, effective_tile_threads(num_threads), 3, 4, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;
    [[maybe_unused]] const bool use_reg_acc = WANT_RHS && (n_cols <= kRegCols);
    [[maybe_unused]] const bool row_major_d =
        WANT_DOUBLE && (out_double.layout == tenuon::core::Layout::RowMajor);
    [[maybe_unused]] const std::size_t col_stride =
        (out_double.layout == tenuon::core::Layout::ColMajor)
            ? 1U
            : static_cast<std::size_t>(out_double.ld);
    const __m256d scale_v = _mm256_set1_pd(pair_scale);

    auto run_tile = [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * target_tile;
        const tenuon::core::Index tile_len =
            (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 4;

        alignas(32) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto p = targets.load(i_base + k);
            tx[k] = p.x;
            ty[k] = p.y;
            tz[k] = p.z;
        }

        [[maybe_unused]] alignas(32) double acc_v[kMaxVec][kRegCols][4];
        [[maybe_unused]] double acc_tail[4][kRegCols];
        if constexpr (WANT_RHS) {
            if (use_reg_acc) {
                for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                    for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                        acc_v[v][c][0] = 0.0;
                        acc_v[v][c][1] = 0.0;
                        acc_v[v][c][2] = 0.0;
                        acc_v[v][c][3] = 0.0;
                    }
                }
                for (tenuon::core::Index k = 0; k < (tile_len - n_vec * 4); ++k) {
                    for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                        acc_tail[k][c] = 0.0;
                    }
                }
            } else {
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    double* row_out = out_rhs +
                        static_cast<std::size_t>(i_base + k) * static_cast<std::size_t>(n_cols);
                    std::memset(row_out, 0, static_cast<std::size_t>(n_cols) * sizeof(double));
                }
            }
        }

        [[maybe_unused]] alignas(32) OutReal d_buf[kMaxTargetTile][kSrcTile];
        alignas(32) double tmp_d[4];
        alignas(32) double tmp_s[4];

        for (tenuon::core::Index j0 = 0; j0 < np; j0 += kSrcTile) {
            const tenuon::core::Index j_len = (j0 + kSrcTile <= np) ? kSrcTile : (np - j0);
            for (tenuon::core::Index jl = 0; jl < j_len; ++jl) {
                const tenuon::core::Index j = j0 + jl;
                const Polygon3DElement<double>& poly_a = polys_a.elems[j];
                const HotFarPoly& hp_a = hot_a[static_cast<std::size_t>(j)];
                [[maybe_unused]] const double* sig_j = WANT_RHS
                    ? (sigma + static_cast<std::size_t>(j) * static_cast<std::size_t>(n_cols))
                    : nullptr;
                [[maybe_unused]] __m256d sv[kRegCols];
                if constexpr (WANT_RHS) {
                    if (use_reg_acc) {
                        for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                            sv[c] = _mm256_set1_pd(sig_j[c]);
                        }
                    }
                }

                for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                    const tenuon::core::Index k = v * 4;
                    __m256d pd = _mm256_setzero_pd();
                    __m256d ps = _mm256_setzero_pd();
                    avx2_eval_poly_4<WANT_DOUBLE, WANT_RHS>(
                        tx + k, ty + k, tz + k, poly_a, hp_a,
                        plane_limit, far_field_ratio, far_mode, pd, ps);
                    if constexpr (HAS_B) {
                        __m256d pd_b = _mm256_setzero_pd();
                        __m256d ps_b = _mm256_setzero_pd();
                        avx2_eval_poly_4<WANT_DOUBLE, WANT_RHS>(
                            tx + k, ty + k, tz + k,
                            polys_b.elems[j], hot_b[static_cast<std::size_t>(j)],
                            plane_limit, far_field_ratio, far_mode, pd_b, ps_b);
                        if constexpr (WANT_DOUBLE) {
                            pd = _mm256_fmadd_pd(scale_v, pd_b, pd);
                        }
                        if constexpr (WANT_RHS) {
                            ps = _mm256_fmadd_pd(scale_v, ps_b, ps);
                        }
                    }
                    if constexpr (WANT_DOUBLE) {
                        _mm256_store_pd(tmp_d, pd);
                        if (row_major_d) {
                            d_buf[k + 0][jl] = static_cast<OutReal>(tmp_d[0]);
                            d_buf[k + 1][jl] = static_cast<OutReal>(tmp_d[1]);
                            d_buf[k + 2][jl] = static_cast<OutReal>(tmp_d[2]);
                            d_buf[k + 3][jl] = static_cast<OutReal>(tmp_d[3]);
                        } else {
                            OutReal* dst = out_double.ptr + out_double.offset(i_base + k, j);
                            dst[0U * col_stride] = static_cast<OutReal>(tmp_d[0]);
                            dst[1U * col_stride] = static_cast<OutReal>(tmp_d[1]);
                            dst[2U * col_stride] = static_cast<OutReal>(tmp_d[2]);
                            dst[3U * col_stride] = static_cast<OutReal>(tmp_d[3]);
                        }
                    }
                    if constexpr (WANT_RHS) {
                        if (use_reg_acc) {
                            for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                                const __m256d cur = _mm256_load_pd(acc_v[v][c]);
                                _mm256_store_pd(acc_v[v][c], _mm256_fmadd_pd(ps, sv[c], cur));
                            }
                        } else {
                            _mm256_store_pd(tmp_s, ps);
                            for (int lane = 0; lane < 4; ++lane) {
                                double* row_out = out_rhs +
                                    static_cast<std::size_t>(i_base + k + lane) * static_cast<std::size_t>(n_cols);
                                const double phi_l = tmp_s[lane];
                                for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                                    row_out[c] += phi_l * sig_j[c];
                                }
                            }
                        }
                    }
                }

                for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                    const tenuon::core::Vec3<double> xp{tx[k], ty[k], tz[k]};
                    double phi_d = 0.0;
                    double phi_s = 0.0;
                    const Polygon3DElement<double>* pb_ptr = HAS_B ? &polys_b.elems[j] : nullptr;
                    eval_polygon_pair_entry<WANT_DOUBLE, WANT_RHS>(
                        xp, poly_a, pb_ptr, pair_scale,
                        plane_limit, far_field_ratio, far_mode, phi_d, phi_s);
                    if constexpr (WANT_DOUBLE) {
                        if (row_major_d) {
                            d_buf[k][jl] = static_cast<OutReal>(phi_d);
                        } else {
                            out_double.at(i_base + k, j) = static_cast<OutReal>(phi_d);
                        }
                    }
                    if constexpr (WANT_RHS) {
                        if (use_reg_acc) {
                            const tenuon::core::Index tk = k - n_vec * 4;
                            for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                                acc_tail[tk][c] += phi_s * sig_j[c];
                            }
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
            if constexpr (WANT_DOUBLE) {
                if (row_major_d) {
                    const std::size_t bytes = static_cast<std::size_t>(j_len) * sizeof(OutReal);
                    for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                        std::memcpy(out_double.ptr + out_double.offset(i_base + k, j0), d_buf[k], bytes);
                    }
                }
            }
        }

        if constexpr (WANT_RHS) {
            if (use_reg_acc) {
                for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                    const tenuon::core::Index k = v * 4;
                    for (int lane = 0; lane < 4; ++lane) {
                        double* row_out = out_rhs +
                            static_cast<std::size_t>(i_base + k + lane) * static_cast<std::size_t>(n_cols);
                        for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                            row_out[c] = acc_v[v][c][lane];
                        }
                    }
                }
                for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                    const tenuon::core::Index tk = k - n_vec * 4;
                    double* row_out = out_rhs +
                        static_cast<std::size_t>(i_base + k) * static_cast<std::size_t>(n_cols);
                    for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                        row_out[c] = acc_tail[tk][c];
                    }
                }
            }
        }
    };

    run_parallel_tiles(n_tiles, run_par, num_threads, run_tile, tenuon::core::CpuSchedule::Dynamic);
}

#endif  // TENUON_HAVE_AVX2_DISPATCH

}  // namespace

#if TENUON_HAVE_AVX2_DISPATCH
template <typename OutReal, bool WANT_DOUBLE, bool WANT_SINGLE>
void laplace_polygon_matrices_avx2_impl(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const std::vector<HotFarPoly>& hot,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    tenuon::core::MatrixView<OutReal> out_single,
    int num_threads) {
    (void)out_double;
    (void)out_single;
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index np = polys.size;
    constexpr tenuon::core::Index kMaxTargetTile = 32;
    constexpr tenuon::core::Index kSrcTile = 16;
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(np);
    const bool run_par = should_run_parallel(num_threads, total_pairs, 1024);
    const tenuon::core::Index target_tile =
        choose_simd_target_tile(nt, effective_tile_threads(num_threads), 3, 4, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;
    [[maybe_unused]] const bool row_major_d =
        WANT_DOUBLE && (out_double.layout == tenuon::core::Layout::RowMajor);
    [[maybe_unused]] const bool row_major_s =
        WANT_SINGLE && (out_single.layout == tenuon::core::Layout::RowMajor);

    auto run_tile = [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * target_tile;
        const tenuon::core::Index tile_len =
            (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 4;

        alignas(32) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto p = targets.load(i_base + k);
            tx[k] = p.x;
            ty[k] = p.y;
            tz[k] = p.z;
        }

        [[maybe_unused]] alignas(32) OutReal d_buf[kMaxTargetTile][kSrcTile];
        [[maybe_unused]] alignas(32) OutReal s_buf[kMaxTargetTile][kSrcTile];
        [[maybe_unused]] alignas(32) double tmp_d[4];
        [[maybe_unused]] alignas(32) double tmp_s[4];

        for (tenuon::core::Index j0 = 0; j0 < np; j0 += kSrcTile) {
            const tenuon::core::Index j_len = (j0 + kSrcTile <= np) ? kSrcTile : (np - j0);
            for (tenuon::core::Index jl = 0; jl < j_len; ++jl) {
                const tenuon::core::Index j = j0 + jl;
                const Polygon3DElement<double>& poly = polys.elems[j];
                const HotFarPoly& hp = hot[static_cast<std::size_t>(j)];

                for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                    const tenuon::core::Index k = v * 4;
                    __m256d pd = _mm256_setzero_pd();
                    __m256d ps = _mm256_setzero_pd();
                    avx2_eval_poly_4<WANT_DOUBLE, WANT_SINGLE>(
                        tx + k, ty + k, tz + k, poly, hp,
                        plane_limit, far_field_ratio, far_mode, pd, ps);
                    if constexpr (WANT_DOUBLE) {
                        _mm256_store_pd(tmp_d, pd);
                        if (row_major_d) {
                            d_buf[k + 0][jl] = static_cast<OutReal>(tmp_d[0]);
                            d_buf[k + 1][jl] = static_cast<OutReal>(tmp_d[1]);
                            d_buf[k + 2][jl] = static_cast<OutReal>(tmp_d[2]);
                            d_buf[k + 3][jl] = static_cast<OutReal>(tmp_d[3]);
                        } else {
                            for (int lane = 0; lane < 4; ++lane) {
                                out_double.at(i_base + k + lane, j) = static_cast<OutReal>(tmp_d[lane]);
                            }
                        }
                    }
                    if constexpr (WANT_SINGLE) {
                        _mm256_store_pd(tmp_s, ps);
                        if (row_major_s) {
                            s_buf[k + 0][jl] = static_cast<OutReal>(tmp_s[0]);
                            s_buf[k + 1][jl] = static_cast<OutReal>(tmp_s[1]);
                            s_buf[k + 2][jl] = static_cast<OutReal>(tmp_s[2]);
                            s_buf[k + 3][jl] = static_cast<OutReal>(tmp_s[3]);
                        } else {
                            for (int lane = 0; lane < 4; ++lane) {
                                out_single.at(i_base + k + lane, j) = static_cast<OutReal>(tmp_s[lane]);
                            }
                        }
                    }
                }
                for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                    const tenuon::core::Vec3<double> xp{tx[k], ty[k], tz[k]};
                    if constexpr (WANT_DOUBLE && WANT_SINGLE) {
                        double phi_d = 0.0;
                        double phi_s = 0.0;
                        eval_laplace_polygon_potentials<double>(
                            xp, poly, plane_limit, far_field_ratio, far_mode, phi_d, phi_s);
                        if (row_major_d) {
                            d_buf[k][jl] = static_cast<OutReal>(phi_d);
                        } else {
                            out_double.at(i_base + k, j) = static_cast<OutReal>(phi_d);
                        }
                        if (row_major_s) {
                            s_buf[k][jl] = static_cast<OutReal>(phi_s);
                        } else {
                            out_single.at(i_base + k, j) = static_cast<OutReal>(phi_s);
                        }
                    } else if constexpr (WANT_DOUBLE) {
                        const double phi_d = eval_laplace_polygon_double_potential<double>(
                            xp, poly, plane_limit, far_field_ratio, far_mode);
                        if (row_major_d) {
                            d_buf[k][jl] = static_cast<OutReal>(phi_d);
                        } else {
                            out_double.at(i_base + k, j) = static_cast<OutReal>(phi_d);
                        }
                    } else if constexpr (WANT_SINGLE) {
                        const double phi_s = eval_laplace_polygon_single_potential<double>(
                            xp, poly, plane_limit, far_field_ratio, far_mode);
                        if (row_major_s) {
                            s_buf[k][jl] = static_cast<OutReal>(phi_s);
                        } else {
                            out_single.at(i_base + k, j) = static_cast<OutReal>(phi_s);
                        }
                    }
                }
            }
            const std::size_t bytes = static_cast<std::size_t>(j_len) * sizeof(OutReal);
            if constexpr (WANT_DOUBLE) {
                if (row_major_d) {
                    for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                        std::memcpy(out_double.ptr + out_double.offset(i_base + k, j0), d_buf[k], bytes);
                    }
                }
            }
            if constexpr (WANT_SINGLE) {
                if (row_major_s) {
                    for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                        std::memcpy(out_single.ptr + out_single.offset(i_base + k, j0), s_buf[k], bytes);
                    }
                }
            }
        }
    };

    run_parallel_tiles(n_tiles, run_par, num_threads, run_tile, tenuon::core::CpuSchedule::Dynamic);
}

template <bool HAS_B>
void laplace_double_matvec_avx2_impl(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys_a,
    const std::vector<HotFarPoly>& hot_a,
    Polygon3DView<double> polys_b,
    const std::vector<HotFarPoly>& hot_b,
    double pair_scale,
    const double* TENUON_RESTRICT double_density,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* TENUON_RESTRICT out,
    int num_threads) {
    (void)polys_b;
    (void)hot_b;
    (void)pair_scale;

    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index np = polys_a.size;
    constexpr tenuon::core::Index kMaxTargetTile = 32;
    constexpr tenuon::core::Index kSrcTile = 16;
    constexpr tenuon::core::Index kMaxVec = kMaxTargetTile / 4;
    constexpr tenuon::core::Index kRegCols = 6;

    const std::int64_t total_pairs =
        static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(np) * (HAS_B ? 2 : 1);
    const bool run_par = should_run_parallel(num_threads, total_pairs, 1024);
    const tenuon::core::Index target_tile =
        choose_simd_target_tile(nt, effective_tile_threads(num_threads), 3, 4, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;
    const bool use_reg_acc = (n_cols <= kRegCols);
    const __m256d scale_v = _mm256_set1_pd(pair_scale);

    auto run_tile = [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * target_tile;
        const tenuon::core::Index tile_len =
            (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 4;

        alignas(32) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto p = targets.load(i_base + k);
            tx[k] = p.x;
            ty[k] = p.y;
            tz[k] = p.z;
        }

        alignas(32) double acc_v[kMaxVec][kRegCols][4];
        double acc_tail[4][kRegCols];
        if (use_reg_acc) {
            for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                    acc_v[v][c][0] = 0.0;
                    acc_v[v][c][1] = 0.0;
                    acc_v[v][c][2] = 0.0;
                    acc_v[v][c][3] = 0.0;
                }
            }
            for (tenuon::core::Index k = 0; k < (tile_len - n_vec * 4); ++k) {
                for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                    acc_tail[k][c] = 0.0;
                }
            }
        } else {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                double* row_out = out +
                    static_cast<std::size_t>(i_base + k) * static_cast<std::size_t>(n_cols);
                std::memset(row_out, 0, static_cast<std::size_t>(n_cols) * sizeof(double));
            }
        }

        alignas(32) double tmp_d[4];
        for (tenuon::core::Index j0 = 0; j0 < np; j0 += kSrcTile) {
            const tenuon::core::Index j_len = (j0 + kSrcTile <= np) ? kSrcTile : (np - j0);
            for (tenuon::core::Index jl = 0; jl < j_len; ++jl) {
                const tenuon::core::Index j = j0 + jl;
                const Polygon3DElement<double>& poly_a = polys_a.elems[j];
                const HotFarPoly& hp_a = hot_a[static_cast<std::size_t>(j)];
                const double* mu_j =
                    double_density + static_cast<std::size_t>(j) * static_cast<std::size_t>(n_cols);
                __m256d mv[kRegCols];
                if (use_reg_acc) {
                    for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                        mv[c] = _mm256_set1_pd(mu_j[c]);
                    }
                }

                for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                    const tenuon::core::Index k = v * 4;
                    __m256d pd = _mm256_setzero_pd();
                    __m256d dummy_s = _mm256_setzero_pd();
                    avx2_eval_poly_4<true, false>(
                        tx + k, ty + k, tz + k, poly_a, hp_a,
                        plane_limit, far_field_ratio, far_mode, pd, dummy_s);
                    if constexpr (HAS_B) {
                        __m256d pd_b = _mm256_setzero_pd();
                        avx2_eval_poly_4<true, false>(
                            tx + k, ty + k, tz + k,
                            polys_b.elems[j], hot_b[static_cast<std::size_t>(j)],
                            plane_limit, far_field_ratio, far_mode, pd_b, dummy_s);
                        pd = _mm256_fmadd_pd(scale_v, pd_b, pd);
                    }
                    if (use_reg_acc) {
                        for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                            const __m256d cur = _mm256_load_pd(acc_v[v][c]);
                            _mm256_store_pd(acc_v[v][c], _mm256_fmadd_pd(pd, mv[c], cur));
                        }
                    } else {
                        _mm256_store_pd(tmp_d, pd);
                        for (int lane = 0; lane < 4; ++lane) {
                            double* row_out = out +
                                static_cast<std::size_t>(i_base + k + lane) * static_cast<std::size_t>(n_cols);
                            const double phi_l = tmp_d[lane];
                            for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                                row_out[c] += phi_l * mu_j[c];
                            }
                        }
                    }
                }

                for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                    const tenuon::core::Vec3<double> xp{tx[k], ty[k], tz[k]};
                    double phi_d = eval_laplace_polygon_double_potential<double>(
                        xp, poly_a, plane_limit, far_field_ratio, far_mode);
                    if constexpr (HAS_B) {
                        phi_d += pair_scale * eval_laplace_polygon_double_potential<double>(
                            xp, polys_b.elems[j], plane_limit, far_field_ratio, far_mode);
                    }
                    if (use_reg_acc) {
                        const tenuon::core::Index tk = k - n_vec * 4;
                        for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                            acc_tail[tk][c] += phi_d * mu_j[c];
                        }
                    } else {
                        double* row_out = out +
                            static_cast<std::size_t>(i_base + k) * static_cast<std::size_t>(n_cols);
                        for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                            row_out[c] += phi_d * mu_j[c];
                        }
                    }
                }
            }
        }

        if (use_reg_acc) {
            for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                const tenuon::core::Index k = v * 4;
                for (int lane = 0; lane < 4; ++lane) {
                    double* row_out = out +
                        static_cast<std::size_t>(i_base + k + lane) * static_cast<std::size_t>(n_cols);
                    for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                        row_out[c] = acc_v[v][c][lane];
                    }
                }
            }
            for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                const tenuon::core::Index tk = k - n_vec * 4;
                double* row_out = out +
                    static_cast<std::size_t>(i_base + k) * static_cast<std::size_t>(n_cols);
                for (tenuon::core::Index c = 0; c < n_cols; ++c) {
                    row_out[c] = acc_tail[tk][c];
                }
            }
        }
    };

    run_parallel_tiles(n_tiles, run_par, num_threads, run_tile, tenuon::core::CpuSchedule::Dynamic);
}
#endif

template <typename OutReal>
void laplace_polygon_matrices_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    tenuon::core::MatrixView<OutReal> out_single,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    const tenuon::core::Stream st(tenuon::core::Backend::Cpu);
    laplace_polygon_matrices<OutReal>(
        targets, polys, plane_limit, far_field_ratio, far_mode,
        out_double, out_single, tenuon::core::Backend::Cpu, st, num_threads);
#else
    validate_far_field_ratio(far_field_ratio);
    tenuon::core::validate_num_threads(num_threads);
    const bool want_double = (out_double.ptr != nullptr);
    const bool want_single = (out_single.ptr != nullptr);
    if (targets.size <= 0 || polys.size <= 0 || (!want_double && !want_single)) {
        return;
    }

    const auto hot = pack_hot_far_polys(polys, far_field_ratio);
    if (want_double && want_single) {
        laplace_polygon_matrices_avx2_impl<OutReal, true, true>(
            targets, polys, hot, plane_limit, far_field_ratio, far_mode,
            out_double, out_single, num_threads);
    } else if (want_double) {
        laplace_polygon_matrices_avx2_impl<OutReal, true, false>(
            targets, polys, hot, plane_limit, far_field_ratio, far_mode,
            out_double, out_single, num_threads);
    } else {
        laplace_polygon_matrices_avx2_impl<OutReal, false, true>(
            targets, polys, hot, plane_limit, far_field_ratio, far_mode,
            out_double, out_single, num_threads);
    }
#endif
}

void laplace_polygon_single_matvec_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const double* sigma,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* out,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    laplace_polygon_single_matvec_cpu(
        targets, polys, sigma, n_cols, plane_limit, far_field_ratio, far_mode, out, num_threads);
#else
    validate_far_field_ratio(far_field_ratio);
    tenuon::core::validate_num_threads(num_threads);
    if (targets.size <= 0 || polys.size <= 0 || n_cols <= 0) {
        return;
    }
    const auto hot = pack_hot_far_polys(polys, far_field_ratio);
    const std::vector<HotFarPoly> empty_hot;
    laplace_pair_system_avx2_impl<double, false, false, true>(
        targets, polys, hot, Polygon3DView<double>{}, empty_hot,
        1.0, sigma, n_cols, plane_limit, far_field_ratio, far_mode,
        tenuon::core::MatrixView<double>{}, out, num_threads);
#endif
}

void laplace_polygon_double_matvec_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    const double* double_density,
    tenuon::core::Index n_cols,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    double* out,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    laplace_polygon_double_matvec_cpu(
        targets, polys, double_density, n_cols, plane_limit, far_field_ratio, far_mode,
        out, num_threads);
#else
    validate_far_field_ratio(far_field_ratio);
    tenuon::core::validate_num_threads(num_threads);
    if (targets.size <= 0 || polys.size <= 0 || n_cols <= 0) {
        return;
    }
    const auto hot = pack_hot_far_polys(polys, far_field_ratio);
    const std::vector<HotFarPoly> empty_hot;
    laplace_double_matvec_avx2_impl<false>(
        targets, polys, hot, Polygon3DView<double>{}, empty_hot,
        0.0, double_density, n_cols, plane_limit, far_field_ratio, far_mode, out, num_threads);
#endif
}

void laplace_polygon_pair_matvec_cpu_avx2(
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
#if !TENUON_HAVE_AVX2_DISPATCH
    laplace_polygon_pair_matvec_cpu(
        targets, polys_a, polys_b, pair_scale, double_density, n_cols,
        plane_limit, far_field_ratio, far_mode, out, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    bool has_b = false;
    bool want_rhs = false;
    validate_pair_system_args(
        targets.size, polys_a, polys_b, double_density, n_cols, far_field_ratio,
        /*want_double=*/false, 0, 0, out, has_b, want_rhs);
    if (targets.size <= 0 || polys_a.size <= 0 || !want_rhs) {
        return;
    }
    const auto hot_a = pack_hot_far_polys(polys_a, far_field_ratio);
    const auto hot_b = has_b ? pack_hot_far_polys(polys_b, far_field_ratio) : std::vector<HotFarPoly>{};
    if (has_b) {
        laplace_double_matvec_avx2_impl<true>(
            targets, polys_a, hot_a, polys_b, hot_b, pair_scale, double_density, n_cols,
            plane_limit, far_field_ratio, far_mode, out, num_threads);
    } else {
        laplace_double_matvec_avx2_impl<false>(
            targets, polys_a, hot_a, polys_b, hot_b, 0.0, double_density, n_cols,
            plane_limit, far_field_ratio, far_mode, out, num_threads);
    }
#endif
}

template <typename OutReal>
void laplace_polygon_pair_system_cpu_avx2(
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
#if !TENUON_HAVE_AVX2_DISPATCH
    laplace_polygon_pair_system_cpu<OutReal>(
        targets, polys_a, polys_b, pair_scale, sigma, n_cols,
        plane_limit, far_field_ratio, far_mode, out_double, out_rhs, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    const bool want_double = (out_double.ptr != nullptr);
    bool has_b = false;
    bool want_rhs = false;
    validate_pair_system_args(
        targets.size, polys_a, polys_b, sigma, n_cols, far_field_ratio,
        want_double, out_double.rows, out_double.cols, out_rhs, has_b, want_rhs);
    if (targets.size <= 0 || polys_a.size <= 0 || (!want_double && !want_rhs)) {
        return;
    }

    const auto hot_a = pack_hot_far_polys(polys_a, far_field_ratio);
    const auto hot_b = has_b ? pack_hot_far_polys(polys_b, far_field_ratio) : std::vector<HotFarPoly>{};

    if (has_b) {
        if (want_double && want_rhs) {
            laplace_pair_system_avx2_impl<OutReal, true, true, true>(
                targets, polys_a, hot_a, polys_b, hot_b, pair_scale, sigma, n_cols,
                plane_limit, far_field_ratio, far_mode, out_double, out_rhs, num_threads);
        } else if (want_double) {
            laplace_pair_system_avx2_impl<OutReal, true, true, false>(
                targets, polys_a, hot_a, polys_b, hot_b, pair_scale, sigma, n_cols,
                plane_limit, far_field_ratio, far_mode, out_double, out_rhs, num_threads);
        } else {
            laplace_pair_system_avx2_impl<OutReal, true, false, true>(
                targets, polys_a, hot_a, polys_b, hot_b, pair_scale, sigma, n_cols,
                plane_limit, far_field_ratio, far_mode, out_double, out_rhs, num_threads);
        }
    } else {
        if (want_double && want_rhs) {
            laplace_pair_system_avx2_impl<OutReal, false, true, true>(
                targets, polys_a, hot_a, polys_b, hot_b, pair_scale, sigma, n_cols,
                plane_limit, far_field_ratio, far_mode, out_double, out_rhs, num_threads);
        } else if (want_double) {
            laplace_pair_system_avx2_impl<OutReal, false, true, false>(
                targets, polys_a, hot_a, polys_b, hot_b, pair_scale, sigma, n_cols,
                plane_limit, far_field_ratio, far_mode, out_double, out_rhs, num_threads);
        } else {
            laplace_pair_system_avx2_impl<OutReal, false, false, true>(
                targets, polys_a, hot_a, polys_b, hot_b, pair_scale, sigma, n_cols,
                plane_limit, far_field_ratio, far_mode, out_double, out_rhs, num_threads);
        }
    }
#endif
}

template void laplace_polygon_matrices_cpu_avx2<float>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<float>, tenuon::core::MatrixView<float>, int);
template void laplace_polygon_matrices_cpu_avx2<double>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<double>, tenuon::core::MatrixView<double>, int);

template void laplace_polygon_pair_system_cpu_avx2<float>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, Polygon3DView<double>, double,
    const double*, tenuon::core::Index, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<float>, double*, int);
template void laplace_polygon_pair_system_cpu_avx2<double>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, Polygon3DView<double>, double,
    const double*, tenuon::core::Index, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<double>, double*, int);

namespace {

#if TENUON_HAVE_AVX2_DISPATCH

inline void avx2_far_single_grad_4(
    __m256d rx, __m256d ry, __m256d rz, __m256d r2,
    const HotFarPoly& hp,
    FarFieldMode far_mode,
    __m256d& gx, __m256d& gy, __m256d& gz) noexcept {
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m256d inv_4pi = _mm256_set1_pd(tenuon::core::Math<double>::inv_4pi());
    const __m256d area = _mm256_set1_pd(hp.area);
    const __m256d r = _mm256_max_pd(_mm256_sqrt_pd(r2), eps);
    const __m256d inv_r = _mm256_div_pd(one, r);
    const __m256d inv_r2 = _mm256_mul_pd(inv_r, inv_r);
    const __m256d inv_r3 = _mm256_mul_pd(inv_r2, inv_r);

    if (far_mode == FarFieldMode::Quadrupole) {
        const __m256d inv_r5 = _mm256_mul_pd(inv_r3, inv_r2);
        const __m256d e1x = _mm256_set1_pd(hp.e1x);
        const __m256d e1y = _mm256_set1_pd(hp.e1y);
        const __m256d e1z = _mm256_set1_pd(hp.e1z);
        const __m256d e2x = _mm256_set1_pd(hp.e2x);
        const __m256d e2y = _mm256_set1_pd(hp.e2y);
        const __m256d e2z = _mm256_set1_pd(hp.e2z);
        const __m256d qxx = _mm256_set1_pd(hp.q_xx);
        const __m256d qxy = _mm256_set1_pd(hp.q_xy);
        const __m256d qyy = _mm256_set1_pd(hp.q_yy);

        const __m256d x = _mm256_fmadd_pd(rz, e1z, _mm256_fmadd_pd(ry, e1y, _mm256_mul_pd(rx, e1x)));
        const __m256d y = _mm256_fmadd_pd(rz, e2z, _mm256_fmadd_pd(ry, e2y, _mm256_mul_pd(rx, e2x)));
        const __m256d a = _mm256_fmadd_pd(
            qyy, _mm256_mul_pd(y, y),
            _mm256_fmadd_pd(qxy, _mm256_mul_pd(_mm256_add_pd(x, x), y), _mm256_mul_pd(qxx, _mm256_mul_pd(x, x))));
        const __m256d q = _mm256_set1_pd(hp.q_trace);
        const __m256d qrx = _mm256_fmadd_pd(qxy, y, _mm256_mul_pd(qxx, x));
        const __m256d qry = _mm256_fmadd_pd(qyy, y, _mm256_mul_pd(qxy, x));
        const __m256d qvx = _mm256_fmadd_pd(e2x, qry, _mm256_mul_pd(e1x, qrx));
        const __m256d qvy = _mm256_fmadd_pd(e2y, qry, _mm256_mul_pd(e1y, qrx));
        const __m256d qvz = _mm256_fmadd_pd(e2z, qry, _mm256_mul_pd(e1z, qrx));

        const __m256d term = _mm256_fnmadd_pd(
            _mm256_set1_pd(7.5), _mm256_mul_pd(a, inv_r2),
            _mm256_mul_pd(_mm256_set1_pd(1.5), q));
        const __m256d radial = _mm256_fnmadd_pd(term, inv_r5, _mm256_mul_pd(area, inv_r3));
        const __m256d cq = _mm256_mul_pd(_mm256_set1_pd(-3.0), inv_r5);
        gx = _mm256_mul_pd(inv_4pi, _mm256_fmadd_pd(qvx, cq, _mm256_mul_pd(rx, radial)));
        gy = _mm256_mul_pd(inv_4pi, _mm256_fmadd_pd(qvy, cq, _mm256_mul_pd(ry, radial)));
        gz = _mm256_mul_pd(inv_4pi, _mm256_fmadd_pd(qvz, cq, _mm256_mul_pd(rz, radial)));
    } else {
        const __m256d c = _mm256_mul_pd(inv_4pi, _mm256_mul_pd(area, inv_r3));
        gx = _mm256_mul_pd(rx, c);
        gy = _mm256_mul_pd(ry, c);
        gz = _mm256_mul_pd(rz, c);
    }
}

inline void avx2_far_double_grad_4(
    __m256d rx, __m256d ry, __m256d rz, __m256d r2,
    const HotFarPoly& hp,
    FarFieldMode far_mode,
    __m256d& gx, __m256d& gy, __m256d& gz) noexcept {
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m256d inv_4pi = _mm256_set1_pd(tenuon::core::Math<double>::inv_4pi());
    const __m256d area = _mm256_set1_pd(hp.area);
    const __m256d nx = _mm256_set1_pd(hp.nx);
    const __m256d ny = _mm256_set1_pd(hp.ny);
    const __m256d nz = _mm256_set1_pd(hp.nz);
    const __m256d r = _mm256_max_pd(_mm256_sqrt_pd(r2), eps);
    const __m256d inv_r = _mm256_div_pd(one, r);
    const __m256d inv_r2 = _mm256_mul_pd(inv_r, inv_r);
    const __m256d inv_r3 = _mm256_mul_pd(inv_r2, inv_r);
    const __m256d z = _mm256_fmadd_pd(rz, nz, _mm256_fmadd_pd(ry, ny, _mm256_mul_pd(rx, nx)));

    if (far_mode == FarFieldMode::Quadrupole) {
        const __m256d inv_r5 = _mm256_mul_pd(inv_r3, inv_r2);
        const __m256d inv_r7 = _mm256_mul_pd(inv_r5, inv_r2);
        const __m256d e1x = _mm256_set1_pd(hp.e1x);
        const __m256d e1y = _mm256_set1_pd(hp.e1y);
        const __m256d e1z = _mm256_set1_pd(hp.e1z);
        const __m256d e2x = _mm256_set1_pd(hp.e2x);
        const __m256d e2y = _mm256_set1_pd(hp.e2y);
        const __m256d e2z = _mm256_set1_pd(hp.e2z);
        const __m256d qxx = _mm256_set1_pd(hp.q_xx);
        const __m256d qxy = _mm256_set1_pd(hp.q_xy);
        const __m256d qyy = _mm256_set1_pd(hp.q_yy);

        const __m256d x = _mm256_fmadd_pd(rz, e1z, _mm256_fmadd_pd(ry, e1y, _mm256_mul_pd(rx, e1x)));
        const __m256d y = _mm256_fmadd_pd(rz, e2z, _mm256_fmadd_pd(ry, e2y, _mm256_mul_pd(rx, e2x)));
        const __m256d a = _mm256_fmadd_pd(
            qyy, _mm256_mul_pd(y, y),
            _mm256_fmadd_pd(qxy, _mm256_mul_pd(_mm256_add_pd(x, x), y), _mm256_mul_pd(qxx, _mm256_mul_pd(x, x))));
        const __m256d a_inv_r2 = _mm256_mul_pd(a, inv_r2);
        const __m256d q = _mm256_set1_pd(hp.q_trace);
        const __m256d qrx = _mm256_fmadd_pd(qxy, y, _mm256_mul_pd(qxx, x));
        const __m256d qry = _mm256_fmadd_pd(qyy, y, _mm256_mul_pd(qxy, x));
        const __m256d qvx = _mm256_fmadd_pd(e2x, qry, _mm256_mul_pd(e1x, qrx));
        const __m256d qvy = _mm256_fmadd_pd(e2y, qry, _mm256_mul_pd(e1y, qrx));
        const __m256d qvz = _mm256_fmadd_pd(e2z, qry, _mm256_mul_pd(e1z, qrx));

        const __m256d c_n = _mm256_fnmadd_pd(
            area, inv_r3,
            _mm256_mul_pd(_mm256_fnmadd_pd(_mm256_set1_pd(7.5), a_inv_r2, _mm256_mul_pd(_mm256_set1_pd(1.5), q)), inv_r5));
        const __m256d c_r = _mm256_mul_pd(
            z,
            _mm256_fmadd_pd(
                _mm256_mul_pd(_mm256_set1_pd(3.0), area), inv_r5,
                _mm256_mul_pd(_mm256_fnmadd_pd(_mm256_set1_pd(7.5), q, _mm256_mul_pd(_mm256_set1_pd(52.5), a_inv_r2)), inv_r7)));
        const __m256d c_q = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(-15.0), z), inv_r7);

        gx = _mm256_mul_pd(inv_4pi, _mm256_fmadd_pd(qvx, c_q, _mm256_fmadd_pd(rx, c_r, _mm256_mul_pd(nx, c_n))));
        gy = _mm256_mul_pd(inv_4pi, _mm256_fmadd_pd(qvy, c_q, _mm256_fmadd_pd(ry, c_r, _mm256_mul_pd(ny, c_n))));
        gz = _mm256_mul_pd(inv_4pi, _mm256_fmadd_pd(qvz, c_q, _mm256_fmadd_pd(rz, c_r, _mm256_mul_pd(nz, c_n))));
    } else {
        const __m256d scale = _mm256_mul_pd(_mm256_set1_pd(-tenuon::core::Math<double>::inv_4pi()), _mm256_mul_pd(area, inv_r3));
        const __m256d f = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(-3.0), z), inv_r2);
        gx = _mm256_mul_pd(scale, _mm256_fmadd_pd(rx, f, nx));
        gy = _mm256_mul_pd(scale, _mm256_fmadd_pd(ry, f, ny));
        gz = _mm256_mul_pd(scale, _mm256_fmadd_pd(rz, f, nz));
    }
}

inline void avx2_near_single_grad_4(
    const double* tx4, const double* ty4, const double* tz4,
    __m256d tx, __m256d ty, __m256d tz,
    const Polygon3DElement<double>& poly,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    int skip_mask,
    __m256d& gx, __m256d& gy, __m256d& gz) noexcept {
    const __m256d rel_x = _mm256_sub_pd(tx, _mm256_set1_pd(poly.origin.x));
    const __m256d rel_y = _mm256_sub_pd(ty, _mm256_set1_pd(poly.origin.y));
    const __m256d rel_z = _mm256_sub_pd(tz, _mm256_set1_pd(poly.origin.z));

    const __m256d e1x = _mm256_set1_pd(poly.e1.x);
    const __m256d e1y = _mm256_set1_pd(poly.e1.y);
    const __m256d e1z = _mm256_set1_pd(poly.e1.z);
    const __m256d e2x = _mm256_set1_pd(poly.e2.x);
    const __m256d e2y = _mm256_set1_pd(poly.e2.y);
    const __m256d e2z = _mm256_set1_pd(poly.e2.z);
    const __m256d nx = _mm256_set1_pd(poly.normal.x);
    const __m256d ny = _mm256_set1_pd(poly.normal.y);
    const __m256d nz = _mm256_set1_pd(poly.normal.z);

    const __m256d x_loc = _mm256_fmadd_pd(rel_z, e1z, _mm256_fmadd_pd(rel_y, e1y, _mm256_mul_pd(rel_x, e1x)));
    const __m256d y_loc = _mm256_fmadd_pd(rel_z, e2z, _mm256_fmadd_pd(rel_y, e2y, _mm256_mul_pd(rel_x, e2x)));
    const __m256d z_loc = _mm256_fmadd_pd(rel_z, nz, _mm256_fmadd_pd(rel_y, ny, _mm256_mul_pd(rel_x, nx)));

    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const int plane_mask = _mm256_movemask_pd(
        _mm256_cmp_pd(_mm256_andnot_pd(sign_mask, z_loc), _mm256_set1_pd(poly.plane_tol), _CMP_LE_OQ));
    const int active_mask = (~skip_mask) & 0xF;
    if ((plane_mask & active_mask) == active_mask) {
        alignas(32) double ax[4] = {0.0, 0.0, 0.0, 0.0};
        alignas(32) double ay[4] = {0.0, 0.0, 0.0, 0.0};
        alignas(32) double az[4] = {0.0, 0.0, 0.0, 0.0};
        for (int lane = 0; lane < 4; ++lane) {
            if ((active_mask >> lane) & 1) {
                const auto v = eval_laplace_polygon_single_grad<double>(
                    {tx4[lane], ty4[lane], tz4[lane]}, poly, plane_limit, far_field_ratio, far_mode);
                ax[lane] = v.x;
                ay[lane] = v.y;
                az[lane] = v.z;
            }
        }
        gx = _mm256_load_pd(ax);
        gy = _mm256_load_pd(ay);
        gz = _mm256_load_pd(az);
        return;
    }

    const __m256d z2 = _mm256_mul_pd(z_loc, z_loc);
    const __m256d dx0 = _mm256_sub_pd(x_loc, _mm256_set1_pd(poly.x_loc[0]));
    const __m256d dy0 = _mm256_sub_pd(y_loc, _mm256_set1_pd(poly.y_loc[0]));
    const __m256d dx1 = _mm256_sub_pd(x_loc, _mm256_set1_pd(poly.x_loc[1]));
    const __m256d dy1 = _mm256_sub_pd(y_loc, _mm256_set1_pd(poly.y_loc[1]));
    const __m256d dx2 = _mm256_sub_pd(x_loc, _mm256_set1_pd(poly.x_loc[2]));
    const __m256d dy2 = _mm256_sub_pd(y_loc, _mm256_set1_pd(poly.y_loc[2]));
    const __m256d dx3 = _mm256_sub_pd(x_loc, _mm256_set1_pd(poly.x_loc[3]));
    const __m256d dy3 = _mm256_sub_pd(y_loc, _mm256_set1_pd(poly.y_loc[3]));

    const __m256d r0 = _mm256_sqrt_pd(_mm256_fmadd_pd(dy0, dy0, _mm256_fmadd_pd(dx0, dx0, z2)));
    const __m256d r1 = _mm256_sqrt_pd(_mm256_fmadd_pd(dy1, dy1, _mm256_fmadd_pd(dx1, dx1, z2)));
    const __m256d r2 = _mm256_sqrt_pd(_mm256_fmadd_pd(dy2, dy2, _mm256_fmadd_pd(dx2, dx2, z2)));
    const __m256d r3 = _mm256_sqrt_pd(_mm256_fmadd_pd(dy3, dy3, _mm256_fmadd_pd(dx3, dx3, z2)));

    int cancel_mask = 0;
    __m256d omega_pos = avx2_tri_solid_angle_pos(
        x_loc, y_loc, z_loc, z2,
        poly.x_loc[0], poly.y_loc[0], r0,
        poly.x_loc[1], poly.y_loc[1], r1,
        poly.x_loc[2], poly.y_loc[2], r2,
        cancel_mask);
    const bool quad_second_tri =
        ((poly.edge_mask & static_cast<std::uint8_t>(1U << 2)) != 0U) &&
        ((poly.edge_mask & static_cast<std::uint8_t>(1U << 3)) != 0U);
    if (quad_second_tri) {
        omega_pos = _mm256_add_pd(
            omega_pos,
            avx2_tri_solid_angle_pos(
                x_loc, y_loc, z_loc, z2,
                poly.x_loc[0], poly.y_loc[0], r0,
                poly.x_loc[2], poly.y_loc[2], r2,
                poly.x_loc[3], poly.y_loc[3], r3,
                cancel_mask));
    }

    const __m256d zero = _mm256_setzero_pd();
    const __m256d two = _mm256_set1_pd(2.0);
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m256d inv_4pi = _mm256_set1_pd(tenuon::core::Math<double>::inv_4pi());
    const __m256d rs[4] = {r0, r1, r2, r3};
    const __m256d dxs[4] = {dx0, dx1, dx2, dx3};
    const __m256d dys[4] = {dy0, dy1, dy2, dy3};
    __m256d sum_vx = zero;
    __m256d sum_vy = zero;
    for (int k = 0; k < 4; ++k) {
        if ((poly.edge_mask & static_cast<std::uint8_t>(1U << k)) == 0U) {
            continue;
        }
        const int kn = (k + 1) & 3;
        const __m256d ax = _mm256_sub_pd(zero, dxs[k]);
        const __m256d ay = _mm256_sub_pd(zero, dys[k]);
        const __m256d bx = _mm256_sub_pd(zero, dxs[kn]);
        const __m256d by = _mm256_sub_pd(zero, dys[kn]);
        const __m256d ra = rs[k];
        const __m256d rb = rs[kn];
        const __m256d dk = _mm256_set1_pd(poly.edge_len[k]);
        const __m256d dt = _mm256_fmadd_pd(ay, by, _mm256_fmadd_pd(ax, bx, z2));
        const __m256d cr = _mm256_fmsub_pd(ax, by, _mm256_mul_pd(ay, bx));
        const __m256d rr = _mm256_mul_pd(ra, rb);
        const __m256d cross2 = _mm256_fmadd_pd(cr, cr, _mm256_mul_pd(z2, _mm256_mul_pd(dk, dk)));
        const __m256d s_pos = _mm256_add_pd(rr, dt);
        const __m256d s_neg = _mm256_div_pd(cross2, _mm256_max_pd(_mm256_sub_pd(rr, dt), eps));
        const __m256d s = _mm256_blendv_pd(s_neg, s_pos, _mm256_cmp_pd(dt, zero, _CMP_GE_OQ));
        const __m256d s_ok = _mm256_cmp_pd(s, zero, _CMP_GT_OQ);
        const __m256d s_safe = _mm256_blendv_pd(_mm256_set1_pd(1.0), s, s_ok);
        const __m256d num_log = avx2_log_pd(_mm256_add_pd(_mm256_add_pd(ra, rb), dk));
        const __m256d den_log = avx2_log_pd(_mm256_mul_pd(two, s_safe));
        const __m256d qk = _mm256_blendv_pd(zero, _mm256_fmsub_pd(two, num_log, den_log), s_ok);
        sum_vx = _mm256_fmadd_pd(_mm256_set1_pd(poly.edge_sin[k]), qk, sum_vx);
        sum_vy = _mm256_fnmadd_pd(_mm256_set1_pd(poly.edge_cos[k]), qk, sum_vy);
    }

    const __m256d gx_loc = _mm256_mul_pd(inv_4pi, sum_vx);
    const __m256d gy_loc = _mm256_mul_pd(inv_4pi, sum_vy);
    const __m256d gz_loc = _mm256_mul_pd(inv_4pi, omega_pos);
    gx = _mm256_fmadd_pd(nx, gz_loc, _mm256_fmadd_pd(e2x, gy_loc, _mm256_mul_pd(e1x, gx_loc)));
    gy = _mm256_fmadd_pd(ny, gz_loc, _mm256_fmadd_pd(e2y, gy_loc, _mm256_mul_pd(e1y, gx_loc)));
    gz = _mm256_fmadd_pd(nz, gz_loc, _mm256_fmadd_pd(e2z, gy_loc, _mm256_mul_pd(e1z, gx_loc)));

    const int fix_mask = (plane_mask | cancel_mask) & active_mask;
    if (fix_mask != 0) {
        alignas(32) double ax[4], ay[4], az[4];
        _mm256_store_pd(ax, gx);
        _mm256_store_pd(ay, gy);
        _mm256_store_pd(az, gz);
        for (int lane = 0; lane < 4; ++lane) {
            if ((fix_mask >> lane) & 1) {
                const auto v = eval_laplace_polygon_single_grad<double>(
                    {tx4[lane], ty4[lane], tz4[lane]}, poly, plane_limit, far_field_ratio, far_mode);
                ax[lane] = v.x;
                ay[lane] = v.y;
                az[lane] = v.z;
            }
        }
        gx = _mm256_load_pd(ax);
        gy = _mm256_load_pd(ay);
        gz = _mm256_load_pd(az);
    }
}

#endif  // TENUON_HAVE_AVX2_DISPATCH

}  // namespace

template <typename OutReal>
void laplace_polygon_double_sets_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    const Polygon3DView<double>* sets,
    const double* weights,
    tenuon::core::Index n_sets,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    tenuon::core::MatrixView<OutReal> out_double,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    laplace_polygon_double_sets_cpu<OutReal>(
        targets, sets, weights, n_sets, plane_limit, far_field_ratio, far_mode,
        out_double, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    validate_double_sets_args(
        targets.size, sets, n_sets, far_field_ratio,
        out_double.rows, out_double.cols, out_double.ptr == nullptr);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index np = sets[0].size;
    if (nt <= 0 || np <= 0) {
        return;
    }

    std::vector<std::vector<HotFarPoly>> hot_sets(static_cast<std::size_t>(n_sets));
    std::vector<double> ws(static_cast<std::size_t>(n_sets));
    for (tenuon::core::Index s = 0; s < n_sets; ++s) {
        hot_sets[static_cast<std::size_t>(s)] = pack_hot_far_polys(sets[s], far_field_ratio);
        ws[static_cast<std::size_t>(s)] = (weights != nullptr) ? weights[s] : 1.0;
    }

    constexpr tenuon::core::Index kMaxTargetTile = 32;
    constexpr tenuon::core::Index kSrcTile = 16;
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(np);
    const bool run_par = should_run_parallel(num_threads, total_pairs, 1024);
    const tenuon::core::Index target_tile =
        choose_simd_target_tile(nt, effective_tile_threads(num_threads), 3, 4, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;
    const bool row_major_d = (out_double.layout == tenuon::core::Layout::RowMajor);

    auto run_tile = [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * target_tile;
        const tenuon::core::Index tile_len =
            (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 4;

        alignas(32) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto p = targets.load(i_base + k);
            tx[k] = p.x;
            ty[k] = p.y;
            tz[k] = p.z;
        }

        alignas(32) OutReal d_buf[kMaxTargetTile][kSrcTile];
        alignas(32) double tmp_d[4];

        for (tenuon::core::Index j0 = 0; j0 < np; j0 += kSrcTile) {
            const tenuon::core::Index j_len = (j0 + kSrcTile <= np) ? kSrcTile : (np - j0);
            for (tenuon::core::Index jl = 0; jl < j_len; ++jl) {
                const tenuon::core::Index j = j0 + jl;
                for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                    const tenuon::core::Index k = v * 4;
                    __m256d acc = _mm256_setzero_pd();
                    __m256d dummy_s = _mm256_setzero_pd();
                    for (tenuon::core::Index s = 0; s < n_sets; ++s) {
                        __m256d pd = _mm256_setzero_pd();
                        avx2_eval_poly_4<true, false>(
                            tx + k, ty + k, tz + k,
                            sets[s].elems[j], hot_sets[static_cast<std::size_t>(s)][static_cast<std::size_t>(j)],
                            plane_limit, far_field_ratio, far_mode, pd, dummy_s);
                        acc = _mm256_fmadd_pd(_mm256_set1_pd(ws[static_cast<std::size_t>(s)]), pd, acc);
                    }
                    _mm256_store_pd(tmp_d, acc);
                    if (row_major_d) {
                        d_buf[k + 0][jl] = static_cast<OutReal>(tmp_d[0]);
                        d_buf[k + 1][jl] = static_cast<OutReal>(tmp_d[1]);
                        d_buf[k + 2][jl] = static_cast<OutReal>(tmp_d[2]);
                        d_buf[k + 3][jl] = static_cast<OutReal>(tmp_d[3]);
                    } else {
                        for (int lane = 0; lane < 4; ++lane) {
                            out_double.at(i_base + k + lane, j) = static_cast<OutReal>(tmp_d[lane]);
                        }
                    }
                }
                for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                    double acc = 0.0;
                    const tenuon::core::Vec3<double> xp{tx[k], ty[k], tz[k]};
                    for (tenuon::core::Index s = 0; s < n_sets; ++s) {
                        acc += ws[static_cast<std::size_t>(s)] *
                               eval_laplace_polygon_double_potential<double>(
                                   xp, sets[s].elems[j], plane_limit, far_field_ratio, far_mode);
                    }
                    if (row_major_d) {
                        d_buf[k][jl] = static_cast<OutReal>(acc);
                    } else {
                        out_double.at(i_base + k, j) = static_cast<OutReal>(acc);
                    }
                }
            }
            if (row_major_d) {
                const std::size_t bytes = static_cast<std::size_t>(j_len) * sizeof(OutReal);
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    std::memcpy(out_double.ptr + out_double.offset(i_base + k, j0), d_buf[k], bytes);
                }
            }
        }
    };

    run_parallel_tiles(n_tiles, run_par, num_threads, run_tile, tenuon::core::CpuSchedule::Dynamic);
#endif
}

template <typename OutReal>
void laplace_polygon_velocity_single_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    PlaneLimit plane_limit,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* out,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    laplace_polygon_velocity_single_cpu<OutReal>(
        targets, polys, plane_limit, far_field_ratio, far_mode, out, num_threads);
#else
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

    const auto hot = pack_hot_far_polys(polys, far_field_ratio);
    const bool finite_far = std::isfinite(far_field_ratio);
    const std::size_t row_stride = static_cast<std::size_t>(np) * 3U;
    constexpr tenuon::core::Index kMaxTargetTile = 32;
    constexpr tenuon::core::Index kSrcTile = 8;
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(np);
    const bool run_par = should_run_parallel(num_threads, total_pairs, 1024);
    const tenuon::core::Index target_tile =
        choose_simd_target_tile(nt, effective_tile_threads(num_threads), 3, 4, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;

    auto run_tile = [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * target_tile;
        const tenuon::core::Index tile_len =
            (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 4;

        alignas(32) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto p = targets.load(i_base + k);
            tx[k] = p.x;
            ty[k] = p.y;
            tz[k] = p.z;
        }

        alignas(32) OutReal buf[kMaxTargetTile][kSrcTile * 3];
        alignas(32) double ux[4], uy[4], uz[4];

        for (tenuon::core::Index j0 = 0; j0 < np; j0 += kSrcTile) {
            const tenuon::core::Index j_len = (j0 + kSrcTile <= np) ? kSrcTile : (np - j0);
            for (tenuon::core::Index jl = 0; jl < j_len; ++jl) {
                const tenuon::core::Index j = j0 + jl;
                const auto& poly = polys.elems[j];
                const auto& hp = hot[static_cast<std::size_t>(j)];
                const std::size_t buf_off = static_cast<std::size_t>(jl) * 3U;

                for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                    const tenuon::core::Index k = v * 4;
                    const __m256d txv = _mm256_load_pd(tx + k);
                    const __m256d tyv = _mm256_load_pd(ty + k);
                    const __m256d tzv = _mm256_load_pd(tz + k);
                    __m256d gx, gy, gz;
                    if (finite_far) {
                        const __m256d rx = _mm256_sub_pd(txv, _mm256_set1_pd(hp.fx));
                        const __m256d ry = _mm256_sub_pd(tyv, _mm256_set1_pd(hp.fy));
                        const __m256d rz = _mm256_sub_pd(tzv, _mm256_set1_pd(hp.fz));
                        const __m256d r2 = _mm256_add_pd(
                            _mm256_add_pd(_mm256_mul_pd(rx, rx), _mm256_mul_pd(ry, ry)),
                            _mm256_mul_pd(rz, rz));
                        const __m256d far_cmp = _mm256_cmp_pd(r2, _mm256_set1_pd(hp.far_thresh_sq), _CMP_GT_OQ);
                        const int far_mask = _mm256_movemask_pd(far_cmp);
                        if (far_mask == 0xF) {
                            avx2_far_single_grad_4(rx, ry, rz, r2, hp, far_mode, gx, gy, gz);
                        } else if (far_mask == 0x0) {
                            avx2_near_single_grad_4(
                                tx + k, ty + k, tz + k, txv, tyv, tzv,
                                poly, plane_limit, far_field_ratio, far_mode, 0, gx, gy, gz);
                        } else {
                            __m256d fgx, fgy, fgz, ngx, ngy, ngz;
                            avx2_far_single_grad_4(rx, ry, rz, r2, hp, far_mode, fgx, fgy, fgz);
                            avx2_near_single_grad_4(
                                tx + k, ty + k, tz + k, txv, tyv, tzv,
                                poly, plane_limit, far_field_ratio, far_mode, far_mask, ngx, ngy, ngz);
                            gx = _mm256_blendv_pd(ngx, fgx, far_cmp);
                            gy = _mm256_blendv_pd(ngy, fgy, far_cmp);
                            gz = _mm256_blendv_pd(ngz, fgz, far_cmp);
                        }
                    } else {
                        avx2_near_single_grad_4(
                            tx + k, ty + k, tz + k, txv, tyv, tzv,
                            poly, plane_limit, far_field_ratio, far_mode, 0, gx, gy, gz);
                    }
                    _mm256_store_pd(ux, gx);
                    _mm256_store_pd(uy, gy);
                    _mm256_store_pd(uz, gz);
                    for (int lane = 0; lane < 4; ++lane) {
                        OutReal* dst = buf[k + lane] + buf_off;
                        dst[0] = static_cast<OutReal>(ux[lane]);
                        dst[1] = static_cast<OutReal>(uy[lane]);
                        dst[2] = static_cast<OutReal>(uz[lane]);
                    }
                }
                for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                    const auto vv = eval_laplace_polygon_single_grad<double>(
                        {tx[k], ty[k], tz[k]}, poly, plane_limit, far_field_ratio, far_mode);
                    OutReal* dst = buf[k] + buf_off;
                    dst[0] = static_cast<OutReal>(vv.x);
                    dst[1] = static_cast<OutReal>(vv.y);
                    dst[2] = static_cast<OutReal>(vv.z);
                }
            }
            const std::size_t j_bytes = static_cast<std::size_t>(j_len) * 3U * sizeof(OutReal);
            const std::size_t j_col_off = static_cast<std::size_t>(j0) * 3U;
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                std::memcpy(
                    out + static_cast<std::size_t>(i_base + k) * row_stride + j_col_off,
                    buf[k], j_bytes);
            }
        }
    };

    run_parallel_tiles(n_tiles, run_par, num_threads, run_tile, tenuon::core::CpuSchedule::Dynamic);
#endif
}

#if TENUON_HAVE_AVX2_DISPATCH
inline void avx2_near_double_grad_cutoff_4(
    __m256d txv,
    __m256d tyv,
    __m256d tzv,
    const Polygon3DElement<double>& poly,
    __m256d& out_vx,
    __m256d& out_vy,
    __m256d& out_vz) noexcept {
    using M = tenuon::core::Math<double>;
    const __m256d zero = _mm256_setzero_pd();
    const __m256d eps = _mm256_set1_pd(M::eps_floor());
    const __m256d inv_4pi = _mm256_set1_pd(M::inv_4pi());
    const double tol_s = poly.segment_tol;
    const double rc2_s = tol_s * tol_s;
    const __m256d tol = _mm256_set1_pd(tol_s);

    const std::uint8_t mask = poly.edge_mask;
    __m256d rx[4], ry[4], rz[4], rn[4];
    for (int m = 0; m < 4; ++m) {
        const int prev = (m + 3) & 3;
        const bool used = (((mask >> m) | (mask >> prev)) & 1U) != 0U;
        if (used) {
            rx[m] = _mm256_sub_pd(txv, _mm256_set1_pd(poly.corners_proj[m].x));
            ry[m] = _mm256_sub_pd(tyv, _mm256_set1_pd(poly.corners_proj[m].y));
            rz[m] = _mm256_sub_pd(tzv, _mm256_set1_pd(poly.corners_proj[m].z));
            const __m256d r2 = _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(rx[m], rx[m]), _mm256_mul_pd(ry[m], ry[m])),
                _mm256_mul_pd(rz[m], rz[m]));
            rn[m] = _mm256_sqrt_pd(r2);
        } else {
            rx[m] = zero;
            ry[m] = zero;
            rz[m] = zero;
            rn[m] = zero;
        }
    }

    __m256d vx = zero;
    __m256d vy = zero;
    __m256d vz = zero;
    for (int k = 0; k < 4; ++k) {
        if ((mask & static_cast<std::uint8_t>(1U << k)) == 0U) {
            continue;
        }
        const int kn = (k + 1) & 3;
        const __m256d r1x = rx[k], r1y = ry[k], r1z = rz[k], n1 = rn[k];
        const __m256d r2x = rx[kn], r2y = ry[kn], r2z = rz[kn], n2 = rn[kn];

        const double dx0 = poly.corners_proj[kn].x - poly.corners_proj[k].x;
        const double dy0 = poly.corners_proj[kn].y - poly.corners_proj[k].y;
        const double dz0 = poly.corners_proj[kn].z - poly.corners_proj[k].z;
        const __m256d r0x = _mm256_set1_pd(dx0);
        const __m256d r0y = _mm256_set1_pd(dy0);
        const __m256d r0z = _mm256_set1_pd(dz0);
        // Compute r0 x (n1 <= n2 ? r1 : r2) to avoid cancellation when r1 and r2 are nearly parallel.
        const __m256d use_r1 = _mm256_cmp_pd(n1, n2, _CMP_LE_OQ);
        const __m256d rsx = _mm256_blendv_pd(r2x, r1x, use_r1);
        const __m256d rsy = _mm256_blendv_pd(r2y, r1y, use_r1);
        const __m256d rsz = _mm256_blendv_pd(r2z, r1z, use_r1);
        const __m256d cx = _mm256_sub_pd(_mm256_mul_pd(r0y, rsz), _mm256_mul_pd(r0z, rsy));
        const __m256d cy = _mm256_sub_pd(_mm256_mul_pd(r0z, rsx), _mm256_mul_pd(r0x, rsz));
        const __m256d cz = _mm256_sub_pd(_mm256_mul_pd(r0x, rsy), _mm256_mul_pd(r0y, rsx));
        const __m256d cr2 = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(cx, cx), _mm256_mul_pd(cy, cy)),
            _mm256_mul_pd(cz, cz));
        const __m256d dt = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(r1x, r2x), _mm256_mul_pd(r1y, r2y)),
            _mm256_mul_pd(r1z, r2z));
        const __m256d nn = _mm256_mul_pd(n1, n2);

        const __m256d cutoff_cr2 = _mm256_set1_pd(rc2_s * (dx0 * dx0 + dy0 * dy0 + dz0 * dz0));

        const __m256d dt_nonneg = _mm256_cmp_pd(dt, zero, _CMP_GE_OQ);
        const __m256d den_pos = _mm256_add_pd(nn, dt);
        const __m256d den_neg = _mm256_div_pd(cr2, _mm256_max_pd(_mm256_sub_pd(nn, dt), eps));
        const __m256d den = _mm256_blendv_pd(den_neg, den_pos, dt_nonneg);
        const __m256d denom = _mm256_mul_pd(nn, den);

        const __m256d dt_neg = _mm256_cmp_pd(dt, zero, _CMP_LT_OQ);
        const __m256d near_seg = _mm256_and_pd(dt_neg, _mm256_cmp_pd(cr2, cutoff_cr2, _CMP_LE_OQ));
        const __m256d valid_n1 = _mm256_cmp_pd(n1, tol, _CMP_GT_OQ);
        const __m256d valid_n2 = _mm256_cmp_pd(n2, tol, _CMP_GT_OQ);
        const __m256d valid_d = _mm256_cmp_pd(denom, eps, _CMP_GT_OQ);
        const __m256d valid = _mm256_andnot_pd(
            near_seg, _mm256_and_pd(_mm256_and_pd(valid_n1, valid_n2), valid_d));

        const __m256d safe_denom = _mm256_max_pd(denom, eps);
        const __m256d raw_k = _mm256_div_pd(_mm256_mul_pd(inv_4pi, _mm256_add_pd(n1, n2)), safe_denom);
        const __m256d finite_k = _mm256_cmp_pd(_mm256_sub_pd(raw_k, raw_k), zero, _CMP_EQ_OQ);
        const __m256d k_fac = _mm256_and_pd(_mm256_and_pd(valid, finite_k), raw_k);

        vx = _mm256_add_pd(vx, _mm256_mul_pd(cx, k_fac));
        vy = _mm256_add_pd(vy, _mm256_mul_pd(cy, k_fac));
        vz = _mm256_add_pd(vz, _mm256_mul_pd(cz, k_fac));
    }
    out_vx = vx;
    out_vy = vy;
    out_vz = vz;
}
#endif

template <typename OutReal>
void laplace_polygon_velocity_double_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    Polygon3DView<double> polys,
    double reg_radius,
    double far_field_ratio,
    FarFieldMode far_mode,
    OutReal* out,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    laplace_polygon_velocity_double_cpu<OutReal>(
        targets, polys, reg_radius, far_field_ratio, far_mode, out, num_threads);
#else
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

    const auto hot = pack_hot_far_polys(polys, far_field_ratio);
    const bool finite_far = std::isfinite(far_field_ratio);
    const bool use_cutoff = (reg_radius <= 0.0);
    const std::size_t row_stride = static_cast<std::size_t>(np) * 3U;
    constexpr tenuon::core::Index kMaxTargetTile = 32;
    constexpr tenuon::core::Index kSrcTile = 16;
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(np);
    const bool run_par = should_run_parallel(num_threads, total_pairs, 1024);
    const tenuon::core::Index target_tile =
        choose_simd_target_tile(nt, effective_tile_threads(num_threads), 3, 4, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;

    auto run_tile = [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * target_tile;
        const tenuon::core::Index tile_len =
            (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 4;

        alignas(32) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto p = targets.load(i_base + k);
            tx[k] = p.x;
            ty[k] = p.y;
            tz[k] = p.z;
        }

        alignas(32) OutReal buf[kMaxTargetTile][kSrcTile * 3];
        alignas(32) double ux[4], uy[4], uz[4];

        for (tenuon::core::Index j0 = 0; j0 < np; j0 += kSrcTile) {
            const tenuon::core::Index j_len = (j0 + kSrcTile <= np) ? kSrcTile : (np - j0);
            for (tenuon::core::Index jl = 0; jl < j_len; ++jl) {
                const tenuon::core::Index j = j0 + jl;
                const auto& poly = polys.elems[j];
                const auto& hp = hot[static_cast<std::size_t>(j)];
                const std::size_t buf_off = static_cast<std::size_t>(jl) * 3U;

                for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                    const tenuon::core::Index k = v * 4;
                    const __m256d txv = _mm256_load_pd(tx + k);
                    const __m256d tyv = _mm256_load_pd(ty + k);
                    const __m256d tzv = _mm256_load_pd(tz + k);
                    int far_mask = 0;
                    int near_mask = 0xF;
                    __m256d far_cmp = _mm256_setzero_pd();
                    __m256d gx = _mm256_setzero_pd();
                    __m256d gy = _mm256_setzero_pd();
                    __m256d gz = _mm256_setzero_pd();
                    if (finite_far) {
                        const __m256d rx = _mm256_sub_pd(txv, _mm256_set1_pd(hp.fx));
                        const __m256d ry = _mm256_sub_pd(tyv, _mm256_set1_pd(hp.fy));
                        const __m256d rz = _mm256_sub_pd(tzv, _mm256_set1_pd(hp.fz));
                        const __m256d r2 = _mm256_add_pd(
                            _mm256_add_pd(_mm256_mul_pd(rx, rx), _mm256_mul_pd(ry, ry)),
                            _mm256_mul_pd(rz, rz));
                        far_cmp = _mm256_cmp_pd(r2, _mm256_set1_pd(hp.far_thresh_sq), _CMP_GT_OQ);
                        far_mask = _mm256_movemask_pd(far_cmp);
                        if (far_mask != 0) {
                            avx2_far_double_grad_4(rx, ry, rz, r2, hp, far_mode, gx, gy, gz);
                        }
                        near_mask = (~far_mask) & 0xF;
                    }
                    if (near_mask != 0 && use_cutoff) {
                        __m256d nx = _mm256_setzero_pd();
                        __m256d ny = _mm256_setzero_pd();
                        __m256d nz = _mm256_setzero_pd();
                        avx2_near_double_grad_cutoff_4(txv, tyv, tzv, poly, nx, ny, nz);
                        if (far_mask == 0) {
                            gx = nx;
                            gy = ny;
                            gz = nz;
                        } else {
                            gx = _mm256_blendv_pd(nx, gx, far_cmp);
                            gy = _mm256_blendv_pd(ny, gy, far_cmp);
                            gz = _mm256_blendv_pd(nz, gz, far_cmp);
                        }
                    }
                    _mm256_store_pd(ux, gx);
                    _mm256_store_pd(uy, gy);
                    _mm256_store_pd(uz, gz);
                    if (near_mask != 0 && !use_cutoff) {
                        for (int lane = 0; lane < 4; ++lane) {
                            if ((near_mask >> lane) & 1) {
                                const auto vv = eval_laplace_polygon_double_grad<double>(
                                    {tx[k + lane], ty[k + lane], tz[k + lane]},
                                    poly, reg_radius, far_field_ratio, far_mode);
                                ux[lane] = vv.x;
                                uy[lane] = vv.y;
                                uz[lane] = vv.z;
                            }
                        }
                    }
                    for (int lane = 0; lane < 4; ++lane) {
                        OutReal* dst = buf[k + lane] + buf_off;
                        dst[0] = static_cast<OutReal>(ux[lane]);
                        dst[1] = static_cast<OutReal>(uy[lane]);
                        dst[2] = static_cast<OutReal>(uz[lane]);
                    }
                }
                for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                    const auto vv = eval_laplace_polygon_double_grad<double>(
                        {tx[k], ty[k], tz[k]}, poly, reg_radius, far_field_ratio, far_mode);
                    OutReal* dst = buf[k] + buf_off;
                    dst[0] = static_cast<OutReal>(vv.x);
                    dst[1] = static_cast<OutReal>(vv.y);
                    dst[2] = static_cast<OutReal>(vv.z);
                }
            }
            const std::size_t j_bytes = static_cast<std::size_t>(j_len) * 3U * sizeof(OutReal);
            const std::size_t j_col_off = static_cast<std::size_t>(j0) * 3U;
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                std::memcpy(
                    out + static_cast<std::size_t>(i_base + k) * row_stride + j_col_off,
                    buf[k], j_bytes);
            }
        }
    };

    run_parallel_tiles(n_tiles, run_par, num_threads, run_tile, tenuon::core::CpuSchedule::Dynamic);
#endif
}

template void laplace_polygon_double_sets_cpu_avx2<float>(
    tenuon::core::ConstVec3AoS<double>, const Polygon3DView<double>*, const double*,
    tenuon::core::Index, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<float>, int);
template void laplace_polygon_double_sets_cpu_avx2<double>(
    tenuon::core::ConstVec3AoS<double>, const Polygon3DView<double>*, const double*,
    tenuon::core::Index, PlaneLimit, double, FarFieldMode,
    tenuon::core::MatrixView<double>, int);

template void laplace_polygon_velocity_single_cpu_avx2<float>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, PlaneLimit, double, FarFieldMode,
    float*, int);
template void laplace_polygon_velocity_single_cpu_avx2<double>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, PlaneLimit, double, FarFieldMode,
    double*, int);

template void laplace_polygon_velocity_double_cpu_avx2<float>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, double, double, FarFieldMode,
    float*, int);
template void laplace_polygon_velocity_double_cpu_avx2<double>(
    tenuon::core::ConstVec3AoS<double>, Polygon3DView<double>, double, double, FarFieldMode,
    double*, int);

}  // namespace tenuon::ops::detail
