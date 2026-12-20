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
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index np = polys.size;
    if (nt <= 0 || np <= 0) {
        return;
    }

    const auto hot = pack_hot_far_polys(polys, far_field_ratio);
    constexpr tenuon::core::Index kMaxTargetTile = 32;
    constexpr tenuon::core::Index kSrcTile = 16;
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(np);
    const bool run_par = should_run_parallel(num_threads, total_pairs, 1024);
    const tenuon::core::Index target_tile =
        choose_simd_target_tile(nt, effective_tile_threads(num_threads), 3, 4, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;
    const bool row_major_d = (out_double.layout == tenuon::core::Layout::RowMajor);
    const bool row_major_s = (out_single.layout == tenuon::core::Layout::RowMajor);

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
        alignas(32) OutReal s_buf[kMaxTargetTile][kSrcTile];
        alignas(32) double tmp_d[4];
        alignas(32) double tmp_s[4];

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
                    avx2_eval_poly_4<true, true>(
                        tx + k, ty + k, tz + k, poly, hp,
                        plane_limit, far_field_ratio, far_mode, pd, ps);
                    _mm256_store_pd(tmp_d, pd);
                    _mm256_store_pd(tmp_s, ps);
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
                for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                    double phi_d = 0.0;
                    double phi_s = 0.0;
                    eval_laplace_polygon_potentials<double>(
                        {tx[k], ty[k], tz[k]}, poly, plane_limit, far_field_ratio, far_mode, phi_d, phi_s);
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
                }
            }
            const std::size_t bytes = static_cast<std::size_t>(j_len) * sizeof(OutReal);
            if (row_major_d) {
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    std::memcpy(out_double.ptr + out_double.offset(i_base + k, j0), d_buf[k], bytes);
                }
            }
            if (row_major_s) {
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    std::memcpy(out_single.ptr + out_single.offset(i_base + k, j0), s_buf[k], bytes);
                }
            }
        }
    };

    run_parallel_tiles(n_tiles, run_par, num_threads, run_tile, tenuon::core::CpuSchedule::Dynamic);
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

}  // namespace tenuon::ops::detail
