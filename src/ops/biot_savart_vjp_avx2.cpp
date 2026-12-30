// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/biot_savart_vjp_avx2.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#ifndef TENUON_HAVE_AVX2_DISPATCH
#define TENUON_HAVE_AVX2_DISPATCH 0
#endif

#if TENUON_HAVE_AVX2_DISPATCH
#include <immintrin.h>
#endif

namespace tenuon::ops::detail {

namespace {

#if TENUON_HAVE_AVX2_DISPATCH

TENUON_FORCEINLINE __m256d avx2_dot3(
    __m256d ax, __m256d ay, __m256d az,
    __m256d bx, __m256d by, __m256d bz) noexcept {
    return _mm256_fmadd_pd(az, bz, _mm256_fmadd_pd(ay, by, _mm256_mul_pd(ax, bx)));
}

TENUON_FORCEINLINE void avx2_cross3(
    __m256d ax, __m256d ay, __m256d az,
    __m256d bx, __m256d by, __m256d bz,
    __m256d& cx, __m256d& cy, __m256d& cz) noexcept {
    cx = _mm256_fmsub_pd(ay, bz, _mm256_mul_pd(az, by));
    cy = _mm256_fmsub_pd(az, bx, _mm256_mul_pd(ax, bz));
    cz = _mm256_fmsub_pd(ax, by, _mm256_mul_pd(ay, bx));
}

TENUON_FORCEINLINE double hsum4_ordered(__m256d v) noexcept {
    alignas(32) double t[4];
    _mm256_store_pd(t, v);
    return ((t[0] + t[1]) + t[2]) + t[3];
}

TENUON_FORCEINLINE void add_vec3_4_ordered(
    double* dst, __m256d vx, __m256d vy, __m256d vz) noexcept {
    dst[0] += hsum4_ordered(vx);
    dst[1] += hsum4_ordered(vy);
    dst[2] += hsum4_ordered(vz);
}

/// Compact 4-wide AVX2+FMA3 FiniteScully segment forward velocity.
inline void avx2_seg_fwd_4(
    __m256d px, __m256d py, __m256d pz,
    tenuon::core::Vec3<double> a,
    tenuon::core::Vec3<double> b,
    __m256d rc2,
    __m256d& vx, __m256d& vy, __m256d& vz) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d floor_v = _mm256_set1_pd(vjp_floor<double>());
    const __m256d inv_4pi = _mm256_set1_pd(tenuon::core::Math<double>::inv_4pi());

    const __m256d r1x = _mm256_sub_pd(px, _mm256_set1_pd(a.x));
    const __m256d r1y = _mm256_sub_pd(py, _mm256_set1_pd(a.y));
    const __m256d r1z = _mm256_sub_pd(pz, _mm256_set1_pd(a.z));
    const __m256d r2x = _mm256_sub_pd(px, _mm256_set1_pd(b.x));
    const __m256d r2y = _mm256_sub_pd(py, _mm256_set1_pd(b.y));
    const __m256d r2z = _mm256_sub_pd(pz, _mm256_set1_pd(b.z));
    const __m256d r0x = _mm256_set1_pd(b.x - a.x);
    const __m256d r0y = _mm256_set1_pd(b.y - a.y);
    const __m256d r0z = _mm256_set1_pd(b.z - a.z);
    const __m256d r0sq = _mm256_set1_pd(
        (b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y) + (b.z - a.z) * (b.z - a.z));

    const __m256d d1 = _mm256_add_pd(avx2_dot3(r1x, r1y, r1z, r1x, r1y, r1z), floor_v);
    const __m256d d2 = _mm256_add_pd(avx2_dot3(r2x, r2y, r2z, r2x, r2y, r2z), floor_v);
    const __m256d use_r1 = _mm256_cmp_pd(d1, d2, _CMP_LE_OQ);
    const __m256d rsx = _mm256_blendv_pd(r2x, r1x, use_r1);
    const __m256d rsy = _mm256_blendv_pd(r2y, r1y, use_r1);
    const __m256d rsz = _mm256_blendv_pd(r2z, r1z, use_r1);
    __m256d cx, cy, cz;
    avx2_cross3(r0x, r0y, r0z, rsx, rsy, rsz, cx, cy, cz);
    const __m256d n1 = _mm256_sqrt_pd(d1);
    const __m256d n2 = _mm256_sqrt_pd(d2);
    const __m256d n12 = _mm256_mul_pd(n1, n2);
    const __m256d dot12 = avx2_dot3(r1x, r1y, r1z, r2x, r2y, r2z);
    const __m256d e = _mm256_add_pd(n12, dot12);
    const __m256d sum_n = _mm256_add_pd(n1, n2);
    const __m256d before = _mm256_cmp_pd(avx2_dot3(r0x, r0y, r0z, r1x, r1y, r1z), zero, _CMP_LT_OQ);
    const __m256d after = _mm256_cmp_pd(avx2_dot3(r0x, r0y, r0z, r2x, r2y, r2z), zero, _CMP_GT_OQ);
    const __m256d out_m = _mm256_or_pd(before, after);
    const int out_bits = _mm256_movemask_pd(out_m);

    __m256d k_out = zero;
    if (out_bits != 0) {
        const __m256d dd = _mm256_blendv_pd(d2, d1, before);
        const __m256d ok = _mm256_and_pd(out_m, _mm256_cmp_pd(e, floor_v, _CMP_GT_OQ));
        const __m256d den = _mm256_blendv_pd(one, _mm256_mul_pd(n12, e), ok);
        k_out = _mm256_and_pd(
            ok,
            _mm256_mul_pd(inv_4pi, _mm256_mul_pd(_mm256_div_pd(sum_n, den), _mm256_div_pd(dd, _mm256_add_pd(dd, rc2)))));
    }
    __m256d k_in = zero;
    if (out_bits != 0xF) {
        const __m256d cr2 = avx2_dot3(cx, cy, cz, cx, cy, cz);
        const __m256d denom = _mm256_fmadd_pd(rc2, r0sq, cr2);
        const __m256d ok = _mm256_cmp_pd(denom, floor_v, _CMP_GT_OQ);
        const __m256d safe_d = _mm256_blendv_pd(one, denom, ok);
        const __m256d pos = _mm256_cmp_pd(dot12, zero, _CMP_GT_OQ);
        const int pos_bits = _mm256_movemask_pd(pos);
        __m256d proj;
        if (pos_bits == 0xF) {
            proj = _mm256_div_pd(_mm256_mul_pd(cr2, sum_n), _mm256_mul_pd(n12, e));
        } else {
            const __m256d inv_n1 = _mm256_div_pd(one, n1);
            const __m256d inv_n2 = _mm256_div_pd(one, n2);
            const __m256d p_dir = avx2_dot3(
                r0x, r0y, r0z,
                _mm256_fmsub_pd(r1x, inv_n1, _mm256_mul_pd(r2x, inv_n2)),
                _mm256_fmsub_pd(r1y, inv_n1, _mm256_mul_pd(r2y, inv_n2)),
                _mm256_fmsub_pd(r1z, inv_n1, _mm256_mul_pd(r2z, inv_n2)));
            if (pos_bits == 0) {
                proj = p_dir;
            } else {
                const __m256d safe_e = _mm256_blendv_pd(one, _mm256_mul_pd(n12, e), pos);
                const __m256d p_os = _mm256_div_pd(_mm256_mul_pd(cr2, sum_n), safe_e);
                proj = _mm256_blendv_pd(p_dir, p_os, pos);
            }
        }
        k_in = _mm256_and_pd(ok, _mm256_mul_pd(inv_4pi, _mm256_div_pd(proj, safe_d)));
    }
    const __m256d k = (out_bits == 0) ? k_in : ((out_bits == 0xF) ? k_out : _mm256_blendv_pd(k_in, k_out, out_m));
    vx = _mm256_mul_pd(cx, k);
    vy = _mm256_mul_pd(cy, k);
    vz = _mm256_mul_pd(cz, k);
}

/// Compact 4-wide AVX2+FMA3 FiniteScully semi-infinite ray forward velocity.
inline void avx2_ray_fwd_4(
    __m256d px, __m256d py, __m256d pz,
    tenuon::core::Vec3<double> a,
    tenuon::core::Vec3<double> d,
    __m256d rc2,
    __m256d& vx, __m256d& vy, __m256d& vz) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d floor_v = _mm256_set1_pd(vjp_floor<double>());
    const __m256d inv_4pi = _mm256_set1_pd(tenuon::core::Math<double>::inv_4pi());

    const __m256d rx = _mm256_sub_pd(px, _mm256_set1_pd(a.x));
    const __m256d ry = _mm256_sub_pd(py, _mm256_set1_pd(a.y));
    const __m256d rz = _mm256_sub_pd(pz, _mm256_set1_pd(a.z));
    const __m256d dx = _mm256_set1_pd(d.x);
    const __m256d dy = _mm256_set1_pd(d.y);
    const __m256d dz = _mm256_set1_pd(d.z);

    __m256d cx, cy, cz;
    avx2_cross3(dx, dy, dz, rx, ry, rz, cx, cy, cz);
    const __m256d d2 = _mm256_add_pd(avx2_dot3(rx, ry, rz, rx, ry, rz), floor_v);
    const __m256d rn = _mm256_sqrt_pd(d2);
    const __m256d dr = avx2_dot3(dx, dy, dz, rx, ry, rz);
    const __m256d beh = _mm256_cmp_pd(dr, zero, _CMP_LT_OQ);
    const int beh_bits = _mm256_movemask_pd(beh);

    __m256d k_out = zero;
    if (beh_bits != 0) {
        const __m256d e = _mm256_mul_pd(rn, _mm256_sub_pd(rn, dr));
        const __m256d ok = _mm256_and_pd(beh, _mm256_cmp_pd(e, floor_v, _CMP_GT_OQ));
        const __m256d safe_e = _mm256_blendv_pd(one, e, ok);
        k_out = _mm256_and_pd(
            ok,
            _mm256_mul_pd(_mm256_div_pd(inv_4pi, safe_e), _mm256_div_pd(d2, _mm256_add_pd(d2, rc2))));
    }
    __m256d k_in = zero;
    if (beh_bits != 0xF) {
        const __m256d cr2 = avx2_dot3(cx, cy, cz, cx, cy, cz);
        const __m256d denom = _mm256_add_pd(cr2, rc2);
        const __m256d ok = _mm256_cmp_pd(denom, floor_v, _CMP_GT_OQ);
        const __m256d safe_d = _mm256_blendv_pd(one, denom, ok);
        k_in = _mm256_and_pd(
            ok,
            _mm256_mul_pd(inv_4pi, _mm256_div_pd(_mm256_add_pd(one, _mm256_div_pd(dr, rn)), safe_d)));
    }
    const __m256d k = (beh_bits == 0) ? k_in : ((beh_bits == 0xF) ? k_out : _mm256_blendv_pd(k_in, k_out, beh));
    vx = _mm256_mul_pd(cx, k);
    vy = _mm256_mul_pd(cy, k);
    vz = _mm256_mul_pd(cz, k);
}

/// Compact 4-wide AVX2+FMA3 FiniteScully segment forward + reverse VJP.
inline void avx2_seg_vjp_4(
    __m256d px, __m256d py, __m256d pz,
    tenuon::core::Vec3<double> a,
    tenuon::core::Vec3<double> b,
    __m256d rc2,
    __m256d ux, __m256d uy, __m256d uz,
    __m256d& vx, __m256d& vy, __m256d& vz,
    __m256d& gPx, __m256d& gPy, __m256d& gPz,
    __m256d& gAx, __m256d& gAy, __m256d& gAz,
    __m256d& gBx, __m256d& gBy, __m256d& gBz,
    __m256d& grc2) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d two = _mm256_set1_pd(2.0);
    const __m256d floor_v = _mm256_set1_pd(vjp_floor<double>());
    const __m256d inv_4pi = _mm256_set1_pd(tenuon::core::Math<double>::inv_4pi());

    const __m256d r1x = _mm256_sub_pd(px, _mm256_set1_pd(a.x));
    const __m256d r1y = _mm256_sub_pd(py, _mm256_set1_pd(a.y));
    const __m256d r1z = _mm256_sub_pd(pz, _mm256_set1_pd(a.z));
    const __m256d r2x = _mm256_sub_pd(px, _mm256_set1_pd(b.x));
    const __m256d r2y = _mm256_sub_pd(py, _mm256_set1_pd(b.y));
    const __m256d r2z = _mm256_sub_pd(pz, _mm256_set1_pd(b.z));
    const __m256d r0x = _mm256_set1_pd(b.x - a.x);
    const __m256d r0y = _mm256_set1_pd(b.y - a.y);
    const __m256d r0z = _mm256_set1_pd(b.z - a.z);
    const __m256d r0sq = _mm256_set1_pd(
        (b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y) + (b.z - a.z) * (b.z - a.z));

    const __m256d d1 = _mm256_add_pd(avx2_dot3(r1x, r1y, r1z, r1x, r1y, r1z), floor_v);
    const __m256d d2 = _mm256_add_pd(avx2_dot3(r2x, r2y, r2z, r2x, r2y, r2z), floor_v);
    const __m256d use_r1 = _mm256_cmp_pd(d1, d2, _CMP_LE_OQ);
    const __m256d rsx = _mm256_blendv_pd(r2x, r1x, use_r1);
    const __m256d rsy = _mm256_blendv_pd(r2y, r1y, use_r1);
    const __m256d rsz = _mm256_blendv_pd(r2z, r1z, use_r1);
    __m256d cx, cy, cz;
    avx2_cross3(r0x, r0y, r0z, rsx, rsy, rsz, cx, cy, cz);
    const __m256d n1 = _mm256_sqrt_pd(d1);
    const __m256d n2 = _mm256_sqrt_pd(d2);
    const __m256d inv_n1 = _mm256_div_pd(one, n1);
    const __m256d inv_n2 = _mm256_div_pd(one, n2);
    const __m256d n12 = _mm256_mul_pd(n1, n2);
    const __m256d dot12 = avx2_dot3(r1x, r1y, r1z, r2x, r2y, r2z);
    const __m256d e = _mm256_add_pd(n12, dot12);
    const __m256d sum_n = _mm256_add_pd(n1, n2);
    const __m256d before = _mm256_cmp_pd(avx2_dot3(r0x, r0y, r0z, r1x, r1y, r1z), zero, _CMP_LT_OQ);
    const __m256d after = _mm256_cmp_pd(avx2_dot3(r0x, r0y, r0z, r2x, r2y, r2z), zero, _CMP_GT_OQ);
    const __m256d out_m = _mm256_or_pd(before, after);
    const int out_bits = _mm256_movemask_pd(out_m);

    const __m256d gk = avx2_dot3(ux, uy, uz, cx, cy, cz);
    __m256d k = zero, gcr2 = zero, gn1 = zero, gn2 = zero, gdot12 = zero, gD2 = zero;
    __m256d gr0x = zero, gr0y = zero, gr0z = zero;
    __m256d gr1x = zero, gr1y = zero, gr1z = zero;
    __m256d gr2x = zero, gr2y = zero, gr2z = zero;

    if (out_bits != 0) {
        const __m256d dd = _mm256_blendv_pd(d2, d1, before);
        const __m256d ok = _mm256_and_pd(out_m, _mm256_cmp_pd(e, floor_v, _CMP_GT_OQ));
        const __m256d inv_den = _mm256_and_pd(ok, _mm256_div_pd(one, _mm256_blendv_pd(one, _mm256_mul_pd(n12, e), ok)));
        const __m256d q = _mm256_div_pd(one, _mm256_add_pd(dd, rc2));
        const __m256d F = _mm256_mul_pd(dd, q);
        const __m256d ko = _mm256_mul_pd(inv_4pi, _mm256_mul_pd(_mm256_mul_pd(sum_n, inv_den), F));
        const __m256d gko = _mm256_and_pd(ok, gk);
        const __m256d gsum = _mm256_mul_pd(_mm256_mul_pd(gko, inv_4pi), _mm256_mul_pd(F, inv_den));
        const __m256d gG = _mm256_mul_pd(_mm256_sub_pd(zero, _mm256_mul_pd(gko, ko)), inv_den);
        const __m256d gn12 = _mm256_mul_pd(gG, _mm256_add_pd(e, n12));
        const __m256d gF = _mm256_mul_pd(_mm256_mul_pd(gko, inv_4pi), _mm256_mul_pd(sum_n, inv_den));
        k = ko;
        gdot12 = _mm256_mul_pd(gG, n12);
        gn1 = _mm256_fmadd_pd(gn12, n2, gsum);
        gn2 = _mm256_fmadd_pd(gn12, n1, gsum);
        gD2 = _mm256_mul_pd(gF, _mm256_mul_pd(_mm256_mul_pd(rc2, q), q));
        grc2 = _mm256_fnmadd_pd(gF, _mm256_mul_pd(F, q), grc2);
    }

    if (out_bits != 0xF) {
        const __m256d in_m = _mm256_andnot_pd(out_m, _mm256_cmp_pd(zero, zero, _CMP_EQ_OQ));
        const __m256d cr2 = avx2_dot3(cx, cy, cz, cx, cy, cz);
        const __m256d denom = _mm256_fmadd_pd(rc2, r0sq, cr2);
        const __m256d ok = _mm256_and_pd(in_m, _mm256_cmp_pd(denom, floor_v, _CMP_GT_OQ));
        const __m256d inv_d = _mm256_and_pd(ok, _mm256_div_pd(one, _mm256_blendv_pd(one, denom, ok)));
        const __m256d gki = _mm256_and_pd(ok, gk);
        const __m256d gproj = _mm256_mul_pd(_mm256_mul_pd(gki, inv_4pi), inv_d);
        const __m256d pos = _mm256_and_pd(ok, _mm256_cmp_pd(dot12, zero, _CMP_GT_OQ));
        const int pos_bits = _mm256_movemask_pd(pos);

        __m256d proj = zero, ki = zero, gden = zero, gr0sq = zero;
        if (pos_bits != 0) {
            const __m256d inv_G = _mm256_and_pd(pos, _mm256_div_pd(one, _mm256_blendv_pd(one, _mm256_mul_pd(n12, e), pos)));
            const __m256d pr_o = _mm256_mul_pd(_mm256_mul_pd(cr2, sum_n), inv_G);
            const __m256d ki_o = _mm256_mul_pd(inv_4pi, _mm256_mul_pd(pr_o, inv_d));
            const __m256d gpo = _mm256_and_pd(pos, gproj);
            const __m256d gsum = _mm256_mul_pd(gpo, _mm256_mul_pd(cr2, inv_G));
            const __m256d gG = _mm256_mul_pd(_mm256_sub_pd(zero, _mm256_mul_pd(gpo, pr_o)), inv_G);
            const __m256d gn12 = _mm256_mul_pd(gG, _mm256_add_pd(e, n12));
            gcr2 = _mm256_fmadd_pd(gpo, _mm256_mul_pd(sum_n, inv_G), gcr2);
            gdot12 = _mm256_fmadd_pd(gG, n12, gdot12);
            gn1 = _mm256_add_pd(gn1, _mm256_fmadd_pd(gn12, n2, gsum));
            gn2 = _mm256_add_pd(gn2, _mm256_fmadd_pd(gn12, n1, gsum));
            proj = _mm256_blendv_pd(proj, pr_o, pos);
            ki = _mm256_blendv_pd(ki, ki_o, pos);
        }
        const __m256d dir_m = _mm256_andnot_pd(pos, ok);
        if (_mm256_movemask_pd(dir_m) != 0) {
            const __m256d t1x = _mm256_mul_pd(r1x, inv_n1);
            const __m256d t1y = _mm256_mul_pd(r1y, inv_n1);
            const __m256d t1z = _mm256_mul_pd(r1z, inv_n1);
            const __m256d t2x = _mm256_mul_pd(r2x, inv_n2);
            const __m256d t2y = _mm256_mul_pd(r2y, inv_n2);
            const __m256d t2z = _mm256_mul_pd(r2z, inv_n2);
            const __m256d pr_d = avx2_dot3(r0x, r0y, r0z, _mm256_sub_pd(t1x, t2x), _mm256_sub_pd(t1y, t2y), _mm256_sub_pd(t1z, t2z));
            const __m256d ki_d = _mm256_mul_pd(inv_4pi, _mm256_mul_pd(pr_d, inv_d));
            const __m256d gpi = _mm256_and_pd(dir_m, gproj);
            const __m256d gt1x = _mm256_mul_pd(gpi, r0x);
            const __m256d gt1y = _mm256_mul_pd(gpi, r0y);
            const __m256d gt1z = _mm256_mul_pd(gpi, r0z);
            gr0x = _mm256_fmadd_pd(gpi, _mm256_sub_pd(t1x, t2x), gr0x);
            gr0y = _mm256_fmadd_pd(gpi, _mm256_sub_pd(t1y, t2y), gr0y);
            gr0z = _mm256_fmadd_pd(gpi, _mm256_sub_pd(t1z, t2z), gr0z);
            gr1x = _mm256_fmadd_pd(gt1x, inv_n1, gr1x);
            gr1y = _mm256_fmadd_pd(gt1y, inv_n1, gr1y);
            gr1z = _mm256_fmadd_pd(gt1z, inv_n1, gr1z);
            gr2x = _mm256_fnmadd_pd(gt1x, inv_n2, gr2x);
            gr2y = _mm256_fnmadd_pd(gt1y, inv_n2, gr2y);
            gr2z = _mm256_fnmadd_pd(gt1z, inv_n2, gr2z);
            gn1 = _mm256_fnmadd_pd(avx2_dot3(gt1x, gt1y, gt1z, t1x, t1y, t1z), inv_n1, gn1);
            gn2 = _mm256_fmadd_pd(avx2_dot3(gt1x, gt1y, gt1z, t2x, t2y, t2z), inv_n2, gn2);
            proj = _mm256_blendv_pd(proj, pr_d, dir_m);
            ki = _mm256_blendv_pd(ki, ki_d, dir_m);
        }
        (void)proj;
        gden = _mm256_mul_pd(_mm256_sub_pd(zero, _mm256_mul_pd(gki, ki)), inv_d);
        gcr2 = _mm256_add_pd(gcr2, gden);
        grc2 = _mm256_fmadd_pd(gden, r0sq, grc2);
        gr0sq = _mm256_mul_pd(gden, rc2);
        const __m256d t_r0 = _mm256_mul_pd(two, gr0sq);
        gr0x = _mm256_fmadd_pd(t_r0, r0x, gr0x);
        gr0y = _mm256_fmadd_pd(t_r0, r0y, gr0y);
        gr0z = _mm256_fmadd_pd(t_r0, r0z, gr0z);
        k = _mm256_blendv_pd(k, ki, in_m);
    }

    const __m256d s1 = _mm256_fmadd_pd(gn1, inv_n1, _mm256_and_pd(before, _mm256_mul_pd(two, gD2)));
    const __m256d after_only = _mm256_andnot_pd(before, out_m);
    const __m256d s2 = _mm256_fmadd_pd(gn2, inv_n2, _mm256_and_pd(after_only, _mm256_mul_pd(two, gD2)));
    gr1x = _mm256_fmadd_pd(r1x, s1, _mm256_fmadd_pd(r2x, gdot12, gr1x));
    gr1y = _mm256_fmadd_pd(r1y, s1, _mm256_fmadd_pd(r2y, gdot12, gr1y));
    gr1z = _mm256_fmadd_pd(r1z, s1, _mm256_fmadd_pd(r2z, gdot12, gr1z));
    gr2x = _mm256_fmadd_pd(r2x, s2, _mm256_fmadd_pd(r1x, gdot12, gr2x));
    gr2y = _mm256_fmadd_pd(r2y, s2, _mm256_fmadd_pd(r1y, gdot12, gr2y));
    gr2z = _mm256_fmadd_pd(r2z, s2, _mm256_fmadd_pd(r1z, gdot12, gr2z));

    const __m256d t_gc = _mm256_mul_pd(two, gcr2);
    const __m256d gcx = _mm256_fmadd_pd(t_gc, cx, _mm256_mul_pd(k, ux));
    const __m256d gcy = _mm256_fmadd_pd(t_gc, cy, _mm256_mul_pd(k, uy));
    const __m256d gcz = _mm256_fmadd_pd(t_gc, cz, _mm256_mul_pd(k, uz));
    __m256d cr0x, cr0y, cr0z, crsx, crsy, crsz;
    avx2_cross3(rsx, rsy, rsz, gcx, gcy, gcz, cr0x, cr0y, cr0z);
    avx2_cross3(gcx, gcy, gcz, r0x, r0y, r0z, crsx, crsy, crsz);
    gr0x = _mm256_add_pd(gr0x, cr0x); gr0y = _mm256_add_pd(gr0y, cr0y); gr0z = _mm256_add_pd(gr0z, cr0z);
    gr1x = _mm256_add_pd(gr1x, _mm256_and_pd(use_r1, crsx));
    gr1y = _mm256_add_pd(gr1y, _mm256_and_pd(use_r1, crsy));
    gr1z = _mm256_add_pd(gr1z, _mm256_and_pd(use_r1, crsz));
    gr2x = _mm256_add_pd(gr2x, _mm256_andnot_pd(use_r1, crsx));
    gr2y = _mm256_add_pd(gr2y, _mm256_andnot_pd(use_r1, crsy));
    gr2z = _mm256_add_pd(gr2z, _mm256_andnot_pd(use_r1, crsz));

    gPx = _mm256_add_pd(gPx, _mm256_add_pd(gr1x, gr2x));
    gPy = _mm256_add_pd(gPy, _mm256_add_pd(gr1y, gr2y));
    gPz = _mm256_add_pd(gPz, _mm256_add_pd(gr1z, gr2z));
    gAx = _mm256_sub_pd(gAx, _mm256_add_pd(gr1x, gr0x));
    gAy = _mm256_sub_pd(gAy, _mm256_add_pd(gr1y, gr0y));
    gAz = _mm256_sub_pd(gAz, _mm256_add_pd(gr1z, gr0z));
    gBx = _mm256_add_pd(gBx, _mm256_sub_pd(gr0x, gr2x));
    gBy = _mm256_add_pd(gBy, _mm256_sub_pd(gr0y, gr2y));
    gBz = _mm256_add_pd(gBz, _mm256_sub_pd(gr0z, gr2z));

    vx = _mm256_mul_pd(cx, k);
    vy = _mm256_mul_pd(cy, k);
    vz = _mm256_mul_pd(cz, k);
}

/// Compact 4-wide AVX2+FMA3 FiniteScully semi-infinite ray forward + reverse VJP.
inline void avx2_ray_vjp_4(
    __m256d px, __m256d py, __m256d pz,
    tenuon::core::Vec3<double> a,
    tenuon::core::Vec3<double> d,
    __m256d rc2,
    __m256d ux, __m256d uy, __m256d uz,
    __m256d& vx, __m256d& vy, __m256d& vz,
    __m256d& gPx, __m256d& gPy, __m256d& gPz,
    __m256d& gAx, __m256d& gAy, __m256d& gAz,
    __m256d& gDx, __m256d& gDy, __m256d& gDz,
    __m256d& grc2) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d two = _mm256_set1_pd(2.0);
    const __m256d floor_v = _mm256_set1_pd(vjp_floor<double>());
    const __m256d inv_4pi = _mm256_set1_pd(tenuon::core::Math<double>::inv_4pi());

    const __m256d rx = _mm256_sub_pd(px, _mm256_set1_pd(a.x));
    const __m256d ry = _mm256_sub_pd(py, _mm256_set1_pd(a.y));
    const __m256d rz = _mm256_sub_pd(pz, _mm256_set1_pd(a.z));
    const __m256d dx = _mm256_set1_pd(d.x);
    const __m256d dy = _mm256_set1_pd(d.y);
    const __m256d dz = _mm256_set1_pd(d.z);

    __m256d cx, cy, cz;
    avx2_cross3(dx, dy, dz, rx, ry, rz, cx, cy, cz);
    const __m256d d2 = _mm256_add_pd(avx2_dot3(rx, ry, rz, rx, ry, rz), floor_v);
    const __m256d rn = _mm256_sqrt_pd(d2);
    const __m256d inv_rn = _mm256_div_pd(one, rn);
    const __m256d dr = avx2_dot3(dx, dy, dz, rx, ry, rz);
    const __m256d beh = _mm256_cmp_pd(dr, zero, _CMP_LT_OQ);
    const int beh_bits = _mm256_movemask_pd(beh);

    const __m256d gk = avx2_dot3(ux, uy, uz, cx, cy, cz);
    __m256d k = zero, gcr2 = zero, gdr = zero, grn = zero, gD2 = zero;

    if (beh_bits != 0) {
        const __m256d e = _mm256_mul_pd(rn, _mm256_sub_pd(rn, dr));
        const __m256d ok = _mm256_and_pd(beh, _mm256_cmp_pd(e, floor_v, _CMP_GT_OQ));
        const __m256d inv_e = _mm256_and_pd(ok, _mm256_div_pd(one, _mm256_blendv_pd(one, e, ok)));
        const __m256d q = _mm256_div_pd(one, _mm256_add_pd(d2, rc2));
        const __m256d F = _mm256_mul_pd(d2, q);
        const __m256d kb = _mm256_mul_pd(inv_4pi, _mm256_mul_pd(inv_e, F));
        const __m256d gkb = _mm256_and_pd(ok, gk);
        const __m256d gE = _mm256_mul_pd(_mm256_sub_pd(zero, _mm256_mul_pd(gkb, kb)), inv_e);
        const __m256d gF = _mm256_mul_pd(_mm256_mul_pd(gkb, inv_4pi), inv_e);
        grn = _mm256_mul_pd(gE, _mm256_fmsub_pd(two, rn, dr));
        gdr = _mm256_mul_pd(_mm256_sub_pd(zero, gE), rn);
        gD2 = _mm256_mul_pd(gF, _mm256_mul_pd(_mm256_mul_pd(rc2, q), q));
        grc2 = _mm256_fnmadd_pd(gF, _mm256_mul_pd(F, q), grc2);
        k = kb;
    }

    if (beh_bits != 0xF) {
        const __m256d fr = _mm256_andnot_pd(beh, _mm256_cmp_pd(zero, zero, _CMP_EQ_OQ));
        const __m256d cr2 = avx2_dot3(cx, cy, cz, cx, cy, cz);
        const __m256d denom = _mm256_add_pd(cr2, rc2);
        const __m256d ok = _mm256_and_pd(fr, _mm256_cmp_pd(denom, floor_v, _CMP_GT_OQ));
        const __m256d inv_d = _mm256_and_pd(ok, _mm256_div_pd(one, _mm256_blendv_pd(one, denom, ok)));
        const __m256d kf = _mm256_mul_pd(inv_4pi, _mm256_mul_pd(_mm256_fmadd_pd(dr, inv_rn, one), inv_d));
        const __m256d gkf = _mm256_and_pd(ok, gk);
        const __m256d goc = _mm256_mul_pd(_mm256_mul_pd(gkf, inv_4pi), inv_d);
        const __m256d gden = _mm256_mul_pd(_mm256_sub_pd(zero, _mm256_mul_pd(gkf, kf)), inv_d);
        gcr2 = _mm256_add_pd(gcr2, gden);
        grc2 = _mm256_add_pd(grc2, gden);
        gdr = _mm256_fmadd_pd(goc, inv_rn, gdr);
        grn = _mm256_fnmadd_pd(_mm256_mul_pd(goc, dr), _mm256_mul_pd(inv_rn, inv_rn), grn);
        k = _mm256_blendv_pd(k, kf, fr);
    }

    const __m256d t_gc = _mm256_mul_pd(two, gcr2);
    const __m256d gcx = _mm256_fmadd_pd(t_gc, cx, _mm256_mul_pd(k, ux));
    const __m256d gcy = _mm256_fmadd_pd(t_gc, cy, _mm256_mul_pd(k, uy));
    const __m256d gcz = _mm256_fmadd_pd(t_gc, cz, _mm256_mul_pd(k, uz));
    const __m256d rs = _mm256_fmadd_pd(grn, inv_rn, _mm256_mul_pd(two, gD2));
    __m256d gx_cd, gy_cd, gz_cd, dx_rg, dy_rg, dz_rg;
    avx2_cross3(gcx, gcy, gcz, dx, dy, dz, gx_cd, gy_cd, gz_cd);
    avx2_cross3(rx, ry, rz, gcx, gcy, gcz, dx_rg, dy_rg, dz_rg);
    const __m256d grx = _mm256_add_pd(_mm256_fmadd_pd(rs, rx, _mm256_mul_pd(gdr, dx)), gx_cd);
    const __m256d gry = _mm256_add_pd(_mm256_fmadd_pd(rs, ry, _mm256_mul_pd(gdr, dy)), gy_cd);
    const __m256d grz = _mm256_add_pd(_mm256_fmadd_pd(rs, rz, _mm256_mul_pd(gdr, dz)), gz_cd);

    gPx = _mm256_add_pd(gPx, grx); gPy = _mm256_add_pd(gPy, gry); gPz = _mm256_add_pd(gPz, grz);
    gAx = _mm256_sub_pd(gAx, grx); gAy = _mm256_sub_pd(gAy, gry); gAz = _mm256_sub_pd(gAz, grz);
    gDx = _mm256_add_pd(gDx, _mm256_fmadd_pd(gdr, rx, dx_rg));
    gDy = _mm256_add_pd(gDy, _mm256_fmadd_pd(gdr, ry, dy_rg));
    gDz = _mm256_add_pd(gDz, _mm256_fmadd_pd(gdr, rz, dz_rg));

    vx = _mm256_mul_pd(cx, k);
    vy = _mm256_mul_pd(cy, k);
    vz = _mm256_mul_pd(cz, k);
}

TENUON_FORCEINLINE __m256d mask_cmp_neq_4(const std::int64_t a[4], std::int64_t b) noexcept {
    alignas(32) std::uint64_t m[4] = {
        (a[0] != b) ? ~0ULL : 0ULL,
        (a[1] != b) ? ~0ULL : 0ULL,
        (a[2] != b) ? ~0ULL : 0ULL,
        (a[3] != b) ? ~0ULL : 0ULL,
    };
    return _mm256_castsi256_pd(_mm256_load_si256(reinterpret_cast<const __m256i*>(m)));
}

#endif  // TENUON_HAVE_AVX2_DISPATCH

}  // namespace

void biot_savart_open_polyline_masked_forward_cpu_avx2(
    MaskedTargetView<double> targets,
    MaskedPolylineView<double> sources,
    tenuon::core::Index n_cols,
    bool matrix_mode,
    double* TENUON_RESTRICT out_matrix,
    double* TENUON_RESTRICT out_eval,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    biot_savart_open_polyline_masked_forward_cpu<double>(
        targets, sources, n_cols, matrix_mode, out_matrix, out_eval, num_threads);
#else
    if (sources.size <= 0 || targets.size <= 0) {
        biot_savart_open_polyline_masked_forward_cpu<double>(
            targets, sources, n_cols, matrix_mode, out_matrix, out_eval, num_threads);
        return;
    }
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const bool use_cross = targets.use_cross_group && targets.has_group() &&
                           sources.has_group() && targets.target_rc2 != nullptr;
    const bool has_nodes = sources.has_nodes();
    const bool has_chain = sources.has_chain();
    const std::size_t row_stride = matrix_mode ? static_cast<std::size_t>(n_cols) : 3U;
    double* dst = matrix_mode ? out_matrix : out_eval;
    const tenuon::core::Index n_quads = (nt + 3) / 4;
    const std::int64_t total_pairs = static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ns);
    const bool run_par = (num_threads != 1) && (total_pairs >= 1024) && (n_quads >= 2);
    const tenuon::core::CpuSchedule sched = (total_pairs < 131072)
        ? tenuon::core::CpuSchedule::Dynamic
        : tenuon::core::CpuSchedule::Static;

    auto run_quad = [&](tenuon::core::Index q_idx) {
        const tenuon::core::Index i_base = q_idx * 4;
        const tenuon::core::Index q_len = (i_base + 4 <= nt) ? 4 : (nt - i_base);
        if (q_len < 4) {
            for (tenuon::core::Index k = 0; k < q_len; ++k) {
                eval_masked_forward_row<double>(
                    i_base + k, targets, sources, matrix_mode, n_cols,
                    dst + static_cast<std::size_t>(i_base + k) * row_stride);
            }
            return;
        }
        alignas(32) double pxa[4], pya[4], pza[4], xxa[4], xya[4], xza[4], trc[4];
        std::int64_t tg[4], own[4], edge[4];
        for (int l = 0; l < 4; ++l) {
            const auto p = targets.load_pos(i_base + l);
            const auto xv = targets.load_vec(i_base + l);
            pxa[l] = p.x; pya[l] = p.y; pza[l] = p.z;
            xxa[l] = xv.x; xya[l] = xv.y; xza[l] = xv.z;
            trc[l] = use_cross ? targets.target_rc2[i_base + l] : 0.0;
            tg[l] = use_cross ? targets.load_group(i_base + l) : 0;
            own[l] = targets.load_id(i_base + l);
            edge[l] = targets.load_edge(i_base + l);
        }
        const __m256d px = _mm256_load_pd(pxa), py = _mm256_load_pd(pya), pz = _mm256_load_pd(pza);
        const __m256d xx = _mm256_load_pd(xxa), xy = _mm256_load_pd(xya), xz = _mm256_load_pd(xza);
        const __m256d t_rc2 = _mm256_load_pd(trc);
        const __m256d zero = _mm256_setzero_pd();
        if (matrix_mode) {
            for (int l = 0; l < 4; ++l) {
                std::memset(dst + static_cast<std::size_t>(i_base + l) * row_stride, 0,
                            static_cast<std::size_t>(n_cols) * sizeof(double));
            }
        }
        __m256d ax = zero, ay = zero, az = zero;
        __m256d nside_x = zero, nside_y = zero, nside_z = zero;
        alignas(32) double tmp[4];

        for (tenuon::core::Index step = 0; step < ns; ++step) {
            const tenuon::core::Index j = has_chain ? (ns - 1 - step) : step;
            const __m256d base_rc2 = _mm256_set1_pd(sources.src_rc2[j]);
            const __m256d rc2 = use_cross
                ? _mm256_add_pd(base_rc2, _mm256_and_pd(mask_cmp_neq_4(tg, sources.load_group(j)), t_rc2))
                : base_rc2;
            const auto a = sources.load_vec3(sources.seg_a, j);
            const auto b = sources.load_vec3(sources.seg_b, j);
            const auto at = sources.load_vec3(sources.end_a, j);
            const auto bt = sources.load_vec3(sources.end_b, j);
            const auto d = sources.load_vec3(sources.ray_dir, j);
            const bool is_node = has_nodes && sources.load_has_node(j);
            const auto ak = is_node ? sources.load_vec3(sources.node_a, j) : at;
            const auto bk = is_node ? sources.load_vec3(sources.node_b, j) : bt;

            __m256d vsx = zero, vsy = zero, vsz = zero, tx, ty, tz;
            const __m256d kla = mask_cmp_neq_4(edge, sources.load_edge_a(j));
            if (_mm256_movemask_pd(kla) != 0) {
                avx2_seg_fwd_4(px, py, pz, ak, a, rc2, tx, ty, tz);
                vsx = _mm256_add_pd(vsx, _mm256_and_pd(kla, tx));
                vsy = _mm256_add_pd(vsy, _mm256_and_pd(kla, ty));
                vsz = _mm256_add_pd(vsz, _mm256_and_pd(kla, tz));
            }
            const __m256d klb = mask_cmp_neq_4(edge, sources.load_edge_b(j));
            if (_mm256_movemask_pd(klb) != 0) {
                avx2_seg_fwd_4(px, py, pz, b, bk, rc2, tx, ty, tz);
                vsx = _mm256_add_pd(vsx, _mm256_and_pd(klb, tx));
                vsy = _mm256_add_pd(vsy, _mm256_and_pd(klb, ty));
                vsz = _mm256_add_pd(vsz, _mm256_and_pd(klb, tz));
            }
            if (is_node) {
                const auto ae = has_chain ? sources.load_vec3(sources.chain_end_a, j) : at;
                const auto be = has_chain ? sources.load_vec3(sources.chain_end_b, j) : bt;
                const __m256d kka = mask_cmp_neq_4(edge, sources.load_edge_ka(j));
                if (_mm256_movemask_pd(kka) != 0) {
                    avx2_seg_fwd_4(px, py, pz, ae, ak, rc2, tx, ty, tz);
                    vsx = _mm256_add_pd(vsx, _mm256_and_pd(kka, tx));
                    vsy = _mm256_add_pd(vsy, _mm256_and_pd(kka, ty));
                    vsz = _mm256_add_pd(vsz, _mm256_and_pd(kka, tz));
                }
                const __m256d kkb = mask_cmp_neq_4(edge, sources.load_edge_kb(j));
                if (_mm256_movemask_pd(kkb) != 0) {
                    avx2_seg_fwd_4(px, py, pz, bk, be, rc2, tx, ty, tz);
                    vsx = _mm256_add_pd(vsx, _mm256_and_pd(kkb, tx));
                    vsy = _mm256_add_pd(vsy, _mm256_and_pd(kkb, ty));
                    vsz = _mm256_add_pd(vsz, _mm256_and_pd(kkb, tz));
                }
            }
            if (has_chain) {
                if (sources.load_chain_next(j)) {
                    vsx = _mm256_add_pd(vsx, nside_x);
                    vsy = _mm256_add_pd(vsy, nside_y);
                    vsz = _mm256_add_pd(vsz, nside_z);
                }
                nside_x = vsx;
                nside_y = vsy;
                nside_z = vsz;
            }
            __m256d vx = vsx, vy = vsy, vz = vsz;
            const __m256d kb = mask_cmp_neq_4(own, sources.load_id(j));
            if (_mm256_movemask_pd(kb) != 0) {
                avx2_seg_fwd_4(px, py, pz, a, b, rc2, tx, ty, tz);
                vx = _mm256_add_pd(vx, _mm256_and_pd(kb, tx));
                vy = _mm256_add_pd(vy, _mm256_and_pd(kb, ty));
                vz = _mm256_add_pd(vz, _mm256_and_pd(kb, tz));
            }
            avx2_ray_fwd_4(px, py, pz, bt, d, rc2, tx, ty, tz);
            vx = _mm256_add_pd(vx, tx); vy = _mm256_add_pd(vy, ty); vz = _mm256_add_pd(vz, tz);
            avx2_ray_fwd_4(px, py, pz, at, d, rc2, tx, ty, tz);
            vx = _mm256_sub_pd(vx, tx); vy = _mm256_sub_pd(vy, ty); vz = _mm256_sub_pd(vz, tz);

            const __m256d wv = _mm256_set1_pd((sources.weight != nullptr) ? sources.weight[j] : 1.0);
            if (matrix_mode) {
                const __m256d val = _mm256_mul_pd(avx2_dot3(vx, vy, vz, xx, xy, xz), wv);
                _mm256_store_pd(tmp, val);
                const tenuon::core::Index col = sources.load_col(j);
                for (int l = 0; l < 4; ++l) {
                    dst[static_cast<std::size_t>(i_base + l) * row_stride + static_cast<std::size_t>(col)] += tmp[l];
                }
            } else {
                ax = _mm256_fmadd_pd(vx, wv, ax);
                ay = _mm256_fmadd_pd(vy, wv, ay);
                az = _mm256_fmadd_pd(vz, wv, az);
            }
        }
        if (!matrix_mode) {
            alignas(32) double ux[4], uy[4], uz[4];
            _mm256_store_pd(ux, ax); _mm256_store_pd(uy, ay); _mm256_store_pd(uz, az);
            for (int l = 0; l < 4; ++l) {
                double* row = dst + static_cast<std::size_t>(i_base + l) * 3U;
                row[0] = ux[l]; row[1] = uy[l]; row[2] = uz[l];
            }
        }
    };

    if (run_par) {
        tenuon::core::parallel_for(n_quads, num_threads, run_quad, sched);
    } else {
        for (tenuon::core::Index q = 0; q < n_quads; ++q) {
            run_quad(q);
        }
    }
#endif
}

void biot_savart_open_polyline_vjp_cpu_avx2(
    MaskedTargetView<double> targets,
    MaskedPolylineView<double> sources,
    const double* TENUON_RESTRICT adj_matrix,
    tenuon::core::Index n_cols,
    bool has_adj_matrix,
    PolylineVjpOut<double> out,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    biot_savart_open_polyline_vjp_cpu<double>(
        targets, sources, adj_matrix, n_cols, has_adj_matrix, out, num_threads);
#else
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    const bool has_nodes = sources.has_nodes();
    const bool has_chain = sources.has_chain();
    if (nt <= 0 || ns <= 0) {
        biot_savart_open_polyline_vjp_cpu<double>(
            targets, sources, adj_matrix, n_cols, has_adj_matrix, out, num_threads);
        return;
    }
    tenuon::core::validate_num_threads(num_threads);

    const bool use_cross = targets.use_cross_group && targets.has_group() &&
                           sources.has_group() && targets.target_rc2 != nullptr;
    const tenuon::core::Index nb = vjp_row_block_count(nt);
    const std::size_t s_stride = vjp_src_block_stride(has_nodes, has_chain);
    const std::size_t b_stride = static_cast<std::size_t>(ns) * s_stride;
    std::vector<double> block_buf(static_cast<std::size_t>(nb) * b_stride, 0.0);

    auto run_block = [&](tenuon::core::Index b) {
        const tenuon::core::Index r0 = vjp_block_edge(b, nt, nb);
        const tenuon::core::Index r1 = vjp_block_edge(b + 1, nt, nb);
        double* blk = block_buf.data() + static_cast<std::size_t>(b) * b_stride;
        std::vector<double> side_v_buf;
        if (has_chain) {
            side_v_buf.resize(static_cast<std::size_t>(ns) * 12U);
        }
        tenuon::core::Index i = r0;
        for (; i + 4 <= r1; i += 4) {
            alignas(32) double pxa[4], pya[4], pza[4], xxa[4], xya[4], xza[4], trc[4];
            std::int64_t tg[4], own[4], edge[4];
            for (int l = 0; l < 4; ++l) {
                const auto p = targets.load_pos(i + l);
                const auto xv = targets.load_vec(i + l);
                pxa[l] = p.x; pya[l] = p.y; pza[l] = p.z;
                xxa[l] = xv.x; xya[l] = xv.y; xza[l] = xv.z;
                trc[l] = use_cross ? targets.target_rc2[i + l] : 0.0;
                tg[l] = use_cross ? targets.load_group(i + l) : 0;
                own[l] = targets.load_id(i + l);
                edge[l] = targets.load_edge(i + l);
            }
            const __m256d px = _mm256_load_pd(pxa), py = _mm256_load_pd(pya), pz = _mm256_load_pd(pza);
            const __m256d xx = _mm256_load_pd(xxa), xy = _mm256_load_pd(xya), xz = _mm256_load_pd(xza);
            const __m256d t_rc2 = _mm256_load_pd(trc);
            const __m256d zero = _mm256_setzero_pd();
            const __m256d one = _mm256_set1_pd(1.0);
            __m256d gPx = zero, gPy = zero, gPz = zero;
            __m256d gXx = zero, gXy = zero, gXz = zero;
            __m256d gtg = zero;

            if (!has_chain) {
                for (tenuon::core::Index j = 0; j < ns; ++j) {
                    const __m256d other_m = use_cross ? mask_cmp_neq_4(tg, sources.load_group(j)) : zero;
                    const __m256d rc2 = _mm256_add_pd(_mm256_set1_pd(sources.src_rc2[j]), _mm256_and_pd(other_m, t_rc2));
                    const double w_s = (sources.weight != nullptr) ? sources.weight[j] : 1.0;
                    const __m256d wv = _mm256_set1_pd(w_s);
                    __m256d wf = one;
                    if (has_adj_matrix) {
                        const std::size_t col = static_cast<std::size_t>(sources.load_col(j));
                        const std::size_t nc = static_cast<std::size_t>(n_cols);
                        wf = _mm256_set_pd(
                            adj_matrix[static_cast<std::size_t>(i + 3) * nc + col],
                            adj_matrix[static_cast<std::size_t>(i + 2) * nc + col],
                            adj_matrix[static_cast<std::size_t>(i + 1) * nc + col],
                            adj_matrix[static_cast<std::size_t>(i + 0) * nc + col]);
                    }
                    const __m256d cij = _mm256_mul_pd(wf, wv);
                    const __m256d ux = _mm256_mul_pd(xx, cij);
                    const __m256d uy = _mm256_mul_pd(xy, cij);
                    const __m256d uz = _mm256_mul_pd(xz, cij);

                    const auto a = sources.load_vec3(sources.seg_a, j);
                    const auto b_pt = sources.load_vec3(sources.seg_b, j);
                    const auto at = sources.load_vec3(sources.end_a, j);
                    const auto bt = sources.load_vec3(sources.end_b, j);
                    const auto d = sources.load_vec3(sources.ray_dir, j);
                    const bool is_node = has_nodes && sources.load_has_node(j);
                    const auto ak = is_node ? sources.load_vec3(sources.node_a, j) : at;
                    const auto bk = is_node ? sources.load_vec3(sources.node_b, j) : bt;

                    __m256d gax = zero, gay = zero, gaz = zero;
                    __m256d gbx = zero, gby = zero, gbz = zero;
                    __m256d gatx = zero, gaty = zero, gatz = zero;
                    __m256d gbtx = zero, gbty = zero, gbtz = zero;
                    __m256d gdx = zero, gdy = zero, gdz = zero;
                    __m256d gakx = zero, gaky = zero, gakz = zero;
                    __m256d gbkx = zero, gbky = zero, gbkz = zero;
                    __m256d grc2 = zero;
                    __m256d vx = zero, vy = zero, vz = zero, tx, ty, tz;

                    const __m256d kb = mask_cmp_neq_4(own, sources.load_id(j));
                    avx2_seg_vjp_4(px, py, pz, a, b_pt, rc2,
                                   _mm256_and_pd(kb, ux), _mm256_and_pd(kb, uy), _mm256_and_pd(kb, uz),
                                   tx, ty, tz, gPx, gPy, gPz, gax, gay, gaz, gbx, gby, gbz, grc2);
                    vx = _mm256_add_pd(vx, _mm256_and_pd(kb, tx));
                    vy = _mm256_add_pd(vy, _mm256_and_pd(kb, ty));
                    vz = _mm256_add_pd(vz, _mm256_and_pd(kb, tz));

                    const __m256d kla = mask_cmp_neq_4(edge, sources.load_edge_a(j));
                    if (is_node) {
                        avx2_seg_vjp_4(px, py, pz, ak, a, rc2,
                                       _mm256_and_pd(kla, ux), _mm256_and_pd(kla, uy), _mm256_and_pd(kla, uz),
                                       tx, ty, tz, gPx, gPy, gPz, gakx, gaky, gakz, gax, gay, gaz, grc2);
                    } else {
                        avx2_seg_vjp_4(px, py, pz, ak, a, rc2,
                                       _mm256_and_pd(kla, ux), _mm256_and_pd(kla, uy), _mm256_and_pd(kla, uz),
                                       tx, ty, tz, gPx, gPy, gPz, gatx, gaty, gatz, gax, gay, gaz, grc2);
                    }
                    vx = _mm256_add_pd(vx, _mm256_and_pd(kla, tx));
                    vy = _mm256_add_pd(vy, _mm256_and_pd(kla, ty));
                    vz = _mm256_add_pd(vz, _mm256_and_pd(kla, tz));

                    const __m256d klb = mask_cmp_neq_4(edge, sources.load_edge_b(j));
                    if (is_node) {
                        avx2_seg_vjp_4(px, py, pz, b_pt, bk, rc2,
                                       _mm256_and_pd(klb, ux), _mm256_and_pd(klb, uy), _mm256_and_pd(klb, uz),
                                       tx, ty, tz, gPx, gPy, gPz, gbx, gby, gbz, gbkx, gbky, gbkz, grc2);
                    } else {
                        avx2_seg_vjp_4(px, py, pz, b_pt, bk, rc2,
                                       _mm256_and_pd(klb, ux), _mm256_and_pd(klb, uy), _mm256_and_pd(klb, uz),
                                       tx, ty, tz, gPx, gPy, gPz, gbx, gby, gbz, gbtx, gbty, gbtz, grc2);
                    }
                    vx = _mm256_add_pd(vx, _mm256_and_pd(klb, tx));
                    vy = _mm256_add_pd(vy, _mm256_and_pd(klb, ty));
                    vz = _mm256_add_pd(vz, _mm256_and_pd(klb, tz));

                    if (is_node) {
                        const __m256d kka = mask_cmp_neq_4(edge, sources.load_edge_ka(j));
                        avx2_seg_vjp_4(px, py, pz, at, ak, rc2,
                                       _mm256_and_pd(kka, ux), _mm256_and_pd(kka, uy), _mm256_and_pd(kka, uz),
                                       tx, ty, tz, gPx, gPy, gPz, gatx, gaty, gatz, gakx, gaky, gakz, grc2);
                        vx = _mm256_add_pd(vx, _mm256_and_pd(kka, tx));
                        vy = _mm256_add_pd(vy, _mm256_and_pd(kka, ty));
                        vz = _mm256_add_pd(vz, _mm256_and_pd(kka, tz));

                        const __m256d kkb = mask_cmp_neq_4(edge, sources.load_edge_kb(j));
                        avx2_seg_vjp_4(px, py, pz, bk, bt, rc2,
                                       _mm256_and_pd(kkb, ux), _mm256_and_pd(kkb, uy), _mm256_and_pd(kkb, uz),
                                       tx, ty, tz, gPx, gPy, gPz, gbkx, gbky, gbkz, gbtx, gbty, gbtz, grc2);
                        vx = _mm256_add_pd(vx, _mm256_and_pd(kkb, tx));
                        vy = _mm256_add_pd(vy, _mm256_and_pd(kkb, ty));
                        vz = _mm256_add_pd(vz, _mm256_and_pd(kkb, tz));
                    }

                    avx2_ray_vjp_4(px, py, pz, bt, d, rc2, ux, uy, uz,
                                   tx, ty, tz, gPx, gPy, gPz, gbtx, gbty, gbtz, gdx, gdy, gdz, grc2);
                    vx = _mm256_add_pd(vx, tx); vy = _mm256_add_pd(vy, ty); vz = _mm256_add_pd(vz, tz);

                    avx2_ray_vjp_4(px, py, pz, at, d, rc2,
                                   _mm256_sub_pd(zero, ux), _mm256_sub_pd(zero, uy), _mm256_sub_pd(zero, uz),
                                   tx, ty, tz, gPx, gPy, gPz, gatx, gaty, gatz, gdx, gdy, gdz, grc2);
                    vx = _mm256_sub_pd(vx, tx); vy = _mm256_sub_pd(vy, ty); vz = _mm256_sub_pd(vz, tz);

                    gXx = _mm256_fmadd_pd(vx, cij, gXx);
                    gXy = _mm256_fmadd_pd(vy, cij, gXy);
                    gXz = _mm256_fmadd_pd(vz, cij, gXz);
                    if (use_cross) {
                        gtg = _mm256_add_pd(gtg, _mm256_and_pd(other_m, grc2));
                    }

                    double* slot = blk + static_cast<std::size_t>(j) * s_stride;
                    add_vec3_4_ordered(slot + 0U, gax, gay, gaz);
                    add_vec3_4_ordered(slot + 3U, gbx, gby, gbz);
                    add_vec3_4_ordered(slot + 6U, gatx, gaty, gatz);
                    add_vec3_4_ordered(slot + 9U, gbtx, gbty, gbtz);
                    add_vec3_4_ordered(slot + 12U, gdx, gdy, gdz);
                    slot[15U] += hsum4_ordered(grc2);
                    slot[16U] += hsum4_ordered(_mm256_mul_pd(wf, avx2_dot3(xx, xy, xz, vx, vy, vz)));
                    if (has_nodes) {
                        add_vec3_4_ordered(slot + 17U, gakx, gaky, gakz);
                        add_vec3_4_ordered(slot + 20U, gbkx, gbky, gbkz);
                    }
                }
            } else {
                // Single-pass AVX2 chained VJP: forward sweep computes all geometry VJPs
                // with prefix-summed u_side and caches per-source side velocities (vsx,vsy,vsz).
                __m256d prev_ux = zero, prev_uy = zero, prev_uz = zero;
                double* sv_base = side_v_buf.data();
                for (tenuon::core::Index j = 0; j < ns; ++j) {
                    const __m256d other_m = use_cross ? mask_cmp_neq_4(tg, sources.load_group(j)) : zero;
                    const __m256d rc2 = _mm256_add_pd(_mm256_set1_pd(sources.src_rc2[j]), _mm256_and_pd(other_m, t_rc2));
                    const double w_s = (sources.weight != nullptr) ? sources.weight[j] : 1.0;
                    const __m256d wv = _mm256_set1_pd(w_s);
                    __m256d wf = one;
                    if (has_adj_matrix) {
                        const std::size_t col = static_cast<std::size_t>(sources.load_col(j));
                        const std::size_t nc = static_cast<std::size_t>(n_cols);
                        wf = _mm256_set_pd(
                            adj_matrix[static_cast<std::size_t>(i + 3) * nc + col],
                            adj_matrix[static_cast<std::size_t>(i + 2) * nc + col],
                            adj_matrix[static_cast<std::size_t>(i + 1) * nc + col],
                            adj_matrix[static_cast<std::size_t>(i + 0) * nc + col]);
                    }
                    const __m256d cij = _mm256_mul_pd(wf, wv);
                    const __m256d ux = _mm256_mul_pd(xx, cij);
                    const __m256d uy = _mm256_mul_pd(xy, cij);
                    const __m256d uz = _mm256_mul_pd(xz, cij);
                    const bool cont = (j > 0) && sources.load_chain_next(j - 1);
                    const __m256d usx = cont ? _mm256_add_pd(ux, prev_ux) : ux;
                    const __m256d usy = cont ? _mm256_add_pd(uy, prev_uy) : uy;
                    const __m256d usz = cont ? _mm256_add_pd(uz, prev_uz) : uz;
                    prev_ux = usx;
                    prev_uy = usy;
                    prev_uz = usz;

                    const auto a = sources.load_vec3(sources.seg_a, j);
                    const auto b_pt = sources.load_vec3(sources.seg_b, j);
                    const auto at = sources.load_vec3(sources.end_a, j);
                    const auto bt = sources.load_vec3(sources.end_b, j);
                    const auto d = sources.load_vec3(sources.ray_dir, j);
                    const bool is_node = sources.load_has_node(j);
                    const auto ak = is_node ? sources.load_vec3(sources.node_a, j) : at;
                    const auto bk = is_node ? sources.load_vec3(sources.node_b, j) : bt;

                    __m256d gax = zero, gay = zero, gaz = zero;
                    __m256d gbx = zero, gby = zero, gbz = zero;
                    __m256d gatx = zero, gaty = zero, gatz = zero;
                    __m256d gbtx = zero, gbty = zero, gbtz = zero;
                    __m256d gdx = zero, gdy = zero, gdz = zero;
                    __m256d gakx = zero, gaky = zero, gakz = zero;
                    __m256d gbkx = zero, gbky = zero, gbkz = zero;
                    __m256d gaex = zero, gaey = zero, gaez = zero;
                    __m256d gbex = zero, gbey = zero, gbez = zero;
                    __m256d grc2 = zero;
                    __m256d vsx = zero, vsy = zero, vsz = zero;
                    __m256d vbx = zero, vby = zero, vbz = zero, tx, ty, tz;

                    const __m256d kb = mask_cmp_neq_4(own, sources.load_id(j));
                    avx2_seg_vjp_4(px, py, pz, a, b_pt, rc2,
                                   _mm256_and_pd(kb, ux), _mm256_and_pd(kb, uy), _mm256_and_pd(kb, uz),
                                   tx, ty, tz, gPx, gPy, gPz, gax, gay, gaz, gbx, gby, gbz, grc2);
                    vbx = _mm256_add_pd(vbx, _mm256_and_pd(kb, tx));
                    vby = _mm256_add_pd(vby, _mm256_and_pd(kb, ty));
                    vbz = _mm256_add_pd(vbz, _mm256_and_pd(kb, tz));

                    const __m256d kla = mask_cmp_neq_4(edge, sources.load_edge_a(j));
                    if (is_node) {
                        avx2_seg_vjp_4(px, py, pz, ak, a, rc2,
                                       _mm256_and_pd(kla, usx), _mm256_and_pd(kla, usy), _mm256_and_pd(kla, usz),
                                       tx, ty, tz, gPx, gPy, gPz, gakx, gaky, gakz, gax, gay, gaz, grc2);
                    } else {
                        avx2_seg_vjp_4(px, py, pz, ak, a, rc2,
                                       _mm256_and_pd(kla, usx), _mm256_and_pd(kla, usy), _mm256_and_pd(kla, usz),
                                       tx, ty, tz, gPx, gPy, gPz, gatx, gaty, gatz, gax, gay, gaz, grc2);
                    }
                    vsx = _mm256_add_pd(vsx, _mm256_and_pd(kla, tx));
                    vsy = _mm256_add_pd(vsy, _mm256_and_pd(kla, ty));
                    vsz = _mm256_add_pd(vsz, _mm256_and_pd(kla, tz));

                    const __m256d klb = mask_cmp_neq_4(edge, sources.load_edge_b(j));
                    if (is_node) {
                        avx2_seg_vjp_4(px, py, pz, b_pt, bk, rc2,
                                       _mm256_and_pd(klb, usx), _mm256_and_pd(klb, usy), _mm256_and_pd(klb, usz),
                                       tx, ty, tz, gPx, gPy, gPz, gbx, gby, gbz, gbkx, gbky, gbkz, grc2);
                    } else {
                        avx2_seg_vjp_4(px, py, pz, b_pt, bk, rc2,
                                       _mm256_and_pd(klb, usx), _mm256_and_pd(klb, usy), _mm256_and_pd(klb, usz),
                                       tx, ty, tz, gPx, gPy, gPz, gbx, gby, gbz, gbtx, gbty, gbtz, grc2);
                    }
                    vsx = _mm256_add_pd(vsx, _mm256_and_pd(klb, tx));
                    vsy = _mm256_add_pd(vsy, _mm256_and_pd(klb, ty));
                    vsz = _mm256_add_pd(vsz, _mm256_and_pd(klb, tz));

                    if (is_node) {
                        const auto ae = sources.load_vec3(sources.chain_end_a, j);
                        const auto be = sources.load_vec3(sources.chain_end_b, j);
                        const __m256d kka = mask_cmp_neq_4(edge, sources.load_edge_ka(j));
                        avx2_seg_vjp_4(px, py, pz, ae, ak, rc2,
                                       _mm256_and_pd(kka, usx), _mm256_and_pd(kka, usy), _mm256_and_pd(kka, usz),
                                       tx, ty, tz, gPx, gPy, gPz, gaex, gaey, gaez, gakx, gaky, gakz, grc2);
                        vsx = _mm256_add_pd(vsx, _mm256_and_pd(kka, tx));
                        vsy = _mm256_add_pd(vsy, _mm256_and_pd(kka, ty));
                        vsz = _mm256_add_pd(vsz, _mm256_and_pd(kka, tz));

                        const __m256d kkb = mask_cmp_neq_4(edge, sources.load_edge_kb(j));
                        avx2_seg_vjp_4(px, py, pz, bk, be, rc2,
                                       _mm256_and_pd(kkb, usx), _mm256_and_pd(kkb, usy), _mm256_and_pd(kkb, usz),
                                       tx, ty, tz, gPx, gPy, gPz, gbkx, gbky, gbkz, gbex, gbey, gbez, grc2);
                        vsx = _mm256_add_pd(vsx, _mm256_and_pd(kkb, tx));
                        vsy = _mm256_add_pd(vsy, _mm256_and_pd(kkb, ty));
                        vsz = _mm256_add_pd(vsz, _mm256_and_pd(kkb, tz));
                    }

                    double* sv = sv_base + static_cast<std::size_t>(j) * 12U;
                    _mm256_storeu_pd(sv + 0U, vsx);
                    _mm256_storeu_pd(sv + 4U, vsy);
                    _mm256_storeu_pd(sv + 8U, vsz);

                    avx2_ray_vjp_4(px, py, pz, bt, d, rc2, ux, uy, uz,
                                   tx, ty, tz, gPx, gPy, gPz, gbtx, gbty, gbtz, gdx, gdy, gdz, grc2);
                    vbx = _mm256_add_pd(vbx, tx); vby = _mm256_add_pd(vby, ty); vbz = _mm256_add_pd(vbz, tz);

                    avx2_ray_vjp_4(px, py, pz, at, d, rc2,
                                   _mm256_sub_pd(zero, ux), _mm256_sub_pd(zero, uy), _mm256_sub_pd(zero, uz),
                                   tx, ty, tz, gPx, gPy, gPz, gatx, gaty, gatz, gdx, gdy, gdz, grc2);
                    vbx = _mm256_sub_pd(vbx, tx); vby = _mm256_sub_pd(vby, ty); vbz = _mm256_sub_pd(vbz, tz);

                    gXx = _mm256_fmadd_pd(vbx, cij, gXx);
                    gXy = _mm256_fmadd_pd(vby, cij, gXy);
                    gXz = _mm256_fmadd_pd(vbz, cij, gXz);
                    if (use_cross) {
                        gtg = _mm256_add_pd(gtg, _mm256_and_pd(other_m, grc2));
                    }

                    double* slot = blk + static_cast<std::size_t>(j) * s_stride;
                    add_vec3_4_ordered(slot + 0U, gax, gay, gaz);
                    add_vec3_4_ordered(slot + 3U, gbx, gby, gbz);
                    add_vec3_4_ordered(slot + 6U, gatx, gaty, gatz);
                    add_vec3_4_ordered(slot + 9U, gbtx, gbty, gbtz);
                    add_vec3_4_ordered(slot + 12U, gdx, gdy, gdz);
                    slot[15U] += hsum4_ordered(grc2);
                    slot[16U] += hsum4_ordered(_mm256_mul_pd(wf, avx2_dot3(xx, xy, xz, vbx, vby, vbz)));
                    add_vec3_4_ordered(slot + 17U, gakx, gaky, gakz);
                    add_vec3_4_ordered(slot + 20U, gbkx, gbky, gbkz);
                    add_vec3_4_ordered(slot + 23U, gaex, gaey, gaez);
                    add_vec3_4_ordered(slot + 26U, gbex, gbey, gbez);
                }
                // Tiny O(ns) backward suffix sweep for side-velocity gX and g_weight (no Biot-Savart calls).
                __m256d nsx = zero, nsy = zero, nsz = zero;
                for (tenuon::core::Index step = 0; step < ns; ++step) {
                    const tenuon::core::Index j = ns - 1 - step;
                    const double* sv = sv_base + static_cast<std::size_t>(j) * 12U;
                    __m256d vsx = _mm256_loadu_pd(sv + 0U);
                    __m256d vsy = _mm256_loadu_pd(sv + 4U);
                    __m256d vsz = _mm256_loadu_pd(sv + 8U);
                    if (sources.load_chain_next(j)) {
                        vsx = _mm256_add_pd(vsx, nsx);
                        vsy = _mm256_add_pd(vsy, nsy);
                        vsz = _mm256_add_pd(vsz, nsz);
                    }
                    nsx = vsx;
                    nsy = vsy;
                    nsz = vsz;
                    const double w_s = (sources.weight != nullptr) ? sources.weight[j] : 1.0;
                    const __m256d wv = _mm256_set1_pd(w_s);
                    __m256d wf = one;
                    if (has_adj_matrix) {
                        const std::size_t col = static_cast<std::size_t>(sources.load_col(j));
                        const std::size_t nc = static_cast<std::size_t>(n_cols);
                        wf = _mm256_set_pd(
                            adj_matrix[static_cast<std::size_t>(i + 3) * nc + col],
                            adj_matrix[static_cast<std::size_t>(i + 2) * nc + col],
                            adj_matrix[static_cast<std::size_t>(i + 1) * nc + col],
                            adj_matrix[static_cast<std::size_t>(i + 0) * nc + col]);
                    }
                    const __m256d cij = _mm256_mul_pd(wf, wv);
                    gXx = _mm256_fmadd_pd(vsx, cij, gXx);
                    gXy = _mm256_fmadd_pd(vsy, cij, gXy);
                    gXz = _mm256_fmadd_pd(vsz, cij, gXz);
                    blk[static_cast<std::size_t>(j) * s_stride + 16U] +=
                        hsum4_ordered(_mm256_mul_pd(wf, avx2_dot3(xx, xy, xz, vsx, vsy, vsz)));
                }
            }

            alignas(32) double tpx[4], tpy[4], tpz[4], txx[4], txy[4], txz[4], ttg[4];
            _mm256_store_pd(tpx, gPx); _mm256_store_pd(tpy, gPy); _mm256_store_pd(tpz, gPz);
            _mm256_store_pd(txx, gXx); _mm256_store_pd(txy, gXy); _mm256_store_pd(txz, gXz);
            _mm256_store_pd(ttg, gtg);
            for (int l = 0; l < 4; ++l) {
                const std::size_t i3 = static_cast<std::size_t>(i + l) * 3U;
                out.g_targets[i3 + 0U] = tpx[l]; out.g_targets[i3 + 1U] = tpy[l]; out.g_targets[i3 + 2U] = tpz[l];
                out.g_vec[i3 + 0U] = txx[l];     out.g_vec[i3 + 1U] = txy[l];     out.g_vec[i3 + 2U] = txz[l];
                out.g_target_rc2[i + l] = ttg[l];
            }
        }
        for (; i < r1; ++i) {
            eval_masked_vjp_row<double>(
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
        reduce_polyline_vjp_source<double>(j, ns, nb, has_nodes, has_chain, block_buf.data(), out);
    }
#endif
}

void biot_savart_2d_proj_vjp_cpu_avx2(
    OrientedTargetView<double> targets,
    Line2DSourceView<double> sources,
    tenuon::core::Vec3<double> axis,
    TargetCoreView<double> target_core,
    const double* TENUON_RESTRICT adj_out,
    Proj2DVjpOut<double> out,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    biot_savart_2d_proj_vjp_cpu<double>(targets, sources, axis, target_core, adj_out, out, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0 || ns <= 0) {
        biot_savart_2d_proj_vjp_cpu<double>(targets, sources, axis, target_core, adj_out, out, num_threads);
        return;
    }
    const __m256d inv_2pi = _mm256_set1_pd(2.0 * tenuon::core::Math<double>::inv_4pi());
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d two = _mm256_set1_pd(2.0);
    const __m256d zero = _mm256_setzero_pd();
    const __m256d dx = _mm256_set1_pd(axis.x);
    const __m256d dy = _mm256_set1_pd(axis.y);
    const __m256d dz = _mm256_set1_pd(axis.z);
    const bool use_cross = target_core.use_cross_group &&
                           (target_core.target_group != nullptr || target_core.target_group_i64 != nullptr) &&
                           (target_core.target_rc2 != nullptr) &&
                           (sources.src_group != nullptr || sources.src_group_i64 != nullptr);
    const tenuon::core::Index nb = vjp_row_block_count(nt);
    constexpr std::size_t kSrcStride = 5U;
    const std::size_t b_stride = static_cast<std::size_t>(ns) * kSrcStride;
    std::vector<double> block_buf(static_cast<std::size_t>(nb) * b_stride, 0.0);
    std::vector<double> block_axis(static_cast<std::size_t>(nb) * 3U, 0.0);

    auto run_block = [&](tenuon::core::Index b) {
        const tenuon::core::Index r0 = vjp_block_edge(b, nt, nb);
        const tenuon::core::Index r1 = vjp_block_edge(b + 1, nt, nb);
        double* blk = block_buf.data() + static_cast<std::size_t>(b) * b_stride;
        double gdx_b = 0.0, gdy_b = 0.0, gdz_b = 0.0;
        tenuon::core::Index i = r0;
        for (; i + 4 <= r1; i += 4) {
            alignas(32) double qxa[4], qya[4], qza[4], nxa[4], nya[4], nza[4], trc[4], gwa[4];
            std::int64_t tg[4];
            for (int l = 0; l < 4; ++l) {
                const auto t = targets.load(i + l);
                qxa[l] = t.pos.x; qya[l] = t.pos.y; qza[l] = t.pos.z;
                nxa[l] = t.normal.x; nya[l] = t.normal.y; nza[l] = t.normal.z;
                trc[l] = use_cross ? target_core.target_rc2[i + l] : 0.0;
                gwa[l] = adj_out[i + l];
                tg[l] = use_cross ? load_group_id(target_core.target_group, target_core.target_group_i64, i + l) : 0;
            }
            const __m256d qx = _mm256_load_pd(qxa), qy = _mm256_load_pd(qya), qz = _mm256_load_pd(qza);
            const __m256d nx = _mm256_load_pd(nxa), ny = _mm256_load_pd(nya), nz = _mm256_load_pd(nza);
            const __m256d t_rc2 = _mm256_load_pd(trc);
            const __m256d gw = _mm256_load_pd(gwa);
            __m256d gqx = zero, gqy = zero, gqz = zero;
            __m256d gnx = zero, gny = zero, gnz = zero;
            __m256d gtg = zero;
            __m256d gdx = zero, gdy = zero, gdz = zero;

            for (tenuon::core::Index j = 0; j < ns; ++j) {
                const std::size_t j3 = static_cast<std::size_t>(j) * 3U;
                const __m256d rx = _mm256_sub_pd(qx, _mm256_set1_pd(sources.sources[j3 + 0U]));
                const __m256d ry = _mm256_sub_pd(qy, _mm256_set1_pd(sources.sources[j3 + 1U]));
                const __m256d rz = _mm256_sub_pd(qz, _mm256_set1_pd(sources.sources[j3 + 2U]));
                const __m256d gam = _mm256_set1_pd(sources.strength[j]);
                const double rc2_s = (sources.rc2_src != nullptr) ? sources.rc2_src[j] : sources.scalar_rc2;
                const __m256d other_m = use_cross
                    ? mask_cmp_neq_4(tg, load_group_id(sources.src_group, sources.src_group_i64, j))
                    : zero;
                const __m256d c2 = _mm256_add_pd(_mm256_set1_pd(rc2_s), _mm256_and_pd(other_m, t_rc2));
                const __m256d denom = _mm256_add_pd(avx2_dot3(rx, ry, rz, rx, ry, rz), c2);
                const __m256d valid_m = _mm256_cmp_pd(denom, zero, _CMP_GT_OQ);
                const __m256d rxm = _mm256_and_pd(valid_m, rx);
                const __m256d rym = _mm256_and_pd(valid_m, ry);
                const __m256d rzm = _mm256_and_pd(valid_m, rz);
                __m256d vx, vy, vz;
                avx2_cross3(dx, dy, dz, rxm, rym, rzm, vx, vy, vz);
                const __m256d inv_d = _mm256_and_pd(
                    valid_m, _mm256_div_pd(one, _mm256_blendv_pd(one, denom, valid_m)));
                const __m256d k = _mm256_and_pd(valid_m, _mm256_mul_pd(_mm256_mul_pd(inv_2pi, gam), inv_d));
                const __m256d e = avx2_dot3(vx, vy, vz, nx, ny, nz);
                const __m256d ge = _mm256_mul_pd(gw, k);
                const __m256d gk = _mm256_mul_pd(gw, e);
                const __m256d gD = _mm256_mul_pd(_mm256_sub_pd(zero, _mm256_mul_pd(gk, k)), inv_d);
                if (use_cross) {
                    gtg = _mm256_add_pd(gtg, _mm256_and_pd(other_m, gD));
                }
                gnx = _mm256_fmadd_pd(vx, ge, gnx);
                gny = _mm256_fmadd_pd(vy, ge, gny);
                gnz = _mm256_fmadd_pd(vz, ge, gnz);
                const __m256d gvx = _mm256_mul_pd(nx, ge);
                const __m256d gvy = _mm256_mul_pd(ny, ge);
                const __m256d gvz = _mm256_mul_pd(nz, ge);
                __m256d cx_gd, cy_gd, cz_gd, cx_dr, cy_dr, cz_dr;
                avx2_cross3(gvx, gvy, gvz, dx, dy, dz, cx_gd, cy_gd, cz_gd);
                avx2_cross3(rxm, rym, rzm, gvx, gvy, gvz, cx_dr, cy_dr, cz_dr);
                const __m256d t_r = _mm256_mul_pd(two, gD);
                const __m256d grx = _mm256_fmadd_pd(t_r, rxm, cx_gd);
                const __m256d gry = _mm256_fmadd_pd(t_r, rym, cy_gd);
                const __m256d grz = _mm256_fmadd_pd(t_r, rzm, cz_gd);
                gqx = _mm256_add_pd(gqx, grx); gqy = _mm256_add_pd(gqy, gry); gqz = _mm256_add_pd(gqz, grz);
                gdx = _mm256_add_pd(gdx, cx_dr); gdy = _mm256_add_pd(gdy, cy_dr); gdz = _mm256_add_pd(gdz, cz_dr);

                double* slot = blk + static_cast<std::size_t>(j) * kSrcStride;
                slot[0] -= hsum4_ordered(grx);
                slot[1] -= hsum4_ordered(gry);
                slot[2] -= hsum4_ordered(grz);
                slot[3] += hsum4_ordered(_mm256_mul_pd(_mm256_mul_pd(gk, inv_2pi), inv_d));
                slot[4] += hsum4_ordered(gD);
            }
            gdx_b += hsum4_ordered(gdx);
            gdy_b += hsum4_ordered(gdy);
            gdz_b += hsum4_ordered(gdz);
            alignas(32) double tqx[4], tqy[4], tqz[4], tnx[4], tny[4], tnz[4], ttg[4];
            _mm256_store_pd(tqx, gqx); _mm256_store_pd(tqy, gqy); _mm256_store_pd(tqz, gqz);
            _mm256_store_pd(tnx, gnx); _mm256_store_pd(tny, gny); _mm256_store_pd(tnz, gnz);
            _mm256_store_pd(ttg, gtg);
            for (int l = 0; l < 4; ++l) {
                const std::size_t i3 = static_cast<std::size_t>(i + l) * 3U;
                out.g_targets[i3 + 0U] = tqx[l]; out.g_targets[i3 + 1U] = tqy[l]; out.g_targets[i3 + 2U] = tqz[l];
                out.g_normals[i3 + 0U] = tnx[l]; out.g_normals[i3 + 1U] = tny[l]; out.g_normals[i3 + 2U] = tnz[l];
                out.g_target_rc2[i + l] = ttg[l];
            }
        }
        for (; i < r1; ++i) {
            const auto t = targets.load(i);
            const std::int64_t tg = use_cross
                ? load_group_id(target_core.target_group, target_core.target_group_i64, i)
                : 0;
            const double tg_rc2 = use_cross ? target_core.target_rc2[i] : 0.0;
            const double gw = adj_out[i];
            const double inv_2pi_s = 2.0 * tenuon::core::Math<double>::inv_4pi();
            auto gq = tenuon::core::Vec3<double>::zero();
            auto gqn = tenuon::core::Vec3<double>::zero();
            double gtg = 0.0;
            for (tenuon::core::Index j = 0; j < ns; ++j) {
                const std::size_t j3 = static_cast<std::size_t>(j) * 3U;
                const tenuon::core::Vec3<double> p = {
                    sources.sources[j3 + 0U], sources.sources[j3 + 1U], sources.sources[j3 + 2U]};
                const double gam = sources.strength[j];
                const double rc2_s = (sources.rc2_src != nullptr) ? sources.rc2_src[j] : sources.scalar_rc2;
                const bool other = use_cross &&
                                   (tg != load_group_id(sources.src_group, sources.src_group_i64, j));
                const double c2 = rc2_s + (other ? tg_rc2 : 0.0);
                const auto r = t.pos - p;
                const auto v = tenuon::core::cross(axis, r);
                const double denom = tenuon::core::dot(r, r) + c2;
                if (!(denom > 0.0)) {
                    continue;
                }
                const double inv_d = 1.0 / denom;
                const double k = inv_2pi_s * gam * inv_d;
                const double e = tenuon::core::dot(v, t.normal);
                const double ge = gw * k;
                const double gk = gw * e;
                const double gD = -gk * k * inv_d;
                if (other) {
                    gtg += gD;
                }
                gqn = gqn + v * ge;
                const auto gv = t.normal * ge;
                const auto gr = r * (2.0 * gD) + tenuon::core::cross(gv, axis);
                const auto gd = tenuon::core::cross(r, gv);
                gdx_b += gd.x; gdy_b += gd.y; gdz_b += gd.z;
                gq = gq + gr;
                double* slot = blk + static_cast<std::size_t>(j) * kSrcStride;
                slot[0] -= gr.x; slot[1] -= gr.y; slot[2] -= gr.z;
                slot[3] += gk * inv_2pi_s * inv_d;
                slot[4] += gD;
            }
            const std::size_t i3 = static_cast<std::size_t>(i) * 3U;
            out.g_targets[i3 + 0U] = gq.x; out.g_targets[i3 + 1U] = gq.y; out.g_targets[i3 + 2U] = gq.z;
            out.g_normals[i3 + 0U] = gqn.x; out.g_normals[i3 + 1U] = gqn.y; out.g_normals[i3 + 2U] = gqn.z;
            out.g_target_rc2[i] = gtg;
        }
        const std::size_t ba = static_cast<std::size_t>(b) * 3U;
        block_axis[ba + 0U] = gdx_b;
        block_axis[ba + 1U] = gdy_b;
        block_axis[ba + 2U] = gdz_b;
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
        double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0, a4 = 0.0;
        const std::size_t j_off = static_cast<std::size_t>(j) * kSrcStride;
        for (tenuon::core::Index b = 0; b < nb; ++b) {
            const double* slot = block_buf.data() + static_cast<std::size_t>(b) * b_stride + j_off;
            a0 += slot[0]; a1 += slot[1]; a2 += slot[2]; a3 += slot[3]; a4 += slot[4];
        }
        const std::size_t j3 = static_cast<std::size_t>(j) * 3U;
        out.g_sources[j3 + 0U] = a0; out.g_sources[j3 + 1U] = a1; out.g_sources[j3 + 2U] = a2;
        out.g_weight[j] = a3;
        out.g_src_rc2[j] = a4;
    }
    double d0 = 0.0, d1 = 0.0, d2 = 0.0;
    for (tenuon::core::Index b = 0; b < nb; ++b) {
        const std::size_t ba = static_cast<std::size_t>(b) * 3U;
        d0 += block_axis[ba + 0U]; d1 += block_axis[ba + 1U]; d2 += block_axis[ba + 2U];
    }
    out.g_axis[0] = d0; out.g_axis[1] = d1; out.g_axis[2] = d2;
#endif
}

}  // namespace tenuon::ops::detail
