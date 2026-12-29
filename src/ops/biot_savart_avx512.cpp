// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/biot_savart_avx512.hpp"
#include "tenuon/ops/biot_savart_avx2.hpp"
#include "tenuon/ops/cpu_tile_utils.hpp"

#include <cstring>
#include <stdexcept>

#ifndef TENUON_HAVE_AVX512_DISPATCH
#define TENUON_HAVE_AVX512_DISPATCH 0
#endif

#if TENUON_HAVE_AVX512_DISPATCH
#include <immintrin.h>
#endif

namespace tenuon::ops::detail {

namespace {

#if TENUON_HAVE_AVX512_DISPATCH

inline __m512d avx512_select(__mmask8 mask, __m512d a, __m512d b) noexcept {
    return _mm512_mask_blend_pd(mask, b, a);
}

inline __m512d avx512_dot3(
    __m512d ax, __m512d ay, __m512d az,
    __m512d bx, __m512d by, __m512d bz) noexcept {
    return _mm512_fmadd_pd(az, bz, _mm512_fmadd_pd(ay, by, _mm512_mul_pd(ax, bx)));
}

inline void avx512_cross3(
    __m512d ax, __m512d ay, __m512d az,
    __m512d bx, __m512d by, __m512d bz,
    __m512d& cx, __m512d& cy, __m512d& cz) noexcept {
    cx = _mm512_fmsub_pd(ay, bz, _mm512_mul_pd(az, by));
    cy = _mm512_fmsub_pd(az, bx, _mm512_mul_pd(ax, bz));
    cz = _mm512_fmsub_pd(ax, by, _mm512_mul_pd(ay, bx));
}

/// Cross product r1 x r2 as r0 x r1 or r0 x r2 with the shorter displacement (see segment_cross
/// in biot_savart.cuh). size1 and size2 are |r1| and |r2|, or their squares.
inline void avx512_segment_cross3(
    __m512d r0x, __m512d r0y, __m512d r0z,
    __m512d r1x, __m512d r1y, __m512d r1z, __m512d size1,
    __m512d r2x, __m512d r2y, __m512d r2z, __m512d size2,
    __m512d& cx, __m512d& cy, __m512d& cz) noexcept {
    const __mmask8 first = _mm512_cmp_pd_mask(size1, size2, _CMP_LE_OQ);
    const __m512d rx = _mm512_mask_blend_pd(first, r2x, r1x);
    const __m512d ry = _mm512_mask_blend_pd(first, r2y, r1y);
    const __m512d rz = _mm512_mask_blend_pd(first, r2z, r1z);
    avx512_cross3(r0x, r0y, r0z, rx, ry, rz, cx, cy, cz);
}

inline __m512d avx512_load_rc2_vec(
    double rc2_j,
    tenuon::core::Index i_base,
    tenuon::core::Index j,
    const std::int32_t* sg32,
    const std::int64_t* sg64,
    const TargetCoreView<double>& target_core) noexcept {
    const bool has_tg =
        (target_core.target_group != nullptr) || (target_core.target_group_i64 != nullptr);
    const bool has_sg = (sg32 != nullptr) || (sg64 != nullptr);
    if (!target_core.use_cross_group || !has_tg || target_core.target_rc2 == nullptr || !has_sg) {
        return _mm512_set1_pd(rc2_j);
    }
    const std::int64_t sg = load_group_id(sg32, sg64, j);
    alignas(64) double rc[8];
    for (int lane = 0; lane < 8; ++lane) {
        const std::int64_t tg =
            load_group_id(target_core.target_group, target_core.target_group_i64, i_base + lane);
        rc[lane] = rc2_j + ((tg != sg) ? target_core.target_rc2[i_base + lane] : 0.0);
    }
    return _mm512_load_pd(rc);
}

inline const double* load_verts_j_ptr(
    const OpenPolylineView<double>& sources,
    tenuon::core::Index j,
    std::size_t poly_stride,
    double* local_buf) noexcept {
    if (sources.vertices != nullptr) {
        return sources.vertices + static_cast<std::size_t>(j) * poly_stride;
    }
    const std::size_t src_off = static_cast<std::size_t>(j) * 3U;
    for (tenuon::core::Index m = 0; m < sources.n_verts; ++m) {
        const double* arr = sources.vert_ptrs[m];
        local_buf[static_cast<std::size_t>(m) * 3U + 0U] = arr[src_off + 0U];
        local_buf[static_cast<std::size_t>(m) * 3U + 1U] = arr[src_off + 1U];
        local_buf[static_cast<std::size_t>(m) * 3U + 2U] = arr[src_off + 2U];
    }
    return local_buf;
}

inline bool avx512_all_safe_range(__m512d v) noexcept {
    const __m512d lo = _mm512_set1_pd(1.0e-250);
    const __m512d hi = _mm512_set1_pd(1.0e250);
    const __mmask8 ok =
        _mm512_cmp_pd_mask(v, lo, _CMP_GT_OQ) &
        _mm512_cmp_pd_mask(v, hi, _CMP_LT_OQ);
    return ok == 0xFFU;
}

inline void avx512_eval_segment_scully_from_r(
    __m512d r1x, __m512d r1y, __m512d r1z, __m512d d1_raw, __m512d n1,
    __m512d r2x, __m512d r2y, __m512d r2z, __m512d d2_raw, __m512d n2,
    __m512d r0x, __m512d r0y, __m512d r0z, __m512d r0_sq,
    __m512d rc2,
    __m512d& accx, __m512d& accy, __m512d& accz) noexcept {
    const __m512d zero = _mm512_setzero_pd();
    const __m512d eps = _mm512_set1_pd(tenuon::core::Math<double>::eps_floor());

    __m512d cx, cy, cz;
    avx512_segment_cross3(r0x, r0y, r0z, r1x, r1y, r1z, d1_raw, r2x, r2y, r2z, d2_raw, cx, cy, cz);
    const __m512d cr2 = avx512_dot3(cx, cy, cz, cx, cy, cz);
    const __m512d d1 = _mm512_add_pd(d1_raw, eps);
    const __m512d d2 = _mm512_add_pd(d2_raw, eps);
    const __m512d nn = _mm512_mul_pd(n1, n2);
    const __m512d dt = avx512_dot3(r1x, r1y, r1z, r2x, r2y, r2z);
    const __m512d d01 = avx512_dot3(r0x, r0y, r0z, r1x, r1y, r1z);
    const __m512d d02 = avx512_dot3(r0x, r0y, r0z, r2x, r2y, r2z);
    const __m512d n1_p_n2 = _mm512_add_pd(n1, n2);
    const __m512d e = _mm512_add_pd(nn, dt);

    const __mmask8 m_d01_neg = _mm512_cmp_pd_mask(d01, zero, _CMP_LT_OQ);
    const __mmask8 m_d02_pos = _mm512_cmp_pd_mask(d02, zero, _CMP_GT_OQ);
    const __mmask8 m_ext = static_cast<__mmask8>(m_d01_neg | m_d02_pos);

    __m512d k;
    if (m_ext == 0xFFU) {
        const __m512d big_d2 = avx512_select(m_d01_neg, d1, d2);
        const __m512d a_den = _mm512_mul_pd(nn, e);
        const __m512d b_den = _mm512_add_pd(big_d2, rc2);
        const __m512d merged = _mm512_mul_pd(a_den, b_den);
        if (avx512_all_safe_range(merged) &&
            _mm512_cmp_pd_mask(e, eps, _CMP_GT_OQ) == 0xFFU) {
            k = _mm512_div_pd(_mm512_mul_pd(n1_p_n2, big_d2), merged);
        } else {
            const __m512d scully = _mm512_div_pd(big_d2, _mm512_max_pd(b_den, eps));
            const __m512d k_raw =
                _mm512_mul_pd(_mm512_div_pd(n1_p_n2, _mm512_max_pd(a_den, eps)), scully);
            k = _mm512_maskz_mov_pd(_mm512_cmp_pd_mask(e, eps, _CMP_GT_OQ), k_raw);
        }
    } else if (m_ext == 0U) {
        const __m512d denom = _mm512_fmadd_pd(rc2, r0_sq, cr2);
        const __mmask8 m_dt_ge = _mm512_cmp_pd_mask(dt, zero, _CMP_GE_OQ);
        if (m_dt_ge == 0xFFU) {
            const __m512d merged = _mm512_mul_pd(_mm512_mul_pd(nn, e), denom);
            if (avx512_all_safe_range(merged) &&
                _mm512_cmp_pd_mask(nn, eps, _CMP_GT_OQ) == 0xFFU) {
                k = _mm512_div_pd(_mm512_mul_pd(n1_p_n2, cr2), merged);
            } else {
                const __m512d proj = _mm512_div_pd(
                    _mm512_mul_pd(n1_p_n2, cr2),
                    _mm512_mul_pd(_mm512_max_pd(nn, eps), _mm512_max_pd(e, eps)));
                const __mmask8 m_ok = static_cast<__mmask8>(
                    _mm512_cmp_pd_mask(denom, eps, _CMP_GT_OQ) &
                    _mm512_cmp_pd_mask(nn, eps, _CMP_GT_OQ));
                k = _mm512_maskz_mov_pd(m_ok, _mm512_div_pd(proj, _mm512_max_pd(denom, eps)));
            }
        } else if (m_dt_ge == 0U) {
            const __m512d merged = _mm512_mul_pd(nn, denom);
            if (avx512_all_safe_range(merged)) {
                k = _mm512_div_pd(_mm512_mul_pd(n1_p_n2, _mm512_sub_pd(nn, dt)), merged);
            } else {
                const __m512d proj = _mm512_div_pd(
                    _mm512_mul_pd(n1_p_n2, _mm512_sub_pd(nn, dt)),
                    _mm512_max_pd(nn, eps));
                const __mmask8 m_ok = static_cast<__mmask8>(
                    _mm512_cmp_pd_mask(denom, eps, _CMP_GT_OQ) &
                    _mm512_cmp_pd_mask(nn, eps, _CMP_GT_OQ));
                k = _mm512_maskz_mov_pd(m_ok, _mm512_div_pd(proj, _mm512_max_pd(denom, eps)));
            }
        } else {
            const __m512d nn_safe = _mm512_max_pd(nn, eps);
            const __m512d e_safe = _mm512_max_pd(e, eps);
            const __m512d proj_pos =
                _mm512_div_pd(_mm512_mul_pd(n1_p_n2, cr2), _mm512_mul_pd(nn_safe, e_safe));
            const __m512d proj_neg =
                _mm512_div_pd(_mm512_mul_pd(n1_p_n2, _mm512_sub_pd(nn, dt)), nn_safe);
            const __m512d proj = avx512_select(m_dt_ge, proj_pos, proj_neg);
            const __m512d k_raw = _mm512_div_pd(proj, _mm512_max_pd(denom, eps));
            const __mmask8 m_ok = static_cast<__mmask8>(
                _mm512_cmp_pd_mask(denom, eps, _CMP_GT_OQ) &
                _mm512_cmp_pd_mask(nn, eps, _CMP_GT_OQ));
            k = _mm512_maskz_mov_pd(m_ok, k_raw);
        }
    } else {
        const __m512d big_d2 = avx512_select(m_d01_neg, d1, d2);
        const __m512d scully =
            _mm512_div_pd(big_d2, _mm512_max_pd(_mm512_add_pd(big_d2, rc2), eps));
        const __m512d ext_den = _mm512_max_pd(_mm512_mul_pd(nn, e), eps);
        const __m512d k_ext_raw = _mm512_mul_pd(_mm512_div_pd(n1_p_n2, ext_den), scully);
        const __m512d k_ext = _mm512_maskz_mov_pd(_mm512_cmp_pd_mask(e, eps, _CMP_GT_OQ), k_ext_raw);

        const __m512d nn_safe = _mm512_max_pd(nn, eps);
        const __m512d e_safe = _mm512_max_pd(e, eps);
        const __m512d proj_pos =
            _mm512_div_pd(_mm512_mul_pd(n1_p_n2, cr2), _mm512_mul_pd(nn_safe, e_safe));
        const __m512d proj_neg =
            _mm512_div_pd(_mm512_mul_pd(n1_p_n2, _mm512_sub_pd(nn, dt)), nn_safe);
        const __m512d proj =
            avx512_select(_mm512_cmp_pd_mask(dt, zero, _CMP_GE_OQ), proj_pos, proj_neg);
        const __m512d denom = _mm512_fmadd_pd(rc2, r0_sq, cr2);
        const __m512d k_int_raw = _mm512_div_pd(proj, _mm512_max_pd(denom, eps));
        const __mmask8 m_int_ok = static_cast<__mmask8>(
            _mm512_cmp_pd_mask(denom, eps, _CMP_GT_OQ) &
            _mm512_cmp_pd_mask(nn, eps, _CMP_GT_OQ));
        const __m512d k_int = _mm512_maskz_mov_pd(m_int_ok, k_int_raw);

        k = avx512_select(m_ext, k_ext, k_int);
    }

    accx = _mm512_fmadd_pd(cx, k, accx);
    accy = _mm512_fmadd_pd(cy, k, accy);
    accz = _mm512_fmadd_pd(cz, k, accz);
}

inline void avx512_eval_ray_scully_from_r(
    __m512d rx, __m512d ry, __m512d rz, __m512d d2_raw, __m512d rn,
    __m512d dx, __m512d dy, __m512d dz,
    __m512d rc2,
    bool negate,
    __m512d& accx, __m512d& accy, __m512d& accz) noexcept {
    const __m512d zero = _mm512_setzero_pd();
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d eps = _mm512_set1_pd(tenuon::core::Math<double>::eps_floor());

    __m512d cx, cy, cz;
    avx512_cross3(dx, dy, dz, rx, ry, rz, cx, cy, cz);
    const __m512d cr2 = avx512_dot3(cx, cy, cz, cx, cy, cz);
    const __m512d a = avx512_dot3(dx, dy, dz, rx, ry, rz);
    const __m512d d2 = _mm512_add_pd(d2_raw, eps);

    const __mmask8 m_neg = _mm512_cmp_pd_mask(a, zero, _CMP_LT_OQ);

    __m512d k;
    if (m_neg == 0xFFU) {
        const __m512d e = _mm512_mul_pd(rn, _mm512_sub_pd(rn, a));
        const __m512d d2_rc2 = _mm512_add_pd(d2, rc2);
        const __m512d merged = _mm512_mul_pd(e, d2_rc2);
        if (avx512_all_safe_range(merged) &&
            _mm512_cmp_pd_mask(e, eps, _CMP_GT_OQ) == 0xFFU) {
            k = _mm512_div_pd(d2, merged);
        } else {
            const __m512d k_raw = _mm512_mul_pd(
                _mm512_div_pd(one, _mm512_max_pd(e, eps)),
                _mm512_div_pd(d2, _mm512_max_pd(d2_rc2, eps)));
            k = _mm512_maskz_mov_pd(_mm512_cmp_pd_mask(e, eps, _CMP_GT_OQ), k_raw);
        }
    } else if (m_neg == 0U) {
        const __m512d denom = _mm512_add_pd(cr2, rc2);
        const __m512d merged = _mm512_mul_pd(rn, denom);
        if (avx512_all_safe_range(merged) &&
            _mm512_cmp_pd_mask(rn, eps, _CMP_GT_OQ) == 0xFFU &&
            _mm512_cmp_pd_mask(denom, eps, _CMP_GT_OQ) == 0xFFU) {
            k = _mm512_div_pd(_mm512_add_pd(rn, a), merged);
        } else {
            const __m512d k_raw = _mm512_div_pd(
                _mm512_add_pd(one, _mm512_div_pd(a, _mm512_max_pd(rn, eps))),
                _mm512_max_pd(denom, eps));
            k = _mm512_maskz_mov_pd(_mm512_cmp_pd_mask(denom, eps, _CMP_GT_OQ), k_raw);
        }
    } else {
        const __m512d e = _mm512_mul_pd(rn, _mm512_sub_pd(rn, a));
        const __m512d k_neg_raw = _mm512_mul_pd(
            _mm512_div_pd(one, _mm512_max_pd(e, eps)),
            _mm512_div_pd(d2, _mm512_max_pd(_mm512_add_pd(d2, rc2), eps)));
        const __m512d k_neg = _mm512_maskz_mov_pd(_mm512_cmp_pd_mask(e, eps, _CMP_GT_OQ), k_neg_raw);

        const __m512d denom = _mm512_add_pd(cr2, rc2);
        const __m512d k_pos_raw = _mm512_div_pd(
            _mm512_add_pd(one, _mm512_div_pd(a, _mm512_max_pd(rn, eps))),
            _mm512_max_pd(denom, eps));
        const __m512d k_pos =
            _mm512_maskz_mov_pd(_mm512_cmp_pd_mask(denom, eps, _CMP_GT_OQ), k_pos_raw);
        k = avx512_select(m_neg, k_neg, k_pos);
    }

    if (negate) {
        accx = _mm512_fnmadd_pd(cx, k, accx);
        accy = _mm512_fnmadd_pd(cy, k, accy);
        accz = _mm512_fnmadd_pd(cz, k, accz);
    } else {
        accx = _mm512_fmadd_pd(cx, k, accx);
        accy = _mm512_fmadd_pd(cy, k, accy);
        accz = _mm512_fmadd_pd(cz, k, accz);
    }
}

struct PrecomputedSegs {
    static constexpr tenuon::core::Index kMaxCachedSegs = 7;
    double r0x[kMaxCachedSegs];
    double r0y[kMaxCachedSegs];
    double r0z[kMaxCachedSegs];
    double r0_sq[kMaxCachedSegs];
    bool valid = false;

    void fill(const double* verts_j, tenuon::core::Index n_verts) noexcept {
        if (n_verts <= 1 || (n_verts - 1) > kMaxCachedSegs) {
            valid = false;
            return;
        }
        double vpx = verts_j[0];
        double vpy = verts_j[1];
        double vpz = verts_j[2];
        for (tenuon::core::Index m = 1; m < n_verts; ++m) {
            const std::size_t off = static_cast<std::size_t>(m) * 3U;
            const double vcx = verts_j[off];
            const double vcy = verts_j[off + 1U];
            const double vcz = verts_j[off + 2U];
            const double dx = vcx - vpx;
            const double dy = vcy - vpy;
            const double dz = vcz - vpz;
            const tenuon::core::Index s = m - 1;
            r0x[s] = dx;
            r0y[s] = dy;
            r0z[s] = dz;
            r0_sq[s] = dx * dx + dy * dy + dz * dz;
            vpx = vcx;
            vpy = vcy;
            vpz = vcz;
        }
        valid = true;
    }
};

inline void avx512_eval_open_polyline_scully(
    __m512d tx, __m512d ty, __m512d tz,
    const double* TENUON_RESTRICT verts_j,
    tenuon::core::Index n_verts,
    const PrecomputedSegs& pre,
    __m512d dx, __m512d dy, __m512d dz,
    __m512d rc2_eff,
    bool include_segments,
    bool include_rays,
    __m512d& out_x, __m512d& out_y, __m512d& out_z) noexcept {
    const __m512d zero = _mm512_setzero_pd();
    const __m512d eps = _mm512_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m512d inv_4pi = _mm512_set1_pd(tenuon::core::Math<double>::inv_4pi());

    __m512d accx = zero;
    __m512d accy = zero;
    __m512d accz = zero;

    if (!include_segments && include_rays) {
        const __m512d rx0 = _mm512_sub_pd(tx, _mm512_set1_pd(verts_j[0]));
        const __m512d ry0 = _mm512_sub_pd(ty, _mm512_set1_pd(verts_j[1]));
        const __m512d rz0 = _mm512_sub_pd(tz, _mm512_set1_pd(verts_j[2]));
        const __m512d d0 = avx512_dot3(rx0, ry0, rz0, rx0, ry0, rz0);
        const __m512d n0 = _mm512_sqrt_pd(_mm512_add_pd(d0, eps));
        avx512_eval_ray_scully_from_r(
            rx0, ry0, rz0, d0, n0, dx, dy, dz, rc2_eff, true, accx, accy, accz);

        const std::size_t last = static_cast<std::size_t>(n_verts - 1) * 3U;
        const __m512d rxl = _mm512_sub_pd(tx, _mm512_set1_pd(verts_j[last]));
        const __m512d ryl = _mm512_sub_pd(ty, _mm512_set1_pd(verts_j[last + 1U]));
        const __m512d rzl = _mm512_sub_pd(tz, _mm512_set1_pd(verts_j[last + 2U]));
        const __m512d dl = avx512_dot3(rxl, ryl, rzl, rxl, ryl, rzl);
        const __m512d nl = _mm512_sqrt_pd(_mm512_add_pd(dl, eps));
        avx512_eval_ray_scully_from_r(
            rxl, ryl, rzl, dl, nl, dx, dy, dz, rc2_eff, false, accx, accy, accz);

        out_x = _mm512_mul_pd(accx, inv_4pi);
        out_y = _mm512_mul_pd(accy, inv_4pi);
        out_z = _mm512_mul_pd(accz, inv_4pi);
        return;
    }

    double vpx = verts_j[0];
    double vpy = verts_j[1];
    double vpz = verts_j[2];
    __m512d rpx = _mm512_sub_pd(tx, _mm512_set1_pd(vpx));
    __m512d rpy = _mm512_sub_pd(ty, _mm512_set1_pd(vpy));
    __m512d rpz = _mm512_sub_pd(tz, _mm512_set1_pd(vpz));
    __m512d dp = avx512_dot3(rpx, rpy, rpz, rpx, rpy, rpz);
    __m512d np_ = _mm512_sqrt_pd(_mm512_add_pd(dp, eps));

    if (include_rays) {
        avx512_eval_ray_scully_from_r(
            rpx, rpy, rpz, dp, np_, dx, dy, dz, rc2_eff, true, accx, accy, accz);
    }

    for (tenuon::core::Index m = 1; m < n_verts; ++m) {
        const std::size_t off = static_cast<std::size_t>(m) * 3U;
        const double vcx = verts_j[off];
        const double vcy = verts_j[off + 1U];
        const double vcz = verts_j[off + 2U];
        const __m512d rcx = _mm512_sub_pd(tx, _mm512_set1_pd(vcx));
        const __m512d rcy = _mm512_sub_pd(ty, _mm512_set1_pd(vcy));
        const __m512d rcz = _mm512_sub_pd(tz, _mm512_set1_pd(vcz));
        const __m512d dc = avx512_dot3(rcx, rcy, rcz, rcx, rcy, rcz);
        const __m512d nc = _mm512_sqrt_pd(_mm512_add_pd(dc, eps));
        const double r0x = pre.valid ? pre.r0x[m - 1] : (vcx - vpx);
        const double r0y = pre.valid ? pre.r0y[m - 1] : (vcy - vpy);
        const double r0z = pre.valid ? pre.r0z[m - 1] : (vcz - vpz);
        const double r0_sq = pre.valid ? pre.r0_sq[m - 1] : (r0x * r0x + r0y * r0y + r0z * r0z);
        if (r0_sq > 0.0) {
            avx512_eval_segment_scully_from_r(
                rpx, rpy, rpz, dp, np_,
                rcx, rcy, rcz, dc, nc,
                _mm512_set1_pd(r0x), _mm512_set1_pd(r0y), _mm512_set1_pd(r0z),
                _mm512_set1_pd(r0_sq),
                rc2_eff,
                accx, accy, accz);
        }
        vpx = vcx;
        vpy = vcy;
        vpz = vcz;
        rpx = rcx;
        rpy = rcy;
        rpz = rcz;
        dp = dc;
        np_ = nc;
    }

    if (include_rays) {
        avx512_eval_ray_scully_from_r(
            rpx, rpy, rpz, dp, np_, dx, dy, dz, rc2_eff, false, accx, accy, accz);
    }

    out_x = _mm512_mul_pd(accx, inv_4pi);
    out_y = _mm512_mul_pd(accy, inv_4pi);
    out_z = _mm512_mul_pd(accz, inv_4pi);
}

inline void avx512_seg_scully_compact_8(
    __m512d r1x, __m512d r1y, __m512d r1z,
    __m512d r2x, __m512d r2y, __m512d r2z,
    double r0x_s, double r0y_s, double r0z_s,
    __m512d n1, __m512d n2,
    __m512d rc2,
    __m512d& vx, __m512d& vy, __m512d& vz) noexcept {
    if (r0x_s == 0.0 && r0y_s == 0.0 && r0z_s == 0.0) {
        return;
    }
    const __m512d zero = _mm512_setzero_pd();
    const __m512d eps = _mm512_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m512d inv_4pi = _mm512_set1_pd(tenuon::core::Math<double>::inv_4pi());
    const __m512d r0x = _mm512_set1_pd(r0x_s);
    const __m512d r0y = _mm512_set1_pd(r0y_s);
    const __m512d r0z = _mm512_set1_pd(r0z_s);
    const __m512d r0_sq = _mm512_set1_pd(r0x_s * r0x_s + r0y_s * r0y_s + r0z_s * r0z_s);

    __m512d cx, cy, cz;
    avx512_segment_cross3(r0x, r0y, r0z, r1x, r1y, r1z, n1, r2x, r2y, r2z, n2, cx, cy, cz);

    const __m512d d01 = avx512_dot3(r0x, r0y, r0z, r1x, r1y, r1z);
    const __m512d d02 = avx512_dot3(r0x, r0y, r0z, r2x, r2y, r2z);
    const __mmask8 before = _mm512_cmp_pd_mask(d01, zero, _CMP_LT_OQ);
    const __mmask8 after = _mm512_cmp_pd_mask(d02, zero, _CMP_GT_OQ);
    const __mmask8 ext_mask = static_cast<__mmask8>(before | after);

    const __m512d nn = _mm512_mul_pd(n1, n2);
    const __m512d sum_n = _mm512_add_pd(n1, n2);
    const __m512d dt = avx512_dot3(r1x, r1y, r1z, r2x, r2y, r2z);

    __m512d k_ext = zero;
    if (ext_mask != 0U) {
        const __m512d d1 = _mm512_fmadd_pd(r1z, r1z, _mm512_fmadd_pd(r1y, r1y, _mm512_fmadd_pd(r1x, r1x, eps)));
        const __m512d d2 = _mm512_fmadd_pd(r2z, r2z, _mm512_fmadd_pd(r2y, r2y, _mm512_fmadd_pd(r2x, r2x, eps)));
        const __m512d dd = avx512_select(before, d1, d2);
        const __m512d e = _mm512_add_pd(nn, dt);
        const __mmask8 valid_e = _mm512_cmp_pd_mask(e, eps, _CMP_GT_OQ);
        const __m512d safe_den = _mm512_max_pd(_mm512_mul_pd(nn, e), eps);
        const __m512d scully = _mm512_div_pd(dd, _mm512_add_pd(dd, rc2));
        k_ext = _mm512_maskz_mov_pd(
            valid_e, _mm512_mul_pd(inv_4pi, _mm512_mul_pd(_mm512_div_pd(sum_n, safe_den), scully)));
    }

    __m512d k_int = zero;
    if (ext_mask != 0xFFU) {
        const __m512d cr2 = avx512_dot3(cx, cy, cz, cx, cy, cz);
        const __m512d denom = _mm512_fmadd_pd(rc2, r0_sq, cr2);
        const __mmask8 valid_d = static_cast<__mmask8>(
            _mm512_cmp_pd_mask(denom, eps, _CMP_GT_OQ) &
            _mm512_cmp_pd_mask(nn, eps, _CMP_GT_OQ));
        const __m512d safe_nn = _mm512_max_pd(nn, eps);
        const __mmask8 dt_nonneg = _mm512_cmp_pd_mask(dt, zero, _CMP_GE_OQ);
        const __m512d proj_pos = _mm512_div_pd(
            _mm512_mul_pd(sum_n, cr2),
            _mm512_max_pd(_mm512_mul_pd(safe_nn, _mm512_max_pd(_mm512_add_pd(nn, dt), eps)), eps));
        const __m512d proj_neg =
            _mm512_div_pd(_mm512_mul_pd(sum_n, _mm512_sub_pd(nn, dt)), safe_nn);
        const __m512d proj = avx512_select(dt_nonneg, proj_pos, proj_neg);
        k_int = _mm512_maskz_mov_pd(
            valid_d, _mm512_mul_pd(inv_4pi, _mm512_div_pd(proj, _mm512_max_pd(denom, eps))));
    }

    const __m512d k = (ext_mask == 0U)
        ? k_int
        : ((ext_mask == 0xFFU) ? k_ext : avx512_select(ext_mask, k_ext, k_int));
    vx = _mm512_fmadd_pd(cx, k, vx);
    vy = _mm512_fmadd_pd(cy, k, vy);
    vz = _mm512_fmadd_pd(cz, k, vz);
}

inline void avx512_ray_scully_compact_8(
    __m512d rx, __m512d ry, __m512d rz, __m512d rn,
    double dx_s, double dy_s, double dz_s,
    __m512d rc2,
    double sign,
    __m512d& vx, __m512d& vy, __m512d& vz) noexcept {
    const __m512d zero = _mm512_setzero_pd();
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d eps = _mm512_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m512d inv_4pi = _mm512_set1_pd(sign * tenuon::core::Math<double>::inv_4pi());
    const __m512d dx = _mm512_set1_pd(dx_s);
    const __m512d dy = _mm512_set1_pd(dy_s);
    const __m512d dz = _mm512_set1_pd(dz_s);

    __m512d cx, cy, cz;
    avx512_cross3(dx, dy, dz, rx, ry, rz, cx, cy, cz);
    const __m512d dr = avx512_dot3(dx, dy, dz, rx, ry, rz);

    const __mmask8 neg_mask = _mm512_cmp_pd_mask(dr, zero, _CMP_LT_OQ);

    __m512d k_neg = zero;
    if (neg_mask != 0U) {
        const __m512d r2 = _mm512_fmadd_pd(rz, rz, _mm512_fmadd_pd(ry, ry, _mm512_fmadd_pd(rx, rx, eps)));
        const __m512d denom = _mm512_mul_pd(rn, _mm512_max_pd(_mm512_sub_pd(rn, dr), eps));
        const __mmask8 valid = _mm512_cmp_pd_mask(denom, eps, _CMP_GT_OQ);
        const __m512d scully = _mm512_div_pd(r2, _mm512_add_pd(r2, rc2));
        k_neg = _mm512_maskz_mov_pd(
            valid, _mm512_mul_pd(inv_4pi, _mm512_div_pd(scully, _mm512_max_pd(denom, eps))));
    }

    __m512d k_pos = zero;
    if (neg_mask != 0xFFU) {
        const __m512d cr2 = avx512_dot3(cx, cy, cz, cx, cy, cz);
        const __m512d denom = _mm512_add_pd(cr2, rc2);
        const __mmask8 valid = _mm512_cmp_pd_mask(denom, eps, _CMP_GT_OQ);
        const __m512d num = _mm512_add_pd(one, _mm512_div_pd(dr, _mm512_max_pd(rn, eps)));
        k_pos = _mm512_maskz_mov_pd(
            valid, _mm512_mul_pd(inv_4pi, _mm512_div_pd(num, _mm512_max_pd(denom, eps))));
    }

    const __m512d k = (neg_mask == 0U)
        ? k_pos
        : ((neg_mask == 0xFFU) ? k_neg : avx512_select(neg_mask, k_neg, k_pos));
    vx = _mm512_fmadd_pd(cx, k, vx);
    vy = _mm512_fmadd_pd(cy, k, vy);
    vz = _mm512_fmadd_pd(cz, k, vz);
}

inline void avx512_eval_2v_ray_seg_compact_8(
    __m512d tx, __m512d ty, __m512d tz,
    const double* TENUON_RESTRICT verts_j,
    tenuon::core::Vec3<double> ray_d,
    __m512d rc2,
    __m512d& vx, __m512d& vy, __m512d& vz) noexcept {
    const __m512d eps = _mm512_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m512d r0x = _mm512_sub_pd(tx, _mm512_set1_pd(verts_j[0]));
    const __m512d r0y = _mm512_sub_pd(ty, _mm512_set1_pd(verts_j[1]));
    const __m512d r0z = _mm512_sub_pd(tz, _mm512_set1_pd(verts_j[2]));
    const __m512d r1x = _mm512_sub_pd(tx, _mm512_set1_pd(verts_j[3]));
    const __m512d r1y = _mm512_sub_pd(ty, _mm512_set1_pd(verts_j[4]));
    const __m512d r1z = _mm512_sub_pd(tz, _mm512_set1_pd(verts_j[5]));
    const __m512d n0 = _mm512_sqrt_pd(
        _mm512_fmadd_pd(r0z, r0z, _mm512_fmadd_pd(r0y, r0y, _mm512_fmadd_pd(r0x, r0x, eps))));
    const __m512d n1 = _mm512_sqrt_pd(
        _mm512_fmadd_pd(r1z, r1z, _mm512_fmadd_pd(r1y, r1y, _mm512_fmadd_pd(r1x, r1x, eps))));
    vx = _mm512_setzero_pd();
    vy = _mm512_setzero_pd();
    vz = _mm512_setzero_pd();
    avx512_ray_scully_compact_8(r0x, r0y, r0z, n0, ray_d.x, ray_d.y, ray_d.z, rc2, -1.0, vx, vy, vz);
    avx512_seg_scully_compact_8(
        r0x, r0y, r0z, r1x, r1y, r1z,
        verts_j[3] - verts_j[0], verts_j[4] - verts_j[1], verts_j[5] - verts_j[2],
        n0, n1, rc2, vx, vy, vz);
    avx512_ray_scully_compact_8(r1x, r1y, r1z, n1, ray_d.x, ray_d.y, ray_d.z, rc2, 1.0, vx, vy, vz);
}

#endif  // TENUON_HAVE_AVX512_DISPATCH

}  // namespace

void biot_savart_2d_proj_cpu_avx512(
    OrientedTargetView<double> targets,
    Line2DSourceView<double> sources,
    tenuon::core::Vec3<double> axis,
    TargetCoreView<double> target_core,
    double* TENUON_RESTRICT out,
    int num_threads) {
#if !TENUON_HAVE_AVX512_DISPATCH
    biot_savart_2d_proj_cpu_avx2(targets, sources, axis, target_core, out, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0) {
        return;
    }
    const double inv_2pi_s = 2.0 * tenuon::core::Math<double>::inv_4pi();
    const __m512d zero = _mm512_setzero_pd();
    const __m512d tiny = _mm512_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m512d ux = _mm512_set1_pd(axis.x);
    const __m512d uy = _mm512_set1_pd(axis.y);
    const __m512d uz = _mm512_set1_pd(axis.z);

    const bool use_cross = target_core.use_cross_group &&
                           (target_core.target_group != nullptr || target_core.target_group_i64 != nullptr) &&
                           (target_core.target_rc2 != nullptr) &&
                           (sources.src_group != nullptr || sources.src_group_i64 != nullptr);

    const std::int64_t total_pairs =
        static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ns);
    const tenuon::core::Index n_octs = nt / 8;
    const int n_thr = effective_tile_threads(num_threads);
    const bool run_par = (num_threads != 1) && (total_pairs >= 65536) && (n_octs >= 2);

    auto run_oct_range = [&](auto use_cross_tag, tenuon::core::Index q0, tenuon::core::Index q1) {
        constexpr bool kCross = decltype(use_cross_tag)::value;
        for (tenuon::core::Index q = q0; q < q1; ++q) {
            const tenuon::core::Index i_base = q * 8;
            alignas(64) double qx_a[8], qy_a[8], qz_a[8], nx_a[8], ny_a[8], nz_a[8];
            alignas(64) std::int64_t tg_q[8];
            for (int l = 0; l < 8; ++l) {
                const auto tgt = targets.load(i_base + l);
                qx_a[l] = tgt.pos.x;
                qy_a[l] = tgt.pos.y;
                qz_a[l] = tgt.pos.z;
                nx_a[l] = tgt.normal.x;
                ny_a[l] = tgt.normal.y;
                nz_a[l] = tgt.normal.z;
                if constexpr (kCross) {
                    tg_q[l] = detail::load_group_id(
                        target_core.target_group, target_core.target_group_i64, i_base + l);
                }
            }
            const __m512d qx = _mm512_load_pd(qx_a);
            const __m512d qy = _mm512_load_pd(qy_a);
            const __m512d qz = _mm512_load_pd(qz_a);
            const __m512d nx = _mm512_load_pd(nx_a);
            const __m512d ny = _mm512_load_pd(ny_a);
            const __m512d nz = _mm512_load_pd(nz_a);
            // Scalar triple product identity: dot(cross(axis, r), n) == dot(r, cross(n, axis)).
            // Keep this product in vector operations. For a loop that stores computed values into
            // an array and a vector load of this array, MSVC 19.50 (/O2 /arch:AVX2) computes only
            // the last value and copies it to all lanes.
            const __m512d anx = _mm512_sub_pd(_mm512_mul_pd(ny, uz), _mm512_mul_pd(nz, uy));
            const __m512d any = _mm512_sub_pd(_mm512_mul_pd(nz, ux), _mm512_mul_pd(nx, uz));
            const __m512d anz = _mm512_sub_pd(_mm512_mul_pd(nx, uy), _mm512_mul_pd(ny, ux));
            const __m512i tg_v = kCross
                ? _mm512_load_si512(reinterpret_cast<const __m512i*>(tg_q))
                : _mm512_setzero_si512();
            const __m512d trc2_v = kCross ? _mm512_loadu_pd(target_core.target_rc2 + i_base) : zero;
            __m512d acc = zero;

            for (tenuon::core::Index j = 0; j < ns; ++j) {
                const std::size_t off = static_cast<std::size_t>(j) * 3U;
                const __m512d rx = _mm512_sub_pd(qx, _mm512_set1_pd(sources.sources[off]));
                const __m512d ry = _mm512_sub_pd(qy, _mm512_set1_pd(sources.sources[off + 1U]));
                const __m512d rz = _mm512_sub_pd(qz, _mm512_set1_pd(sources.sources[off + 2U]));
                const __m512d vn = avx512_dot3(rx, ry, rz, anx, any, anz);
                __m512d rc2 = _mm512_set1_pd(load_source_rc2(sources.rc2_src, sources.scalar_rc2, j));
                if constexpr (kCross) {
                    const std::int64_t sg_j =
                        detail::load_group_id(sources.src_group, sources.src_group_i64, j);
                    const __mmask8 neq_m =
                        _mm512_cmpneq_epi64_mask(tg_v, _mm512_set1_epi64(sg_j));
                    rc2 = _mm512_mask_add_pd(rc2, neq_m, rc2, trc2_v);
                }
                const __m512d denom = _mm512_add_pd(avx512_dot3(rx, ry, rz, rx, ry, rz), rc2);
                const __m512d g_fac = _mm512_set1_pd(inv_2pi_s * sources.strength[j]);
                const __m512d fac = _mm512_div_pd(g_fac, _mm512_max_pd(denom, tiny));
                const __mmask8 mask = _mm512_cmp_pd_mask(denom, zero, _CMP_GT_OQ);
                acc = _mm512_fmadd_pd(vn, _mm512_maskz_mov_pd(mask, fac), acc);
            }
            _mm512_storeu_pd(out + i_base, acc);
            if (ns > 0) {
                for (int l = 0; l < 8; ++l) {
                    if (std::isnan(qx_a[l]) || std::isnan(qy_a[l]) || std::isnan(qz_a[l])) {
                        out[i_base + l] = std::numeric_limits<double>::quiet_NaN();
                    }
                }
            }
        }
    };

    if (run_par) {
        const tenuon::core::Index n_chunks = std::min(n_octs, static_cast<tenuon::core::Index>(n_thr));
        auto run_chunk = [&](tenuon::core::Index c) {
            const tenuon::core::Index q0 = (n_octs * c) / n_chunks;
            const tenuon::core::Index q1 = (n_octs * (c + 1)) / n_chunks;
            if (use_cross) {
                run_oct_range(std::true_type{}, q0, q1);
            } else {
                run_oct_range(std::false_type{}, q0, q1);
            }
        };
        tenuon::core::parallel_for(n_chunks, num_threads, run_chunk, tenuon::core::CpuSchedule::Static);
    } else if (n_octs > 0) {
        if (use_cross) {
            run_oct_range(std::true_type{}, 0, n_octs);
        } else {
            run_oct_range(std::false_type{}, 0, n_octs);
        }
    }

    for (tenuon::core::Index i = n_octs * 8; i < nt; ++i) {
        const auto tgt = targets.load(i);
        if (ns > 0 && (std::isnan(tgt.pos.x) || std::isnan(tgt.pos.y) || std::isnan(tgt.pos.z))) {
            out[i] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        const tenuon::core::Vec3<double> an = tenuon::core::cross(tgt.normal, axis);
        const std::int64_t tg_i = use_cross
            ? detail::load_group_id(target_core.target_group, target_core.target_group_i64, i)
            : 0;
        const double trc2_i = use_cross ? target_core.target_rc2[i] : 0.0;
        double acc = 0.0;
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const std::size_t off = static_cast<std::size_t>(j) * 3U;
            const tenuon::core::Vec3<double> r{
                tgt.pos.x - sources.sources[off],
                tgt.pos.y - sources.sources[off + 1U],
                tgt.pos.z - sources.sources[off + 2U]};
            const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
            const std::int64_t sg_j = use_cross
                ? detail::load_group_id(sources.src_group, sources.src_group_i64, j)
                : 0;
            const double rc2_eff = rc2_j + ((use_cross && tg_i != sg_j) ? trc2_i : 0.0);
            const double denom = tenuon::core::dot(r, r) + rc2_eff;
            if (denom > 0.0) {
                acc += (r.x * an.x + r.y * an.y + r.z * an.z) * (inv_2pi_s * sources.strength[j] / denom);
            }
        }
        out[i] = acc;
    }
#endif
}

void biot_savart_open_polyline_eval_cpu_avx512(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::Vec3AoS<double> out,
    bool include_segments,
    bool include_rays,
    int num_threads) {
#if !TENUON_HAVE_AVX512_DISPATCH
    biot_savart_open_polyline_eval_cpu_avx2(
        targets, sources, target_core, out, include_segments, include_rays, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    validate_open_polyline_args(sources, include_rays);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0) {
        return;
    }
    if (!include_segments && !include_rays) {
        for (tenuon::core::Index i = 0; i < nt; ++i) {
            out.store(i, tenuon::core::Vec3<double>::zero());
        }
        return;
    }

    const std::size_t poly_stride = static_cast<std::size_t>(sources.n_verts) * 3U;
    constexpr tenuon::core::Index kMaxTargetTile = 32;
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ns);
    const bool run_par = should_run_parallel(num_threads, total_pairs, 1024);
    const int eff_threads = (num_threads == 0 && total_pairs <= 40000)
        ? std::min(effective_tile_threads(0), 8)
        : num_threads;
    const tenuon::core::Index target_tile =
        choose_simd_target_tile(nt, effective_tile_threads(eff_threads), 2, 8, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;

    run_parallel_tiles(n_tiles, run_par, eff_threads, [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * target_tile;
        const tenuon::core::Index tile_len =
            (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 8;

        alignas(64) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
        alignas(64) double ax[kMaxTargetTile], ay[kMaxTargetTile], az[kMaxTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto p = targets.load(i_base + k);
            tx[k] = p.x;
            ty[k] = p.y;
            tz[k] = p.z;
            ax[k] = 0.0;
            ay[k] = 0.0;
            az[k] = 0.0;
        }

        double local_verts[OpenPolylineView<double>::kMaxInlineVertArrays * 3];
        PrecomputedSegs pre{};
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const double* verts_j = load_verts_j_ptr(sources, j, poly_stride, local_verts);
            if (include_segments) {
                pre.fill(verts_j, sources.n_verts);
            }
            const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
            const __m512d dx = _mm512_set1_pd(ray_d.x);
            const __m512d dy = _mm512_set1_pd(ray_d.y);
            const __m512d dz = _mm512_set1_pd(ray_d.z);
            const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
            const double w_j = load_source_weight(sources.weight, j);
            const __m512d wv = _mm512_set1_pd(w_j);

            for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                const tenuon::core::Index k = v * 8;
                const __m512d rc2 = avx512_load_rc2_vec(
                    rc2_j, i_base + k, j, sources.src_group, sources.src_group_i64, target_core);
                __m512d vx, vy, vz;
                avx512_eval_open_polyline_scully(
                    _mm512_load_pd(tx + k), _mm512_load_pd(ty + k), _mm512_load_pd(tz + k),
                    verts_j, sources.n_verts, pre, dx, dy, dz, rc2, include_segments, include_rays,
                    vx, vy, vz);
                _mm512_store_pd(ax + k, _mm512_fmadd_pd(vx, wv, _mm512_load_pd(ax + k)));
                _mm512_store_pd(ay + k, _mm512_fmadd_pd(vy, wv, _mm512_load_pd(ay + k)));
                _mm512_store_pd(az + k, _mm512_fmadd_pd(vz, wv, _mm512_load_pd(az + k)));
            }
            for (tenuon::core::Index k = n_vec * 8; k < tile_len; ++k) {
                const double rc2_eff = effective_rc2_any(
                    rc2_j, i_base + k, j, sources.src_group, sources.src_group_i64, target_core);
                const auto v_s = eval_biot_savart_open_polyline<double, Regularization::FiniteScully>(
                    {tx[k], ty[k], tz[k]}, verts_j, sources.n_verts, ray_d, rc2_eff,
                    include_segments, include_rays) * w_j;
                ax[k] += v_s.x;
                ay[k] += v_s.y;
                az[k] += v_s.z;
            }
        }
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            out.store(i_base + k, {ax[k], ay[k], az[k]});
        }
    }, tenuon::core::CpuSchedule::Dynamic);
#endif
}

void biot_savart_open_polyline_matrix_cpu_avx512(
    OrientedTargetView<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::MatrixView<double> out,
    bool include_segments,
    bool include_rays,
    int num_threads) {
#if !TENUON_HAVE_AVX512_DISPATCH
    biot_savart_open_polyline_matrix_cpu_avx2(
        targets, sources, target_core, out, include_segments, include_rays, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    validate_open_polyline_args(sources, include_rays);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (out.rows != nt) {
        throw std::invalid_argument("out.rows must match targets.size");
    }
    const bool scatter = sources.has_col_index();
    if (!scatter && out.cols != ns) {
        throw std::invalid_argument("out.cols must match sources.size when col_index is null");
    }
    bool is_identity_map = !scatter;
    if (scatter) {
        is_identity_map = (out.cols == ns);
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const tenuon::core::Index c = sources.load_col_index(j);
            if (c < 0 || c >= out.cols) {
                throw std::invalid_argument("col_index entry is out of range for out.cols");
            }
            if (c != j) {
                is_identity_map = false;
            }
        }
    }
    if (nt <= 0) {
        return;
    }

    const bool tiled_row_major = is_identity_map && (out.layout == tenuon::core::Layout::RowMajor);
    const std::size_t poly_stride = static_cast<std::size_t>(sources.n_verts) * 3U;
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ns);
    const bool run_par = should_run_parallel(num_threads, total_pairs, 1024);

    if (tiled_row_major && sources.n_verts == 2 && include_segments && include_rays && !target_core.use_cross_group) {
        if (total_pairs < 131072) {
            constexpr tenuon::core::Index kMaxTargetTile = 32;
            const tenuon::core::Index target_tile =
                choose_simd_target_tile(nt, effective_tile_threads(num_threads), 2, 8, kMaxTargetTile);
            const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;
            run_parallel_tiles(n_tiles, run_par, num_threads, [&](tenuon::core::Index tile_idx) {
                const tenuon::core::Index i_base = tile_idx * target_tile;
                const tenuon::core::Index tile_len =
                    (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
                const tenuon::core::Index n_vec = tile_len / 8;
                alignas(64) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
                alignas(64) double nx[kMaxTargetTile], ny[kMaxTargetTile], nz[kMaxTargetTile];
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    const auto t = targets.load(i_base + k);
                    tx[k] = t.pos.x;
                    ty[k] = t.pos.y;
                    tz[k] = t.pos.z;
                    nx[k] = t.normal.x;
                    ny[k] = t.normal.y;
                    nz[k] = t.normal.z;
                }
                double local_verts[OpenPolylineView<double>::kMaxInlineVertArrays * 3];
                alignas(64) double tmp[8];
                for (tenuon::core::Index j = 0; j < ns; ++j) {
                    const double* verts_j = load_verts_j_ptr(sources, j, poly_stride, local_verts);
                    const auto ray_d = load_ray_dir(sources.ray_dir, j, true);
                    const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
                    const double w_j = load_source_weight(sources.weight, j);
                    const __m512d rc2 = _mm512_set1_pd(rc2_j);
                    const __m512d wv = _mm512_set1_pd(w_j);
                    for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                        const tenuon::core::Index k = v * 8;
                        __m512d vx, vy, vz;
                        avx512_eval_2v_ray_seg_compact_8(
                            _mm512_load_pd(tx + k), _mm512_load_pd(ty + k), _mm512_load_pd(tz + k),
                            verts_j, ray_d, rc2, vx, vy, vz);
                        const __m512d vn = _mm512_mul_pd(
                            wv,
                            avx512_dot3(
                                vx, vy, vz,
                                _mm512_load_pd(nx + k),
                                _mm512_load_pd(ny + k),
                                _mm512_load_pd(nz + k)));
                        _mm512_store_pd(tmp, vn);
                        for (int lane = 0; lane < 8; ++lane) {
                            out.at(i_base + k + lane, j) = tmp[lane];
                        }
                    }
                    for (tenuon::core::Index k = n_vec * 8; k < tile_len; ++k) {
                        const auto v_s = eval_biot_savart_open_polyline<double, Regularization::FiniteScully>(
                            {tx[k], ty[k], tz[k]}, verts_j, 2, ray_d, rc2_j, true, true);
                        out.at(i_base + k, j) = w_j * (v_s.x * nx[k] + v_s.y * ny[k] + v_s.z * nz[k]);
                    }
                }
            }, tenuon::core::CpuSchedule::Dynamic);
            return;
        }
        const tenuon::core::Index n_octs = (nt + 7) / 8;
        run_parallel_tiles(n_octs, run_par, num_threads, [&](tenuon::core::Index q_idx) {
            const tenuon::core::Index i_base = q_idx * 8;
            const tenuon::core::Index q_len = (i_base + 8 <= nt) ? 8 : (nt - i_base);
            double local_verts[OpenPolylineView<double>::kMaxInlineVertArrays * 3];
            if (q_len == 8) {
                alignas(64) double tx_a[8], ty_a[8], tz_a[8];
                alignas(64) double nx_a[8], ny_a[8], nz_a[8];
                for (int lane = 0; lane < 8; ++lane) {
                    const auto t = targets.load(i_base + lane);
                    tx_a[lane] = t.pos.x;
                    ty_a[lane] = t.pos.y;
                    tz_a[lane] = t.pos.z;
                    nx_a[lane] = t.normal.x;
                    ny_a[lane] = t.normal.y;
                    nz_a[lane] = t.normal.z;
                }
                const __m512d tx = _mm512_load_pd(tx_a);
                const __m512d ty = _mm512_load_pd(ty_a);
                const __m512d tz = _mm512_load_pd(tz_a);
                const __m512d nx = _mm512_load_pd(nx_a);
                const __m512d ny = _mm512_load_pd(ny_a);
                const __m512d nz = _mm512_load_pd(nz_a);
                alignas(64) double tmp[8];
                for (tenuon::core::Index j = 0; j < ns; ++j) {
                    const double* verts_j = load_verts_j_ptr(sources, j, poly_stride, local_verts);
                    const auto ray_d = load_ray_dir(sources.ray_dir, j, true);
                    const __m512d rc2 = _mm512_set1_pd(load_source_rc2(sources.rc2_src, sources.scalar_rc2, j));
                    const __m512d wv = _mm512_set1_pd(load_source_weight(sources.weight, j));
                    __m512d vx, vy, vz;
                    avx512_eval_2v_ray_seg_compact_8(tx, ty, tz, verts_j, ray_d, rc2, vx, vy, vz);
                    const __m512d vn = _mm512_mul_pd(wv, avx512_dot3(vx, vy, vz, nx, ny, nz));
                    _mm512_store_pd(tmp, vn);
                    for (int lane = 0; lane < 8; ++lane) {
                        out.at(i_base + lane, j) = tmp[lane];
                    }
                }
            } else {
                for (tenuon::core::Index k = 0; k < q_len; ++k) {
                    const auto t = targets.load(i_base + k);
                    for (tenuon::core::Index j = 0; j < ns; ++j) {
                        const double* verts_j = load_verts_j_ptr(sources, j, poly_stride, local_verts);
                        const auto ray_d = load_ray_dir(sources.ray_dir, j, true);
                        const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
                        const double w_j = load_source_weight(sources.weight, j);
                        const auto v_s = eval_biot_savart_open_polyline<double, Regularization::FiniteScully>(
                            t.pos, verts_j, 2, ray_d, rc2_j, true, true);
                        out.at(i_base + k, j) = w_j * tenuon::core::dot(v_s, t.normal);
                    }
                }
            }
        }, tenuon::core::CpuSchedule::Static);
        return;
    }

    constexpr tenuon::core::Index kMaxTargetTile = 32;
    constexpr tenuon::core::Index kSrcTile = 16;
    const int eff_threads = (num_threads == 0 && total_pairs <= 40000)
        ? std::min(effective_tile_threads(0), 8)
        : num_threads;
    const tenuon::core::Index target_tile =
        choose_simd_target_tile(nt, effective_tile_threads(eff_threads), 2, 8, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;

    run_parallel_tiles(n_tiles, run_par, eff_threads, [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * target_tile;
        const tenuon::core::Index tile_len =
            (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 8;

        if (!include_segments && !include_rays) {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                for (tenuon::core::Index c = 0; c < out.cols; ++c) {
                    out.at(i_base + k, c) = 0.0;
                }
            }
            return;
        }

        alignas(64) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
        alignas(64) double nx[kMaxTargetTile], ny[kMaxTargetTile], nz[kMaxTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto tgt = targets.load(i_base + k);
            tx[k] = tgt.pos.x;
            ty[k] = tgt.pos.y;
            tz[k] = tgt.pos.z;
            nx[k] = tgt.normal.x;
            ny[k] = tgt.normal.y;
            nz[k] = tgt.normal.z;
        }

        double local_verts[OpenPolylineView<double>::kMaxInlineVertArrays * 3];
        PrecomputedSegs pre{};
        if (tiled_row_major) {
            alignas(64) double buf[kMaxTargetTile][kSrcTile];
            alignas(64) double tmp[8];
            for (tenuon::core::Index j0 = 0; j0 < ns; j0 += kSrcTile) {
                const tenuon::core::Index j_len = (j0 + kSrcTile <= ns) ? kSrcTile : (ns - j0);
                for (tenuon::core::Index jl = 0; jl < j_len; ++jl) {
                    const tenuon::core::Index j = j0 + jl;
                    const double* verts_j = load_verts_j_ptr(sources, j, poly_stride, local_verts);
                    if (include_segments) {
                        pre.fill(verts_j, sources.n_verts);
                    }
                    const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
                    const __m512d dx = _mm512_set1_pd(ray_d.x);
                    const __m512d dy = _mm512_set1_pd(ray_d.y);
                    const __m512d dz = _mm512_set1_pd(ray_d.z);
                    const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
                    const double w_j = load_source_weight(sources.weight, j);
                    const __m512d wv = _mm512_set1_pd(w_j);

                    for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                        const tenuon::core::Index k = v * 8;
                        const __m512d rc2 = avx512_load_rc2_vec(
                            rc2_j, i_base + k, j, sources.src_group, sources.src_group_i64, target_core);
                        __m512d vx, vy, vz;
                        avx512_eval_open_polyline_scully(
                            _mm512_load_pd(tx + k), _mm512_load_pd(ty + k), _mm512_load_pd(tz + k),
                            verts_j, sources.n_verts, pre, dx, dy, dz, rc2, include_segments, include_rays,
                            vx, vy, vz);
                        const __m512d vn = avx512_dot3(
                            vx, vy, vz, _mm512_load_pd(nx + k), _mm512_load_pd(ny + k), _mm512_load_pd(nz + k));
                        _mm512_store_pd(tmp, _mm512_mul_pd(wv, vn));
                        for (int lane = 0; lane < 8; ++lane) {
                            buf[k + lane][jl] = tmp[lane];
                        }
                    }
                    for (tenuon::core::Index k = n_vec * 8; k < tile_len; ++k) {
                        const double rc2_eff = effective_rc2_any(
                            rc2_j, i_base + k, j, sources.src_group, sources.src_group_i64, target_core);
                        const auto v_s = eval_biot_savart_open_polyline<double, Regularization::FiniteScully>(
                            {tx[k], ty[k], tz[k]}, verts_j, sources.n_verts, ray_d, rc2_eff,
                            include_segments, include_rays);
                        buf[k][jl] = w_j * (v_s.x * nx[k] + v_s.y * ny[k] + v_s.z * nz[k]);
                    }
                }
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    double* dst = out.ptr + out.offset(i_base + k, j0);
                    std::memcpy(dst, buf[k], static_cast<std::size_t>(j_len) * sizeof(double));
                }
            }
            return;
        }

        if (scatter) {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                for (tenuon::core::Index c = 0; c < out.cols; ++c) {
                    out.at(i_base + k, c) = 0.0;
                }
            }
        }
        alignas(64) double tmp[8];
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const double* verts_j = load_verts_j_ptr(sources, j, poly_stride, local_verts);
            if (include_segments) {
                pre.fill(verts_j, sources.n_verts);
            }
            const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
            const __m512d dx = _mm512_set1_pd(ray_d.x);
            const __m512d dy = _mm512_set1_pd(ray_d.y);
            const __m512d dz = _mm512_set1_pd(ray_d.z);
            const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
            const double w_j = load_source_weight(sources.weight, j);
            const __m512d wv = _mm512_set1_pd(w_j);
            const tenuon::core::Index dst_col = scatter ? sources.load_col_index(j) : j;

            for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                const tenuon::core::Index k = v * 8;
                const __m512d rc2 = avx512_load_rc2_vec(
                    rc2_j, i_base + k, j, sources.src_group, sources.src_group_i64, target_core);
                __m512d vx, vy, vz;
                avx512_eval_open_polyline_scully(
                    _mm512_load_pd(tx + k), _mm512_load_pd(ty + k), _mm512_load_pd(tz + k),
                    verts_j, sources.n_verts, pre, dx, dy, dz, rc2, include_segments, include_rays,
                    vx, vy, vz);
                const __m512d vn = avx512_dot3(
                    vx, vy, vz, _mm512_load_pd(nx + k), _mm512_load_pd(ny + k), _mm512_load_pd(nz + k));
                _mm512_store_pd(tmp, _mm512_mul_pd(wv, vn));
                if (scatter) {
                    for (int lane = 0; lane < 8; ++lane) {
                        out.at(i_base + k + lane, dst_col) += tmp[lane];
                    }
                } else {
                    for (int lane = 0; lane < 8; ++lane) {
                        out.at(i_base + k + lane, dst_col) = tmp[lane];
                    }
                }
            }
            for (tenuon::core::Index k = n_vec * 8; k < tile_len; ++k) {
                const double rc2_eff = effective_rc2_any(
                    rc2_j, i_base + k, j, sources.src_group, sources.src_group_i64, target_core);
                const auto v_s = eval_biot_savart_open_polyline<double, Regularization::FiniteScully>(
                    {tx[k], ty[k], tz[k]}, verts_j, sources.n_verts, ray_d, rc2_eff,
                    include_segments, include_rays);
                const double val = w_j * (v_s.x * nx[k] + v_s.y * ny[k] + v_s.z * nz[k]);
                if (scatter) {
                    out.at(i_base + k, dst_col) += val;
                } else {
                    out.at(i_base + k, dst_col) = val;
                }
            }
        }
    }, tenuon::core::CpuSchedule::Dynamic);
#endif
}

void biot_savart_open_polyline_tensor_cpu_avx512(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    double* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays,
    int num_threads) {
#if !TENUON_HAVE_AVX512_DISPATCH
    biot_savart_open_polyline_tensor_cpu_avx2(
        targets, sources, target_core, out, include_segments, include_rays, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    validate_open_polyline_args(sources, include_rays);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0 || ns <= 0) {
        return;
    }

    const std::size_t poly_stride = static_cast<std::size_t>(sources.n_verts) * 3U;
    const std::size_t row_stride = static_cast<std::size_t>(ns) * 3U;
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ns);
    const bool run_par = should_run_parallel(num_threads, total_pairs, 1024);

    if (sources.n_verts == 2 && include_segments && include_rays && !target_core.use_cross_group) {
        if (total_pairs < 131072) {
            constexpr tenuon::core::Index kMaxTargetTile = 32;
            const tenuon::core::Index target_tile =
                choose_simd_target_tile(nt, effective_tile_threads(num_threads), 2, 8, kMaxTargetTile);
            const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;
            run_parallel_tiles(n_tiles, run_par, num_threads, [&](tenuon::core::Index tile_idx) {
                const tenuon::core::Index i_base = tile_idx * target_tile;
                const tenuon::core::Index tile_len =
                    (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
                const tenuon::core::Index n_vec = tile_len / 8;
                alignas(64) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    const auto p = targets.load(i_base + k);
                    tx[k] = p.x;
                    ty[k] = p.y;
                    tz[k] = p.z;
                }
                double local_verts[OpenPolylineView<double>::kMaxInlineVertArrays * 3];
                alignas(64) double ux[8], uy[8], uz[8];
                for (tenuon::core::Index j = 0; j < ns; ++j) {
                    const double* verts_j = load_verts_j_ptr(sources, j, poly_stride, local_verts);
                    const auto ray_d = load_ray_dir(sources.ray_dir, j, true);
                    const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
                    const double w_j = load_source_weight(sources.weight, j);
                    const __m512d rc2 = _mm512_set1_pd(rc2_j);
                    const __m512d wv = _mm512_set1_pd(w_j);
                    const std::size_t col = static_cast<std::size_t>(j) * 3U;
                    for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                        const tenuon::core::Index k = v * 8;
                        __m512d vx, vy, vz;
                        avx512_eval_2v_ray_seg_compact_8(
                            _mm512_load_pd(tx + k), _mm512_load_pd(ty + k), _mm512_load_pd(tz + k),
                            verts_j, ray_d, rc2, vx, vy, vz);
                        _mm512_store_pd(ux, _mm512_mul_pd(vx, wv));
                        _mm512_store_pd(uy, _mm512_mul_pd(vy, wv));
                        _mm512_store_pd(uz, _mm512_mul_pd(vz, wv));
                        for (int lane = 0; lane < 8; ++lane) {
                            double* dst = out + static_cast<std::size_t>(i_base + k + lane) * row_stride + col;
                            dst[0] = ux[lane];
                            dst[1] = uy[lane];
                            dst[2] = uz[lane];
                        }
                    }
                    for (tenuon::core::Index k = n_vec * 8; k < tile_len; ++k) {
                        const auto v_s = eval_biot_savart_open_polyline<double, Regularization::FiniteScully>(
                            {tx[k], ty[k], tz[k]}, verts_j, 2, ray_d, rc2_j, true, true) * w_j;
                        double* dst = out + static_cast<std::size_t>(i_base + k) * row_stride + col;
                        dst[0] = v_s.x;
                        dst[1] = v_s.y;
                        dst[2] = v_s.z;
                    }
                }
            }, tenuon::core::CpuSchedule::Dynamic);
            return;
        }
        const tenuon::core::Index n_octs = (nt + 7) / 8;
        run_parallel_tiles(n_octs, run_par, num_threads, [&](tenuon::core::Index q_idx) {
            const tenuon::core::Index i_base = q_idx * 8;
            const tenuon::core::Index q_len = (i_base + 8 <= nt) ? 8 : (nt - i_base);
            double local_verts[OpenPolylineView<double>::kMaxInlineVertArrays * 3];
            if (q_len == 8) {
                alignas(64) double tx_a[8], ty_a[8], tz_a[8];
                for (int lane = 0; lane < 8; ++lane) {
                    const auto p = targets.load(i_base + lane);
                    tx_a[lane] = p.x;
                    ty_a[lane] = p.y;
                    tz_a[lane] = p.z;
                }
                const __m512d tx = _mm512_load_pd(tx_a);
                const __m512d ty = _mm512_load_pd(ty_a);
                const __m512d tz = _mm512_load_pd(tz_a);
                alignas(64) double ux[8], uy[8], uz[8];
                for (tenuon::core::Index j = 0; j < ns; ++j) {
                    const double* verts_j = load_verts_j_ptr(sources, j, poly_stride, local_verts);
                    const auto ray_d = load_ray_dir(sources.ray_dir, j, true);
                    const __m512d rc2 = _mm512_set1_pd(load_source_rc2(sources.rc2_src, sources.scalar_rc2, j));
                    const __m512d wv = _mm512_set1_pd(load_source_weight(sources.weight, j));
                    __m512d vx, vy, vz;
                    avx512_eval_2v_ray_seg_compact_8(tx, ty, tz, verts_j, ray_d, rc2, vx, vy, vz);
                    _mm512_store_pd(ux, _mm512_mul_pd(vx, wv));
                    _mm512_store_pd(uy, _mm512_mul_pd(vy, wv));
                    _mm512_store_pd(uz, _mm512_mul_pd(vz, wv));
                    const std::size_t col = static_cast<std::size_t>(j) * 3U;
                    for (int lane = 0; lane < 8; ++lane) {
                        double* dst = out + static_cast<std::size_t>(i_base + lane) * row_stride + col;
                        dst[0] = ux[lane];
                        dst[1] = uy[lane];
                        dst[2] = uz[lane];
                    }
                }
            } else {
                for (tenuon::core::Index k = 0; k < q_len; ++k) {
                    const auto p = targets.load(i_base + k);
                    double* row_dst = out + static_cast<std::size_t>(i_base + k) * row_stride;
                    for (tenuon::core::Index j = 0; j < ns; ++j) {
                        const double* verts_j = load_verts_j_ptr(sources, j, poly_stride, local_verts);
                        const auto ray_d = load_ray_dir(sources.ray_dir, j, true);
                        const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
                        const double w_j = load_source_weight(sources.weight, j);
                        const auto v_s = eval_biot_savart_open_polyline<double, Regularization::FiniteScully>(
                            p, verts_j, 2, ray_d, rc2_j, true, true) * w_j;
                        const std::size_t col = static_cast<std::size_t>(j) * 3U;
                        row_dst[col + 0U] = v_s.x;
                        row_dst[col + 1U] = v_s.y;
                        row_dst[col + 2U] = v_s.z;
                    }
                }
            }
        }, tenuon::core::CpuSchedule::Static);
        return;
    }

    constexpr tenuon::core::Index kMaxTargetTile = 32;
    constexpr tenuon::core::Index kSrcTile = 8;
    const int eff_threads = (num_threads == 0 && total_pairs <= 40000)
        ? std::min(effective_tile_threads(0), 8)
        : num_threads;
    const tenuon::core::Index target_tile =
        choose_simd_target_tile(nt, effective_tile_threads(eff_threads), 2, 8, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;

    run_parallel_tiles(n_tiles, run_par, eff_threads, [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * target_tile;
        const tenuon::core::Index tile_len =
            (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 8;

        if (!include_segments && !include_rays) {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                double* row_out = out + static_cast<std::size_t>(i_base + k) * row_stride;
                std::memset(row_out, 0, row_stride * sizeof(double));
            }
            return;
        }

        alignas(64) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto p = targets.load(i_base + k);
            tx[k] = p.x;
            ty[k] = p.y;
            tz[k] = p.z;
        }

        alignas(64) double buf[kMaxTargetTile][kSrcTile * 3];
        alignas(64) double ux[8], uy[8], uz[8];
        double local_verts[OpenPolylineView<double>::kMaxInlineVertArrays * 3];
        PrecomputedSegs pre{};
        for (tenuon::core::Index j0 = 0; j0 < ns; j0 += kSrcTile) {
            const tenuon::core::Index j_len = (j0 + kSrcTile <= ns) ? kSrcTile : (ns - j0);
            for (tenuon::core::Index jl = 0; jl < j_len; ++jl) {
                const tenuon::core::Index j = j0 + jl;
                const double* verts_j = load_verts_j_ptr(sources, j, poly_stride, local_verts);
                if (include_segments) {
                    pre.fill(verts_j, sources.n_verts);
                }
                const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
                const __m512d dx = _mm512_set1_pd(ray_d.x);
                const __m512d dy = _mm512_set1_pd(ray_d.y);
                const __m512d dz = _mm512_set1_pd(ray_d.z);
                const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
                const double w_j = load_source_weight(sources.weight, j);
                const __m512d wv = _mm512_set1_pd(w_j);
                const std::size_t buf_off = static_cast<std::size_t>(jl) * 3U;

                for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                    const tenuon::core::Index k = v * 8;
                    const __m512d rc2 = avx512_load_rc2_vec(
                        rc2_j, i_base + k, j, sources.src_group, sources.src_group_i64, target_core);
                    __m512d vx, vy, vz;
                    avx512_eval_open_polyline_scully(
                        _mm512_load_pd(tx + k), _mm512_load_pd(ty + k), _mm512_load_pd(tz + k),
                        verts_j, sources.n_verts, pre, dx, dy, dz, rc2, include_segments, include_rays,
                        vx, vy, vz);
                    _mm512_store_pd(ux, _mm512_mul_pd(vx, wv));
                    _mm512_store_pd(uy, _mm512_mul_pd(vy, wv));
                    _mm512_store_pd(uz, _mm512_mul_pd(vz, wv));
                    for (int lane = 0; lane < 8; ++lane) {
                        double* dst = buf[k + lane] + buf_off;
                        dst[0] = ux[lane];
                        dst[1] = uy[lane];
                        dst[2] = uz[lane];
                    }
                }
                for (tenuon::core::Index k = n_vec * 8; k < tile_len; ++k) {
                    const double rc2_eff = effective_rc2_any(
                        rc2_j, i_base + k, j, sources.src_group, sources.src_group_i64, target_core);
                    const auto v_s = eval_biot_savart_open_polyline<double, Regularization::FiniteScully>(
                        {tx[k], ty[k], tz[k]}, verts_j, sources.n_verts, ray_d, rc2_eff,
                        include_segments, include_rays) * w_j;
                    double* dst = buf[k] + buf_off;
                    dst[0] = v_s.x;
                    dst[1] = v_s.y;
                    dst[2] = v_s.z;
                }
            }
            const std::size_t j_bytes = static_cast<std::size_t>(j_len) * 3U * sizeof(double);
            const std::size_t j_col_off = static_cast<std::size_t>(j0) * 3U;
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                double* row_dst = out + static_cast<std::size_t>(i_base + k) * row_stride + j_col_off;
                std::memcpy(row_dst, buf[k], j_bytes);
            }
        }
    }, tenuon::core::CpuSchedule::Dynamic);
#endif
}

}  // namespace tenuon::ops::detail
