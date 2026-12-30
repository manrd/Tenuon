// Author: Manuel Alejandro Rodriguez Diaz, PhD
#include "tenuon/ops/biot_savart_avx2.hpp"
#include "tenuon/ops/cpu_tile_utils.hpp"

#include <cstring>
#include <stdexcept>

#ifndef TENUON_HAVE_AVX2_DISPATCH
#define TENUON_HAVE_AVX2_DISPATCH 0
#endif

#if TENUON_HAVE_AVX2_DISPATCH
#include <immintrin.h>
#endif

namespace tenuon::ops::detail {

namespace {

#if TENUON_HAVE_AVX2_DISPATCH

inline __m256d avx2_select(__m256d mask, __m256d a, __m256d b) noexcept {
    return _mm256_blendv_pd(b, a, mask);
}

inline __m256d avx2_dot3(
    __m256d ax, __m256d ay, __m256d az,
    __m256d bx, __m256d by, __m256d bz) noexcept {
    return _mm256_fmadd_pd(az, bz, _mm256_fmadd_pd(ay, by, _mm256_mul_pd(ax, bx)));
}

inline void avx2_cross3(
    __m256d ax, __m256d ay, __m256d az,
    __m256d bx, __m256d by, __m256d bz,
    __m256d& cx, __m256d& cy, __m256d& cz) noexcept {
    cx = _mm256_fmsub_pd(ay, bz, _mm256_mul_pd(az, by));
    cy = _mm256_fmsub_pd(az, bx, _mm256_mul_pd(ax, bz));
    cz = _mm256_fmsub_pd(ax, by, _mm256_mul_pd(ay, bx));
}

/// Cross product r1 x r2 as r0 x r1 or r0 x r2 with the shorter displacement (see segment_cross
/// in biot_savart.cuh). size1 and size2 are |r1| and |r2|, or their squares.
inline void avx2_segment_cross3(
    __m256d r0x, __m256d r0y, __m256d r0z,
    __m256d r1x, __m256d r1y, __m256d r1z, __m256d size1,
    __m256d r2x, __m256d r2y, __m256d r2z, __m256d size2,
    __m256d& cx, __m256d& cy, __m256d& cz) noexcept {
    const __m256d first = _mm256_cmp_pd(size1, size2, _CMP_LE_OQ);
    const __m256d rx = _mm256_blendv_pd(r2x, r1x, first);
    const __m256d ry = _mm256_blendv_pd(r2y, r1y, first);
    const __m256d rz = _mm256_blendv_pd(r2z, r1z, first);
    avx2_cross3(r0x, r0y, r0z, rx, ry, rz, cx, cy, cz);
}

inline __m256d avx2_load_rc2_vec(
    double rc2_j,
    tenuon::core::Index i_base,
    tenuon::core::Index j,
    const std::int32_t* sg32,
    const std::int64_t* sg64,
    const TargetCoreView<double>& target_core) noexcept {
    const bool has_tg = (target_core.target_group != nullptr) || (target_core.target_group_i64 != nullptr);
    const bool has_sg = (sg32 != nullptr) || (sg64 != nullptr);
    if (!target_core.use_cross_group || !has_tg || target_core.target_rc2 == nullptr || !has_sg) {
        return _mm256_set1_pd(rc2_j);
    }
    const std::int64_t sg = load_group_id(sg32, sg64, j);
    const std::int64_t tg0 = load_group_id(target_core.target_group, target_core.target_group_i64, i_base + 0);
    const std::int64_t tg1 = load_group_id(target_core.target_group, target_core.target_group_i64, i_base + 1);
    const std::int64_t tg2 = load_group_id(target_core.target_group, target_core.target_group_i64, i_base + 2);
    const std::int64_t tg3 = load_group_id(target_core.target_group, target_core.target_group_i64, i_base + 3);
    const double r0 = rc2_j + ((tg0 != sg) ? target_core.target_rc2[i_base + 0] : 0.0);
    const double r1 = rc2_j + ((tg1 != sg) ? target_core.target_rc2[i_base + 1] : 0.0);
    const double r2 = rc2_j + ((tg2 != sg) ? target_core.target_rc2[i_base + 2] : 0.0);
    const double r3 = rc2_j + ((tg3 != sg) ? target_core.target_rc2[i_base + 3] : 0.0);
    return _mm256_set_pd(r3, r2, r1, r0);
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

inline bool avx2_all_safe_range(__m256d v) noexcept {
    const __m256d lo = _mm256_set1_pd(1.0e-250);
    const __m256d hi = _mm256_set1_pd(1.0e250);
    const __m256d ok = _mm256_and_pd(
        _mm256_cmp_pd(v, lo, _CMP_GT_OQ),
        _mm256_cmp_pd(v, hi, _CMP_LT_OQ));
    return _mm256_movemask_pd(ok) == 0xF;
}

inline void avx2_eval_segment_scully_from_r(
    __m256d r1x, __m256d r1y, __m256d r1z, __m256d d1_raw, __m256d n1,
    __m256d r2x, __m256d r2y, __m256d r2z, __m256d d2_raw, __m256d n2,
    __m256d r0x, __m256d r0y, __m256d r0z, __m256d r0_sq,
    __m256d rc2,
    __m256d& accx, __m256d& accy, __m256d& accz) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());

    __m256d cx, cy, cz;
    avx2_segment_cross3(r0x, r0y, r0z, r1x, r1y, r1z, d1_raw, r2x, r2y, r2z, d2_raw, cx, cy, cz);
    const __m256d cr2 = avx2_dot3(cx, cy, cz, cx, cy, cz);
    const __m256d d1 = _mm256_add_pd(d1_raw, eps);
    const __m256d d2 = _mm256_add_pd(d2_raw, eps);
    const __m256d nn = _mm256_mul_pd(n1, n2);
    const __m256d dt = avx2_dot3(r1x, r1y, r1z, r2x, r2y, r2z);
    const __m256d d01 = avx2_dot3(r0x, r0y, r0z, r1x, r1y, r1z);
    const __m256d d02 = avx2_dot3(r0x, r0y, r0z, r2x, r2y, r2z);
    const __m256d n1_p_n2 = _mm256_add_pd(n1, n2);
    const __m256d e = _mm256_add_pd(nn, dt);

    const __m256d m_d01_neg = _mm256_cmp_pd(d01, zero, _CMP_LT_OQ);
    const __m256d m_d02_pos = _mm256_cmp_pd(d02, zero, _CMP_GT_OQ);
    const __m256d m_ext = _mm256_or_pd(m_d01_neg, m_d02_pos);
    const int ext_mask = _mm256_movemask_pd(m_ext);

    __m256d k;
    if (ext_mask == 0xF) {
        const __m256d big_d2 = avx2_select(m_d01_neg, d1, d2);
        const __m256d a_den = _mm256_mul_pd(nn, e);
        const __m256d b_den = _mm256_add_pd(big_d2, rc2);
        const __m256d merged = _mm256_mul_pd(a_den, b_den);
        if (avx2_all_safe_range(merged) &&
            _mm256_movemask_pd(_mm256_cmp_pd(e, eps, _CMP_GT_OQ)) == 0xF) {
            k = _mm256_div_pd(_mm256_mul_pd(n1_p_n2, big_d2), merged);
        } else {
            const __m256d scully = _mm256_div_pd(big_d2, _mm256_max_pd(b_den, eps));
            const __m256d k_raw = _mm256_mul_pd(_mm256_div_pd(n1_p_n2, _mm256_max_pd(a_den, eps)), scully);
            k = avx2_select(_mm256_cmp_pd(e, eps, _CMP_GT_OQ), k_raw, zero);
        }
    } else if (ext_mask == 0x0) {
        const __m256d denom = _mm256_fmadd_pd(rc2, r0_sq, cr2);
        const __m256d m_dt_ge = _mm256_cmp_pd(dt, zero, _CMP_GE_OQ);
        const int dt_mask = _mm256_movemask_pd(m_dt_ge);
        if (dt_mask == 0xF) {
            const __m256d merged = _mm256_mul_pd(_mm256_mul_pd(nn, e), denom);
            if (avx2_all_safe_range(merged) &&
                _mm256_movemask_pd(_mm256_cmp_pd(nn, eps, _CMP_GT_OQ)) == 0xF) {
                k = _mm256_div_pd(_mm256_mul_pd(n1_p_n2, cr2), merged);
            } else {
                const __m256d proj = _mm256_div_pd(
                    _mm256_mul_pd(n1_p_n2, cr2),
                    _mm256_mul_pd(_mm256_max_pd(nn, eps), _mm256_max_pd(e, eps)));
                const __m256d m_ok = _mm256_and_pd(
                    _mm256_cmp_pd(denom, eps, _CMP_GT_OQ),
                    _mm256_cmp_pd(nn, eps, _CMP_GT_OQ));
                k = avx2_select(m_ok, _mm256_div_pd(proj, _mm256_max_pd(denom, eps)), zero);
            }
        } else if (dt_mask == 0x0) {
            const __m256d merged = _mm256_mul_pd(nn, denom);
            if (avx2_all_safe_range(merged)) {
                k = _mm256_div_pd(_mm256_mul_pd(n1_p_n2, _mm256_sub_pd(nn, dt)), merged);
            } else {
                const __m256d proj = _mm256_div_pd(
                    _mm256_mul_pd(n1_p_n2, _mm256_sub_pd(nn, dt)),
                    _mm256_max_pd(nn, eps));
                const __m256d m_ok = _mm256_and_pd(
                    _mm256_cmp_pd(denom, eps, _CMP_GT_OQ),
                    _mm256_cmp_pd(nn, eps, _CMP_GT_OQ));
                k = avx2_select(m_ok, _mm256_div_pd(proj, _mm256_max_pd(denom, eps)), zero);
            }
        } else {
            const __m256d nn_safe = _mm256_max_pd(nn, eps);
            const __m256d e_safe = _mm256_max_pd(e, eps);
            const __m256d proj_pos = _mm256_div_pd(_mm256_mul_pd(n1_p_n2, cr2), _mm256_mul_pd(nn_safe, e_safe));
            const __m256d proj_neg = _mm256_div_pd(_mm256_mul_pd(n1_p_n2, _mm256_sub_pd(nn, dt)), nn_safe);
            const __m256d proj = avx2_select(m_dt_ge, proj_pos, proj_neg);
            const __m256d k_raw = _mm256_div_pd(proj, _mm256_max_pd(denom, eps));
            const __m256d m_ok = _mm256_and_pd(
                _mm256_cmp_pd(denom, eps, _CMP_GT_OQ),
                _mm256_cmp_pd(nn, eps, _CMP_GT_OQ));
            k = avx2_select(m_ok, k_raw, zero);
        }
    } else {
        const __m256d big_d2 = avx2_select(m_d01_neg, d1, d2);
        const __m256d scully = _mm256_div_pd(big_d2, _mm256_max_pd(_mm256_add_pd(big_d2, rc2), eps));
        const __m256d ext_den = _mm256_max_pd(_mm256_mul_pd(nn, e), eps);
        const __m256d k_ext_raw = _mm256_mul_pd(_mm256_div_pd(n1_p_n2, ext_den), scully);
        const __m256d k_ext = avx2_select(_mm256_cmp_pd(e, eps, _CMP_GT_OQ), k_ext_raw, zero);

        const __m256d nn_safe = _mm256_max_pd(nn, eps);
        const __m256d e_safe = _mm256_max_pd(e, eps);
        const __m256d proj_pos = _mm256_div_pd(_mm256_mul_pd(n1_p_n2, cr2), _mm256_mul_pd(nn_safe, e_safe));
        const __m256d proj_neg = _mm256_div_pd(_mm256_mul_pd(n1_p_n2, _mm256_sub_pd(nn, dt)), nn_safe);
        const __m256d proj = avx2_select(_mm256_cmp_pd(dt, zero, _CMP_GE_OQ), proj_pos, proj_neg);
        const __m256d denom = _mm256_fmadd_pd(rc2, r0_sq, cr2);
        const __m256d k_int_raw = _mm256_div_pd(proj, _mm256_max_pd(denom, eps));
        const __m256d m_int_ok = _mm256_and_pd(
            _mm256_cmp_pd(denom, eps, _CMP_GT_OQ),
            _mm256_cmp_pd(nn, eps, _CMP_GT_OQ));
        const __m256d k_int = avx2_select(m_int_ok, k_int_raw, zero);

        k = avx2_select(m_ext, k_ext, k_int);
    }

    accx = _mm256_fmadd_pd(cx, k, accx);
    accy = _mm256_fmadd_pd(cy, k, accy);
    accz = _mm256_fmadd_pd(cz, k, accz);
}

inline void avx2_eval_ray_scully_from_r(
    __m256d rx, __m256d ry, __m256d rz, __m256d d2_raw, __m256d rn,
    __m256d dx, __m256d dy, __m256d dz,
    __m256d rc2,
    bool negate,
    __m256d& accx, __m256d& accy, __m256d& accz) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());

    __m256d cx, cy, cz;
    avx2_cross3(dx, dy, dz, rx, ry, rz, cx, cy, cz);
    const __m256d cr2 = avx2_dot3(cx, cy, cz, cx, cy, cz);
    const __m256d a = avx2_dot3(dx, dy, dz, rx, ry, rz);
    const __m256d d2 = _mm256_add_pd(d2_raw, eps);

    const __m256d m_neg = _mm256_cmp_pd(a, zero, _CMP_LT_OQ);
    const int neg_mask = _mm256_movemask_pd(m_neg);

    __m256d k;
    if (neg_mask == 0xF) {
        const __m256d e = _mm256_mul_pd(rn, _mm256_sub_pd(rn, a));
        const __m256d d2_rc2 = _mm256_add_pd(d2, rc2);
        const __m256d merged = _mm256_mul_pd(e, d2_rc2);
        if (avx2_all_safe_range(merged) &&
            _mm256_movemask_pd(_mm256_cmp_pd(e, eps, _CMP_GT_OQ)) == 0xF) {
            k = _mm256_div_pd(d2, merged);
        } else {
            const __m256d k_raw = _mm256_mul_pd(
                _mm256_div_pd(one, _mm256_max_pd(e, eps)),
                _mm256_div_pd(d2, _mm256_max_pd(d2_rc2, eps)));
            k = avx2_select(_mm256_cmp_pd(e, eps, _CMP_GT_OQ), k_raw, zero);
        }
    } else if (neg_mask == 0x0) {
        const __m256d denom = _mm256_add_pd(cr2, rc2);
        const __m256d merged = _mm256_mul_pd(rn, denom);
        if (avx2_all_safe_range(merged) &&
            _mm256_movemask_pd(_mm256_cmp_pd(rn, eps, _CMP_GT_OQ)) == 0xF &&
            _mm256_movemask_pd(_mm256_cmp_pd(denom, eps, _CMP_GT_OQ)) == 0xF) {
            k = _mm256_div_pd(_mm256_add_pd(rn, a), merged);
        } else {
            const __m256d k_raw = _mm256_div_pd(
                _mm256_add_pd(one, _mm256_div_pd(a, _mm256_max_pd(rn, eps))),
                _mm256_max_pd(denom, eps));
            k = avx2_select(_mm256_cmp_pd(denom, eps, _CMP_GT_OQ), k_raw, zero);
        }
    } else {
        const __m256d e = _mm256_mul_pd(rn, _mm256_sub_pd(rn, a));
        const __m256d k_neg_raw = _mm256_mul_pd(
            _mm256_div_pd(one, _mm256_max_pd(e, eps)),
            _mm256_div_pd(d2, _mm256_max_pd(_mm256_add_pd(d2, rc2), eps)));
        const __m256d k_neg = avx2_select(_mm256_cmp_pd(e, eps, _CMP_GT_OQ), k_neg_raw, zero);

        const __m256d denom = _mm256_add_pd(cr2, rc2);
        const __m256d k_pos_raw = _mm256_div_pd(
            _mm256_add_pd(one, _mm256_div_pd(a, _mm256_max_pd(rn, eps))),
            _mm256_max_pd(denom, eps));
        const __m256d k_pos = avx2_select(_mm256_cmp_pd(denom, eps, _CMP_GT_OQ), k_pos_raw, zero);
        k = avx2_select(m_neg, k_neg, k_pos);
    }

    if (negate) {
        accx = _mm256_fnmadd_pd(cx, k, accx);
        accy = _mm256_fnmadd_pd(cy, k, accy);
        accz = _mm256_fnmadd_pd(cz, k, accz);
    } else {
        accx = _mm256_fmadd_pd(cx, k, accx);
        accy = _mm256_fmadd_pd(cy, k, accy);
        accz = _mm256_fmadd_pd(cz, k, accz);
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

inline void avx2_eval_open_polyline_scully(
    __m256d tx, __m256d ty, __m256d tz,
    const double* TENUON_RESTRICT verts_j,
    tenuon::core::Index n_verts,
    const PrecomputedSegs& pre,
    __m256d dx, __m256d dy, __m256d dz,
    __m256d rc2_eff,
    bool include_segments,
    bool include_rays,
    __m256d& out_x, __m256d& out_y, __m256d& out_z) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m256d inv_4pi = _mm256_set1_pd(tenuon::core::Math<double>::inv_4pi());

    __m256d accx = zero;
    __m256d accy = zero;
    __m256d accz = zero;

    if (!include_segments && include_rays) {
        const __m256d rx0 = _mm256_sub_pd(tx, _mm256_set1_pd(verts_j[0]));
        const __m256d ry0 = _mm256_sub_pd(ty, _mm256_set1_pd(verts_j[1]));
        const __m256d rz0 = _mm256_sub_pd(tz, _mm256_set1_pd(verts_j[2]));
        const __m256d d0 = avx2_dot3(rx0, ry0, rz0, rx0, ry0, rz0);
        const __m256d n0 = _mm256_sqrt_pd(_mm256_add_pd(d0, eps));
        avx2_eval_ray_scully_from_r(rx0, ry0, rz0, d0, n0, dx, dy, dz, rc2_eff, true, accx, accy, accz);

        const std::size_t last = static_cast<std::size_t>(n_verts - 1) * 3U;
        const __m256d rxl = _mm256_sub_pd(tx, _mm256_set1_pd(verts_j[last]));
        const __m256d ryl = _mm256_sub_pd(ty, _mm256_set1_pd(verts_j[last + 1U]));
        const __m256d rzl = _mm256_sub_pd(tz, _mm256_set1_pd(verts_j[last + 2U]));
        const __m256d dl = avx2_dot3(rxl, ryl, rzl, rxl, ryl, rzl);
        const __m256d nl = _mm256_sqrt_pd(_mm256_add_pd(dl, eps));
        avx2_eval_ray_scully_from_r(rxl, ryl, rzl, dl, nl, dx, dy, dz, rc2_eff, false, accx, accy, accz);

        out_x = _mm256_mul_pd(accx, inv_4pi);
        out_y = _mm256_mul_pd(accy, inv_4pi);
        out_z = _mm256_mul_pd(accz, inv_4pi);
        return;
    }

    double vpx = verts_j[0];
    double vpy = verts_j[1];
    double vpz = verts_j[2];
    __m256d rpx = _mm256_sub_pd(tx, _mm256_set1_pd(vpx));
    __m256d rpy = _mm256_sub_pd(ty, _mm256_set1_pd(vpy));
    __m256d rpz = _mm256_sub_pd(tz, _mm256_set1_pd(vpz));
    __m256d dp = avx2_dot3(rpx, rpy, rpz, rpx, rpy, rpz);
    __m256d np_ = _mm256_sqrt_pd(_mm256_add_pd(dp, eps));

    if (include_rays) {
        avx2_eval_ray_scully_from_r(rpx, rpy, rpz, dp, np_, dx, dy, dz, rc2_eff, true, accx, accy, accz);
    }

    for (tenuon::core::Index m = 1; m < n_verts; ++m) {
        const std::size_t off = static_cast<std::size_t>(m) * 3U;
        const double vcx = verts_j[off];
        const double vcy = verts_j[off + 1U];
        const double vcz = verts_j[off + 2U];
        const __m256d rcx = _mm256_sub_pd(tx, _mm256_set1_pd(vcx));
        const __m256d rcy = _mm256_sub_pd(ty, _mm256_set1_pd(vcy));
        const __m256d rcz = _mm256_sub_pd(tz, _mm256_set1_pd(vcz));
        const __m256d dc = avx2_dot3(rcx, rcy, rcz, rcx, rcy, rcz);
        const __m256d nc = _mm256_sqrt_pd(_mm256_add_pd(dc, eps));
        const double r0x = pre.valid ? pre.r0x[m - 1] : (vcx - vpx);
        const double r0y = pre.valid ? pre.r0y[m - 1] : (vcy - vpy);
        const double r0z = pre.valid ? pre.r0z[m - 1] : (vcz - vpz);
        const double r0_sq = pre.valid ? pre.r0_sq[m - 1] : (r0x * r0x + r0y * r0y + r0z * r0z);
        if (r0_sq > 0.0) {
            avx2_eval_segment_scully_from_r(
                rpx, rpy, rpz, dp, np_,
                rcx, rcy, rcz, dc, nc,
                _mm256_set1_pd(r0x), _mm256_set1_pd(r0y), _mm256_set1_pd(r0z),
                _mm256_set1_pd(r0_sq),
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
        avx2_eval_ray_scully_from_r(rpx, rpy, rpz, dp, np_, dx, dy, dz, rc2_eff, false, accx, accy, accz);
    }

    out_x = _mm256_mul_pd(accx, inv_4pi);
    out_y = _mm256_mul_pd(accy, inv_4pi);
    out_z = _mm256_mul_pd(accz, inv_4pi);
}

/// Compact 4-wide AVX2+FMA3 FiniteScully segment kernel for 2-vertex ray-segment paths.
inline void avx2_seg_scully_compact_4(
    __m256d r1x, __m256d r1y, __m256d r1z,
    __m256d r2x, __m256d r2y, __m256d r2z,
    double r0x_s, double r0y_s, double r0z_s,
    __m256d n1, __m256d n2,
    __m256d rc2,
    __m256d& vx, __m256d& vy, __m256d& vz) noexcept {
    if (r0x_s == 0.0 && r0y_s == 0.0 && r0z_s == 0.0) {
        return;
    }
    const __m256d zero = _mm256_setzero_pd();
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m256d inv_4pi = _mm256_set1_pd(tenuon::core::Math<double>::inv_4pi());
    const __m256d r0x = _mm256_set1_pd(r0x_s);
    const __m256d r0y = _mm256_set1_pd(r0y_s);
    const __m256d r0z = _mm256_set1_pd(r0z_s);
    const __m256d r0_sq = _mm256_set1_pd(r0x_s * r0x_s + r0y_s * r0y_s + r0z_s * r0z_s);

    __m256d cx, cy, cz;
    avx2_segment_cross3(r0x, r0y, r0z, r1x, r1y, r1z, n1, r2x, r2y, r2z, n2, cx, cy, cz);

    const __m256d d01 = _mm256_fmadd_pd(r0z, r1z, _mm256_fmadd_pd(r0y, r1y, _mm256_mul_pd(r0x, r1x)));
    const __m256d d02 = _mm256_fmadd_pd(r0z, r2z, _mm256_fmadd_pd(r0y, r2y, _mm256_mul_pd(r0x, r2x)));
    const __m256d before = _mm256_cmp_pd(d01, zero, _CMP_LT_OQ);
    const __m256d after = _mm256_cmp_pd(d02, zero, _CMP_GT_OQ);
    const __m256d ext_mask = _mm256_or_pd(before, after);
    const int ext_bits = _mm256_movemask_pd(ext_mask);

    const __m256d nn = _mm256_mul_pd(n1, n2);
    const __m256d sum_n = _mm256_add_pd(n1, n2);
    const __m256d dt = _mm256_fmadd_pd(r1z, r2z, _mm256_fmadd_pd(r1y, r2y, _mm256_mul_pd(r1x, r2x)));

    __m256d k_ext = zero;
    if (ext_bits != 0) {
        const __m256d d1 = _mm256_fmadd_pd(r1z, r1z, _mm256_fmadd_pd(r1y, r1y, _mm256_fmadd_pd(r1x, r1x, eps)));
        const __m256d d2 = _mm256_fmadd_pd(r2z, r2z, _mm256_fmadd_pd(r2y, r2y, _mm256_fmadd_pd(r2x, r2x, eps)));
        const __m256d dd = _mm256_blendv_pd(d2, d1, before);
        const __m256d e = _mm256_add_pd(nn, dt);
        const __m256d valid_e = _mm256_cmp_pd(e, eps, _CMP_GT_OQ);
        const __m256d safe_den = _mm256_max_pd(_mm256_mul_pd(nn, e), eps);
        const __m256d scully = _mm256_div_pd(dd, _mm256_add_pd(dd, rc2));
        k_ext = _mm256_and_pd(valid_e, _mm256_mul_pd(inv_4pi, _mm256_mul_pd(_mm256_div_pd(sum_n, safe_den), scully)));
    }

    __m256d k_int = zero;
    if (ext_bits != 0xF) {
        const __m256d cr2 = _mm256_fmadd_pd(cz, cz, _mm256_fmadd_pd(cy, cy, _mm256_mul_pd(cx, cx)));
        const __m256d denom = _mm256_fmadd_pd(rc2, r0_sq, cr2);
        const __m256d valid_d = _mm256_and_pd(
            _mm256_cmp_pd(denom, eps, _CMP_GT_OQ),
            _mm256_cmp_pd(nn, eps, _CMP_GT_OQ));
        const __m256d safe_nn = _mm256_max_pd(nn, eps);
        const __m256d dt_nonneg = _mm256_cmp_pd(dt, zero, _CMP_GE_OQ);
        const __m256d proj_pos = _mm256_div_pd(
            _mm256_mul_pd(sum_n, cr2),
            _mm256_max_pd(_mm256_mul_pd(safe_nn, _mm256_max_pd(_mm256_add_pd(nn, dt), eps)), eps));
        const __m256d proj_neg = _mm256_div_pd(_mm256_mul_pd(sum_n, _mm256_sub_pd(nn, dt)), safe_nn);
        const __m256d proj = _mm256_blendv_pd(proj_neg, proj_pos, dt_nonneg);
        k_int = _mm256_and_pd(valid_d, _mm256_mul_pd(inv_4pi, _mm256_div_pd(proj, _mm256_max_pd(denom, eps))));
    }

    const __m256d k = (ext_bits == 0) ? k_int : ((ext_bits == 0xF) ? k_ext : _mm256_blendv_pd(k_int, k_ext, ext_mask));
    vx = _mm256_fmadd_pd(cx, k, vx);
    vy = _mm256_fmadd_pd(cy, k, vy);
    vz = _mm256_fmadd_pd(cz, k, vz);
}

/// Compact 4-wide AVX2+FMA3 FiniteScully semi-infinite ray kernel for 2-vertex ray-segment paths.
inline void avx2_ray_scully_compact_4(
    __m256d rx, __m256d ry, __m256d rz, __m256d rn,
    double dx_s, double dy_s, double dz_s,
    __m256d rc2,
    double sign,
    __m256d& vx, __m256d& vy, __m256d& vz) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m256d inv_4pi = _mm256_set1_pd(sign * tenuon::core::Math<double>::inv_4pi());
    const __m256d dx = _mm256_set1_pd(dx_s);
    const __m256d dy = _mm256_set1_pd(dy_s);
    const __m256d dz = _mm256_set1_pd(dz_s);

    const __m256d cx = _mm256_fmsub_pd(dy, rz, _mm256_mul_pd(dz, ry));
    const __m256d cy = _mm256_fmsub_pd(dz, rx, _mm256_mul_pd(dx, rz));
    const __m256d cz = _mm256_fmsub_pd(dx, ry, _mm256_mul_pd(dy, rx));
    const __m256d dr = _mm256_fmadd_pd(dz, rz, _mm256_fmadd_pd(dy, ry, _mm256_mul_pd(dx, rx)));

    const __m256d neg_mask = _mm256_cmp_pd(dr, zero, _CMP_LT_OQ);
    const int neg_bits = _mm256_movemask_pd(neg_mask);

    __m256d k_neg = zero;
    if (neg_bits != 0) {
        const __m256d r2 = _mm256_fmadd_pd(rz, rz, _mm256_fmadd_pd(ry, ry, _mm256_fmadd_pd(rx, rx, eps)));
        const __m256d denom = _mm256_mul_pd(rn, _mm256_max_pd(_mm256_sub_pd(rn, dr), eps));
        const __m256d valid = _mm256_cmp_pd(denom, eps, _CMP_GT_OQ);
        const __m256d scully = _mm256_div_pd(r2, _mm256_add_pd(r2, rc2));
        k_neg = _mm256_and_pd(valid, _mm256_mul_pd(inv_4pi, _mm256_div_pd(scully, _mm256_max_pd(denom, eps))));
    }

    __m256d k_pos = zero;
    if (neg_bits != 0xF) {
        const __m256d cr2 = _mm256_fmadd_pd(cz, cz, _mm256_fmadd_pd(cy, cy, _mm256_mul_pd(cx, cx)));
        const __m256d denom = _mm256_add_pd(cr2, rc2);
        const __m256d valid = _mm256_cmp_pd(denom, eps, _CMP_GT_OQ);
        const __m256d num = _mm256_add_pd(one, _mm256_div_pd(dr, _mm256_max_pd(rn, eps)));
        k_pos = _mm256_and_pd(valid, _mm256_mul_pd(inv_4pi, _mm256_div_pd(num, _mm256_max_pd(denom, eps))));
    }

    const __m256d k = (neg_bits == 0) ? k_pos : ((neg_bits == 0xF) ? k_neg : _mm256_blendv_pd(k_pos, k_neg, neg_mask));
    vx = _mm256_fmadd_pd(cx, k, vx);
    vy = _mm256_fmadd_pd(cy, k, vy);
    vz = _mm256_fmadd_pd(cz, k, vz);
}

inline void avx2_eval_2v_ray_seg_compact_4(
    __m256d tx, __m256d ty, __m256d tz,
    const double* TENUON_RESTRICT verts_j,
    tenuon::core::Vec3<double> ray_d,
    __m256d rc2,
    __m256d& vx, __m256d& vy, __m256d& vz) noexcept {
    const __m256d eps = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m256d r0x = _mm256_sub_pd(tx, _mm256_set1_pd(verts_j[0]));
    const __m256d r0y = _mm256_sub_pd(ty, _mm256_set1_pd(verts_j[1]));
    const __m256d r0z = _mm256_sub_pd(tz, _mm256_set1_pd(verts_j[2]));
    const __m256d r1x = _mm256_sub_pd(tx, _mm256_set1_pd(verts_j[3]));
    const __m256d r1y = _mm256_sub_pd(ty, _mm256_set1_pd(verts_j[4]));
    const __m256d r1z = _mm256_sub_pd(tz, _mm256_set1_pd(verts_j[5]));
    const __m256d n0 = _mm256_sqrt_pd(_mm256_fmadd_pd(r0z, r0z, _mm256_fmadd_pd(r0y, r0y, _mm256_fmadd_pd(r0x, r0x, eps))));
    const __m256d n1 = _mm256_sqrt_pd(_mm256_fmadd_pd(r1z, r1z, _mm256_fmadd_pd(r1y, r1y, _mm256_fmadd_pd(r1x, r1x, eps))));
    vx = _mm256_setzero_pd();
    vy = _mm256_setzero_pd();
    vz = _mm256_setzero_pd();
    avx2_ray_scully_compact_4(r0x, r0y, r0z, n0, ray_d.x, ray_d.y, ray_d.z, rc2, -1.0, vx, vy, vz);
    avx2_seg_scully_compact_4(
        r0x, r0y, r0z, r1x, r1y, r1z,
        verts_j[3] - verts_j[0], verts_j[4] - verts_j[1], verts_j[5] - verts_j[2],
        n0, n1, rc2, vx, vy, vz);
    avx2_ray_scully_compact_4(r1x, r1y, r1z, n1, ray_d.x, ray_d.y, ray_d.z, rc2, 1.0, vx, vy, vz);
}

#endif  // TENUON_HAVE_AVX2_DISPATCH

}  // namespace

void biot_savart_2d_proj_cpu_avx2(
    OrientedTargetView<double> targets,
    Line2DSourceView<double> sources,
    tenuon::core::Vec3<double> axis,
    TargetCoreView<double> target_core,
    double* TENUON_RESTRICT out,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    biot_savart_2d_proj_cpu<double>(targets, sources, axis, target_core, out, num_threads);
#else
    tenuon::core::validate_num_threads(num_threads);
    const tenuon::core::Index nt = targets.size;
    const tenuon::core::Index ns = sources.size;
    if (nt <= 0) {
        return;
    }
    const double inv_2pi_s = 2.0 * tenuon::core::Math<double>::inv_4pi();
    const __m256d zero = _mm256_setzero_pd();
    const __m256d tiny = _mm256_set1_pd(tenuon::core::Math<double>::eps_floor());
    const __m256d ux = _mm256_set1_pd(axis.x);
    const __m256d uy = _mm256_set1_pd(axis.y);
    const __m256d uz = _mm256_set1_pd(axis.z);

    const bool use_cross = target_core.use_cross_group &&
                           (target_core.target_group != nullptr || target_core.target_group_i64 != nullptr) &&
                           (target_core.target_rc2 != nullptr) &&
                           (sources.src_group != nullptr || sources.src_group_i64 != nullptr);

    const std::int64_t total_pairs =
        static_cast<std::int64_t>(nt) * static_cast<std::int64_t>(ns);
    const tenuon::core::Index n_quads = nt / 4;
    const int n_thr = effective_tile_threads(num_threads);
    const bool run_par = (num_threads != 1) && (total_pairs >= 65536) && (n_quads >= 2);

    auto run_quad_range = [&](auto use_cross_tag, tenuon::core::Index q0, tenuon::core::Index q1) {
        constexpr bool kCross = decltype(use_cross_tag)::value;
        for (tenuon::core::Index q = q0; q < q1; ++q) {
            const tenuon::core::Index i_base = q * 4;
            alignas(32) double qx_a[4], qy_a[4], qz_a[4], nx_a[4], ny_a[4], nz_a[4];
            alignas(32) std::int64_t tg_q[4];
            for (int l = 0; l < 4; ++l) {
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
            const __m256d qx = _mm256_load_pd(qx_a);
            const __m256d qy = _mm256_load_pd(qy_a);
            const __m256d qz = _mm256_load_pd(qz_a);
            const __m256d nx = _mm256_load_pd(nx_a);
            const __m256d ny = _mm256_load_pd(ny_a);
            const __m256d nz = _mm256_load_pd(nz_a);
            // Scalar triple product identity: dot(cross(axis, r), n) == dot(r, cross(n, axis)).
            // Keep this product in vector operations. For a loop that stores computed values into
            // an array and a vector load of this array, MSVC 19.50 (/O2 /arch:AVX2) computes only
            // the last value and copies it to all lanes.
            const __m256d anx = _mm256_sub_pd(_mm256_mul_pd(ny, uz), _mm256_mul_pd(nz, uy));
            const __m256d any = _mm256_sub_pd(_mm256_mul_pd(nz, ux), _mm256_mul_pd(nx, uz));
            const __m256d anz = _mm256_sub_pd(_mm256_mul_pd(nx, uy), _mm256_mul_pd(ny, ux));
            const __m256i tg_v = kCross ? _mm256_load_si256(reinterpret_cast<const __m256i*>(tg_q)) : _mm256_setzero_si256();
            const __m256d trc2_v = kCross ? _mm256_loadu_pd(target_core.target_rc2 + i_base) : zero;
            __m256d acc = zero;

            for (tenuon::core::Index j = 0; j < ns; ++j) {
                const std::size_t off = static_cast<std::size_t>(j) * 3U;
                const __m256d rx = _mm256_sub_pd(qx, _mm256_set1_pd(sources.sources[off]));
                const __m256d ry = _mm256_sub_pd(qy, _mm256_set1_pd(sources.sources[off + 1U]));
                const __m256d rz = _mm256_sub_pd(qz, _mm256_set1_pd(sources.sources[off + 2U]));
                const __m256d vn = avx2_dot3(rx, ry, rz, anx, any, anz);
                __m256d rc2 = _mm256_set1_pd(load_source_rc2(sources.rc2_src, sources.scalar_rc2, j));
                if constexpr (kCross) {
                    const std::int64_t sg_j =
                        detail::load_group_id(sources.src_group, sources.src_group_i64, j);
                    const __m256d eq_m = _mm256_castsi256_pd(
                        _mm256_cmpeq_epi64(tg_v, _mm256_set1_epi64x(sg_j)));
                    rc2 = _mm256_add_pd(rc2, _mm256_andnot_pd(eq_m, trc2_v));
                }
                const __m256d denom = _mm256_add_pd(avx2_dot3(rx, ry, rz, rx, ry, rz), rc2);
                const __m256d g_fac = _mm256_set1_pd(inv_2pi_s * sources.strength[j]);
                const __m256d fac = _mm256_div_pd(g_fac, _mm256_max_pd(denom, tiny));
                const __m256d mask = _mm256_cmp_pd(denom, zero, _CMP_GT_OQ);
                acc = _mm256_add_pd(acc, _mm256_and_pd(mask, _mm256_mul_pd(vn, fac)));
            }
            _mm256_storeu_pd(out + i_base, acc);
            if (ns > 0) {
                for (int l = 0; l < 4; ++l) {
                    if (std::isnan(qx_a[l]) || std::isnan(qy_a[l]) || std::isnan(qz_a[l])) {
                        out[i_base + l] = std::numeric_limits<double>::quiet_NaN();
                    }
                }
            }
        }
    };

    if (run_par) {
        const tenuon::core::Index n_chunks = std::min(n_quads, static_cast<tenuon::core::Index>(n_thr));
        auto run_chunk = [&](tenuon::core::Index c) {
            const tenuon::core::Index q0 = (n_quads * c) / n_chunks;
            const tenuon::core::Index q1 = (n_quads * (c + 1)) / n_chunks;
            if (use_cross) {
                run_quad_range(std::true_type{}, q0, q1);
            } else {
                run_quad_range(std::false_type{}, q0, q1);
            }
        };
        tenuon::core::parallel_for(n_chunks, num_threads, run_chunk, tenuon::core::CpuSchedule::Static);
    } else if (n_quads > 0) {
        if (use_cross) {
            run_quad_range(std::true_type{}, 0, n_quads);
        } else {
            run_quad_range(std::false_type{}, 0, n_quads);
        }
    }

    for (tenuon::core::Index i = n_quads * 4; i < nt; ++i) {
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

void biot_savart_open_polyline_eval_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::Vec3AoS<double> out,
    bool include_segments,
    bool include_rays,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    biot_savart_open_polyline_eval_cpu<double>(
        targets, sources, target_core, out, include_segments, include_rays,
        Regularization::FiniteScully, AccumulateMode::Float64, num_threads);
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
        choose_simd_target_tile(nt, effective_tile_threads(eff_threads), 2, 4, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;

    run_parallel_tiles(n_tiles, run_par, eff_threads, [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * target_tile;
        const tenuon::core::Index tile_len =
            (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 4;

        alignas(32) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
        alignas(32) double ax[kMaxTargetTile], ay[kMaxTargetTile], az[kMaxTargetTile];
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
            const __m256d dx = _mm256_set1_pd(ray_d.x);
            const __m256d dy = _mm256_set1_pd(ray_d.y);
            const __m256d dz = _mm256_set1_pd(ray_d.z);
            const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
            const double w_j = load_source_weight(sources.weight, j);
            const __m256d wv = _mm256_set1_pd(w_j);

            for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                const tenuon::core::Index k = v * 4;
                const __m256d rc2 = avx2_load_rc2_vec(
                    rc2_j, i_base + k, j, sources.src_group, sources.src_group_i64, target_core);
                __m256d vx, vy, vz;
                avx2_eval_open_polyline_scully(
                    _mm256_load_pd(tx + k), _mm256_load_pd(ty + k), _mm256_load_pd(tz + k),
                    verts_j, sources.n_verts, pre, dx, dy, dz, rc2, include_segments, include_rays,
                    vx, vy, vz);
                _mm256_store_pd(ax + k, _mm256_fmadd_pd(vx, wv, _mm256_load_pd(ax + k)));
                _mm256_store_pd(ay + k, _mm256_fmadd_pd(vy, wv, _mm256_load_pd(ay + k)));
                _mm256_store_pd(az + k, _mm256_fmadd_pd(vz, wv, _mm256_load_pd(az + k)));
            }
            for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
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

void biot_savart_open_polyline_matrix_cpu_avx2(
    OrientedTargetView<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    tenuon::core::MatrixView<double> out,
    bool include_segments,
    bool include_rays,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    biot_savart_open_polyline_matrix_cpu<double>(
        targets, sources, target_core, out, include_segments, include_rays,
        Regularization::FiniteScully, num_threads);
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
            constexpr tenuon::core::Index kMaxTargetTile = 16;
            const tenuon::core::Index target_tile =
                choose_simd_target_tile(nt, effective_tile_threads(num_threads), 2, 4, kMaxTargetTile);
            const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;
            run_parallel_tiles(n_tiles, run_par, num_threads, [&](tenuon::core::Index tile_idx) {
                const tenuon::core::Index i_base = tile_idx * target_tile;
                const tenuon::core::Index tile_len =
                    (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
                const tenuon::core::Index n_vec = tile_len / 4;
                alignas(32) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
                alignas(32) double nx[kMaxTargetTile], ny[kMaxTargetTile], nz[kMaxTargetTile];
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    const auto t = targets.load(i_base + k);
                    tx[k] = t.pos.x; ty[k] = t.pos.y; tz[k] = t.pos.z;
                    nx[k] = t.normal.x; ny[k] = t.normal.y; nz[k] = t.normal.z;
                }
                double local_verts[OpenPolylineView<double>::kMaxInlineVertArrays * 3];
                alignas(32) double tmp[4];
                for (tenuon::core::Index j = 0; j < ns; ++j) {
                    const double* verts_j = load_verts_j_ptr(sources, j, poly_stride, local_verts);
                    const auto ray_d = load_ray_dir(sources.ray_dir, j, true);
                    const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
                    const double w_j = load_source_weight(sources.weight, j);
                    const __m256d rc2 = _mm256_set1_pd(rc2_j);
                    const __m256d wv = _mm256_set1_pd(w_j);
                    for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                        const tenuon::core::Index k = v * 4;
                        __m256d vx, vy, vz;
                        avx2_eval_2v_ray_seg_compact_4(
                            _mm256_load_pd(tx + k), _mm256_load_pd(ty + k), _mm256_load_pd(tz + k),
                            verts_j, ray_d, rc2, vx, vy, vz);
                        const __m256d vn = _mm256_mul_pd(
                            wv,
                            _mm256_fmadd_pd(vz, _mm256_load_pd(nz + k),
                                _mm256_fmadd_pd(vy, _mm256_load_pd(ny + k),
                                    _mm256_mul_pd(vx, _mm256_load_pd(nx + k)))));
                        _mm256_store_pd(tmp, vn);
                        for (int lane = 0; lane < 4; ++lane) {
                            out.at(i_base + k + lane, j) = tmp[lane];
                        }
                    }
                    for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                        const auto v_s = eval_biot_savart_open_polyline<double, Regularization::FiniteScully>(
                            {tx[k], ty[k], tz[k]}, verts_j, 2, ray_d, rc2_j, true, true);
                        out.at(i_base + k, j) = w_j * (v_s.x * nx[k] + v_s.y * ny[k] + v_s.z * nz[k]);
                    }
                }
            }, tenuon::core::CpuSchedule::Dynamic);
            return;
        }
        const tenuon::core::Index n_quads = (nt + 3) / 4;
        run_parallel_tiles(n_quads, run_par, num_threads, [&](tenuon::core::Index q_idx) {
            const tenuon::core::Index i_base = q_idx * 4;
            const tenuon::core::Index q_len = (i_base + 4 <= nt) ? 4 : (nt - i_base);
            double local_verts[OpenPolylineView<double>::kMaxInlineVertArrays * 3];
            if (q_len == 4) {
                const auto t0 = targets.load(i_base + 0);
                const auto t1 = targets.load(i_base + 1);
                const auto t2 = targets.load(i_base + 2);
                const auto t3 = targets.load(i_base + 3);
                const __m256d tx = _mm256_set_pd(t3.pos.x, t2.pos.x, t1.pos.x, t0.pos.x);
                const __m256d ty = _mm256_set_pd(t3.pos.y, t2.pos.y, t1.pos.y, t0.pos.y);
                const __m256d tz = _mm256_set_pd(t3.pos.z, t2.pos.z, t1.pos.z, t0.pos.z);
                const __m256d nx = _mm256_set_pd(t3.normal.x, t2.normal.x, t1.normal.x, t0.normal.x);
                const __m256d ny = _mm256_set_pd(t3.normal.y, t2.normal.y, t1.normal.y, t0.normal.y);
                const __m256d nz = _mm256_set_pd(t3.normal.z, t2.normal.z, t1.normal.z, t0.normal.z);
                alignas(32) double tmp[4];
                for (tenuon::core::Index j = 0; j < ns; ++j) {
                    const double* verts_j = load_verts_j_ptr(sources, j, poly_stride, local_verts);
                    const auto ray_d = load_ray_dir(sources.ray_dir, j, true);
                    const __m256d rc2 = _mm256_set1_pd(load_source_rc2(sources.rc2_src, sources.scalar_rc2, j));
                    const __m256d wv = _mm256_set1_pd(load_source_weight(sources.weight, j));
                    __m256d vx, vy, vz;
                    avx2_eval_2v_ray_seg_compact_4(tx, ty, tz, verts_j, ray_d, rc2, vx, vy, vz);
                    const __m256d vn = _mm256_mul_pd(
                        wv,
                        _mm256_fmadd_pd(vz, nz, _mm256_fmadd_pd(vy, ny, _mm256_mul_pd(vx, nx))));
                    _mm256_store_pd(tmp, vn);
                    out.at(i_base + 0, j) = tmp[0];
                    out.at(i_base + 1, j) = tmp[1];
                    out.at(i_base + 2, j) = tmp[2];
                    out.at(i_base + 3, j) = tmp[3];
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
        choose_simd_target_tile(nt, effective_tile_threads(eff_threads), 2, 4, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;

    run_parallel_tiles(n_tiles, run_par, eff_threads, [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * target_tile;
        const tenuon::core::Index tile_len =
            (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 4;

        if (!include_segments && !include_rays) {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                for (tenuon::core::Index c = 0; c < out.cols; ++c) {
                    out.at(i_base + k, c) = 0.0;
                }
            }
            return;
        }

        alignas(32) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
        alignas(32) double nx[kMaxTargetTile], ny[kMaxTargetTile], nz[kMaxTargetTile];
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
            alignas(32) double buf[kMaxTargetTile][kSrcTile];
            alignas(32) double tmp[4];
            for (tenuon::core::Index j0 = 0; j0 < ns; j0 += kSrcTile) {
                const tenuon::core::Index j_len = (j0 + kSrcTile <= ns) ? kSrcTile : (ns - j0);
                for (tenuon::core::Index jl = 0; jl < j_len; ++jl) {
                    const tenuon::core::Index j = j0 + jl;
                    const double* verts_j = load_verts_j_ptr(sources, j, poly_stride, local_verts);
                    if (include_segments) {
                        pre.fill(verts_j, sources.n_verts);
                    }
                    const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
                    const __m256d dx = _mm256_set1_pd(ray_d.x);
                    const __m256d dy = _mm256_set1_pd(ray_d.y);
                    const __m256d dz = _mm256_set1_pd(ray_d.z);
                    const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
                    const double w_j = load_source_weight(sources.weight, j);
                    const __m256d wv = _mm256_set1_pd(w_j);

                    for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                        const tenuon::core::Index k = v * 4;
                        const __m256d rc2 = avx2_load_rc2_vec(
                            rc2_j, i_base + k, j, sources.src_group, sources.src_group_i64, target_core);
                        __m256d vx, vy, vz;
                        avx2_eval_open_polyline_scully(
                            _mm256_load_pd(tx + k), _mm256_load_pd(ty + k), _mm256_load_pd(tz + k),
                            verts_j, sources.n_verts, pre, dx, dy, dz, rc2, include_segments, include_rays,
                            vx, vy, vz);
                        const __m256d vn = avx2_dot3(
                            vx, vy, vz, _mm256_load_pd(nx + k), _mm256_load_pd(ny + k), _mm256_load_pd(nz + k));
                        _mm256_store_pd(tmp, _mm256_mul_pd(wv, vn));
                        buf[k + 0][jl] = tmp[0];
                        buf[k + 1][jl] = tmp[1];
                        buf[k + 2][jl] = tmp[2];
                        buf[k + 3][jl] = tmp[3];
                    }
                    for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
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
        alignas(32) double tmp[4];
        for (tenuon::core::Index j = 0; j < ns; ++j) {
            const double* verts_j = load_verts_j_ptr(sources, j, poly_stride, local_verts);
            if (include_segments) {
                pre.fill(verts_j, sources.n_verts);
            }
            const auto ray_d = load_ray_dir(sources.ray_dir, j, include_rays);
            const __m256d dx = _mm256_set1_pd(ray_d.x);
            const __m256d dy = _mm256_set1_pd(ray_d.y);
            const __m256d dz = _mm256_set1_pd(ray_d.z);
            const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
            const double w_j = load_source_weight(sources.weight, j);
            const __m256d wv = _mm256_set1_pd(w_j);
            const tenuon::core::Index dst_col = scatter ? sources.load_col_index(j) : j;

            for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                const tenuon::core::Index k = v * 4;
                const __m256d rc2 = avx2_load_rc2_vec(
                    rc2_j, i_base + k, j, sources.src_group, sources.src_group_i64, target_core);
                __m256d vx, vy, vz;
                avx2_eval_open_polyline_scully(
                    _mm256_load_pd(tx + k), _mm256_load_pd(ty + k), _mm256_load_pd(tz + k),
                    verts_j, sources.n_verts, pre, dx, dy, dz, rc2, include_segments, include_rays,
                    vx, vy, vz);
                const __m256d vn = avx2_dot3(
                    vx, vy, vz, _mm256_load_pd(nx + k), _mm256_load_pd(ny + k), _mm256_load_pd(nz + k));
                _mm256_store_pd(tmp, _mm256_mul_pd(wv, vn));
                if (scatter) {
                    out.at(i_base + k + 0, dst_col) += tmp[0];
                    out.at(i_base + k + 1, dst_col) += tmp[1];
                    out.at(i_base + k + 2, dst_col) += tmp[2];
                    out.at(i_base + k + 3, dst_col) += tmp[3];
                } else {
                    out.at(i_base + k + 0, dst_col) = tmp[0];
                    out.at(i_base + k + 1, dst_col) = tmp[1];
                    out.at(i_base + k + 2, dst_col) = tmp[2];
                    out.at(i_base + k + 3, dst_col) = tmp[3];
                }
            }
            for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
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

void biot_savart_open_polyline_tensor_cpu_avx2(
    tenuon::core::ConstVec3AoS<double> targets,
    OpenPolylineView<double> sources,
    TargetCoreView<double> target_core,
    double* TENUON_RESTRICT out,
    bool include_segments,
    bool include_rays,
    int num_threads) {
#if !TENUON_HAVE_AVX2_DISPATCH
    biot_savart_open_polyline_tensor_cpu<double>(
        targets, sources, target_core, out, include_segments, include_rays,
        Regularization::FiniteScully, num_threads);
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
            constexpr tenuon::core::Index kMaxTargetTile = 16;
            const tenuon::core::Index target_tile =
                choose_simd_target_tile(nt, effective_tile_threads(num_threads), 2, 4, kMaxTargetTile);
            const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;
            run_parallel_tiles(n_tiles, run_par, num_threads, [&](tenuon::core::Index tile_idx) {
                const tenuon::core::Index i_base = tile_idx * target_tile;
                const tenuon::core::Index tile_len =
                    (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
                const tenuon::core::Index n_vec = tile_len / 4;
                alignas(32) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
                for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                    const auto p = targets.load(i_base + k);
                    tx[k] = p.x; ty[k] = p.y; tz[k] = p.z;
                }
                double local_verts[OpenPolylineView<double>::kMaxInlineVertArrays * 3];
                alignas(32) double ux[4], uy[4], uz[4];
                for (tenuon::core::Index j = 0; j < ns; ++j) {
                    const double* verts_j = load_verts_j_ptr(sources, j, poly_stride, local_verts);
                    const auto ray_d = load_ray_dir(sources.ray_dir, j, true);
                    const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
                    const double w_j = load_source_weight(sources.weight, j);
                    const __m256d rc2 = _mm256_set1_pd(rc2_j);
                    const __m256d wv = _mm256_set1_pd(w_j);
                    const std::size_t col = static_cast<std::size_t>(j) * 3U;
                    for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                        const tenuon::core::Index k = v * 4;
                        __m256d vx, vy, vz;
                        avx2_eval_2v_ray_seg_compact_4(
                            _mm256_load_pd(tx + k), _mm256_load_pd(ty + k), _mm256_load_pd(tz + k),
                            verts_j, ray_d, rc2, vx, vy, vz);
                        _mm256_store_pd(ux, _mm256_mul_pd(vx, wv));
                        _mm256_store_pd(uy, _mm256_mul_pd(vy, wv));
                        _mm256_store_pd(uz, _mm256_mul_pd(vz, wv));
                        for (int lane = 0; lane < 4; ++lane) {
                            double* dst = out + static_cast<std::size_t>(i_base + k + lane) * row_stride + col;
                            dst[0] = ux[lane]; dst[1] = uy[lane]; dst[2] = uz[lane];
                        }
                    }
                    for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
                        const auto v_s = eval_biot_savart_open_polyline<double, Regularization::FiniteScully>(
                            {tx[k], ty[k], tz[k]}, verts_j, 2, ray_d, rc2_j, true, true) * w_j;
                        double* dst = out + static_cast<std::size_t>(i_base + k) * row_stride + col;
                        dst[0] = v_s.x; dst[1] = v_s.y; dst[2] = v_s.z;
                    }
                }
            }, tenuon::core::CpuSchedule::Dynamic);
            return;
        }
        const tenuon::core::Index n_quads = (nt + 3) / 4;
        run_parallel_tiles(n_quads, run_par, num_threads, [&](tenuon::core::Index q_idx) {
            const tenuon::core::Index i_base = q_idx * 4;
            const tenuon::core::Index q_len = (i_base + 4 <= nt) ? 4 : (nt - i_base);
            double local_verts[OpenPolylineView<double>::kMaxInlineVertArrays * 3];
            if (q_len == 4) {
                const auto p0 = targets.load(i_base + 0);
                const auto p1 = targets.load(i_base + 1);
                const auto p2 = targets.load(i_base + 2);
                const auto p3 = targets.load(i_base + 3);
                const __m256d tx = _mm256_set_pd(p3.x, p2.x, p1.x, p0.x);
                const __m256d ty = _mm256_set_pd(p3.y, p2.y, p1.y, p0.y);
                const __m256d tz = _mm256_set_pd(p3.z, p2.z, p1.z, p0.z);
                double* row0 = out + static_cast<std::size_t>(i_base + 0) * row_stride;
                double* row1 = out + static_cast<std::size_t>(i_base + 1) * row_stride;
                double* row2 = out + static_cast<std::size_t>(i_base + 2) * row_stride;
                double* row3 = out + static_cast<std::size_t>(i_base + 3) * row_stride;
                alignas(32) double ux[4], uy[4], uz[4];
                for (tenuon::core::Index j = 0; j < ns; ++j) {
                    const double* verts_j = load_verts_j_ptr(sources, j, poly_stride, local_verts);
                    const auto ray_d = load_ray_dir(sources.ray_dir, j, true);
                    const __m256d rc2 = _mm256_set1_pd(load_source_rc2(sources.rc2_src, sources.scalar_rc2, j));
                    const __m256d wv = _mm256_set1_pd(load_source_weight(sources.weight, j));
                    __m256d vx, vy, vz;
                    avx2_eval_2v_ray_seg_compact_4(tx, ty, tz, verts_j, ray_d, rc2, vx, vy, vz);
                    _mm256_store_pd(ux, _mm256_mul_pd(vx, wv));
                    _mm256_store_pd(uy, _mm256_mul_pd(vy, wv));
                    _mm256_store_pd(uz, _mm256_mul_pd(vz, wv));
                    const std::size_t col = static_cast<std::size_t>(j) * 3U;
                    row0[col + 0U] = ux[0]; row0[col + 1U] = uy[0]; row0[col + 2U] = uz[0];
                    row1[col + 0U] = ux[1]; row1[col + 1U] = uy[1]; row1[col + 2U] = uz[1];
                    row2[col + 0U] = ux[2]; row2[col + 1U] = uy[2]; row2[col + 2U] = uz[2];
                    row3[col + 0U] = ux[3]; row3[col + 1U] = uy[3]; row3[col + 2U] = uz[3];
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
        choose_simd_target_tile(nt, effective_tile_threads(eff_threads), 2, 4, kMaxTargetTile);
    const tenuon::core::Index n_tiles = (nt + target_tile - 1) / target_tile;

    run_parallel_tiles(n_tiles, run_par, eff_threads, [&](tenuon::core::Index tile_idx) {
        const tenuon::core::Index i_base = tile_idx * target_tile;
        const tenuon::core::Index tile_len =
            (i_base + target_tile <= nt) ? target_tile : (nt - i_base);
        const tenuon::core::Index n_vec = tile_len / 4;

        if (!include_segments && !include_rays) {
            for (tenuon::core::Index k = 0; k < tile_len; ++k) {
                double* row_out = out + static_cast<std::size_t>(i_base + k) * row_stride;
                std::memset(row_out, 0, row_stride * sizeof(double));
            }
            return;
        }

        alignas(32) double tx[kMaxTargetTile], ty[kMaxTargetTile], tz[kMaxTargetTile];
        for (tenuon::core::Index k = 0; k < tile_len; ++k) {
            const auto p = targets.load(i_base + k);
            tx[k] = p.x;
            ty[k] = p.y;
            tz[k] = p.z;
        }

        alignas(32) double buf[kMaxTargetTile][kSrcTile * 3];
        alignas(32) double ux[4], uy[4], uz[4];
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
                const __m256d dx = _mm256_set1_pd(ray_d.x);
                const __m256d dy = _mm256_set1_pd(ray_d.y);
                const __m256d dz = _mm256_set1_pd(ray_d.z);
                const double rc2_j = load_source_rc2(sources.rc2_src, sources.scalar_rc2, j);
                const double w_j = load_source_weight(sources.weight, j);
                const __m256d wv = _mm256_set1_pd(w_j);
                const std::size_t buf_off = static_cast<std::size_t>(jl) * 3U;

                for (tenuon::core::Index v = 0; v < n_vec; ++v) {
                    const tenuon::core::Index k = v * 4;
                    const __m256d rc2 = avx2_load_rc2_vec(
                        rc2_j, i_base + k, j, sources.src_group, sources.src_group_i64, target_core);
                    __m256d vx, vy, vz;
                    avx2_eval_open_polyline_scully(
                        _mm256_load_pd(tx + k), _mm256_load_pd(ty + k), _mm256_load_pd(tz + k),
                        verts_j, sources.n_verts, pre, dx, dy, dz, rc2, include_segments, include_rays,
                        vx, vy, vz);
                    _mm256_store_pd(ux, _mm256_mul_pd(vx, wv));
                    _mm256_store_pd(uy, _mm256_mul_pd(vy, wv));
                    _mm256_store_pd(uz, _mm256_mul_pd(vz, wv));
                    for (int lane = 0; lane < 4; ++lane) {
                        double* dst = buf[k + lane] + buf_off;
                        dst[0] = ux[lane];
                        dst[1] = uy[lane];
                        dst[2] = uz[lane];
                    }
                }
                for (tenuon::core::Index k = n_vec * 4; k < tile_len; ++k) {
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
